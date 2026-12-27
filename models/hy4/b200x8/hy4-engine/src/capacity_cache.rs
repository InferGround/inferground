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
//!   it back into pages the pool lends for that match (`BlockPool::tree_alloc`) before the
//!   request's prefill;
//! - disk: files behind the host tier ([`DiskTier`]); a request's uncached part is prefetched
//!   into the host tier before its match, within the step's [`PREFETCH_STEP_BUDGET`].
//!
//! Copied from GLM-5.3's `capacity_cache.rs` (its host and disk tiers as reviewed) per the model
//! isolation rule; HY4 adds the image namespace (a request with an image keys its pages by
//! the image's content hash, [`RankCache::admit_in`]).
use super::Requests;
use crate::forward_device::capacity_l2::{AnyCopier, Hy4L2Backend, Opaque, WorkerL2};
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
    format!("hy4-{kv}-p{PAGE}-{}-l{LAYOUT_VERSION}", if bigram { "bigram" } else { "token" })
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
    /// No fence is needed: a load-back completes before the step that reads its pages runs
    /// ([`RankCache::admit`] waits for it), and a page whose backup is in flight stays locked
    /// in the tree, so the pool never hands it out meanwhile.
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

/// A request's cache namespace: its `cache_salt` (vLLM), or the default namespace, and for a
/// request with an image the image's content hash as the extra key (SGLang keys image tokens by
/// the image's hash), so pages of equal images match and pages of different images never do.
fn namespace<'a>(salt: Option<&'a str>, image: Option<&'a str>) -> Namespace<'a> {
    Namespace { extra_key: image.filter(|h| !h.is_empty()), cache_salt: salt.filter(|s| !s.is_empty()) }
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
    /// Admissions whose host hit was not loaded back because every load-back slot was busy
    /// (as `host_load_slot_full`, but only those that had a host hit).
    pub load_back_no_slot: u64,
    /// Admissions whose host hit was not loaded back for want of device room, after the
    /// backups in flight landed and eviction ran again. (A load below the cache's load-back
    /// threshold cannot happen here: a host hit is whole 128-token pages.)
    pub load_back_no_room: u64,
    /// Host-hit tokens of those two kinds of admission: tokens the host tier held that the
    /// request did not get as a hit.
    pub load_back_skipped_tokens: u64,
    /// Load-backs short of device room that waited for backups in flight to land, the time
    /// they waited (ns), the longest wait (ns) and the waits of 100 ms or more.
    pub load_back_backup_waits: u64,
    pub load_back_backup_wait_ns: u64,
    pub load_back_backup_wait_max_ns: u64,
    pub load_back_backup_slow_waits: u64,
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
                let backend = Arc::new(Hy4L2Backend::new(tier.copier, true));
                let controller = HiCacheController::new(
                    backend,
                    Arc::clone(&alloc),
                    HostPoolGroup::new(anchor, Vec::new()),
                    PAGE,
                    1,
                    WritePolicy::WriteThrough,
                    false,
                );
                let config = CacheConfig {
                    page_size: PAGE,
                    components: vec![TreeComponent::Full],
                    sidecars: Vec::new(),
                    eviction_policy: "lru".into(),
                    write_policy: Some(WritePolicy::WriteThrough),
                };
                let mut cache = PrefixCache::new(config, Arc::clone(&alloc), Some(controller), LocalOnly).map_err(error)?;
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
                            "HY4_DISK_TIER_OFF {}",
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

            fn admit(
                &mut self,
                key: u64,
                salt: Option<&str>,
                image: Option<&str>,
                prompt: &[u32],
                requests: &mut Requests,
            ) -> Result<Admission> {
                if self.states.contains_key(&key) {
                    return Err(error("a request is admitted to the cache twice"));
                }
                // Disk tier: pull the uncached part into the host tier first (upstream
                // prefetch_from_storage before admission), so the match below hits it there.
                if self.storage {
                    self.prefetch_from_storage(prompt, salt, image)?;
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
                let matched = self.cache.match_prefix(prompt, namespace(salt, image));
                let unused = self.alloc.take_stock();
                if !unused.is_empty() {
                    requests.pool_mut().tree_drop(&unused).map_err(error)?;
                }
                let matched = matched.map_err(error)?;
                if matched.hit.storage_len != 0 || (matched.hit.host_len != 0 && !self.host) {
                    return Err(error("the cache matched a tier it does not have"));
                }
                if matched.hit.host_len != 0 {
                    self.load_back()?;
                    // Retire load-backs that already landed, freeing their slots (on the GPU
                    // this one is usually still in flight: the forward stream waits for it,
                    // the host does not).
                    self.cache.check_events().map_err(error)?;
                }
                let blocks = blocks_of(&matched.device_indices.to_vec())?;
                self.states.insert(key, matched.cache_state());
                self.settle(requests)?;
                Ok(Admission { hit: matched.hit, blocks })
            }

            /// Prefetch within what is left of the step's budget; past it the prefetch is
            /// cancelled (a slow disk only costs the hit).
            fn prefetch_from_storage(&mut self, prompt: &[u32], salt: Option<&str>, image: Option<&str>) -> Result<()> {
                if self.prefetch_left.is_zero() {
                    return Ok(());
                }
                let start = Instant::now();
                let Some(id) = self.cache.prefetch(prompt, namespace(salt, image)).map_err(error)? else { return Ok(()) };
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

            /// Issue the queued load-backs and wait until they landed: the request's
            /// prefill (the next step on the forward stream) reads the pages.
            fn load_back(&mut self) -> Result<()> {
                if let Some(index) = self.cache.start_loading().map_err(error)? {
                    let counter = self.cache.controller().ok_or_else(|| error("a load-back with no controller"))?.layer_done_counter();
                    counter.set_consumer(index);
                    counter.wait_until(0);
                }
                Ok(())
            }

            #[allow(clippy::too_many_arguments)]
            fn finish(
                &mut self,
                key: u64,
                salt: Option<&str>,
                image: Option<&str>,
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
                    .cache_finished(tokens, &slots_of(&table, tokens.len()), prompt_len, namespace(salt, image), &mut state)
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
            #[cfg_attr(not(test), allow(dead_code))]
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
                    load_back_no_slot: c.load_back_skipped_no_slot,
                    load_back_no_room: c.load_back_skipped_no_room,
                    load_back_skipped_tokens: c.load_back_skipped_tokens,
                    load_back_backup_waits: c.load_back_backup_waits,
                    load_back_backup_wait_ns: c.load_back_backup_wait_ns,
                    load_back_backup_wait_max_ns: c.load_back_backup_wait_max_ns,
                    load_back_backup_slow_waits: c.load_back_backup_slow_waits,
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
    /// Match `prompt` for the request `key` (locks the hit) before it is admitted, within
    /// the namespace of its `salt` (pages of other salts never match). A host-tier part of
    /// the hit is loaded back into device pages before this returns.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn admit(&mut self, key: u64, salt: Option<&str>, prompt: &[u32], requests: &mut Requests) -> Result<Admission> {
        self.admit_in(key, salt, None, prompt, requests)
    }
    /// [`Self::admit`] in the namespace of `salt` and, for a request with an image, the image's
    /// content hash (`image`); a text request passes `None`.
    pub(crate) fn admit_in(
        &mut self,
        key: u64,
        salt: Option<&str>,
        image: Option<&str>,
        prompt: &[u32],
        requests: &mut Requests,
    ) -> Result<Admission> {
        each!(self, c => c.admit(key, salt, image, prompt, requests))
    }
    /// A request that wrote `tokens` (`prompt ++ emitted`, up to its committed prefix)
    /// retires: hand its pages to the tree, in the namespace of its `salt` (the one it was
    /// admitted with). Call before the request's own retirement.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn finish(
        &mut self,
        key: u64,
        salt: Option<&str>,
        tokens: &[u32],
        prompt_len: usize,
        requests: &mut Requests,
        request_id: u32,
    ) -> Result<()> {
        self.finish_in(key, salt, None, tokens, prompt_len, requests, request_id)
    }
    /// [`Self::finish`] in the namespace the request was admitted with ([`Self::admit_in`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_in(
        &mut self,
        key: u64,
        salt: Option<&str>,
        image: Option<&str>,
        tokens: &[u32],
        prompt_len: usize,
        requests: &mut Requests,
        request_id: u32,
    ) -> Result<()> {
        each!(self, c => c.finish(key, salt, image, tokens, prompt_len, requests, request_id))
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
    /// Room for a request of `reserved` tokens whose prefix hit borrows `hit_blocks` pages:
    /// evicts unlocked pages when the pool is short, then says whether the request's own pages
    /// are free. Locked pages cannot be evicted: those active requests borrow (inside their
    /// reservations) and those whose host copy is still being written (they unlock when the
    /// copy lands, at a later step boundary). The scheduler counts a retired request's pages
    /// free at once, so the pool can be short here although the reservations fit: `false`, and
    /// the request waits in the queue (SGLang's prefill budget counts free and evictable pages
    /// only, never locked ones).
    pub(crate) fn make_room(&mut self, reserved: u32, hit_blocks: usize, requests: &mut Requests) -> Result<bool> {
        let page = PAGE as u64;
        let own = u64::from(reserved).div_ceil(page).saturating_sub(hit_blocks as u64);
        let free = u64::from(requests.available_tokens()) / page;
        if own > free {
            self.evict(((own - free) * page) as usize, requests)?;
        }
        Ok(own <= u64::from(requests.available_tokens()) / page)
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
    #[cfg_attr(not(test), allow(dead_code))]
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
        requests_prefill(pool_tokens, active, 64)
    }

    /// [`requests_with`] with `prefill_tokens` rows per rank per step.
    fn requests_prefill(pool_tokens: u32, active: u32, prefill_tokens: u32) -> Requests {
        let raw = serde_json::json!({
            "num_hidden_layers":1,"num_nextn_predict_layers":1,
            "rope_parameters":{"rope_theta":8000000,"rope_type":"default"},
            "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
            "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
            "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
            "indexer_types":["full"],"vocab_size":154880,"max_position_embeddings":1048576
        });
        let config = crate::config::Hy4Config::from_json(&serde_json::to_vec(&raw).unwrap()).unwrap();
        let limits = BatchLimits::from_config(&config, active, prefill_tokens).unwrap();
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
        serve_in(cache, r, key, salt, None, seq, prompt, output)
    }
    /// Serve one request in the namespace of `salt` and `image` (an image's content hash). A
    /// request with an image is admitted as the worker admits it (capacity_service): the cache's
    /// match, the admission with the hit's pages, then its mRoPE positions, on a hit as well.
    #[allow(clippy::too_many_arguments)]
    fn serve_in(
        cache: &mut RankCache,
        r: &mut Requests,
        key: u64,
        salt: Option<&str>,
        image: Option<&str>,
        seq: u64,
        prompt: &[u32],
        output: &[u32],
    ) -> u32 {
        let id = key as u32;
        let a = cache.admit_in(key, salt, image, prompt, r).unwrap();
        let reserved = (prompt.len() + output.len() + 1) as u32;
        r.admit_with_prefix(id, seq, reserved, &a.blocks).unwrap();
        assert_eq!(r.prefix(id).unwrap(), a.cached());
        if image.is_some_and(|h| !h.is_empty()) {
            let positions = crate::mrope::MropePositions::prompt(prompt, &[image_grid(prompt)]).unwrap();
            r.set_rope(id, positions).unwrap();
        }
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(output);
        cache.finish_in(key, salt, image, &tokens, prompt.len(), r, id).unwrap();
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
                let admit = |cache: &mut RankCache, r: &mut Requests, k: u64| {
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
        let dir = std::env::temp_dir().join(format!("hy4-cache-{name}-{}", std::process::id()));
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
        // Counted as a host hit skipped for want of room; nothing was in flight to wait for.
        let c = cache.counters();
        assert_eq!((c.load_back_no_room, c.load_back_no_slot, c.load_back_skipped_tokens), (1, 0, 256));
        assert_eq!((c.load_back_backup_waits, c.load_back_backup_wait_ns), (0, 0));
        cache.release(2, &mut r).unwrap();
        r.pool_mut().tree_drop(&held).unwrap();
        assert_eq!(r.available_tokens(), 1024);
        r.check_cache_counts().unwrap();
    }

    /// A host hit whose room is held by a request that has just finished (its pages stay
    /// locked until their host copy lands): the load-back waits for that copy, evicts the
    /// pages it unlocked and loads the hit, in the same admission. The wait is counted, with
    /// its length.
    #[test]
    fn a_load_back_waits_for_the_backup_that_locks_its_room() {
        for bigram in [false, true] {
            let copier = Arc::new(MemoryCopier::default());
            copier.block_on_sync.store(true, Ordering::Relaxed);
            let mut r = requests(1024);
            let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, None))).unwrap();
            let a: Vec<u32> = (0..300).collect();
            let b: Vec<u32> = (1000..1300).collect();
            let (_, table_a) = run(&mut cache, &mut r, 1, &a, &[5]);
            cache.evict(1 << 20, &mut r).unwrap();
            // b finishes with its host copy in flight: its two pages stay locked.
            copier.hold.store(true, Ordering::Relaxed);
            run(&mut cache, &mut r, 2, &b, &[5]);
            assert!(cache.pending() > 0, "bigram={bigram}");
            // Hold every free block, as running requests would: only b's pages could make room.
            let free_pages = r.available_tokens() / PAGE as u32;
            assert_eq!(free_pages, 6, "bigram={bigram}");
            let held = r.pool_mut().tree_alloc(free_pages).unwrap();
            // The copy lands while the admission waits for it.
            let lands = Duration::from_millis(150);
            let slow = Arc::clone(&copier);
            let landing = std::thread::spawn(move || {
                std::thread::sleep(lands);
                slow.hold.store(false, Ordering::Relaxed);
            });
            let hit = cache.admit(3, None, &a, &mut r).unwrap();
            landing.join().unwrap();
            assert_eq!((hit.hit.device_len, hit.hit.host_len), (0, 256), "bigram={bigram}");
            let device = copier.device.lock().unwrap().clone();
            for (i, &block) in hit.blocks.iter().enumerate() {
                assert_eq!(device[&block], MemoryCopier::seed(table_a[i]), "bigram={bigram} page {i}");
            }
            let c = cache.counters();
            assert_eq!((c.load_back_backup_waits, c.load_back_backup_slow_waits), (1, 1), "bigram={bigram}");
            assert!(c.load_back_backup_wait_max_ns >= 100_000_000, "bigram={bigram}: {c:?}");
            assert_eq!(c.load_back_backup_wait_ns, c.load_back_backup_wait_max_ns, "bigram={bigram}");
            assert_eq!((c.load_back_no_room, c.load_back_no_slot, c.load_back_skipped_tokens), (0, 0, 0), "bigram={bigram}");
            cache.release(3, &mut r).unwrap();
            r.pool_mut().tree_drop(&held).unwrap();
            // b's copy landed before its pages went: it comes back from the host tier.
            let (again, _) = run(&mut cache, &mut r, 4, &b, &[5]);
            assert_eq!((again.hit.device_len, again.hit.host_len), (0, 256), "bigram={bigram}");
            assert_eq!(cache.held_locks(), 0);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 1024);
            r.check_cache_counts().unwrap();
        }
    }

    /// A host hit with no free page to load into takes the pages of other unlocked device nodes
    /// (whose host copies stay): the eviction frees exactly what the load-back needs, the
    /// loaded pages carry the hit's bytes, and the pool balances.
    #[test]
    fn a_host_hit_on_a_full_pool_reuses_evicted_device_pages() {
        for bigram in [false, true] {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(1024);
            let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, None))).unwrap();
            let a: Vec<u32> = (0..300).collect();
            let b: Vec<u32> = (1000..1300).collect();
            let (_, table_a) = run(&mut cache, &mut r, 1, &a, &[5]);
            cache.evict(1 << 20, &mut r).unwrap();
            run(&mut cache, &mut r, 2, &b, &[5]);
            // b's two pages are on the device; hold every free block, as running requests would.
            let free_pages = r.available_tokens() / PAGE as u32;
            assert_eq!(free_pages, 6, "bigram={bigram}");
            let held = r.pool_mut().tree_alloc(free_pages).unwrap();
            let hit = cache.admit(3, None, &a, &mut r).unwrap();
            assert_eq!((hit.hit.device_len, hit.hit.host_len), (0, 256), "bigram={bigram}");
            let device = copier.device.lock().unwrap().clone();
            for (i, &block) in hit.blocks.iter().enumerate() {
                assert_eq!(device[&block], MemoryCopier::seed(table_a[i]), "bigram={bigram} page {i}");
            }
            cache.release(3, &mut r).unwrap();
            r.pool_mut().tree_drop(&held).unwrap();
            // b went to the host tier and comes back from there.
            let (again, _) = run(&mut cache, &mut r, 4, &b, &[5]);
            assert_eq!((again.hit.device_len, again.hit.host_len), (0, 256), "bigram={bigram}");
            assert_eq!(cache.held_locks(), 0);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 1024);
            r.check_cache_counts().unwrap();
        }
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

    /// A retired request's pages with their host copy in flight stay locked: a request that needs
    /// the whole pool cannot be placed until the copy lands. The unchecked eviction before
    /// 2026-12-11 allocated anyway and failed with NOT_RESIDENT, which the service took for a
    /// fatal error (the worker exited); `make_room` says so instead, and once the copy lands the
    /// same request fits. With the device tier only, nothing is locked and it fits at once.
    #[test]
    fn a_request_waits_for_pages_whose_host_copy_is_in_flight() {
        for bigram in [false, true] {
            for host in [true, false] {
                let copier = Arc::new(MemoryCopier::default());
                copier.hold.store(true, Ordering::Relaxed);
                let mut r = requests(1024); // 8 pages
                let mut cache = RankCache::new(bigram, host.then(|| tier(&copier, 64, None))).unwrap();
                let first: Vec<u32> = (0..300).collect();
                run(&mut cache, &mut r, 1, &first, &[5]);
                // Two full pages went to the tree; their host copy is held, so they are locked.
                assert_eq!(r.available_tokens(), 1024 - 256, "bigram={bigram} host={host}");
                assert_eq!(cache.pending() > 0, host);
                let big: Vec<u32> = (10_000..10_900).collect();
                let a = cache.admit(2, None, &big, &mut r).unwrap();
                assert!(a.blocks.is_empty());
                if !host {
                    assert!(cache.make_room(1024, 0, &mut r).unwrap(), "bigram={bigram}: device pages evict");
                    r.admit_with_prefix(2, 16, 1024, &a.blocks).unwrap();
                    r.check_cache_counts().unwrap();
                    continue;
                }
                assert!(!cache.make_room(1024, 0, &mut r).unwrap(), "bigram={bigram}: locked pages counted free");
                // What the service did before: allocate anyway.
                let e = r.admit_with_prefix(2, 16, 1024, &a.blocks).unwrap_err();
                assert!(e.to_string().contains("NOT_RESIDENT"), "bigram={bigram}: {e}");
                // The request waits: its match is released, and the copy lands meanwhile.
                cache.release(2, &mut r).unwrap();
                copier.hold.store(false, Ordering::Relaxed);
                let deadline = Instant::now() + Duration::from_secs(5);
                while cache.pending() > 0 {
                    assert!(Instant::now() < deadline, "bigram={bigram}: the copy did not land");
                    cache.check_events(&mut r).unwrap();
                    std::thread::sleep(Duration::from_millis(1));
                }
                let a = cache.admit(2, None, &big, &mut r).unwrap();
                assert!(cache.make_room(1024, a.blocks.len(), &mut r).unwrap(), "bigram={bigram}");
                r.admit_with_prefix(2, 16, 1024, &a.blocks).unwrap();
                assert_eq!(r.available_tokens(), 0);
                r.check_cache_counts().unwrap();
            }
        }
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

    /// More host hits in one step than there are load-back slots, with copies that land at
    /// once (as a fast copy does): every one loads.
    #[test]
    fn every_host_hit_of_a_step_loads_when_the_copies_land() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1 << 16);
        let mut cache = RankCache::new(true, Some(tier(&copier, 256, None))).unwrap();
        let prompts: Vec<Vec<u32>> = (0..6u32).map(|k| (k * 1000..k * 1000 + 300).collect()).collect();
        for (k, p) in prompts.iter().enumerate() {
            run(&mut cache, &mut r, k as u64 + 1, p, &[5]);
        }
        cache.evict(1 << 20, &mut r).unwrap();
        for (k, p) in prompts.iter().enumerate() {
            let a = cache.admit(100 + k as u64, None, p, &mut r).unwrap();
            assert_eq!(a.hit.host_len, 256, "admission {k}");
        }
        for k in 0..prompts.len() {
            cache.release(100 + k as u64, &mut r).unwrap();
        }
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.counters().host_hit_tokens, 6 * 256);
        r.check_cache_counts().unwrap();
    }

    /// Load-backs still in flight (the GPU case): the step's first three host hits load, the
    /// fourth finds every slot busy and is a device miss, counted; once the copies land the
    /// slots free up again.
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
        let hits: Vec<u32> = (0..4).map(|k| cache.admit(100 + k as u64, None, &prompts[k], &mut r).unwrap().hit.host_len).collect();
        assert_eq!(hits, vec![256, 256, 256, 0]);
        let c = cache.counters();
        assert_eq!(c.host_load_slot_full, 1);
        assert_eq!((c.load_back_no_slot, c.load_back_no_room, c.load_back_skipped_tokens), (1, 0, 256));
        cache.release(103, &mut r).unwrap();
        copier.hold.store(false, Ordering::Relaxed);
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.admit(104, None, &prompts[4], &mut r).unwrap().hit.host_len, 256);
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

    // -- requests with an image (the image's content hash keys their pages) --------------

    /// The grid of the one image in a test prompt, from its pad count: [`image_prompt`]'s 6 x 3,
    /// or the 2 x 5 of a 64 x 128 image from `serve_vision::test_support::image_prompt`.
    fn image_grid(prompt: &[u32]) -> crate::mrope::ImageGrid {
        use crate::mrope::ImageGrid;
        match prompt.iter().filter(|&&t| t == crate::mrope::IMAGE_PAD).count() {
            18 => ImageGrid { rows: 6, cols: 3 },
            10 => ImageGrid { rows: 2, cols: 5 },
            n => panic!("no test grid for an image of {n} pads"),
        }
    }

    /// A prompt with one image: text, the image span, more text.
    fn image_prompt(first: u32) -> Vec<u32> {
        use crate::mrope::{IMAGE_END, IMAGE_PAD, IMAGE_START};
        let mut prompt: Vec<u32> = (first..first + 10).collect();
        prompt.push(IMAGE_START);
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 6 * 3));
        prompt.push(IMAGE_END);
        prompt.extend(20..300u32);
        prompt
    }

    /// Equal images share pages; a different image with the same tokens (the image pads are
    /// equal tokens whatever the pixels), a text request with the same tokens, and another
    /// salt never do.
    #[test]
    fn image_pages_match_only_the_same_image_in_the_same_salt() {
        for bigram in [false, true] {
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, None).unwrap();
            let prompt = image_prompt(0);
            let (a, b) = (Some("sha256:aaaa"), Some("sha256:bbbb"));
            assert_eq!(serve_in(&mut cache, &mut r, 1, None, a, 0, &prompt, &[5]), 0);
            assert_eq!(serve_in(&mut cache, &mut r, 2, None, a, 8, &prompt, &[5]), 256, "bigram={bigram}");
            assert_eq!(serve_in(&mut cache, &mut r, 3, None, b, 16, &prompt, &[5]), 0, "bigram={bigram}");
            assert_eq!(serve_in(&mut cache, &mut r, 4, None, None, 24, &prompt, &[5]), 0, "bigram={bigram}");
            assert_eq!(serve_in(&mut cache, &mut r, 5, Some("tenant-a"), a, 32, &prompt, &[5]), 0, "bigram={bigram}");
            // Each namespace now holds its own pages and hits them.
            assert_eq!(serve_in(&mut cache, &mut r, 6, None, b, 40, &prompt, &[5]), 256, "bigram={bigram}");
            assert_eq!(serve_in(&mut cache, &mut r, 7, None, None, 48, &prompt, &[5]), 256, "bigram={bigram}");
            assert_eq!(serve_in(&mut cache, &mut r, 8, Some("tenant-a"), a, 56, &prompt, &[5]), 256, "bigram={bigram}");
            // An empty hash is the text namespace (as an empty salt is the default one).
            assert_eq!(serve_in(&mut cache, &mut r, 9, None, Some(""), 64, &prompt, &[5]), 256, "bigram={bigram}");
            assert_eq!(cache.held_locks(), 0);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 8192);
            r.check_cache_counts().unwrap();
        }
    }

    /// An image request's pages go through the host tier in its image's namespace: after a
    /// device eviction the same image loads them back, another image does not.
    #[test]
    fn image_pages_come_back_from_the_host_tier_for_the_same_image_only() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let prompt = image_prompt(0);
        let (a, b) = (Some("sha256:aaaa"), Some("sha256:bbbb"));
        assert_eq!(serve_in(&mut cache, &mut r, 1, None, a, 0, &prompt, &[5]), 0);
        cache.evict(1 << 20, &mut r).unwrap();
        assert_eq!(serve_in(&mut cache, &mut r, 2, None, b, 8, &prompt, &[5]), 0);
        cache.evict(1 << 20, &mut r).unwrap();
        let id = 3u32;
        let hit = cache.admit_in(3, None, a, &prompt, &mut r).unwrap();
        assert_eq!((hit.hit.device_len, hit.hit.host_len), (0, 256));
        r.admit_with_prefix(id, 16, (prompt.len() + 2) as u32, &hit.blocks).unwrap();
        // As the worker admits it: the mRoPE positions on the host hit.
        r.set_rope(id, crate::mrope::MropePositions::prompt(&prompt, &[image_grid(&prompt)]).unwrap()).unwrap();
        let mut tokens = prompt.clone();
        tokens.push(5);
        cache.finish_in(3, None, a, &tokens, prompt.len(), &mut r, id).unwrap();
        unsafe { r.retire_quiescent(id, 16) }.unwrap();
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.held_locks(), 0);
        cache.evict(1 << 20, &mut r).unwrap();
        assert_eq!(r.available_tokens(), 8192);
        r.check_cache_counts().unwrap();
    }
    /// The worker's admission of an image request on a prefix hit, the path that took rank 1 down
    /// in G2 (12-03, testkit cache.image_prefix: "mRoPE positions are set once, before the first
    /// committed row and without a prefix hit"). The service's order (capacity_service): the
    /// match in the image's namespace, the admission with the hit's pages, the mRoPE positions,
    /// the encode; with the hit (256) ending inside the image's pads, past the image, and before
    /// it. The rest of the prompt is then planned and its embedding replaced as the forward does
    /// (`step_sequences`, `embedding_pieces`, `apply_pieces`), checked against references built
    /// from the sequence index alone: every row's rope position, and the tower's row
    /// `index - first_pad` on exactly the pad rows past the hit.
    #[test]
    fn an_image_request_hitting_its_prefix_sets_its_mrope_positions_and_copies_its_remaining_pads() {
        use crate::mrope::{MropePositions, IMAGE_PAD};
        use crate::serve_vision::test_support::{host_copy, image_prompt, job_of, vision_value, HostDevice};
        use crate::serve_vision::{apply_pieces, check_pieces, embedding_pieces, step_sequences, EncodeStage, VISION_ROW_ELEMS};
        use crate::serving_batch::{CollectiveMode, RequestPhase};
        let text_row = |t: u32, c: usize| (t as u16).wrapping_mul(3) ^ (c as u16);
        // text_len: the image's start token at text_len, its 10 pads from text_len + 1.
        for (text_len, cached_pads) in [(250u32, 5u32), (100, 10), (300, 0)] {
            let text: Vec<u32> = (1000..1000 + text_len).collect();
            let tail: Vec<u32> = (2000..2000 + 318 - text_len).collect();
            let (prompt, layout, frame) = image_prompt(&text, 64, 128, &tail, 3);
            let (s, pads, grid) = (layout.pads_begin(), layout.pads(), layout.grid());
            assert_eq!((s, pads, grid.rows, grid.cols, prompt.len()), (text_len + 1, 10, 2, 5, 330));
            let image = Some("sha256:aaaa");
            for bigram in [false, true] {
                // The rest of the prompt (74 rows) runs as one chunk.
                let mut r = requests_prefill(8192, 16, 128);
                let mut cache = RankCache::new(bigram, None).unwrap();
                assert_eq!(serve_in(&mut cache, &mut r, 1, None, image, 0, &prompt, &[5]), 0);
                // The second request with the same image: the service's admission.
                let (key, id, seq) = (2u64, 2u32, 8u64);
                let hit = cache.admit_in(key, None, image, &prompt, &mut r).unwrap();
                assert_eq!(hit.cached(), 256, "text_len {text_len} bigram {bigram}");
                r.admit_with_prefix(id, seq, prompt.len() as u32 + 2, &hit.blocks).unwrap();
                let positions = MropePositions::prompt(&prompt, &[grid]).unwrap();
                r.set_rope(id, positions.clone()).unwrap();
                assert!(r.set_rope(id, positions).is_err(), "set once");
                let job = job_of(&frame, &prompt);
                let patches = job.patches.clone();
                let mut stage = EncodeStage::new(HostDevice::new(4, 16)).unwrap();
                stage.submit(key, job).unwrap();
                stage.admitted(key, id).unwrap();
                stage.encode_next().unwrap().unwrap();
                // The rest of the prompt, one chunk from the hit.
                let rest = &prompt[256..];
                assert!(stage.chunk_ready(key, r.prefix(id).unwrap(), rest.len()));
                let chunks = [super::super::Chunk { request_id: id, tokens: rest, phase: RequestPhase::Extend }];
                let plan = r.plan(&chunks, CollectiveMode::Extend).unwrap();
                let rows = &plan.rows()[plan.rank_rows()[0].clone()];
                assert_eq!((rows.len(), rows[0].position), (rest.len(), 256));
                let pieces = embedding_pieces(&step_sequences(&plan, 0), &stage.spans());
                check_pieces(&pieces, rows.len()).unwrap();
                let mut embedding: Vec<u16> =
                    rows.iter().flat_map(|row| (0..VISION_ROW_ELEMS).map(move |c| text_row(row.token_id, c))).collect();
                apply_pieces(&pieces, |offset, src, bytes| {
                    host_copy(&mut embedding, offset, src, bytes);
                    Ok(())
                })
                .unwrap();
                let delta = i64::from(grid.rows.max(grid.cols)) - i64::from(grid.rows * grid.cols);
                let mut replaced = 0;
                for (i, row) in rows.iter().enumerate() {
                    let p = row.position;
                    let pad = (s..s + pads).contains(&p);
                    let want_rope = if p < s {
                        [p; 3]
                    } else if pad {
                        let k = p - s;
                        [s, s + k / grid.cols, s + k % grid.cols]
                    } else {
                        [(i64::from(p) + delta) as u32; 3]
                    };
                    assert_eq!(row.rope, want_rope, "text_len {text_len} position {p}");
                    for c in 0..VISION_ROW_ELEMS {
                        let want = if pad { vision_value(&patches, (p - s) as usize, c) } else { text_row(row.token_id, c) };
                        assert_eq!(embedding[i * VISION_ROW_ELEMS + c], want, "text_len {text_len} position {p} column {c}");
                    }
                    if pad {
                        assert_eq!(row.token_id, IMAGE_PAD);
                        replaced += 1;
                    }
                }
                assert_eq!(replaced, pads - cached_pads, "text_len {text_len}: the pads past the hit, each once");
                drop(plan);
                // A hit past the image frees its encode slot at once; otherwise the slot waits.
                let freed = stage.release_passed(|request| r.prefix(request)).unwrap();
                assert_eq!(freed, usize::from(256 >= s + pads), "text_len {text_len}");
                let mut tokens = prompt.clone();
                tokens.push(5);
                cache.finish_in(key, None, image, &tokens, prompt.len(), &mut r, id).unwrap();
                unsafe { r.retire_quiescent(id, seq) }.unwrap();
                stage.forget(key);
                cache.check_events(&mut r).unwrap();
                assert_eq!(cache.held_locks(), 0);
                cache.evict(1 << 20, &mut r).unwrap();
                assert_eq!(r.available_tokens(), 8192);
                r.check_cache_counts().unwrap();
            }
        }
    }
}
