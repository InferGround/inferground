//! The rank's cross-request prefix cache (the shared cache framework's V4.1-Flash row): one
//! `inferground_cache::cache::PrefixCache` per worker, components `[Full, State]`.
//!
//! - Full: 128-token pages of a cache page pool that the engine reserves outside the slots
//!   (its KV pages are addressed per slot, so a slot's pages cannot be shared): a hit copies
//!   the cached pages into the new request's slot, and a request that reaches its snapshot
//!   point copies its slot's pages into fresh cache pages. The tree's token slots are
//!   positions in that pool (`page * 128 + offset`).
//! - State: snapshot slots of the 20 producer layers' SWA rings (and the ratio-2 compressor
//!   rows), 1,415,040 B each, taken at the request's snapshot point.
//!
//! A hit is at most the last page boundary at or before `L - 144` (`geometry::cache_hit_cap`; the YOCO tail block is always
//! recomputed); the key is the prompt's first `match_key_len(L)` tokens; only the prefill
//! pages up to the snapshot point enter the tree. Every call runs on the worker's step
//! thread. Device copies are the engine's (`install` at the first prefill row of a hit,
//! `capture` after the dispatch that reached the snapshot point); this module only does
//! the bookkeeping, so it is the same for the engine and the CPU mock.
//!
//! Keys are tokens, not bigrams: what is cached (the target model's KV pages and producer
//! rings) depends only on the tokens before the cut. The DSpark draft's own SWA is not
//! cached (a hit only lowers the first steps' acceptance), so no cached state saw the token
//! after the cut, the reason GLM53 needs bigram keys.
//!
//! With a host tier ([`RankPrefixCache::with_host`]) the tree writes every node through to
//! host memory as it enters (`WritePolicy::WriteThrough`), device eviction demotes nodes to
//! the host, and a host hit loads the pages and the snapshot back into free cache pages and a
//! free snapshot slot before the install reads them (`load_back`: the model stream waits for
//! the load). Pages and slots are only bookkeeping here; the copies are the engine's
//! (`host_tier::PageCopier`).
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use inferground_cache::cache::{CacheConfig, CacheCounters, LocalOnly, PrefixCache, RequestCacheState, StateSnapshot};
use inferground_cache::hicache::{
    DeviceKvAllocator, DevicePoolHooks, HiCacheController, HostPoolEntry, HostPoolGeometry, HostPoolGroup, HostSlotAllocator,
    StateSlotOps, TransferDirection, WritePolicy,
};
use inferground_cache::page_key::Namespace;
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::spec::{PoolName, TreeComponent};

use crate::cache_spec::{match_key_len, swa_snapshot_bytes};
use crate::geometry::{snapshot_point, PAGE_TOKENS, YOCO_KEEP};
use crate::host_tier::{HostTier, HostTierBackend, RankL2};

const PAGE: usize = PAGE_TOKENS as usize;

fn error(value: impl std::fmt::Display) -> String {
    format!("prefix cache: {value}")
}

/// Free lists of the cache page pool and the snapshot slots. The tree frees through it
/// (duplicates, evictions); capture takes pages and slots from it.
pub struct CachePool {
    pages: Mutex<FreePages>,
    slots: Mutex<Vec<u32>>,
}

/// The free cache pages, kept as SGLang's paged allocator keeps them when its pages are
/// copied (`need_sort`): freed pages wait unsorted in `staged`; a take that `sorted` cannot
/// serve first merges them in and sorts, and every take hands out the lowest free ids in
/// ascending order. Installs and captures copy runs of consecutive pages as one copy each, so
/// pages that come back in order (rather than one run per page) keep those copies few.
#[derive(Default)]
struct FreePages {
    /// Descending, so the lowest ids are at the end.
    sorted: Vec<u32>,
    staged: Vec<u32>,
}

impl FreePages {
    fn take(&mut self, n: usize) -> Option<Vec<u32>> {
        if n > self.sorted.len() && !self.staged.is_empty() {
            self.sorted.append(&mut self.staged);
            self.sorted.sort_unstable_by(|a, b| b.cmp(a));
        }
        let len = self.sorted.len();
        (len >= n).then(|| self.sorted.split_off(len - n).into_iter().rev().collect())
    }

    fn len(&self) -> usize {
        self.sorted.len() + self.staged.len()
    }
}

impl CachePool {
    fn new(pages: u32, slots: u32) -> Self {
        // Pop from the end, so the lowest ids go first.
        Self {
            pages: Mutex::new(FreePages { sorted: (0..pages).rev().collect(), staged: Vec::new() }),
            slots: Mutex::new((0..slots).rev().collect()),
        }
    }

    fn take_pages(&self, n: usize) -> Option<Vec<u32>> {
        self.pages.lock().unwrap_or_else(|e| e.into_inner()).take(n)
    }

    fn put_pages(&self, pages: impl IntoIterator<Item = u32>) {
        self.pages.lock().unwrap_or_else(|e| e.into_inner()).staged.extend(pages);
    }

    fn free_pages(&self) -> usize {
        self.pages.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn free_slots(&self) -> usize {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl DeviceKvAllocator<RankL2> for CachePool {
    /// The destination pages of a host load-back (whole pages: the tree loads whole nodes).
    fn alloc(&self, n: usize) -> Option<Tensor> {
        if !n.is_multiple_of(PAGE) {
            return None;
        }
        self.take_pages(n / PAGE).map(|pages| slots_of(&pages))
    }
    fn free(&self, indices: &Tensor) {
        let mut pages: Vec<u32> = indices.iter().filter(|s| *s as usize % PAGE == 0).map(|s| s / PAGE as u32).collect();
        pages.dedup();
        self.put_pages(pages);
    }
    fn available_size(&self) -> usize {
        self.free_pages() * PAGE
    }
    /// No fence needed: the tree frees a page only after the copies that use it retired
    /// (a write-through's node is pinned until `check_events` sees its event; a load-back's
    /// destination belongs to the hit until `finish`), and installs and captures, which reuse
    /// freed pages, run on the model stream that every backup's start event is recorded on.
    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &crate::host_tier::Opaque) {}
    fn state_ops(&self) -> Option<&dyn StateSlotOps> {
        Some(self)
    }
}

impl StateSlotOps for CachePool {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let mut free = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let len = free.len();
        (len >= n).then(|| Tensor::from_slice(&free.split_off(len - n)))
    }
    fn free(&self, slots: &Tensor) {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).extend(slots.iter());
    }
    fn available_size(&self) -> usize {
        self.free_slots()
    }
}

/// The token slots of whole cache pages, in order.
fn slots_of(pages: &[u32]) -> Tensor {
    let slots: Vec<u32> = pages.iter().flat_map(|&p| (0..PAGE as u32).map(move |i| p * PAGE as u32 + i)).collect();
    Tensor::from_slice(&slots)
}

/// The cache pages of page-aligned token slots.
fn pages_of(slots: &[u32]) -> Result<Vec<u32>, String> {
    if !slots.len().is_multiple_of(PAGE) {
        return Err(error("a hit is not whole pages"));
    }
    slots
        .chunks(PAGE)
        .map(|page| {
            let first = page[0] / PAGE as u32;
            let whole = page.iter().enumerate().all(|(i, &s)| s == first * PAGE as u32 + i as u32);
            if whole { Ok(first) } else { Err(error("a cached page is not one pool page")) }
        })
        .collect()
}

fn namespace(salt: Option<&str>) -> Namespace<'_> {
    Namespace { extra_key: None, cache_salt: salt.filter(|s| !s.is_empty()) }
}

/// Device bytes of one cache page in the engine's page format (every KV source layer's
/// main-KV block and index-K block of 128 tokens), as the engine reports it at start-up, with
/// the interleaved index-K pages (114,048 B each).
pub const PAGE_BYTES_INTERLEAVED: u64 = 548_352;
/// The same with compact index-K pages (each source layer's rows of 64 B values then their 4 B
/// scales, nothing after them: 8,704 B on the ratio-1 layer, 4,352 B on the three ratio-2 ones).
pub const PAGE_BYTES_COMPACT: u64 = 113_920;
/// The engine variable that selects the index-K page layout (`1`, unset or empty: compact, the
/// default; `0`: interleaved). Each worker inherits it from the frontend, so both size the cache
/// tiers alike.
pub const INDEX_K_COMPACT_ENV: &str = "DS41F_INDEX_K_COMPACT";

/// The index-K layout a value of [`INDEX_K_COMPACT_ENV`] selects (the engine refuses others).
pub fn index_k_compact_from(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("" | "1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("{INDEX_K_COMPACT_ENV} must be 0 or 1, not {other:?}")),
    }
}

/// Bytes of one cache page with compact or interleaved index-K pages.
pub const fn page_bytes_of(compact: bool) -> u64 {
    if compact { PAGE_BYTES_COMPACT } else { PAGE_BYTES_INTERLEAVED }
}

/// Bytes of one cache page in this process' engine layout (an unknown value of
/// [`INDEX_K_COMPACT_ENV`] counts as compact here: `launch` refuses it before any worker starts).
pub fn page_bytes() -> u64 {
    page_bytes_of(index_k_compact_from(std::env::var(INDEX_K_COMPACT_ENV).ok().as_deref()).unwrap_or(true))
}

/// Cache pages per snapshot slot when a byte budget is split between them: a cached prefix
/// holds one snapshot slot and `point / 128` pages, so 16 pages is a 2,048-token prefix on
/// average (more pages per prefix only leave slots short, fewer leave pages unused).
pub const PAGES_PER_STATE_SLOT: u64 = 16;

/// `[scheduler] prefix_cache_mb` as cache pages of `page_bytes` and snapshot slots (`None` for
/// 0: no cache).
pub fn size_for_mb(mb: u64, page_bytes: u64) -> Option<(u32, u32)> {
    let unit = PAGES_PER_STATE_SLOT * page_bytes + swa_snapshot_bytes();
    let units = (mb << 20) / unit;
    (units > 0).then(|| ((units * PAGES_PER_STATE_SLOT) as u32, units as u32))
}

/// What admission gives the engine for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admission {
    /// Leading prompt tokens served from the cache (a multiple of 128; 0 on a miss).
    pub hit: usize,
    /// The cache pages of the hit (`hit / 128`) and the snapshot slot at its end, for the
    /// engine's install before the request's first prefill row.
    pub pages: Vec<u32>,
    pub state_slot: Option<u32>,
    /// Where the request's prefill must end a dispatch so that its pages and rings can be
    /// captured (`None` when there is nothing to add past the hit).
    pub snapshot_point: Option<usize>,
    /// The tree's full KV matches past the hit up to here (a multiple of 128, past the hit and
    /// before `snapshot_point`) with no snapshot to resume from: a capture here instead lets the
    /// next prompt that shares this prefix hit it (upstream `mamba_branching_seqlen`). `None`
    /// when there is no such point.
    pub branch_point: Option<usize>,
}

/// Where a capture writes: fresh cache pages for `[hit, point)` and a snapshot slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capture {
    pub point: usize,
    /// The hit's pages (already in the tree) then the new ones; the engine copies the slot's
    /// pages `[hit / 128, point / 128)` into `pages[hit / 128..]`.
    pub pages: Vec<u32>,
    pub hit: usize,
    pub state_slot: u32,
}

struct Entry {
    salt: Option<String>,
    prompt: Vec<u32>,
    state: RequestCacheState,
    hit_pages: Vec<u32>,
    capture: Option<Capture>,
}

/// The shape of a host tier (`with_host`).
struct HostShape {
    pages: u32,
    state_slots: u32,
}

/// The disk tier keeps this much of its filesystem free.
const DISK_MIN_FREE_BYTES: u64 = 1 << 30;
/// The file label of the snapshot pool on the disk tier.
const STATE_FILE_LABEL: &str = "state";
/// How long admission waits for a disk prefetch (a stuck disk only costs the hit).
const PREFETCH_WAIT: Duration = Duration::from_secs(30);

/// How long a flush waits for copies in flight.
pub const FLUSH_WAIT: Duration = Duration::from_secs(5);

/// A rank's answer to a flush of the host tier alone when it has none: its pin failed at
/// start-up and it runs on the device tier alone. The front end names these ranks.
pub const NO_HOST_TIER: &str = "runs without a host tier (pinning host memory failed)";

fn cache_config(write_policy: Option<WritePolicy>) -> CacheConfig {
    CacheConfig {
        page_size: PAGE,
        components: vec![TreeComponent::Full, TreeComponent::State { slot_bytes: swa_snapshot_bytes() }],
        sidecars: Vec::new(),
        eviction_policy: "lru".into(),
        write_policy,
    }
}

/// The text vocabulary (129,280): image span ids (vocab + 1, vocab + 2) are past it.
const TEXT_VOCAB: u32 = 129_280;

/// One rank's prefix cache.
pub struct RankPrefixCache {
    cache: PrefixCache<Vec<i64>, RankL2, CachePool, LocalOnly>,
    pool: Arc<CachePool>,
    entries: HashMap<u64, Entry>,
    /// Every admitted request's namespace until it finishes (its entry leaves at a prompt
    /// capture's commit; its generated tokens are cached later, in the same namespace).
    salts: HashMap<u64, Option<String>>,
    /// Reserved generated-token captures, until committed or abandoned.
    generated: HashMap<u64, Entry>,
    /// A host tier is attached.
    host: bool,
    /// A disk tier is attached.
    storage: bool,
    /// What the matches of `reserve_continued` added to the cache's match counters: a
    /// request's own prefix matched again, not a hit of its own, so the counters leave it out.
    rematched: Rematched,
    /// Prompt tokens of the admitted requests, each whole and once (vLLM's prefix-cache queries;
    /// the cache's own `match_input_tokens` counts the matched keys, which are shorter).
    queried_tokens: u64,
}

/// The match counters of the continued captures' second matches (`RankPrefixCache::rematched`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Rematched {
    requests: u64,
    input_tokens: u64,
    device_tokens: u64,
    host_tokens: u64,
}

/// What a tiered flush did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushOutcome {
    /// Tokens evicted from the device and the host tier.
    Flushed { device: usize, host: usize },
    /// Copies still in flight after the wait: nothing was evicted (the front end asks again).
    Busy { write_throughs: usize, backups: usize },
}

/// Load-backs in flight at most (the framework's `LayerDoneCounter` rotates three event sets).
const MAX_LOADS_IN_FLIGHT: usize = 2;
/// How long admission waits for an earlier load-back's event set to come free.
const LOAD_SLOT_WAIT: Duration = Duration::from_secs(30);

impl RankPrefixCache {
    /// A device-only cache over `pages` pool pages and `state_slots` snapshot slots.
    pub fn new(pages: u32, state_slots: u32) -> Result<Self, String> {
        let pool = Arc::new(CachePool::new(pages, state_slots));
        let cache = PrefixCache::new(cache_config(None), Arc::clone(&pool), None, LocalOnly).map_err(error)?;
        Ok(Self { cache, pool, entries: HashMap::new(), salts: HashMap::new(), generated: HashMap::new(), host: false, storage: false, rematched: Rematched::default(), queried_tokens: 0 })
    }

    /// A cache with a write-through host tier of `host.pages` pages and `host.state_slots`
    /// snapshot slots behind the device pool.
    pub fn with_host(pages: u32, state_slots: u32, host: HostTier) -> Result<Self, String> {
        let HostTier { pages: host_pages, state_slots: host_slots, page_bytes, copier, disk } = host;
        let host = HostShape { pages: host_pages, state_slots: host_slots };
        let pool = Arc::new(CachePool::new(pages, state_slots));
        if host.pages == 0 || host.state_slots == 0 {
            return Err(error("a host tier needs pages and snapshot slots"));
        }
        let anchor = HostPoolEntry {
            name: PoolName::Kv,
            allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(
                host.pages as usize,
                PAGE,
                (page_bytes as usize).div_ceil(PAGE),
            )))),
            size_per_token: (page_bytes as usize).div_ceil(PAGE),
            layer_mapper: None,
            host_evict: None,
            device: None,
            packed_draft_depths: 0,
        };
        let (a, f) = (Arc::clone(&pool), Arc::clone(&pool));
        let states = HostPoolEntry {
            name: PoolName::Mamba,
            allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(
                host.state_slots as usize,
                1,
                swa_snapshot_bytes() as usize,
            )))),
            size_per_token: swa_snapshot_bytes() as usize,
            layer_mapper: None,
            host_evict: None,
            device: Some(DevicePoolHooks {
                alloc: Box::new(move |n| StateSlotOps::alloc(a.as_ref(), n)),
                free: Box::new(move |t| StateSlotOps::free(f.as_ref(), t)),
                evict: None,
            }),
            packed_draft_depths: 0,
        };
        // One transfer layer: a load-back moves every region of its pages at once.
        let controller = HiCacheController::new(
            Arc::new(HostTierBackend::new(copier)),
            Arc::clone(&pool),
            HostPoolGroup::new(anchor, vec![states]),
            PAGE,
            1,
            WritePolicy::WriteThrough,
            false,
        );
        let mut cache = PrefixCache::new(cache_config(Some(WritePolicy::WriteThrough)), Arc::clone(&pool), Some(controller), LocalOnly)
            .map_err(error)?;
        let mut storage = false;
        if let Some(disk) = disk {
            use inferground_cache::storage::{EvictionConfig, FileBackend, FileStorageConfig};
            let files = FileBackend::open(FileStorageConfig {
                dir: disk.dir.clone(),
                format_tag: disk.format_tag.clone(),
                eviction: EvictionConfig { max_size_bytes: disk.bytes, min_free_bytes: DISK_MIN_FREE_BYTES, ..EvictionConfig::default() },
            });
            match files {
                Ok(files) => {
                    cache = cache
                        .with_storage(
                            Arc::new(files),
                            disk.host_io,
                            inferground_cache::cache::StorageConfig::default(),
                            &[(PoolName::Mamba, STATE_FILE_LABEL.to_string())],
                        )
                        .map_err(error)?;
                    storage = true;
                }
                // An unusable directory degrades to the memory tiers.
                Err(failure) => eprintln!("dsv41f prefix cache: DISK_TIER off ({}: {failure}); the memory tiers run alone", disk.dir.display()),
            }
        }
        Ok(Self { cache, pool, entries: HashMap::new(), salts: HashMap::new(), generated: HashMap::new(), host: true, storage, rematched: Rematched::default(), queried_tokens: 0 })
    }

    /// Issue the queued load-backs and make the model stream wait for them (the install of a
    /// host hit reads the loaded pages and snapshot on that stream). At most
    /// [`MAX_LOADS_IN_FLIGHT`] earlier load-backs stay in flight: the framework rotates three
    /// event sets and a fourth load-back would reuse one still in use.
    fn load_back(&mut self) -> Result<(), String> {
        let deadline = Instant::now() + LOAD_SLOT_WAIT;
        loop {
            self.cache.check_events().map_err(error)?;
            let in_flight = self.cache.controller().map_or(0, |c| c.load_acks_in_flight());
            if in_flight <= MAX_LOADS_IN_FLIGHT {
                break;
            }
            if Instant::now() >= deadline {
                return Err(error(format!("{in_flight} host load-backs still in flight after {} s", LOAD_SLOT_WAIT.as_secs())));
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        if let Some(index) = self.cache.start_loading().map_err(error)? {
            let counter = self.cache.controller().ok_or_else(|| error("a load-back with no host tier"))?.layer_done_counter();
            counter.set_consumer(index);
            counter.wait_until(0);
        }
        Ok(())
    }

    /// Prefetch the key from the disk tier into the host tier and wait for it, at most
    /// [`PREFETCH_WAIT`]; a prefetch that does not finish is cancelled (a miss, never an error).
    fn prefetch_from_storage(&mut self, key: &[u32], salt: Option<&str>) -> Result<(), String> {
        use inferground_cache::cache::PrefetchStatus;
        let Some(id) = self.cache.prefetch(key, namespace(salt)).map_err(error)? else { return Ok(()) };
        let deadline = Instant::now() + PREFETCH_WAIT;
        loop {
            if let PrefetchStatus::Done { .. } = self.cache.poll_prefetch(id).map_err(error)? {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return self.cache.cancel_prefetch(id).map_err(error);
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Whether a disk tier is attached.
    pub fn has_storage(&self) -> bool {
        self.storage
    }

    /// Retire finished copies (write-throughs, load-backs): every scheduler step, also on an
    /// idle rank while copies are in flight. Nothing is freed or unlocked without it.
    pub fn tick(&mut self) -> Result<(), String> {
        if self.host {
            self.cache.check_events().map_err(error)?;
        }
        Ok(())
    }

    /// Copies still in flight (write-throughs, disk backups): a rank with any keeps ticking.
    pub fn copies_in_flight(&self) -> usize {
        self.cache.pending_write_throughs() + self.cache.pending_storage_backups() + self.cache.pending_load_backs()
    }

    /// The cache's counters (hits per tier, backups, load-backs), without the second matches of
    /// the continued captures.
    pub fn counters(&self) -> CacheCounters {
        let mut c = self.cache.counters().clone();
        let r = self.rematched;
        c.match_requests = c.match_requests.saturating_sub(r.requests);
        c.match_input_tokens = c.match_input_tokens.saturating_sub(r.input_tokens);
        c.cached_tokens_device = c.cached_tokens_device.saturating_sub(r.device_tokens);
        c.cached_tokens_host = c.cached_tokens_host.saturating_sub(r.host_tokens);
        c
    }

    /// Whether a host tier is attached.
    pub fn has_host(&self) -> bool {
        self.host
    }

    /// The counters `/metrics` exports.
    pub fn tier_counters(&self) -> crate::ipc::CacheTierCounters {
        let c = self.counters();
        crate::ipc::CacheTierCounters {
            queried_tokens: self.queried_tokens,
            device_hit_tokens: c.cached_tokens_device,
            host_hit_tokens: c.cached_tokens_host,
            host_backup_tokens: c.backup_tokens,
            host_backup_bytes: c.backup_bytes,
            host_load_back_bytes: c.load_back_bytes,
            disk_prefetched_tokens: c.prefetched_tokens,
            disk_prefetch_unfulfilled_tokens: c.storage_prefetch_unfulfilled_tokens,
            disk_backup_pages: c.storage_backup_pages,
        }
    }

    /// [`flush_tiers`](Self::flush_tiers) as the worker answers `/flush_cache`. A rank without a
    /// host tier (its pin failed: start-up degraded it to the device tier) flushes what it has:
    /// `all` flushes its device tier, the host tier alone answers [`NO_HOST_TIER`]. Copies still
    /// in flight answer `busy`.
    pub fn flush_tiers_answer(&mut self, device: bool, host: bool) -> Result<(), String> {
        if host && !self.host && !device {
            return Err(NO_HOST_TIER.into());
        }
        match self.flush_tiers(device, host && self.host, FLUSH_WAIT)? {
            FlushOutcome::Flushed { .. } => Ok(()),
            FlushOutcome::Busy { write_throughs, backups } => Err(format!(
                "{}: {write_throughs} host backups and {backups} disk backups in flight",
                inferground_backend::FLUSH_BUSY_PREFIX
            )),
        }
    }

    /// Match a new request's prompt (`rid` must not be admitted already). A prompt with
    /// images (ids past the text vocabulary) uses the cache only for its text before the first
    /// image: the hit and the snapshot point stay at or below the last page boundary at or
    /// before the first image span, because an image's expanded ids are the same for every
    /// image of one size (the key cannot tell two images apart).
    pub fn admit(&mut self, rid: u64, prompt: &[u32], salt: Option<&str>) -> Result<Admission, String> {
        if self.entries.contains_key(&rid) {
            return Err(error("a request is admitted twice"));
        }
        let len = prompt.len() as u32;
        let image_floor = prompt.iter().position(|&id| id >= TEXT_VOCAB).map(|first| first as u32 / PAGE_TOKENS * PAGE_TOKENS);
        let cap = |limit: u32| image_floor.map_or(limit, |floor| limit.min(floor));
        let key_len = match_key_len(len).map(|key| cap(key - 1)).filter(|&limit| limit > 0).map(|limit| limit + 1);
        let (state, hit_pages, state_slot, hit, branching) = match key_len {
            Some(key) => {
                // Disk tier: bring the uncached part from disk into the host tier first, so
                // the match below hits it there (waits here, within PREFETCH_WAIT).
                if self.storage {
                    self.prefetch_from_storage(&prompt[..key as usize], salt)?;
                }
                // A host hit loads into free cache pages: the match makes room for its host
                // part itself, after locking the matched path (the framework's load-back evicts
                // the shortfall and skips the load when even that cannot make room). Making room
                // for the whole key first demoted device nodes the match could hit, and with a
                // key past the pool (a long prompt on the 1M default) emptied the device tier.
                let matched = self.cache.match_prefix(&prompt[..key as usize], namespace(salt)).map_err(error)?;
                if matched.hit.host_len != 0 && !self.host {
                    return Err(error("the cache matched a tier it does not have"));
                }
                if matched.hit.host_len != 0 {
                    self.load_back()?;
                }
                let pages = pages_of(&matched.device_indices.to_vec())?;
                let hit = (matched.hit.device_len + matched.hit.host_len) as usize;
                if pages.len() * PAGE != hit {
                    return Err(error(format!("a hit of {hit} tokens came with {} pages", pages.len())));
                }
                let branching = matched.state_branching_seqlen;
                (matched.cache_state(), pages, matched.state_slot.filter(|_| hit > 0), hit, branching)
            }
            None => (RequestCacheState::default(), Vec::new(), None, 0, None),
        };
        let point = snapshot_point(len, YOCO_KEEP).map(|p| cap(p) as usize).filter(|&p| p > hit);
        let branch_point = branching
            .map(|b| cap(b as u32) as usize / PAGE * PAGE)
            .filter(|&b| b > hit && point.is_some_and(|p| b < p));
        self.entries.insert(rid, Entry { salt: salt.map(str::to_owned), prompt: prompt.to_vec(), state, hit_pages: hit_pages.clone(), capture: None });
        self.salts.insert(rid, salt.map(str::to_owned));
        self.queried_tokens += prompt.len() as u64;
        Ok(Admission { hit, pages: hit_pages, state_slot, snapshot_point: point, branch_point })
    }

    /// Free pool pages for `tokens` (whole pages), evicting cached prefixes no request holds if
    /// the pool is short. False, and nothing evicted, when the free pages and every evictable
    /// prefix together cannot hold them: a prefix past that (a long prompt on the 1M default,
    /// 215K tokens past a 1 GiB pool) is not cached, and evicting first emptied the tree for
    /// nothing.
    fn make_room(&mut self, tokens: usize) -> Result<bool, String> {
        let (need, free) = (tokens / PAGE, self.pool.free_pages());
        if free >= need {
            return Ok(true);
        }
        let (evictable, _) = self.cache.device_sizes();
        if free + evictable / PAGE < need {
            return Ok(false);
        }
        self.cache.evict_for_alloc((need - free) * PAGE).map_err(error)?;
        Ok(self.pool.free_pages() >= need)
    }

    /// The request reached its snapshot point: cache pages for `[hit, point)` and a snapshot
    /// slot, evicting cached prefixes if the pool is short. `None` (nothing captured, the
    /// request simply does not enter the tree) when even eviction cannot make room.
    pub fn reserve_capture(&mut self, rid: u64, point: usize) -> Result<Option<Capture>, String> {
        let entry = self.entries.get(&rid).ok_or_else(|| error("capture for an unknown (or already committed) request"))?;
        if entry.capture.is_some() {
            return Err(error("a second capture"));
        }
        // The tree inserts the snapshot's tokens cut down to whole pages but keeps the
        // snapshot itself: a point off a page would hang the ring state of `point` on the node
        // of `floor(point / 128) * 128`, and a later hit would install the wrong state without
        // any error (oss-cache). The snapshot point is the hit cap, a page multiple.
        if !point.is_multiple_of(PAGE) {
            return Err(error(format!("snapshot point {point} is not a multiple of {PAGE}")));
        }
        let hit = entry.hit_pages.len() * PAGE;
        if point <= hit {
            return Ok(None);
        }
        if !self.make_room(point - hit)? {
            return Ok(None);
        }
        let Some(fresh) = self.pool.take_pages((point - hit) / PAGE) else { return Ok(None) };
        let Some(state_slot) = self.cache.alloc_state_slot().map_err(error)? else {
            self.pool.put_pages(fresh);
            return Ok(None);
        };
        let entry = self.entries.get_mut(&rid).expect("looked up above");
        let mut pages = entry.hit_pages.clone();
        pages.extend(fresh);
        let capture = Capture { point, pages, hit, state_slot };
        entry.capture = Some(capture.clone());
        Ok(Some(capture))
    }

    /// The engine queued the request's capture (`capture_prefix` succeeded): its pages and
    /// snapshot enter the tree now, while the request still decodes, so a request with the same
    /// prefix hits from here on instead of capturing a second copy (oss-cache, 11-22). Sound
    /// because both are private copies the request never reads again, and because every device
    /// access to them is ordered on the one model stream: an install that a later hit queues
    /// reads them after the capture's copies completed, and a later capture that reuses an
    /// evicted page writes it after them. The request's own hit lock is released here (its
    /// install ran before its first prefill row). The entry leaves: `finish` is then a no-op
    /// and a second `reserve_capture` for the request is refused.
    pub fn commit_capture(&mut self, rid: u64) -> Result<(), String> {
        match self.entries.get(&rid) {
            Some(entry) if entry.capture.is_some() => {
                let entry = self.entries.remove(&rid).expect("looked up above");
                self.insert_entry(entry)
            }
            _ => Err(error("commit without a reserved capture")),
        }
    }

    /// Branch point: the request's capture at `branch` was committed (its entry left); reserve
    /// its next capture at `point`, its prompt's own snapshot point, on top of the tree's prefix
    /// at `branch`. The prompt is matched again up to `branch`: the hit must reach it (a
    /// snapshot there), whoever's pages they are (another request that branched at the same
    /// place may have committed first, and the tree kept its pages). The engine then copies only
    /// `[branch, point)` (`capture_prefix_past`), never into those pages. `None`: not cached past
    /// the branch point (the match fell short, an image id in the prompt, or no room).
    pub fn reserve_continued(&mut self, rid: u64, prompt: &[u32], branch: usize, point: usize) -> Result<Option<Capture>, String> {
        if self.entries.contains_key(&rid) {
            return Err(error("a continued capture before the request's first capture was committed"));
        }
        let Some(salt) = self.salts.get(&rid).cloned() else {
            return Err(error("a continued capture of a request that is not admitted"));
        };
        if branch == 0 || !branch.is_multiple_of(PAGE) || branch >= point || point > prompt.len() {
            return Err(error(format!("a continued capture from {branch} to {point} of a {}-token prompt", prompt.len())));
        }
        if prompt[..point].iter().any(|&id| id >= TEXT_VOCAB) {
            return Ok(None);
        }
        let matched = self.cache.match_prefix(&prompt[..branch + 1], namespace(salt.as_deref())).map_err(error)?;
        self.rematched.requests += 1;
        self.rematched.input_tokens += branch as u64 + 1;
        self.rematched.device_tokens += u64::from(matched.hit.device_len);
        self.rematched.host_tokens += u64::from(matched.hit.host_len);
        if matched.hit.host_len != 0 {
            if !self.host {
                return Err(error("the cache matched a tier it does not have"));
            }
            self.load_back()?;
        }
        let pages = pages_of(&matched.device_indices.to_vec())?;
        let hit = (matched.hit.device_len + matched.hit.host_len) as usize;
        let entry = Entry { salt, prompt: prompt.to_vec(), state: matched.cache_state(), hit_pages: pages, capture: None };
        if hit != branch || entry.hit_pages.len() * PAGE != hit {
            // Evicted meanwhile: the match's lock goes back at once.
            return self.insert_entry(entry).map(|()| None);
        }
        self.entries.insert(rid, entry);
        self.reserve_capture(rid, point)
    }

    /// The request retired (or was stopped): its capture, if the engine completed one and it
    /// was not committed yet, enters the tree; anything else of it is released. Idempotent per
    /// request.
    pub fn finish(&mut self, rid: u64) -> Result<(), String> {
        // A generated-token capture never committed or abandoned is given back.
        self.abandon_generated(rid)?;
        self.salts.remove(&rid);
        let Some(entry) = self.entries.remove(&rid) else { return Ok(()) };
        self.insert_entry(entry)
    }

    /// A request's capture enters the tree (its lock is released), or without one its lock goes.
    fn insert_entry(&mut self, mut entry: Entry) -> Result<(), String> {
        let Some(capture) = entry.capture.take() else {
            if let Some(lock) = entry.state.lock.take() {
                self.cache.release(lock).map_err(error)?;
            }
            return Ok(());
        };
        // The tree inserts whole pages but hangs the snapshot as given (see reserve_capture).
        assert!(capture.point.is_multiple_of(PAGE), "snapshot point {} is not a multiple of {PAGE}", capture.point);
        entry.state.state_snapshot = Some(StateSnapshot { tokens: capture.point, slot: capture.state_slot });
        let tokens = &entry.prompt[..capture.point];
        let slots = slots_of(&capture.pages);
        let done = self
            .cache
            .cache_finished(tokens, &slots, entry.prompt.len(), namespace(entry.salt.as_deref()), &mut entry.state)
            .map_err(error)?;
        // The caller (this module) frees what the tree did not take.
        let rest = pages_of(&slots.to_vec()[done.free_from.next_multiple_of(PAGE).min(capture.point)..])?;
        self.pool.put_pages(rest);
        Ok(())
    }

    /// Generated tokens: `tokens` (the request's prompt and committed output up to a
    /// 128-aligned point the engine staged) are captured as one new prefix, on top of the
    /// deepest prefix of them the tree holds on the device (the request's own prompt capture,
    /// committed while it decoded, or another request's of the same tokens): fresh pages for
    /// `[hit, point)` and a snapshot slot, and the engine copies only those pages and the staged
    /// rings ([`Capture::hit`]). Copying the whole prefix again cost the retiring rank about
    /// 18 ms of host time per 100K tokens (one batched copy per page and pool), and its room
    /// evicted as many cached pages, most of them freed again as duplicates at the commit. The
    /// matched prefix stays locked until the commit or the abandon. As for a continued capture,
    /// a match that reaches the host tier loads that part back first, and the second match is
    /// left out of the hit counters. `None`: not cached (no room, an image token in the prefix,
    /// or a match whose pages do not cover it). Refused for a request that is not admitted or
    /// already has one reserved.
    pub fn reserve_generated(&mut self, rid: u64, tokens: &[u32]) -> Result<Option<Capture>, String> {
        let Some(salt) = self.salts.get(&rid).cloned() else {
            return Err(error("generated tokens of a request that is not admitted"));
        };
        if self.generated.contains_key(&rid) {
            return Err(error("a second generated-token capture"));
        }
        let point = tokens.len();
        if point == 0 || !point.is_multiple_of(PAGE) {
            return Err(error(format!("generated-token point {point} is not a nonzero multiple of {PAGE}")));
        }
        if tokens.iter().any(|&id| id >= TEXT_VOCAB) {
            return Ok(None);
        }
        let matched = self.cache.match_prefix(tokens, namespace(salt.as_deref())).map_err(error)?;
        self.rematched.requests += 1;
        self.rematched.input_tokens += point as u64;
        self.rematched.device_tokens += u64::from(matched.hit.device_len);
        self.rematched.host_tokens += u64::from(matched.hit.host_len);
        let hit = (matched.hit.device_len + matched.hit.host_len) as usize;
        let host_len = matched.hit.host_len;
        let pages = pages_of(&matched.device_indices.to_vec());
        let mut entry = Entry { salt, prompt: tokens.to_vec(), state: matched.cache_state(), hit_pages: Vec::new(), capture: None };
        let loaded = match (pages, host_len) {
            (Ok(pages), 0) => Ok(pages),
            (Ok(_), _) if !self.host => Err(error("the cache matched a tier it does not have")),
            (Ok(pages), _) => self.load_back().map(|()| pages),
            (Err(e), _) => Err(e),
        };
        match loaded {
            Ok(pages) => entry.hit_pages = pages,
            // The match's lock goes back before the error does.
            Err(e) => return self.insert_entry(entry).and(Err(e)),
        }
        if entry.hit_pages.len() * PAGE != hit || hit > point {
            return self.insert_entry(entry).map(|()| None);
        }
        if !self.make_room(point - hit)? {
            return self.insert_entry(entry).map(|()| None);
        }
        let Some(fresh) = self.pool.take_pages((point - hit) / PAGE) else {
            return self.insert_entry(entry).map(|()| None);
        };
        let Some(state_slot) = self.cache.alloc_state_slot().map_err(error)? else {
            self.pool.put_pages(fresh);
            return self.insert_entry(entry).map(|()| None);
        };
        let mut pages = entry.hit_pages.clone();
        pages.extend(fresh);
        let capture = Capture { point, pages, hit, state_slot };
        entry.capture = Some(capture.clone());
        self.generated.insert(rid, entry);
        Ok(Some(capture))
    }

    /// The engine queued the generated-token capture: it enters the tree (ordered on the model
    /// stream like a prompt capture, see `commit_capture`).
    pub fn commit_generated(&mut self, rid: u64) -> Result<(), String> {
        let entry = self.generated.remove(&rid).ok_or_else(|| error("commit without a reserved generated-token capture"))?;
        self.insert_entry(entry)
    }

    /// The engine could not run the generated-token capture: its fresh pages and slot go back,
    /// and the lock on the tree's prefix below its hit.
    pub fn abandon_generated(&mut self, rid: u64) -> Result<(), String> {
        let Some(mut entry) = self.generated.remove(&rid) else { return Ok(()) };
        if let Some(capture) = entry.capture.take() {
            self.pool.put_pages(capture.pages[capture.hit / PAGE..].iter().copied());
            StateSlotOps::free(self.pool.as_ref(), &Tensor::from_slice(&[capture.state_slot]));
        }
        self.insert_entry(entry)
    }

    /// Requests whose capture failed on the device: release, as if nothing was captured.
    pub fn abandon_capture(&mut self, rid: u64) -> Result<(), String> {
        if let Some(entry) = self.entries.get_mut(&rid) {
            if let Some(capture) = entry.capture.take() {
                self.pool.put_pages(capture.pages[capture.hit / PAGE..].iter().copied());
                StateSlotOps::free(self.pool.as_ref(), &Tensor::from_slice(&[capture.state_slot]));
            }
        }
        Ok(())
    }

    /// Free pool pages and snapshot slots (for reports and tests).
    pub fn free(&self) -> (usize, usize) {
        (self.pool.free_pages(), self.pool.free_slots())
    }

    /// Drop every cached prefix that no request holds from the device tier (`flush_cache`
    /// when idle).
    pub fn flush(&mut self) -> Result<(), String> {
        self.flush_tiers_answer(true, false)
    }

    /// Drop every cached prefix no request holds from the device tier, the host tier or both.
    /// Copies in flight first retire, for at most `wait`: a node being written through to the
    /// host (or to disk) is pinned until its copy retires, so evicting earlier would leave it.
    pub fn flush_tiers(&mut self, device: bool, host: bool, wait: Duration) -> Result<FlushOutcome, String> {
        let deadline = Instant::now() + wait;
        loop {
            self.cache.check_events().map_err(error)?;
            let write_throughs = if device || host { self.cache.pending_write_throughs() } else { 0 };
            let backups = if host { self.cache.pending_storage_backups() } else { 0 };
            if write_throughs == 0 && backups == 0 {
                break;
            }
            if Instant::now() >= deadline {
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
        Ok(FlushOutcome::Flushed { device: evicted.0, host: evicted.1 })
    }

    /// Locks still held (a leak check).
    pub fn held_locks(&self) -> usize {
        self.cache.held_locks()
    }
}

/// The engine's view of the index (`ds41f_cli::serve_rank::PrefixIndex`).
#[cfg(feature = "engine")]
impl ds41f_cli::serve_rank::PrefixIndex for RankPrefixCache {
    fn admit(&mut self, rid: u64, prompt: &[u32], salt: Option<&str>) -> Result<ds41f_cli::serve_rank::CacheAdmission, String> {
        let a = RankPrefixCache::admit(self, rid, prompt, salt)?;
        Ok(ds41f_cli::serve_rank::CacheAdmission {
            hit: a.hit,
            pages: a.pages,
            state_slot: a.state_slot,
            snapshot_point: a.snapshot_point,
            branch_point: a.branch_point,
        })
    }
    fn reserve_capture(&mut self, rid: u64, point: usize) -> Result<Option<ds41f_cli::serve_rank::CacheCapture>, String> {
        Ok(RankPrefixCache::reserve_capture(self, rid, point)?
            .map(|c| ds41f_cli::serve_rank::CacheCapture { point: c.point, pages: c.pages, hit: c.hit, state_slot: c.state_slot }))
    }
    fn abandon_capture(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::abandon_capture(self, rid)
    }
    fn commit_capture(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::commit_capture(self, rid)
    }
    fn reserve_continued(&mut self, rid: u64, prompt: &[u32], branch: usize, point: usize)
        -> Result<Option<ds41f_cli::serve_rank::CacheCapture>, String> {
        Ok(RankPrefixCache::reserve_continued(self, rid, prompt, branch, point)?
            .map(|c| ds41f_cli::serve_rank::CacheCapture { point: c.point, pages: c.pages, hit: c.hit, state_slot: c.state_slot }))
    }
    fn finish(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::finish(self, rid)
    }
    fn reserve_generated(&mut self, rid: u64, tokens: &[u32]) -> Result<Option<ds41f_cli::serve_rank::CacheCapture>, String> {
        Ok(RankPrefixCache::reserve_generated(self, rid, tokens)?
            .map(|c| ds41f_cli::serve_rank::CacheCapture { point: c.point, pages: c.pages, hit: c.hit, state_slot: c.state_slot }))
    }
    fn commit_generated(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::commit_generated(self, rid)
    }
    fn abandon_generated(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::abandon_generated(self, rid)
    }
    fn flush(&mut self) -> Result<(), String> {
        RankPrefixCache::flush(self)
    }
    fn tick(&mut self) -> Result<(), String> {
        RankPrefixCache::tick(self)
    }
    fn copies_in_flight(&self) -> usize {
        RankPrefixCache::copies_in_flight(self)
    }
    fn flush_tiers(&mut self, device: bool, host: bool) -> Result<(), String> {
        RankPrefixCache::flush_tiers_answer(self, device, host)
    }
    fn counters(&self) -> ds41f_cli::serve_rank::PrefixCacheCounters {
        let c = RankPrefixCache::tier_counters(self);
        ds41f_cli::serve_rank::PrefixCacheCounters {
            queried_tokens: c.queried_tokens,
            device_hit_tokens: c.device_hit_tokens,
            host_hit_tokens: c.host_hit_tokens,
            host_backup_tokens: c.host_backup_tokens,
            host_backup_bytes: c.host_backup_bytes,
            host_load_back_bytes: c.host_load_back_bytes,
            disk_prefetched_tokens: c.disk_prefetched_tokens,
            disk_prefetch_unfulfilled_tokens: c.disk_prefetch_unfulfilled_tokens,
            disk_backup_pages: c.disk_backup_pages,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages that come back are handed out again lowest first and ascending, merged with the
    /// free pages next to them, so a capture of recycled pages is a few runs, not one per page.
    #[test]
    fn freed_pages_come_back_ascending_and_joined_with_their_neighbours() {
        let pool = CachePool::new(16, 1);
        let first = pool.take_pages(6).unwrap();
        assert_eq!(first, vec![0, 1, 2, 3, 4, 5]);
        let second = pool.take_pages(6).unwrap();
        assert_eq!(second, vec![6, 7, 8, 9, 10, 11]);
        // Freed in tree order (ascending within a node), the second node before the first.
        pool.put_pages([8, 9, 10, 11]);
        pool.put_pages([2, 3, 4, 5]);
        assert_eq!(pool.free_pages(), 12);
        // Served from the never-used pages while they last, then from the merged, sorted list.
        assert_eq!(pool.take_pages(4).unwrap(), vec![12, 13, 14, 15]);
        assert_eq!(pool.take_pages(6).unwrap(), vec![2, 3, 4, 5, 8, 9]);
        assert_eq!(pool.take_pages(2).unwrap(), vec![10, 11]);
        assert!(pool.take_pages(1).is_none());
        assert_eq!(pool.free_pages(), 0);
        // Runs of consecutive pages, as the install copies merge them.
        let runs = |pages: &[u32]| 1 + pages.windows(2).filter(|w| w[1] != w[0] + 1).count();
        pool.put_pages([2, 3, 4, 5]);
        pool.put_pages([12, 13, 14, 15]);
        pool.put_pages([8, 9, 10, 11]);
        pool.put_pages([6, 7]);
        assert_eq!(runs(&pool.take_pages(14).unwrap()), 1);
    }

    fn prompt(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| 100 + (seed * 7919 + i * 31) % 50_000).collect()
    }

    /// A request that ran through its snapshot point, as the engine reports it.
    fn run(cache: &mut RankPrefixCache, rid: u64, ids: &[u32], salt: Option<&str>) -> Admission {
        let admission = cache.admit(rid, ids, salt).unwrap();
        if let Some(point) = admission.snapshot_point {
            cache.reserve_capture(rid, point).unwrap();
        }
        cache.finish(rid).unwrap();
        admission
    }

    #[test]
    fn a_repeated_prompt_hits_up_to_the_cap_and_pages_balance() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let ids = prompt(1, 8192);
        let first = run(&mut cache, 1, &ids, None);
        assert_eq!((first.hit, first.snapshot_point), (0, Some(7936)), "L 8192: cap floor((8192 - 144) / 128) * 128");
        let second = run(&mut cache, 2, &ids, None);
        assert_eq!(second.hit, 7936);
        assert_eq!(second.pages.len(), 62);
        assert!(second.state_slot.is_some());
        assert_eq!(second.snapshot_point, None, "nothing to add past the hit");
        // One copy of 62 pages and one snapshot slot in the tree.
        assert_eq!(cache.free(), (1024 - 62, 7));
        assert_eq!(cache.held_locks(), 0);
        cache.flush().unwrap();
        assert_eq!(cache.free(), (1024, 8));
    }

    /// Generated tokens: a request's prompt and committed output up to the staged point enter
    /// the tree as one prefix, on top of the pages its prompt capture already put there (only
    /// the pages past them are new), so the next turn of the conversation hits past the first
    /// prompt; an abandoned capture gives its pages and slot back.
    #[test]
    fn generated_tokens_up_to_the_staged_point_serve_the_next_turn() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let first = prompt(1, 1000);
        let admitted = cache.admit(1, &first, None).unwrap();
        assert_eq!(admitted.snapshot_point, Some(768));
        cache.reserve_capture(1, 768).unwrap().expect("room");
        cache.commit_capture(1).unwrap();
        let mut conversation = first.clone();
        conversation.extend(prompt(2, 600));
        let generated = cache.reserve_generated(1, &conversation[..1536]).unwrap().expect("room");
        assert_eq!((generated.point, generated.pages.len(), generated.hit), (1536, 12, 768), "on top of the prompt capture");
        assert!(cache.reserve_generated(1, &conversation[..1536]).is_err(), "one at a time");
        cache.commit_generated(1).unwrap();
        cache.finish(1).unwrap();
        assert_eq!(cache.free(), (1024 - 12, 8 - 2), "the prompt capture's 6 pages and 6 new ones");
        let mut next = conversation.clone();
        next.extend(prompt(3, 400));
        let turn = cache.admit(2, &next, None).unwrap();
        assert_eq!(turn.hit, 1536);
        cache.finish(2).unwrap();
        assert_eq!(cache.held_locks(), 0);
        assert!(cache.reserve_generated(1, &conversation[..128]).is_err(), "the request finished");
        let other = prompt(4, 700);
        cache.admit(3, &other, None).unwrap();
        assert!(cache.reserve_generated(3, &other[..100]).is_err(), "off a page");
        let before = cache.free();
        cache.reserve_generated(3, &other[..512]).unwrap().expect("room");
        cache.abandon_generated(3).unwrap();
        assert_eq!(cache.free(), before);
        assert_eq!(cache.held_locks(), 1, "only its admission's");
        let mut image = other.clone();
        image[300] = TEXT_VOCAB + 2;
        assert_eq!(cache.reserve_generated(3, &image[..512]).unwrap(), None, "an image id in the prefix");
        cache.finish(3).unwrap();
        cache.flush().unwrap();
        assert_eq!(cache.free(), (1024, 8));
    }

    /// A generated-token capture on a nearly full pool takes room only for the pages past the
    /// tree's prefix (the request's prompt capture): the other cached prefixes are not evicted.
    /// An abandoned capture on top of a cached prefix gives back only its own pages and slot, and
    /// the prefix it matched stays cached and unlocked.
    #[test]
    fn a_generated_capture_takes_room_only_past_the_cached_prefix() {
        let mut cache = RankPrefixCache::new(64, 8).unwrap();
        let mut conversation = prompt(61, 2000);
        let admitted = cache.admit(1, &conversation, None).unwrap();
        assert_eq!(admitted.snapshot_point, Some(1792));
        cache.reserve_capture(1, 1792).unwrap().expect("room");
        cache.commit_capture(1).unwrap();
        let others: Vec<Vec<u32>> = (0..6).map(|k| prompt(70 + k, 1024)).collect();
        for (k, other) in others.iter().enumerate() {
            assert_eq!(run(&mut cache, 10 + k as u64, other, None).snapshot_point, Some(768));
        }
        assert_eq!(cache.free(), (64 - 14 - 36, 8 - 7));
        conversation.extend(prompt(62, 600));
        let generated = cache.reserve_generated(1, &conversation[..2304]).unwrap().expect("room");
        assert_eq!((generated.point, generated.pages.len(), generated.hit), (2304, 18, 1792));
        assert_eq!(cache.free(), (14 - 4, 0), "4 new pages, nothing evicted");
        cache.commit_generated(1).unwrap();
        cache.finish(1).unwrap();
        assert_eq!(cache.free(), (10, 0));
        for (k, other) in others.iter().enumerate() {
            assert_eq!(cache.admit(20 + k as u64, other, None).unwrap().hit, 768, "still cached");
            cache.finish(20 + k as u64).unwrap();
        }
        assert_eq!(cache.admit(2, &conversation, None).unwrap().hit, 2304, "the next turn");
        cache.finish(2).unwrap();
        assert_eq!(cache.held_locks(), 0);
        // Abandoned on top of a cached prefix.
        cache.flush().unwrap();
        let short = &conversation[..1100];
        assert_eq!(run(&mut cache, 4, short, None).snapshot_point, Some(896));
        assert_eq!(cache.admit(5, &conversation, None).unwrap().hit, 896);
        let before = cache.free();
        let generated = cache.reserve_generated(5, &conversation[..1280]).unwrap().expect("room");
        assert_eq!((generated.pages.len(), generated.hit), (10, 896));
        assert_eq!(cache.free(), (before.0 - 3, before.1 - 1));
        cache.abandon_generated(5).unwrap();
        assert_eq!(cache.free(), before, "its 3 pages and slot back, not the prefix's");
        cache.finish(5).unwrap();
        assert_eq!(cache.held_locks(), 0);
        assert_eq!(cache.admit(6, &conversation, None).unwrap().hit, 896, "the prefix is intact");
        cache.finish(6).unwrap();
        assert_eq!(cache.held_locks(), 0);
    }

    /// Image requests use the cache for their text before the first image only: they hit a
    /// cached text prefix up to the page boundary at or before the image, capture that far, and
    /// never key on image ids (two different images of one size never share a hit).
    #[test]
    fn image_requests_hit_and_capture_only_the_text_before_their_first_image() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let text = prompt(3, 4096);
        let mut image = text.clone();
        image[1000] = TEXT_VOCAB + 2;
        image[1001..1500].fill(TEXT_VOCAB + 1);
        // Cold: the image request captures its text prefix up to 896 (the boundary before 1000).
        let cold = run(&mut cache, 1, &image, None);
        assert_eq!((cold.hit, cold.snapshot_point), (0, Some(896)));
        // Again: it hits that prefix and captures nothing more.
        let again = run(&mut cache, 2, &image, None);
        assert_eq!((again.hit, again.snapshot_point), (896, None));
        // A text request with the same text hits the image request's capture, then extends it.
        let extended = run(&mut cache, 3, &text, None);
        assert_eq!((extended.hit, extended.snapshot_point), (896, Some(3840)));
        // Another image at the same place: the same text hit, never past the image.
        let mut other = text.clone();
        other[1000] = TEXT_VOCAB + 2;
        other[1001..1500].fill(TEXT_VOCAB + 1);
        other[1500..].iter_mut().for_each(|t| *t = 7);
        assert_eq!(run(&mut cache, 4, &other, None).hit, 896);
        // An image in the first page: nothing to cache.
        let mut early = text.clone();
        early[100] = TEXT_VOCAB + 2;
        assert_eq!(run(&mut cache, 5, &early, None), Admission { hit: 0, pages: Vec::new(), state_slot: None, snapshot_point: None, branch_point: None });
        assert_eq!(cache.held_locks(), 0);
    }

    /// Prompts that share a prefix and then diverge: the first is captured at its own end, so the
    /// tree's full KV covers the shared part with no snapshot there; the second learns that branch
    /// point at admission, and once it is captured there a third prompt with the same prefix hits
    /// the whole shared part.
    #[test]
    fn a_shared_prefix_without_a_snapshot_is_a_branch_point_that_a_capture_makes_a_hit() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let with_tail = |seed: u32| {
            let mut ids = prompt(1, 2048 + 100);
            ids.extend(prompt(seed, 4096 - ids.len()));
            ids
        };
        let first = run(&mut cache, 1, &with_tail(10), None);
        assert_eq!((first.hit, first.snapshot_point, first.branch_point), (0, Some(3840), None));
        // The shared 2148 tokens match the tree; the deepest page boundary inside them is 2048.
        let second = cache.admit(2, &with_tail(11), None).unwrap();
        assert_eq!((second.hit, second.snapshot_point, second.branch_point), (0, Some(3840), Some(2048)));
        cache.reserve_capture(2, 2048).unwrap().unwrap();
        cache.finish(2).unwrap();
        let third = cache.admit(3, &with_tail(12), None).unwrap();
        assert_eq!((third.hit, third.branch_point), (2048, None));
        assert!(third.state_slot.is_some());
        cache.finish(3).unwrap();
        // The first prompt again: still its own end (its snapshot is a deeper node of the tree).
        assert_eq!(run(&mut cache, 4, &with_tail(10), None).hit, 3840);
        assert_eq!(cache.held_locks(), 0);
    }

    /// Branch point and the prompt's own end: the second prompt is captured at the branch point
    /// first, then continued to its end on top of the tree's prefix there (another request's
    /// pages when it branched at the same place first). Both later prompts hit: a third with the
    /// shared prefix at the branch point, the second's next turn at the second's end.
    #[test]
    fn a_branch_capture_is_continued_to_the_prompt_end_on_the_trees_prefix() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let with_tail = |seed: u32| {
            let mut ids = prompt(1, 2048 + 100);
            ids.extend(prompt(seed, 4096 - ids.len()));
            ids
        };
        run(&mut cache, 1, &with_tail(10), None);
        let second = with_tail(11);
        let admitted = cache.admit(2, &second, None).unwrap();
        assert_eq!((admitted.snapshot_point, admitted.branch_point), (Some(3840), Some(2048)));
        // Before the branch capture is committed: refused.
        assert!(cache.reserve_continued(2, &second, 2048, 3840).is_err());
        cache.reserve_capture(2, 2048).unwrap().unwrap();
        cache.commit_capture(2).unwrap();
        let before = cache.counters();
        let continued = cache.reserve_continued(2, &second, 2048, 3840).unwrap().unwrap();
        assert_eq!((continued.point, continued.hit, continued.pages.len()), (3840, 2048, 30));
        let after = cache.counters();
        assert_eq!((after.match_requests, after.match_input_tokens, after.cached_tokens_device),
                   (before.match_requests, before.match_input_tokens, before.cached_tokens_device),
                   "the second match is not a hit of its own");
        assert_eq!(cache.tier_counters().device_hit_tokens, after.cached_tokens_device);
        assert_eq!(cache.tier_counters().queried_tokens, 2 * 4096, "each prompt whole, once");
        cache.commit_capture(2).unwrap();
        cache.finish(2).unwrap();
        assert_eq!(cache.held_locks(), 0);
        let third = cache.admit(3, &with_tail(12), None).unwrap();
        assert_eq!((third.hit, third.branch_point), (2048, None));
        assert_eq!(third.pages[..], continued.pages[..16], "the continued capture sits on the tree's prefix");
        cache.finish(3).unwrap();
        let mut next_turn = second.clone();
        next_turn.extend(prompt(13, 1000));
        assert_eq!(run(&mut cache, 4, &next_turn, None).hit, 3840, "the second's next turn hits its whole prompt");
        // Two requests branch at the same place: both continue on the one prefix the tree kept.
        let mut wide = RankPrefixCache::new(1024, 8).unwrap();
        run(&mut wide, 1, &with_tail(10), None);
        let (a, b) = (with_tail(20), with_tail(21));
        wide.admit(2, &a, None).unwrap();
        wide.admit(3, &b, None).unwrap();
        wide.reserve_capture(2, 2048).unwrap().unwrap();
        wide.reserve_capture(3, 2048).unwrap().unwrap();
        wide.commit_capture(2).unwrap();
        wide.commit_capture(3).unwrap();
        let on_a = wide.reserve_continued(2, &a, 2048, 3840).unwrap().unwrap();
        wide.commit_capture(2).unwrap();
        let on_b = wide.reserve_continued(3, &b, 2048, 3840).unwrap().unwrap();
        assert_eq!(on_a.pages[..16], on_b.pages[..16]);
        assert!(on_a.pages[16..].iter().all(|page| !on_b.pages.contains(page)));
        wide.abandon_capture(3).unwrap();
        wide.finish(3).unwrap();
        wide.finish(2).unwrap();
        assert_eq!(wide.held_locks(), 0);
        // Not admitted, off a page, an image id: refused or not cached.
        assert!(wide.reserve_continued(9, &a, 2048, 3840).is_err());
        let mut image = with_tail(22);
        image[3000] = TEXT_VOCAB + 2;
        let end = wide.admit(6, &image, None).unwrap().snapshot_point.expect("text before the image");
        wide.reserve_capture(6, end).unwrap().unwrap();
        wide.commit_capture(6).unwrap();
        assert!(wide.reserve_continued(6, &image, 2000, 3840).is_err(), "off a page");
        assert_eq!(wide.reserve_continued(6, &image, 2048, 3840).unwrap(), None, "an image id before the point");
        wide.finish(6).unwrap();
        assert_eq!(wide.held_locks(), 0);
        wide.flush().unwrap();
    }

    #[test]
    fn a_longer_prompt_extends_a_cached_prefix_and_a_salt_is_its_own_namespace() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let long = prompt(2, 4096);
        run(&mut cache, 1, &long[..2048], None);
        let extended = run(&mut cache, 2, &long, None);
        assert_eq!(extended.hit, 1792, "the 2048-token prompt's cap");
        assert_eq!(extended.snapshot_point, Some(3840));
        assert_eq!(run(&mut cache, 3, &long, Some("tenant-a")).hit, 0, "another namespace");
        assert_eq!(run(&mut cache, 4, &long, Some("tenant-a")).hit, 3840);
        assert_eq!(run(&mut cache, 5, &long, None).hit, 3840);
        assert_eq!(cache.held_locks(), 0);
    }

    #[test]
    fn short_prompts_never_hit_and_an_abandoned_request_releases_its_lock() {
        let mut cache = RankPrefixCache::new(64, 4).unwrap();
        let short = prompt(3, 271);
        assert_eq!(run(&mut cache, 1, &short, None), Admission { hit: 0, pages: vec![], state_slot: None, snapshot_point: None, branch_point: None });
        let ids = prompt(4, 1024);
        run(&mut cache, 2, &ids, None);
        // A hit whose request stops before its snapshot point: the lock goes, the tree stays.
        let admitted = cache.admit(3, &ids, None).unwrap();
        assert_eq!(admitted.hit, 768);
        assert_eq!(cache.held_locks(), 1);
        cache.finish(3).unwrap();
        assert_eq!(cache.held_locks(), 0);
        // A capture the device failed returns its pages and slot.
        let other = prompt(5, 1024);
        let admitted = cache.admit(4, &other, None).unwrap();
        let before = cache.free();
        cache.reserve_capture(4, admitted.snapshot_point.unwrap()).unwrap().unwrap();
        cache.abandon_capture(4).unwrap();
        cache.finish(4).unwrap();
        assert_eq!(cache.free(), before);
    }

    /// Committed at capture: a second request with the prompt hits the cap while the first
    /// still runs; the first cannot capture again; its later finish (or abort) changes nothing,
    /// and the committed node stays usable and evictable.
    #[test]
    fn a_capture_committed_at_once_serves_hits_while_its_request_runs() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let ids = prompt(21, 8192);
        let a = cache.admit(1, &ids, None).unwrap();
        cache.reserve_capture(1, a.snapshot_point.unwrap()).unwrap().unwrap();
        cache.commit_capture(1).unwrap();
        assert_eq!(cache.held_locks(), 0);
        // Request 1 still decodes; request 2 with the same prompt hits the cap.
        let b = cache.admit(2, &ids, None).unwrap();
        assert_eq!(b.hit, 7936);
        assert!(cache.reserve_capture(1, 7936).is_err(), "no second capture for request 1");
        assert!(cache.commit_capture(1).is_err(), "no second commit");
        // Request 1 is stopped (or retires): nothing changes; request 2 still holds its hit.
        cache.finish(1).unwrap();
        assert_eq!(cache.held_locks(), 1);
        cache.finish(2).unwrap();
        assert_eq!(cache.admit(3, &ids, None).unwrap().hit, 7936, "the node is still usable");
        cache.finish(3).unwrap();
        assert_eq!(cache.held_locks(), 0);
        cache.flush().unwrap();
        assert_eq!(cache.free(), (1024, 8), "and evictable");
    }

    #[test]
    fn a_megabyte_budget_splits_into_pages_and_snapshot_slots() {
        for page_bytes in [PAGE_BYTES_INTERLEAVED, PAGE_BYTES_COMPACT] {
            assert_eq!(size_for_mb(0, page_bytes), None);
            assert_eq!(size_for_mb(1, page_bytes), None, "less than one unit");
            let (pages, slots) = size_for_mb(1024, page_bytes).unwrap();
            assert_eq!(pages, slots * 16);
            let bytes = u64::from(pages) * page_bytes + u64::from(slots) * swa_snapshot_bytes();
            assert!(bytes <= 1024 << 20 && bytes + PAGES_PER_STATE_SLOT * page_bytes + swa_snapshot_bytes() > 1024 << 20);
        }
        assert_eq!(size_for_mb(1024, PAGE_BYTES_INTERLEAVED), Some((1680, 105)));
        assert_eq!(size_for_mb(1024, PAGE_BYTES_COMPACT), Some((5296, 331)));
    }

    /// The 16 GiB device cache per rank: 26,976 pages (3.45M tokens) and 1,686 snapshot slots
    /// with interleaved index-K pages, 84,896 pages (10.87M tokens) and 5,306 slots compact.
    #[test]
    fn compact_index_k_pages_hold_more_than_three_times_the_tokens() {
        assert_eq!(page_bytes_of(false), 548_352);
        assert_eq!(page_bytes_of(true), 36_864 + 8_704 + 3 * (18_432 + 4_352));
        assert_eq!(size_for_mb(16_384, PAGE_BYTES_INTERLEAVED), Some((26_976, 1_686)));
        assert_eq!(size_for_mb(16_384, PAGE_BYTES_COMPACT), Some((84_896, 5_306)));
        assert_eq!(84_896 * PAGE as u64, 10_866_688);
        assert_eq!(index_k_compact_from(None), Ok(true));
        assert_eq!(index_k_compact_from(Some("")), Ok(true));
        assert_eq!(index_k_compact_from(Some("0")), Ok(false));
        assert_eq!(index_k_compact_from(Some("1")), Ok(true));
        assert!(index_k_compact_from(Some("true")).is_err());
    }

    fn host_cache(pages: u32, slots: u32) -> (RankPrefixCache, Arc<crate::host_tier::MemoryCopier>) {
        let memory = Arc::new(crate::host_tier::MemoryCopier::default());
        let host = HostTier { pages: 256, state_slots: 16, page_bytes: PAGE_BYTES_INTERLEAVED, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: None };
        (RankPrefixCache::with_host(pages, slots, host).unwrap(), memory)
    }

    /// A request that ran through its snapshot point; its capture pages and slot get values
    /// only they have (what the engine's capture copy would write).
    fn run_captured(cache: &mut RankPrefixCache, memory: &crate::host_tier::MemoryCopier, rid: u64, ids: &[u32]) -> (Admission, Option<Capture>) {
        let admission = cache.admit(rid, ids, None).unwrap();
        let capture = admission.snapshot_point.and_then(|point| cache.reserve_capture(rid, point).unwrap());
        if let Some(c) = &capture {
            for &page in &c.pages[c.hit / PAGE..] {
                memory.set_device(PoolName::Kv, page, 1_000_000 + u64::from(page) + rid * 10_000);
            }
            memory.set_device(PoolName::Mamba, c.state_slot, 2_000_000 + rid);
            cache.commit_capture(rid).unwrap();
        }
        cache.finish(rid).unwrap();
        cache.tick().unwrap();
        (admission, capture)
    }

    /// A rank whose pin failed runs the device tier alone: `all` flushes that tier and succeeds
    /// (the front end's default flush keeps working), the host tier alone answers NO_HOST_TIER.
    #[test]
    fn a_rank_without_a_host_tier_flushes_its_device_tier_on_all() {
        let mut cache = RankPrefixCache::new(1024, 8).unwrap();
        let ids = prompt(23, 8192);
        let a = cache.admit(1, &ids, None).unwrap();
        cache.reserve_capture(1, a.snapshot_point.unwrap()).unwrap().unwrap();
        cache.commit_capture(1).unwrap();
        cache.finish(1).unwrap();
        assert_eq!(cache.flush_tiers_answer(false, true), Err(NO_HOST_TIER.to_string()));
        assert_eq!(cache.admit(2, &ids, None).unwrap().hit, 7936, "a host-only flush leaves the device tier");
        cache.finish(2).unwrap();
        assert_eq!(cache.flush_tiers_answer(true, true), Ok(()));
        assert_eq!(cache.free(), (1024, 8), "all: the device tier is flushed");
        assert_eq!(cache.admit(3, &ids, None).unwrap().hit, 0);
        cache.finish(3).unwrap();
    }

    /// A prefix larger than the whole pool (20 pages against 12) is not cached and evicts
    /// nothing: the cached prefix still hits, the free pages are unchanged; the same for a
    /// generated-token capture.
    #[test]
    fn a_prefix_past_the_pool_evicts_nothing() {
        let mut cache = RankPrefixCache::new(12, 4).unwrap();
        let small = prompt(51, 1024);
        assert_eq!(run(&mut cache, 1, &small, None).snapshot_point, Some(768));
        let before = cache.free();
        let big = prompt(52, 2816);
        let b = cache.admit(2, &big, None).unwrap();
        assert_eq!(b.snapshot_point, Some(2560), "20 pages");
        assert!(cache.reserve_capture(2, 2560).unwrap().is_none());
        assert!(cache.reserve_generated(2, &big[..2560]).unwrap().is_none());
        cache.finish(2).unwrap();
        assert_eq!(cache.free(), before, "nothing evicted");
        assert_eq!(cache.admit(3, &small, None).unwrap().hit, 768, "the cached prefix still hits");
        cache.finish(3).unwrap();
        // A prefix that fits with eviction still evicts and is cached.
        let fits = prompt(53, 1664);
        assert_eq!(run(&mut cache, 4, &fits, None).snapshot_point, Some(1408));
        assert_eq!(cache.admit(5, &fits, None).unwrap().hit, 1408);
        cache.finish(5).unwrap();
        assert_eq!(cache.held_locks(), 0);
    }

    /// With a host tier, a key past the pool neither demotes the device tier at admission nor
    /// evicts at capture: the next hit of the cached prefix is a device hit, no load-back.
    #[test]
    fn a_key_past_the_pool_keeps_the_device_tier_with_a_host_tier() {
        let (mut cache, memory) = host_cache(12, 4);
        let small = prompt(61, 1024);
        run_captured(&mut cache, &memory, 1, &small);
        let big = prompt(62, 2816);
        let (b, capture) = run_captured(&mut cache, &memory, 2, &big);
        assert_eq!((b.hit, capture), (0, None), "not cached");
        assert_eq!(cache.admit(3, &small, None).unwrap().hit, 768);
        cache.finish(3).unwrap();
        cache.tick().unwrap();
        let counters = cache.counters();
        assert_eq!((counters.cached_tokens_device, counters.cached_tokens_host), (768, 0), "a device hit");
        assert_eq!(counters.load_back_bytes, 0);
        assert_eq!(cache.held_locks(), 0);
    }

    /// A generated-token capture whose prefix the tree holds only on the host tier loads it back
    /// and copies only past it, as a continued capture does; its second match is not counted as a
    /// hit.
    #[test]
    fn a_generated_capture_loads_a_host_only_prefix_back_and_copies_past_it() {
        let (mut cache, memory) = host_cache(32, 4);
        let conversation = prompt(81, 1200);
        let (admitted, _) = run_captured(&mut cache, &memory, 1, &conversation);
        assert_eq!(admitted.snapshot_point, Some(1024));
        assert!(matches!(cache.flush_tiers(true, false, FLUSH_WAIT).unwrap(), FlushOutcome::Flushed { device: 1024, .. }));
        assert_eq!(cache.free(), (32, 4));
        cache.admit(2, &prompt(82, 300), None).unwrap();
        let generated = cache.reserve_generated(2, &conversation[..1152]).unwrap().expect("room");
        assert_eq!((generated.pages.len(), generated.hit), (9, 1024), "loaded back, then one new page");
        assert_eq!(cache.free(), (32 - 8 - 1, 4 - 2));
        assert_eq!((cache.counters().cached_tokens_host, cache.counters().match_requests), (0, 2), "admissions only");
        cache.commit_generated(2).unwrap();
        cache.finish(2).unwrap();
        cache.tick().unwrap();
        assert_eq!(cache.held_locks(), 0);
        let mut next = conversation.clone();
        next.extend(prompt(83, 400));
        assert_eq!(cache.admit(3, &next, None).unwrap().hit, 1152, "the next turn, a device hit");
        cache.finish(3).unwrap();
        assert_eq!(cache.held_locks(), 0);
    }

    /// Write-through, device flush, host hit: the pages and snapshot that come back hold the
    /// captured bytes, in fresh device pages and a fresh slot; a host flush then misses.
    #[test]
    fn a_host_hit_loads_the_captured_pages_and_snapshot_back() {
        let (mut cache, memory) = host_cache(128, 8);
        let ids = prompt(31, 8192);
        let (_, capture) = run_captured(&mut cache, &memory, 1, &ids);
        let capture = capture.unwrap();
        let before: Vec<u64> = capture.pages.iter().map(|&p| memory.device_value(PoolName::Kv, p)).collect();
        let snapshot = memory.device_value(PoolName::Mamba, capture.state_slot);
        assert_eq!(cache.copies_in_flight(), 0, "the write-through retired");
        assert!(memory.log.lock().unwrap().iter().any(|&(to_host, pool, _)| to_host && pool == PoolName::Mamba));
        // Drop the device copy: the node demotes to the host tier.
        assert_eq!(cache.flush_tiers(true, false, FLUSH_WAIT).unwrap(), FlushOutcome::Flushed { device: 7936, host: 0 });
        assert_eq!(cache.free(), (128, 8));
        // Scribble over the freed device pages: a load-back must not rely on them.
        for page in 0..128 {
            memory.set_device(PoolName::Kv, page, 7);
        }
        let hit = cache.admit(2, &ids, None).unwrap();
        assert_eq!(hit.hit, 7936);
        let loaded: Vec<u64> = hit.pages.iter().map(|&p| memory.device_value(PoolName::Kv, p)).collect();
        assert_eq!(loaded, before, "the captured pages, in order");
        assert_eq!(memory.device_value(PoolName::Mamba, hit.state_slot.unwrap()), snapshot);
        assert_eq!(cache.counters().cached_tokens_host, 7936);
        cache.finish(2).unwrap();
        cache.tick().unwrap();
        assert_eq!(cache.held_locks(), 0);
        // The hit is back on the device: the next one hits there.
        assert_eq!(cache.admit(3, &ids, None).unwrap().hit, 7936);
        cache.finish(3).unwrap();
        assert_eq!(cache.counters().cached_tokens_device, 7936);
        // Both tiers flushed: a miss.
        assert!(matches!(cache.flush_tiers(true, true, FLUSH_WAIT).unwrap(), FlushOutcome::Flushed { host, .. } if host > 0));
        assert_eq!(cache.admit(4, &ids, None).unwrap().hit, 0);
        cache.finish(4).unwrap();
        assert_eq!(cache.held_locks(), 0);
    }

    /// A device pool smaller than the working set: older prefixes demote to the host tier as
    /// new ones arrive and still hit from there; salts stay separate on the host too.
    #[test]
    fn device_pressure_demotes_to_the_host_tier_and_hits_load_back() {
        let (mut cache, memory) = host_cache(40, 4);
        let prompts: Vec<Vec<u32>> = (0..4).map(|seed| prompt(40 + seed, 2048)).collect();
        for (rid, ids) in prompts.iter().enumerate() {
            run_captured(&mut cache, &memory, rid as u64, ids);
        }
        for (rid, ids) in prompts.iter().enumerate() {
            let rid = 100 + rid as u64;
            let a = cache.admit(rid, ids, None).unwrap();
            assert_eq!(a.hit, 1792, "prompt {rid} hits (device or host)");
            cache.finish(rid).unwrap();
            cache.tick().unwrap();
        }
        assert!(cache.counters().cached_tokens_host > 0, "some came back from the host");
        assert_eq!(cache.admit(200, &prompts[0], Some("tenant-b")).unwrap().hit, 0, "another namespace");
        cache.finish(200).unwrap();
        assert_eq!(cache.held_locks(), 0);
    }

    fn disk_cache(dir: &std::path::Path, tag: &str) -> (RankPrefixCache, Arc<crate::host_tier::MemoryCopier>) {
        let memory = Arc::new(crate::host_tier::MemoryCopier::default());
        let disk = crate::host_tier::DiskTier { dir: dir.to_path_buf(), bytes: 1 << 30, format_tag: tag.to_string(), host_io: Arc::clone(&memory) as _ };
        let host = HostTier { pages: 256, state_slots: 16, page_bytes: PAGE_BYTES_INTERLEAVED, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: Some(disk) };
        let cache = RankPrefixCache::with_host(128, 8, host).unwrap();
        assert!(cache.has_storage());
        (cache, memory)
    }

    fn settle(cache: &mut RankPrefixCache) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while cache.copies_in_flight() > 0 {
            assert!(Instant::now() < deadline, "copies did not retire");
            cache.tick().unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The disk tier across a restart: a new cache (empty device and host memory) over the same
    /// directory hits the prefix from disk with the captured bytes; under another format tag it
    /// misses.
    #[test]
    fn a_restarted_cache_hits_the_disk_tier_and_a_new_tag_misses() {
        let dir = std::env::temp_dir().join(format!("dsv41f-disk-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids = prompt(51, 4096);
        let (before, snapshot) = {
            let (mut cache, memory) = disk_cache(&dir, "dsv41f-test-a");
            let (_, capture) = run_captured(&mut cache, &memory, 1, &ids);
            let capture = capture.unwrap();
            settle(&mut cache);
            assert!(cache.counters().storage_backup_pages > 0, "written to disk");
            let before: Vec<u64> = capture.pages.iter().map(|&p| memory.device_value(PoolName::Kv, p)).collect();
            (before, memory.device_value(PoolName::Mamba, capture.state_slot))
        };
        let (mut cache, memory) = disk_cache(&dir, "dsv41f-test-a");
        let hit = cache.admit(2, &ids, None).unwrap();
        assert_eq!(hit.hit, 3840, "from disk after the restart");
        assert!(cache.counters().prefetched_tokens >= 3840);
        let loaded: Vec<u64> = hit.pages.iter().map(|&p| memory.device_value(PoolName::Kv, p)).collect();
        assert_eq!(loaded, before);
        assert_eq!(memory.device_value(PoolName::Mamba, hit.state_slot.unwrap()), snapshot);
        cache.finish(2).unwrap();
        settle(&mut cache);
        assert_eq!(cache.held_locks(), 0);
        drop(cache);
        let (mut other, _) = disk_cache(&dir, "dsv41f-test-b");
        assert_eq!(other.admit(3, &ids, None).unwrap().hit, 0, "files of another format tag are not read");
        other.finish(3).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unusable_disk_directory_leaves_the_memory_tiers() {
        let memory = Arc::new(crate::host_tier::MemoryCopier::default());
        let disk = crate::host_tier::DiskTier {
            dir: std::path::PathBuf::from("/proc/dsv41f-no-such-dir"),
            bytes: 1 << 30,
            format_tag: "dsv41f-test".into(),
            host_io: Arc::clone(&memory) as _,
        };
        let host = HostTier { pages: 64, state_slots: 4, page_bytes: PAGE_BYTES_INTERLEAVED, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: Some(disk) };
        let cache = RankPrefixCache::with_host(64, 4, host).unwrap();
        assert!(cache.has_host() && !cache.has_storage());
    }

    #[test]
    fn a_host_tier_needs_pages_and_slots() {
        let host = HostTier { pages: 0, state_slots: 4, page_bytes: PAGE_BYTES_INTERLEAVED, copier: crate::host_tier::AnyCopier::new(crate::host_tier::MemoryCopier::default()), disk: None };
        assert!(RankPrefixCache::with_host(16, 2, host).is_err());
    }

    #[test]
    fn a_full_pool_evicts_cached_prefixes_for_a_new_capture() {
        let mut cache = RankPrefixCache::new(12, 4).unwrap();
        for seed in 0..3 {
            run(&mut cache, seed, &prompt(10 + seed as u32, 1024), None);
        }
        // Three 1024-token prompts hold 6 pages each in a pool of 12: the third evicted one.
        let (pages, _) = cache.free();
        assert!(pages <= 6, "{pages}");
        assert_eq!(run(&mut cache, 9, &prompt(12, 1024), None).hit, 768, "the most recent survives");
        assert_eq!(cache.held_locks(), 0);
    }
}
