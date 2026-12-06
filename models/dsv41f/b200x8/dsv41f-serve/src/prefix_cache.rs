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
    pages: Mutex<Vec<u32>>,
    slots: Mutex<Vec<u32>>,
}

impl CachePool {
    fn new(pages: u32, slots: u32) -> Self {
        // Pop from the end, so the lowest ids go first.
        Self { pages: Mutex::new((0..pages).rev().collect()), slots: Mutex::new((0..slots).rev().collect()) }
    }

    fn take_pages(&self, n: usize) -> Option<Vec<u32>> {
        let mut free = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        let len = free.len();
        (len >= n).then(|| free.split_off(len - n).into_iter().rev().collect())
    }

    fn put_pages(&self, pages: impl IntoIterator<Item = u32>) {
        self.pages.lock().unwrap_or_else(|e| e.into_inner()).extend(pages);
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
/// main-KV block and index-K block of 128 tokens), as the engine reports it at start-up.
pub const PAGE_BYTES: u64 = 548_352;

/// Cache pages per snapshot slot when a byte budget is split between them: a cached prefix
/// holds one snapshot slot and `point / 128` pages, so 16 pages is a 2,048-token prefix on
/// average (more pages per prefix only leave slots short, fewer leave pages unused).
pub const PAGES_PER_STATE_SLOT: u64 = 16;

/// `[scheduler] prefix_cache_mb` as cache pages and snapshot slots (`None` for 0: no cache).
pub fn size_for_mb(mb: u64) -> Option<(u32, u32)> {
    let unit = PAGES_PER_STATE_SLOT * PAGE_BYTES + swa_snapshot_bytes();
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
        Ok(Self { cache, pool, entries: HashMap::new(), salts: HashMap::new(), generated: HashMap::new(), host: false, storage: false })
    }

    /// A cache with a write-through host tier of `host.pages` pages and `host.state_slots`
    /// snapshot slots behind the device pool.
    pub fn with_host(pages: u32, state_slots: u32, host: HostTier) -> Result<Self, String> {
        let HostTier { pages: host_pages, state_slots: host_slots, copier, disk } = host;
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
                (PAGE_BYTES as usize).div_ceil(PAGE),
            )))),
            size_per_token: (PAGE_BYTES as usize).div_ceil(PAGE),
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
        Ok(Self { cache, pool, entries: HashMap::new(), salts: HashMap::new(), generated: HashMap::new(), host: true, storage })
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

    /// The cache's counters (hits per tier, backups, load-backs).
    pub fn counters(&self) -> CacheCounters {
        self.cache.counters().clone()
    }

    /// Whether a host tier is attached.
    pub fn has_host(&self) -> bool {
        self.host
    }

    /// The counters `/metrics` exports.
    pub fn tier_counters(&self) -> crate::ipc::CacheTierCounters {
        let c = self.cache.counters();
        crate::ipc::CacheTierCounters {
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
        let (state, hit_pages, state_slot, hit) = match key_len {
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
                (matched.cache_state(), pages, matched.state_slot.filter(|_| hit > 0), hit)
            }
            None => (RequestCacheState::default(), Vec::new(), None, 0),
        };
        let point = snapshot_point(len, YOCO_KEEP).map(|p| cap(p) as usize).filter(|&p| p > hit);
        self.entries.insert(rid, Entry { salt: salt.map(str::to_owned), prompt: prompt.to_vec(), state, hit_pages: hit_pages.clone(), capture: None });
        self.salts.insert(rid, salt.map(str::to_owned));
        Ok(Admission { hit, pages: hit_pages, state_slot, snapshot_point: point })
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
    /// 128-aligned point the engine staged) are captured as one new prefix: fresh pages for
    /// every one of its pages and a snapshot slot (the engine copies them all from the slot).
    /// The tree takes what it does not hold yet and frees the duplicates at the commit. `None`:
    /// not cached (no room, or an image token in the prefix). Refused for a request that is not
    /// admitted or already has one reserved.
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
        if !self.make_room(point)? {
            return Ok(None);
        }
        let Some(pages) = self.pool.take_pages(point / PAGE) else { return Ok(None) };
        let Some(state_slot) = self.cache.alloc_state_slot().map_err(error)? else {
            self.pool.put_pages(pages);
            return Ok(None);
        };
        let capture = Capture { point, pages, hit: 0, state_slot };
        self.generated.insert(
            rid,
            Entry {
                salt,
                prompt: tokens.to_vec(),
                state: RequestCacheState::default(),
                hit_pages: Vec::new(),
                capture: Some(capture.clone()),
            },
        );
        Ok(Some(capture))
    }

    /// The engine queued the generated-token capture: it enters the tree (ordered on the model
    /// stream like a prompt capture, see `commit_capture`).
    pub fn commit_generated(&mut self, rid: u64) -> Result<(), String> {
        let entry = self.generated.remove(&rid).ok_or_else(|| error("commit without a reserved generated-token capture"))?;
        self.insert_entry(entry)
    }

    /// The engine could not run the generated-token capture: its pages and slot go back.
    pub fn abandon_generated(&mut self, rid: u64) -> Result<(), String> {
        if let Some(capture) = self.generated.remove(&rid).and_then(|entry| entry.capture) {
            self.pool.put_pages(capture.pages);
            StateSlotOps::free(self.pool.as_ref(), &Tensor::from_slice(&[capture.state_slot]));
        }
        Ok(())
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
        Ok(ds41f_cli::serve_rank::CacheAdmission { hit: a.hit, pages: a.pages, state_slot: a.state_slot, snapshot_point: a.snapshot_point })
    }
    fn reserve_capture(&mut self, rid: u64, point: usize) -> Result<Option<ds41f_cli::serve_rank::CacheCapture>, String> {
        Ok(RankPrefixCache::reserve_capture(self, rid, point)?
            .map(|c| ds41f_cli::serve_rank::CacheCapture { point: c.point, pages: c.pages, state_slot: c.state_slot }))
    }
    fn abandon_capture(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::abandon_capture(self, rid)
    }
    fn commit_capture(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::commit_capture(self, rid)
    }
    fn finish(&mut self, rid: u64) -> Result<(), String> {
        RankPrefixCache::finish(self, rid)
    }
    fn reserve_generated(&mut self, rid: u64, tokens: &[u32]) -> Result<Option<ds41f_cli::serve_rank::CacheCapture>, String> {
        Ok(RankPrefixCache::reserve_generated(self, rid, tokens)?
            .map(|c| ds41f_cli::serve_rank::CacheCapture { point: c.point, pages: c.pages, state_slot: c.state_slot }))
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
    /// the tree as one prefix (the pages its prompt capture already put there come back as
    /// duplicates), so the next turn of the conversation hits past the first prompt; an
    /// abandoned capture gives its pages and slot back.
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
        assert_eq!((generated.point, generated.pages.len(), generated.hit), (1536, 12, 0));
        assert!(cache.reserve_generated(1, &conversation[..1536]).is_err(), "one at a time");
        cache.commit_generated(1).unwrap();
        cache.finish(1).unwrap();
        assert_eq!(cache.free(), (1024 - 12, 8 - 2), "the prompt capture's 6 pages freed as duplicates");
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
        let mut image = other.clone();
        image[300] = TEXT_VOCAB + 2;
        assert_eq!(cache.reserve_generated(3, &image[..512]).unwrap(), None, "an image id in the prefix");
        cache.finish(3).unwrap();
        cache.flush().unwrap();
        assert_eq!(cache.free(), (1024, 8));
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
        assert_eq!(run(&mut cache, 5, &early, None), Admission { hit: 0, pages: Vec::new(), state_slot: None, snapshot_point: None });
        assert_eq!(cache.held_locks(), 0);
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
        assert_eq!(run(&mut cache, 1, &short, None), Admission { hit: 0, pages: vec![], state_slot: None, snapshot_point: None });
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
        assert_eq!(size_for_mb(0), None);
        assert_eq!(size_for_mb(1), None, "less than one unit");
        let (pages, slots) = size_for_mb(1024).unwrap();
        assert_eq!((pages, slots), (1680, 105));
        let bytes = u64::from(pages) * PAGE_BYTES + u64::from(slots) * swa_snapshot_bytes();
        assert!(bytes <= 1024 << 20 && bytes + PAGES_PER_STATE_SLOT * PAGE_BYTES + swa_snapshot_bytes() > 1024 << 20);
    }

    fn host_cache(pages: u32, slots: u32) -> (RankPrefixCache, Arc<crate::host_tier::MemoryCopier>) {
        let memory = Arc::new(crate::host_tier::MemoryCopier::default());
        let host = HostTier { pages: 256, state_slots: 16, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: None };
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
        let host = HostTier { pages: 256, state_slots: 16, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: Some(disk) };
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
        let host = HostTier { pages: 64, state_slots: 4, copier: crate::host_tier::AnyCopier::new(Arc::clone(&memory)), disk: Some(disk) };
        let cache = RankPrefixCache::with_host(64, 4, host).unwrap();
        assert!(cache.has_host() && !cache.has_storage());
    }

    #[test]
    fn a_host_tier_needs_pages_and_slots() {
        let host = HostTier { pages: 0, state_slots: 4, copier: crate::host_tier::AnyCopier::new(crate::host_tier::MemoryCopier::default()), disk: None };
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
