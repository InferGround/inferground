//! The worker side of
//! the cross-request prefix cache. One `inferground_cache::cache::PrefixCache`
//! per DP owner, in the worker that holds the owner's KV, over its
//! [`PagedKv`] pages.
//!
//! This is the device tier only (`host_len == 0`): there is no host
//! controller, so the L2 backend is never called and the tree never
//! allocates. Its token slots are the pool's 256-token pages
//! (`slot = page * 256 + offset`) for both components:
//!
//! * `Full` is the shared C4 = C128 page (the compressed caches and their
//!   sidecars are addressed through it, as SGLang's `full_loc // ratio`);
//! * `Swa` is the SWA page of the same 256 positions, joined to its Full page
//!   by the allocator's full -> SWA map (SGLang `SWATokenToKVPoolAllocator`).
//!
//! Every call runs on the worker's step thread. The pages the tree frees
//! (duplicates at insert, evictions, tombstoned windows) are queued by the
//! allocator and handed back to the pool ([`PagedKv::absorb_tree_frees`])
//! right after the call that produced them.

use crate::pro_flashmla_v4::{FULL_PAGE_TOKENS, SWA_WINDOW};
use crate::pro_paged_kv::{AdoptedPrefix, PagedKv, RetiredPages, TreePage};
use inferground_cache::cache::{CacheConfig, LocalOnly, PrefixCache, RequestCacheState};
use crate::pro_host_tier::cache_spec::ProCacheSpec;
use crate::pro_host_tier::host_tier;
use crate::pro_l2_backend::{AnyCopier, ProL2Backend, WorkerL2};
use inferground_cache::hicache::{DeviceKvAllocator, HiCacheController, SwaKvOps, TransferDirection, WritePolicy};
use inferground_cache::ModelCacheSpec;
use inferground_cache::page_key::Namespace;
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::spec::{PrefixHit, TreeComponent};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const PAGE: usize = FULL_PAGE_TOKENS;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn error(value: impl std::fmt::Display) -> Box<dyn std::error::Error> {
    format!("Pro prefix cache: {value}").into()
}

#[derive(Default)]
struct Queue {
    freed: Vec<TreePage>,
    /// Host tier: free pool pages the worker lent for a load-back
    /// ([`TreeAllocator::lend`]); what a load-back does not take goes back
    /// with the frees ([`TreeAllocator::return_stock`]).
    stock_full: Vec<u32>,
    stock_swa: Vec<u32>,
    full_to_swa: HashMap<u32, u32>,
    swa_to_full: HashMap<u32, u32>,
}

/// The tree's view of the pool: frees are queued for the worker to apply, the
/// full -> SWA map lives here, and with no host tier nothing is allocated.
/// Ownership errors (a partial page, an unmapped Full page) are caller bugs
/// and panic, as upstream raises.
pub struct TreeAllocator {
    queue: Mutex<Queue>,
    full_available: AtomicUsize,
    swa_available: AtomicUsize,
}

fn pages_of(slots: &[u32]) -> Vec<u32> {
    assert!(slots.len().is_multiple_of(PAGE), "{} cache slots are not whole 256-token pages", slots.len());
    slots
        .chunks(PAGE)
        .map(|chunk| {
            let page = chunk[0] / PAGE as u32;
            assert!(
                chunk.iter().enumerate().all(|(i, &slot)| slot == page * PAGE as u32 + i as u32),
                "a cache page is not one pool page"
            );
            page
        })
        .collect()
}

fn slots_of(pages: &[u32], tokens: usize) -> Tensor {
    let slots: Vec<u32> = (0..tokens).map(|i| pages[i / PAGE] * PAGE as u32 + (i % PAGE) as u32).collect();
    Tensor::from_slice(&slots)
}

impl TreeAllocator {
    fn new() -> Self {
        Self { queue: Mutex::new(Queue::default()), full_available: AtomicUsize::new(0), swa_available: AtomicUsize::new(0) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn map(&self, full: u32, swa: u32) {
        let mut q = self.lock();
        q.full_to_swa.insert(full, swa);
        q.swa_to_full.insert(swa, full);
    }

    fn swa_of(&self, full: u32) -> Option<u32> {
        self.lock().full_to_swa.get(&full).copied()
    }

    fn take_freed(&self) -> Vec<TreePage> {
        std::mem::take(&mut self.lock().freed)
    }

    /// Lend free pool pages for the next cache call's load-backs.
    pub(crate) fn lend(&self, full: Vec<u32>, swa: Vec<u32>) {
        let mut q = self.lock();
        q.stock_full.extend(full);
        q.stock_swa.extend(swa);
        self.full_available.store(q.stock_full.len() * PAGE, Ordering::Relaxed);
        self.swa_available.store(q.stock_swa.len() * PAGE, Ordering::Relaxed);
    }

    /// Hand the unused stock back with the frees.
    pub(crate) fn return_stock(&self) {
        let mut q = self.lock();
        let full = std::mem::take(&mut q.stock_full);
        let swa = std::mem::take(&mut q.stock_swa);
        q.freed.extend(full.into_iter().map(TreePage::Full).chain(swa.into_iter().map(TreePage::Swa)));
        self.full_available.store(0, Ordering::Relaxed);
        self.swa_available.store(0, Ordering::Relaxed);
    }

    /// `n` token slots (whole pages) out of one stock, or none.
    fn take_stock(&self, n: usize, swa: bool) -> Option<Vec<u32>> {
        if !n.is_multiple_of(PAGE) {
            return None;
        }
        let mut q = self.lock();
        let stock = if swa { &mut q.stock_swa } else { &mut q.stock_full };
        let pages = n / PAGE;
        if stock.len() < pages {
            return None;
        }
        let taken = stock.split_off(stock.len() - pages);
        let left = stock.len() * PAGE;
        if swa { self.swa_available.store(left, Ordering::Relaxed) } else { self.full_available.store(left, Ordering::Relaxed) }
        Some(taken)
    }

    /// The SWA host pool's device hooks: a load-back's SWA pages come from
    /// the stock, and freeing them queues them for the worker.
    pub(crate) fn swa_hooks(self: &Arc<Self>) -> inferground_cache::hicache::DevicePoolHooks {
        let (a, f) = (Arc::clone(self), Arc::clone(self));
        inferground_cache::hicache::DevicePoolHooks {
            alloc: Box::new(move |n| a.take_stock(n, true).map(|pages| slots_of(&pages, n))),
            free: Box::new(move |slots: &Tensor| {
                let mut q = f.lock();
                let pages = pages_of(&slots.to_vec());
                // Free at once, as `free` below.
                f.swa_available.fetch_add(pages.len() * PAGE, Ordering::Relaxed);
                for page in pages {
                    q.freed.push(TreePage::Swa(page));
                }
            }),
            evict: None,
        }
    }
}

impl DeviceKvAllocator<WorkerL2> for TreeAllocator {
    /// SGLang's SWA allocator `alloc`: Full and SWA pages together, mapped
    /// (only from the stock a worker lent for a load-back; none otherwise).
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let full = self.take_stock(n, false)?;
        let Some(swa) = self.take_stock(n, true) else {
            self.lend(full, Vec::new());
            return None;
        };
        for (&f, &s) in full.iter().zip(&swa) {
            self.map(f, s);
        }
        Some(slots_of(&full, n))
    }

    /// SGLang's SWA allocator `free`: a Full page and the SWA page it maps. They go back to the
    /// pool at the next settle and count as free at once: an eviction walk stops when the free
    /// size reaches its target, so without them it ran on through every unlocked page of the tree.
    fn free(&self, indices: &Tensor) {
        let mut q = self.lock();
        let (mut full, mut swa) = (0, 0);
        for page in pages_of(&indices.to_vec()) {
            q.freed.push(TreePage::Full(page));
            full += 1;
            if let Some(mapped) = q.full_to_swa.remove(&page) {
                q.swa_to_full.remove(&mapped);
                q.freed.push(TreePage::Swa(mapped));
                swa += 1;
            }
        }
        self.full_available.fetch_add(full * PAGE, Ordering::Relaxed);
        self.swa_available.fetch_add(swa * PAGE, Ordering::Relaxed);
    }

    fn available_size(&self) -> usize {
        self.full_available.load(Ordering::Relaxed)
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &crate::pro_l2_backend::Opaque) {}

    fn swa_ops(&self) -> Option<&dyn SwaKvOps> {
        Some(self)
    }
}

impl SwaKvOps for TreeAllocator {
    fn swa_available_size(&self) -> usize {
        self.swa_available.load(Ordering::Relaxed)
    }

    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor {
        let q = self.lock();
        let slots: Vec<u32> = full
            .to_vec()
            .into_iter()
            .map(|slot| {
                let page = slot / PAGE as u32;
                let swa = q.full_to_swa.get(&page).unwrap_or_else(|| panic!("Full page {page} has no SWA page"));
                swa * PAGE as u32 + slot % PAGE as u32
            })
            .collect();
        Tensor::from_slice(&slots)
    }

    fn set_full_to_swa_mapping(&self, full: &Tensor, swa: &Tensor) {
        let mut q = self.lock();
        for (f, s) in pages_of(&full.to_vec()).into_iter().zip(pages_of(&swa.to_vec())) {
            q.full_to_swa.insert(f, s);
            q.swa_to_full.insert(s, f);
        }
    }

    fn clear_full_to_swa_mapping(&self, full: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&full.to_vec()) {
            if let Some(swa) = q.full_to_swa.remove(&page) {
                q.swa_to_full.remove(&swa);
            }
        }
    }

    /// Upstream `free_swa`: free the SWA peers of these Full slots and clear
    /// their mapping; the Full pages stay. A Full page with no peer (a
    /// tombstone) is skipped.
    fn free_swa(&self, full: &Tensor) {
        let mut q = self.lock();
        let mut freed = 0;
        for page in pages_of(&full.to_vec()) {
            if let Some(swa) = q.full_to_swa.remove(&page) {
                q.swa_to_full.remove(&swa);
                q.freed.push(TreePage::Swa(swa));
                freed += 1;
            }
        }
        // Free at once, as `free`: the tree's SWA eviction walk stops on this size.
        self.swa_available.fetch_add(freed * PAGE, Ordering::Relaxed);
    }

    /// Upstream `alloc_full_only`: Full pages from the lent stock, unmapped.
    fn alloc_full_only(&self, n: usize) -> Option<Tensor> {
        self.take_stock(n, false).map(|pages| slots_of(&pages, n))
    }

    /// Upstream `free_full_only`: free the Full pages only and leave the
    /// mapping alone; the same eviction may pass these Full slots to
    /// [`SwaKvOps::free_swa`] next, which needs it to find the SWA peers.
    fn free_full_only(&self, full: &Tensor) {
        let mut q = self.lock();
        let pages = pages_of(&full.to_vec());
        // Free at once, as `free`: the tree's Full eviction walk (which frees through here with
        // SWA on) stops on this size.
        self.full_available.fetch_add(pages.len() * PAGE, Ordering::Relaxed);
        for page in pages {
            q.freed.push(TreePage::Full(page));
        }
    }
}

/// A request's cache namespace: its `cache_salt` (vLLM), or the default.
fn namespace(salt: Option<&str>) -> Namespace<'_> {
    Namespace { extra_key: None, cache_salt: salt.filter(|s| !s.is_empty()) }
}

/// One owner's host tier (L2). Write-through (SGLang 297e):
/// every page the tree takes is backed up to host; a device eviction keeps it
/// on the host, and a later match loads it back before the request's prefill.
pub struct HostTier {
    /// Pool declarations (the same as the front end's).
    pub spec: ProCacheSpec,
    /// This rank's share of `--kv-host-cache-size`.
    pub host_bytes: u64,
    /// Device page counts the host split scales (SGLang's host page ratio).
    pub device_full_pages: u64,
    pub device_swa_pages: u64,
    /// The device side of the copies.
    pub copier: AnyCopier,
    /// A disk tier (L3) behind the host tier.
    pub disk: Option<DiskTier>,
}

/// One owner's disk tier: files under `dir` (this rank's
/// directory under `--kv-disk-cache-dir`), at most `bytes` of them, read and
/// written through the host pools (`host_io`).
pub struct DiskTier {
    pub dir: std::path::PathBuf,
    pub bytes: u64,
    pub host_io: Arc<dyn inferground_cache::storage::HostPageIo>,
    /// Free filesystem bytes the tier leaves alone ([`DISK_MIN_FREE_BYTES`]);
    /// a write that would cross it is skipped.
    pub min_free_bytes: u64,
}

/// The disk tier keeps this much of its filesystem free (it evicts its own
/// files first, and a write that would cross it is skipped).
pub const DISK_MIN_FREE_BYTES: u64 = 1 << 30;

/// Most SWA pages a load-back takes: the window before a hit spans at most
/// two pages.
const LOAD_BACK_SWA_PAGES: usize = 2;

struct Admitted {
    state: RequestCacheState,
    adoption: Option<AdoptedPrefix>,
    /// The prompt and namespace, for the checkpoint after the prefill
    /// (SGLang `checkpoint_kv_cache`), and whether it ran.
    prompt: Vec<u32>,
    salt: Option<String>,
    checkpointed: bool,
}

// `inferground_cache` does not export its key trait, so each key type gets its
// own concrete copy of the per-owner state (as GLM53's capacity cache).
/// What the insert after prefill did for one request ([`owner_cache`]'s `checkpoint_one`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointOutcome {
    /// The prompt's pages went into the tree.
    Inserted,
    /// Nothing past the borrowed prefix to add.
    Nothing,
    /// The request's pages do not cover the prompt yet.
    PagesShort,
    /// The live SWA run no longer starts at the first private page: decode moved the window
    /// on before the checkpoint, so the prompt never reaches the tree.
    WindowGone,
    /// A page boundary's compressor state rows were not recorded, so the run stops there.
    StateRowsMissing,
}

impl CheckpointOutcome {
    fn label(self) -> &'static str {
        match self {
            Self::Inserted => "inserted",
            Self::Nothing => "nothing",
            Self::PagesShort => "pages_short",
            Self::WindowGone => "window_gone",
            Self::StateRowsMissing => "state_rows_missing",
        }
    }
}

/// One owner's insert outcomes (cumulative): prompts checkpointed after their prefill, the
/// checkpoints skipped (pages short, window gone, compressor state rows missing), and finishes
/// whose every new page was a tombstone (harmless after a checkpoint; `finish_tombstone_lost`
/// counts those whose prompt never reached the tree).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointCounts {
    pub checkpoints: u64,
    pub checkpoint_page_skips: u64,
    pub checkpoint_window_skips: u64,
    pub checkpoint_state_skips: u64,
    pub finish_tombstone_skips: u64,
    /// Of those, the finishes whose prompt had not gone in before (no checkpoint insert, no hit
    /// covering it): the prompt is lost to the tree. Near zero when serving is healthy.
    pub finish_tombstone_lost: u64,
    /// Finishes freed without an insert because the bookkeeping disagreed (`finish_skips`),
    /// by the first disagreement: the KV cursor ahead of / behind the committed tokens, too
    /// few pages for them, or a borrowed prefix that is not the tree pages the request holds.
    pub finish_skip_cursor_ahead: u64,
    pub finish_skip_cursor_behind: u64,
    pub finish_skip_pages: u64,
    pub finish_skip_protected: u64,
    /// Over the cursor-ahead skips: rows past the committed tokens, summed and largest.
    pub finish_skip_ahead_rows: u64,
    pub finish_skip_ahead_max: u64,
    /// Finishes inserted although the KV cursor was ahead of the committed tokens by at most
    /// the draft rows of one verify step (MTP: the request stopped on its accepted draft).
    pub finish_ahead_inserts: u64,
}

/// MTP: a verify step writes the last token's row and its drafts; a request that stops on an
/// accepted draft's token (max_tokens, or a stop token among the accepted) ends with the KV
/// cursor up to the draft rows past its committed tokens (the prompt and every output but the
/// last). Those rows hold the request's own next tokens, so the committed tokens' rows are
/// exact and the finish inserts them; a larger gap is bookkeeping the cache cannot reconcile.
const FINISH_DRAFT_ROWS: usize = crate::pro_schedule::MTP_VERIFY_LANES - 1;

/// `IG_PRO_PREFIX_CKPT_LOG=1` (diagnostic): one stderr line per checkpoint attempt and per
/// tombstone-skipped finish.
fn ckpt_log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_PREFIX_CKPT_LOG").as_deref() == Ok("1"))
}

fn checkpoint_log(request: u64, prompt: usize, view: &RetiredPages, outcome: &str, run: usize) {
    if ckpt_log_on() {
        eprintln!(
            "PRO_PREFIX_CKPT {{\"request\":{request},\"prompt\":{prompt},\"cursor\":{},\"swa_first\":{},\"tree_swa\":{},\"swa_pages\":{},\"state_rows\":{},\"run\":{run},\"outcome\":\"{outcome}\"}}",
            view.cursor, view.swa_first, view.tree_swa, view.swa.len(), view.state_rows.len()
        );
    }
}

fn finish_skip_log(request: u64, prompt: usize, tokens: usize, view: &RetiredPages, protected: usize, reason: &str) {
    if ckpt_log_on() {
        eprintln!(
            "PRO_PREFIX_FINISH_SKIP {{\"request\":{request},\"prompt\":{prompt},\"tokens\":{tokens},\"cursor\":{},\"full_pages\":{},\"protected\":{protected},\"tree_full\":{},\"reason\":\"{reason}\"}}",
            view.cursor, view.full.len(), view.tree_full
        );
    }
}

fn finish_log(request: u64, prompt: usize, tokens: usize, evicted: usize, insert_end: usize, lost: bool) {
    if ckpt_log_on() {
        eprintln!(
            "PRO_PREFIX_FINISH_TOMBSTONE {{\"request\":{request},\"prompt\":{prompt},\"tokens\":{tokens},\"evicted\":{evicted},\"insert_end\":{insert_end},\"lost\":{lost}}}"
        );
    }
}

macro_rules! owner_cache {
    ($name:ident, $key:ty, $shift:expr) => {
        struct $name {
            cache: PrefixCache<$key, WorkerL2, TreeAllocator, LocalOnly>,
            alloc: Arc<TreeAllocator>,
            /// Per admitted request (front-end key): cache state from
            /// admission to retirement.
            requests: HashMap<u64, Admitted>,
            /// Finishes freed without an insert (tokens and pages disagreed).
            finish_skips: u64,
            /// The insert-after-prefill and finish outcomes ([`CheckpointCounts`]).
            counts: CheckpointCounts,
            /// With a host tier: the last layer a load-back's forward waits
            /// for (the first version waits for every layer before the
            /// prefill; per-layer overlap is 3.1b).
            last_layer: Option<u32>,
            /// A disk tier is attached.
            storage: bool,
        }

        impl $name {
            fn new(host: Option<HostTier>) -> Result<Self> {
                let alloc = Arc::new(TreeAllocator::new());
                let Some(tier) = host else {
                    let config = CacheConfig {
                        page_size: PAGE,
                        components: vec![
                            TreeComponent::Full,
                            TreeComponent::Swa { window_tokens: SWA_WINDOW as u32, request_ring: false },
                        ],
                        sidecars: Vec::new(),
                        eviction_policy: "lru".into(),
                        write_policy: None,
                    };
                    let cache = PrefixCache::new(config, Arc::clone(&alloc), None, LocalOnly).map_err(error)?;
                    return Ok(Self { cache, alloc, requests: HashMap::new(), finish_skips: 0, counts: CheckpointCounts::default(), last_layer: None, storage: false });
                };
                let decls = tier.spec.pools();
                let layers = decls.iter().map(|decl| decl.layout.layers).max().unwrap_or(1).max(1);
                let backend = Arc::new(ProL2Backend::new(tier.copier, decls.iter().map(|decl| (decl.name, decl.layout.layers))));
                let pools = host_tier::host_pools(&tier.spec, alloc.swa_hooks(), tier.host_bytes, tier.device_full_pages, tier.device_swa_pages);
                let controller = HiCacheController::new(backend, Arc::clone(&alloc), pools.group, PAGE, layers, WritePolicy::WriteThrough, false);
                let config = host_tier::cache_config(&tier.spec, Some(WritePolicy::WriteThrough));
                let mut cache = PrefixCache::new(config, Arc::clone(&alloc), Some(controller), LocalOnly).map_err(error)?;
                let mut storage = false;
                if let Some(disk) = tier.disk {
                    use inferground_cache::storage::{EvictionConfig, FileBackend, FileStorageConfig};
                    let files = FileBackend::open(FileStorageConfig {
                        dir: disk.dir.clone(),
                        format_tag: tier.spec.storage_format_tag().to_string(),
                        eviction: EvictionConfig {
                            max_size_bytes: disk.bytes,
                            min_free_bytes: disk.min_free_bytes,
                            ..EvictionConfig::default()
                        },
                    });
                    match files {
                        Ok(files) => {
                            cache = cache
                                .with_storage(Arc::new(files), disk.host_io, inferground_cache::cache::StorageConfig::default(),
                                              &host_tier::storage_labels(&tier.spec))
                                .map_err(error)?;
                            storage = true;
                        }
                        // An unusable directory degrades to the memory tiers.
                        Err(failure) => eprintln!(
                            "PRO_DISK_TIER_OFF {}",
                            serde_json::json!({"dir": disk.dir.display().to_string(), "error": failure.to_string()})
                        ),
                    }
                }
                Ok(Self { cache, alloc, requests: HashMap::new(), finish_skips: 0, counts: CheckpointCounts::default(), last_layer: Some(layers - 1), storage })
            }

            /// Hand the tree's queued frees to the pool and refresh its free sizes.
            fn settle(&mut self, pages: &mut PagedKv) -> Result<()> {
                let freed = self.alloc.take_freed();
                if !freed.is_empty() {
                    pages.absorb_tree_frees(freed).map_err(error)?;
                }
                let free = pages.available();
                self.alloc.full_available.store(free.c4.min(free.c128) * PAGE, Ordering::Relaxed);
                self.alloc.swa_available.store(free.swa * PAGE, Ordering::Relaxed);
                Ok(())
            }

            fn admit(&mut self, key: u64, salt: Option<&str>, prompt: &[u32], pages: &mut PagedKv) -> Result<PrefixHit> {
                if self.requests.contains_key(&key) {
                    return Err(error("a request is admitted to the cache twice"));
                }
                // Disk tier: pull the uncached part from the disk tier into
                // the host tier first (upstream prefetch_from_storage before
                // admission), so the match below hits it there. The first
                // version waits for it here, within the cache's own timeout.
                if self.storage {
                    self.prefetch_from_storage(prompt, salt)?;
                }
                // A host-tier load-back takes its device pages from free ones
                // the pool lends for this match; the rest go straight back.
                if self.last_layer.is_some() {
                    let (full, swa) = pages.lend_to_tree(prompt.len() / PAGE, LOAD_BACK_SWA_PAGES).map_err(error)?;
                    self.alloc.lend(full, swa);
                }
                let matched = self.cache.match_prefix(prompt, namespace(salt));
                self.alloc.return_stock();
                let matched = matched.map_err(error)?;
                if matched.hit.storage_len != 0 || (matched.hit.host_len != 0 && self.last_layer.is_none()) {
                    return Err(error("the cache matched a tier it does not have"));
                }
                if matched.hit.host_len != 0 {
                    self.load_back()?;
                }
                let length = (matched.hit.device_len + matched.hit.host_len) as usize;
                let adoption = if length == 0 {
                    None
                } else {
                    let full = pages_of(&matched.device_indices.to_vec());
                    // SGLang's validator: the 128 positions before the hit end
                    // have SWA, so the last page is mapped.
                    let last = *full.last().expect("a hit has pages");
                    let swa = self.alloc.swa_of(last).ok_or_else(|| error("a hit's last page has no SWA page"))?;
                    Some(AdoptedPrefix { length, swa_first: full.len() - 1, swa: vec![swa], full })
                };
                let hit = matched.hit;
                let state = matched.cache_state();
                // SGLang inserts the window at a branch point early, before
                // the request's decode frees it; keep that SWA page instead.
                if let Some(branching) = state.swa_branching_seqlen.filter(|&b| b > length && b.is_multiple_of(PAGE)) {
                    let request = crate::pro_schedule::RequestId { epoch: pages.config().epoch, ordinal: key };
                    pages.pin_swa_page(request, branching / PAGE - 1).map_err(error)?;
                }
                self.requests.insert(key, Admitted {
                    state, adoption, prompt: prompt.to_vec(), salt: salt.map(str::to_owned), checkpointed: false,
                });
                self.settle(pages)?;
                Ok(hit)
            }

            /// SGLang `checkpoint_kv_cache`: every admitted request whose
            /// prefill is done publishes its prompt now, so the prompt's
            /// window pages are the tree's before decode moves past them (at
            /// finish they would be gone). The live SWA run is mapped as at
            /// finish, but only when it starts at the request's first private
            /// live page; otherwise the prompt goes in with its window evicted.
            /// A request with a branch-point pin keeps the finish-only path.
            fn checkpoint_ready(&mut self, pages: &mut PagedKv) -> Result<()> {
                let epoch = pages.config().epoch;
                let keys: Vec<u64> = self.requests.iter().filter(|(_, a)| !a.checkpointed).map(|(&k, _)| k).collect();
                for key in keys {
                    let request = crate::pro_schedule::RequestId { epoch, ordinal: key };
                    let Some((slot, view, pinned)) = pages.checkpoint_pages(request).map_err(error)? else { continue };
                    let admitted = self.requests.get_mut(&key).expect("listed");
                    if view.cursor < admitted.prompt.len() {
                        continue;
                    }
                    admitted.checkpointed = true;
                    if pinned {
                        checkpoint_log(key, admitted.prompt.len(), &view, "pinned", 0);
                        continue;
                    }
                    let prompt = std::mem::take(&mut admitted.prompt);
                    let salt = admitted.salt.clone();
                    let mut state = std::mem::replace(&mut admitted.state, RequestCacheState::admitted(&PrefixHit::NONE));
                    let result = self.checkpoint_one(request, slot, &view, &prompt, salt.as_deref(), &mut state, pages);
                    self.requests.get_mut(&key).expect("listed").state = state;
                    let (outcome, run) = result?;
                    match outcome {
                        CheckpointOutcome::Inserted => self.counts.checkpoints += 1,
                        CheckpointOutcome::Nothing => {}
                        CheckpointOutcome::PagesShort => self.counts.checkpoint_page_skips += 1,
                        CheckpointOutcome::WindowGone => self.counts.checkpoint_window_skips += 1,
                        CheckpointOutcome::StateRowsMissing => self.counts.checkpoint_state_skips += 1,
                    }
                    checkpoint_log(key, prompt.len(), &view, outcome.label(), run);
                }
                self.settle(pages)
            }

            #[allow(clippy::too_many_arguments)]
            fn checkpoint_one(
                &mut self, request: crate::pro_schedule::RequestId, slot: crate::pro_schedule::SlotId,
                view: &RetiredPages, prompt: &[u32], salt: Option<&str>, state: &mut RequestCacheState,
                pages: &mut PagedKv,
            ) -> Result<(CheckpointOutcome, usize)> {
                let protected = state.protected_len;
                let covered = prompt.len().saturating_sub($shift) / PAGE * PAGE;
                if covered <= protected {
                    return Ok((CheckpointOutcome::Nothing, 0));
                }
                if view.full.len() * PAGE < covered {
                    return Ok((CheckpointOutcome::PagesShort, 0));
                }
                // Map the live run ending at the last covered page, as at
                // finish, if it starts at the first private live page.
                let private_from = view.swa_first.max(view.tree_swa);
                let mut run = Vec::new();
                // Why the run stopped short of the first private page, if it did.
                let mut stop = CheckpointOutcome::WindowGone;
                for logical in (private_from..covered / PAGE).rev() {
                    let Some(&page) = view.swa.get(logical.wrapping_sub(view.swa_first)) else { break };
                    if !view.state_rows.contains(&logical) {
                        stop = CheckpointOutcome::StateRowsMissing;
                        break;
                    }
                    run.push((logical, page));
                }
                run.reverse();
                // An insert whose every new page is a tombstone could never hit
                // and leaves the tree's walk short of it: skip it (as finish does).
                let (evicted, swa_end) = match run.first() {
                    Some(&(first, _)) if first == private_from => (first * PAGE, covered / PAGE),
                    _ => return Ok((stop, run.len())),
                };
                for &(logical, page) in &run {
                    self.alloc.map(view.full[logical], page);
                }
                state.swa_evicted_seqlen = state.swa_evicted_seqlen.max(evicted);
                let done = self
                    .cache
                    .cache_checkpoint(prompt, &slots_of(&view.full, prompt.len().min(view.full.len() * PAGE)), namespace(salt), state)
                    .map_err(error)?;
                let tree_full = pages_of(&done.tree_indices.to_vec());
                // Where the tree held a page already, the request now reads the
                // tree's page and its SWA peer (its own duplicates were freed).
                let rebind: Vec<(usize, u32)> = run.iter()
                    .filter_map(|&(logical, page)| {
                        let tree_page = *tree_full.get(logical)?;
                        let peer = self.alloc.swa_of(tree_page)?;
                        (peer != page).then_some((logical, peer))
                    })
                    .collect();
                pages.commit_checkpoint(request, slot, &tree_full, swa_end.min(tree_full.len()).max(view.tree_swa), &rebind)
                    .map_err(error)?;
                Ok((CheckpointOutcome::Inserted, run.len()))
            }

            fn prefetch_from_storage(&mut self, prompt: &[u32], salt: Option<&str>) -> Result<()> {
                use inferground_cache::cache::PrefetchStatus;
                let Some(id) = self.cache.prefetch(prompt, namespace(salt)).map_err(error)? else { return Ok(()) };
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    if let PrefetchStatus::Done { .. } = self.cache.poll_prefetch(id).map_err(error)? {
                        return Ok(());
                    }
                    if std::time::Instant::now() >= deadline {
                        // A stuck disk only costs the hit.
                        return self.cache.cancel_prefetch(id).map_err(error);
                    }
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }

            /// Issue the queued load-backs and order the forward stream after
            /// every layer of them (the first version: before the prefill).
            fn load_back(&mut self) -> Result<()> {
                let Some(last) = self.last_layer else { return Ok(()) };
                if let Some(index) = self.cache.start_loading().map_err(error)? {
                    let counter = self.cache.controller().ok_or_else(|| error("a load-back with no controller"))?.layer_done_counter();
                    counter.set_consumer(index);
                    counter.wait_until(last);
                }
                Ok(())
            }

            /// The request runs from 0 instead of its hit: release the lock
            /// and count it as a miss from now on.
            fn decline(&mut self, key: u64, pages: &mut PagedKv) -> Result<()> {
                if let Some(admitted) = self.requests.get_mut(&key) {
                    if let Some(lock) = admitted.state.lock.take() {
                        self.cache.release(lock).map_err(error)?;
                    }
                    admitted.state = RequestCacheState::admitted(&PrefixHit::NONE);
                    admitted.adoption = None;
                    pages.drop_pin(crate::pro_schedule::RequestId { epoch: pages.config().epoch, ordinal: key });
                }
                self.settle(pages)
            }

            fn take_adoption(&mut self, key: u64) -> Option<AdoptedPrefix> {
                self.requests.get_mut(&key).and_then(|admitted| admitted.adoption.take())
            }

            /// Join a retired request's SWA pages to their Full pages for the
            /// insert, and say where its window counts as evicted.
            ///
            /// The tree reads every position from `swa_evicted_seqlen` on as
            /// mapped, so the mapped pages must be one contiguous run that
            /// ends at the insert's last complete page. A page whose C4 state
            /// rows are not page-scoped ends the run (its boundary must never
            /// hit); everything before it counts as evicted. With a pinned
            /// branch point the insert stops at the branch, so only the
            /// pinned page matters. Returns the SWA pages left unmapped (the
            /// caller frees them) and the evicted position.
            fn map_live(&self, retired: &RetiredPages, tokens: usize, branching: Option<usize>) -> (Vec<u32>, usize) {
                let private_from = retired.swa_first.max(retired.tree_swa);
                let mut live: Vec<(usize, u32)> = (private_from..retired.swa_first + retired.swa.len())
                    .map(|logical| (logical, retired.swa[logical - retired.swa_first]))
                    .chain(retired.pinned_swa)
                    .collect();
                live.sort_unstable();
                let valid = |logical: usize| retired.state_rows.contains(&logical) && (logical + 1) * PAGE <= tokens;
                let run: Vec<(usize, u32)> = match branching {
                    Some(branch) => {
                        let logical = branch / PAGE - 1;
                        live.iter().copied().filter(|&(l, _)| l == logical && valid(l)).collect()
                    }
                    None => {
                        let end = tokens / PAGE;
                        let mut run = Vec::new();
                        for &(logical, page) in live.iter().rev().filter(|&&(l, _)| l < end) {
                            if valid(logical) && run.last().is_none_or(|&(next, _)| next == logical + 1) && logical + 1 + run.len() == end {
                                run.push((logical, page));
                            } else {
                                break;
                            }
                        }
                        run
                    }
                };
                for &(logical, page) in &run {
                    self.alloc.map(retired.full[logical], page);
                }
                let evicted = match (branching, run.first(), run.last()) {
                    (Some(_), Some(&(logical, _)), _) => logical * PAGE,
                    (Some(branch), None, _) => branch,
                    (None, _, Some(&(logical, _))) => logical * PAGE,
                    (None, _, None) => tokens / PAGE * PAGE,
                };
                let unmapped = live.into_iter().filter(|entry| !run.contains(entry)).map(|(_, page)| page).collect();
                (unmapped, evicted)
            }

            fn free_unmapped(&self, unmapped: Vec<u32>) {
                self.alloc.lock().freed.extend(unmapped.into_iter().map(TreePage::Swa));
            }

            /// Free a retired request's own pages from logical page
            /// `from_page` (never the tree's), through the composite free: a
            /// Full page and the SWA page still mapped to it. Call after
            /// [`Self::map_live`]; a page the tree already took or freed is
            /// no longer mapped, so nothing is freed twice.
            fn free_private(&mut self, retired: &RetiredPages, from_page: usize) {
                let mut q = self.alloc.lock();
                for &page in retired.full.iter().skip(from_page.max(retired.tree_full)) {
                    q.freed.push(TreePage::Full(page));
                    if let Some(swa) = q.full_to_swa.remove(&page) {
                        q.swa_to_full.remove(&swa);
                        q.freed.push(TreePage::Swa(swa));
                    }
                }
            }

            fn finish(
                &mut self,
                key: u64,
                salt: Option<&str>,
                tokens: &[u32],
                prompt_len: usize,
                retired: RetiredPages,
                pages: &mut PagedKv,
            ) -> Result<()> {
                // A request no match saw (submitted on a path that does not
                // match, as the chained full prefill's) finishes as a cold one.
                let mut state = match self.requests.remove(&key) {
                    Some(Admitted { state, .. }) => state,
                    None if retired.tree_full == 0 && retired.tree_swa == 0 => {
                        RequestCacheState::admitted(&PrefixHit::NONE)
                    }
                    None => return Err(error("a request holds tree pages the cache never lent it")),
                };
                let protected = state.protected_len;
                let draft_rows = retired.cursor.checked_sub(tokens.len()).filter(|&ahead| ahead <= FINISH_DRAFT_ROWS);
                // Bookkeeping the worker cannot reconcile is never fatal to
                // serving: the request's pages are freed without an insert.
                if draft_rows.is_none() || retired.full.len() * PAGE < tokens.len()
                    || protected != retired.tree_full * PAGE
                {
                    let reason = if retired.cursor > tokens.len() {
                        let ahead = (retired.cursor - tokens.len()) as u64;
                        self.counts.finish_skip_cursor_ahead += 1;
                        self.counts.finish_skip_ahead_rows += ahead;
                        self.counts.finish_skip_ahead_max = self.counts.finish_skip_ahead_max.max(ahead);
                        "cursor_ahead"
                    } else if retired.cursor < tokens.len() {
                        self.counts.finish_skip_cursor_behind += 1;
                        "cursor_behind"
                    } else if retired.full.len() * PAGE < tokens.len() {
                        self.counts.finish_skip_pages += 1;
                        "pages"
                    } else {
                        self.counts.finish_skip_protected += 1;
                        "protected"
                    };
                    finish_skip_log(key, prompt_len, tokens.len(), &retired, protected, reason);
                    if let Some(lock) = state.lock.take() {
                        self.cache.release(lock).map_err(error)?;
                    }
                    let (unmapped, _) = self.map_live(&retired, retired.cursor, None);
                    self.free_unmapped(unmapped);
                    self.free_private(&retired, 0);
                    self.finish_skips += 1;
                    return self.settle(pages);
                }
                if draft_rows.is_some_and(|ahead| ahead > 0) {
                    self.counts.finish_ahead_inserts += 1;
                }
                // A request that retires before writing past the prefix it
                // borrowed has nothing to add: release its lock (SGLang caches
                // an aborted request without inserting).
                // cache_finished cuts the insert at a branch point past the
                // borrowed prefix (upstream prepare_for_caching_req).
                let branching = state.swa_branching_seqlen
                    .filter(|&b| b > protected && b + $shift <= tokens.len() && b.is_multiple_of(PAGE));
                let (unmapped, evicted) = self.map_live(&retired, tokens.len(), branching);
                self.free_unmapped(unmapped);
                let covered = tokens.len().saturating_sub($shift) / PAGE * PAGE;
                // An insert whose every new page is a tombstone could never
                // hit, and the tree would hand all of it back as unprotected
                // (its own walk stops at the first missing window): skip it.
                let insert_end = branching.unwrap_or(covered);
                if covered >= protected && covered != 0 && evicted >= insert_end {
                    // Every new page is a tombstone. Harmless when the prompt already went in (its
                    // checkpoint, or a hit covering it); otherwise the prompt is lost to the tree.
                    self.counts.finish_tombstone_skips += 1;
                    let prompt_pages = prompt_len.saturating_sub($shift) / PAGE * PAGE;
                    let lost = state.inserted_len.max(protected) < prompt_pages;
                    if lost {
                        self.counts.finish_tombstone_lost += 1;
                    }
                    finish_log(key, prompt_len, tokens.len(), evicted, insert_end, lost);
                }
                if covered < protected || covered == 0 || evicted >= insert_end {
                    if let Some(lock) = state.lock.take() {
                        self.cache.release(lock).map_err(error)?;
                    }
                    self.free_private(&retired, 0);
                    return self.settle(pages);
                }
                state.swa_evicted_seqlen = state.swa_evicted_seqlen.max(evicted);
                let done = self
                    .cache
                    .cache_finished(tokens, &slots_of(&retired.full, tokens.len()), prompt_len, namespace(salt), &mut state)
                    .map_err(error)?;
                if !done.free_from.is_multiple_of(PAGE) || done.free_from < protected {
                    return Err(error("cache hand-off boundaries are not pages past the borrowed prefix"));
                }
                // The tree now owns or has freed every page before `free_from`.
                self.free_private(&retired, done.free_from / PAGE);
                self.settle(pages)
            }

            /// A matched request that retires without finishing (never
            /// served, or cancelled): release its lock and free its pages.
            fn release(&mut self, key: u64, retired: Option<&RetiredPages>, pages: &mut PagedKv) -> Result<()> {
                if retired.is_none() {
                    pages.drop_pin(crate::pro_schedule::RequestId { epoch: pages.config().epoch, ordinal: key });
                }
                if let Some(lock) = self.requests.remove(&key).and_then(|admitted| admitted.state.lock) {
                    self.cache.release(lock).map_err(error)?;
                }
                if let Some(retired) = retired {
                    let (unmapped, _) = self.map_live(retired, retired.cursor, None);
                    self.free_unmapped(unmapped);
                    self.free_private(retired, 0);
                }
                self.settle(pages)
            }

            fn evict(&mut self, tokens: usize, pages: &mut PagedKv) -> Result<usize> {
                let evicted = self.cache.evict_for_alloc(tokens).map_err(error)?;
                self.settle(pages)?;
                Ok(evicted)
            }

            /// `/flush_cache`: evict every unlocked device node (host copies
            /// stay) and/or every host page, once the copies in flight have
            /// landed. Write-throughs first: a device flush must not drop a
            /// node whose host copy is half written, and a host flush would
            /// miss a copy landing after it. For the host tier also the disk
            /// backups: a node being backed up is host-locked until the backup
            /// retires (as upstream), so `evict_host` would skip it and leave
            /// the host tier holding it. Waits at most `wait`; with copies
            /// still in flight then, nothing is evicted and the answer is
            /// `Busy` (the front end asks again within its timeout).
            fn flush(&mut self, device: bool, host: bool, pages: &mut PagedKv, wait: std::time::Duration)
                -> Result<FlushOutcome>
            {
                let deadline = std::time::Instant::now() + wait;
                loop {
                    self.cache.check_events().map_err(error)?;
                    let write_throughs = if device || host { self.cache.pending_write_throughs() } else { 0 };
                    let backups = if host { self.cache.pending_storage_backups() } else { 0 };
                    if write_throughs == 0 && backups == 0 {
                        break;
                    }
                    if std::time::Instant::now() >= deadline {
                        self.settle(pages)?;
                        return Ok(FlushOutcome::Busy { write_throughs, backups });
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                let mut evicted = (0, 0);
                if device {
                    evicted.0 = self.cache.evict_for_alloc(usize::MAX / 2).map_err(error)?;
                }
                if host && self.last_layer.is_some() {
                    evicted.1 = self.cache.evict_host(usize::MAX / 2).map_err(error)?;
                }
                self.settle(pages)?;
                Ok(FlushOutcome::Flushed { device: evicted.0, host: evicted.1 })
            }

            fn check_events(&mut self, pages: &mut PagedKv) -> Result<()> {
                self.cache.check_events().map_err(error)?;
                self.settle(pages)
            }

            fn ensure_room(&mut self, pages: &mut PagedKv, fresh: usize, stats: &mut CacheStats) -> Result<()> {
                let short = pages.reserve_shortfall(fresh);
                let full = short.c4.max(short.c128) * PAGE;
                let swa = short.swa * PAGE;
                if full == 0 && swa == 0 {
                    return Ok(());
                }
                let started = std::time::Instant::now();
                let (evicted_full, evicted_swa) = self.cache.evict_for_alloc_components(full, swa).map_err(error)?;
                self.settle(pages)?;
                stats.evictions += 1;
                stats.evicted_full_tokens += evicted_full as u64;
                stats.evicted_swa_tokens += evicted_swa as u64;
                stats.evict_ns += started.elapsed().as_nanos() as u64;
                Ok(())
            }

            fn finish_skips(&self) -> u64 {
                self.finish_skips
            }

            fn checkpoint_counts(&self) -> CheckpointCounts {
                self.counts
            }

            fn tree_tokens(&self) -> (usize, usize) {
                let (full, full_locked) = self.cache.device_sizes();
                let (swa, swa_locked) = self.cache.swa_sizes();
                (full + full_locked, swa + swa_locked)
            }

            fn held_locks(&self) -> usize {
                self.cache.held_locks()
            }
        }
    };
}
// The key of `n` tokens has `n` atoms, or `n - 1` bigrams.
owner_cache!(TokenCache, Vec<i64>, 0);
owner_cache!(BigramCache, Vec<(i64, i64)>, 1);

/// Form B: one owner's eviction counters (the GPU check reports them with the
/// official run's cost of the cache).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub evictions: u64,
    pub evicted_full_tokens: u64,
    pub evicted_swa_tokens: u64,
    pub evict_ns: u64,
    /// Finishes freed without an insert because tokens and pages disagreed.
    pub finish_skips: u64,
    /// How the inserts after prefill and at finish went ([`CheckpointCounts`]).
    pub checkpoints: CheckpointCounts,
    /// Time in each tree operation (ns, cumulative): the match and lock at
    /// admission, the insert at finish, the unlock of a request retired
    /// unfinished, the insert after prefill, the per-step event check and
    /// the room check before a step (its evictions included).
    pub admit_ns: u64,
    pub finish_ns: u64,
    pub release_ns: u64,
    pub checkpoint_ns: u64,
    pub check_events_ns: u64,
    pub ensure_room_ns: u64,
}

/// One DP owner's prefix cache. Keys are bigrams when NextN drafts run
/// (SGLang's EAGLE keys), so a cached page's draft KV saw the same next token.
pub struct ProPrefixCache(Inner, CacheStats, Option<usize>);

/// How long `/flush_cache` waits for the write-throughs and disk backups in
/// flight before it answers busy.
pub const FLUSH_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// What `/flush_cache` did on one owner's tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushOutcome {
    /// The device and host tokens evicted.
    Flushed { device: usize, host: usize },
    /// Copies still in flight after the wait (write-throughs to the host
    /// tier, backups to the disk tier); nothing was evicted.
    Busy { write_throughs: usize, backups: usize },
}

enum Inner {
    Token(TokenCache),
    Bigram(BigramCache),
}

macro_rules! each {
    ($self:ident, $inner:ident => $body:expr) => {
        match &mut $self.0 {
            Inner::Token($inner) => $body,
            Inner::Bigram($inner) => $body,
        }
    };
}

/// `each!` with the call's time added to the stats field `$field`.
macro_rules! timed {
    ($self:ident, $field:ident, $inner:ident => $body:expr) => {{
        let started = std::time::Instant::now();
        let result = each!($self, $inner => $body);
        $self.1.$field += started.elapsed().as_nanos() as u64;
        result
    }};
}

impl ProPrefixCache {
    /// The cache with a host tier behind the device tree.
    pub fn with_host_tier(bigram: bool, host: HostTier) -> Result<Self> {
        let inner = if bigram { Inner::Bigram(BigramCache::new(Some(host))?) } else { Inner::Token(TokenCache::new(Some(host))?) };
        Ok(Self(inner, CacheStats::default(), None))
    }

    pub fn new(bigram: bool) -> Result<Self> {
        Ok(Self(if bigram { Inner::Bigram(BigramCache::new(None)?) } else { Inner::Token(TokenCache::new(None)?) }, CacheStats::default(), None))
    }

    /// Match `prompt` for the request `key` (locks the hit) before it is
    /// admitted, within the namespace of its `salt`. The hit is 256-aligned
    /// and below `prompt.len()`; its pages are adopted at the first prefill.
    pub fn admit(&mut self, key: u64, salt: Option<&str>, prompt: &[u32], pages: &mut PagedKv) -> Result<PrefixHit> {
        timed!(self, admit_ns, c => c.admit(key, salt, prompt, pages))
    }

    /// The length of the prefix `key` will adopt (0 when none is pending).
    pub fn adoption_length(&self, key: u64) -> usize {
        let requests = match &self.0 {
            Inner::Token(c) => &c.requests,
            Inner::Bigram(c) => &c.requests,
        };
        requests.get(&key).and_then(|admitted| admitted.adoption.as_ref()).map_or(0, |prefix| prefix.length)
    }

    /// The request starts from 0 although it matched (its scheduler did not
    /// use the hit): drop the hit and its lock.
    pub fn decline_adoption(&mut self, key: u64, pages: &mut PagedKv) -> Result<()> {
        each!(self, c => c.decline(key, pages))
    }

    /// The pages to adopt before the request's first prefill (once).
    pub fn take_adoption(&mut self, key: u64) -> Option<AdoptedPrefix> {
        each!(self, c => c.take_adoption(key))
    }

    /// A request that committed `tokens` (`prompt ++ emitted`, its committed
    /// positions) retires: hand its pages to the tree, in the namespace it
    /// was admitted with.
    pub fn finish(
        &mut self,
        key: u64,
        salt: Option<&str>,
        tokens: &[u32],
        prompt_len: usize,
        retired: RetiredPages,
        pages: &mut PagedKv,
    ) -> Result<()> {
        timed!(self, finish_ns, c => c.finish(key, salt, tokens, prompt_len, retired, pages))
    }

    /// A matched request that retires without finishing.
    pub fn release(&mut self, key: u64, retired: Option<&RetiredPages>, pages: &mut PagedKv) -> Result<()> {
        timed!(self, release_ns, c => c.release(key, retired, pages))
    }

    /// `/flush_cache` (no request live): `device` evicts the device tree
    /// (a host tier keeps its copies), `host` the host tier, after the
    /// write-throughs and (for the host tier) the disk backups in flight have
    /// landed, waiting at most [`FLUSH_WAIT`].
    pub fn flush(&mut self, device: bool, host: bool, pages: &mut PagedKv) -> Result<FlushOutcome> {
        self.flush_within(device, host, pages, FLUSH_WAIT)
    }

    /// [`Self::flush`] waiting at most `wait` for the copies in flight.
    pub fn flush_within(&mut self, device: bool, host: bool, pages: &mut PagedKv, wait: std::time::Duration)
        -> Result<FlushOutcome>
    {
        each!(self, c => c.flush(device, host, pages, wait))
    }

    /// At a step boundary: publish the prompt of every admitted request
    /// whose prefill is done (SGLang `checkpoint_kv_cache`).
    pub fn checkpoint_ready(&mut self, pages: &mut PagedKv) -> Result<()> {
        timed!(self, checkpoint_ns, c => c.checkpoint_ready(pages))
    }

    /// Evict at least `tokens` cached tokens so new requests can allocate.
    pub fn evict(&mut self, tokens: usize, pages: &mut PagedKv) -> Result<usize> {
        each!(self, c => c.evict(tokens, pages))
    }

    /// Once per step boundary: submit queued write-through backups, retire
    /// finished ones and load-backs, and hand the pages they release to the
    /// pool.
    pub fn check_events(&mut self, pages: &mut PagedKv) -> Result<()> {
        timed!(self, check_events_ns, c => c.check_events(pages))
    }

    /// Before a step is prepared (no step in flight): evict until every
    /// resident, plus `fresh` requests the step starts, can grow to the full
    /// context and the step fits without the tree's pages
    /// ([`PagedKv::reserve_shortfall`]). A B32 episode admits nothing, so its
    /// steps then never find a pool exhausted by the tree.
    pub fn ensure_room(&mut self, pages: &mut PagedKv, fresh: usize) -> Result<()> {
        let started = std::time::Instant::now();
        let result = self.ensure_room_untimed(pages, fresh);
        self.1.ensure_room_ns += started.elapsed().as_nanos() as u64;
        result
    }

    fn ensure_room_untimed(&mut self, pages: &mut PagedKv, fresh: usize) -> Result<()> {
        // Test only (IG_PRO_PREFIX_CACHE_DEVICE_PAGES): the tree keeps at most
        // this many Full pages on the device, so a host tier sees evictions.
        if let Some(cap) = self.2 {
            let held = self.tree_tokens().0;
            if held > cap * PAGE {
                self.evict(held - cap * PAGE, pages)?;
            }
        }
        let stats = &mut self.1;
        match &mut self.0 {
            Inner::Token(c) => c.ensure_room(pages, fresh, stats),
            Inner::Bigram(c) => c.ensure_room(pages, fresh, stats),
        }
    }

    /// Test only: cap the tree's device Full pages (see [`Self::ensure_room`]).
    pub fn with_device_page_cap(mut self, cap: Option<usize>) -> Self {
        self.2 = cap;
        self
    }

    pub fn stats(&self) -> CacheStats {
        let (skips, counts) = match &self.0 {
            Inner::Token(c) => (c.finish_skips(), c.checkpoint_counts()),
            Inner::Bigram(c) => (c.finish_skips(), c.checkpoint_counts()),
        };
        CacheStats { finish_skips: skips, checkpoints: counts, ..self.1 }
    }

    /// Host-tier counters: prompt tokens hit on the host,
    /// tokens and bytes backed up, bytes loaded back.
    pub fn host_counters(&self) -> (u64, u64, u64, u64) {
        let counters = match &self.0 {
            Inner::Token(c) => c.cache.counters(),
            Inner::Bigram(c) => c.cache.counters(),
        };
        (counters.cached_tokens_host, counters.backup_tokens, counters.backup_bytes, counters.load_back_bytes)
    }

    /// Disk-tier counters: tokens prefetched from disk into the host tier,
    /// tokens a disk lookup found but could not load, pages written to disk.
    pub fn disk_counters(&self) -> (u64, u64, u64) {
        let counters = match &self.0 {
            Inner::Token(c) => c.cache.counters(),
            Inner::Bigram(c) => c.cache.counters(),
        };
        (counters.prefetched_tokens, counters.storage_prefetch_unfulfilled_tokens, counters.storage_backup_pages)
    }

    /// Disk tier: write-throughs and disk backups still in flight.
    pub fn pending_backups(&self) -> (usize, usize) {
        match &self.0 {
            Inner::Token(c) => (c.cache.pending_write_throughs(), c.cache.pending_storage_backups()),
            Inner::Bigram(c) => (c.cache.pending_write_throughs(), c.cache.pending_storage_backups()),
        }
    }

    /// With no step to run (an idle server, or one about to stop): advance
    /// the write-throughs and disk backups in flight until none is left or
    /// `wait` has passed, evicting nothing. [`Self::check_events`] otherwise
    /// runs only when a step is prepared, so the last prompts before a quiet
    /// spell would stay off the host and disk tiers until the next request
    /// (SGLang's scheduler checks its cache events on every pass of its
    /// loop, idle passes included). Returns the write-throughs and disk
    /// backups still in flight.
    pub fn settle_backups(&mut self, pages: &mut PagedKv, wait: std::time::Duration) -> Result<(usize, usize)> {
        let deadline = std::time::Instant::now() + wait;
        loop {
            self.check_events(pages)?;
            let pending = self.pending_backups();
            if pending == (0, 0) || std::time::Instant::now() >= deadline {
                return Ok(pending);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Tokens the tree holds on the device (Full, SWA), locked or not.
    pub fn tree_tokens(&self) -> (usize, usize) {
        match &self.0 {
            Inner::Token(c) => c.tree_tokens(),
            Inner::Bigram(c) => c.tree_tokens(),
        }
    }

    /// Locks held by admitted requests (0 when every request has retired).
    pub fn held_locks(&mut self) -> usize {
        each!(self, c => c.held_locks())
    }
}

#[cfg(test)]
#[path = "pro_prefix_cache_tests.rs"]
mod tests;
