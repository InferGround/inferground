//! Disk tier end to end: write-through to host, host -> file backup, both
//! upper tiers emptied, a storage prefetch back into host, then the usual
//! host hit and load-back. Pages carry real bytes through a fake host pool.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::tests::{
    BigramCache, SWA_HOST_PAGES, StateHost, SwaHost, TokenCache, admit, assert_settled, assert_state_settled, assert_swa_settled,
    finish, ring_host_cache, serve, serve_with_snapshot, state_host_cache, swa_host_cache, toks, write_through_cache,
    write_through_cache_keyed,
    host_tier_cache_keyed,
};
use crate::hicache::HostSlotAllocator;
use crate::hicache::fake::{FakeBackend, FakeSlotAllocator};
use super::*;
use crate::storage::{EvictionConfig, FileBackend, FileStorageConfig, HostPageIo};

const PAGE_BYTES: usize = 32;

/// Host page bytes keyed by pool and first slot. An unwritten page reads as
/// a pattern of its pool and slot, standing in for what a device-to-host
/// copy produced.
#[derive(Default)]
struct FakeHostPages {
    pages: Mutex<HashMap<(PoolName, u32), Vec<u8>>>,
    reads: Mutex<Vec<Vec<u8>>>,
    writes: Mutex<Vec<Vec<u8>>>,
    /// (pool, is a write, bytes), in order.
    log: Mutex<Vec<(PoolName, bool, Vec<u8>)>>,
}

impl FakeHostPages {
    fn of(&self, pool: PoolName, write: bool) -> Vec<Vec<u8>> {
        self.log
            .lock()
            .iter()
            .filter(|(p, w, _)| *p == pool && *w == write)
            .map(|(_, _, b)| b.clone())
            .collect()
    }
}

fn pool_tag(pool: PoolName) -> u8 {
    match pool {
        PoolName::Kv => 0,
        PoolName::Swa => 1,
        PoolName::Mamba => 2,
        _ => 3,
    }
}

impl HostPageIo for FakeHostPages {
    fn page_bytes(&self, _pool: PoolName) -> usize {
        PAGE_BYTES
    }
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
        let pages = self.pages.lock();
        match pages.get(&(pool, slot)) {
            Some(p) => dst.copy_from_slice(p),
            None => {
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = (slot as u8).wrapping_mul(31).wrapping_add(i as u8).wrapping_add(pool_tag(pool).wrapping_mul(101));
                }
            }
        }
        self.reads.lock().push(dst.to_vec());
        self.log.lock().push((pool, false, dst.to_vec()));
    }
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
        self.pages.lock().insert((pool, slot), src.to_vec());
        self.writes.lock().push(src.to_vec());
        self.log.lock().push((pool, true, src.to_vec()));
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/inferground-cache-test")
        .join(format!("{name}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn page_files(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
        .count()
}

struct Setup {
    cache: TokenCache,
    alloc: Arc<FakeSlotAllocator>,
    host: Arc<HostSlotAllocator>,
    host_io: Arc<FakeHostPages>,
    dir: PathBuf,
}

fn storage_cache(name: &str, threshold: usize) -> Setup {
    storage_cache_on(scratch_dir(name), threshold, |file| Arc::new(file))
}

/// A storage cache on `dir`, its file backend wrapped by `wrap`.
fn storage_cache_on(
    dir: PathBuf,
    threshold: usize,
    wrap: impl FnOnce(FileBackend) -> Arc<dyn crate::storage::StorageBackend>,
) -> Setup {
    let (cache, alloc, host, _backend) = write_through_cache(4, 128, 32);
    let file = FileBackend::open(FileStorageConfig {
        dir: dir.clone(),
        format_tag: "test-v1".into(),
        eviction: EvictionConfig::default(),
    })
    .unwrap();
    let host_io = Arc::new(FakeHostPages::default());
    let cache = cache
        .with_storage(
            wrap(file),
            Arc::clone(&host_io) as Arc<dyn HostPageIo>,
            StorageConfig {
                prefetch_threshold: threshold,
                ..StorageConfig::default()
            },
            &[],
        )
        .unwrap();
    Setup {
        cache,
        alloc,
        host,
        host_io,
        dir,
    }
}

fn wait_backups<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        cache.check_events().unwrap();
        if cache.pending_write_throughs() == 0 && cache.pending_storage_backups() == 0 {
            return;
        }
        assert!(Instant::now() < deadline, "storage backup did not finish");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn wait_prefetch<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
    id: PrefetchId,
) -> usize {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let PrefetchStatus::Done { loaded_tokens } = cache.poll_prefetch(id).unwrap() {
            return loaded_tokens;
        }
        assert!(Instant::now() < deadline, "prefetch did not finish");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Serve `prompt`, back it up to files, then empty the device and host tiers.
fn persisted_and_evicted(s: &mut Setup, prompt: &[u32], pages: usize) {
    serve(&mut s.cache, &s.alloc, prompt, &[], Namespace::default());
    wait_backups(&mut s.cache);
    assert_eq!(page_files(&s.dir), pages, "one file per page");
    assert_eq!(s.cache.counters().storage_backup_pages, pages as u64);
    s.cache.evict_for_alloc(128).unwrap();
    s.cache.evict_host(1 << 20).unwrap();
    assert_eq!(s.host.available_size(), 32 * 4, "host tier emptied");
    let m = s.cache.match_prefix(prompt, Namespace::default()).unwrap();
    assert_eq!((m.hit.device_len, m.hit.host_len), (0, 0));
    // A match always locks its last node, even on a miss.
    s.cache.release(m.hit.lock.expect("match locks")).unwrap();
}

#[test]
fn pages_survive_both_upper_tiers_through_the_file_backend() {
    let mut s = storage_cache("e2e", 8);
    let prompt = toks(0..17);
    persisted_and_evicted(&mut s, &prompt, 4);
    let backed_up = s.host_io.reads.lock().clone();
    assert_eq!(backed_up.len(), 4);

    let id = s.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to fetch");
    assert_eq!(wait_prefetch(&mut s.cache, id), 16);
    assert_eq!(s.cache.pending_prefetches(), 0);
    assert_eq!(*s.host_io.writes.lock(), backed_up, "the same bytes come back, in page order");
    assert_eq!(s.cache.counters().prefetched_tokens, 16);

    // The prefetched pages are an ordinary host hit now.
    let r = admit(&mut s.cache, &s.alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_load_backs(), 0);
    finish(&mut s.cache, &s.alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut s.cache);
    assert_settled(&s.cache, &s.alloc);
    // The finished request spans 19 tokens; only whole pages enter the tree
    // (upstream `cache_finished_req` inserts `radix_key.page_aligned`), so it
    // reaches the same 16 tokens and no new page is backed up.
    assert_eq!(page_files(&s.dir), 4, "no partial page is written");
}

#[test]
fn a_second_rank_on_the_same_directory_prefetches_the_first_ranks_pages() {
    // Ranks of a data-parallel group share one directory: a request routed
    // to another rank (or served after a restart) finds the pages there.
    let mut first = storage_cache("shared-rank", 8);
    let prompt = toks(0..17);
    persisted_and_evicted(&mut first, &prompt, 4);
    let mut second = storage_cache_on(first.dir.clone(), 8, |file| Arc::new(file));
    let id = second.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to fetch");
    assert_eq!(wait_prefetch(&mut second.cache, id), 16);
    assert_eq!(*second.host_io.writes.lock(), *first.host_io.reads.lock(), "the first rank's bytes, in page order");
    assert_eq!(second.cache.counters().prefetched_tokens, 16);
    let m = second.cache.match_prefix(&prompt, Namespace::default()).unwrap();
    assert_eq!((m.hit.device_len, m.hit.host_len), (0, 16));
    second.cache.release(m.hit.lock.expect("match locks")).unwrap();
}

/// Answers existence from the files but fails the read of one page, as when
/// another rank evicts it between the query and the read.
struct GoneOnRead {
    files: FileBackend,
    gone: Mutex<Option<String>>,
}

impl crate::storage::StorageBackend for GoneOnRead {
    fn exists(&self, hash: &str, pool: Option<&str>) -> bool {
        self.files.exists(hash, pool)
    }
    fn get(&self, hash: &str, pool: Option<&str>, dst: &mut [u8]) -> bool {
        if self.gone.lock().as_deref() == Some(hash) {
            return false;
        }
        self.files.get(hash, pool, dst)
    }
    fn set(&self, hash: &str, pool: Option<&str>, src: &[u8]) -> bool {
        self.files.set(hash, pool, src)
    }
    fn exists_prefix(&self, hashes: &[String], pools: &[crate::storage::PoolQuery]) -> crate::storage::StorageHit {
        self.files.exists_prefix(hashes, pools)
    }
}

#[test]
fn a_page_evicted_between_query_and_read_shortens_the_prefetch_without_an_error() {
    let mut first = storage_cache("gone-read", 8);
    let prompt = toks(0..25);
    persisted_and_evicted(&mut first, &prompt, 6);
    let gone = Arc::new(GoneOnRead {
        files: FileBackend::open(FileStorageConfig {
            dir: first.dir.clone(),
            format_tag: "test-v1".into(),
            eviction: EvictionConfig::default(),
        })
        .unwrap(),
        gone: Mutex::new(Some(page_hash(&prompt[..24], 4, 3))),
    });
    let shared = Arc::clone(&gone);
    let mut second = storage_cache_on(first.dir.clone(), 8, move |_| shared);
    let id = second.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("24 tokens to fetch");
    // The query saw six pages; the read stops at the fourth, so three load
    // (12 tokens, above the load-back threshold).
    assert_eq!(wait_prefetch(&mut second.cache, id), 12);
    assert_eq!(second.cache.counters().prefetched_tokens, 12);
    assert_eq!(second.cache.counters().storage_prefetch_unfulfilled_tokens, 12);
    let m = second.cache.match_prefix(&prompt, Namespace::default()).unwrap();
    assert_eq!((m.hit.device_len, m.hit.host_len), (0, 12));
    second.cache.release(m.hit.lock.expect("match locks")).unwrap();
    drop(gone);
}

#[test]
fn prefetch_skips_short_spans_and_other_namespaces() {
    let mut s = storage_cache("skip", 8);
    let prompt = toks(0..17);
    persisted_and_evicted(&mut s, &prompt, 4);
    // Below the threshold (upstream: `prefetch_length < threshold` skips):
    // 5 tokens align to 4 < 8, so no prefetch at all.
    assert_eq!(s.cache.prefetch(&toks(0..5), Namespace::default()).unwrap(), None);
    // Another salt hashes to other keys: the query finds nothing.
    let salted = Namespace {
        extra_key: None,
        cache_salt: Some("tenant-b"),
    };
    let id = s.cache.prefetch(&prompt, salted).unwrap().unwrap();
    assert_eq!(wait_prefetch(&mut s.cache, id), 0);
    assert_eq!(s.host.available_size(), 32 * 4, "a miss holds no host slots");
    // Exactly the threshold is fetched: the first two pages.
    let id = s.cache.prefetch(&toks(0..8), Namespace::default()).unwrap().unwrap();
    assert_eq!(wait_prefetch(&mut s.cache, id), 8);
    // A cached prefix is not fetched again: only the tail beyond it is.
    let id = s.cache.prefetch(&prompt, Namespace::default()).unwrap().unwrap();
    assert_eq!(wait_prefetch(&mut s.cache, id), 8);
    assert_eq!(s.cache.counters().prefetched_tokens, 16);
    assert_eq!(s.cache.prefetch(&prompt, Namespace::default()).unwrap(), None);
    // The two halves landed in page order with the backed-up bytes, and the
    // tail sits under the first half: the whole prompt is one host hit.
    let backed_up = s.host_io.reads.lock()[..4].to_vec();
    assert_eq!(*s.host_io.writes.lock(), backed_up);
    let r = admit(&mut s.cache, &s.alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    finish(&mut s.cache, &s.alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut s.cache);
    assert_settled(&s.cache, &s.alloc);
}

#[test]
fn a_cancelled_prefetch_releases_its_slots_and_anchor() {
    let mut s = storage_cache("cancel", 8);
    let prompt = toks(0..33);
    persisted_and_evicted(&mut s, &prompt, 8);
    let id = s.cache.prefetch(&prompt, Namespace::default()).unwrap().unwrap();
    // Let the query land and the read start, then cancel.
    let deadline = Instant::now() + Duration::from_secs(10);
    while s.cache.poll_prefetch(id).unwrap() == PrefetchStatus::Pending && s.host.available_size() == 32 * 4 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    if s.cache.pending_prefetches() == 1 {
        s.cache.cancel_prefetch(id).unwrap();
    }
    assert_eq!(s.cache.pending_prefetches(), 0);
    // Either cancelled (nothing kept) or finished first (pages kept on host);
    // in both cases eviction can reclaim everything: no lock leaked.
    s.cache.evict_host(1 << 20).unwrap();
    assert_eq!(s.host.available_size(), 32 * 4);
    s.cache.sanity_check().unwrap();
}

// ---- Side pools on the disk tier: the SWA window and the state ----

fn file_backend(dir: &std::path::Path) -> Arc<FileBackend> {
    Arc::new(
        FileBackend::open(FileStorageConfig {
            dir: dir.to_path_buf(),
            format_tag: "test-v1".into(),
            eviction: EvictionConfig::default(),
        })
        .unwrap(),
    )
}

/// A cache with its disk tier: the cache, its host page bytes, its directory.
type WithFiles<K, A, R> = (PrefixCache<K, FakeBackend, A, R>, Arc<FakeHostPages>, PathBuf);

/// Attach a file backend in a fresh directory with the given side-pool labels.
fn with_files<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: PrefixCache<K, FakeBackend, A, R>,
    name: &str,
    labels: &[(PoolName, String)],
) -> Result<WithFiles<K, A, R>, CacheError> {
    let dir = scratch_dir(name);
    let host_io = Arc::new(FakeHostPages::default());
    let cache = cache.with_storage(
        file_backend(&dir),
        Arc::clone(&host_io) as Arc<dyn HostPageIo>,
        StorageConfig {
            prefetch_threshold: 8,
            ..StorageConfig::default()
        },
        labels,
    )?;
    Ok((cache, host_io, dir))
}

fn page_hash(prompt: &[u32], page: usize, i: usize) -> String {
    crate::page_key::page_hashes(prompt, crate::spec::KeyKind::Token, Namespace::default(), None, page)[i].clone()
}

#[test]
fn swa_windows_come_back_from_the_file_backend() {
    let SwaHost {
        cache,
        alloc,
        backend,
        host_kv,
        host_swa,
    } = swa_host_cache(4, 8);
    let cap = SWA_HOST_PAGES * 4;
    let (mut cache, io, dir) = with_files(cache, "swa", &[(PoolName::Swa, "swa".into())]).unwrap();
    let prompt = toks(0..17);
    serve(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    wait_backups(&mut cache);
    // Four anchor pages, and the node's four whole SWA pages under its four
    // trailing hashes (upstream SWA `BACKUP_STORAGE`).
    assert_eq!(page_files(&dir), 8);
    let swa_backed = io.of(PoolName::Swa, false);
    assert_eq!(swa_backed.len(), 4);
    cache.evict_for_alloc_components(256, 0).unwrap();
    cache.evict_host(1 << 20).unwrap();
    assert_eq!((host_kv.available_size(), host_swa.available_size()), (cap, cap));

    // A root anchor and a span covering the window: the two window pages
    // come back with the four anchor pages.
    let id = cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to fetch");
    assert_eq!(wait_prefetch(&mut cache, id), 16);
    assert_eq!(io.of(PoolName::Swa, true), swa_backed[2..].to_vec());
    assert_eq!(io.of(PoolName::Kv, true).len(), 4);
    assert_eq!((host_kv.available_size(), host_swa.available_size()), (cap - 16, cap - 8));

    // An ordinary host hit now: the window [8, 16) is on host, both sides load.
    backend.clear_log();
    let r = admit(&mut cache, &*alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    assert!(backend.log().iter().any(|l| l.starts_with("h2d Swa")), "{:?}", backend.log());
    cache.check_events().unwrap();
    assert_eq!(cache.pending_load_backs(), 0);
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut cache);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn a_missing_window_page_shortens_the_swa_hit_to_one_that_restores() {
    let SwaHost {
        cache,
        alloc,
        host_kv,
        host_swa,
        ..
    } = swa_host_cache(4, 8);
    let cap = SWA_HOST_PAGES * 4;
    let (mut cache, io, dir) = with_files(cache, "swa-hole", &[(PoolName::Swa, "swa".into())]).unwrap();
    let prompt = toks(0..17);
    serve(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    wait_backups(&mut cache);
    let swa_backed = io.of(PoolName::Swa, false);
    cache.evict_for_alloc_components(256, 0).unwrap();
    cache.evict_host(1 << 20).unwrap();
    // Lose page 3's SWA file: 4 pages need SWA pages 2 and 3, so the longest
    // prefix that restores is 3 pages, whose window is SWA pages 1 and 2.
    std::fs::remove_file(dir.join(format!("{}.swa_test-v1.bin", page_hash(&prompt[..16], 4, 3)))).unwrap();
    let id = cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to look up");
    assert_eq!(wait_prefetch(&mut cache, id), 12);
    // The window keys follow the hit's end (upstream `_sync_trailing_keys`).
    assert_eq!(io.of(PoolName::Swa, true), swa_backed[1..3].to_vec());
    assert_eq!((host_kv.available_size(), host_swa.available_size()), (cap - 12, cap - 8));
    let r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 12));
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut cache);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn state_snapshots_come_back_from_the_file_backend() {
    let StateHost {
        cache,
        alloc,
        host_state,
        ..
    } = state_host_cache(4);
    let (mut cache, io, dir) = with_files(cache, "state", &[(PoolName::Mamba, "state".into())]).unwrap();
    let prompt = toks(0..17);
    serve_with_snapshot(&mut cache, &alloc, &prompt, Some(16));
    wait_backups(&mut cache);
    // Four anchor pages and the snapshot under the node's last hash.
    assert_eq!(page_files(&dir), 5);
    let state_backed = io.of(PoolName::Mamba, false);
    assert_eq!(state_backed.len(), 1);
    cache.evict_for_alloc_components(256, 0).unwrap();
    cache.evict_host(1 << 20).unwrap();
    assert_eq!(host_state.available_size(), 8);

    let id = cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to fetch");
    assert_eq!(wait_prefetch(&mut cache, id), 16);
    assert_eq!(io.of(PoolName::Mamba, true), state_backed);
    assert_eq!(host_state.available_size(), 7);
    // The snapshot is on host again: a host hit with a state slot.
    let r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    assert!(r.state_slot.is_some());
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut cache);
    assert_state_settled(&cache, &alloc);
}

#[test]
fn the_disk_tier_needs_every_side_label_and_no_swa_ring() {
    let SwaHost { cache, .. } = swa_host_cache(4, 8);
    assert!(matches!(with_files(cache, "nolabel", &[]), Err(CacheError::Unsupported(_))));
    let StateHost { cache, .. } = state_host_cache(4);
    assert!(matches!(
        with_files(cache, "nolabel-state", &[(PoolName::Swa, "swa".into())]),
        Err(CacheError::Unsupported(_))
    ));
    // A per-request ring keeps no SWA on the host to restore.
    let (cache, _, _) = ring_host_cache(4, 8, false).unwrap();
    assert!(matches!(
        with_files(cache, "ring", &[(PoolName::Swa, "swa".into())]),
        Err(CacheError::Unsupported(_))
    ));
}

/// Holds every write until `open` is called, like a slow disk.
struct HeldWrites {
    files: FileBackend,
    open: (Mutex<bool>, parking_lot::Condvar),
}

impl crate::storage::StorageBackend for HeldWrites {
    fn exists(&self, hash: &str, pool: Option<&str>) -> bool {
        self.files.exists(hash, pool)
    }
    fn get(&self, hash: &str, pool: Option<&str>, dst: &mut [u8]) -> bool {
        self.files.get(hash, pool, dst)
    }
    fn set(&self, hash: &str, pool: Option<&str>, src: &[u8]) -> bool {
        let mut open = self.open.0.lock();
        while !*open {
            self.open.1.wait(&mut open);
        }
        drop(open);
        self.files.set(hash, pool, src)
    }
    fn exists_prefix(&self, hashes: &[String], pools: &[crate::storage::PoolQuery]) -> crate::storage::StorageHit {
        self.files.exists_prefix(hashes, pools)
    }
}

#[test]
fn evict_host_skips_nodes_whose_disk_backup_is_still_running() {
    let dir = scratch_dir("held-backup");
    let held = Arc::new(HeldWrites {
        files: FileBackend::open(FileStorageConfig {
            dir: dir.clone(),
            format_tag: "test-v1".into(),
            eviction: EvictionConfig::default(),
        })
        .unwrap(),
        open: (Mutex::new(false), parking_lot::Condvar::new()),
    });
    let shared = Arc::clone(&held);
    let mut s = storage_cache_on(dir, 8, move |_| shared);
    let prompt = toks(0..17);
    serve(&mut s.cache, &s.alloc, &prompt, &[], Namespace::default());
    let deadline = Instant::now() + Duration::from_secs(10);
    while s.cache.pending_write_throughs() > 0 || s.cache.pending_storage_backups() == 0 {
        s.cache.check_events().unwrap();
        assert!(Instant::now() < deadline, "write-through did not finish");
        std::thread::sleep(Duration::from_millis(1));
    }
    // The host copy is complete and its disk backup is queued but held.
    s.cache.evict_for_alloc(128).unwrap();
    assert_eq!(s.cache.evict_host(1 << 20).unwrap(), 0, "a node being backed up stays on the host");
    assert_eq!(s.host.available_size(), 32 * 4 - 16);
    // Once the backup is retired the same call empties the host tier.
    *held.open.0.lock() = true;
    held.open.1.notify_all();
    wait_backups(&mut s.cache);
    assert_eq!(s.cache.evict_host(1 << 20).unwrap(), 16);
    assert_eq!(s.host.available_size(), 32 * 4);
}

// Bigram keys (a key atom is a pair of adjacent tokens, as models whose
// cached state depends on the next token use) through the host and disk
// tiers: write-through, load-back, file backup, prefetch, a restart on the
// same directory, and no sharing with token-keyed pages.

struct BigramSetup {
    cache: BigramCache,
    alloc: Arc<FakeSlotAllocator>,
    host: Arc<HostSlotAllocator>,
    host_io: Arc<FakeHostPages>,
}

/// A bigram-keyed write-through cache with its disk tier on `dir`.
fn bigram_storage_cache(dir: &std::path::Path) -> BigramSetup {
    let (cache, alloc, host, _backend) = write_through_cache_keyed(4, 128, 32);
    let host_io = Arc::new(FakeHostPages::default());
    let cache = cache
        .with_storage(
            file_backend(dir),
            Arc::clone(&host_io) as Arc<dyn HostPageIo>,
            StorageConfig {
                prefetch_threshold: 4,
                ..StorageConfig::default()
            },
            &[],
        )
        .unwrap();
    BigramSetup {
        cache,
        alloc,
        host,
        host_io,
    }
}

/// Serve `prompt` and wait until its pages are on host and on disk.
fn bigram_persisted(s: &mut BigramSetup, prompt: &[u32]) {
    serve(&mut s.cache, &s.alloc, prompt, &[], Namespace::default());
    wait_backups(&mut s.cache);
}

#[test]
fn bigram_pages_come_back_from_the_host_tier() {
    let (mut cache, alloc, host, backend) = write_through_cache_keyed::<Vec<(i64, i64)>>(4, 128, 32);
    // 17 tokens are 16 bigram atoms when the request finishes: four pages.
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    wait_backups(&mut cache);
    assert_eq!(host.available_size(), (32 - 4) * 4, "four pages written through");
    cache.evict_for_alloc(128).unwrap();
    // A later match uses all but the last token: 15 atoms, three whole pages.
    let r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 12));
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    assert_eq!(cache.pending_load_backs(), 0);
    assert!(backend.log().iter().any(|l| l.starts_with("h2d")), "the hit was copied back to the device");
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut cache);
    assert_settled(&cache, &alloc);
}

#[test]
fn bigram_pages_survive_both_upper_tiers_through_the_file_backend() {
    let dir = scratch_dir("bigram-e2e");
    let mut s = bigram_storage_cache(&dir);
    let prompt = toks(0..17);
    bigram_persisted(&mut s, &prompt);
    assert_eq!(page_files(&dir), 4, "one file per bigram page");
    let backed_up = s.host_io.reads.lock().clone();
    s.cache.evict_for_alloc(128).unwrap();
    s.cache.evict_host(1 << 20).unwrap();
    assert_eq!(s.host.available_size(), 32 * 4, "host tier emptied");

    let id = s.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("pages to fetch");
    let loaded = wait_prefetch(&mut s.cache, id);
    assert_eq!(loaded, 16, "the four pages the finished request left");
    assert_eq!(*s.host_io.writes.lock(), backed_up, "the same bytes come back, in page order");

    let r = admit(&mut s.cache, &*s.alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 12));
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    finish(&mut s.cache, &*s.alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut s.cache);
    assert_settled(&s.cache, &s.alloc);
    assert_eq!(page_files(&dir), 4, "the hit wrote no page again");
}

#[test]
fn a_restarted_bigram_cache_prefetches_the_pages_of_the_one_before() {
    let dir = scratch_dir("bigram-restart");
    let prompt = toks(100..133);
    let backed_up = {
        let mut first = bigram_storage_cache(&dir);
        bigram_persisted(&mut first, &prompt);
        first.host_io.reads.lock().clone()
    };
    // 33 tokens: 32 atoms, eight pages.
    assert_eq!(page_files(&dir), 8);
    let mut second = bigram_storage_cache(&dir);
    let id = second.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("pages to fetch");
    assert_eq!(wait_prefetch(&mut second.cache, id), 32);
    assert_eq!(*second.host_io.writes.lock(), backed_up);
    let r = admit(&mut second.cache, &*second.alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 28));
    second.cache.start_loading().unwrap();
    second.cache.check_events().unwrap();
    finish(&mut second.cache, &*second.alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut second.cache);
    assert_settled(&second.cache, &second.alloc);
}

#[test]
fn bigram_and_token_pages_of_one_prompt_never_match_each_other() {
    let dir = scratch_dir("bigram-vs-token");
    let prompt = toks(0..17);
    let mut bigram = bigram_storage_cache(&dir);
    bigram_persisted(&mut bigram, &prompt);
    assert_eq!(page_files(&dir), 4);

    // A token-keyed cache on the same directory finds none of those pages.
    let (cache, alloc, _host, _backend) = write_through_cache(4, 128, 32);
    let host_io = Arc::new(FakeHostPages::default());
    let mut token: TokenCache = cache
        .with_storage(
            file_backend(&dir),
            Arc::clone(&host_io) as Arc<dyn HostPageIo>,
            StorageConfig {
                prefetch_threshold: 4,
                ..StorageConfig::default()
            },
            &[],
        )
        .unwrap();
    let id = token.prefetch(&prompt, Namespace::default()).unwrap().expect("a span to look up");
    assert_eq!(wait_prefetch(&mut token, id), 0);
    assert!(host_io.writes.lock().is_empty());
    let r = admit(&mut token, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 0));
    finish(&mut token, &*alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut token);
    // Its own four token pages are new files beside the bigram ones.
    assert_eq!(page_files(&dir), 8);
}

#[test]
fn bigram_prefetch_continues_the_hash_chain_after_a_host_hit() {
    // The first 8 tokens stay on host; the rest is only on disk. The
    // prefetch must start at the host prefix and chain its page hashes on.
    let dir = scratch_dir("bigram-chain");
    let mut s = bigram_storage_cache(&dir);
    let long = toks(0..17);
    bigram_persisted(&mut s, &long);
    s.cache.evict_for_alloc(128).unwrap();
    s.cache.evict_host(1 << 20).unwrap();
    let short = toks(0..9);
    let id = s.cache.prefetch(&short, Namespace::default()).unwrap().expect("two pages");
    assert_eq!(wait_prefetch(&mut s.cache, id), 8);
    let id = s.cache.prefetch(&long, Namespace::default()).unwrap().expect("the rest");
    assert_eq!(wait_prefetch(&mut s.cache, id), 8, "only the pages after the host prefix");
    let r = admit(&mut s.cache, &*s.alloc, &long, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 12));
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    finish(&mut s.cache, &*s.alloc, r, long.len(), Namespace::default());
    wait_backups(&mut s.cache);
    assert_settled(&s.cache, &s.alloc);
}

#[test]
fn write_back_sends_evicted_pages_to_the_disk_tier() {
    let dir = scratch_dir("write-back");
    let (cache, alloc, host, _backend) = host_tier_cache_keyed::<Vec<i64>>(4, 128, 32, WritePolicy::WriteBack);
    let host_io = Arc::new(FakeHostPages::default());
    let file = FileBackend::open(FileStorageConfig {
        dir: dir.clone(),
        format_tag: "test-v1".into(),
        eviction: EvictionConfig::default(),
    })
    .unwrap();
    let mut s = Setup {
        cache: cache
            .with_storage(Arc::new(file), Arc::clone(&host_io) as Arc<dyn HostPageIo>,
                StorageConfig {
                    prefetch_threshold: 8,
                    ..StorageConfig::default()
                },
                &[],
            )
            .unwrap(),
        alloc,
        host,
        host_io,
        dir,
    };
    // The disk tier reads host pages on the host: eviction still waits.
    s.cache.set_write_back_fence(true).unwrap();
    s.cache.set_write_back_deferred(true).unwrap();
    let prompt = toks(0..17);
    serve(&mut s.cache, &s.alloc, &prompt, &[], Namespace::default());
    wait_backups(&mut s.cache);
    assert_eq!(page_files(&s.dir), 0, "nothing reaches host or disk before eviction");
    s.cache.evict_for_alloc(128).unwrap();
    assert_eq!((s.cache.counters().write_back_waits, s.cache.counters().write_back_fences), (1, 0));
    wait_backups(&mut s.cache);
    assert_eq!(page_files(&s.dir), 4, "the evicted pages follow the host copy to disk");
    assert_eq!(s.cache.counters().storage_backup_pages, 4);
    s.cache.evict_host(1 << 20).unwrap();
    assert_eq!(s.host.available_size(), 32 * 4);
    let id = s.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("16 tokens to fetch");
    assert_eq!(wait_prefetch(&mut s.cache, id), 16);
    let r = admit(&mut s.cache, &s.alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    finish(&mut s.cache, &s.alloc, r, prompt.len(), Namespace::default());
    wait_backups(&mut s.cache);
    assert_settled(&s.cache, &s.alloc);
}
