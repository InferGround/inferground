//! Prefix-cache orchestration tests: admission hits, finished-request
//! hand-off, duplicate frees, eviction, namespaces, bigram keys and
//! write-through, checked against a slot allocator that panics on double
//! frees.

use std::sync::Arc;

use super::*;
use crate::hicache::fake::{FakeBackend, FakeRingAllocator, FakeSlotAllocator, FakeStateAllocator, FakeSwaAllocator};
use crate::hicache::{HostPoolEntry, HostPoolGeometry, HostPoolGroup, HostSlotAllocator};

pub(super) type TokenCache = PrefixCache<Vec<i64>, FakeBackend, FakeSlotAllocator>;
pub(super) type BigramCache = PrefixCache<Vec<(i64, i64)>, FakeBackend, FakeSlotAllocator>;

fn config(page_size: usize, write_policy: Option<WritePolicy>) -> CacheConfig {
    CacheConfig {
        page_size,
        components: vec![TreeComponent::Full],
        sidecars: vec![],
        eviction_policy: "lru".into(),
        write_policy,
    }
}

fn device_cache<K: ChildKeyType>(
    page_size: usize,
    capacity: usize,
) -> (PrefixCache<K, FakeBackend, FakeSlotAllocator>, Arc<FakeSlotAllocator>) {
    let alloc = Arc::new(FakeSlotAllocator::new(capacity));
    let cache = PrefixCache::new(config(page_size, None), Arc::clone(&alloc), None, LocalOnly)
        .expect("valid config");
    (cache, alloc)
}

pub(super) fn toks(range: std::ops::Range<u32>) -> Vec<u32> {
    range.collect()
}

/// Admit `prompt`, "compute" the rest, generate `output`, cache the finished
/// request and free what the tree did not take. Returns the admission hit.
pub(super) fn serve<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
    alloc: &A,
    prompt: &[u32],
    output: &[u32],
    namespace: Namespace<'_>,
) -> PrefixHit {
    let admitted = admit(cache, alloc, prompt, output, namespace);
    finish(cache, alloc, admitted, prompt.len(), namespace)
}

pub(super) struct Admitted {
    pub(super) hit: PrefixHit,
    swa_branching_seqlen: Option<usize>,
    pub(super) state_slot: Option<u32>,
    state_branching_seqlen: Option<usize>,
    tokens: Vec<u32>,
    slots: Tensor,
    state: RequestCacheState,
}

pub(super) fn admit<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
    alloc: &A,
    prompt: &[u32],
    output: &[u32],
    namespace: Namespace<'_>,
) -> Admitted {
    let m = cache.match_prefix(prompt, namespace).unwrap();
    let cached = (m.hit.device_len + m.hit.host_len) as usize;
    assert!(cached <= prompt.len().saturating_sub(1));
    assert_eq!(m.hit.device_len as usize % cache.page_size(), 0);
    assert_eq!(cached % cache.page_size(), 0);
    assert_eq!(m.device_indices.numel(), cached);
    let mut tokens = prompt.to_vec();
    tokens.extend_from_slice(output);
    let fresh = alloc
        .alloc(tokens.len() - cached)
        .expect("test pool is large enough");
    let slots = Tensor::cat(&[&m.device_indices, &fresh], 0);
    Admitted {
        hit: m.hit,
        swa_branching_seqlen: m.swa_branching_seqlen,
        state_slot: m.state_slot,
        state_branching_seqlen: m.state_branching_seqlen,
        tokens,
        slots,
        state: m.cache_state(),
    }
}

pub(super) fn finish<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
    alloc: &A,
    mut r: Admitted,
    prompt_len: usize,
    namespace: Namespace<'_>,
) -> PrefixHit {
    let done = cache
        .cache_finished(&r.tokens, &r.slots, prompt_len, namespace, &mut r.state)
        .unwrap();
    assert!(r.state.lock.is_none(), "the admission lock is released");
    let n = r.slots.numel();
    if done.free_from < n {
        alloc.free(&r.slots.narrow(0, done.free_from as i64, (n - done.free_from) as i64));
    }
    r.hit
}

/// Every allocated slot belongs to the tree and no lock leaked.
pub(super) fn assert_settled<K: ChildKeyType, R: RankConsensus>(
    cache: &PrefixCache<K, FakeBackend, FakeSlotAllocator, R>,
    alloc: &FakeSlotAllocator,
) {
    cache.sanity_check().unwrap();
    assert_eq!(cache.held_locks(), 0);
    let (evictable, protected) = cache.device_sizes();
    assert_eq!(protected, 0, "nothing locked once requests are gone");
    assert_eq!(evictable, alloc.in_use(), "allocator and tree agree on owned slots");
}

#[test]
fn repeated_prompt_hits_its_page_aligned_prefix_below_the_last_token() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    let prompt = toks(0..10);
    let first = serve(&mut cache, &alloc, &prompt, &toks(100..103), Namespace::default());
    assert_eq!(first.device_len, 0);
    // limit 9 tokens -> 8 page-aligned.
    let second = serve(&mut cache, &alloc, &prompt, &toks(200..203), Namespace::default());
    assert_eq!(second.device_len, 8);
    // A continuation of the first request (prompt + output = 13 tokens,
    // 12 cached) followed by 3 new tokens: limit 15 -> 12.
    let mut follow = toks(0..10);
    follow.extend(toks(100..103));
    follow.extend(toks(300..303));
    let third = serve(&mut cache, &alloc, &follow, &[], Namespace::default());
    assert_eq!(third.device_len, 12);
    assert_settled(&cache, &alloc);
    assert_eq!(cache.counters().match_requests, 3);
    assert_eq!(cache.counters().cached_tokens_device, 20);
}

#[test]
fn concurrent_duplicates_are_freed_exactly_once() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    let prompt = toks(0..17);
    // Both miss: neither has finished when the other is admitted.
    let a = admit(&mut cache, &alloc, &prompt, &toks(50..52), Namespace::default());
    let b = admit(&mut cache, &alloc, &prompt, &toks(60..62), Namespace::default());
    assert_eq!((a.hit.device_len, b.hit.device_len), (0, 0));
    finish(&mut cache, &alloc, a, prompt.len(), Namespace::default());
    let frees_before = alloc.frees.lock().len();
    finish(&mut cache, &alloc, b, prompt.len(), Namespace::default());
    // B's prompt pages duplicate A's: the tree freed them.
    assert!(alloc.frees.lock().len() > frees_before);
    assert_settled(&cache, &alloc);
}

#[test]
fn locks_are_single_use() {
    let (mut cache, _alloc) = device_cache::<Vec<i64>>(4, 64);
    let m = cache.match_prefix(&toks(0..9), Namespace::default()).unwrap();
    let lock = m.hit.lock.expect("admission always locks");
    assert_eq!(cache.held_locks(), 1);
    cache.release(lock).unwrap();
    assert!(matches!(cache.release(lock), Err(CacheError::UnknownLock(_))));
    assert!(matches!(
        cache.release(LockId(999)),
        Err(CacheError::UnknownLock(_))
    ));
}

#[test]
fn eviction_frees_unlocked_pages_and_spares_locked_ones() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 96);
    for i in 0..6u32 {
        let prompt = toks(i * 1000..i * 1000 + 13);
        serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    }
    assert_settled(&cache, &alloc);
    let held = alloc.in_use();
    assert!(held >= 6 * 12);

    // Lock one cached prompt, then ask for more room than is free.
    let keep = toks(0..13);
    let m = cache.match_prefix(&keep, Namespace::default()).unwrap();
    assert_eq!(m.hit.device_len, 12);
    // Room is short by `shortfall` beyond what is free now.
    let shortfall = 40;
    let available_before = alloc.available_size();
    let evicted = cache.evict_for_alloc(shortfall).unwrap();
    assert!(alloc.available_size() >= available_before + shortfall);
    assert!(evicted >= shortfall);
    cache.release(m.hit.lock.unwrap()).unwrap();
    // The locked prefix survived.
    let again = serve(&mut cache, &alloc, &keep, &[], Namespace::default());
    assert_eq!(again.device_len, 12);
    assert_eq!(cache.counters().evicted_tokens, evicted as u64);
    assert_settled(&cache, &alloc);
}

#[test]
fn eviction_cannot_touch_a_fully_locked_tree() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 32);
    serve(&mut cache, &alloc, &toks(0..9), &[], Namespace::default());
    let m = cache.match_prefix(&toks(0..9), Namespace::default()).unwrap();
    assert_eq!(cache.evict_for_alloc(64).unwrap(), 0);
    cache.release(m.hit.lock.unwrap()).unwrap();
    assert_settled(&cache, &alloc);
}

#[test]
fn different_salts_never_share_pages() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 128);
    let a = Namespace {
        extra_key: None,
        cache_salt: Some("tenant-a"),
    };
    let b = Namespace {
        extra_key: None,
        cache_salt: Some("tenant-b"),
    };
    let prompt = toks(0..9);
    serve(&mut cache, &alloc, &prompt, &[], a);
    assert_eq!(serve(&mut cache, &alloc, &prompt, &[], b).device_len, 0);
    assert_eq!(serve(&mut cache, &alloc, &prompt, &[], a).device_len, 8);
    assert_eq!(serve(&mut cache, &alloc, &prompt, &[], Namespace::default()).device_len, 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn bigram_keys_align_on_atoms() {
    let (mut cache, alloc): (BigramCache, _) = device_cache(4, 128);
    // 9 prompt tokens: limit 8 tokens = 7 bigram atoms -> 4 aligned.
    let prompt = toks(0..9);
    serve(&mut cache, &alloc, &prompt, &toks(90..93), Namespace::default());
    let hit = serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!(hit.device_len, 4);
    assert_settled(&cache, &alloc);
}

#[test]
fn unsupported_components_are_rejected() {
    let alloc = Arc::new(FakeSlotAllocator::new(8));
    let mut c = config(4, None);
    c.components.push(TreeComponent::Swa {
        window_tokens: 128,
        request_ring: false,
    });
    let r: Result<TokenCache, _> = PrefixCache::new(c, Arc::clone(&alloc), None, LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))));
    let r: Result<TokenCache, _> =
        PrefixCache::new(config(4, Some(WritePolicy::WriteThrough)), alloc, None, LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))));
}

pub(super) fn write_through_cache(
    page_size: usize,
    capacity: usize,
    host_pages: usize,
) -> (TokenCache, Arc<FakeSlotAllocator>, Arc<HostSlotAllocator>, Arc<FakeBackend>) {
    write_through_cache_keyed(page_size, capacity, host_pages)
}

/// A write-through cache, its device allocator, host slots and backend.
pub(super) type WriteThrough<K> =
    (PrefixCache<K, FakeBackend, FakeSlotAllocator>, Arc<FakeSlotAllocator>, Arc<HostSlotAllocator>, Arc<FakeBackend>);

/// `write_through_cache` for any key type (token or bigram keys).
pub(super) fn write_through_cache_keyed<K: ChildKeyType>(
    page_size: usize,
    capacity: usize,
    host_pages: usize,
) -> WriteThrough<K> {
    host_tier_cache_keyed(page_size, capacity, host_pages, WritePolicy::WriteThrough)
}

/// A cache with a host tier under `policy`.
pub(super) fn host_tier_cache_keyed<K: ChildKeyType>(
    page_size: usize,
    capacity: usize,
    host_pages: usize,
    policy: WritePolicy,
) -> WriteThrough<K> {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeSlotAllocator::new(capacity));
    let host = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(
        host_pages, page_size, 8,
    )));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(Arc::clone(&host)),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![]),
        page_size,
        2,
        policy,
        false,
    );
    let cache = PrefixCache::new(
        config(page_size, Some(policy)),
        Arc::clone(&alloc),
        Some(controller),
        LocalOnly,
    )
    .unwrap();
    (cache, alloc, host, backend)
}

#[test]
fn write_through_backs_up_and_retires_acks() {
    let (mut cache, alloc, host, backend) = write_through_cache(4, 128, 16);
    let prompt = toks(0..13);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    assert!(
        backend.log().iter().any(|l| l.starts_with("d2h Kv")),
        "a device-to-host copy was issued: {:?}",
        backend.log()
    );
    assert!(host.available_size() < 16 * 4, "host slots hold the backup");
    assert_eq!(cache.pending_write_throughs(), 0);
    assert!(cache.counters().backup_tokens > 0);
    assert_settled(&cache, &alloc);

    // Device eviction keeps the host copy.
    let before = host.available_size();
    cache.evict_for_alloc(128).unwrap();
    assert_eq!(host.available_size(), before);
    cache.sanity_check().unwrap();
    // Host eviction frees it.
    let freed = cache.evict_host(64).unwrap();
    assert!(freed > 0);
    assert!(host.available_size() > before);
    cache.sanity_check().unwrap();
}

#[test]
fn write_through_acks_wait_for_the_device() {
    let (mut cache, alloc, _host, backend) = write_through_cache(4, 128, 16);
    backend.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let prompt = toks(0..13);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    let pending = cache.pending_write_throughs();
    assert!(pending > 0, "the copy is still in flight");
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.pending_write_throughs(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn shared_tree_groups_agree_on_the_minimum() {
    struct Group(i64);
    impl RankConsensus for Group {
        fn group_size(&self) -> usize {
            2
        }
        fn all_reduce_min(&self, values: &mut [i64]) {
            for v in values {
                *v = (*v).min(self.0);
            }
        }
    }
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeSlotAllocator::new(128));
    let host = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(16, 4, 8)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(host),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        backend,
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![]),
        4,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    // The peer rank has finished nothing: nothing may retire here either.
    let mut cache: PrefixCache<Vec<i64>, FakeBackend, FakeSlotAllocator, Group> = PrefixCache::new(
        config(4, Some(WritePolicy::WriteThrough)),
        Arc::clone(&alloc),
        Some(controller),
        Group(0),
    )
    .unwrap();
    let prompt = toks(0..13);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    assert!(cache.pending_write_throughs() > 0);
    assert_eq!(cache.held_locks(), 0);
}

/// Serve, back up, evict the device copy: the next match loads it back.
fn evicted_to_host(page: usize) -> (TokenCache, Arc<FakeSlotAllocator>, Arc<FakeBackend>, Vec<u32>) {
    let (mut cache, alloc, _host, backend) = write_through_cache(page, 128, 32);
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    assert_eq!(cache.pending_write_throughs(), 0);
    cache.evict_for_alloc(128).unwrap();
    assert_eq!(cache.device_sizes(), (0, 0), "device copy gone");
    (cache, alloc, backend, prompt)
}

#[test]
fn host_hit_is_loaded_back_layer_by_layer() {
    let (mut cache, alloc, backend, prompt) = evicted_to_host(4);
    backend.clear_log();
    // limit 16 tokens -> 16 page-aligned, all on host.
    let r = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    assert_eq!(cache.pending_load_backs(), 1);
    assert_eq!(cache.start_loading().unwrap(), Some(0));
    let copies: Vec<String> = backend.log().into_iter().filter(|l| l.starts_with("h2d")).collect();
    assert_eq!(copies, vec!["h2d Kv L0", "h2d Kv L1"]);
    cache.check_events().unwrap();
    assert_eq!(cache.pending_load_backs(), 0);
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_settled(&cache, &alloc);
    assert_eq!(cache.counters().cached_tokens_host, 16);
    // Device-resident again: the next match hits on device.
    let again = serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!((again.device_len, again.host_len), (16, 0));
    assert_settled(&cache, &alloc);
}

#[test]
fn load_back_locks_hold_until_the_copy_lands() {
    let (mut cache, alloc, backend, prompt) = evicted_to_host(4);
    backend.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let r = admit(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!(r.hit.host_len, 16);
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    assert_eq!(cache.pending_load_backs(), 1, "copy still in flight");
    // The request ends before the copy lands: its own lock goes, the
    // load-back's stays, so eviction cannot reclaim the pages.
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 0);
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.pending_load_backs(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn load_back_waits_for_a_free_event_set() {
    let (mut cache, alloc, _host, backend) = write_through_cache(4, 256, 64);
    // Four prompts backed up and evicted.
    let prompts: Vec<Vec<u32>> = (0..4u32).map(|i| toks(i * 100..i * 100 + 17)).collect();
    for p in &prompts {
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    cache.check_events().unwrap();
    cache.evict_for_alloc(256).unwrap();
    backend.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let mut held = Vec::new();
    for p in &prompts[..3] {
        let r = admit(&mut cache, &alloc, p, &[], Namespace::default());
        assert_eq!(r.hit.host_len, 16);
        cache.start_loading().unwrap();
        held.push(r);
    }
    assert!(!cache.has_free_load_back_slot());
    // A fourth host hit is not loaded (and not reported) while all three
    // event sets are in flight.
    let fourth = admit(&mut cache, &alloc, &prompts[3], &[], Namespace::default());
    assert_eq!((fourth.hit.device_len, fourth.hit.host_len), (0, 0));
    backend.release_all();
    cache.check_events().unwrap();
    assert!(cache.has_free_load_back_slot());
    for r in held {
        finish(&mut cache, &alloc, r, 17, Namespace::default());
    }
    finish(&mut cache, &alloc, fourth, 17, Namespace::default());
    assert_settled(&cache, &alloc);
}

// ---- Host hits that cannot be loaded back ----

use std::sync::atomic::Ordering::SeqCst;

/// A 32-slot device pool: path A (16 host tokens) backed up and evicted to
/// host, then path B served over the whole pool with its host copies held in
/// flight. B's path stays locked until they land, and A's load needs its
/// pages.
fn host_hit_behind_held_backups() -> (TokenCache, Arc<FakeSlotAllocator>, Arc<FakeBackend>, Vec<u32>) {
    let (mut cache, alloc, _host, backend) = write_through_cache(4, 32, 32);
    let a = toks(0..17);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    cache.check_events().unwrap();
    cache.evict_for_alloc(32).unwrap();
    assert_eq!(cache.device_sizes(), (0, 0), "A is on host only");
    backend.hold.store(true, SeqCst);
    serve(&mut cache, &alloc, &toks(100..129), &[], Namespace::default());
    cache.check_events().unwrap();
    assert!(cache.pending_write_throughs() > 0, "B's copies are in flight");
    assert_eq!(alloc.available_size(), 4, "A's 16 tokens need B's pages");
    assert_eq!(cache.evict_for_alloc(16).unwrap(), 0, "B is locked by its backups");
    (cache, alloc, backend, a)
}

/// Complete the held copies from another thread after `delay`, as the
/// device would: nothing the cache thread does afterwards is needed.
fn land_copies_after(backend: &Arc<FakeBackend>, delay: std::time::Duration) -> std::thread::JoinHandle<()> {
    backend.block_on_sync.store(true, SeqCst);
    let backend = Arc::clone(backend);
    std::thread::spawn(move || {
        std::thread::sleep(delay);
        backend.hold.store(false, SeqCst);
        backend.release_all();
    })
}

#[test]
fn a_load_back_waits_for_the_backups_that_lock_its_room() {
    let (mut cache, alloc, backend, a) = host_hit_behind_held_backups();
    let landing = land_copies_after(&backend, std::time::Duration::from_millis(20));
    let m = cache.match_prefix(&a, Namespace::default()).unwrap();
    landing.join().unwrap();
    assert_eq!((m.hit.device_len, m.hit.host_len), (0, 16), "A comes back whole");
    assert_eq!(m.load_back, LoadBackReport { host_hit_len: 16, outcome: LoadBackOutcome::Loaded });
    assert_eq!(cache.pending_write_throughs(), 0, "the backups it waited for retired");
    let c = cache.counters();
    assert_eq!((c.load_back_backup_waits, c.load_back_backup_slow_waits), (1, 0));
    assert_eq!((c.load_back_skipped_no_room, c.load_back_skipped_tokens), (0, 0));
    assert!(c.load_back_backup_wait_ns >= 20_000_000 && c.load_back_backup_wait_max_ns == c.load_back_backup_wait_ns);
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    cache.release(m.hit.lock.unwrap()).unwrap();
    assert_settled(&cache, &alloc);
}

#[test]
fn a_slow_backup_delays_the_load_back_but_lets_it_through() {
    let (mut cache, alloc, backend, a) = host_hit_behind_held_backups();
    let landing = land_copies_after(&backend, std::time::Duration::from_millis(150));
    let m = cache.match_prefix(&a, Namespace::default()).unwrap();
    landing.join().unwrap();
    assert_eq!(m.hit.host_len, 16);
    let c = cache.counters();
    assert_eq!((c.load_back_backup_waits, c.load_back_backup_slow_waits), (1, 1), "a wait of 100 ms or more is counted");
    assert!(c.load_back_backup_wait_max_ns >= 150_000_000);
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    cache.release(m.hit.lock.unwrap()).unwrap();
    assert_settled(&cache, &alloc);
}

#[test]
fn without_the_wait_a_load_back_behind_backups_is_skipped_and_counted() {
    let (mut cache, alloc, backend, a) = host_hit_behind_held_backups();
    cache.set_load_back_waits_for_backups(false);
    let m = cache.match_prefix(&a, Namespace::default()).unwrap();
    assert_eq!((m.hit.device_len, m.hit.host_len), (0, 0), "the host hit is recomputed");
    assert_eq!(m.load_back, LoadBackReport { host_hit_len: 16, outcome: LoadBackOutcome::NoRoom });
    let c = cache.counters();
    assert_eq!((c.load_back_skipped_no_room, c.load_back_skipped_tokens, c.load_back_backup_waits), (1, 16, 0));
    assert!(cache.pending_write_throughs() > 0, "nothing waited");
    cache.release(m.hit.lock.unwrap()).unwrap();
    backend.hold.store(false, SeqCst);
    backend.release_all();
    cache.check_events().unwrap();
    assert_settled(&cache, &alloc);
}

#[test]
fn a_load_back_with_no_room_defers_when_asked_and_loads_later() {
    let (mut cache, alloc, _host, _backend) = write_through_cache(4, 32, 32);
    let a = toks(0..17);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    cache.check_events().unwrap();
    cache.evict_for_alloc(32).unwrap();
    // A running request holds 29 of the 32 slots: no backup to wait for.
    let running = admit(&mut cache, &alloc, &toks(100..129), &[], Namespace::default());
    let before = cache.counters().clone();
    let locks = cache.held_locks();
    match cache.match_prefix_or_defer(&a, Namespace::default()).unwrap() {
        Admission::Deferred(r) => {
            assert_eq!(r, LoadBackReport { host_hit_len: 16, outcome: LoadBackOutcome::NoRoom });
        }
        Admission::Admitted(m) => panic!("admitted without its host hit: {:?}", m.hit),
    }
    let c = cache.counters();
    assert_eq!(cache.held_locks(), locks, "a deferred match locks nothing");
    assert_eq!((c.match_requests, c.load_back_deferrals), (before.match_requests, 1), "and counts no match");
    assert_eq!((c.load_back_skipped_no_room, c.load_back_skipped_tokens), (0, 0), "nothing was recomputed");
    // Plain admission takes the device hit only, and says so.
    let m = cache.match_prefix(&a, Namespace::default()).unwrap();
    assert_eq!((m.hit.host_len, m.load_back.outcome), (0, LoadBackOutcome::NoRoom));
    assert_eq!(cache.counters().load_back_skipped_tokens, 16);
    cache.release(m.hit.lock.unwrap()).unwrap();
    // Once the running request ends, the same request loads its host hit.
    finish(&mut cache, &alloc, running, 29, Namespace::default());
    cache.check_events().unwrap();
    match cache.match_prefix_or_defer(&a, Namespace::default()).unwrap() {
        Admission::Admitted(m) => {
            assert_eq!((m.hit.host_len, m.load_back.outcome), (16, LoadBackOutcome::Loaded));
            cache.start_loading().unwrap();
            cache.check_events().unwrap();
            cache.release(m.hit.lock.unwrap()).unwrap();
        }
        Admission::Deferred(r) => panic!("deferred again: {r:?}"),
    }
    assert_settled(&cache, &alloc);
}

#[test]
fn a_host_hit_with_no_free_event_set_defers_when_asked() {
    let (mut cache, alloc, _host, backend) = write_through_cache(4, 256, 64);
    let prompts: Vec<Vec<u32>> = (0..4u32).map(|i| toks(i * 100..i * 100 + 17)).collect();
    for p in &prompts {
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    cache.check_events().unwrap();
    cache.evict_for_alloc(256).unwrap();
    backend.hold.store(true, SeqCst);
    let mut held = Vec::new();
    for p in &prompts[..3] {
        held.push(admit(&mut cache, &alloc, p, &[], Namespace::default()));
        cache.start_loading().unwrap();
    }
    match cache.match_prefix_or_defer(&prompts[3], Namespace::default()).unwrap() {
        Admission::Deferred(r) => assert_eq!(r, LoadBackReport { host_hit_len: 16, outcome: LoadBackOutcome::NoSlot }),
        Admission::Admitted(m) => panic!("admitted without its host hit: {:?}", m.hit),
    }
    let m = cache.match_prefix(&prompts[3], Namespace::default()).unwrap();
    assert_eq!((m.hit.host_len, m.load_back.outcome), (0, LoadBackOutcome::NoSlot));
    let c = cache.counters();
    assert_eq!((c.load_back_skipped_no_slot, c.load_back_skipped_tokens, c.load_back_deferrals), (1, 16, 1));
    cache.release(m.hit.lock.unwrap()).unwrap();
    backend.hold.store(false, SeqCst);
    backend.release_all();
    cache.check_events().unwrap();
    match cache.match_prefix_or_defer(&prompts[3], Namespace::default()).unwrap() {
        Admission::Admitted(m) => {
            assert_eq!(m.hit.host_len, 16);
            cache.start_loading().unwrap();
            cache.check_events().unwrap();
            cache.release(m.hit.lock.unwrap()).unwrap();
        }
        Admission::Deferred(r) => panic!("deferred with a free event set: {r:?}"),
    }
    for r in held {
        finish(&mut cache, &alloc, r, 17, Namespace::default());
    }
    assert_settled(&cache, &alloc);
}

#[test]
fn a_short_host_hit_or_none_is_admitted_and_not_deferred() {
    let (mut cache, alloc, _host, _backend) = write_through_cache(4, 128, 32);
    // 8 host tokens: below the load-back threshold, recomputed as upstream.
    let short = toks(0..9);
    serve(&mut cache, &alloc, &short, &[], Namespace::default());
    cache.check_events().unwrap();
    cache.evict_for_alloc(128).unwrap();
    let Admission::Admitted(m) = cache.match_prefix_or_defer(&short, Namespace::default()).unwrap() else {
        panic!("a short host hit is not deferred");
    };
    assert_eq!(m.load_back, LoadBackReport { host_hit_len: 8, outcome: LoadBackOutcome::BelowThreshold });
    assert_eq!(m.hit.host_len, 0);
    cache.release(m.hit.lock.unwrap()).unwrap();
    let Admission::Admitted(m) = cache.match_prefix_or_defer(&toks(500..520), Namespace::default()).unwrap() else {
        panic!("a miss is not deferred");
    };
    assert_eq!(m.load_back, LoadBackReport::default());
    cache.release(m.hit.lock.unwrap()).unwrap();
    let c = cache.counters();
    assert_eq!(
        (c.load_back_skipped_below_threshold, c.load_back_skipped_tokens, c.load_back_deferrals),
        (1, 0, 0)
    );
    assert_settled(&cache, &alloc);
}

#[test]
fn ranks_sharing_a_tree_retire_the_same_backups_for_a_load_back() {
    struct Pair;
    impl RankConsensus for Pair {
        fn group_size(&self) -> usize {
            2
        }
        fn all_reduce_min(&self, _values: &mut [i64]) {}
    }
    // Two ranks run the same requests; each one's copies land on its own
    // schedule, but they wait for the same acks and end in the same state.
    let run = |delay_ms: u64| {
        let backend = Arc::new(FakeBackend::default());
        let alloc = Arc::new(FakeSlotAllocator::new(32));
        let host = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(32, 4, 8)));
        let anchor = HostPoolEntry {
            name: PoolName::Kv,
            allocator: Some(host),
            size_per_token: 8,
            layer_mapper: None,
            host_evict: None,
            device: None,
            packed_draft_depths: 0,
        };
        let controller = HiCacheController::new(
            Arc::clone(&backend),
            Arc::clone(&alloc),
            HostPoolGroup::new(anchor, vec![]),
            4,
            2,
            WritePolicy::WriteThrough,
            false,
        );
        let mut cache: PrefixCache<Vec<i64>, FakeBackend, FakeSlotAllocator, Pair> =
            PrefixCache::new(config(4, Some(WritePolicy::WriteThrough)), Arc::clone(&alloc), Some(controller), Pair)
                .unwrap();
        let a = toks(0..17);
        serve(&mut cache, &*alloc, &a, &[], Namespace::default());
        cache.check_events().unwrap();
        cache.evict_for_alloc(32).unwrap();
        backend.hold.store(true, SeqCst);
        serve(&mut cache, &*alloc, &toks(100..113), &[], Namespace::default());
        serve(&mut cache, &*alloc, &toks(200..217), &[], Namespace::default());
        cache.check_events().unwrap();
        let landing = land_copies_after(&backend, std::time::Duration::from_millis(delay_ms));
        let m = cache.match_prefix(&a, Namespace::default()).unwrap();
        landing.join().unwrap();
        let state = (m.hit.host_len, cache.pending_write_throughs(), cache.device_sizes(), alloc.available_size());
        cache.release(m.hit.lock.unwrap()).unwrap();
        state
    };
    let (fast, slow) = (run(1), run(60));
    assert_eq!(fast, slow);
    assert_eq!(fast.0, 16);
}

// ---- Sliding-window component (device tier) ----

pub(super) type SwaCache = PrefixCache<Vec<i64>, FakeBackend, FakeSwaAllocator>;

fn swa_cache(page: usize, window: u32, full: usize, swa: usize) -> (SwaCache, Arc<FakeSwaAllocator>) {
    let alloc = Arc::new(FakeSwaAllocator::new(full, swa));
    let mut c = config(page, None);
    c.components.push(TreeComponent::Swa {
        window_tokens: window,
        request_ring: false,
    });
    let cache = PrefixCache::new(c, Arc::clone(&alloc), None, LocalOnly).expect("valid SWA config");
    (cache, alloc)
}

/// Every Full and SWA slot in use belongs to the tree; no lock leaked.
pub(super) fn assert_swa_settled(cache: &SwaCache, alloc: &FakeSwaAllocator) {
    cache.sanity_check().unwrap();
    assert_eq!(cache.held_locks(), 0);
    let (full, full_locked) = cache.device_sizes();
    let (swa, swa_locked) = cache.swa_sizes();
    assert_eq!((full_locked, swa_locked), (0, 0));
    assert_eq!(full, alloc.full.in_use(), "Full slots: tree vs allocator");
    assert_eq!(swa, alloc.swa_in_use(), "SWA slots: tree vs allocator");
}

#[test]
fn swa_prompt_hits_when_its_window_is_resident() {
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    let prompt = toks(0..17);
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &toks(90..92), Namespace::default()).device_len, 0);
    assert_swa_settled(&cache, &alloc);
    // limit 16 -> 16; the window [12, 16) is resident.
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &[], Namespace::default()).device_len, 16);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn swa_released_prefix_becomes_tombstones_and_misses_short_matches() {
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    let prompt = toks(0..17);
    let mut r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    // The backend released the SWA side of [0, 8) as the window moved on.
    alloc.release_window(&r.slots.narrow(0, 0, 8));
    r.state.swa_evicted_seqlen = 8;
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    assert_swa_settled(&cache, &alloc);
    // Matching to 16 needs only [12, 16): still a hit.
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &[], Namespace::default()).device_len, 16);
    // Matching to 8 needs [4, 8), a tombstone: no hit, but a branch point.
    let short = toks(0..9);
    let a = admit(&mut cache, &*alloc, &short, &[], Namespace::default());
    assert_eq!(a.hit.device_len, 0);
    assert_eq!(a.swa_branching_seqlen, Some(8));
    finish(&mut cache, &*alloc, a, short.len(), Namespace::default());
    // Caching that request materialized the window at 8.
    assert_eq!(serve(&mut cache, &*alloc, &short, &[], Namespace::default()).device_len, 8);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn swa_eviction_frees_window_slots_and_full_eviction_frees_both() {
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    for i in 0..4u32 {
        serve(&mut cache, &*alloc, &toks(i * 100..i * 100 + 17), &[], Namespace::default());
    }
    assert_swa_settled(&cache, &alloc);
    let swa_before = alloc.swa_in_use();
    let (_, swa_evicted) = cache.evict_for_alloc_components(0, 16).unwrap();
    assert!(swa_evicted >= 16);
    assert!(alloc.swa_in_use() <= swa_before - 16);
    assert_swa_settled(&cache, &alloc);
    let (full_evicted, _) = cache.evict_for_alloc_components(256, 0).unwrap();
    assert!(full_evicted > 0);
    assert_eq!(alloc.full.in_use(), 0);
    assert_eq!(alloc.swa_in_use(), 0);
    assert_eq!(alloc.mapped(), 0);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn swa_concurrent_duplicates_free_both_sides_once() {
    let (mut cache, alloc) = swa_cache(4, 8, 256, 256);
    let prompt = toks(0..21);
    let a = admit(&mut cache, &*alloc, &prompt, &toks(50..52), Namespace::default());
    let b = admit(&mut cache, &*alloc, &prompt, &toks(60..62), Namespace::default());
    finish(&mut cache, &*alloc, a, prompt.len(), Namespace::default());
    finish(&mut cache, &*alloc, b, prompt.len(), Namespace::default());
    assert_swa_settled(&cache, &alloc);
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &[], Namespace::default()).device_len, 20);
    assert_swa_settled(&cache, &alloc);
}

/// The fake numbers SWA slots from `SWA_SLOT_BASE`, and three SWA slots
/// held outside the tree skew the two spaces further: every free still finds
/// the right peer. `free_swa` takes Full slots and frees their mapped SWA
/// peers (upstream `allocator/swa.py:492-515`); the tree passes Full slots
/// (`components/swa.rs` device eviction) and so does the backend's
/// out-of-window release (upstream `common.py:111-118`). Passing SWA ids, or
/// clearing the mapping in `free_full_only`, double frees or leaks here.
#[test]
fn swa_frees_find_their_peers_when_slot_spaces_diverge() {
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    let held = alloc.alloc_swa(3).unwrap();
    let settled = |cache: &SwaCache| {
        cache.sanity_check().unwrap();
        assert_eq!(cache.held_locks(), 0);
        assert_eq!(cache.device_sizes().0, alloc.full.in_use(), "Full slots: tree vs allocator");
        assert_eq!(cache.swa_sizes().0 + 3, alloc.swa_in_use(), "SWA slots: tree + held vs allocator");
    };
    for i in 0..4u32 {
        serve(&mut cache, &*alloc, &toks(i * 100..i * 100 + 17), &[], Namespace::default());
    }
    settled(&cache);
    // The backend's own window release, by the request's Full slots.
    let prompt = toks(500..517);
    let mut r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    alloc.release_window(&r.slots.narrow(0, 0, 8));
    r.state.swa_evicted_seqlen = 8;
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    settled(&cache);
    // SWA-only eviction, then everything.
    let (_, swa_evicted) = cache.evict_for_alloc_components(0, 16).unwrap();
    assert!(swa_evicted >= 16);
    settled(&cache);
    cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!((alloc.full.in_use(), alloc.swa_in_use(), alloc.mapped()), (0, 3, 0));
    settled(&cache);
    alloc.free_swa_slots(&held);
    assert_eq!(alloc.swa_in_use(), 0);
}

#[test]
fn swa_needs_swa_ops() {
    let mut c = config(4, None);
    c.components.push(TreeComponent::Swa {
        window_tokens: 4,
        request_ring: false,
    });
    let alloc = Arc::new(FakeSlotAllocator::new(8));
    let r: Result<TokenCache, _> = PrefixCache::new(c, alloc, None, LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))), "no swa_ops()");
}

// ---- Sliding-window component with the host tier ----

pub(super) struct SwaHost {
    pub(super) cache: SwaCache,
    pub(super) alloc: Arc<FakeSwaAllocator>,
    pub(super) backend: Arc<FakeBackend>,
    pub(super) host_kv: Arc<HostSlotAllocator>,
    pub(super) host_swa: Arc<HostSlotAllocator>,
}

pub(super) const SWA_HOST_PAGES: usize = 64;

fn swa_host_entry(alloc: &Arc<FakeSwaAllocator>, host: &Arc<HostSlotAllocator>) -> HostPoolEntry {
    let (a, f) = (Arc::clone(alloc), Arc::clone(alloc));
    HostPoolEntry {
        name: PoolName::Swa,
        allocator: Some(Arc::clone(host)),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: Some(crate::hicache::DevicePoolHooks {
            alloc: Box::new(move |n| a.alloc_swa(n)),
            // Fresh SWA slots, not mapped yet: freed by their own ids
            // (upstream `swa_attn_allocator.free`), not through `free_swa`.
            free: Box::new(move |t| f.free_swa_slots(t)),
            evict: None,
        }),
        packed_draft_depths: 0,
    }
}

pub(super) fn swa_host_cache(page: usize, window: u32) -> SwaHost {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeSwaAllocator::new(256, 256));
    let host_kv = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(SWA_HOST_PAGES, page, 8)));
    let host_swa = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(SWA_HOST_PAGES, page, 8)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(Arc::clone(&host_kv)),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![swa_host_entry(&alloc, &host_swa)]),
        page,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let mut c = config(page, Some(WritePolicy::WriteThrough));
    c.components.push(TreeComponent::Swa {
        window_tokens: window,
        request_ring: false,
    });
    let cache = PrefixCache::new(c, Arc::clone(&alloc), Some(controller), LocalOnly).expect("valid SWA host config");
    SwaHost {
        cache,
        alloc,
        backend,
        host_kv,
        host_swa,
    }
}

#[test]
fn swa_write_through_backs_up_both_sides_and_loads_both_back() {
    let mut s = swa_host_cache(4, 8);
    let cap = SWA_HOST_PAGES * 4;
    let prompt = toks(0..17);
    serve(&mut s.cache, &*s.alloc, &prompt, &[], Namespace::default());
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_write_throughs(), 0);
    // One 16-token node: its whole SWA value is within one window of the
    // node (swa.rs `collect_unbacked_swa_nodes_in_window_`).
    assert!(s.backend.log().iter().any(|l| l.starts_with("d2h Kv")));
    assert!(s.backend.log().iter().any(|l| l.starts_with("d2h Swa")), "{:?}", s.backend.log());
    assert_eq!(s.host_kv.available_size(), cap - 16);
    assert_eq!(s.host_swa.available_size(), cap - 16);
    assert_swa_settled(&s.cache, &s.alloc);

    // Device eviction demotes the backed-up node: both device sides go,
    // both host copies stay.
    s.cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!((s.alloc.full.in_use(), s.alloc.swa_in_use(), s.alloc.mapped()), (0, 0, 0));
    assert_eq!(s.host_swa.available_size(), cap - 16);

    // The next match loads both sides back: Full into Full-only slots, SWA
    // through the SWA pool's own device hook, then maps them.
    s.backend.clear_log();
    let r = admit(&mut s.cache, &*s.alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    s.cache.start_loading().unwrap();
    let log = s.backend.log();
    assert!(log.iter().any(|l| l.starts_with("h2d Kv")), "{log:?}");
    assert!(log.iter().any(|l| l.starts_with("h2d Swa")), "{log:?}");
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_load_backs(), 0);
    finish(&mut s.cache, &*s.alloc, r, prompt.len(), Namespace::default());
    // No SWA slot leaked: the tree owns exactly what the allocator handed out.
    assert_swa_settled(&s.cache, &s.alloc);
    let again = serve(&mut s.cache, &*s.alloc, &prompt, &[], Namespace::default());
    assert_eq!((again.device_len, again.host_len), (16, 0));
    assert_swa_settled(&s.cache, &s.alloc);
    // Evicting the loaded node again: its Full slot came from
    // `alloc_full_only` and its SWA slot from the SWA pool's hook, two free
    // lists, so `free_swa` must find the peer through the mapping.
    s.cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!((s.alloc.full.in_use(), s.alloc.swa_in_use(), s.alloc.mapped()), (0, 0, 0));
    assert_swa_settled(&s.cache, &s.alloc);
}

#[test]
fn swa_host_eviction_frees_both_host_sides() {
    let mut s = swa_host_cache(4, 8);
    let cap = SWA_HOST_PAGES * 4;
    for i in 0..3u32 {
        serve(&mut s.cache, &*s.alloc, &toks(i * 100..i * 100 + 17), &[], Namespace::default());
    }
    s.cache.check_events().unwrap();
    assert_eq!(s.host_swa.available_size(), cap - 48);
    s.cache.evict_for_alloc_components(256, 0).unwrap();
    let freed = s.cache.evict_host(1 << 20).unwrap();
    assert_eq!(freed, 48);
    assert_eq!(s.host_kv.available_size(), cap);
    assert_eq!(s.host_swa.available_size(), cap);
    s.cache.sanity_check().unwrap();
}

#[test]
fn swa_host_tier_needs_a_swa_host_pool() {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeSwaAllocator::new(64, 64));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(8, 4, 8)))),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        backend,
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![]),
        4,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let mut c = config(4, Some(WritePolicy::WriteThrough));
    c.components.push(TreeComponent::Swa {
        window_tokens: 8,
        request_ring: false,
    });
    let r: Result<SwaCache, _> = PrefixCache::new(c, alloc, Some(controller), LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))));
}

// ---- Sliding-window component in per-request rings ----

pub(super) type RingCache = PrefixCache<Vec<i64>, FakeBackend, FakeRingAllocator>;

fn ring_config(page: usize, window: u32, write_policy: Option<WritePolicy>) -> CacheConfig {
    let mut c = config(page, write_policy);
    c.components.push(TreeComponent::Swa {
        window_tokens: window,
        request_ring: true,
    });
    c
}

fn assert_ring_settled(cache: &RingCache, alloc: &FakeRingAllocator) {
    cache.sanity_check().unwrap();
    assert_eq!(cache.held_locks(), 0);
    let (full, full_locked) = cache.device_sizes();
    assert_eq!(full_locked, 0);
    assert_eq!(full, alloc.full.in_use(), "Full slots: tree vs allocator");
}

#[test]
fn ring_matches_through_released_windows() {
    let alloc = Arc::new(FakeRingAllocator::new(256, 64));
    let mut cache: RingCache =
        PrefixCache::new(ring_config(4, 4, None), Arc::clone(&alloc), None, LocalOnly).unwrap();
    let prompt = toks(0..17);
    let mut r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    // The window moved past [0, 8) while the request ran.
    r.state.swa_evicted_seqlen = 8;
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    assert_ring_settled(&cache, &alloc);
    // A paged window would miss at 8 (its [4, 8) is a tombstone); the ring
    // validator accepts a tombstone whose Full KV is live (swa.rs
    // `create_match_validator`), and the request rebuilds its own ring.
    let short = toks(0..9);
    let a = admit(&mut cache, &*alloc, &short, &[], Namespace::default());
    assert_eq!(a.hit.device_len, 8);
    finish(&mut cache, &*alloc, a, short.len(), Namespace::default());
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &[], Namespace::default()).device_len, 16);
    assert_ring_settled(&cache, &alloc);
}

#[test]
fn ring_runs_no_swa_eviction() {
    let alloc = Arc::new(FakeRingAllocator::new(256, 64));
    let mut cache: RingCache =
        PrefixCache::new(ring_config(4, 4, None), Arc::clone(&alloc), None, LocalOnly).unwrap();
    for i in 0..3u32 {
        serve(&mut cache, &*alloc, &toks(i * 100..i * 100 + 17), &[], Namespace::default());
    }
    let before = cache.device_sizes();
    assert_eq!(cache.evict_for_alloc_components(0, 16).unwrap(), (0, 0));
    assert_eq!(cache.device_sizes(), before);
    // Full eviction still works.
    let (full, _) = cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!(full, 48);
    assert_ring_settled(&cache, &alloc);
    assert_eq!(alloc.full.in_use(), 0);
}

pub(super) fn ring_host_cache(page: usize, window: u32, swa_host_pool: bool) -> Result<(RingCache, Arc<FakeRingAllocator>, Arc<FakeBackend>), CacheError> {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeRingAllocator::new(256, 64));
    let host_kv = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(64, page, 8)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(host_kv),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let others = if swa_host_pool {
        vec![HostPoolEntry {
            name: PoolName::Swa,
            allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(64, page, 8)))),
            size_per_token: 8,
            layer_mapper: None,
            host_evict: None,
            device: None,
            packed_draft_depths: 0,
        }]
    } else {
        vec![]
    };
    let controller = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, others),
        page,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let cache = PrefixCache::new(
        ring_config(page, window, Some(WritePolicy::WriteThrough)),
        Arc::clone(&alloc),
        Some(controller),
        LocalOnly,
    )?;
    Ok((cache, alloc, backend))
}

#[test]
fn ring_host_tier_moves_full_kv_only() {
    let (mut cache, alloc, backend) = ring_host_cache(4, 8, false).unwrap();
    let prompt = toks(0..17);
    serve(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    assert_eq!(cache.pending_write_throughs(), 0);
    assert!(backend.log().iter().any(|l| l.starts_with("d2h Kv")));
    assert!(!backend.log().iter().any(|l| l.contains("Swa")), "{:?}", backend.log());
    cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!(alloc.full.in_use(), 0);
    // A backed-up node with no SWA value is a ring match boundary: a host hit.
    backend.clear_log();
    let r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    assert!(!backend.log().iter().any(|l| l.contains("Swa")), "{:?}", backend.log());
    cache.check_events().unwrap();
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    assert_ring_settled(&cache, &alloc);
    let again = serve(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((again.device_len, again.host_len), (16, 0));
    assert_ring_settled(&cache, &alloc);
}

#[test]
fn ring_takes_no_swa_host_pool() {
    assert!(matches!(ring_host_cache(4, 8, true), Err(CacheError::Unsupported(_))));
}

// ---- State component (snapshots at node ends) ----

pub(super) type StateCache = PrefixCache<Vec<i64>, FakeBackend, FakeStateAllocator>;

fn state_cache(page: usize, states: usize) -> (StateCache, Arc<FakeStateAllocator>) {
    let alloc = Arc::new(FakeStateAllocator::new(256, states));
    let mut c = config(page, None);
    c.components.push(TreeComponent::State { slot_bytes: 1024 });
    let cache = PrefixCache::new(c, Arc::clone(&alloc), None, LocalOnly).expect("valid State config");
    (cache, alloc)
}

pub(super) fn assert_state_settled(cache: &StateCache, alloc: &FakeStateAllocator) {
    cache.sanity_check().unwrap();
    assert_eq!(cache.held_locks(), 0);
    let (full, full_locked) = cache.device_sizes();
    let (states, states_locked) = cache.state_sizes();
    assert_eq!((full_locked, states_locked), (0, 0));
    assert_eq!(full, alloc.full.in_use(), "Full slots: tree vs allocator");
    assert_eq!(states, alloc.states.in_use(), "state slots: tree vs allocator");
}

/// Admit, attach a snapshot after `snapshot_at` tokens (if any), finish.
pub(super) fn serve_with_snapshot(
    cache: &mut StateCache,
    alloc: &FakeStateAllocator,
    prompt: &[u32],
    snapshot_at: Option<usize>,
) -> (PrefixHit, Option<u32>, Option<usize>) {
    let mut r = admit(cache, alloc, prompt, &[], Namespace::default());
    let m = (r.hit, r.state_slot, r.state_branching_seqlen);
    if let Some(at) = snapshot_at {
        let slot = cache.alloc_state_slot().unwrap().expect("a free state slot");
        r.state.state_snapshot = Some(StateSnapshot { tokens: at, slot });
    }
    finish(cache, alloc, r, prompt.len(), Namespace::default());
    m
}

#[test]
fn state_hits_stop_at_the_deepest_snapshot() {
    let (mut cache, alloc) = state_cache(4, 8);
    let prompt = toks(0..33);
    // Snapshot after 16 of 32 cacheable tokens: only 16 enter the tree.
    let (hit, slot, _) = serve_with_snapshot(&mut cache, &alloc, &prompt, Some(16));
    assert_eq!((hit.device_len, slot), (0, None));
    assert_eq!(cache.device_sizes().0, 16);
    assert_eq!(cache.state_sizes(), (1, 0));
    assert_state_settled(&cache, &alloc);
    // The next request hits those 16 and gets their snapshot; its own
    // snapshot at 32 extends the cache.
    let (hit, first, _) = serve_with_snapshot(&mut cache, &alloc, &prompt, Some(32));
    assert_eq!(hit.device_len, 16);
    assert!(first.is_some());
    assert_eq!(cache.state_sizes(), (2, 0));
    let (hit, second, _) = serve_with_snapshot(&mut cache, &alloc, &prompt, None);
    assert_eq!(hit.device_len, 32);
    assert!(second.is_some() && second != first);
    // A prompt that ends between the two snapshots falls back to the first;
    // the Full KV reaches 24, the next place a snapshot would extend the hit.
    let (hit, slot, branching) = serve_with_snapshot(&mut cache, &alloc, &toks(0..25), None);
    assert_eq!((hit.device_len, slot, branching), (16, first, Some(24)));
    assert_state_settled(&cache, &alloc);
}

#[test]
fn state_without_a_snapshot_caches_nothing() {
    let (mut cache, alloc) = state_cache(4, 8);
    let prompt = toks(0..17);
    serve_with_snapshot(&mut cache, &alloc, &prompt, None);
    assert_eq!(cache.device_sizes(), (0, 0));
    assert_eq!(alloc.full.in_use(), 0);
    let (hit, _, _) = serve_with_snapshot(&mut cache, &alloc, &prompt, None);
    assert_eq!(hit.device_len, 0);
    assert_state_settled(&cache, &alloc);
}

#[test]
fn state_a_snapshot_the_tree_already_holds_is_freed() {
    let (mut cache, alloc) = state_cache(4, 8);
    let prompt = toks(0..17);
    // Two requests run concurrently, both miss and both snapshot at 16.
    let mut a = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    let mut b = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    for r in [&mut a, &mut b] {
        let slot = cache.alloc_state_slot().unwrap().unwrap();
        r.state.state_snapshot = Some(StateSnapshot { tokens: 16, slot });
    }
    finish(&mut cache, &*alloc, a, prompt.len(), Namespace::default());
    finish(&mut cache, &*alloc, b, prompt.len(), Namespace::default());
    assert_eq!(cache.state_sizes(), (1, 0));
    assert_eq!(alloc.states.in_use(), 1, "the duplicate snapshot went back");
    assert_state_settled(&cache, &alloc);
}

#[test]
fn state_slot_allocation_evicts_a_cached_snapshot() {
    let (mut cache, alloc) = state_cache(4, 2);
    for i in 0..2u32 {
        serve_with_snapshot(&mut cache, &alloc, &toks(i * 100..i * 100 + 17), Some(16));
    }
    assert_eq!(cache.state_sizes(), (2, 0));
    assert_eq!(alloc.states.in_use(), 2);
    // No slot free: allocating evicts one cached snapshot (a leaf, so its
    // Full KV goes with it).
    let slot = cache.alloc_state_slot().unwrap().expect("evicted one");
    assert_eq!(cache.state_sizes(), (1, 0));
    assert_eq!(cache.device_sizes().0, 16);
    crate::hicache::StateSlotOps::free(&*alloc, &slot_tensor(slot));
    assert_state_settled(&cache, &alloc);
    assert_eq!(cache.evict_state_slots(1).unwrap(), 1);
    assert_eq!(cache.state_sizes(), (0, 0));
    assert_state_settled(&cache, &alloc);
}

#[test]
fn state_needs_state_slots_and_a_state_host_pool() {
    let mut c = config(4, None);
    c.components.push(TreeComponent::State { slot_bytes: 1024 });
    let r: Result<TokenCache, _> = PrefixCache::new(c, Arc::new(FakeSlotAllocator::new(8)), None, LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))), "no state_ops()");
    let (_, alloc, _host, backend) = write_through_cache(4, 64, 8);
    drop(alloc);
    let alloc = Arc::new(FakeStateAllocator::new(64, 4));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(8, 4, 8)))),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        backend,
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![]),
        4,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let mut c = config(4, Some(WritePolicy::WriteThrough));
    c.components.push(TreeComponent::State { slot_bytes: 1024 });
    let r: Result<StateCache, _> = PrefixCache::new(c, alloc, Some(controller), LocalOnly);
    assert!(matches!(r, Err(CacheError::Unsupported(_))), "no Mamba host pool");
}

// ---- State component with the host tier ----

/// The State host pool: one slot per snapshot, so a page of one slot.
fn state_host_entry(
    states: impl Fn(usize) -> Option<Tensor> + Send + Sync + 'static,
    free: impl Fn(&Tensor) + Send + Sync + 'static,
    host: &Arc<HostSlotAllocator>,
) -> HostPoolEntry {
    HostPoolEntry {
        name: PoolName::Mamba,
        allocator: Some(Arc::clone(host)),
        size_per_token: 64,
        layer_mapper: None,
        host_evict: None,
        device: Some(crate::hicache::DevicePoolHooks {
            alloc: Box::new(states),
            free: Box::new(free),
            evict: None,
        }),
        packed_draft_depths: 0,
    }
}

pub(super) struct StateHost {
    pub(super) cache: StateCache,
    pub(super) alloc: Arc<FakeStateAllocator>,
    pub(super) backend: Arc<FakeBackend>,
    pub(super) host_state: Arc<HostSlotAllocator>,
}

pub(super) fn state_host_cache(page: usize) -> StateHost {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeStateAllocator::new(256, 8));
    let host_kv = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(64, page, 8)));
    let host_state = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(8, 1, 64)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(host_kv),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let (a, f) = (Arc::clone(&alloc), Arc::clone(&alloc));
    let entry = state_host_entry(
        move |n| crate::hicache::StateSlotOps::alloc(&*a, n),
        move |t| crate::hicache::StateSlotOps::free(&*f, t),
        &host_state,
    );
    let controller = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![entry]),
        page,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let mut c = config(page, Some(WritePolicy::WriteThrough));
    c.components.push(TreeComponent::State { slot_bytes: 1024 });
    let cache = PrefixCache::new(c, Arc::clone(&alloc), Some(controller), LocalOnly).expect("valid State host config");
    StateHost {
        cache,
        alloc,
        backend,
        host_state,
    }
}

#[test]
fn state_host_tier_backs_up_and_loads_back_snapshots() {
    let mut s = state_host_cache(4);
    let prompt = toks(0..17);
    serve_with_snapshot(&mut s.cache, &s.alloc, &prompt, Some(16));
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_write_throughs(), 0);
    assert!(s.backend.log().iter().any(|l| l.starts_with("d2h Mamba")), "{:?}", s.backend.log());
    assert_eq!(s.host_state.available_size(), 7);
    // Device eviction demotes the node: Full KV and snapshot leave the device.
    s.cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!((s.alloc.full.in_use(), s.alloc.states.in_use()), (0, 0));
    // The host hit loads both back; the snapshot lands in a fresh slot.
    s.backend.clear_log();
    let r = admit(&mut s.cache, &*s.alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    assert!(r.state_slot.is_some());
    s.cache.start_loading().unwrap();
    assert!(s.backend.log().iter().any(|l| l.starts_with("h2d Mamba")), "{:?}", s.backend.log());
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_load_backs(), 0);
    finish(&mut s.cache, &*s.alloc, r, prompt.len(), Namespace::default());
    assert_state_settled(&s.cache, &s.alloc);
    let (hit, slot, _) = serve_with_snapshot(&mut s.cache, &s.alloc, &prompt, None);
    assert_eq!((hit.device_len, hit.host_len), (16, 0));
    assert!(slot.is_some());
    assert_state_settled(&s.cache, &s.alloc);
}

/// A snapshot slot whose copy to host is queued or still running is never handed
/// to another request: its next writer would change what the host stores under
/// the first request's hash.
#[test]
fn a_state_slot_is_not_reused_while_its_host_copy_runs() {
    let mut s = state_host_cache(4);
    s.backend.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    serve_with_snapshot(&mut s.cache, &s.alloc, &toks(0..17), Some(16));
    // Take every other slot, so a new snapshot can only come from the cached one.
    let mut taken = Vec::new();
    while s.alloc.states.available_size() > 0 {
        taken.push(s.cache.alloc_state_slot().unwrap().expect("a free slot"));
    }
    assert_eq!(taken.len(), 7);
    let refused = |s: &mut StateHost, when: &str| {
        assert_eq!(s.cache.pending_write_throughs(), 1, "{when}");
        assert_eq!(s.cache.alloc_state_slot().unwrap(), None, "{when}: the slot went to another request");
        assert_eq!(s.cache.evict_state_slots(1).unwrap(), 0, "{when}");
        assert_eq!(s.cache.evict_for_alloc_components(256, 0).unwrap().0, 0, "{when}: eviction for Full KV took the node");
        assert_eq!((s.cache.state_sizes(), s.alloc.states.in_use()), ((0, 1), 8), "{when}");
    };
    refused(&mut s, "copy queued");
    s.cache.check_events().unwrap();
    assert!(s.backend.log().iter().any(|l| l.starts_with("d2h Mamba")), "{:?}", s.backend.log());
    refused(&mut s, "copy running");
    s.cache.check_events().unwrap();
    refused(&mut s, "copy still running a step later");
    // The copy lands: the slot is the next request's, and the snapshot stays on the host.
    s.backend.release_all();
    s.cache.check_events().unwrap();
    assert_eq!(s.cache.pending_write_throughs(), 0);
    let slot = s.cache.alloc_state_slot().unwrap().expect("the copied snapshot gives way");
    assert!(!taken.contains(&slot));
    assert_eq!(s.host_state.available_size(), 7);
    for slot in taken.into_iter().chain([slot]) {
        crate::hicache::StateSlotOps::free(&*s.alloc, &slot_tensor(slot));
    }
    assert_state_settled(&s.cache, &s.alloc);
}

#[test]
fn state_host_hit_needs_a_snapshot_too() {
    let mut s = state_host_cache(4);
    // One 32-token node, its snapshot at 32, all backed up.
    serve_with_snapshot(&mut s.cache, &s.alloc, &toks(0..33), Some(32));
    s.cache.check_events().unwrap();
    // A 16-token match splits it: the prefix node [0, 16) gets Full KV but
    // no snapshot (the snapshot stays at the end of the original node).
    let (hit, slot, _) = serve_with_snapshot(&mut s.cache, &s.alloc, &toks(0..17), None);
    assert_eq!((hit.device_len, hit.host_len, slot), (0, 0, None));
    s.cache.check_events().unwrap();
    // Full KV of both nodes goes to host only.
    s.cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!(s.alloc.full.in_use(), 0);
    // [0, 16) has its Full KV on host and no snapshot anywhere: a miss.
    let (hit, slot, _) = serve_with_snapshot(&mut s.cache, &s.alloc, &toks(0..17), None);
    assert_eq!((hit.device_len, hit.host_len, slot), (0, 0, None));
    // [16, 32) has its snapshot on host: a 32-token host hit.
    let r = admit(&mut s.cache, &*s.alloc, &toks(0..33), &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 32));
    assert!(r.state_slot.is_some());
    s.cache.start_loading().unwrap();
    s.cache.check_events().unwrap();
    finish(&mut s.cache, &*s.alloc, r, 33, Namespace::default());
    assert_state_settled(&s.cache, &s.alloc);
}

#[test]
fn ring_with_state_moves_full_kv_and_snapshots_but_no_swa() {
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeRingAllocator::with_states(256, 64, 8));
    let host_kv = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(64, 4, 8)));
    let host_state = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(8, 1, 64)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(host_kv),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let (a, f) = (Arc::clone(&alloc), Arc::clone(&alloc));
    let entry = state_host_entry(
        move |n| crate::hicache::StateSlotOps::alloc(&*a, n),
        move |t| crate::hicache::StateSlotOps::free(&*f, t),
        &host_state,
    );
    let controller = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![entry]),
        4,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let mut c = ring_config(4, 8, Some(WritePolicy::WriteThrough));
    c.components.push(TreeComponent::State { slot_bytes: 1024 });
    let mut cache: RingCache = PrefixCache::new(c, Arc::clone(&alloc), Some(controller), LocalOnly).unwrap();
    let prompt = toks(0..17);
    let mut r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    let slot = cache.alloc_state_slot().unwrap().unwrap();
    r.state.state_snapshot = Some(StateSnapshot { tokens: 16, slot });
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    cache.check_events().unwrap();
    assert!(backend.log().iter().any(|l| l.starts_with("d2h Mamba")));
    assert!(!backend.log().iter().any(|l| l.contains("Swa")), "{:?}", backend.log());
    cache.evict_for_alloc_components(256, 0).unwrap();
    assert_eq!(alloc.full.in_use(), 0);
    let r = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    assert!(r.state_slot.is_some(), "the ring is rebuilt from the loaded snapshot");
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &*alloc, r, prompt.len(), Namespace::default());
    assert_ring_settled(&cache, &alloc);
    assert_eq!(cache.state_sizes().0, alloc.states.as_ref().unwrap().in_use());
}

/// Upstream `checkpoint_into_tree` for a running request (`checkpoint_kv_cache`
/// after its prefill): the prompt is the tree's before the request finishes.
fn checkpoint<K: ChildKeyType, A: DeviceKvAllocator<FakeBackend>, R: RankConsensus>(
    cache: &mut PrefixCache<K, FakeBackend, A, R>,
    r: &mut Admitted,
    up_to: usize,
) -> CacheCheckpoint {
    let before = r.state.protected_len;
    let done = cache.cache_checkpoint(&r.tokens[..up_to], &r.slots, Namespace::default(), &mut r.state).unwrap();
    assert!(r.state.lock.is_some(), "the lock moved onto the inserted node");
    assert_eq!(done.tree_indices.numel(), r.state.protected_len);
    assert!(r.state.protected_len >= before);
    // Upstream rebinds req_to_token[protected..] to the tree's slots.
    let rest = r.slots.numel() - r.state.protected_len;
    r.slots = Tensor::cat(&[&done.tree_indices, &r.slots.narrow(0, r.state.protected_len as i64, rest as i64)], 0);
    done
}

#[test]
fn a_checkpointed_prompt_hits_before_its_request_finishes() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    let prompt = toks(0..17);
    let mut a = admit(&mut cache, &alloc, &prompt, &toks(50..60), Namespace::default());
    checkpoint(&mut cache, &mut a, prompt.len());
    assert_eq!(a.state.protected_len, 16);
    // While A decodes, the same prompt hits A's checkpoint.
    let b = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!(b.hit.device_len, 16);
    finish(&mut cache, &alloc, b, prompt.len(), Namespace::default());
    // A finishes from its new protected length: only the output is new.
    finish(&mut cache, &alloc, a, prompt.len(), Namespace::default());
    assert_settled(&cache, &alloc);
    let mut follow = prompt.clone();
    follow.extend(toks(50..60));
    follow.extend(toks(90..93));
    let c = serve(&mut cache, &alloc, &follow, &[], Namespace::default());
    assert_eq!(c.device_len, 24, "the finish extended the checkpointed path");
    assert_settled(&cache, &alloc);
}

#[test]
fn concurrent_checkpoints_of_one_prompt_insert_once_and_free_duplicates_once() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    let prompt = toks(0..17);
    let mut a = admit(&mut cache, &alloc, &prompt, &toks(50..52), Namespace::default());
    let mut b = admit(&mut cache, &alloc, &prompt, &toks(60..62), Namespace::default());
    let a_slots = a.slots.narrow(0, 0, 16).copy();
    checkpoint(&mut cache, &mut a, prompt.len());
    let frees_before = alloc.frees.lock().len();
    let second = checkpoint(&mut cache, &mut b, prompt.len());
    assert_eq!(second.prefix_len, 16, "the tree held the prompt already");
    assert!(alloc.frees.lock().len() > frees_before, "B's duplicate pages were freed");
    assert_eq!(second.tree_indices.to_vec(), a_slots.to_vec(), "B reads A's pages now");
    // The allocator panics on a double free: finishing both frees nothing twice.
    finish(&mut cache, &alloc, a, prompt.len(), Namespace::default());
    finish(&mut cache, &alloc, b, prompt.len(), Namespace::default());
    assert_settled(&cache, &alloc);
}

#[test]
fn an_aborted_request_after_its_checkpoint_leaves_the_node_and_no_lock() {
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    let prompt = toks(0..13);
    let mut a = admit(&mut cache, &alloc, &prompt, &toks(50..58), Namespace::default());
    checkpoint(&mut cache, &mut a, prompt.len());
    assert_eq!(a.state.protected_len, 12);
    let (_, locked) = cache.device_sizes();
    assert_eq!(locked, 12, "the checkpointed path is locked while A runs");
    // Abort (or a disconnect): release the lock, free what the tree does not own.
    cache.release(a.state.lock.take().unwrap()).unwrap();
    let n = a.slots.numel();
    alloc.free(&a.slots.narrow(0, 12, (n - 12) as i64));
    assert_settled(&cache, &alloc);
    let (evictable, locked) = cache.device_sizes();
    assert_eq!((evictable, locked), (12, 0));
    // The prompt still hits, and a full eviction frees it once.
    let b = serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!(b.device_len, 12);
    cache.evict_for_alloc(1 << 10).unwrap();
    assert_eq!(cache.device_sizes(), (0, 0));
    assert_eq!(alloc.in_use(), 0);
}

/// The SWA case the checkpoint exists for: decode slides the window past the
/// prompt before the request finishes. Finish-only, the prompt's window is a
/// tombstone by then and a repeat misses; checkpointed after the prefill, the
/// window is the tree's and a repeat hits the whole aligned prompt.
#[test]
fn swa_a_checkpointed_prompt_keeps_its_window_after_decode_moves_on() {
    let prompt = toks(0..17);
    let output = toks(90..100);
    // Counter-case: no checkpoint; decode released the SWA of [0, 20).
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    let mut a = admit(&mut cache, &*alloc, &prompt, &output, Namespace::default());
    alloc.release_window(&a.slots.narrow(0, 0, 20));
    a.state.swa_evicted_seqlen = 20;
    finish(&mut cache, &*alloc, a, prompt.len(), Namespace::default());
    let b = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!(b.hit.device_len, 0, "the window before 16 left with the decode");
    finish(&mut cache, &*alloc, b, prompt.len(), Namespace::default());
    assert_swa_settled(&cache, &alloc);

    // Checkpointed after the prefill: the tree owns [0, 16) with its window.
    let (mut cache, alloc) = swa_cache(4, 4, 256, 256);
    let mut a = admit(&mut cache, &*alloc, &prompt, &output, Namespace::default());
    checkpoint(&mut cache, &mut a, prompt.len());
    assert_eq!(a.state.protected_len, 16);
    // Decode moves on: the request frees only its own out-of-window SWA.
    alloc.release_window(&a.slots.narrow(0, 16, 4));
    a.state.swa_evicted_seqlen = 20;
    let b = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    assert_eq!(b.hit.device_len, 16, "the checkpointed window is still there");
    finish(&mut cache, &*alloc, b, prompt.len(), Namespace::default());
    finish(&mut cache, &*alloc, a, prompt.len(), Namespace::default());
    assert_swa_settled(&cache, &alloc);
    assert_eq!(serve(&mut cache, &*alloc, &prompt, &[], Namespace::default()).device_len, 16);
    assert_swa_settled(&cache, &alloc);
}

#[test]
fn checkpointing_into_a_state_tree_is_refused() {
    let (mut cache, alloc) = state_cache(4, 4);
    let prompt = toks(0..17);
    let mut a = admit(&mut cache, &*alloc, &prompt, &[], Namespace::default());
    let refused = cache.cache_checkpoint(&a.tokens, &a.slots, Namespace::default(), &mut a.state);
    assert!(matches!(refused, Err(CacheError::Unsupported(_))), "{refused:?}");
    assert_eq!(a.state.protected_len, 0, "nothing changed");
    if let Some(lock) = a.state.lock.take() {
        cache.release(lock).unwrap();
    }
    DeviceKvAllocator::free(&*alloc, &a.slots);
    assert_state_settled(&cache, &alloc);
}

#[test]
fn a_peek_reports_the_hit_and_takes_nothing() {
    let (mut cache, alloc, backend, prompt) = evicted_to_host(4);
    backend.clear_log();
    let counters = cache.counters().clone();
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    // A prompt that ends inside the node (the walk splits it), and one that shares nothing.
    assert_eq!(cache.peek_prefix(&prompt[..10], Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 8 });
    assert_eq!(cache.peek_prefix(&toks(500..517), Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    assert_eq!(cache.peek_prefix(&[], Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    let other = Namespace { extra_key: None, cache_salt: Some("other") };
    assert_eq!(cache.peek_prefix(&prompt, other).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    assert_eq!((cache.held_locks(), cache.pending_load_backs()), (0, 0));
    assert!(backend.log().is_empty(), "no copy starts");
    assert_eq!(format!("{:?}", cache.counters()), format!("{counters:?}"));
    // The admission finds what the peek reported, and afterwards the prefix is on the device.
    let r = admit(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });
    assert_settled(&cache, &alloc);
}

#[test]
fn a_peeked_prefix_is_evicted_after_the_others() {
    let (first, second) = (toks(0..17), toks(100..117));
    // Device tier: the older prefix stays because a waiting request looked at it.
    let (mut cache, alloc) = device_cache::<Vec<i64>>(4, 256);
    for p in [&first, &second] {
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    assert_eq!(cache.peek_prefix(&first, Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });
    cache.evict_for_alloc(16).unwrap();
    assert_eq!(cache.peek_prefix(&first, Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });
    assert_eq!(cache.peek_prefix(&second, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    assert_settled(&cache, &alloc);
    // Host tier: the same once the device copies are gone.
    let (mut cache, alloc, _host, _backend) = write_through_cache(4, 256, 64);
    for p in [&first, &second] {
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    cache.check_events().unwrap();
    cache.evict_for_alloc(256).unwrap();
    assert_eq!(cache.peek_prefix(&first, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    cache.evict_host(16).unwrap();
    assert_eq!(cache.peek_prefix(&first, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(cache.peek_prefix(&second, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    assert_settled(&cache, &alloc);
}


fn write_back_cache(page_size: usize, capacity: usize, host_pages: usize) -> WriteThrough<Vec<i64>> {
    host_tier_cache_keyed(page_size, capacity, host_pages, WritePolicy::WriteBack)
}

#[test]
fn write_back_takes_a_full_tree_of_one_rank() {
    let (cache, alloc, _host, _backend) = write_back_cache(4, 128, 16);
    assert_eq!(cache.held_locks(), 0);
    drop((cache, alloc));
    // A group of ranks would have to agree on every blocking ack and on the
    // duplicate reclaims; not wired.
    struct Two;
    impl RankConsensus for Two {
        fn group_size(&self) -> usize {
            2
        }
        fn all_reduce_min(&self, _values: &mut [i64]) {}
    }
    let backend = Arc::new(FakeBackend::default());
    let alloc = Arc::new(FakeSlotAllocator::new(128));
    let host = Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(16, 4, 8)));
    let anchor = HostPoolEntry {
        name: PoolName::Kv,
        allocator: Some(host),
        size_per_token: 8,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    };
    let controller = HiCacheController::new(
        backend,
        Arc::clone(&alloc),
        HostPoolGroup::new(anchor, vec![]),
        4,
        2,
        WritePolicy::WriteBack,
        false,
    );
    let r = PrefixCache::<Vec<i64>, _, _, _>::new(config(4, Some(WritePolicy::WriteBack)), alloc, Some(controller), Two);
    assert!(matches!(r, Err(CacheError::Unsupported(_))));
}

#[test]
fn write_back_copies_to_host_on_eviction_not_on_insert() {
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 16);
    let host_free = host.available_size();
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    cache.check_events().unwrap();
    assert_eq!(cache.pending_write_throughs(), 0, "an insert queues no backup");
    assert_eq!(cache.counters().backup_tokens, 0);
    assert_eq!(host.available_size(), host_free);
    assert_settled(&cache, &alloc);

    // Eviction copies the leaf to host, waits for the copy, then frees the device side.
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 16);
    assert_eq!(cache.device_sizes(), (0, 0));
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(host.available_size(), host_free - 16);
    assert_eq!(cache.pending_write_throughs(), 0, "the backup retired before the demote");
    assert_eq!(cache.counters().backup_tokens, 16);
    assert_eq!(cache.counters().write_back_backups, 1);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_eq!(cache.counters().write_back_waits, 1);
    assert_eq!(cache.held_locks(), 0);
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });

    // The host copy loads back as with write-through.
    let r = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_settled(&cache, &alloc);
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });

    // Evicted again: the host copy is still there, nothing is written twice.
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 16);
    assert_eq!(cache.counters().backup_tokens, 16);
    assert_eq!(cache.counters().write_back_backups, 1);
    assert_eq!(cache.counters().write_back_waits, 1, "no copy, no wait");
    assert_eq!(host.available_size(), host_free - 16);
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_holds_distinct_prefixes_on_device_and_host() {
    // Device room for two 16-token prompts, host room for two: four survive,
    // where write-through keeps a host copy of the device ones and holds two.
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 40, 8);
    let prompts: Vec<Vec<u32>> = (0..4u32).map(|i| toks(i * 100..i * 100 + 17)).collect();
    for p in &prompts {
        let need = 17usize.saturating_sub(alloc.available_size());
        if need > 0 {
            cache.evict_for_alloc(need).unwrap();
        }
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    assert_eq!(host.available_size(), 0);
    let hits: Vec<PrefixPeek> = prompts.iter().map(|p| cache.peek_prefix(p, Namespace::default()).unwrap()).collect();
    assert_eq!(hits.iter().map(|h| h.device_len + h.host_len).sum::<usize>(), 64, "{hits:?}");
    assert_eq!(cache.counters().write_back_backups, 2);
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_makes_host_room_before_the_copy() {
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 4);
    let (a, b) = (toks(0..17), toks(100..117));
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    // The older prompt goes to host first, then makes room for the newer one.
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 32);
    assert_eq!(cache.peek_prefix(&a, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 0 });
    assert_eq!(cache.peek_prefix(&b, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(host.available_size(), 0);
    assert_eq!(cache.counters().write_back_backups, 2);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_drops_what_the_host_tier_cannot_hold() {
    // Eight host slots never fit a 16-token node: the node goes without a copy.
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 2);
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 16);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(host.available_size(), 8);
    assert_eq!(cache.counters().write_back_backups, 0);
    assert_eq!(cache.counters().write_back_dropped_tokens, 16);
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek::default());
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_waits_once_per_eviction() {
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 64, 16);
    let host_free = host.available_size();
    let prompts = [toks(0..17), toks(100..117), toks(200..217)];
    for p in &prompts {
        serve(&mut cache, &alloc, p, &[], Namespace::default());
    }
    assert_eq!(alloc.in_use(), 48);
    // One leaf is enough: only the oldest goes.
    assert_eq!(cache.evict_for_alloc(16).unwrap(), 16);
    assert_eq!(cache.counters().write_back_backups, 1);
    assert_eq!(cache.counters().write_back_waits, 1);
    assert_eq!(cache.peek_prefix(&prompts[0], Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(cache.peek_prefix(&prompts[1], Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });
    // The other two leave together behind one wait.
    assert_eq!(cache.evict_for_alloc(48).unwrap(), 32);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(cache.counters().write_back_backups, 3);
    assert_eq!(cache.counters().write_back_waits, 2);
    assert_eq!(host.available_size(), host_free - 48);
    assert_eq!(cache.pending_write_throughs(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_evicts_a_parent_once_its_children_landed() {
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 16);
    let host_free = host.available_size();
    // Three shared pages under two one-page children, nothing on host yet.
    let mut a = toks(0..12);
    a.extend(toks(100..105));
    let mut b = toks(0..12);
    b.extend(toks(200..205));
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    assert_eq!(alloc.in_use(), 20);
    // The children land first; the parent, a D-leaf only then, follows in
    // the same eviction.
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 20);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(cache.counters().write_back_backups, 3);
    assert_eq!(cache.counters().write_back_waits, 2);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_eq!(host.available_size(), host_free - 20);
    assert_eq!(cache.peek_prefix(&a, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(cache.peek_prefix(&b, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_lands_the_batch_to_make_host_room() {
    // Host room for one 16-token node: the queued copy of the first victim
    // lands so its host copy can make way for the second.
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 4);
    let a = toks(0..17);
    let b = toks(100..117);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 32);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(host.available_size(), 0);
    assert_eq!(cache.counters().write_back_backups, 2);
    assert_eq!(cache.counters().write_back_waits, 2);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_eq!(cache.peek_prefix(&a, Namespace::default()).unwrap(), PrefixPeek::default());
    assert_eq!(cache.peek_prefix(&b, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_settled(&cache, &alloc);
}

fn hold(backend: &FakeBackend) {
    backend.hold.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Position of the first log line starting with `prefix`.
fn log_pos(log: &[String], prefix: &str) -> usize {
    log.iter().position(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("no `{prefix}` in {log:?}"))
}

/// The event recorded last on `stream` before `before`.
fn last_record_on(log: &[String], stream: &str, before: usize) -> String {
    log[..before]
        .iter()
        .rev()
        .find_map(|l| l.strip_prefix("record ").and_then(|r| r.strip_suffix(&format!(" {stream}"))))
        .unwrap_or_else(|| panic!("no record on {stream} before line {before}: {log:?}"))
        .to_string()
}

fn fenced_write_back_cache(
    page_size: usize,
    capacity: usize,
    host_pages: usize,
) -> WriteThrough<Vec<i64>> {
    let (mut cache, alloc, host, backend) = write_back_cache(page_size, capacity, host_pages);
    cache.set_write_back_fence(true).unwrap();
    (cache, alloc, host, backend)
}

#[test]
fn write_back_fence_takes_the_write_back_policy_only() {
    let (mut cache, _alloc, _host, _backend) = write_through_cache_keyed::<Vec<i64>>(4, 128, 16);
    assert!(matches!(cache.set_write_back_fence(true), Err(CacheError::Unsupported(_))));
    cache.set_write_back_fence(false).unwrap();
}

#[test]
fn a_fenced_write_back_orders_the_forward_behind_the_copy() {
    let (mut cache, alloc, host, backend) = fenced_write_back_cache(4, 128, 16);
    let host_free = host.available_size();
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    backend.clear_log();
    // Held copies never complete: a host wait would trip the fake's assert.
    hold(&backend);
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 16);
    assert_eq!(alloc.in_use(), 0, "the device slots are free at once");
    assert_eq!(host.available_size(), host_free - 16);
    assert_eq!(cache.pending_write_throughs(), 0);
    assert_eq!(cache.counters().write_back_backups, 1);
    assert_eq!(cache.counters().write_back_fences, 1);
    assert_eq!(cache.counters().write_back_waits, 0);
    assert_eq!(cache.fenced_write_backs_in_flight(), 1);
    let log = backend.log();
    let copy = log_pos(&log, "d2h ");
    let finish = last_record_on(&log, "d2h", log.len());
    let fence = log_pos(&log, &format!("wait fwd {finish}"));
    assert!(copy < fence, "{log:?}");
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    // Per-step polling never blocks on the copy; it retires once complete.
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 1);
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn a_load_of_an_in_flight_write_back_waits_behind_its_copy() {
    let (mut cache, alloc, _host, backend) = fenced_write_back_cache(4, 128, 16);
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    backend.clear_log();
    hold(&backend);
    cache.evict_for_alloc(128).unwrap();
    // The host copy is hit again while its D2H is still running.
    let r = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    let log = backend.log();
    let copy_done = last_record_on(&log, "d2h", log_pos(&log, "wait fwd "));
    let fwd_fence = log_pos(&log, &format!("wait fwd {copy_done}"));
    let load = log_pos(&log, "h2d ");
    let load_fence = log[..load].iter().rposition(|l| l.starts_with("wait h2d ")).expect("loads are fenced");
    let marker = log[load_fence].trim_start_matches("wait h2d ").to_string();
    let marker_record = log_pos(&log, &format!("record {marker} fwd"));
    assert!(fwd_fence < marker_record && marker_record < load_fence, "{log:?}");
    backend.release_all();
    cache.check_events().unwrap();
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn a_host_page_freed_under_an_in_flight_copy_is_rewritten_in_stream_order() {
    // Host room for one node: the second victim's copy reuses the host slots
    // of the first, whose copy is still running.
    let (mut cache, alloc, host, backend) = fenced_write_back_cache(4, 128, 4);
    let a = toks(0..17);
    let b = toks(100..117);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    backend.clear_log();
    hold(&backend);
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 32);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(host.available_size(), 0);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_eq!(cache.counters().write_back_fences, 2);
    assert_eq!(cache.counters().write_back_waits, 0);
    assert_eq!(cache.fenced_write_backs_in_flight(), 2);
    let log = backend.log();
    let copies: Vec<&String> = log.iter().filter(|l| l.starts_with("d2h ")).collect();
    assert_eq!(copies.len(), 2);
    let host_of = |l: &str| l.split(" host=").nth(1).unwrap().split(" dev=").next().unwrap().to_string();
    assert_eq!(host_of(copies[0]), host_of(copies[1]), "the same host slots, both on the one D2H stream");
    assert_eq!(cache.peek_prefix(&a, Namespace::default()).unwrap(), PrefixPeek::default());
    assert_eq!(cache.peek_prefix(&b, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn flushing_backups_with_write_backs_in_flight_does_not_wait() {
    let (mut cache, alloc, _host, backend) = fenced_write_back_cache(4, 128, 16);
    let a = toks(0..17);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    hold(&backend);
    cache.evict_for_alloc(128).unwrap();
    cache.flush_pending_backups().unwrap();
    cache.check_events().unwrap();
    // A second eviction fences behind the first copy's stream order too.
    let b = toks(100..117);
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    cache.evict_for_alloc(128).unwrap();
    assert_eq!(cache.counters().write_back_fences, 2);
    assert_eq!(cache.fenced_write_backs_in_flight(), 2);
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 2);
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_eq!(cache.counters().write_back_waits, 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn a_request_cancelled_during_a_fenced_copy_leaves_the_tree_settled() {
    let (mut cache, alloc, _host, backend) = fenced_write_back_cache(4, 128, 16);
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    hold(&backend);
    cache.evict_for_alloc(128).unwrap();
    let mut r = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!(r.hit.host_len, 16);
    cache.start_loading().unwrap();
    // Abort before the forward: release the lock, free what the tree does not own.
    cache.release(r.state.lock.take().unwrap()).unwrap();
    let n = r.slots.numel();
    alloc.free(&r.slots.narrow(0, 16, (n - 16) as i64));
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_eq!(cache.pending_load_backs(), 0);
    assert_settled(&cache, &alloc);
    // The loaded copy is a device hit now and evicts without a second copy.
    assert_eq!(cache.peek_prefix(&prompt, Namespace::default()).unwrap(), PrefixPeek { device_len: 16, host_len: 0 });
    cache.evict_for_alloc(128).unwrap();
    assert_eq!(cache.counters().write_back_backups, 1);
    assert_settled(&cache, &alloc);
}

fn deferred_write_back_cache(
    page_size: usize,
    capacity: usize,
    host_pages: usize,
) -> WriteThrough<Vec<i64>> {
    let (mut cache, alloc, host, backend) = write_back_cache(page_size, capacity, host_pages);
    cache.set_write_back_deferred(true).unwrap();
    (cache, alloc, host, backend)
}

#[test]
fn write_back_deferral_takes_the_write_back_policy_only() {
    let (mut cache, _alloc, _host, _backend) = write_through_cache_keyed::<Vec<i64>>(4, 128, 16);
    assert!(matches!(cache.set_write_back_deferred(true), Err(CacheError::Unsupported(_))));
    assert!(!cache.await_write_backs());
}

#[test]
fn a_deferred_write_back_fences_the_forward_only_when_awaited() {
    let (mut cache, alloc, host, backend) = deferred_write_back_cache(4, 128, 16);
    let host_free = host.available_size();
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    backend.clear_log();
    hold(&backend);
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 16);
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(host.available_size(), host_free - 16);
    assert_eq!(cache.pending_write_throughs(), 0);
    assert_eq!((cache.counters().write_back_fences, cache.counters().write_back_waits), (1, 0));
    assert_eq!(cache.deferred_write_backs_in_flight(), 1);
    assert!(!backend.log().iter().any(|l| l.starts_with("wait fwd ")), "{:?}", backend.log());
    // Decode steps run while the copy does; polling never blocks on it.
    cache.check_events().unwrap();
    assert_eq!(cache.deferred_write_backs_in_flight(), 1);
    // Before a step that writes freed slots, the forward orders behind it.
    assert!(cache.await_write_backs());
    let log = backend.log();
    let copy_done = last_record_on(&log, "d2h", log.len());
    assert!(log.last().unwrap() == &format!("wait fwd {copy_done}"), "{log:?}");
    assert_eq!(cache.deferred_write_backs_in_flight(), 0);
    assert_eq!(cache.fenced_write_backs_in_flight(), 1);
    assert!(!cache.await_write_backs(), "nothing left to fence");
    assert_eq!(cache.counters().write_back_awaits, 1);
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_settled(&cache, &alloc);
}

#[test]
fn a_deferred_copy_that_completed_needs_no_fence() {
    let (mut cache, alloc, _host, backend) = deferred_write_back_cache(4, 128, 16);
    serve(&mut cache, &alloc, &toks(0..17), &[], Namespace::default());
    hold(&backend);
    cache.evict_for_alloc(128).unwrap();
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    backend.clear_log();
    assert!(!cache.await_write_backs());
    assert!(backend.log().is_empty());
    assert_eq!(cache.counters().write_back_awaits, 0);
}

#[test]
fn a_load_of_a_deferred_write_back_waits_for_the_copy_on_its_stream() {
    let (mut cache, alloc, _host, backend) = deferred_write_back_cache(4, 128, 16);
    let prompt = toks(0..17);
    serve(&mut cache, &alloc, &prompt, &[], Namespace::default());
    backend.clear_log();
    hold(&backend);
    cache.evict_for_alloc(128).unwrap();
    // Hit again before any await: the load itself orders behind the copy.
    let r = admit(&mut cache, &alloc, &prompt, &toks(70..72), Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 16));
    cache.start_loading().unwrap();
    let log = backend.log();
    let load = log_pos(&log, "h2d ");
    let copy_done = last_record_on(&log, "d2h", load);
    let load_wait = log_pos(&log, &format!("wait h2d {copy_done}"));
    assert!(load_wait < load, "{log:?}");
    assert!(!log.iter().any(|l| l.starts_with("wait fwd ")), "{log:?}");
    assert!(cache.await_write_backs());
    backend.release_all();
    cache.check_events().unwrap();
    finish(&mut cache, &alloc, r, prompt.len(), Namespace::default());
    assert_settled(&cache, &alloc);
}

#[test]
fn deferred_copies_reuse_host_slots_in_stream_order_and_survive_a_cancel() {
    let (mut cache, alloc, host, backend) = deferred_write_back_cache(4, 128, 4);
    let a = toks(0..17);
    let b = toks(100..117);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    serve(&mut cache, &alloc, &b, &[], Namespace::default());
    backend.clear_log();
    hold(&backend);
    assert_eq!(cache.evict_for_alloc(128).unwrap(), 32);
    assert_eq!(host.available_size(), 0);
    assert_eq!(cache.counters().write_back_dropped_tokens, 0);
    assert_eq!(cache.deferred_write_backs_in_flight(), 2);
    let log = backend.log();
    let copies: Vec<&String> = log.iter().filter(|l| l.starts_with("d2h ")).collect();
    let host_of = |l: &str| l.split(" host=").nth(1).unwrap().split(" dev=").next().unwrap().to_string();
    assert_eq!(host_of(copies[0]), host_of(copies[1]));
    cache.flush_pending_backups().unwrap();
    cache.check_events().unwrap();
    // A request hits `b` on host and is cancelled before its forward.
    let mut r = admit(&mut cache, &alloc, &b, &toks(70..72), Namespace::default());
    assert_eq!(r.hit.host_len, 16);
    cache.start_loading().unwrap();
    cache.release(r.state.lock.take().unwrap()).unwrap();
    let n = r.slots.numel();
    alloc.free(&r.slots.narrow(0, 16, (n - 16) as i64));
    backend.release_all();
    cache.check_events().unwrap();
    assert_eq!(cache.fenced_write_backs_in_flight(), 0);
    assert_eq!(cache.pending_load_backs(), 0);
    assert!(!cache.await_write_backs());
    assert_settled(&cache, &alloc);
}

#[test]
fn write_back_splits_a_host_node_on_a_shorter_hit() {
    let (mut cache, alloc, host, _backend) = write_back_cache(4, 128, 16);
    let host_free = host.available_size();
    let a = toks(0..17);
    serve(&mut cache, &alloc, &a, &[], Namespace::default());
    cache.evict_for_alloc(128).unwrap();
    // Shares the first three pages with `a`.
    let mut b = toks(0..12);
    b.extend(toks(500..505));
    let r = admit(&mut cache, &alloc, &b, &[], Namespace::default());
    assert_eq!((r.hit.device_len, r.hit.host_len), (0, 12));
    cache.start_loading().unwrap();
    cache.check_events().unwrap();
    finish(&mut cache, &alloc, r, b.len(), Namespace::default());
    assert_settled(&cache, &alloc);
    // Everything to host: `b`'s own pages are written, the shared ones are not.
    cache.evict_for_alloc(128).unwrap();
    assert_eq!(alloc.in_use(), 0);
    assert_eq!(cache.counters().backup_tokens, 16 + 4);
    assert_eq!(host.available_size(), host_free - 20);
    assert_eq!(cache.peek_prefix(&a, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(cache.peek_prefix(&b, Namespace::default()).unwrap(), PrefixPeek { device_len: 0, host_len: 16 });
    assert_eq!(cache.held_locks(), 0);
    cache.sanity_check().unwrap();
}
