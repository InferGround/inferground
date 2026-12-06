//! The host tier (L2) of the Pro cache: tree configuration and host pools.
//!
//! [`cache_config`] turns [`ProCacheSpec`] into the tree configuration
//! (page 256, Full + Swa{128}, the five or six sidecars). [`host_pools`]
//! builds the host pool group the controller copies through: the Full
//! anchor (`PoolName::Kv`) and the SWA primary own host slots, sized by
//! [`ProCacheSpec::host_pages`] (the upstream DeepSeek-V4 page ratio, with
//! Pro's floor of one SWA page per 32 full pages); every sidecar
//! rides its anchor's indices (Full: C4 KV, C4 indexer, C128; SWA: the two
//! compressor-state pools and NextN SWA). The SWA pool's device hooks
//! allocate and free SWA pages of [`ProKvAllocator`], so a load-back gets
//! Full-only slots for the anchor and SWA pages through the SWA pool, then
//! maps them (upstream `full_attn_allocator` + `swa_attn_allocator`).
//!
//! The device side of the copies (an `L2Backend` over kvio `transfer_items`,
//! one page per item) lives in the worker; the tests here drive the real
//! controller with an in-memory backend.

use std::sync::Arc;

use inferground_cache::cache::CacheConfig;
use inferground_cache::hicache::{DevicePoolHooks, HostPoolEntry, HostPoolGeometry, HostPoolGroup, HostSlotAllocator, WritePolicy};
use inferground_cache::{ModelCacheSpec, PoolName, PoolRole};

use crate::pro_host_tier::cache_spec::{ProCacheSpec, PAGE_TOKENS};
use crate::pro_host_tier::kv_alloc::ProKvAllocator;

/// The tree configuration of one Pro rank.
pub fn cache_config(spec: &ProCacheSpec, write_policy: Option<WritePolicy>) -> CacheConfig {
    CacheConfig {
        page_size: spec.page_tokens() as usize,
        components: spec.tree_components(),
        sidecars: spec.sidecars(),
        eviction_policy: "lru".into(),
        write_policy,
    }
}

/// File labels of every side pool for the disk tier
/// (`PrefixCache::with_storage`): the SWA primary and every sidecar, by
/// their `PoolDecl::label`. The Full anchor's file carries no label.
pub fn storage_labels(spec: &ProCacheSpec) -> Vec<(PoolName, String)> {
    spec.pools()
        .into_iter()
        .filter(|d| d.name != PoolName::Kv)
        .map(|d| (d.name, d.label.to_string()))
        .collect()
}

pub struct ProHostPools {
    pub group: HostPoolGroup,
    /// Host slots of the Full anchor and of the SWA primary.
    pub full: Arc<HostSlotAllocator>,
    pub swa: Arc<HostSlotAllocator>,
}

/// Bytes per token slot across a pool's host layers (byte accounting only;
/// the copies move whole pages).
fn bytes_per_token(bytes_per_page: u64) -> usize {
    bytes_per_page.div_ceil(PAGE_TOKENS as u64) as usize
}

/// The SWA host pool's device hooks over [`ProKvAllocator`] (a load-back
/// takes SWA pages from it and maps them; freeing returns them).
pub fn kv_allocator_swa_hooks(alloc: &Arc<ProKvAllocator>) -> DevicePoolHooks {
    let (a, f) = (Arc::clone(alloc), Arc::clone(alloc));
    DevicePoolHooks {
        alloc: Box::new(move |n| a.alloc_swa_tokens(n)),
        free: Box::new(move |t| f.free_swa_slots(t)),
        evict: None,
    }
}

/// Host pools for `host_bytes` of host memory (one rank's share of
/// `--kv-host-cache-size`), given the device Full and SWA page counts.
/// `swa_hooks` give a load-back its device SWA pages: the front end's model
/// allocator ([`kv_allocator_swa_hooks`]) or the worker's tree allocator.
pub fn host_pools(spec: &ProCacheSpec, swa_hooks: DevicePoolHooks, host_bytes: u64, device_full_pages: u64, device_swa_pages: u64) -> ProHostPools {
    let pages = spec.host_pages(host_bytes, device_full_pages, device_swa_pages);
    let pages_of = |name: PoolName| match name {
        PoolName::Swa => pages.swa as usize,
        _ => pages.full as usize,
    };
    let decls = spec.pools();
    let page_bytes = |name: PoolName| decls.iter().find(|d| d.name == name).map_or(0, |d| d.layout.bytes_per_page());
    let geometry = |name: PoolName| {
        HostPoolGeometry::from_pages(pages_of(name).max(1), PAGE_TOKENS as usize, bytes_per_token(page_bytes(name)))
    };
    let full = Arc::new(HostSlotAllocator::new(geometry(PoolName::Kv)));
    let swa = Arc::new(HostSlotAllocator::new(geometry(PoolName::Swa)));
    let entry = |name: PoolName, allocator: Option<Arc<HostSlotAllocator>>, device: Option<DevicePoolHooks>| HostPoolEntry {
        name,
        allocator,
        size_per_token: bytes_per_token(page_bytes(name)),
        layer_mapper: None,
        host_evict: None,
        device,
        packed_draft_depths: 0,
    };
    let mut others = vec![entry(PoolName::Swa, Some(Arc::clone(&swa)), Some(swa_hooks))];
    for d in &decls {
        if let PoolRole::Sidecar(_) = d.role {
            others.push(entry(d.name, None, None));
        }
    }
    ProHostPools { group: HostPoolGroup::new(entry(PoolName::Kv, Some(Arc::clone(&full)), None), others), full, swa }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_host_tier::cache_spec::{LayerRoles, PAGE_TOKENS};
    use inferground_cache::cache::{LocalOnly, PrefetchStatus, PrefixCache, RequestCacheState, StorageConfig};
    use inferground_cache::storage::{EvictionConfig, FileBackend, FileStorageConfig, HostPageIo};
    use inferground_cache::hicache::{BackendError, DeviceKvAllocator, HiCacheController, L2Backend, L2Transfer, SwaKvOps};
    use inferground_cache::page_key::Namespace;
    use inferground_cache::radix::tensor::Tensor;
    use inferground_cache::{Anchor, PrefixHit};
    use std::collections::HashMap;
    use std::sync::Mutex;

    const PAGE: usize = PAGE_TOKENS as usize;

    fn spec() -> ProCacheSpec {
        let mut ratios = vec![128, 128];
        for layer in 2..61 {
            ratios.push(if layer % 2 == 0 { 4 } else { 128 });
        }
        ratios.push(0);
        ProCacheSpec::new(LayerRoles::from_ratios(&ratios, 61).unwrap(), false)
    }

    /// Device and host memory as one value per (pool, slot): what a page
    /// copy moves, at slot resolution. Copies complete synchronously.
    #[derive(Default)]
    struct MemBackend {
        device: Mutex<HashMap<(PoolName, u32), u64>>,
        host: Mutex<HashMap<(PoolName, u32), u64>>,
        copies: Mutex<Vec<(bool, PoolName, usize)>>,
    }

    impl L2Backend for MemBackend {
        type Stream = ();
        type Event = ();
        fn new_stream(&self) {}
        fn new_event(&self, _enable_timing: bool) {}
        fn record(&self, _e: &(), _s: Option<&()>) {}
        fn wait_event(&self, _s: Option<&()>, _e: &()) {}
        fn query(&self, _e: &()) -> bool {
            true
        }
        fn synchronize(&self, _s: &()) {}
        fn synchronize_event(&self, _e: &()) {}
        fn backup_from_device_all_layer(&self, _s: &(), t: &L2Transfer) -> Result<(), BackendError> {
            let device = self.device.lock().unwrap();
            let mut host = self.host.lock().unwrap();
            // Pro's Full anchor holds no bytes (its KV lives in the sidecars).
            if t.pool != PoolName::Kv {
                for (d, h) in t.device_indices.iter().zip(t.host_indices.iter()) {
                    let v = *device.get(&(t.pool, d)).unwrap_or_else(|| panic!("backup of unwritten {:?} slot {d}", t.pool));
                    host.insert((t.pool, h), v);
                }
            }
            self.copies.lock().unwrap().push((true, t.pool, t.device_indices.numel()));
            Ok(())
        }
        fn load_to_device_per_layer(&self, _s: &(), t: &L2Transfer, layer: u32) -> Result<(), BackendError> {
            if layer != 0 {
                return Ok(());
            }
            let host = self.host.lock().unwrap();
            let mut device = self.device.lock().unwrap();
            if t.pool != PoolName::Kv {
                for (d, h) in t.device_indices.iter().zip(t.host_indices.iter()) {
                    let v = *host.get(&(t.pool, h)).unwrap_or_else(|| panic!("load of unbacked {:?} host slot {h}", t.pool));
                    device.insert((t.pool, d), v);
                }
            }
            self.copies.lock().unwrap().push((false, t.pool, t.device_indices.numel()));
            Ok(())
        }
        fn host_layer_num(&self, _pool: PoolName) -> u32 {
            1
        }
    }

    type Cache = PrefixCache<Vec<i64>, MemBackend, ProKvAllocator>;

    struct Tier {
        cache: Cache,
        alloc: Arc<ProKvAllocator>,
        backend: Arc<MemBackend>,
        pools: Vec<(PoolName, Anchor)>,
    }

    fn tier(device_pages: u32, host_bytes: u64) -> Tier {
        tier_with(device_pages, host_bytes, None)
    }

    /// Host-tier bytes as the disk tier sees them: one page is `PAGE` slots
    /// of 8 bytes from the in-memory backend's host side (Pro's Full anchor: 0
    /// bytes, so its files are empty).
    struct MemHostIo(Arc<MemBackend>);

    impl HostPageIo for MemHostIo {
        fn page_bytes(&self, pool: PoolName) -> usize {
            if pool == PoolName::Kv { 0 } else { PAGE * 8 }
        }
        fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
            let host = self.0.host.lock().unwrap();
            for (i, chunk) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let v = host.get(&(pool, slot + i as u32)).unwrap_or_else(|| panic!("storage read of empty {pool:?} host slot {}", slot + i as u32));
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
            let mut host = self.0.host.lock().unwrap();
            for (i, chunk) in src.as_chunks::<8>().0.iter().enumerate() {
                host.insert((pool, slot + i as u32), u64::from_le_bytes(*chunk));
            }
        }
    }

    fn scratch_dir(name: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target/dsv4pro-serve-l3-test")
            .join(format!("{name}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn tier_with(device_pages: u32, host_bytes: u64, disk: Option<&std::path::Path>) -> Tier {
        let spec = spec();
        let alloc = Arc::new(ProKvAllocator::new(device_pages, device_pages));
        let backend = Arc::new(MemBackend::default());
        let host = host_pools(&spec, kv_allocator_swa_hooks(&alloc), host_bytes, device_pages as u64, device_pages as u64);
        let controller = HiCacheController::new(Arc::clone(&backend), Arc::clone(&alloc), host.group, PAGE, 1, WritePolicy::WriteThrough, false);
        let mut cache = PrefixCache::new(cache_config(&spec, Some(WritePolicy::WriteThrough)), Arc::clone(&alloc), Some(controller), LocalOnly)
            .expect("Pro host-tier config");
        if let Some(dir) = disk {
            let files = FileBackend::open(FileStorageConfig {
                dir: dir.to_path_buf(),
                format_tag: spec.storage_format_tag().to_string(),
                eviction: EvictionConfig::default(),
            })
            .expect("file backend");
            cache = cache
                .with_storage(Arc::new(files), Arc::new(MemHostIo(Arc::clone(&backend))), StorageConfig::default(), &storage_labels(&spec))
                .expect("Pro disk-tier config");
        }
        // Pools that hold bytes (Pro's Full anchor holds none).
        let mut pools = vec![(PoolName::Swa, Anchor::Swa)];
        pools.extend(spec.sidecars().into_iter().map(|(n, s)| (n, s.anchor)));
        Tier { cache, alloc, backend, pools }
    }

    /// The value a forward pass leaves in `pool` for the token at `pos` of
    /// `tokens`: a function of the prefix, so equal prefixes give equal bytes.
    fn value(pool: PoolName, tokens: &[u32], pos: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{pool:?}").hash(&mut h);
        tokens[..=pos].hash(&mut h);
        h.finish()
    }

    struct Running {
        hit: PrefixHit,
        tokens: Vec<u32>,
        slots: Tensor,
        state: RequestCacheState,
    }

    fn device_slot(t: &Tier, anchor: Anchor, full_slot: u32) -> u32 {
        match anchor {
            Anchor::Full => full_slot,
            Anchor::Swa => SwaKvOps::translate_full_to_swa(&*t.alloc, &Tensor::from_slice(&[full_slot as i64])).to_vec()[0],
        }
    }

    /// Admit, load a host hit back, then "compute" the rest of the tokens
    /// into every pool.
    fn admit(t: &mut Tier, prompt: &[u32], output: &[u32]) -> Running {
        let m = t.cache.match_prefix(prompt, Namespace::default()).unwrap();
        let cached = (m.hit.device_len + m.hit.host_len) as usize;
        assert_eq!(m.device_indices.numel(), cached);
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(output);
        let fresh = DeviceKvAllocator::<MemBackend>::alloc(&*t.alloc, (tokens.len() - cached).div_ceil(PAGE) * PAGE).expect("device pages");
        let slots = Tensor::cat(&[&m.device_indices, &fresh], 0);
        let (hit, state) = (m.hit, m.cache_state());
        if hit.host_len > 0 {
            t.cache.start_loading().unwrap();
            t.cache.check_events().unwrap();
            assert_eq!(t.cache.pending_load_backs(), 0);
        }
        let all = slots.to_vec();
        let pools = t.pools.clone();
        for (pos, &full_slot) in all.iter().enumerate().take(tokens.len()).skip(cached) {
            for &(pool, anchor) in &pools {
                let slot = device_slot(t, anchor, full_slot);
                t.backend.device.lock().unwrap().insert((pool, slot), value(pool, &tokens, pos));
            }
        }
        Running { hit, tokens, slots, state }
    }

    fn finish(t: &mut Tier, mut r: Running, prompt_len: usize) -> PrefixHit {
        let done = t.cache.cache_finished(&r.tokens, &r.slots, prompt_len, Namespace::default(), &mut r.state).unwrap();
        let n = r.slots.numel();
        if done.free_from < n {
            DeviceKvAllocator::<MemBackend>::free(&*t.alloc, &r.slots.narrow(0, done.free_from as i64, (n - done.free_from) as i64));
        }
        t.cache.check_events().unwrap();
        r.hit
    }

    /// Every pool's content at the hit positions equals what a fresh forward
    /// pass over the same prefix would have written (SWA-anchored pools only
    /// under the trailing window pages, which is all a hit needs there).
    fn assert_equivalent(t: &Tier, r: &Running) {
        let all = r.slots.to_vec();
        let hit = (r.hit.device_len + r.hit.host_len) as usize;
        let window_start = hit.saturating_sub(crate::pro_host_tier::cache_spec::SWA_WINDOW as usize) / PAGE * PAGE;
        for &(pool, anchor) in &t.pools {
            for (pos, &full_slot) in all.iter().enumerate().take(hit) {
                if anchor == Anchor::Swa && pos < window_start {
                    continue;
                }
                let slot = device_slot(t, anchor, full_slot);
                let got = t.backend.device.lock().unwrap().get(&(pool, slot)).copied();
                assert_eq!(got, Some(value(pool, &r.tokens, pos)), "{pool:?} at position {pos} (hit {hit})");
            }
        }
    }

    #[test]
    fn host_hit_loads_every_pool_back_equal_to_a_recompute() {
        let mut t = tier(64, 64 << 30);
        for len in [513usize, 1024, 2049] {
            let prompt: Vec<u32> = (0..len as u32).map(|i| i * 7 + len as u32).collect();
            let r = admit(&mut t, &prompt, &[]);
            assert_eq!((r.hit.device_len, r.hit.host_len), (0, 0));
            finish(&mut t, r, prompt.len());
            // Write-through backed every pool up; drop the device copies.
            t.cache.evict_for_alloc_components(64 * PAGE, 64 * PAGE).unwrap();
            assert_eq!(t.alloc.full_available_tokens(), 64 * PAGE, "device fully evicted");
            let r = admit(&mut t, &prompt, &[]);
            let want = (len - 1) / PAGE * PAGE;
            assert_eq!((r.hit.device_len as usize, r.hit.host_len as usize), (0, want), "len {len}");
            assert_equivalent(&t, &r);
            finish(&mut t, r, prompt.len());
            // Now resident on device again: a device hit with the same bytes.
            let r = admit(&mut t, &prompt, &[]);
            assert_eq!(r.hit.device_len as usize, want);
            assert_equivalent(&t, &r);
            finish(&mut t, r, prompt.len());
            t.cache.sanity_check().unwrap();
        }
        let loaded: Vec<PoolName> = t.backend.copies.lock().unwrap().iter().filter(|c| !c.0).map(|c| c.1).collect();
        for (pool, _) in t.pools.iter().chain(std::iter::once(&(PoolName::Kv, Anchor::Full))) {
            assert!(loaded.contains(pool), "{pool:?} was never loaded back");
        }
    }

    fn wait_backups(t: &mut Tier) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            t.cache.check_events().unwrap();
            if t.cache.pending_write_throughs() == 0 && t.cache.pending_storage_backups() == 0 {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "storage backups did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn disk_hit_restores_every_pool_equal_to_a_recompute() {
        let dir = scratch_dir("disk");
        let mut t = tier_with(64, 64 << 30, Some(&dir));
        for len in [513usize, 2049] {
            let prompt: Vec<u32> = (0..len as u32).map(|i| i * 13 + 2 * len as u32).collect();
            let r = admit(&mut t, &prompt, &[]);
            finish(&mut t, r, prompt.len());
            wait_backups(&mut t);
            // Empty the device and the host tier, and forget every byte that was
            // there: whatever comes back now comes from the files.
            t.cache.evict_for_alloc_components(64 * PAGE, 64 * PAGE).unwrap();
            t.cache.evict_host(1 << 40).unwrap();
            t.backend.host.lock().unwrap().clear();
            t.backend.device.lock().unwrap().clear();
            let want = (len - 1) / PAGE * PAGE;
            let id = t.cache.prefetch(&prompt, Namespace::default()).unwrap().expect("tokens to fetch");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let loaded = loop {
                if let PrefetchStatus::Done { loaded_tokens } = t.cache.poll_prefetch(id).unwrap() {
                    break loaded_tokens;
                }
                assert!(std::time::Instant::now() < deadline, "prefetch did not finish");
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            assert_eq!(loaded, want, "len {len}: prefetched tokens");
            // Now an ordinary host hit, loaded back to the device.
            let r = admit(&mut t, &prompt, &[]);
            assert_eq!((r.hit.device_len as usize, r.hit.host_len as usize), (0, want), "len {len}");
            assert_equivalent(&t, &r);
            finish(&mut t, r, prompt.len());
            wait_backups(&mut t);
            t.cache.sanity_check().unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn storage_labels_name_every_side_pool() {
        let labels = storage_labels(&spec());
        let names: Vec<&str> = labels.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(names, ["swa", "c4", "c4_indexer", "c128", "c4_state", "c4_indexer_state"]);
        assert!(labels.iter().all(|(n, _)| *n != PoolName::Kv));
    }

    #[test]
    fn host_pages_follow_the_upstream_ratio_and_sidecars_ride_their_anchor() {
        let spec = spec();
        let alloc = Arc::new(ProKvAllocator::new(1024, 1024));
        let pools = host_pools(&spec, kv_allocator_swa_hooks(&alloc), 64 << 30, 1024, 1024);
        let pages = spec.host_pages(64 << 30, 1024, 1024);
        assert_eq!(pools.full.available_size(), pages.full as usize * PAGE);
        assert_eq!(pools.swa.available_size(), pages.swa as usize * PAGE);
        for (name, s) in spec.sidecars() {
            let e = pools.group.entry(name).expect("every sidecar has an entry");
            assert!(e.allocator.is_none() && e.device.is_none(), "{name:?} rides {:?}", s.anchor);
        }
        assert!(pools.group.entry(PoolName::Swa).unwrap().device.is_some());
    }
}
