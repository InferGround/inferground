//! The cache tree's device allocator for Pro (form B: one tree per DP rank,
//! inside its worker).
//!
//! [`ProKvAllocator`] puts inferground-cache's `DeviceKvAllocator` and
//! `SwaKvOps` over [`ProSwaPages`], the page-granular port of SGLang's
//! `SWATokenToKVPoolAllocator`: Full pages (the shared pool the C4 / C128 /
//! state sidecars follow) and SWA pages, both 256 tokens, joined by a
//! full -> swa page map. Every tensor the tree passes holds token slots in
//! whole pages; a token slot is `page * 256 + offset`.
//!
//! `set_transfer_done_event` records nothing, as upstream's paged allocator
//! (`allocator/base.py`): a page in a host transfer is still owned by a tree
//! node until the transfer's finish event is observed, so allocation can
//! never hand it out. Only upstream's compacting sub-pool, which moves pages,
//! has to wait on those events; Pro does not compact.
//!
//! `SwaKvOps::free_swa` takes **Full** slots, as upstream's
//! `SWATokenToKVPoolAllocator.free_swa` (`allocator/swa.py`: "release the SWA
//! peers of an arbitrary slot set and clear their mapping") and as the tree
//! calls it (inferground-cache `radix/components/swa.rs`, eviction passes the
//! node's Full value). SWA slots themselves are freed by
//! [`ProKvAllocator::free_swa_slots`], the SWA host pool's device hook.
//!
//! Ownership errors (a double free, a foreign page, an unmapped Full slot)
//! are bugs in the caller and panic, as in the cache's own fakes and as
//! upstream raises.

use std::sync::Mutex;

use inferground_cache::hicache::{DeviceKvAllocator, L2Backend, SwaKvOps, TransferDirection};
use inferground_cache::radix::tensor::{Device, Kind, Tensor};

use crate::pro_host_tier::cache_spec::{ProSwaPages, PAGE_TOKENS};

pub struct ProKvAllocator {
    pages: Mutex<ProSwaPages>,
}

fn slots_of(pages: &[u32]) -> Tensor {
    let v: Vec<u32> = pages.iter().flat_map(|&p| (0..PAGE_TOKENS).map(move |t| p * PAGE_TOKENS + t)).collect();
    Tensor::from_indices(v, (Kind::Int64, Device::Cpu))
}

fn whole_pages(n: usize) -> usize {
    assert_eq!(n % PAGE_TOKENS as usize, 0, "allocation of {n} tokens is not a whole number of 256-token pages");
    n / PAGE_TOKENS as usize
}

impl ProKvAllocator {
    pub fn new(full_pages: u32, swa_pages: u32) -> Self {
        Self { pages: Mutex::new(ProSwaPages::new(full_pages, swa_pages)) }
    }

    fn with<R>(&self, f: impl FnOnce(&mut ProSwaPages) -> R) -> R {
        f(&mut self.pages.lock().expect("allocator lock"))
    }

    /// SWA pages a running request owns for a fresh allocation; the
    /// composite [`DeviceKvAllocator::alloc`] already maps them.
    pub fn full_available_tokens(&self) -> usize {
        self.with(|p| p.full_available_tokens())
    }

    pub fn swa_available_tokens(&self) -> usize {
        self.with(|p| p.swa_available_tokens())
    }

    /// Free SWA slots themselves (the SWA host pool's device hook, for SWA
    /// pages a load-back allocated and has not mapped yet).
    pub fn free_swa_slots(&self, swa: &Tensor) {
        let s = swa.to_vec();
        self.with(|p| p.free_swa(&s)).unwrap_or_else(|e| panic!("free_swa_slots: {e:?}"));
    }

    /// SWA pages alone, as token slots: the SWA host pool's device hook
    /// (load-back destinations of the SWA side, mapped after the copy).
    pub fn alloc_swa_tokens(&self, n: usize) -> Option<Tensor> {
        let pages = whole_pages(n);
        self.with(|p| p.alloc_swa(pages)).map(|swa| slots_of(&swa))
    }
}

impl<B: L2Backend> DeviceKvAllocator<B> for ProKvAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let pages = whole_pages(n);
        self.with(|p| p.alloc(pages)).map(|(full, _swa)| slots_of(&full))
    }

    fn free(&self, indices: &Tensor) {
        let slots = indices.to_vec();
        self.with(|p| p.free_with_full(&slots)).unwrap_or_else(|e| panic!("free: {e:?}"));
    }

    fn available_size(&self) -> usize {
        self.full_available_tokens()
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &B::Event) {}

    fn swa_ops(&self) -> Option<&dyn SwaKvOps> {
        Some(self)
    }
}

impl SwaKvOps for ProKvAllocator {
    fn swa_available_size(&self) -> usize {
        self.swa_available_tokens()
    }

    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor {
        let slots = full.to_vec();
        let swa = self.with(|p| p.translate(&slots)).unwrap_or_else(|e| panic!("translate: {e:?}"));
        Tensor::from_indices(swa, (Kind::Int64, Device::Cpu))
    }

    fn set_full_to_swa_mapping(&self, full: &Tensor, swa: &Tensor) {
        let (f, s) = (full.to_vec(), swa.to_vec());
        self.with(|p| p.set_mapping(&f, &s)).unwrap_or_else(|e| panic!("set mapping: {e:?}"));
    }

    fn clear_full_to_swa_mapping(&self, full: &Tensor) {
        let f = full.to_vec();
        self.with(|p| p.clear_mapping(&f)).unwrap_or_else(|e| panic!("clear mapping: {e:?}"));
    }

    /// Full slots: their SWA peers go, the mapping is cleared.
    fn free_swa(&self, full: &Tensor) {
        let f = full.to_vec();
        self.with(|p| p.free_swa_of_full(&f)).unwrap_or_else(|e| panic!("free_swa: {e:?}"));
    }

    fn alloc_full_only(&self, n: usize) -> Option<Tensor> {
        let pages = whole_pages(n);
        self.with(|p| p.alloc_full_only(pages)).map(|full| slots_of(&full))
    }

    fn free_full_only(&self, full: &Tensor) {
        let f = full.to_vec();
        self.with(|p| p.free_full_only(&f)).unwrap_or_else(|e| panic!("free_full_only: {e:?}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_host_tier::cache_spec::swa_out_of_window;
    use inferground_cache::cache::{CacheConfig, LocalOnly, PrefixCache, RequestCacheState};
    use inferground_cache::PrefixHit;
    use inferground_cache::page_key::Namespace;
    use inferground_cache::spec::TreeComponent;
    use std::sync::Arc;

    const PAGE: usize = PAGE_TOKENS as usize;
    /// DeepSeek-V4 sliding window (tokens).
    const WINDOW: u32 = 128;

    /// A backend that does nothing: these tests run the device tier only.
    struct NoBackend;

    impl L2Backend for NoBackend {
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
        fn backup_from_device_all_layer(
            &self,
            _stream: &(),
            _transfer: &inferground_cache::hicache::L2Transfer,
        ) -> Result<(), inferground_cache::hicache::BackendError> {
            unreachable!("device tier only")
        }
        fn load_to_device_per_layer(
            &self,
            _stream: &(),
            _transfer: &inferground_cache::hicache::L2Transfer,
            _layer: u32,
        ) -> Result<(), inferground_cache::hicache::BackendError> {
            unreachable!("device tier only")
        }
        fn host_layer_num(&self, _pool: inferground_cache::PoolName) -> u32 {
            0
        }
    }

    type Cache = PrefixCache<Vec<i64>, NoBackend, ProKvAllocator>;

    fn cache(full_pages: u32, swa_pages: u32) -> (Cache, Arc<ProKvAllocator>) {
        let alloc = Arc::new(ProKvAllocator::new(full_pages, swa_pages));
        let config = CacheConfig {
            page_size: PAGE,
            components: vec![TreeComponent::Full, TreeComponent::Swa { window_tokens: WINDOW, request_ring: false }],
            sidecars: vec![],
            eviction_policy: "lru".into(),
            write_policy: None,
        };
        (PrefixCache::new(config, Arc::clone(&alloc), None, LocalOnly).expect("Pro SWA config"), alloc)
    }

    fn toks(range: std::ops::Range<u32>) -> Vec<u32> {
        range.collect()
    }

    fn alloc_tokens(alloc: &ProKvAllocator, n: usize) -> Tensor {
        DeviceKvAllocator::<NoBackend>::alloc(alloc, n.div_ceil(PAGE) * PAGE).expect("pool large enough")
    }

    struct Running {
        hit: PrefixHit,
        tokens: Vec<u32>,
        slots: Tensor,
        state: RequestCacheState,
    }

    /// Admit `prompt`, allocate the rest in whole pages, as the worker does.
    fn admit(cache: &mut Cache, alloc: &ProKvAllocator, prompt: &[u32], output: &[u32]) -> Running {
        let m = cache.match_prefix(prompt, Namespace::default()).unwrap();
        let cached = m.hit.device_len as usize;
        assert_eq!(cached % PAGE, 0, "hits are page aligned");
        assert!(cached < prompt.len(), "the last prompt token is always recomputed");
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(output);
        let fresh = alloc_tokens(alloc, tokens.len() - cached);
        Running {
            hit: m.hit,
            state: m.cache_state(),
            slots: Tensor::cat(&[&m.device_indices, &fresh], 0),
            tokens,
        }
    }

    /// The running request's own out-of-window SWA release, the way the
    /// worker drives it per committed position (`swa_out_of_window`).
    fn decode_releases(alloc: &ProKvAllocator, r: &mut Running) {
        let pre_len = r.tokens.len() as u32 - 1;
        let release = swa_out_of_window(pre_len, r.state.swa_evicted_seqlen as u32, r.state.protected_len as u32);
        if !release.free.is_empty() {
            // Upstream free_swa_out_of_window_slots passes the request's Full slots.
            let full = r.slots.narrow(0, release.free.start as i64, release.free.len() as i64);
            SwaKvOps::free_swa(alloc, &full);
            r.state.swa_evicted_seqlen = release.evicted_seqlen as usize;
        }
    }

    fn finish(cache: &mut Cache, alloc: &ProKvAllocator, mut r: Running, prompt_len: usize) -> PrefixHit {
        let done = cache.cache_finished(&r.tokens, &r.slots, prompt_len, Namespace::default(), &mut r.state).unwrap();
        let n = r.slots.numel();
        assert_eq!(done.free_from % PAGE, 0, "the tree takes whole pages");
        if done.free_from < n {
            // The request's own tail (whole pages); SWA pages it released
            // while decoding are already unmapped.
            DeviceKvAllocator::<NoBackend>::free(alloc, &r.slots.narrow(0, done.free_from as i64, (n - done.free_from) as i64));
        }
        r.hit
    }

    /// Tree and allocator agree on every Full and SWA page; no lock leaked.
    fn assert_settled(cache: &Cache, alloc: &ProKvAllocator, full_pages: u32, swa_pages: u32) {
        cache.sanity_check().unwrap();
        assert_eq!(cache.held_locks(), 0);
        let (full, full_locked) = cache.device_sizes();
        let (swa, swa_locked) = cache.swa_sizes();
        assert_eq!((full_locked, swa_locked), (0, 0));
        assert_eq!(full, full_pages as usize * PAGE - alloc.full_available_tokens(), "Full pages: tree vs allocator");
        assert_eq!(swa, swa_pages as usize * PAGE - alloc.swa_available_tokens(), "SWA pages: tree vs allocator");
    }

    fn serve(cache: &mut Cache, alloc: &ProKvAllocator, prompt: &[u32], output: &[u32]) -> usize {
        let mut r = admit(cache, alloc, prompt, output);
        decode_releases(alloc, &mut r);
        let hit = r.hit.device_len as usize;
        finish(cache, alloc, r, prompt.len());
        hit
    }

    #[test]
    fn repeated_prompts_hit_whole_pages_at_256_boundaries() {
        let (full, swa) = (512, 512);
        for len in [255, 256, 257, 511, 512, 513, 1024, 8191, 8192, 8193] {
            let (mut c, a) = cache(full, swa);
            let prompt = toks(0..len);
            // Prefill only: no decode step moved the window.
            assert_eq!(serve(&mut c, &a, &prompt, &[]), 0, "len {len}: cold");
            assert_settled(&c, &a, full, swa);
            // The last prompt token is recomputed: hit = floor((len - 1) / 256) pages.
            let want = (len as usize - 1) / PAGE * PAGE;
            assert_eq!(serve(&mut c, &a, &prompt, &[]), want, "len {len}: warm");
            assert_settled(&c, &a, full, swa);
        }
    }

    #[test]
    fn a_continuation_hits_at_its_last_window_after_a_long_decode() {
        let (full, swa) = (128, 128);
        let (mut c, a) = cache(full, swa);
        let prompt = toks(0..2048);
        let output = toks(70_000..70_600);
        // Decoding 600 tokens releases the request's own early SWA pages
        // (upstream free_swa_out_of_window_slots; nothing is tree-owned yet).
        let mut r = admit(&mut c, &a, &prompt, &output);
        decode_releases(&a, &mut r);
        // pre_len 2647: threshold 2647 - max(128, 256) = 2391 -> pages below 2304 go.
        assert_eq!(r.state.swa_evicted_seqlen, 2304);
        finish(&mut c, &a, r, prompt.len());
        assert_settled(&c, &a, full, swa);
        // Next turn: prompt + output + new text. The boundary 2560 needs the window
        // [2432, 2560), page 9, which stayed resident: a hit.
        let mut turn = prompt.clone();
        turn.extend_from_slice(&output);
        turn.extend(toks(80_000..80_050));
        assert_eq!(serve(&mut c, &a, &turn, &[]), 2560);
        assert_settled(&c, &a, full, swa);
        // The same prompt again ends at 1792, whose window page was released:
        // a tombstone, so no hit, only a branch point; caching that request
        // materializes the window and the third time hits.
        let m = admit(&mut c, &a, &prompt, &[]);
        assert_eq!(m.hit.device_len, 0);
        assert_eq!(m.state.swa_branching_seqlen, Some(1792));
        finish(&mut c, &a, m, prompt.len());
        assert_eq!(serve(&mut c, &a, &prompt, &[]), 1792);
        assert_settled(&c, &a, full, swa);
    }

    #[test]
    fn eviction_returns_every_page_and_mapping() {
        let (full, swa) = (96, 96);
        let (mut c, a) = cache(full, swa);
        for i in 0..6u32 {
            serve(&mut c, &a, &toks(i * 10_000..i * 10_000 + 2_300), &toks(99_000..99_100));
        }
        assert_settled(&c, &a, full, swa);
        let (_, swa_evicted) = c.evict_for_alloc_components(0, 4 * PAGE).unwrap();
        assert!(swa_evicted >= 4 * PAGE);
        assert_settled(&c, &a, full, swa);
        c.evict_for_alloc_components(full as usize * PAGE, 0).unwrap();
        assert_eq!(a.full_available_tokens(), full as usize * PAGE);
        assert_eq!(a.swa_available_tokens(), swa as usize * PAGE);
        assert_settled(&c, &a, full, swa);
    }

    #[test]
    fn concurrent_duplicates_free_both_sides_once() {
        let (full, swa) = (64, 64);
        let (mut c, a) = cache(full, swa);
        let prompt = toks(0..1_100);
        let x = admit(&mut c, &a, &prompt, &toks(50..60));
        let y = admit(&mut c, &a, &prompt, &toks(60..70));
        finish(&mut c, &a, x, prompt.len());
        finish(&mut c, &a, y, prompt.len());
        assert_settled(&c, &a, full, swa);
        assert_eq!(serve(&mut c, &a, &prompt, &[]), 1_024);
        assert_settled(&c, &a, full, swa);
    }

    #[test]
    fn slot_spaces_that_diverge_still_balance() {
        // SWA page ids offset from Full page ids, so a Full slot passed where an
        // SWA slot is meant (or the reverse) frees the wrong page and shows up
        // as a leak or a double free. (With equal ids such a mix-up is silent.)
        let (full, swa) = (96, 99);
        let (mut c, a) = cache(full, swa);
        let held = a.alloc_swa_tokens(3 * PAGE).unwrap();
        for i in 0..6u32 {
            serve(&mut c, &a, &toks(i * 10_000..i * 10_000 + 2_300), &toks(99_000..99_100));
        }
        let check = |c: &Cache, a: &ProKvAllocator| {
            c.sanity_check().unwrap();
            let (f, _) = c.device_sizes();
            let (s, _) = c.swa_sizes();
            assert_eq!(f, full as usize * PAGE - a.full_available_tokens());
            assert_eq!(s + 3 * PAGE, swa as usize * PAGE - a.swa_available_tokens());
        };
        check(&c, &a);
        c.evict_for_alloc_components(0, 4 * PAGE).unwrap();
        check(&c, &a);
        c.evict_for_alloc_components(full as usize * PAGE, 0).unwrap();
        check(&c, &a);
        a.free_swa_slots(&held);
        assert_eq!(a.full_available_tokens(), full as usize * PAGE);
        assert_eq!(a.swa_available_tokens(), swa as usize * PAGE);
    }

    #[test]
    #[should_panic(expected = "not a whole number of 256-token pages")]
    fn allocations_are_whole_pages() {
        let a = ProKvAllocator::new(4, 4);
        let _ = DeviceKvAllocator::<NoBackend>::alloc(&a, 100);
    }
}
