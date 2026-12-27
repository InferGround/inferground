use super::*;
use crate::pro_paged_kv::{CachePool, Config as KvConfig};
use crate::pro_schedule::{Phase, RequestId, SlotId};

const EPOCH: u64 = 7;

fn pool() -> PagedKv {
    PagedKv::new(KvConfig { owner: 0, epoch: EPOCH, slots: 4, max_context: 4096, prefill_tokens_per_owner: 2048 })
        .unwrap()
        .with_prefix_cache()
        .unwrap()
}

struct World {
    pages: PagedKv,
    cache: ProPrefixCache,
    ordinal: u64,
    next_request: u64,
    generation: [u64; 4],
    totals: (usize, usize),
    /// Logical pages whose C4 state rows the next serve leaves unmarked.
    unmarked: Vec<usize>,
    /// The last serve's host-tier part of its hit, and the prefix it adopted.
    last_host: usize,
    last_adopted: Option<AdoptedPrefix>,
}

impl World {
    fn new(bigram: bool) -> Self {
        let pages = pool();
        let totals = (pages.layout(CachePool::C4).pages as usize, pages.layout(CachePool::Swa).pages as usize);
        Self::with_cache(pages, ProPrefixCache::new(bigram).unwrap(), totals)
    }

    fn with_cache(pages: PagedKv, cache: ProPrefixCache, totals: (usize, usize)) -> Self {
        let mut w = Self { pages, cache, ordinal: 0, next_request: 1, generation: [0; 4], totals, unmarked: Vec::new(), last_host: 0, last_adopted: None };
        match &mut w.cache.0 {
            Inner::Token(c) => c.settle(&mut w.pages),
            Inner::Bigram(c) => c.settle(&mut w.pages),
        }
        .unwrap();
        w
    }

    /// Serve one request on `slot`: admit (match), adopt the hit, prefill the
    /// rest of `prompt`, decode `output.len()` rows, finish into the tree.
    /// Returns the hit length.
    fn serve(&mut self, slot: usize, salt: Option<&str>, prompt: &[u32], output: &[u32]) -> usize {
        let request = RequestId { epoch: EPOCH, ordinal: self.next_request };
        self.next_request += 1;
        self.generation[slot] += 1;
        let slot_id = SlotId { owner: 0, index: slot, generation: self.generation[slot] };
        let key = request.ordinal;
        let hit = self.cache.admit(key, salt, prompt, &mut self.pages).unwrap();
        let start = (hit.device_len + hit.host_len) as usize;
        self.last_host = hit.host_len as usize;
        assert!(start.is_multiple_of(256) && start < prompt.len());
        let fresh = if let Some(prefix) = self.cache.take_adoption(key) {
            assert_eq!(prefix.length, start);
            self.pages.adopt(request, slot_id, &prefix).unwrap();
            self.last_adopted = Some(prefix);
            0
        } else {
            assert_eq!(start, 0);
            1
        };
        // As the worker's stage does before every prepared step (with the step's span, for the
        // long prefix cache's room). Chunked as the scheduler does (2048 prefill rows per owner
        // and step).
        let span = |positions: std::ops::Range<usize>| crate::pro_schedule::SequenceSpan {
            request, slot: slot_id, tokens: 0..positions.len(), positions, sample: true,
        };
        let mut fresh = fresh;
        let mut at = start;
        while at < prompt.len() {
            let end = (at + 2048).min(prompt.len());
            self.cache.ensure_room_for(&mut self.pages, fresh, &[span(at..end)]).unwrap();
            fresh = 0;
            self.ordinal += 1;
            self.pages.test_step(self.ordinal, Phase::Prefill, &[(request, slot_id, at..end)]).unwrap();
            at = end;
        }
        // The prefill's boundary snapshots make its complete pages' state rows
        // page-scoped; the worker's next stage then checkpoints the prompt.
        for logical in 0..prompt.len() / 256 {
            if !self.unmarked.contains(&logical) {
                self.pages.mark_state_rows(request, logical).unwrap();
            }
        }
        self.cache.checkpoint_ready(&mut self.pages).unwrap();
        // The last output token is sampled but never written.
        for position in prompt.len()..prompt.len() + output.len().saturating_sub(1) {
            self.cache.ensure_room_for(&mut self.pages, 0, &[span(position..position + 1)]).unwrap();
            self.ordinal += 1;
            self.pages.test_step(self.ordinal, Phase::Decode, &[(request, slot_id, position..position + 1)]).unwrap();
        }
        // The worker marks each completed page once its C4 state rows are
        // page-scoped (B32 decode, or the boundary snapshot).
        let cursor = prompt.len() + output.len().saturating_sub(1);
        for logical in prompt.len() / 256..cursor / 256 {
            if !self.unmarked.contains(&logical) {
                self.pages.mark_state_rows(request, logical).unwrap();
            }
        }
        let retired = self.pages.retire_to_tree(request, slot_id).unwrap();
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(&output[..output.len().saturating_sub(1)]);
        self.cache.finish(key, salt, &tokens, prompt.len(), retired, &mut self.pages).unwrap();
        // As the worker's next stage does: retire finished copies (a load-back
        // of prefetched pages is tracked as device/host coexisting from then on).
        self.cache.check_events(&mut self.pages).unwrap();
        self.check();
        start
    }

    /// Every Full and SWA page is free or in the tree once all requests retired (the long
    /// region's Full pages too: with the long prefix cache the tree holds some).
    fn check(&mut self) {
        assert_eq!(self.cache.held_locks(), 0);
        let free = self.pages.available();
        let long_held = self.pages.long_pages() - self.pages.long_available();
        assert_eq!(free.c4, free.c128, "C4 and C128 pages move together");
        let (full, swa) = self.tree_sizes();
        assert_eq!(full, (self.totals.0 - free.c4 + long_held) * 256, "Full pages: tree vs pool");
        assert_eq!(swa, (self.totals.1 - free.swa) * 256, "SWA pages: tree vs pool");
    }

    /// The tree's Full and SWA tokens on the device, after its own sanity check. The tree
    /// refreshes its registry of nodes on both tiers as each load-back lands, so that check holds
    /// only with none in flight.
    fn tree_sizes(&mut self) -> (usize, usize) {
        match &mut self.cache.0 {
            // A write-through insert stays locked inside the tree until its
            // backup is acknowledged: count locked and evictable alike.
            Inner::Token(c) => {
                if c.cache.pending_load_backs() == 0 {
                    c.cache.sanity_check().unwrap();
                }
                let (full, swa) = (c.cache.device_sizes(), c.cache.swa_sizes());
                (full.0 + full.1, swa.0 + swa.1)
            }
            Inner::Bigram(c) => {
                if c.cache.pending_load_backs() == 0 {
                    c.cache.sanity_check().unwrap();
                }
                let (full, swa) = (c.cache.device_sizes(), c.cache.swa_sizes());
                (full.0 + full.1, swa.0 + swa.1)
            }
        }
    }

    /// [`Self::check`] with requests in flight: the tree's pages, the ones the residents own and
    /// the free ones cover each pool exactly, and every resident Full page sits in the region its
    /// logical position needs.
    fn check_in_flight(&mut self) {
        let free = self.pages.available();
        assert_eq!(free.c4, free.c128, "C4 and C128 pages move together");
        let long_held = self.pages.long_pages() - self.pages.long_available();
        let (live_full, live_swa, misplaced) = self.pages.test_live_pages();
        assert!(misplaced.is_empty(), "resident Full pages outside their position's region: {misplaced:?}");
        let (full, swa) = self.tree_sizes();
        assert_eq!(full, (self.totals.0 - free.c4 + long_held - live_full) * 256, "Full pages: tree and requests vs pool");
        assert_eq!(swa, (self.totals.1 - free.swa - live_swa) * 256, "SWA pages: tree and requests vs pool");
    }
}

fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| seed.wrapping_mul(1_000_003).wrapping_add(i * 7919) % 100_000).collect()
}

#[test]
fn a_continuation_hits_the_last_live_window_of_the_previous_turn() {
    let mut w = World::new(false);
    let first = tokens(1, 1000);
    let reply = tokens(2, 51);
    assert_eq!(w.serve(0, None, &first, &reply), 0);
    // Turn two re-sends turn one (1,050 committed positions) plus more.
    let mut second = first.clone();
    second.extend_from_slice(&reply[..50]);
    second.extend_from_slice(&tokens(3, 200));
    // Pages 0..4 are in the tree; at retire the request kept SWA from page
    // floor256(1050 - 257) / 256 = 3, so boundary 1024 (needing 896..1023) is live.
    assert_eq!(w.serve(1, None, &second, &tokens(4, 20)), 1024);
}

#[test]
fn an_identical_prompt_hits_the_window_its_checkpoint_kept() {
    // Upstream semantics: the prompt goes into the tree after its prefill
    // (checkpoint_kv_cache), while its window before 768 is still live, so the
    // first repeat already hits it, however far the first request decoded.
    let mut w = World::new(false);
    let prompt = tokens(9, 1000);
    assert_eq!(w.serve(0, None, &prompt, &tokens(10, 400)), 0);
    assert_eq!(w.serve(1, None, &prompt, &tokens(11, 40)), 768);
    assert_eq!(w.serve(2, None, &prompt, &tokens(12, 40)), 768);
}

#[test]
fn salts_do_not_share_pages() {
    let mut w = World::new(false);
    let first = tokens(5, 600);
    let reply = tokens(6, 11);
    w.serve(0, Some("tenant-a"), &first, &reply);
    let mut second = first.clone();
    second.extend_from_slice(&reply[..10]);
    second.extend_from_slice(&tokens(7, 300));
    assert_eq!(w.serve(1, Some("tenant-b"), &second, &tokens(8, 5)), 0);
    assert_eq!(w.serve(2, None, &second, &tokens(8, 5)), 0);
    assert_eq!(w.serve(3, Some("tenant-a"), &second, &tokens(8, 5)), 512);
}

#[test]
fn bigram_keys_hit_one_page_boundary_like_token_keys() {
    let mut w = World::new(true);
    let first = tokens(21, 800);
    let reply = tokens(22, 31);
    w.serve(0, None, &first, &reply);
    let mut second = first.clone();
    second.extend_from_slice(&reply[..30]);
    second.extend_from_slice(&tokens(23, 100));
    assert_eq!(w.serve(1, None, &second, &tokens(24, 3)), 768);
}

#[test]
fn a_matched_request_released_unserved_frees_only_its_lock() {
    let mut w = World::new(false);
    let first = tokens(31, 700);
    let reply = tokens(32, 21);
    w.serve(0, None, &first, &reply);
    let mut second = first.clone();
    second.extend_from_slice(&reply[..20]);
    second.extend_from_slice(&tokens(33, 50));
    let hit = w.cache.admit(99, None, &second, &mut w.pages).unwrap();
    assert_eq!(hit.device_len, 512);
    assert_eq!(w.cache.held_locks(), 1);
    w.cache.release(99, None, &mut w.pages).unwrap();
    w.check();
}

/// Matched requests cancelled before their first prefill step (never resident here) release
/// their matches: a branch point's pin, a hit's lock. A request that never matched releases
/// nothing, and a resident one is refused (its retirement releases it).
#[test]
fn unstarted_requests_release_their_pins_and_locks() {
    let mut w = World::new(false);
    let system = tokens(41, 1500);
    let ask = |seed: u32| {
        let mut prompt = system.clone();
        prompt.extend_from_slice(&tokens(seed, 120));
        prompt
    };
    assert_eq!(w.serve(0, None, &ask(42), &tokens(43, 80)), 0);
    // The system prompt's window is a tombstone: each new question pins the branch point.
    for key in [90, 91] {
        assert_eq!(w.cache.admit(key, None, &ask(key as u32), &mut w.pages).unwrap().device_len, 0);
    }
    assert_eq!(w.pages.waiting_pins(), 2);
    for key in [90, 91] {
        w.cache.release_unstarted(key, &mut w.pages).unwrap();
    }
    assert_eq!(w.pages.waiting_pins(), 0);
    w.check();
    // Once one served past the branch, the next ones hit it and lock it.
    assert_eq!(w.serve(1, None, &ask(44), &tokens(45, 80)), 0);
    for key in [92, 93] {
        assert_eq!(w.cache.admit(key, None, &ask(key as u32), &mut w.pages).unwrap().device_len, 1280);
    }
    assert_eq!(w.cache.held_locks(), 2);
    for key in [92, 93, 94] {
        w.cache.release_unstarted(key, &mut w.pages).unwrap();
    }
    w.check();
    // A resident request.
    let request = RequestId { epoch: EPOCH, ordinal: 95 };
    w.generation[2] += 1;
    let slot = SlotId { owner: 0, index: 2, generation: w.generation[2] };
    assert_eq!(w.cache.admit(95, None, &tokens(96, 600), &mut w.pages).unwrap().device_len, 0);
    w.cache.ensure_room(&mut w.pages, 1).unwrap();
    w.ordinal += 1;
    w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..512)]).unwrap();
    assert!(w.cache.release_unstarted(95, &mut w.pages).is_err());
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    w.cache.release(95, Some(&retired), &mut w.pages).unwrap();
    w.check();
}

#[test]
fn chains_of_turns_on_four_slots_keep_tree_and_pool_in_step() {
    let mut w = World::new(true);
    let mut seed = 0x2545_f491_u64;
    let mut rnd = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut histories: Vec<Vec<u32>> = vec![Vec::new(); 3];
    let mut hits = 0;
    for round in 0..40 {
        let chain = rnd(3) as usize;
        let mut prompt = histories[chain].clone();
        prompt.extend_from_slice(&tokens(100 + round, 1 + rnd(500) as usize));
        if prompt.len() + 64 >= 4096 || prompt.len() - histories[chain].len() > 2048 {
            histories[chain].clear();
            continue;
        }
        let output = tokens(200 + round, 1 + rnd(60) as usize);
        // No manual eviction: serve's ensure_room keeps the residents' room.
        let hit = w.serve(rnd(4) as usize, None, &prompt, &output);
        hits += usize::from(hit > 0);
        let mut history = prompt;
        history.extend_from_slice(&output[..output.len() - 1]);
        histories[chain] = history;
    }
    assert!(hits >= 5, "only {hits} hits");
    assert!(w.cache.stats().evictions > 0, "the tree had to give pages back: {:?}", w.cache.stats());
}

#[test]
fn a_full_tree_gives_way_to_residents_and_a_hit_never_reads_an_evicted_page() {
    // Fill the tree with long finished prompts, then serve requests that need
    // the whole pool: every step finds room through eviction alone.
    let mut w = World::new(false);
    // More finished prompts than the SWA pool can hold beside a resident's room.
    for seed in 0..15 {
        w.serve(0, None, &tokens(300 + seed, 1000), &tokens(400 + seed, 2));
    }
    let (held, _) = w.cache.tree_tokens();
    assert!(held >= 768, "the tree holds finished prompts: {held}");
    // One request that needs most of the Full pool.
    w.serve(1, None, &tokens(500, 3800), &tokens(501, 200));
    assert!(w.cache.stats().evictions > 0, "room came from the tree: {:?}", w.cache.stats());
    // Every earlier prompt again: a hit adopts only pages the tree still owns
    // (serve checks tree and pool agree page by page), the evicted ones miss.
    let mut hits = 0;
    for seed in 0..15 {
        let mut again = tokens(300 + seed, 1000);
        again.extend_from_slice(&tokens(600 + seed, 50));
        let hit = w.serve(2, None, &again, &tokens(700 + seed, 2));
        assert!(hit == 0 || hit == 768, "hit {hit}");
        hits += usize::from(hit > 0);
    }
    assert!(hits < 15, "evictions took some of them");
}

#[test]
fn a_shared_system_prompt_hits_from_the_third_request_on() {
    // system (1,500 tokens) + question: the second request finds the
    // tombstoned path to 1,280, pins and inserts that window; later ones hit.
    let mut w = World::new(false);
    let system = tokens(41, 1500);
    let ask = |seed: u32| {
        let mut prompt = system.clone();
        prompt.extend_from_slice(&tokens(seed, 120));
        prompt
    };
    assert_eq!(w.serve(0, None, &ask(42), &tokens(43, 80)), 0);
    assert_eq!(w.serve(1, None, &ask(44), &tokens(45, 80)), 0);
    for (slot, seed) in [(2, 46), (3, 48), (0, 50)] {
        assert_eq!(w.serve(slot, None, &ask(seed), &tokens(seed + 1, 80)), 1280);
    }
}

#[test]
fn an_evicted_boundary_no_longer_hits() {
    let mut w = World::new(false);
    let first = tokens(61, 1000);
    let reply = tokens(62, 51);
    w.serve(0, None, &first, &reply);
    let evicted = w.cache.evict(64 * 256, &mut w.pages).unwrap();
    assert!(evicted >= 1024, "evicted {evicted}");
    w.check();
    let mut second = first.clone();
    second.extend_from_slice(&reply[..50]);
    second.extend_from_slice(&tokens(63, 200));
    assert_eq!(w.serve(1, None, &second, &tokens(64, 20)), 0);
}

#[test]
fn a_boundary_without_page_scoped_state_rows_never_hits() {
    let mut w = World::new(false);
    let first = tokens(71, 1000);
    let reply = tokens(72, 51);
    // Page 3 (768..1023) ends at boundary 1024; leave its C4 rows eager-only.
    w.unmarked = vec![3];
    w.serve(0, None, &first, &reply);
    w.unmarked.clear();
    let mut second = first.clone();
    second.extend_from_slice(&reply[..50]);
    second.extend_from_slice(&tokens(73, 200));
    // Boundary 1024 must not hit; the prompt's checkpoint (page 2's window,
    // marked during its prefill) still serves 768.
    assert_eq!(w.serve(1, None, &second, &tokens(74, 20)), 768, "boundary 1024 must not hit");
    // The recomputing request marked its pages, so the next turn hits.
    let mut third = second.clone();
    third.extend_from_slice(&tokens(74, 19));
    third.extend_from_slice(&tokens(75, 100));
    assert!(w.serve(2, None, &third, &tokens(76, 5)) >= 1024);
}

#[test]
fn a_declined_hit_runs_from_zero_and_releases_its_lock() {
    let mut w = World::new(false);
    let first = tokens(81, 700);
    let reply = tokens(82, 21);
    w.serve(0, None, &first, &reply);
    let mut second = first.clone();
    second.extend_from_slice(&reply[..20]);
    second.extend_from_slice(&tokens(83, 50));
    let request = RequestId { epoch: EPOCH, ordinal: 500 };
    assert_eq!(w.cache.admit(500, None, &second, &mut w.pages).unwrap().device_len, 512);
    assert_eq!(w.cache.held_locks(), 1);
    w.cache.decline_adoption(500, &mut w.pages).unwrap();
    assert_eq!((w.cache.held_locks(), w.cache.adoption_length(500)), (0, 0));
    // The request recomputes from 0 and still finishes into the tree.
    let slot = SlotId { owner: 0, index: 1, generation: 9 };
    w.ordinal += 1;
    w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..second.len())]).unwrap();
    let cursor = second.len();
    for logical in 0..cursor / 256 {
        w.pages.mark_state_rows(request, logical).unwrap();
    }
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    w.cache.finish(500, None, &second, second.len(), retired, &mut w.pages).unwrap();
    w.check();
}

#[test]
fn a_request_no_match_saw_finishes_cold_and_a_mismatch_is_not_fatal() {
    let mut w = World::new(false);
    // Served without admit (as a chained full prefill's request): it still
    // goes into the tree, and the next turn hits it.
    let request = RequestId { epoch: EPOCH, ordinal: 900 };
    let slot = SlotId { owner: 0, index: 0, generation: 50 };
    let first = tokens(91, 1000);
    w.ordinal += 1;
    w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..1000)]).unwrap();
    for logical in 0..1000 / 256 {
        w.pages.mark_state_rows(request, logical).unwrap();
    }
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    w.cache.finish(900, None, &first, 1000, retired, &mut w.pages).unwrap();
    w.check();
    let mut second = first.clone();
    second.extend_from_slice(&tokens(92, 100));
    assert_eq!(w.serve(1, None, &second, &tokens(93, 4)), 768);
    // Tokens that disagree with the request's cursor: freed, no insert, no error.
    let request = RequestId { epoch: EPOCH, ordinal: 901 };
    let slot = SlotId { owner: 0, index: 2, generation: 50 };
    w.ordinal += 1;
    w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..600)]).unwrap();
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    w.cache.finish(901, None, &tokens(94, 500), 500, retired, &mut w.pages).unwrap();
    assert_eq!(w.cache.stats().finish_skips, 1);
    let counts = w.cache.stats().checkpoints;
    assert_eq!((counts.finish_skip_cursor_ahead, counts.finish_skip_ahead_rows, counts.finish_skip_ahead_max), (1, 100, 100));
    w.check();
}

/// A waiting request's lookup reports the hit its match would get, in its namespace, takes
/// nothing (no lock, nothing admitted), and leaves its prefix the last to be evicted.
#[test]
fn a_lookup_reports_the_hit_and_keeps_the_prefix_from_eviction() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        let (first, second) = (tokens(121, 1000), tokens(122, 1000));
        let next = |prompt: &[u32], seed: u32| [prompt, &tokens(seed, 300)[..]].concat();
        assert_eq!(w.serve(0, None, &first, &tokens(123, 4)), 0);
        assert_eq!(w.serve(0, None, &second, &tokens(124, 4)), 0);
        let (a, b) = (next(&first, 125), next(&second, 126));
        let hits = |w: &mut World, waiting: &[(Option<&str>, &[u32])]| {
            w.cache.look_up(waiting.iter().copied(), &mut w.pages).unwrap()
        };
        assert_eq!(hits(&mut w, &[(None, &b), (Some("other"), &a), (None, &a)]), [768, 0, 768], "bigram {bigram}");
        assert_eq!(w.cache.held_locks(), 0, "a lookup locks nothing");
        // The older prefix was looked up last: an eviction takes the other one first.
        w.cache.evict(256, &mut w.pages).unwrap();
        assert_eq!(hits(&mut w, &[(None, &a)]), [768], "bigram {bigram}: kept");
        assert!(hits(&mut w, &[(None, &b)])[0] < 768, "bigram {bigram}: evicted");
        assert_eq!(w.serve(1, None, &a, &tokens(127, 4)), 768, "the match finds what the lookup reported");
        w.check();
    }
}

/// MTP: a verify step writes the draft row, and when the request stops on the token that
/// draft carried (max_tokens, or a stop token among the accepted), the batcher's committed
/// tokens (prompt and outputs but the last) end one row before the KV cursor; when the workers
/// already ran the verify step after the last, its rows are past them too. The committed
/// tokens go in either way, also when the extra rows open the next page.
#[test]
fn a_finish_behind_the_cursor_by_a_draft_and_a_continued_step_goes_in() {
    for bigram in [false, true] {
        for ahead in 1..=super::FINISH_AHEAD_ROWS {
            for (replies, hit) in [(400, 1280), (538, 1536)] {
                let case = format!("bigram {bigram}, {ahead} rows ahead, {replies} outputs");
                let mut w = World::new(bigram);
                let request = RequestId { epoch: EPOCH, ordinal: 960 };
                let slot = SlotId { owner: 0, index: 0, generation: 70 };
                let prompt = tokens(101, 1000);
                let outputs = tokens(102, replies);
                assert_eq!(w.cache.admit(960, None, &prompt, &mut w.pages).unwrap().device_len, 0);
                w.cache.ensure_room(&mut w.pages, 1).unwrap();
                w.ordinal += 1;
                w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..prompt.len())]).unwrap();
                for logical in 0..prompt.len() / 256 {
                    w.pages.mark_state_rows(request, logical).unwrap();
                }
                w.cache.checkpoint_ready(&mut w.pages).unwrap();
                // Rows for the prompt, every output but the last, and then the rows past them.
                let committed = prompt.len() + outputs.len() - 1;
                w.decode_together(&[(request, slot)], prompt.len(), committed + ahead - prompt.len());
                for logical in prompt.len() / 256..(committed + ahead) / 256 {
                    w.pages.mark_state_rows(request, logical).unwrap();
                }
                let retired = w.pages.retire_to_tree(request, slot).unwrap();
                assert_eq!(retired.cursor, committed + ahead);
                let mut done = prompt.clone();
                done.extend_from_slice(&outputs[..outputs.len() - 1]);
                w.cache.finish(960, None, &done, prompt.len(), retired, &mut w.pages).unwrap();
                let counts = w.cache.stats().checkpoints;
                assert_eq!((w.cache.stats().finish_skips, counts.finish_skip_cursor_ahead, counts.finish_ahead_inserts), (0, 0, 1),
                           "{case}");
                w.check();
                // The next turn re-sends the whole reply: it hits the reply's last complete page
                // (1,399 committed positions: boundary 1280; 1,537: boundary 1536).
                let mut next = prompt.clone();
                next.extend_from_slice(&outputs);
                next.extend_from_slice(&tokens(103, 200));
                assert_eq!(w.serve(1, None, &next, &tokens(104, 8)), hit, "the reply went in ({case})");
            }
        }
    }
}

/// A cursor further ahead than a draft and one continued step is bookkeeping the cache cannot
/// reconcile: freed without an insert, counted by reason.
#[test]
fn a_finish_further_behind_the_cursor_than_a_continued_step_is_skipped() {
    let mut w = World::new(false);
    let request = RequestId { epoch: EPOCH, ordinal: 970 };
    let slot = SlotId { owner: 0, index: 0, generation: 80 };
    let prompt = tokens(111, 600);
    let ahead = super::FINISH_AHEAD_ROWS + 1;
    w.ordinal += 1;
    w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..prompt.len())]).unwrap();
    w.decode_together(&[(request, slot)], prompt.len(), 10 + ahead);
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    let mut done = prompt.clone();
    done.extend_from_slice(&tokens(112, 10));
    w.cache.finish(970, None, &done, prompt.len(), retired, &mut w.pages).unwrap();
    let counts = w.cache.stats().checkpoints;
    assert_eq!((w.cache.stats().finish_skips, counts.finish_skip_cursor_ahead, counts.finish_skip_ahead_max),
               (1, 1, ahead as u64));
    w.check();
}

/// SGLang's checkpoint after the prefill: a re-sent prompt hits even after its
/// first request decoded a whole window past it, for any prompt length (the
/// finish-only path could hit only L = 256k + 1), with token and bigram keys.
#[test]
fn a_resent_prompt_hits_after_its_request_decoded_past_the_window() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        for (seed, length) in [(91, 777usize), (93, 1000), (95, 2047)] {
            let prompt = tokens(seed, length);
            assert_eq!(w.serve(0, None, &prompt, &tokens(seed + 1, 257)), 0);
            let expected = (length - 1) / 256 * 256;
            assert_eq!(w.serve(1, None, &prompt, &tokens(seed + 2, 8)), expected, "L = {length}, bigram {bigram}");
        }
        // Each first turn's finish came after its window moved on (all tombstones, no insert at
        // finish), but its checkpoint had put the prompt in: nothing was lost.
        let counts = w.cache.stats().checkpoints;
        assert!(counts.finish_tombstone_skips >= 1, "bigram {bigram}: {counts:?}");
        assert_eq!(counts.finish_tombstone_lost, 0, "bigram {bigram}: {counts:?}");
    }
}

/// The serving bug the batcher's held arrivals fix: a request the owner never saw admitted (an
/// arrival submitted unmatched, as during a granted verify continuation) gets no checkpoint
/// after its prefill; decoded past its window, its finish insert is all tombstones and is
/// skipped (counted), so the prompt never enters the tree and the next turn misses. The same
/// request admitted hits (`a_resent_prompt_hits_after_its_request_decoded_past_the_window`).
#[test]
fn an_unadmitted_request_decoded_past_its_window_never_reaches_the_tree() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        let request = RequestId { epoch: EPOCH, ordinal: 950 };
        let slot = SlotId { owner: 0, index: 0, generation: 60 };
        let prompt = tokens(97, 1724);
        w.ordinal += 1;
        w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..prompt.len())]).unwrap();
        for logical in 0..prompt.len() / 256 {
            w.pages.mark_state_rows(request, logical).unwrap();
        }
        w.cache.checkpoint_ready(&mut w.pages).unwrap();
        w.decode_together(&[(request, slot)], prompt.len(), 257);
        let mut all = prompt.clone();
        all.extend(tokens(98, 257));
        let retired = w.pages.retire_to_tree(request, slot).unwrap();
        w.cache.finish(950, None, &all, prompt.len(), retired, &mut w.pages).unwrap();
        let counts = w.cache.stats().checkpoints;
        assert_eq!((counts.checkpoints, counts.finish_tombstone_skips, counts.finish_tombstone_lost), (0, 1, 1),
                   "bigram {bigram}");
        w.check();
        assert_eq!(w.serve(1, None, &prompt, &tokens(99, 8)), 0, "the prompt never entered the tree (bigram {bigram})");
    }
}

impl World {
    /// Start `request` on `slot` with a cold admission and prefill `prompt`
    /// in one step together with any other `(request, slot, prompt)` given.
    fn prefill_together(&mut self, runs: &[(RequestId, SlotId, &[u32])]) {
        for &(request, _, prompt) in runs {
            let hit = self.cache.admit(request.ordinal, None, prompt, &mut self.pages).unwrap();
            assert_eq!(hit.device_len, 0);
        }
        self.cache.ensure_room(&mut self.pages, runs.len()).unwrap();
        self.ordinal += 1;
        let spans: Vec<_> = runs.iter().map(|&(r, s, p)| (r, s, 0..p.len())).collect();
        self.pages.test_step(self.ordinal, Phase::Prefill, &spans).unwrap();
        for &(request, _, prompt) in runs {
            for logical in 0..prompt.len() / 256 {
                self.pages.mark_state_rows(request, logical).unwrap();
            }
        }
        self.cache.checkpoint_ready(&mut self.pages).unwrap();
    }

    fn decode_together(&mut self, runs: &[(RequestId, SlotId)], from: usize, rows: usize) {
        for position in from..from + rows {
            self.cache.ensure_room(&mut self.pages, 0).unwrap();
            self.ordinal += 1;
            let spans: Vec<_> = runs.iter().map(|&(r, s)| (r, s, position..position + 1)).collect();
            self.pages.test_step(self.ordinal, Phase::Decode, &spans).unwrap();
        }
    }
}

/// Two requests prefill one prompt in the same step: the second checkpoint
/// finds the first's pages in the tree, its own duplicates are freed exactly
/// once (the pool refuses a page freed twice), and it reads the tree's pages
/// from then on; both finish cleanly and the prompt hits afterwards.
#[test]
fn two_requests_with_one_prompt_checkpoint_once_and_free_the_duplicates_once() {
    let mut w = World::new(false);
    let prompt = tokens(81, 1000);
    let (a, b) = (RequestId { epoch: EPOCH, ordinal: 101 }, RequestId { epoch: EPOCH, ordinal: 102 });
    w.generation[0] += 1;
    w.generation[1] += 1;
    let (sa, sb) = (SlotId { owner: 0, index: 0, generation: w.generation[0] }, SlotId { owner: 0, index: 1, generation: w.generation[1] });
    let free_before = w.pages.available();
    w.prefill_together(&[(a, sa, &prompt), (b, sb, &prompt)]);
    let (held, _) = w.cache.tree_tokens();
    assert_eq!(held, 768, "one copy of the prompt in the tree");
    let free_after = w.pages.available();
    assert_eq!(free_before.c4 - free_after.c4, 3 + 1 + 1, "the tree's 3 pages and A's and B's own 4th: B's duplicates came back");
    w.decode_together(&[(a, sa), (b, sb)], 1000, 300);
    for (request, slot, seed) in [(a, sa, 82), (b, sb, 83)] {
        let retired = w.pages.retire_to_tree(request, slot).unwrap();
        let mut done = prompt.clone();
        done.extend(tokens(seed, 300));
        w.cache.finish(request.ordinal, None, &done, prompt.len(), retired, &mut w.pages).unwrap();
    }
    w.check();
    assert_eq!(w.serve(2, None, &prompt, &tokens(84, 2)), 768);
}

/// A request cancelled (or disconnected) after its checkpoint releases the lock
/// its checkpoint took and frees only its own pages; the tree keeps the prompt.
#[test]
fn a_request_cancelled_after_its_checkpoint_keeps_tree_and_pool_in_step() {
    let mut w = World::new(false);
    let prompt = tokens(61, 1000);
    let request = RequestId { epoch: EPOCH, ordinal: 201 };
    w.generation[0] += 1;
    let slot = SlotId { owner: 0, index: 0, generation: w.generation[0] };
    w.prefill_together(&[(request, slot, &prompt)]);
    assert_eq!(w.cache.held_locks(), 1, "the checkpoint moved the admission lock, not added one");
    w.decode_together(&[(request, slot)], 1000, 10);
    let retired = w.pages.retire_to_tree(request, slot).unwrap();
    w.cache.release(request.ordinal, Some(&retired), &mut w.pages).unwrap();
    w.check();
    assert_eq!(w.cache.tree_tokens().0, 768);
    assert_eq!(w.serve(1, None, &prompt, &tokens(62, 2)), 768);
}

/// Host tier: free pages lent for a load-back come out of the pool's free
/// lists, a load-back's allocations draw on them (Full and SWA mapped, or Full
/// only), and the unused rest and every free go back through the queue.
#[test]
fn lent_pages_serve_load_back_allocations_and_return_through_the_queue() {
    use inferground_cache::hicache::{DeviceKvAllocator, SwaKvOps};
    let mut pages = pool();
    let before = pages.available();
    let (full, swa) = pages.lend_to_tree(3, 2).unwrap();
    assert_eq!((full.len(), swa.len()), (3, 2));
    let lent = pages.available();
    assert_eq!((lent.c4, lent.c128, lent.swa), (before.c4 - 3, before.c128 - 3, before.swa - 2));
    let alloc = Arc::new(TreeAllocator::new());
    alloc.lend(full.clone(), swa.clone());
    assert_eq!((alloc.available_size(), alloc.swa_available_size()), (3 * PAGE, 2 * PAGE));
    // Partial pages are refused; Full + SWA come mapped.
    assert!(DeviceKvAllocator::alloc(&*alloc, 100).is_none());
    let both = DeviceKvAllocator::alloc(&*alloc, PAGE).unwrap().to_vec();
    let page = both[0] / PAGE as u32;
    let peer = alloc.swa_of(page).expect("alloc maps its Full page to an SWA page");
    assert!(full.contains(&page) && swa.contains(&peer));
    // Full only; the SWA hook takes the last SWA page; the stock is then dry.
    let only = alloc.alloc_full_only(PAGE).unwrap().to_vec()[0] / PAGE as u32;
    assert!(alloc.swa_of(only).is_none());
    let hooks = alloc.swa_hooks();
    let hooked = (hooks.alloc)(PAGE).unwrap().to_vec()[0] / PAGE as u32;
    assert!(swa.contains(&hooked) && hooked != peer);
    assert!((hooks.alloc)(PAGE).is_none() && alloc.alloc_full_only(2 * PAGE).is_none());
    // Free what the "load-backs" took, return the unused Full page: the pool is whole again.
    (hooks.free)(&slots_of(&[hooked], PAGE));
    alloc.free(&slots_of(&[page], PAGE));
    alloc.free_full_only(&slots_of(&[only], PAGE));
    alloc.return_stock();
    pages.absorb_tree_frees(alloc.take_freed()).unwrap();
    let after = pages.available();
    assert_eq!((after.c4, after.c128, after.swa), (before.c4, before.c128, before.swa));
}

/// The Pro pool declarations for 61 layers (C4 on even layers from 2, C128
/// on odd ones, two dense layers first), no NextN.
fn host_spec() -> ProCacheSpec {
    use crate::pro_host_tier::cache_spec::LayerRoles;
    let mut ratios = vec![128, 128];
    ratios.extend((2..61).map(|layer| if layer % 2 == 0 { 4 } else { 128 }));
    ratios.push(0);
    ProCacheSpec::new(LayerRoles::from_ratios(&ratios, 61).unwrap(), false)
}

impl World {
    /// A world whose tree has a host tier over an in-memory copier.
    fn with_host(bigram: bool, host_bytes: u64) -> (Self, Arc<crate::pro_l2_backend::MemoryCopier>) {
        Self::with_tiers(bigram, host_bytes, None)
    }

    /// With a disk tier too: `(directory, free bytes it must leave)`.
    fn with_tiers(bigram: bool, host_bytes: u64, disk: Option<(std::path::PathBuf, u64)>)
        -> (Self, Arc<crate::pro_l2_backend::MemoryCopier>)
    {
        Self::with_tiers_io(bigram, host_bytes, disk, |io| Arc::new(io))
    }

    /// `with_tiers`, the disk tier reading and writing the host pages through
    /// what `io` makes of the in-memory host pages.
    fn with_tiers_io(
        bigram: bool, host_bytes: u64, disk: Option<(std::path::PathBuf, u64)>,
        io: impl FnOnce(crate::pro_l2_backend::MemoryHostIo) -> Arc<dyn inferground_cache::storage::HostPageIo>,
    ) -> (Self, Arc<crate::pro_l2_backend::MemoryCopier>) {
        let pages = pool();
        let totals = (pages.layout(CachePool::C4).pages as usize, pages.layout(CachePool::Swa).pages as usize);
        let memory = Arc::new(crate::pro_l2_backend::MemoryCopier::default());
        let tier = HostTier {
            spec: host_spec(),
            host_bytes,
            pages: host_spec().host_pages(host_bytes, totals.0 as u64, totals.1 as u64),
            copier: crate::pro_l2_backend::AnyCopier::new(Arc::clone(&memory)),
            disk: disk.map(|(dir, min_free_bytes)| DiskTier {
                dir,
                bytes: 1 << 30,
                host_io: io(crate::pro_l2_backend::MemoryHostIo {
                    memory: Arc::clone(&memory),
                    layers: host_spec().pools().into_iter().map(|decl| (decl.name, decl.layout.layers)).collect(),
                }),
                min_free_bytes,
            }),
        };
        (Self::with_cache(pages, ProPrefixCache::with_host_tier(bigram, tier).unwrap(), totals), memory)
    }
}

/// Host tier: a finished prompt is written through to the host; once its
/// device pages are evicted the next turn hits the host tier, and every pool
/// of the adopted prefix holds the bytes of the pages that were evicted (not
/// whatever its new device pages held).
#[test]
fn an_evicted_prefix_hits_the_host_tier_and_loads_its_pages_back() {
    let (mut w, memory) = World::with_host(false, 8 << 30);
    let first = tokens(11, 1000);
    w.serve(0, None, &first, &tokens(12, 2));
    w.cache.check_events(&mut w.pages).unwrap();
    assert!(memory.log.lock().unwrap().iter().any(|&(to_host, ..)| to_host), "the finish was written through");
    let (held, _) = w.cache.tree_tokens();
    assert_eq!(held, 768);
    // Make room on the device: the tree gives its pages back, the host keeps them.
    w.cache.evict(1 << 20, &mut w.pages).unwrap();
    w.cache.check_events(&mut w.pages).unwrap();
    assert_eq!(w.cache.tree_tokens().0, 0, "nothing left on the device");
    w.check();
    let mut again = first.clone();
    again.extend_from_slice(&tokens(13, 50));
    let hit = w.serve(1, None, &again, &tokens(14, 2));
    assert_eq!((hit, w.last_host), (768, 768), "the whole hit came from the host");
    let prefix = w.last_adopted.clone().expect("the hit was adopted");
    assert_loaded_back(&memory, &prefix.full, &prefix.swa);
}

/// Every pool of the loaded pages (`full` for the Full-anchored pools, `swa` for the others)
/// holds bytes a backup wrote, each from its own pool and layer.
fn assert_loaded_back(memory: &crate::pro_l2_backend::MemoryCopier, full: &[u32], swa: &[u32]) {
    use crate::pro_l2_backend::MemoryCopier;
    use inferground_cache::Anchor;
    use inferground_cache::PoolRole;
    let host_values: std::collections::HashSet<u64> = memory.host.lock().unwrap().values().copied().collect();
    let device = memory.device.lock().unwrap();
    let mut checked = 0;
    for decl in host_spec().pools() {
        let pages = match decl.role {
            PoolRole::Primary(TreeComponent::Full) => continue,
            PoolRole::Primary(_) => swa,
            PoolRole::Sidecar(side) if side.anchor == Anchor::Swa => swa,
            PoolRole::Sidecar(_) => full,
        };
        for layer in 0..decl.layout.layers {
            for &page in pages {
                // Only load-backs write the device map (backups read unwritten
                // pages as their seed), so an entry is a page that was loaded.
                let value = device.get(&(decl.name, layer, page)).copied()
                    .unwrap_or_else(|| panic!("{:?} layer {layer} page {page} was not loaded back", decl.name));
                assert!(host_values.contains(&value), "{:?} page {page} holds bytes no backup wrote", decl.name);
                assert_eq!(value & !0xffff_ffff, MemoryCopier::seed(decl.name, layer, 0), "{:?} layer {layer}: another pool's or layer's bytes", decl.name);
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}

/// `/flush_cache?tier=device` with a host tier: the device tree is emptied
/// once the write-throughs land, and the next turn hits the host copies.
#[test]
fn a_device_flush_keeps_the_host_copies_the_next_turn_hits() {
    let (mut w, _memory) = World::with_host(false, 8 << 30);
    let first = tokens(21, 1000);
    w.serve(0, None, &first, &tokens(22, 2));
    let (device, host) = flushed(w.cache.flush(true, false, &mut w.pages).unwrap());
    assert!(device >= 768 && host == 0, "{device} {host}");
    assert_eq!(w.cache.tree_tokens().0, 0);
    w.check();
    let mut again = first.clone();
    again.extend_from_slice(&tokens(23, 50));
    assert_eq!((w.serve(1, None, &again, &tokens(24, 2)), w.last_host), (768, 768));
    // tier=all also drops the host copies: the same turn then misses.
    let (_, host) = flushed(w.cache.flush(true, true, &mut w.pages).unwrap());
    assert!(host > 0);
    assert_eq!(w.serve(2, None, &again, &tokens(25, 2)), 0);
}

/// The evicted (device, host) tokens of a flush that was not busy.
fn flushed(outcome: FlushOutcome) -> (usize, usize) {
    match outcome {
        FlushOutcome::Flushed { device, host } => (device, host),
        busy => panic!("the flush was busy: {busy:?}"),
    }
}

/// The disk tier's host-page reads (the backups) wait until `open`.
struct HeldHostIo {
    inner: crate::pro_l2_backend::MemoryHostIo,
    open: Mutex<bool>,
    opened: std::sync::Condvar,
}

impl HeldHostIo {
    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }
}

impl inferground_cache::storage::HostPageIo for HeldHostIo {
    fn page_bytes(&self, pool: inferground_cache::PoolName) -> usize {
        self.inner.page_bytes(pool)
    }
    fn read_page(&self, pool: inferground_cache::PoolName, slot: u32, dst: &mut [u8]) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.opened.wait(open).unwrap();
        }
        drop(open);
        self.inner.read_page(pool, slot, dst)
    }
    fn write_page(&self, pool: inferground_cache::PoolName, slot: u32, src: &[u8]) {
        self.inner.write_page(pool, slot, src)
    }
}

/// Opens the held reads when dropped (declared after the world, so a failing
/// test never leaves the backup thread waiting while the cache shuts down).
struct OpenOnDrop(Arc<HeldHostIo>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

impl World {
    /// A world with a disk tier whose backups wait until the returned handle opens them.
    fn with_held_disk(dir: std::path::PathBuf) -> (Self, Arc<HeldHostIo>) {
        let held = Arc::new(Mutex::new(None::<Arc<HeldHostIo>>));
        let slot = Arc::clone(&held);
        let (w, _memory) = Self::with_tiers_io(false, 8 << 30, Some((dir, 0)), move |inner| {
            let io = Arc::new(HeldHostIo { inner, open: Mutex::new(false), opened: std::sync::Condvar::new() });
            *slot.lock().unwrap() = Some(Arc::clone(&io));
            io
        });
        let io = held.lock().unwrap().take().expect("the disk tier was built");
        (w, io)
    }

    /// Serve a prompt, then wait until its write-throughs landed and its disk
    /// backup is queued (held).
    fn serve_until_backup_held(&mut self, seed: u32) {
        let prompt = tokens(seed, 1000);
        self.serve(0, None, &prompt, &tokens(seed + 1, 2));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            self.cache.check_events(&mut self.pages).unwrap();
            let (write_throughs, backups) = self.cache.pending_backups();
            if write_throughs == 0 && backups > 0 {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "no backup queued ({write_throughs}, {backups})");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// `/flush_cache?tier=all` with a disk backup in flight: the node being backed
/// up is host-locked (as upstream), so the flush waits for the backup before it
/// empties the host tier; held past the wait, it is busy and evicts nothing.
#[test]
fn an_all_flush_waits_for_the_disk_backups_in_flight_then_empties_the_host_tier() {
    let dir = scratch_dir("held-backup");
    let (mut w, held) = World::with_held_disk(dir.clone());
    let _release = OpenOnDrop(Arc::clone(&held));
    w.serve_until_backup_held(61);
    let busy = w.cache.flush_within(true, true, &mut w.pages, std::time::Duration::from_millis(50)).unwrap();
    assert!(matches!(busy, FlushOutcome::Busy { write_throughs: 0, backups } if backups > 0), "{busy:?}");
    assert_eq!(w.cache.tree_tokens().0, 768, "a busy flush evicts nothing");
    // Opened while the flush waits: the backup retires, then both tiers empty.
    let opener = {
        let held = Arc::clone(&held);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            held.open();
        })
    };
    let (device, host) = flushed(w.cache.flush(true, true, &mut w.pages).unwrap());
    opener.join().unwrap();
    assert!(device >= 768 && host >= 768, "evicted device {device}, host {host}");
    assert_eq!(w.cache.pending_backups(), (0, 0));
    assert_eq!(w.cache.tree_tokens().0, 0);
    w.check();
    assert_eq!(flushed(w.cache.flush(false, true, &mut w.pages).unwrap()), (0, 0), "the host tier is empty");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A device flush does not wait for disk backups (they read host pages only).
#[test]
fn a_device_flush_does_not_wait_for_disk_backups() {
    let dir = scratch_dir("held-backup-device");
    let (mut w, held) = World::with_held_disk(dir.clone());
    let _release = OpenOnDrop(Arc::clone(&held));
    w.serve_until_backup_held(63);
    let (device, host) = flushed(w.cache.flush_within(true, false, &mut w.pages, std::time::Duration::from_millis(50)).unwrap());
    assert!(device >= 768 && host == 0, "{device} {host}");
    assert!(w.cache.pending_backups().1 > 0, "the backup is still held");
    w.check();
    held.open();
    w.settle_backups();
    let _ = std::fs::remove_dir_all(&dir);
}

fn scratch_dir(name: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/pro-disk-tier-test")
        .join(format!("{name}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

impl World {
    /// Let every write-through and disk backup land.
    fn settle_backups(&mut self) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            self.cache.check_events(&mut self.pages).unwrap();
            if self.cache.pending_backups() == (0, 0) {
                return;
            }
            assert!(std::time::Instant::now() < deadline, "backups did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Disk tier: a finished prompt reaches the disk tier; with the device
/// and host tiers emptied (and the host bytes forgotten), the next turn is
/// prefetched from the files and hits as a host hit with the right bytes.
#[test]
fn a_prompt_on_disk_comes_back_after_both_memory_tiers_are_emptied() {
    let dir = scratch_dir("roundtrip");
    let (mut w, memory) = World::with_tiers(false, 8 << 30, Some((dir.clone(), 0)));
    let first = tokens(31, 1000);
    w.serve(0, None, &first, &tokens(32, 2));
    w.settle_backups();
    let files = std::fs::read_dir(&dir).unwrap().count();
    assert!(files > 0, "the disk tier wrote page files");
    flushed(w.cache.flush(true, true, &mut w.pages).unwrap());
    let backed: std::collections::HashSet<u64> = memory.host.lock().unwrap().values().copied().collect();
    memory.host.lock().unwrap().clear();
    memory.device.lock().unwrap().clear();
    let mut again = first.clone();
    again.extend_from_slice(&tokens(33, 50));
    assert_eq!((w.serve(1, None, &again, &tokens(34, 2)), w.last_host), (768, 768), "prefetched from disk, loaded back");
    let prefix = w.last_adopted.clone().unwrap();
    let device = memory.device.lock().unwrap();
    for &page in &prefix.full {
        let value = device[&(inferground_cache::PoolName::Sidecar(0), 0, page)];
        assert!(backed.contains(&value), "C4 page {page}: bytes no backup wrote");
    }
    drop(device);
    let _ = std::fs::remove_dir_all(&dir);
}

/// An idle server: the write-throughs and disk backup of the last prompt otherwise wait for
/// the next step's `check_events`; `settle_backups` moves them on with no step and evicts
/// nothing, and a new tier over the same directory (a restart) finds the prompt there.
#[test]
fn settling_with_no_step_lands_the_last_prompt_on_disk_for_a_restart() {
    let dir = scratch_dir("idle-settle");
    let (mut w, _memory) = World::with_tiers(false, 8 << 30, Some((dir.clone(), 0)));
    let first = tokens(71, 1000);
    w.serve(0, None, &first, &tokens(72, 2));
    let held = w.cache.tree_tokens();
    assert_eq!(w.cache.settle_backups(&mut w.pages, std::time::Duration::from_secs(20)).unwrap(), (0, 0));
    assert!(w.cache.disk_counters().2 > 0, "the backup reached the disk tier");
    assert_eq!(w.cache.tree_tokens(), held, "settling evicts nothing");
    w.check();
    drop(w);
    // A new tree, host tier and memory over the same directory.
    let (mut restarted, _memory) = World::with_tiers(false, 8 << 30, Some((dir.clone(), 0)));
    let mut again = first.clone();
    again.extend_from_slice(&tokens(73, 50));
    assert_eq!(restarted.serve(1, None, &again, &tokens(74, 2)), 768, "found on disk after the restart");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A disk backup that does not finish within the wait: `settle_backups` returns what is still
/// in flight after it (no error, nothing evicted), and a later call finishes it.
#[test]
fn settling_returns_the_backups_still_in_flight_after_its_wait() {
    let dir = scratch_dir("idle-settle-held");
    let (mut w, held) = World::with_held_disk(dir.clone());
    let _release = OpenOnDrop(Arc::clone(&held));
    w.serve(0, None, &tokens(75, 1000), &tokens(76, 2));
    let (write_throughs, backups) = w.cache.settle_backups(&mut w.pages, std::time::Duration::from_millis(50)).unwrap();
    assert_eq!(write_throughs, 0, "the host copies landed");
    assert!(backups > 0, "the disk backup is held");
    assert_eq!(w.cache.tree_tokens().0, 768, "nothing evicted");
    held.open();
    assert_eq!(w.cache.settle_backups(&mut w.pages, std::time::Duration::from_secs(20)).unwrap(), (0, 0));
    w.check();
    let _ = std::fs::remove_dir_all(&dir);
}

/// A directory the tier cannot use at all (here a path below a file) turns the
/// disk tier off at startup; the memory tiers serve as before.
#[test]
fn an_unusable_disk_directory_degrades_to_the_memory_tiers() {
    let base = scratch_dir("unusable");
    std::fs::create_dir_all(&base).unwrap();
    let file = base.join("not-a-directory");
    std::fs::write(&file, b"x").unwrap();
    let (mut w, _memory) = World::with_tiers(false, 8 << 30, Some((file.join("kv-disk"), 0)));
    let first = tokens(41, 1000);
    w.serve(0, None, &first, &tokens(42, 2));
    flushed(w.cache.flush(true, false, &mut w.pages).unwrap());
    let mut again = first.clone();
    again.extend_from_slice(&tokens(43, 50));
    assert_eq!(w.serve(1, None, &again, &tokens(44, 2)), 768, "the host tier still serves");
    let _ = std::fs::remove_dir_all(&base);
}

/// A directory that stops taking writes (made read-only after the tier opened
/// it) and a full filesystem (more free space asked for than there is) only
/// cost the disk hits: backups are dropped, nothing fails, and once both
/// memory tiers are emptied the prompt recomputes from 0.
#[test]
fn an_unwritable_or_full_disk_drops_backups_and_keeps_serving() {
    use std::os::unix::fs::PermissionsExt;
    for case in ["read-only", "full"] {
        let dir = scratch_dir(case);
        let min_free = if case == "full" { u64::MAX / 2 } else { 0 };
        let (mut w, _memory) = World::with_tiers(false, 8 << 30, Some((dir.clone(), min_free)));
        if case == "read-only" {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o500)).unwrap();
        }
        let first = tokens(51, 1000);
        w.serve(0, None, &first, &tokens(52, 2));
        w.settle_backups();
        assert_eq!(std::fs::read_dir(&dir).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "bin")).count(), 0, "{case}: no page file");
        flushed(w.cache.flush(true, true, &mut w.pages).unwrap());
        let mut again = first.clone();
        again.extend_from_slice(&tokens(53, 50));
        assert_eq!(w.serve(1, None, &again, &tokens(54, 2)), 0, "{case}: nothing to restore, recomputed");
        w.check();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// An eviction for an allocation frees what it needs, least recently used first. It used to
/// empty the whole tree: the allocator's free size did not count the pages the walk had freed
/// until the next settle, so the walk never reached its target (`ensure_room` and `evict` alike).
#[test]
fn an_eviction_frees_what_it_needs_not_the_whole_tree() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        // Four prompts with nothing in common, each two whole pages in the tree.
        let prompts: Vec<Vec<u32>> = (0..4).map(|p| tokens(201 + 2 * p, 600)).collect();
        for (k, prompt) in prompts.iter().enumerate() {
            assert_eq!(w.serve(k, None, prompt, &tokens(202 + 2 * k as u32, 2)), 0, "bigram={bigram}");
        }
        let held = w.cache.tree_tokens().0;
        assert!(held >= 4 * 512, "bigram={bigram}: {held} tokens in the tree");
        let evicted = w.cache.evict(256, &mut w.pages).unwrap();
        assert!((256..held).contains(&evicted), "bigram={bigram}: evicted {evicted} of {held} cached tokens");
        assert_eq!(w.cache.tree_tokens().0, held - evicted, "bigram={bigram}");
        w.check();
        // The most recent prompt still hits; the least recent one went first.
        let mut recent = prompts[3].clone();
        recent.extend_from_slice(&tokens(220, 50));
        assert_eq!(w.serve(0, None, &recent, &tokens(221, 2)), 512, "bigram={bigram}");
        let mut oldest = prompts[0].clone();
        oldest.extend_from_slice(&tokens(222, 50));
        assert_eq!(w.serve(1, None, &oldest, &tokens(223, 2)), 0, "bigram={bigram}");
        w.check();
    }
}

/// Long-region book pages of the long-geometry worlds below: enough for a request past 27,000
/// positions (106 book pages, 37 of them from the short region).
const LONG_TEST_PAGES: usize = 128;

impl World {
    /// The serving geometry with a long region: 32 slots of the short context, then
    /// [`LONG_TEST_PAGES`] long book pages. Without the long prefix cache the tree only ever
    /// holds short-region pages, so the long region is whole again whenever no request runs.
    fn with_long_region(bigram: bool) -> Self {
        Self::long_world(bigram, LONG_TEST_PAGES, false)
    }

    /// [`Self::with_long_region`] with `long_pages` long book pages and the long prefix cache.
    fn with_long_cache(bigram: bool, long_pages: usize) -> Self {
        Self::long_world(bigram, long_pages, true)
    }

    fn long_world(bigram: bool, long_pages: usize, long_tree: bool) -> Self {
        let pages = PagedKv::new(KvConfig {
            owner: 0, epoch: EPOCH, slots: crate::pro_geometry::SHORT_SLOTS,
            max_context: crate::pro_geometry::SHORT_MAX_CONTEXT, prefill_tokens_per_owner: 2048,
        })
        .unwrap()
        .with_long_region(long_pages)
        .unwrap()
        .with_prefix_cache()
        .unwrap();
        let pages = if long_tree { pages.with_long_prefix_cache().unwrap() } else { pages };
        let totals = (pages.layout(CachePool::C4).pages as usize, pages.layout(CachePool::Swa).pages as usize);
        Self::with_cache(pages, ProPrefixCache::new(bigram).unwrap(), totals)
    }
}

/// Long geometry: a retired long request's Full pages stop at the short region (37 pages) while
/// its live SWA pages and state rows run on to its cursor. A request that finishes past the short
/// context takes the finish's skip branch (too few Full pages for its tokens); joining its live
/// SWA pages to Full pages it no longer has used to index past the Full table and panic. Its
/// pages now all go back, each exactly once, with nothing inserted.
#[test]
fn a_long_request_finished_past_the_short_context_gives_every_page_back() {
    for bigram in [false, true] {
        let mut w = World::with_long_region(bigram);
        // Cursor 27,023: the live SWA pages are logical 104 and 105, and page 104 has state rows.
        assert_eq!(w.serve(0, None, &tokens(41, 26_724), &tokens(42, 300)), 0, "bigram {bigram}");
        let stats = w.cache.stats();
        assert_eq!((stats.finish_skips, stats.checkpoints.finish_skip_pages, stats.checkpoints.checkpoint_page_skips),
                   (1, 1, 1), "bigram {bigram}: {stats:?}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}: the long region is whole again");
        w.check();
        // The owner still serves: a short prompt goes in and hits as before.
        let prompt = tokens(43, 1000);
        assert_eq!(w.serve(1, None, &prompt, &tokens(44, 2)), 0, "bigram {bigram}");
        assert_eq!(w.serve(2, None, &prompt, &tokens(45, 2)), 768, "bigram {bigram}");
    }
}

/// Long geometry, the cancel path: a request cancelled just past the short context (its live SWA
/// page 37 has state rows, its Full table ends at page 36) is released without indexing past its
/// Full pages, and every page goes back exactly once.
#[test]
fn a_long_request_cancelled_past_the_short_context_gives_every_page_back() {
    for bigram in [false, true] {
        let mut w = World::with_long_region(bigram);
        let request = RequestId { epoch: EPOCH, ordinal: 300 };
        w.generation[0] += 1;
        let slot = SlotId { owner: 0, index: 0, generation: w.generation[0] };
        let prompt = tokens(46, 9_800);
        assert_eq!(w.cache.admit(request.ordinal, None, &prompt, &mut w.pages).unwrap().device_len, 0);
        let mut fresh = 1;
        for at in (0..prompt.len()).step_by(2048) {
            w.cache.ensure_room(&mut w.pages, fresh).unwrap();
            fresh = 0;
            w.ordinal += 1;
            w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, at..(at + 2048).min(prompt.len()))]).unwrap();
        }
        for logical in 0..prompt.len() / 256 {
            w.pages.mark_state_rows(request, logical).unwrap();
        }
        w.cache.checkpoint_ready(&mut w.pages).unwrap();
        assert_eq!(w.cache.stats().checkpoints.checkpoint_page_skips, 1, "bigram {bigram}");
        w.decode_together(&[(request, slot)], prompt.len(), 10);
        let retired = w.pages.retire_to_tree(request, slot).unwrap();
        assert_eq!(retired.full.len(), crate::pro_geometry::SHORT_TABLE_PAGES, "bigram {bigram}");
        assert_eq!(retired.swa_first, 37, "bigram {bigram}");
        assert!(retired.state_rows.contains(&37), "bigram {bigram}");
        w.cache.release(request.ordinal, Some(&retired), &mut w.pages).unwrap();
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}");
        w.check();
    }
}

/// Long geometry: a prompt just past the short context (9,500 tokens) used to panic at its
/// checkpoint. The request's Full pages stop at the short context (37 pages, 9,472 slots), the
/// insert covered the prompt's 37 whole pages and handed the library the whole prompt, and the
/// library takes no key longer than its slots. The checkpoint is now skipped as pages short (its
/// live window starts on page 36, past any hit a match may end on). A 12,000-token prompt sharing
/// the first 9,500 tokens is served from 0, and every page goes back.
#[test]
fn a_prompt_just_past_the_short_context_skips_its_checkpoint_and_a_longer_one_still_serves() {
    for bigram in [false, true] {
        let mut w = World::with_long_region(bigram);
        let first = tokens(61, 9_500);
        assert_eq!(w.serve(0, None, &first, &tokens(62, 3)), 0, "bigram {bigram}");
        let mut second = first.clone();
        second.extend_from_slice(&tokens(63, 12_000 - first.len()));
        assert_eq!(w.serve(1, None, &second, &tokens(64, 3)), 0, "bigram {bigram}");
        let counts = w.cache.stats().checkpoints;
        assert_eq!((counts.checkpoints, counts.checkpoint_page_skips, counts.finish_skip_pages), (0, 2, 2),
                   "bigram {bigram}: {counts:?}");
        assert_eq!(w.cache.tree_tokens().0, 0, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}");
        w.check();
    }
}

/// Long geometry: a request whose checkpoint (a prompt of exactly 9,472 tokens) or finish (9,472
/// committed tokens) covers the whole short context puts all 37 of its Full pages into the tree
/// with token keys (36 with bigram keys, one atom fewer). A 12,000-token prompt sharing those
/// 9,472 tokens used to match all 37 pages, which `PagedKv::adopt` refuses (a prefix ends below
/// the short context), so the worker failed on the request's first prefill. The match now stops
/// one page short: the hit is 9,216 with either key, its window is live, the request runs on from
/// there, and every page goes back.
#[test]
fn a_hit_stops_one_page_short_of_the_short_context() {
    const SHORT: usize = crate::pro_geometry::SHORT_MAX_CONTEXT;
    for bigram in [false, true] {
        for (case, prompt_len, output_len) in [("checkpoint", SHORT, 3), ("finish", 9_000, SHORT - 9_000 + 1)] {
            let mut w = World::with_long_region(bigram);
            let prompt = tokens(71, prompt_len);
            let output = tokens(72, output_len);
            assert_eq!(w.serve(0, None, &prompt, &output), 0, "bigram {bigram}, {case}");
            let held = if bigram { SHORT - 256 } else { SHORT };
            assert_eq!(w.cache.tree_tokens().0, held, "bigram {bigram}, {case}: the tree's Full tokens");
            // The committed tokens (the last output token is never written), cut at 9,472.
            let mut second = prompt.clone();
            second.extend_from_slice(&output[..output_len - 1]);
            second.truncate(SHORT);
            second.extend_from_slice(&tokens(73, 12_000 - SHORT));
            assert_eq!(w.serve(1, None, &second, &tokens(74, 3)), SHORT - 256, "bigram {bigram}, {case}");
            let adopted = w.last_adopted.as_ref().expect("the hit was adopted");
            assert_eq!((adopted.length, adopted.full.len()), (SHORT - 256, 36), "bigram {bigram}, {case}");
            assert_eq!(w.cache.tree_tokens().0, held, "bigram {bigram}, {case}: nothing more went in");
            assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}, {case}");
            w.check();
        }
    }
}

/// The long prefix cache, on the same two paths as [`a_hit_stops_one_page_short_of_the_short_context`]
/// (a checkpoint of a 9,472-token prompt, a finish past 9,472 committed tokens): the pool adopts a
/// prefix up to the whole context, so a 12,000-token prompt sharing every committed token hits all
/// 37 pages of the short context (9,472) with either key, all of them short-region pages. Its
/// finish then puts its whole context into the tree, long-region pages included.
#[test]
fn with_the_long_prefix_cache_a_hit_takes_the_whole_short_context() {
    const SHORT: usize = crate::pro_geometry::SHORT_MAX_CONTEXT;
    for bigram in [false, true] {
        // Committed: 9,474 and 9,473 tokens, one more than a bigram key's 37th page needs.
        for (case, prompt_len, output_len) in [("checkpoint", SHORT, 3), ("finish", 9_000, SHORT - 9_000 + 2)] {
            let mut w = World::with_long_cache(bigram, LONG_TEST_PAGES);
            let prompt = tokens(71, prompt_len);
            let output = tokens(72, output_len);
            assert_eq!(w.serve(0, None, &prompt, &output), 0, "bigram {bigram}, {case}");
            assert_eq!(w.cache.tree_tokens().0, SHORT, "bigram {bigram}, {case}: the tree's Full tokens");
            let mut second = prompt.clone();
            second.extend_from_slice(&output[..output_len - 1]);
            second.extend_from_slice(&tokens(73, 12_000 - second.len()));
            assert_eq!(w.serve(1, None, &second, &tokens(74, 3)), SHORT, "bigram {bigram}, {case}");
            let adopted = w.last_adopted.as_ref().expect("the hit was adopted");
            assert_eq!((adopted.length, adopted.full.len()), (SHORT, 37), "bigram {bigram}, {case}");
            assert!(adopted.full.iter().all(|&page| page < 1184), "bigram {bigram}, {case}");
            // 12,002 committed tokens: 46 pages, the last 9 in the long region.
            assert_eq!(w.cache.tree_tokens().0, 46 * 256, "bigram {bigram}, {case}");
            assert_eq!(w.pages.long_available(), LONG_TEST_PAGES - 9, "bigram {bigram}, {case}");
            w.check();
        }
    }
}

/// The long prefix cache: a 20,000-token prompt goes into the tree whole at its checkpoint (78
/// pages, 41 of them long-region pages), and the next turn on another slot adopts all of it,
/// its book keeping the short pages first and the long ones after; tree and pools stay in step,
/// the long region included.
#[test]
fn a_long_prompt_checkpoints_whole_and_a_new_slot_adopts_all_of_it() {
    for bigram in [false, true] {
        let mut w = World::with_long_cache(bigram, LONG_TEST_PAGES);
        let prompt = tokens(51, 20_000);
        assert_eq!(w.serve(0, None, &prompt, &tokens(52, 2)), 0, "bigram {bigram}");
        let stats = w.cache.stats();
        assert_eq!((stats.checkpoints.checkpoints, stats.checkpoints.checkpoint_page_skips, stats.finish_skips),
                   (1, 0, 0), "bigram {bigram}: {stats:?}");
        assert_eq!(w.cache.tree_tokens().0, 19_968, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES - (78 - 37), "bigram {bigram}: the tree holds 41 long pages");
        let mut again = prompt.clone();
        again.extend_from_slice(&tokens(53, 300));
        assert_eq!(w.serve(1, None, &again, &tokens(54, 2)), 19_968, "bigram {bigram}");
        let adopted = w.last_adopted.clone().unwrap();
        assert_eq!((adopted.full.len(), adopted.swa_first, adopted.swa.len()), (78, 77, 1), "bigram {bigram}");
        assert!(adopted.full[..37].iter().all(|&page| page < 1184), "bigram {bigram}: short pages first");
        assert!(adopted.full[37..].iter().all(|&page| page >= 1184), "bigram {bigram}: then long pages");
        // The second turn's checkpoint adds its next whole page.
        assert_eq!(w.cache.tree_tokens().0, 20_224, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES - (79 - 37), "bigram {bigram}");
        assert_eq!(w.cache.stats().checkpoints.checkpoints, 2, "bigram {bigram}");
    }
}

/// The long prefix cache: a request that finishes past the short context (26,724 prompt tokens and
/// 300 output, cursor 27,023) no longer takes the finish's skip branch: its finish inserts its
/// whole path (105 pages, its live window on page 104), and a 30,000-token follow-up that
/// re-sends it hits all 26,880 positions. Without the switch the same request gives every long
/// page back and inserts nothing (see the test above).
#[test]
fn a_long_request_finished_past_the_short_context_goes_into_the_tree_whole() {
    for bigram in [false, true] {
        let mut w = World::with_long_cache(bigram, LONG_TEST_PAGES);
        let first = tokens(41, 26_724);
        let output = tokens(42, 300);
        assert_eq!(w.serve(0, None, &first, &output), 0, "bigram {bigram}");
        let stats = w.cache.stats();
        assert_eq!((stats.finish_skips, stats.checkpoints.finish_skip_pages, stats.checkpoints.checkpoint_page_skips),
                   (0, 0, 0), "bigram {bigram}: {stats:?}");
        assert_eq!(stats.checkpoints.checkpoints, 1, "bigram {bigram}");
        assert_eq!(w.cache.tree_tokens().0, 26_880, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES - (105 - 37), "bigram {bigram}");
        let mut second = first.clone();
        second.extend_from_slice(&output[..299]);
        second.extend_from_slice(&tokens(43, 30_000 - 27_023));
        assert_eq!(second.len(), 30_000);
        assert_eq!(w.serve(1, None, &second, &tokens(44, 2)), 26_880, "bigram {bigram}");
        assert_eq!(w.last_adopted.as_ref().unwrap().full.len(), 105, "bigram {bigram}");
        assert_eq!(w.cache.tree_tokens().0, 29_952, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES - (117 - 37), "bigram {bigram}");
    }
}

/// The short context's boundary. With the long prefix cache a prompt of 9,472 to 9,727 tokens
/// leaves a path of its whole pages (37 with token keys) and a longer follow-up hits all of it,
/// its next page a long-region one. Without it a checkpoint needs Full pages for the whole prompt
/// (the short region's 37 hold 9,472 positions), so only a 9,472-token prompt leaves a 37-page
/// path, and the follow-up's match stops below the short context (9,216): a 9,472-position hit
/// is one no slot of the short context could adopt.
#[test]
fn the_short_context_boundary_hits_whole_with_the_long_prefix_cache_and_below_it_without() {
    for long_tree in [false, true] {
        for bigram in [false, true] {
            for length in [9_472, 9_473, 9_727] {
                let case = format!("long_tree {long_tree} bigram {bigram} length {length}");
                let mut w = World::long_world(bigram, LONG_TEST_PAGES, long_tree);
                let first = tokens(61, length);
                // One output token, sampled and never written: the request ends at its prompt.
                assert_eq!(w.serve(0, None, &first, &tokens(62, 1)), 0, "{case}");
                let covered = (length - usize::from(bigram)) / 256 * 256;
                let path = if long_tree || length <= 9_472 { covered } else { 0 };
                assert_eq!(w.cache.tree_tokens().0, path, "{case}");
                let mut second = first.clone();
                second.extend_from_slice(&tokens(63, 2_000));
                let want = if long_tree { path } else { path.min(9_216) };
                assert_eq!(w.serve(1, None, &second, &tokens(64, 2)), want, "{case}");
                if want > 0 {
                    let adopted = w.last_adopted.clone().unwrap();
                    assert_eq!(adopted.full.len(), want / 256, "{case}");
                    assert!(adopted.full.iter().all(|&page| page < 1184), "{case}");
                }
                if !long_tree {
                    assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "{case}");
                }
            }
        }
    }
}

/// The long prefix cache under long-region pressure: with 64 long pages, one 20,000-token path in
/// the tree holds 41 of them; a second such prompt needs more than the 23 left, and the room
/// checks before its steps evict the first path for it. The second path then hits; the first
/// prompt again misses and takes the room back the same way. Tree and pools stay in step.
#[test]
fn the_tree_gives_its_long_pages_back_when_a_long_request_needs_them() {
    for bigram in [false, true] {
        let mut w = World::with_long_cache(bigram, 64);
        let (a, b) = (tokens(71, 20_000), tokens(72, 20_000));
        assert_eq!(w.serve(0, None, &a, &tokens(73, 2)), 0, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), 64 - 41, "bigram {bigram}");
        assert_eq!(w.cache.stats().long_evictions, 0, "bigram {bigram}");
        assert_eq!(w.serve(1, None, &b, &tokens(74, 2)), 0, "bigram {bigram}");
        let stats = w.cache.stats();
        assert!(stats.long_evictions >= 1 && stats.long_evicted_full_tokens >= 41 * 256, "bigram {bigram}: {stats:?}");
        assert_eq!(w.cache.tree_tokens().0, 19_968, "bigram {bigram}: only the second path is left");
        assert_eq!(w.serve(2, None, &b, &tokens(75, 2)), 19_968, "bigram {bigram}");
        assert_eq!(w.serve(3, None, &a, &tokens(76, 2)), 0, "bigram {bigram}: the first path was evicted");
        assert!(w.cache.stats().long_evictions > stats.long_evictions, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), 64 - 41, "bigram {bigram}");
    }
}

/// The long prefix cache with cancellations before the first prefill step: matches of a path
/// that runs into the long region are released as on the short context. A 12,000-token system
/// prompt and its question (47 pages, 10 of them long-region pages) go into the tree; questions
/// that branch inside its tombstoned window pin the branch point, and once one served past it,
/// the next ones hit the path past the short context (long-region pages included) and lock it.
/// Released unstarted, they drop their pins and locks: while the locks are held a room check for
/// a long request cannot take the path's long pages, once released it does, and every page goes
/// back once. A released key may be matched again.
#[test]
fn unstarted_requests_release_long_region_matches_with_the_long_prefix_cache() {
    const SHORT: usize = crate::pro_geometry::SHORT_MAX_CONTEXT;
    for bigram in [false, true] {
        let mut w = World::with_long_cache(bigram, 64);
        let system = tokens(41, 12_000);
        let ask = |seed: u32| {
            let mut prompt = system.clone();
            prompt.extend_from_slice(&tokens(seed, 120));
            prompt
        };
        assert_eq!(w.serve(0, None, &ask(42), &tokens(43, 80)), 0, "bigram {bigram}");
        assert!(w.pages.long_available() < 64, "bigram {bigram}: the tree holds long pages");
        for key in [90, 91] {
            assert_eq!(w.cache.admit(key, None, &ask(key as u32), &mut w.pages).unwrap().device_len, 0, "bigram {bigram}");
        }
        assert_eq!(w.pages.waiting_pins(), 2, "bigram {bigram}");
        for key in [90, 91] {
            w.cache.release_unstarted(key, &mut w.pages).unwrap();
        }
        assert_eq!(w.pages.waiting_pins(), 0, "bigram {bigram}");
        w.check();
        assert_eq!(w.serve(1, None, &ask(44), &tokens(45, 80)), 0, "bigram {bigram}");
        let hit = w.cache.admit(92, None, &ask(92), &mut w.pages).unwrap().device_len as usize;
        assert!(hit > SHORT && hit.is_multiple_of(256), "bigram {bigram}: a hit past the short context, {hit}");
        assert_eq!(w.cache.admit(93, None, &ask(93), &mut w.pages).unwrap().device_len as usize, hit, "bigram {bigram}");
        assert_eq!(w.cache.held_locks(), 2, "bigram {bigram}");
        // A request that needs the whole long region (a span of a request not resident here).
        let request = RequestId { epoch: EPOCH, ordinal: 99 };
        let slot = SlotId { owner: 0, index: 3, generation: w.generation[3] + 1 };
        let reach = (crate::pro_geometry::SHORT_TABLE_PAGES + 64) * 256 - crate::pro_geometry::LONG_LEDGER_MARGIN - crate::pro_geometry::LONG_EPISODE_ROWS;
        let spans = [crate::pro_schedule::SequenceSpan { request, slot, tokens: 0..2048, positions: reach - 2048..reach, sample: true }];
        assert_eq!(w.pages.long_shortfall(&spans), w.pages.long_tree_pages(), "bigram {bigram}");
        w.cache.ensure_room_for(&mut w.pages, 0, &spans).unwrap();
        let locked = w.pages.long_shortfall(&spans);
        assert!(locked > 0, "bigram {bigram}: the locked path keeps its long pages");
        assert!(w.cache.tree_tokens().0 >= hit, "bigram {bigram}");
        for key in [92, 93, 94] {
            w.cache.release_unstarted(key, &mut w.pages).unwrap();
        }
        assert_eq!(w.cache.held_locks(), 0, "bigram {bigram}");
        w.cache.ensure_room_for(&mut w.pages, 0, &spans).unwrap();
        assert_eq!(w.pages.long_shortfall(&spans), 0, "bigram {bigram}: released, the path gives them back");
        assert_eq!(w.pages.long_available(), 64, "bigram {bigram}");
        w.check();
        // The released keys are gone from the cache: a new match of one is accepted.
        assert_eq!(w.cache.admit(92, None, &ask(92), &mut w.pages).unwrap().device_len, 0, "bigram {bigram}");
        w.cache.release_unstarted(92, &mut w.pages).unwrap();
        w.check();
    }
}

impl World {
    /// The long geometry with the long prefix cache (`long_pages` long book pages) and a host tier
    /// over an in-memory copier, split as for a tree that holds long-region pages.
    fn with_long_host(bigram: bool, long_pages: usize) -> (Self, Arc<crate::pro_l2_backend::MemoryCopier>) {
        let pages = PagedKv::new(KvConfig {
            owner: 0, epoch: EPOCH, slots: crate::pro_geometry::SHORT_SLOTS,
            max_context: crate::pro_geometry::SHORT_MAX_CONTEXT, prefill_tokens_per_owner: 2048,
        })
        .unwrap()
        .with_long_region(long_pages)
        .unwrap()
        .with_prefix_cache()
        .unwrap()
        .with_long_prefix_cache()
        .unwrap();
        let totals = (pages.layout(CachePool::C4).pages as usize, pages.layout(CachePool::Swa).pages as usize);
        let memory = Arc::new(crate::pro_l2_backend::MemoryCopier::default());
        let host_bytes = 8 << 30;
        let tier = HostTier {
            spec: host_spec(),
            host_bytes,
            pages: host_spec().host_pages_long(host_bytes),
            copier: crate::pro_l2_backend::AnyCopier::new(Arc::clone(&memory)),
            disk: None,
        };
        (Self::with_cache(pages, ProPrefixCache::with_host_tier(bigram, tier).unwrap(), totals), memory)
    }

    /// Back every path up to the host, then empty the device tree.
    fn evict_to_host(&mut self) {
        self.cache.check_events(&mut self.pages).unwrap();
        self.cache.evict(1 << 20, &mut self.pages).unwrap();
        self.cache.check_events(&mut self.pages).unwrap();
        assert_eq!(self.cache.tree_tokens().0, 0, "nothing left on the device");
    }
}

/// The long prefix cache's allocator modes: a probe match's allocations are recorded and refused
/// and its free sizes keep the framework from evicting for it; an exact stock serves one
/// load-back of exactly its size, in the order lent, and nothing else.
#[test]
fn a_probe_records_its_load_and_an_exact_stock_serves_only_that_load() {
    use inferground_cache::hicache::{DeviceKvAllocator, SwaKvOps};
    let alloc = Arc::new(TreeAllocator::new());
    alloc.begin_probe();
    assert_eq!((alloc.available_size(), alloc.swa_available_size()), (PROBE_ROOM, PROBE_ROOM));
    assert!(alloc.alloc_full_only(3 * PAGE).is_none());
    assert_eq!(alloc.end_probe(), Some(3 * PAGE));
    assert_eq!(alloc.available_size(), 0, "a probe lends nothing");
    // A load with no Full part asks the SWA pool only; a match with nothing to load asks nothing.
    let hooks = alloc.swa_hooks();
    alloc.begin_probe();
    assert!((hooks.alloc)(PAGE).is_none());
    assert_eq!(alloc.end_probe(), Some(0));
    alloc.begin_probe();
    assert_eq!(alloc.end_probe(), None);
    // Exact: a load of another size gets nothing; the lent size comes in the lent order.
    alloc.lend_exact(vec![9, 4, 7], vec![2]);
    assert!(alloc.alloc_full_only(2 * PAGE).is_none());
    let taken: Vec<u32> = alloc.alloc_full_only(3 * PAGE).unwrap().to_vec().iter().step_by(PAGE).map(|&slot| slot / PAGE as u32).collect();
    assert_eq!(taken, [9, 4, 7]);
    assert_eq!(alloc.return_stock(), 0);
    // Returned, the stock is a plain one again: any size it holds.
    alloc.lend(vec![1, 2, 3], Vec::new());
    assert!(alloc.alloc_full_only(2 * PAGE).is_some());
    assert_eq!(alloc.return_stock(), 1);
}

/// `lend_for_load` lends by logical position: short-region ids below the short context, long-region
/// ids past it, the same id in C4 and C128, in logical order. Short of long pages it lends nothing;
/// what it lent goes back through the tree's frees.
#[test]
fn lend_for_load_takes_each_page_from_the_region_its_position_needs() {
    let mut pages = PagedKv::new(KvConfig {
        owner: 0, epoch: EPOCH, slots: crate::pro_geometry::SHORT_SLOTS,
        max_context: crate::pro_geometry::SHORT_MAX_CONTEXT, prefill_tokens_per_owner: 2048,
    })
    .unwrap()
    .with_long_region(8)
    .unwrap()
    .with_prefix_cache()
    .unwrap()
    .with_long_prefix_cache()
    .unwrap();
    let short = pages.short_region_pages(CachePool::C4) as u32;
    let (before, long_before) = (pages.available(), pages.long_available());
    assert_eq!(long_before, 8);
    assert_eq!(pages.load_region_pages(30, 10), (7, 3));
    assert_eq!(pages.load_region_pages(40, 2), (0, 2));
    let (full, swa) = pages.lend_for_load(30, 10, 2).unwrap();
    assert_eq!((full.len(), swa.len()), (10, 2));
    assert!(full[..7].iter().all(|&page| page < short) && full[7..].iter().all(|&page| page >= short), "{full:?}");
    let lent = pages.available();
    assert_eq!((lent.c4, lent.c128, lent.swa), (before.c4 - 7, before.c128 - 7, before.swa - 2));
    assert_eq!(pages.long_available(), 5);
    assert!(matches!(pages.lend_for_load(37, 6, 2), Err(crate::pro_paged_kv::PagedKvError::Exhausted(_))));
    let refused = pages.available();
    assert_eq!(((refused.c4, refused.swa), pages.long_available()), ((lent.c4, lent.swa), 5), "a refusal lends nothing");
    pages.absorb_tree_frees(full.into_iter().map(TreePage::Full).chain(swa.into_iter().map(TreePage::Swa))).unwrap();
    let after = pages.available();
    assert_eq!(((after.c4, after.c128, after.swa), pages.long_available()), ((before.c4, before.c128, before.swa), 8));
}

/// The long prefix cache with a host tier: a 20,000-token path (78 pages, 41 of them long-region
/// pages) evicted from the device comes back from the host whole. The load's pages are lent by
/// position, 37 short-region pages then 41 long-region ones, so the adopted book keeps the short
/// pages first, and every pool of the prefix holds the bytes its backups wrote.
#[test]
fn a_long_path_evicted_to_the_host_loads_back_into_both_regions() {
    for bigram in [false, true] {
        let (mut w, memory) = World::with_long_host(bigram, LONG_TEST_PAGES);
        let short = w.pages.short_region_pages(CachePool::C4) as u32;
        let prompt = tokens(81, 20_000);
        assert_eq!(w.serve(0, None, &prompt, &tokens(82, 2)), 0, "bigram {bigram}");
        assert_eq!(w.cache.tree_tokens().0, 19_968, "bigram {bigram}");
        w.evict_to_host();
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}");
        w.check();
        let mut again = prompt.clone();
        again.extend_from_slice(&tokens(83, 300));
        assert_eq!((w.serve(1, None, &again, &tokens(84, 2)), w.last_host), (19_968, 19_968), "bigram {bigram}");
        let adopted = w.last_adopted.clone().unwrap();
        assert_eq!(adopted.full.len(), 78, "bigram {bigram}");
        assert!(adopted.full[..37].iter().all(|&page| page < short), "bigram {bigram}: short pages first");
        assert!(adopted.full[37..].iter().all(|&page| page >= short), "bigram {bigram}: then long pages");
        let loads = w.cache.stats().loads;
        assert_eq!((loads.load_starts, loads.probes, loads.lent_short_pages, loads.lent_long_pages, loads.no_room, loads.probe_mismatches),
                   (1, 1, 37, 41, 0, 0), "bigram {bigram}: {loads:?}");
        assert_loaded_back(&memory, &adopted.full, &adopted.swa);
    }
}

/// The long prefix cache with a host tier, a load that starts inside the short region: a
/// 4,900-token prompt's 19 pages stay on the device while the 20,000-token path through them lost
/// its other 59 pages to the host. The load takes 18 short-region pages, then 41 long-region ones.
#[test]
fn a_load_back_across_the_short_context_takes_each_page_from_its_region() {
    for bigram in [false, true] {
        let (mut w, memory) = World::with_long_host(bigram, LONG_TEST_PAGES);
        let short = w.pages.short_region_pages(CachePool::C4) as u32;
        let prompt = tokens(91, 20_000);
        assert_eq!(w.serve(0, None, &prompt[..4_900], &tokens(92, 2)), 0, "bigram {bigram}");
        assert_eq!(w.serve(1, None, &prompt, &tokens(93, 2)), 4_864, "bigram {bigram}");
        w.cache.check_events(&mut w.pages).unwrap();
        // The leaves are the long path's tail past the shared 19 pages (its window page a node of
        // its own): evicting the tail's 59 pages leaves the shared prefix.
        w.cache.evict(59 * 256, &mut w.pages).unwrap();
        w.cache.check_events(&mut w.pages).unwrap();
        assert_eq!(w.cache.tree_tokens().0, 4_864, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), LONG_TEST_PAGES, "bigram {bigram}");
        w.check();
        let mut again = prompt.clone();
        again.extend_from_slice(&tokens(94, 300));
        assert_eq!((w.serve(2, None, &again, &tokens(95, 2)), w.last_host), (19_968, 19_968 - 4_864), "bigram {bigram}");
        let adopted = w.last_adopted.clone().unwrap();
        assert_eq!(adopted.full.len(), 78, "bigram {bigram}");
        assert!(adopted.full[..37].iter().all(|&page| page < short), "bigram {bigram}: short pages first");
        assert!(adopted.full[37..].iter().all(|&page| page >= short), "bigram {bigram}: then long pages");
        let loads = w.cache.stats().loads;
        assert_eq!((loads.load_starts, loads.probes, loads.lent_short_pages, loads.lent_long_pages, loads.no_room, loads.probe_mismatches),
                   (1, 1, 18, 41, 0, 0), "bigram {bigram}: {loads:?}");
        assert_loaded_back(&memory, &adopted.full[19..], &adopted.swa);
    }
}

/// The long prefix cache with a host tier under long-region pressure (64 long pages): path A (41
/// long pages) went to the host and path B holds 41 long pages on the device, so A's load needs 18
/// more than the 23 free. While a request holds B the load has no room and A's request runs from
/// its device hit (none); once B is free the tree gives B's long pages back and A loads whole, and
/// B (backed up too) comes back the same way.
#[test]
fn a_load_back_takes_long_room_from_the_tree_or_runs_from_its_device_hit() {
    for bigram in [false, true] {
        let (mut w, _memory) = World::with_long_host(bigram, 64);
        let (a, b) = (tokens(101, 20_000), tokens(102, 20_000));
        let extend = |prompt: &[u32], seed: u32| {
            let mut longer = prompt.to_vec();
            longer.extend_from_slice(&tokens(seed, 300));
            longer
        };
        assert_eq!(w.serve(0, None, &a, &tokens(103, 2)), 0, "bigram {bigram}");
        w.evict_to_host();
        assert_eq!(w.serve(1, None, &b, &tokens(104, 2)), 0, "bigram {bigram}");
        assert_eq!(w.pages.long_available(), 64 - 41, "bigram {bigram}");
        assert_eq!(w.cache.admit(90, None, &extend(&b, 105), &mut w.pages).unwrap().device_len, 19_968, "bigram {bigram}");
        let hit = w.cache.admit(91, None, &extend(&a, 106), &mut w.pages).unwrap();
        assert_eq!((hit.device_len, hit.host_len), (0, 0), "bigram {bigram}: no room while B is held");
        let loads = w.cache.stats().loads;
        assert_eq!((loads.probes, loads.no_room, loads.lent_long_pages), (1, 1, 0), "bigram {bigram}: {loads:?}");
        assert_eq!(w.pages.long_available(), 64 - 41, "bigram {bigram}: a refused load lends nothing");
        for key in [90, 91] {
            w.cache.release_unstarted(key, &mut w.pages).unwrap();
        }
        w.cache.check_events(&mut w.pages).unwrap();
        w.check();
        assert_eq!((w.serve(2, None, &extend(&a, 107), &tokens(108, 2)), w.last_host), (19_968, 19_968), "bigram {bigram}");
        let loads = w.cache.stats().loads;
        assert_eq!((loads.probes, loads.no_room, loads.lent_long_pages, loads.probe_mismatches), (2, 1, 41, 0), "bigram {bigram}: {loads:?}");
        assert!(loads.room_evicted_full_tokens >= 18 * 256, "bigram {bigram}: {loads:?}");
        w.cache.check_events(&mut w.pages).unwrap();
        assert_eq!((w.serve(3, None, &extend(&b, 109), &tokens(110, 2)), w.last_host), (19_968, 19_968), "bigram {bigram}");
        let loads = w.cache.stats().loads;
        assert_eq!((loads.probes, loads.lent_long_pages, loads.probe_mismatches), (3, 82, 0), "bigram {bigram}: {loads:?}");
    }
}

/// The long prefix cache with a host tier, a load that needs the pages of a request that has just
/// finished: path A went to the host, path B fills the long region and finished while its host
/// copies are in flight, which lock its whole path on the device. The load waits for the copies
/// (a fraction of a second) and then takes B's pages, alone or after another match of the same
/// wave; it does not give up the host's copy and leave the request to prefill the whole prompt.
/// Only copies that never land make it run from the device hit.
#[test]
fn a_load_back_waits_for_the_copies_that_lock_a_finished_path() {
    use std::sync::atomic::Ordering::SeqCst;
    let extend = |prompt: &[u32], seed: u32| {
        let mut longer = prompt.to_vec();
        longer.extend_from_slice(&tokens(seed, 300));
        longer
    };
    for (bigram, wave) in [(false, false), (true, false), (false, true)] {
        let (mut w, memory) = World::with_long_host(bigram, 64);
        let (a, b, c) = (tokens(501, 20_000), tokens(502, 20_000), tokens(503, 1_000));
        assert_eq!(w.serve(0, None, &a, &tokens(504, 2)), 0);
        assert_eq!(w.serve(0, None, &c, &tokens(505, 2)), 0);
        w.evict_to_host();
        memory.hold.store(true, SeqCst);
        assert_eq!(w.serve(1, None, &b, &tokens(506, 2)), 0);
        assert!(w.cache.pending_write_throughs() > 0, "B's copies are in flight");
        assert_eq!(w.pages.long_available(), 64 - 41, "A's load needs 41 long pages");
        let landing = {
            let memory = Arc::clone(&memory);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                memory.hold.store(false, SeqCst);
            })
        };
        if wave {
            w.cache.begin_match_wave();
            assert_eq!(w.cache.admit(90, None, &extend(&c, 507), &mut w.pages).unwrap().host_len, 768);
        }
        let hit = w.cache.admit(91, None, &extend(&a, 508), &mut w.pages).unwrap();
        landing.join().unwrap();
        assert_eq!((hit.device_len, hit.host_len), (0, 19_968), "bigram {bigram} wave {wave}: A comes back whole");
        if wave {
            w.cache.finish_match_wave().unwrap();
        }
        let loads = w.cache.stats().loads;
        assert_eq!((loads.no_room, loads.lent_long_pages, loads.probe_mismatches), (0, 41, 0), "bigram {bigram} wave {wave}: {loads:?}");
    }
    let (mut w, memory) = World::with_long_host(false, 64);
    let (a, b) = (tokens(511, 20_000), tokens(512, 20_000));
    w.serve(0, None, &a, &tokens(513, 2));
    w.evict_to_host();
    memory.hold.store(true, SeqCst);
    w.serve(1, None, &b, &tokens(514, 2));
    let started = std::time::Instant::now();
    let hit = w.cache.admit(91, None, &extend(&a, 515), &mut w.pages).unwrap();
    assert_eq!((hit.device_len, hit.host_len), (0, 0), "no room while the copies are held");
    assert!(started.elapsed() >= LONG_ROOM_WAIT, "it waited for the copies");
    assert_eq!((w.cache.stats().loads.no_room, w.pages.long_available()), (1, 64 - 41), "a refused load lends nothing");
    memory.hold.store(false, SeqCst);
}

/// Host tier: five prompts evicted to the host. Matched one at a time, each match issues its own
/// load-back and the framework's three load-back slots stay busy until the next step's event
/// check, so the fourth and fifth requests run from their device hits (none). Matched as one wave,
/// all five load, with one merged copy.
#[test]
fn a_wave_of_matches_loads_every_host_hit_with_one_copy() {
    let prompts: Vec<Vec<u32>> = (0..5).map(|k| tokens(301 + k, 1000)).collect();
    let extend = |prompt: &[u32], seed: u32| {
        let mut longer = prompt.to_vec();
        longer.extend_from_slice(&tokens(seed, 50));
        longer
    };
    for wave in [false, true] {
        let (mut w, _memory) = World::with_host(false, 8 << 30);
        for (k, prompt) in prompts.iter().enumerate() {
            assert_eq!(w.serve(k % 4, None, prompt, &tokens(310 + k as u32, 2)), 0, "wave {wave}");
        }
        w.evict_to_host();
        w.check();
        let before = w.cache.stats().loads;
        if wave {
            w.cache.begin_match_wave();
        }
        let hosted: Vec<usize> = (0..5u64)
            .map(|k| w.cache.admit(400 + k, None, &extend(&prompts[k as usize], 320 + k as u32), &mut w.pages).unwrap().host_len as usize)
            .collect();
        w.cache.finish_match_wave().unwrap();
        let loads = w.cache.stats().loads;
        if wave {
            assert_eq!(hosted, [768; 5]);
            assert_eq!((loads.load_starts - before.load_starts, loads.no_slot_matches - before.no_slot_matches), (1, 0));
        } else {
            assert_eq!(hosted, [768, 768, 768, 0, 0]);
            assert_eq!((loads.load_starts - before.load_starts, loads.no_slot_matches - before.no_slot_matches), (3, 2));
        }
        for k in 0..5 {
            w.cache.release_unstarted(400 + k, &mut w.pages).unwrap();
        }
        w.cache.check_events(&mut w.pages).unwrap();
        w.check();
        // The loaded prefixes stay in the device tree and hit from it.
        let again = extend(&prompts[0], 330);
        assert_eq!((w.serve(0, None, &again, &tokens(331, 2)), w.last_host), (768, 0), "wave {wave}");
    }
}

/// The long prefix cache with a host tier, a needle-in-a-haystack check's order of requests on
/// one prompt (scaled to 20,000 tokens): questions of 25 and 27 tokens after it; hits from the
/// device, then from the host after each device flush; then three rounds of a device flush, the prompt's first 16,384
/// tokens with a question (its head), and the whole prompt again, whose hit is then the head on
/// the device and the rest from the host. With bigram keys the head's last page (its key holds
/// the question's first token) is not the whole prompt's: the third round's head loads its 64
/// pages through the second round's last page, so the whole prompt finds 63 of its pages on the
/// device with no window at their end. Its device hit is then 0 and its load starts at page 63,
/// past the short context: pages lent as if it started at 0 were short ones at long positions.
#[test]
fn rounds_of_a_head_then_the_whole_prompt_keep_tree_and_pool_in_step() {
    for bigram in [false, true] {
        let (mut w, memory) = World::with_long_host(bigram, LONG_TEST_PAGES);
        let base = tokens(501, 20_000);
        // The questions share their first 12 tokens, as the check's ("Question: What is the secret
        // number of the <name>?").
        let ask = |prompt: &[u32], k: u32| {
            let mut asked = prompt.to_vec();
            asked.extend_from_slice(&tokens(509, 12));
            asked.extend_from_slice(&tokens(510 + k, if k == 3 { 15 } else { 13 }));
            asked
        };
        let mut seed = 520;
        let mut out = || {
            seed += 1;
            tokens(seed, 8)
        };
        let serve = |w: &mut World, slot: usize, prompt: &[u32], out: Vec<u32>| {
            let hit = w.serve(slot, None, prompt, &out);
            w.cache.check_events(&mut w.pages).unwrap();
            w.check();
            (hit, w.last_host)
        };
        assert_eq!(serve(&mut w, 0, &ask(&base, 1), out()), (0, 0), "bigram {bigram}: prime");
        for k in 1..=3 {
            assert_eq!(serve(&mut w, 1, &ask(&base, k), out()), (19_968, 0), "bigram {bigram}: hot_dev q{k}");
        }
        for k in 1..=3 {
            w.evict_to_host();
            assert_eq!(serve(&mut w, 2, &ask(&base, k), out()), (19_968, 19_968), "bigram {bigram}: hot_host q{k}");
        }
        // (head hit, whole hit) per round, each as (all, from the host). The library counts every
        // page past the device hit as the host's, also the ones already on the device.
        let rounds = if bigram {
            [((0, 0), (19_968, 3_840)), ((16_128, 16_128), (19_968, 3_840)), ((16_384, 16_384), (19_968, 19_968))]
        } else {
            [((0, 0), (19_968, 3_584)), ((16_384, 16_384), (19_968, 3_584)), ((16_384, 16_384), (19_968, 3_584))]
        };
        for (k, (head, whole)) in (1..=3).zip(rounds) {
            w.evict_to_host();
            assert_eq!(serve(&mut w, 3, &ask(&base[..16_384], k), out()), head, "bigram {bigram}: head q{k}");
            assert_eq!(serve(&mut w, 0, &ask(&base, k), out()), whole, "bigram {bigram}: hot_mixed q{k}");
        }
        let prefix = w.last_adopted.clone().expect("the last hit was adopted");
        assert_loaded_back(&memory, &prefix.full, &prefix.swa);
        let loads = w.cache.stats().loads;
        assert_eq!((loads.late_starts, loads.probe_mismatches), (u64::from(bigram), 0), "bigram {bigram}");
    }
}

/// The long prefix cache with a host tier, a load that starts past the device hit: after the
/// rounds above the prompt's head is on the device with a window at its own end only, so the
/// whole prompt's device hit is 0 and the probe's lock holds none of the head's pages. The other
/// path has just finished and its host copies lock it, so the head is all that could be evicted
/// for the rest, and the load would grow by as much. Making room spares the load's own path, as
/// SGLang does, and waits for the copies: the load stays the 15 pages the head lacks.
#[test]
fn room_for_a_load_never_comes_from_its_own_path() {
    use std::sync::atomic::Ordering::SeqCst;
    let (mut w, memory) = World::with_long_host(true, 64);
    let base = tokens(601, 20_000);
    let ask = |prompt: &[u32], k: u32| {
        let mut asked = prompt.to_vec();
        asked.extend_from_slice(&tokens(609, 12));
        asked.extend_from_slice(&tokens(610 + k, 13));
        asked
    };
    assert_eq!(w.serve(0, None, &ask(&base, 0), &tokens(620, 2)), 0);
    for k in 1..=3 {
        w.cache.check_events(&mut w.pages).unwrap();
        w.evict_to_host();
        w.serve(1, None, &ask(&base[..16_384], k), &tokens(620 + 2 * k, 2));
        if k < 3 {
            w.serve(2, None, &ask(&base, k), &tokens(621 + 2 * k, 2));
        }
    }
    w.cache.check_events(&mut w.pages).unwrap();
    memory.hold.store(true, SeqCst);
    assert_eq!(w.serve(2, None, &tokens(630, 17_000), &tokens(631, 2)), 0);
    assert!(w.cache.pending_write_throughs() > 0, "the other path's copies are in flight");
    let before = w.cache.stats().loads;
    assert!(w.pages.long_available() < 14, "{} long pages free", w.pages.long_available());
    let landing = {
        let memory = Arc::clone(&memory);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            memory.hold.store(false, SeqCst);
        })
    };
    let hit = (w.serve(3, None, &ask(&base, 3), &tokens(632, 2)), w.last_host);
    landing.join().unwrap();
    let loads = w.cache.stats().loads;
    assert_eq!(hit, (19_968, 19_968), "the whole prompt comes back: {loads:?}");
    assert_eq!(loads.lent_long_pages - before.lent_long_pages, 15, "{loads:?}");
    assert_eq!((loads.late_starts - before.late_starts, loads.probe_mismatches - before.probe_mismatches), (1, 0), "{loads:?}");
    let prefix = w.last_adopted.clone().expect("the hit was adopted");
    assert_loaded_back(&memory, &prefix.full, &prefix.swa);
    w.cache.check_events(&mut w.pages).unwrap();
    w.check();
}

/// A seeded generator for [`interleave`] (splitmix64), so a failing seed replays.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

/// One request of [`interleave`], from its admission to its retirement.
struct Flight {
    request: RequestId,
    slot: SlotId,
    prompt: Vec<u32>,
    output: Vec<u32>,
    /// The next position its steps write; `None` before its first step (not resident yet).
    at: Option<usize>,
    /// Its next step is its first with a fresh slot (no prefix adopted).
    fresh: usize,
}

/// What [`interleave`] ran into, summed over the runs, so the test shows it took every path.
#[derive(Default, Debug)]
struct Paths {
    device_hits: usize,
    host_hits: usize,
    mixed_hits: usize,
    late_starts: u64,
    probe_mismatches: u64,
    finished: usize,
    cancelled_unstarted: usize,
    cancelled_started: usize,
    declined: usize,
    evictions: usize,
    flushes: usize,
}

const INTERLEAVE_SLOTS: usize = 4;

impl World {
    fn span(flight: &Flight, positions: std::ops::Range<usize>) -> crate::pro_schedule::SequenceSpan {
        crate::pro_schedule::SequenceSpan {
            request: flight.request, slot: flight.slot, tokens: 0..positions.len(), positions, sample: true,
        }
    }

    /// One step of `flight`: its first step adopts its prefix, then prefill chunks of up to 2048
    /// rows (the last one checkpoints the prompt), then decode rows; with `others`, the decoding
    /// flights among them decode in the same step. Returns whether `flight` is done (every row
    /// written, ready to finish).
    fn advance(&mut self, flight: &mut Flight, others: &mut [&mut Flight]) -> bool {
        let at = match flight.at {
            Some(at) => at,
            None => {
                let at = match self.cache.take_adoption(flight.request.ordinal) {
                    Some(prefix) => {
                        self.pages.adopt(flight.request, flight.slot, &prefix).unwrap();
                        prefix.length
                    }
                    None => {
                        flight.fresh = 1;
                        0
                    }
                };
                flight.at = Some(at);
                at
            }
        };
        let rows_end = flight.prompt.len() + flight.output.len().saturating_sub(1);
        if at < flight.prompt.len() {
            let end = (at + 2048).min(flight.prompt.len());
            self.cache.ensure_room_for(&mut self.pages, flight.fresh, &[Self::span(flight, at..end)]).unwrap();
            flight.fresh = 0;
            self.ordinal += 1;
            self.pages.test_step(self.ordinal, Phase::Prefill, &[(flight.request, flight.slot, at..end)]).unwrap();
            flight.at = Some(end);
            if end == flight.prompt.len() {
                for logical in 0..end / 256 {
                    self.pages.mark_state_rows(flight.request, logical).unwrap();
                }
                self.cache.checkpoint_ready(&mut self.pages).unwrap();
            }
        } else if at < rows_end {
            let mut decoding: Vec<&mut Flight> = vec![flight];
            for other in others.iter_mut() {
                let Some(at) = other.at else { continue };
                if at >= other.prompt.len() && at < other.prompt.len() + other.output.len().saturating_sub(1) {
                    decoding.push(&mut **other);
                }
            }
            let spans: Vec<_> = decoding.iter().map(|f| Self::span(f, f.at.unwrap()..f.at.unwrap() + 1)).collect();
            self.cache.ensure_room_for(&mut self.pages, 0, &spans).unwrap();
            self.ordinal += 1;
            let steps: Vec<_> = spans.iter().map(|s| (s.request, s.slot, s.positions.clone())).collect();
            self.pages.test_step(self.ordinal, Phase::Decode, &steps).unwrap();
            for f in decoding {
                let at = f.at.unwrap() + 1;
                f.at = Some(at);
                if at.is_multiple_of(256) {
                    self.pages.mark_state_rows(f.request, at / 256 - 1).unwrap();
                }
            }
        }
        flight.at == Some(rows_end)
    }

    /// Retire a done `flight` into the tree with its committed tokens; returns them.
    fn land(&mut self, flight: Flight) -> Vec<u32> {
        let retired = self.pages.retire_to_tree(flight.request, flight.slot).unwrap();
        let mut tokens = flight.prompt.clone();
        tokens.extend_from_slice(&flight.output[..flight.output.len().saturating_sub(1)]);
        self.cache.finish(flight.request.ordinal, None, &tokens, flight.prompt.len(), retired, &mut self.pages).unwrap();
        tokens
    }

    /// Cancel `flight`: before its first step the match goes; after it, its pages too.
    fn cancel(&mut self, flight: Flight) -> bool {
        if flight.at.is_none() {
            self.cache.release_unstarted(flight.request.ordinal, &mut self.pages).unwrap();
            return false;
        }
        let retired = self.pages.retire_to_tree(flight.request, flight.slot).unwrap();
        self.cache.release(flight.request.ordinal, Some(&retired), &mut self.pages).unwrap();
        true
    }
}

/// One seeded run of [`random_interleavings_keep_tree_requests_and_pool_in_step`], with or
/// without a host tier.
fn interleave(bigram: bool, host: bool, seed: u64, steps: usize, paths: &mut Paths) {
    let mut w = if host { World::with_long_host(bigram, 256).0 } else { World::with_long_cache(bigram, 256) };
    let mut dice = Dice(seed ^ (u64::from(bigram) << 32));
    let docs = [tokens(601, 20_000), tokens(602, 12_000)];
    // Finished conversations a later prompt continues.
    let mut threads: Vec<Vec<u32>> = Vec::new();
    let mut flights: Vec<Flight> = Vec::new();
    let question = |dice: &mut Dice| {
        let mut asked = tokens(509, 12);
        asked.extend_from_slice(&tokens(700 + dice.below(40) as u32, 10 + dice.below(8)));
        asked
    };
    let short_end = crate::pro_geometry::SHORT_TABLE_PAGES * 256;
    for step in 0..steps {
        let context = format!("bigram {bigram} seed {seed} step {step}");
        match dice.below(100) {
            // Admit one to three requests, as one wave of matches or one by one.
            0..=27 if flights.len() < INTERLEAVE_SLOTS => {
                let wave = dice.chance(50);
                if wave {
                    w.cache.begin_match_wave();
                }
                for _ in 0..1 + dice.below(INTERLEAVE_SLOTS - flights.len()).min(2) {
                    let doc = &docs[dice.below(2)];
                    let mut prompt = match dice.below(6) {
                        0 | 1 => doc.clone(),
                        2 => doc[..16_384.min(doc.len())].to_vec(),
                        // Around the end of the short context.
                        3 => doc[..short_end - 256 + 256 * dice.below(3) + dice.below(2) * dice.below(256)].to_vec(),
                        4 => doc[..(256 * (8 + dice.below(doc.len() / 256 - 8)) + dice.below(256)).min(doc.len())].to_vec(),
                        _ => match threads.len() {
                            0 => doc.clone(),
                            n => threads[dice.below(n)].clone(),
                        },
                    };
                    prompt.extend(question(&mut dice));
                    // Mostly short replies; some decode past a page boundary.
                    let output = tokens(900 + step as u32, 2 + if dice.chance(15) { dice.below(300) } else { dice.below(12) });
                    let index = (0..INTERLEAVE_SLOTS).find(|&i| flights.iter().all(|f| f.slot.index != i)).unwrap();
                    w.generation[index] += 1;
                    let request = RequestId { epoch: EPOCH, ordinal: w.next_request };
                    w.next_request += 1;
                    let hit = w.cache.admit(request.ordinal, None, &prompt, &mut w.pages).unwrap();
                    match (hit.device_len, hit.host_len) {
                        (0, 0) => {}
                        (_, 0) => paths.device_hits += 1,
                        (0, _) => paths.host_hits += 1,
                        _ => paths.mixed_hits += 1,
                    }
                    let slot = SlotId { owner: 0, index, generation: w.generation[index] };
                    flights.push(Flight { request, slot, prompt, output, at: None, fresh: 0 });
                }
                if wave {
                    w.cache.finish_match_wave().unwrap();
                }
            }
            // A step of one request (decode steps take every decoding request along half the
            // time), or its retirement once every row is written.
            28..=64 if !flights.is_empty() => {
                let pick = dice.below(flights.len());
                let mut flight = flights.swap_remove(pick);
                let along = dice.chance(50);
                let mut others: Vec<&mut Flight> = if along { flights.iter_mut().collect() } else { Vec::new() };
                let done = flight.at == Some(flight.prompt.len() + flight.output.len().saturating_sub(1))
                    || w.advance(&mut flight, &mut others);
                if done && dice.chance(80) {
                    let tokens = w.land(flight);
                    paths.finished += 1;
                    if tokens.len() < 21_000 {
                        threads.push(tokens);
                    }
                } else {
                    flights.push(flight);
                }
            }
            // Cancel a request, started or not.
            65..=66 if !flights.is_empty() => {
                let flight = flights.swap_remove(dice.below(flights.len()));
                if w.cancel(flight) { paths.cancelled_started += 1 } else { paths.cancelled_unstarted += 1 }
            }
            // An unstarted request's scheduler does not use its hit.
            67..=69 => {
                if let Some(flight) = flights.iter().find(|f| f.at.is_none() && w.cache.adoption_length(f.request.ordinal) > 0) {
                    w.cache.decline_adoption(flight.request.ordinal, &mut w.pages).unwrap();
                    paths.declined += 1;
                }
            }
            // Evict part of the device tree, or all it can give.
            70..=82 => {
                let tokens = if dice.chance(25) { 1 << 20 } else { 256 * (1 + dice.below(60)) };
                w.cache.evict(tokens, &mut w.pages).unwrap();
                paths.evictions += 1;
            }
            // `/flush_cache?tier=device` with nothing in flight.
            83..=86 if flights.is_empty() => {
                w.cache.flush(true, false, &mut w.pages).unwrap();
                paths.flushes += 1;
            }
            // The worker's stage: retire finished copies.
            _ => w.cache.check_events(&mut w.pages).unwrap(),
        }
        w.check_in_flight();
        if flights.is_empty() {
            assert_eq!(w.cache.held_locks(), 0, "{context}");
        }
    }
    // Run every request left to its end, then nothing is held and every page is accounted for.
    while let Some(mut flight) = flights.pop() {
        while !w.advance(&mut flight, &mut []) {
            w.check_in_flight();
        }
        w.land(flight);
        paths.finished += 1;
        w.check_in_flight();
    }
    w.cache.check_events(&mut w.pages).unwrap();
    w.check();
    let loads = w.cache.stats().loads;
    paths.late_starts += loads.late_starts;
    paths.probe_mismatches += loads.probe_mismatches;
}

/// The long prefix cache with a host tier under random interleavings (seeded): up to four
/// requests in flight on prompts that share documents, heads of them around and past the short
/// context, a question prefix and earlier conversations, so matches hit from the device, from the
/// host, or both, and loads start at, before or past the short context. Each step admits (alone
/// or as a wave), runs a prefill chunk or decode rows, finishes, cancels a request before or after
/// its first step, declines a hit, evicts part or all of the device tree, flushes it, or retires
/// finished copies; after every step the pages add up ([`World::check_in_flight`]). The same
/// runs without a host tier take the device paths only.
#[test]
fn random_interleavings_keep_tree_requests_and_pool_in_step() {
    for host in [true, false] {
        let mut paths = Paths::default();
        for bigram in [false, true] {
            for seed in 0..8 {
                interleave(bigram, host, seed, 600, &mut paths);
            }
        }
        eprintln!("host tier {host}: {paths:?}");
        assert!(paths.device_hits > 0 && paths.finished > 0 && paths.evictions > 0 && paths.flushes > 0, "{paths:?}");
        assert!(paths.cancelled_unstarted > 0 && paths.cancelled_started > 0 && paths.declined > 0, "{paths:?}");
        if host {
            assert!(paths.host_hits > 0 && paths.mixed_hits > 0 && paths.late_starts > 0, "{paths:?}");
        } else {
            assert_eq!((paths.host_hits, paths.mixed_hits, paths.late_starts), (0, 0, 0), "{paths:?}");
        }
    }
}

/// Host tier: a finished prompt's write-through locks its tree pages until the copy lands. With
/// the copies held in flight, the finished prompts' pages can neither be evicted nor are they a
/// resident's: the planner's budget (the pool as if the tree held nothing) still counts them, so a
/// new request's first prefill step, after the worker's `ensure_room_for`, finds the free lists
/// short (`Exhausted`, the worker failing). The worker's eager check waits a bounded time for
/// the copies and, held for good, reports no room (the step is refused, a request retracted);
/// once they land the same step fits.
#[test]
fn a_write_through_in_flight_leaves_a_new_prefill_without_pages() {
    let (mut w, memory) = World::with_host(false, 8 << 30);
    memory.hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let prompt_len = 3840;
    let mut seed = 400;
    let mut failure = None;
    for attempt in 0..16 {
        seed += 2;
        let prompt = tokens(seed, prompt_len);
        let slot = attempt % 4;
        match w.try_first_prefill(slot, &prompt) {
            Ok(()) => w.finish_first_prefill(slot, &prompt),
            Err(error) => {
                failure = Some((attempt, error, slot, prompt));
                break;
            }
        }
    }
    let (attempt, error, slot, prompt) = failure.expect("the free lists run short while the copies are in flight");
    assert!(attempt > 0 && error.contains("Exhausted"), "attempt {attempt}: {error}");
    assert!(w.cache.pending_write_throughs() > 0, "the finished prompts' copies are in flight");
    // The worker's eager check (`check_eager_short_room`): with the copies held for good it waits
    // its bound, takes nothing and reports no room, so the step is refused instead of failing.
    let span = w.first_span(slot, &prompt);
    let need = |pages: &PagedKv| pages.short_step_need(std::slice::from_ref(&span), |_| 0);
    assert!(need(&w.pages).c4 > w.pages.available().c4, "the step lacks short pages");
    let free = w.pages.available();
    let started = std::time::Instant::now();
    assert!(!w.cache.short_room(&mut w.pages, &need).unwrap(), "no room while the copies are in flight");
    assert!(started.elapsed() >= std::time::Duration::from_secs(2), "it waited for the copies");
    assert_eq!(w.pages.available().c4, free.c4, "nothing taken");
    // The copies land while it waits: the tree's pages unlock, it evicts them, the step fits.
    let landing = {
        let memory = Arc::clone(&memory);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            memory.hold.store(false, std::sync::atomic::Ordering::SeqCst);
        })
    };
    assert!(w.cache.short_room(&mut w.pages, &need).unwrap(), "room once the copies landed");
    landing.join().unwrap();
    assert_eq!(w.cache.pending_write_throughs(), 0);
    w.retry_first_prefill(slot, &prompt).expect("the step fits once the copies landed");
}

impl World {
    /// A new request's first prefill chunk as the worker prepares it: admit (no hit: the prompt
    /// is new), `ensure_room_for` with the request fresh, then the step. The step's error, if any.
    fn try_first_prefill(&mut self, slot: usize, prompt: &[u32]) -> std::result::Result<(), String> {
        let key = self.next_request;
        let hit = self.cache.admit(key, None, prompt, &mut self.pages).unwrap();
        assert_eq!(hit.device_len + hit.host_len, 0, "a new prompt");
        self.retry_first_prefill(slot, prompt)
    }

    /// The first prefill chunk's span of the next request on `slot`.
    fn first_span(&self, slot: usize, prompt: &[u32]) -> crate::pro_schedule::SequenceSpan {
        let request = RequestId { epoch: EPOCH, ordinal: self.next_request };
        let slot = SlotId { owner: 0, index: slot, generation: self.generation[slot] + 1 };
        let end = prompt.len().min(2048);
        crate::pro_schedule::SequenceSpan { request, slot, tokens: 0..end, positions: 0..end, sample: true }
    }

    /// [`Self::try_first_prefill`] after the admission.
    fn retry_first_prefill(&mut self, slot: usize, prompt: &[u32]) -> std::result::Result<(), String> {
        let span = self.first_span(slot, prompt);
        let (request, slot_id, end) = (span.request, span.slot, span.positions.end);
        self.cache.ensure_room_for(&mut self.pages, 1, &[span]).map_err(|error| error.to_string())?;
        self.pages.test_step(self.ordinal + 1, Phase::Prefill, &[(request, slot_id, 0..end)]).map_err(|error| error.to_string())?;
        self.ordinal += 1;
        Ok(())
    }

    /// The rest of a request [`Self::try_first_prefill`] started: its other chunks, one output
    /// token, and its finish into the tree (whose write-through the test copier may hold).
    fn finish_first_prefill(&mut self, slot: usize, prompt: &[u32]) {
        let request = RequestId { epoch: EPOCH, ordinal: self.next_request };
        self.next_request += 1;
        self.generation[slot] += 1;
        let slot_id = SlotId { owner: 0, index: slot, generation: self.generation[slot] };
        let span = |positions: std::ops::Range<usize>| crate::pro_schedule::SequenceSpan {
            request, slot: slot_id, tokens: 0..positions.len(), positions, sample: true,
        };
        let mut at = prompt.len().min(2048);
        while at < prompt.len() {
            let end = (at + 2048).min(prompt.len());
            self.cache.ensure_room_for(&mut self.pages, 0, &[span(at..end)]).unwrap();
            self.ordinal += 1;
            self.pages.test_step(self.ordinal, Phase::Prefill, &[(request, slot_id, at..end)]).unwrap();
            at = end;
        }
        for logical in 0..prompt.len() / 256 {
            self.pages.mark_state_rows(request, logical).unwrap();
        }
        self.cache.checkpoint_ready(&mut self.pages).unwrap();
        let retired = self.pages.retire_to_tree(request, slot_id).unwrap();
        self.cache.finish(request.ordinal, None, prompt, prompt.len(), retired, &mut self.pages).unwrap();
        self.cache.check_events(&mut self.pages).unwrap();
    }
}

/// The pages `/metrics` calls in use, as vLLM's KV cache usage: a request's own, and the cached
/// ones it reads, once however many requests read them; cached pages nobody reads are not.
#[test]
fn cached_pages_nobody_reads_are_not_in_use() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        let used = |w: &World| w.pages.kv_pages_used(w.cache.evictable_pages());
        assert_eq!((used(&w), w.pages.kv_pages()), (0, w.totals.0), "bigram {bigram}");
        let text = tokens(61, 1100);
        w.serve(0, None, &text, &tokens(62, 2));
        assert_eq!(w.cache.tree_tokens().0, 1024, "bigram {bigram}: the tree holds four pages");
        assert_eq!(used(&w), 0, "bigram {bigram}: nobody reads them");
        // Two requests hit the four pages: in use, counted once.
        for key in [901, 902] {
            assert_eq!(w.cache.admit(key, None, &text, &mut w.pages).unwrap().device_len, 1024, "bigram {bigram}");
            assert_eq!(used(&w), 4, "bigram {bigram} request {key}");
        }
        w.cache.release_unstarted(901, &mut w.pages).unwrap();
        assert_eq!(used(&w), 4, "bigram {bigram}: the other still reads them");
        w.cache.release_unstarted(902, &mut w.pages).unwrap();
        assert_eq!(used(&w), 0, "bigram {bigram}");
        // Without a tree: a resident's own pages, until it retires.
        let mut pages = PagedKv::new(KvConfig { owner: 0, epoch: EPOCH, slots: 4, max_context: 4096, prefill_tokens_per_owner: 2048 }).unwrap();
        let (request, slot) = (RequestId { epoch: EPOCH, ordinal: 1 }, SlotId { owner: 0, index: 0, generation: 1 });
        pages.test_step(1, Phase::Prefill, &[(request, slot, 0..600)]).unwrap();
        assert_eq!(pages.kv_pages_used(0), 3);
        pages.retire(request, slot).unwrap();
        assert_eq!(pages.kv_pages_used(0), 0);
    }
}
