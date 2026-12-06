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
        // As the worker's stage does before every prepared step.
        // Chunked as the scheduler does (2048 prefill rows per owner and step).
        let mut fresh = fresh;
        let mut at = start;
        while at < prompt.len() {
            let end = (at + 2048).min(prompt.len());
            self.cache.ensure_room(&mut self.pages, fresh).unwrap();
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
            self.cache.ensure_room(&mut self.pages, 0).unwrap();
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

    /// Every Full and SWA page is free or in the tree once all requests retired.
    fn check(&mut self) {
        assert_eq!(self.cache.held_locks(), 0);
        let free = self.pages.available();
        assert_eq!(free.c4, free.c128, "C4 and C128 pages move together");
        let (full, swa) = match &mut self.cache.0 {
            // A write-through insert stays locked inside the tree until its
            // backup is acknowledged: count locked and evictable alike.
            Inner::Token(c) => {
                c.cache.sanity_check().unwrap();
                let (full, swa) = (c.cache.device_sizes(), c.cache.swa_sizes());
                (full.0 + full.1, swa.0 + swa.1)
            }
            Inner::Bigram(c) => {
                c.cache.sanity_check().unwrap();
                let (full, swa) = (c.cache.device_sizes(), c.cache.swa_sizes());
                (full.0 + full.1, swa.0 + swa.1)
            }
        };
        assert_eq!(full, (self.totals.0 - free.c4) * 256, "Full pages: tree vs pool");
        assert_eq!(swa, (self.totals.1 - free.swa) * 256, "SWA pages: tree vs pool");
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

/// MTP: a verify step writes the draft row, and when the request stops on the token that
/// draft carried (max_tokens, or a stop token among the accepted), the batcher's committed
/// tokens (prompt and outputs but the last) end one row before the KV cursor.
#[test]
fn a_finish_one_row_behind_the_cursor_after_an_accepted_draft() {
    for bigram in [false, true] {
        let mut w = World::new(bigram);
        let request = RequestId { epoch: EPOCH, ordinal: 960 };
        let slot = SlotId { owner: 0, index: 0, generation: 70 };
        let prompt = tokens(101, 1000);
        let outputs = tokens(102, 400);
        assert_eq!(w.cache.admit(960, None, &prompt, &mut w.pages).unwrap().device_len, 0);
        w.cache.ensure_room(&mut w.pages, 1).unwrap();
        w.ordinal += 1;
        w.pages.test_step(w.ordinal, Phase::Prefill, &[(request, slot, 0..prompt.len())]).unwrap();
        for logical in 0..prompt.len() / 256 {
            w.pages.mark_state_rows(request, logical).unwrap();
        }
        w.cache.checkpoint_ready(&mut w.pages).unwrap();
        // Rows for the prompt, every output but the last, and the last output once more as the
        // accepted draft of the final verify step: cursor = committed + 1.
        let committed = prompt.len() + outputs.len() - 1;
        w.decode_together(&[(request, slot)], prompt.len(), committed + 1 - prompt.len());
        for logical in prompt.len() / 256..(committed + 1) / 256 {
            w.pages.mark_state_rows(request, logical).unwrap();
        }
        let retired = w.pages.retire_to_tree(request, slot).unwrap();
        assert_eq!(retired.cursor, committed + 1);
        let mut done = prompt.clone();
        done.extend_from_slice(&outputs[..outputs.len() - 1]);
        w.cache.finish(960, None, &done, prompt.len(), retired, &mut w.pages).unwrap();
        let counts = w.cache.stats().checkpoints;
        assert_eq!((w.cache.stats().finish_skips, counts.finish_skip_cursor_ahead, counts.finish_ahead_inserts), (0, 0, 1),
                   "bigram {bigram}");
        w.check();
        // The next turn re-sends the whole reply: it hits the reply's last complete page
        // (1,399 committed positions: boundary 1280, its window 1152..1279 still live).
        let mut next = prompt.clone();
        next.extend_from_slice(&outputs);
        next.extend_from_slice(&tokens(103, 200));
        assert_eq!(w.serve(1, None, &next, &tokens(104, 8)), 1280, "the reply went in (bigram {bigram})");
    }
}

/// A cursor further ahead than one verify step's drafts is still bookkeeping the cache cannot
/// reconcile: freed without an insert, counted by reason.
#[test]
fn a_finish_further_behind_the_cursor_than_one_verify_step_is_skipped() {
    let mut w = World::new(false);
    let request = RequestId { epoch: EPOCH, ordinal: 970 };
    let slot = SlotId { owner: 0, index: 0, generation: 80 };
    let prompt = tokens(111, 600);
    let ahead = super::FINISH_DRAFT_ROWS + 1;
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
            device_full_pages: totals.0 as u64,
            device_swa_pages: totals.1 as u64,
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
    use crate::pro_l2_backend::MemoryCopier;
    use inferground_cache::Anchor;
    use inferground_cache::PoolRole;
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
    let host_values: std::collections::HashSet<u64> = memory.host.lock().unwrap().values().copied().collect();
    let device = memory.device.lock().unwrap();
    let mut checked = 0;
    for decl in host_spec().pools() {
        let pages: Vec<u32> = match decl.role {
            PoolRole::Primary(TreeComponent::Full) => continue,
            PoolRole::Primary(_) => prefix.swa.clone(),
            PoolRole::Sidecar(side) if side.anchor == Anchor::Swa => prefix.swa.clone(),
            PoolRole::Sidecar(_) => prefix.full.clone(),
        };
        for layer in 0..decl.layout.layers {
            for &page in &pages {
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
