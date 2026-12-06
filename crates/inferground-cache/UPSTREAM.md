# Upstream provenance and deviation ledger

`inferground-cache` ports parts of [SGLang](https://github.com/sgl-project/sglang)
(Apache License 2.0). Every ported file keeps the SGLang copyright notice and
names its upstream path and commit in its header.

## Baseline

| Item | Value |
|---|---|
| Upstream tag | `v0.5.22` |
| Commit | `baa9befa381511cd4d56f83980951e5a45fffc6d` |
| Why this commit | It is the release the reference runs use (`sglang==0.5.22`). Its `python/sglang/srt/mem_cache/`, `python/sglang/kernels/jit/csrc/kvcacheio/` and `python/sglang/srt/managers/cache_controller.py` are byte-identical to the installed 0.5.22 package, and the installed `rust_tree_core` extension contains all string literals unique to the v0.5.22 Rust sources and none of those unique to later sources. |

A newer checkout (`297e54fd`, `release/v0.5.23`) also exists locally. It is
**not** the baseline. Its differences from v0.5.22 in the ported areas:

| Area | Difference in 297e54fd | Effect on this port |
|---|---|---|
| `rust/sglang-radix-tree` core | ~2.5k changed lines outside the bindings: `CacheActions` type, external-linker offload, `preserve_full_ids`, reclaimable-length accounting, 64-bit hash words | Not taken; v0.5.22 behavior is the reference |
| `cpp_utils/hash_binding.cpp` | "wide" hashing for token ids above `u32::MAX` (0xff tag byte, 64-bit words) | None for real vocabularies: digests of token ids `<= u32::MAX` are unchanged |
| `sgl-model-gateway/src/policies/cache_aware.rs` | identical | — |
| `kernels/jit/csrc/kvcacheio/hicache.cuh` | identical | — |

## Ported: `rust/sglang-radix-tree` -> `src/radix/`

Files keep their upstream names and layout (`src/X` -> `src/radix/X`), and all
932 upstream unit tests are carried over unchanged apart from import paths.

| # | Deviation | Reason |
|---|---|---|
| R1 | `python_bindings.rs` (pyo3) and `torch_compat.h` dropped | No Python boundary; the controller calls the core directly |
| R2 | `tch::Tensor` replaced by `radix::tensor::Tensor`, a `u32`-backed 1-D/2-D index buffer with the same method names (`from_slice`, `narrow`, `cat`, `copy`, `shallow_clone`, `equal`, `fill_`, ...) | The crate takes no libtorch dependency. Aliasing (`narrow`/`shallow_clone` share storage, `copy` detaches), shape and kind tags are kept because upstream tests pin them. Values outside `0..=u32::MAX` panic at construction instead of being stored |
| R3 | `PoolName::DeepseekV4*` variants (13) replaced by `PoolName::Sidecar(u16)` | Framework code may not name models; the core never matches on those variants |
| R4 | Modules are `pub(crate)`; public API is re-exported from `lib.rs` | Upstream exposed them only to its bindings |
| R5 | `use crate::X` -> `use crate::radix::X`; `tch::` paths -> `crate::radix::tensor::` | Module move |
| R6 | `NodeArena::compute_node_hash_values`'s namespace seed extracted into `node::storage_namespace_seed` (same bytes) | Shared with the L3 page-key API |
| R8 | `commit_hicache_transfers` and its two siblings iterate per-component transfers in component-registry order (`ordered_comp_xfers_`) instead of std `HashMap` order | The Python reference iterates an insertion-ordered dict. A std `HashMap` iterates in a per-process random order, so ranks that each hold a tree copy could emit cache actions, and free pages, in different orders. Audit: every other hash-container walk in the core (child-map DFS, leaf sets, visited sets) only sums, checks or inspects, and `dfs_weight_order` already sorts; `tests/determinism.rs` checks that two tree copies agree |
| R7 | The split diagram in `CacheAction::ReplaceWriteThroughOnNodeSplit`'s doc comment is fenced as `text` | rustdoc compiled the indented block as a Rust doctest |

Python `PoolHitPolicy.BLOCK_GROUPS` exists in v0.5.22 `hicache_storage.py` but
not in the v0.5.22 Rust enum; the Rust enum is kept as is.

## Ported: `sgl-model-gateway/src/policies/{tree,cache_aware,utils}.rs` -> `src/router/`

`tree.rs` (approximate multi-tenant radix tree) is copied with its 40 tests;
the selection logic of `cache_aware.rs` and `PeriodicTask` from `utils.rs`
are ported into `router/mod.rs` with the five non-mesh policy tests. The
per-worker in-flight count (`core/worker.rs` `load_counter`,
`increment_load`/`decrement_load` at 784-800, `WorkerLoadGuard` at 1147-1175,
taken in `routers/http/router.rs:300-302` after selection and attached to the
response body at 647) is ported as the router's own per-rank count and
`RankLease`.

| # | Deviation | Reason |
|---|---|---|
| G1 | `dashmap` replaced by `router/dashmap.rs`, one `parking_lot::RwLock` per map with the same API subset (`entry`, `get`, `insert`, `remove`, `iter`, `contains_key`, `clone`) | `dashmap` is not in the offline crate set. `entry` still holds the write lock for its lifetime; `iter` walks a snapshot |
| G2 | `tracing::debug!` in `tree.rs` replaced by a no-op macro | No `tracing` dependency |
| G3 | CJK test literals in `tree.rs` written as `\u{..}` escapes | Repository rule: no CJK in code files. The compiled strings are identical |
| G4 | Workers -> DP ranks of one backend: one tree, tenants are rank numbers; `select_worker` is synchronous and takes per-rank health flags | The front end routes among the ranks of a single model; no URLs, pools or async runtime |
| G5 | Mesh synchronization dropped | Single front end |
| G6 | `RouteKey::Tokens` maps token ids to chars (identity below U+D800, shifted past the surrogates above) | Lets the same tree key by token ids when no prompt text exists |
| G7 | A non-empty `cache_salt` prefixes the key with `U+FFFF salt U+FFFF`; the prefix is excluded from the match rate | Requests with different salts never share backend cache, so they must not count as matching |
| G8 | `Tree::prefix_match_with_counts` refreshes the matched node's timestamp only for a tenant the node still holds (`entry().and_modify`), where upstream `insert`s | Upstream records the `"empty"` fallback as a tenant when a match ends on a tenantless node (the root before any insert reaches it), leaving a zero-size `"empty"` tenant that routing can later return (it then falls back to the first healthy rank); it can also re-add a tenant a concurrent `remove_tenant` just dropped. Found as an intermittent failure of upstream's `test_tree_structure_integrity_after_stress`; identical code in v0.5.22 and 297e54fd |
| G9 | Loads are the router's own in-flight counts, as upstream (`cache_aware` reads `Worker::load()`, which is that counter, never a backend report); but `select_rank` reads them, decides and raises the chosen rank's count under one lock and returns the unit as a `RankLease`, where upstream selects and then takes `WorkerLoadGuard` in a separate step. The prefix match runs before the lock even when the ranks are imbalanced, where upstream skips it | Upstream's two steps let concurrent requests decide on the same counts. The earlier port read a backend load snapshot, which lags requests routed but not yet queued: a 256-request burst over 8 ranks left one rank 1-3 requests ahead and about 3% slower end to end. Matching first keeps the lock short and changes no decision |
| G10 | `CacheAwareConfig::default()` is what upstream's Rust launcher deploys (`src/main.rs:153-171`: `--cache-threshold` 0.3, `--balance-abs-threshold` 64, `--balance-rel-threshold` 1.5, `--eviction-interval` 120 s, `--max-tree-size` 67108864; the Python launcher, `bindings/python/src/sglang_router/router_args.py:59-63`, differs only in a 60 s interval), not the struct defaults (`policies/mod.rs:106-116`: 0.5, 32, 1.1, 30 s, 10000), which upstream's unit tests use and the ported tests here keep | The struct defaults are test values. A tree key holds one character per token, so a 10000 cap kept about one 8k-token prompt per rank after each 30 s trim, and later requests for the trimmed prompts routed by load, back to the rank that held them with probability 1/8; worst-case tree text at 2^26 is that many characters per rank (3-4 bytes each for token keys), reached only by that much distinct prompt history. The other four fields were kept at the struct defaults until a same-machine A/B (O1, closed): with 8 DP ranks, C256, the same binary and both sets alternating, prompts sharing 40% of their text stayed on one rank per group with 0.3 (48/48 hits, 39.6% of prompt tokens cached) and spread over 3-4 ranks with 0.5 (12/48, 9.9%); exact rereads and the official throughput run did not separate them (cold 7,330 vs 7,332 tok/s; warm 13,013 vs 13,538, sd about 650, n=6 each). The wider balance gap (64 against 32 running slots per rank) is bounded by G11. Throughput figures of a DP-routed backend that sets no router keys, official ones included, recorded before these launcher values (0.3/64/1.5/120) became the defaults used the struct values (0.5/32/1.1/30); comparing a figure from before with one from after compares two router configurations. The router values a run used are in its `--print-config` and `/get_server_info` output. A backend that pins the struct values in its own defaults keeps them |
| G11 | `CacheAwareRouter::with_rank_capacity`: a prefix match does not pick a rank whose in-flight count has reached the backend's per-rank running limit while another healthy rank is below it; the least-loaded healthy rank is picked instead. Unset or 0 keeps upstream's rule, as does every healthy rank being full | Upstream's gateway does not know a worker's capacity (`cache_aware.rs` reads only `Worker::load()`), and its imbalance test (`max - min > balance_abs_threshold` and `max > min * balance_rel_threshold`) does not trip below a 32-request gap with the defaults. With 32 running slots per rank, one prompt sent 64 times at once went 33 requests to one rank before the test tripped and ended near 48/16, so 16 requests waited a whole batch; a 64-request wave split 33/31 put one request behind a full batch. The router here splits one backend whose per-rank limit is known, so a request past it queues while another rank has a free slot |
| G12 | A `cache_threshold` of 1.0 or more (or NaN) skips the tree: `select_rank` neither matches nor records the prompt, and no trim task runs; the choice is the least-loaded healthy rank, as upstream's with that threshold | No match rate exceeds such a threshold, so upstream's decisions are unchanged, but upstream still inserts every selected prompt. A backend that pins 1.0 to turn affinity off (least in-flight routing) then kept up to `max_tree_size` characters of distinct prompt history per rank (2^26, 3-4 bytes per token character: over 2 GB of front-end memory with 8 ranks) that no decision reads |
| G13 | `CacheAwareRouter::reassign` moves a request's in-flight unit to another rank and, with affinity on, records its prefix there; `Tree::prefer_tenant` (an addition to the copied tree) makes the prefix's node answer the new rank | A backend that moves a request after routing (to fill a free slot on another rank) left the load counted on the old rank and the prefix pointing there, so the next turn of that conversation went to a rank without its cache. Upstream's gateway never sees a worker hand a request on. `insert` on an existing node does not update the node's cached tenant (`last_tenant`), so without `prefer_tenant` the node keeps answering the old rank while it holds it; the old rank's entries stay until a trim |

## Ported: host-tier controller -> `src/hicache/`

| Upstream (v0.5.22) | Here |
|---|---|
| `pool_host/base.py` `HostKVCache` sizing, `clear`/`alloc`/`free` | `host_alloc.rs` |
| `managers/cache_controller.py` `LayerLoadingEvent`, `LayerDoneCounter` | `layer_done.rs` |
| `mem_cache/l2_transfer.py` `L2TransferEngine` | `l2.rs` |
| `cache_controller.py` `CacheOperation`, `HiCacheAck`, `write`/`start_writing`/`load`/`start_loading`/`evict_host`; `hybrid_cache_controller.py` side-pool overrides; `pool_host/group.py` `resolve_host_transfers`/`release_transfers` | `controller.rs` |

| # | Deviation | Reason |
|---|---|---|
| H1 | torch streams/events and the per-pool copy methods become the `L2Backend` trait; the model engine implements it | The crate links no CUDA library; a backend whose forward runs in other processes can implement it as a proxy |
| H2 | `record_stream` keep-alive becomes ownership: an ack holds its transfers' index buffers until it is popped | Same lifetime guarantee without a caching allocator |
| H3 | Shared host layout domains (`allocate_shared_host_transfers`, `acquire_layout`/`release_layout`) not ported | Used only by host pools that share one allocation domain; every pool here owns its allocator. Revisit if a model declares a shared layout |
| H4 | `io_backend` variants (`direct`, `kernel_ascend`) and the page-first write-back JIT path not ported; index placement is `L2Backend::prepare_transfer` | One kernel backend on B200 |
| H5 | `CacheOperation` ids count per controller, not per process | No shared class counter needed |
| H6 | The host free list compacts its consumed prefix | Upstream slices a torch tensor; a `Vec` needs explicit compaction |
| H8 | `L2TransferEngine` skips backend copies for pools with zero host layers | Upstream's logical anchor (`LogicalHostPool`) implements its copy methods as no-ops; skipping keeps backends from special-casing it |
| H7 | Ready-ack counts are exposed (`count_ready_*_acks`, `pop_*_ack`); the cross-rank MIN all-reduce stays with the caller | Rank agreement is the cache layer's job, as in `unified_radix_cache.py` |

## Ported: cache orchestration -> `src/cache.rs`

From `mem_cache/unified_radix_cache.py` (v0.5.22): `_match_tree`, `insert`,
`checkpoint_into_tree` (finished requests: `cache_finished`; a running
request after its prefill, upstream `checkpoint_kv_cache`: `cache_checkpoint`),
`lock`/`unlock`,
`evict_for_alloc`/`_evict_components` (Full), `_apply_cache_action`,
`_execute_and_commit_kv_backup`, the write-through bookkeeping,
`writing_check`, `flush_pending_backups`, `evict_host`; and the
`made_progress` glue of the dropped `python_bindings.rs`.

| # | Deviation | Reason |
|---|---|---|
| C1 | Wired: `Full` (with Full-anchored sidecars) with or without the `write_through` host tier (and the disk tier on top of it), and `Full + Swa` (paged window, Full- or Swa-anchored sidecars; or a per-request ring) with or without the `write_through` host tier; and `Full + State` (snapshots at node ends, upstream `MambaComponent`), also as `Full + Swa (ring) + State`, with or without the `write_through` host tier (a `PoolName::Mamba` host pool of one-slot pages whose device hooks allocate state slots). The disk tier attaches to `Full`, `Full + Swa` with a paged window and `Full + State` (see S6-S10); with a per-request ring, alone or with `State` (S8), and `write_back` (and with it the eviction-time component backups, which only write-back trees request) fail with `CacheError::Unsupported` | Each combination lands with its cache-level hooks; failing loudly beats running half-wired |
| C2 | Host hits are loaded back inside `match_prefix` (upstream: the scheduler calls `init_load_back` after the match); a host hit is reported only when its load-back was queued, and none is attempted while all three per-layer event sets are in flight (upstream gates admission on `has_free_load_back_slot`) | One admission call for every backend; a host hit is never promised without a queued load |
| C3 | Rank agreement is the `RankConsensus` hook, parameterized by group size; a group of one exchanges nothing | Upstream reduces over `get_dp_tp_group()`, which has one rank under DP attention |
| C4 | Device and host frees run in component order | std `HashMap` order differs per process (see R8) |
| C5 | Locks are `LockId` handles into a table owned by the cache; releasing an unknown or released lock is an error | Upstream keeps the receipt on the `Req`; the handle crosses the backend boundary instead |
| C6 | `cache_finished` returns `free_from` and the caller frees `slots[free_from..]` | Upstream writes the request's `req_to_token` row and frees through the scheduler; the page table belongs to the backend here |
| C8 | The SWA allocator surface the cache uses (`translate_swa_indices_for_transfer`, `set_full_to_swa_mapping`, `clear_full_to_swa_mapping`, `free_swa_segment`, `full_attn_allocator.alloc` (load-back destinations, as `HybridCacheController.load`), `full_attn_allocator.free_segment` / `free_full_segment`, `swa_available_size`) is the `SwaKvOps` trait, reached through `DeviceKvAllocator::swa_ops`; only the static-pool `_set_swa` path is ported. As upstream: insert duplicates (`FreeDeviceKV`) free both sides through `DeviceKvAllocator::free`, while the tree's Full device frees go to `free_full_only` and its SWA frees to `free_swa`. `free_swa` takes Full slots and frees their mapped SWA peers (upstream `allocator/swa.py:492-551`; the tree passes Full slots, `components/swa.py:693`), and `free_full_only` leaves the mapping alone (upstream `full_attn_allocator`, which does not own it), so one eviction may free the Full side before the SWA side | No unified virtual-to-physical SWA pool here |
| C9 | `swa_evicted_seqlen` and `swa_branching_seqlen` live in `RequestCacheState`; the backend advances `swa_evicted_seqlen` when it releases out-of-window SWA slots | Upstream keeps them on `Req` and frees out-of-window slots in `free_swa_out_of_window_slots`; the page table belongs to the backend here |
| C10 | Disk tier glue: `with_storage` attaches it; `write_backup_storage` runs per published fragment after its write-through ack and holds a host lock until the storage ack; `prefetch` / `poll_prefetch` / `cancel_prefetch` replace the scheduler's `prefetch_from_storage` / `check_prefetch_progress` / `release_aborted_request` calls, with stop policy `timeout` only (upstream default) | The scheduler loop belongs to the backend; the other stop policies (`best_effort`, `wait_complete`) are not used by any deployment here |
| C11 | Storage backup acks and their release go through `RankConsensus` like the other acks | Same reasoning as C3; a group of one exchanges nothing |
| C12 | Upstream's SWA pool entry reclaims on allocation failure through callbacks into the cache (`host_swa_evict_fn` = `evict_host(n, SWA)` with the whole request; `device_swa_evict_fn` = `_evict_swa_for_device_alloc`, the shortfall). Here the cache runs the same eviction before handing the transfer to the controller, under the same condition (`available < need`) | The controller is owned by the cache and cannot call back into it |
| C13 | The controller returns the side-pool transfers it resolved (`write_with_pools`, `load_with_pools`) and the cache copies their host / device indices back onto the tree's component transfers | Upstream fills the caller's shared `PoolTransfer` objects in place |
| C14 | Per-request SWA ring (`request_ring`, upstream `swa_req_ring`): the tree gets `swa_req_ring`, a host tier takes no Swa host pool (a ring has no host copy; upstream builds none and `build_hicache_transfers` then moves no SWA), and `evict_for_alloc_components` runs no SWA walk | Upstream's prefill budget never requests SWA eviction for a ring (`evictable = 0 if req_ring`): tombstoning a ring's window frees nothing |
| C16 | `cache_checkpoint` (upstream `checkpoint_into_tree` for an unfinished request): (a) a tree with `State` is refused with `CacheError::Unsupported`; (b) upstream's `free_out_of_window_slots` (on by default, `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS`) is the caller's: it frees the request's out-of-window SWA and raises `swa_evicted_seqlen` before the call, and again after a branch insert; (c) no prompt split: `up_to` must not pass the prompt, where upstream's split cannot fire (`len(prompt_key) < len(radix_key)` never holds) | (a) Upstream forks the request's mamba state for an unfinished insert; here a snapshot reaches the tree only at finish (C15). (b) The SWA release belongs to the backend that owns the request's pages (a backend with paged SWA releases its window itself); without it the insert leaves a leaf with no live window and the next match rejects it, losing hits, not correctness. (c) Equivalent within the precondition; the split applies only to a lone `Full` component anyway |
| C15 | `State` (upstream `MambaComponent` cache hooks): the backend takes a snapshot into a slot from `alloc_state_slot` (upstream `_alloc_mamba_slot`, which evicts one cached snapshot when none is free) and hands it over as `RequestCacheState::state_snapshot`; `cache_finished` inserts only the tokens it covers and frees it when the tree already holds one (`mamba_exist`), and inserts nothing without one. A match reports the matched snapshot's slot (`PrefixMatch::state_slot`) instead of allocating a request slot and recording a copy-on-write source; snapshots sit on the page grid (`mamba_cache_chunk_size = page_size`); `mamba_max_states_per_path` is unlimited. On the host tier the snapshot moves with its node (backup and load-back of the node's own slot; upstream's extra request-slot copy-on-write transfer is the backend's copy here), the State pools reclaim as C12 (`host_mamba_evict_fn`, `_evict_mamba_for_device_alloc`), and a host hit (`mamba_host_hit_length`) triggers the load-back. `match_prefix` checks that every hit ends on a snapshot on device | The request's live state belongs to the backend here (upstream keeps `mamba_pool_idx` on `Req`); the backend copies the matched snapshot into it |

## Ported: disk tier -> `src/storage/`

From `mem_cache/hicache_storage.py` (`HiCacheFile`, `batch_exists_v2`, the
file evictor) and `managers/cache_controller.py` (`prefetch_thread_func`,
`_storage_hit_query`, `_page_transfer`, `backup_thread_func`,
`_page_backup`), v0.5.22. The SWA and state side pools follow
`hybrid_cache/hybrid_cache_controller.py` (`_page_transfer_sidecar`,
`_sync_trailing_keys`, `_page_backup_with_stable_layout`) and, in
`cache.rs`, `unified_radix_cache.py` (`prefetch_from_storage`,
`_try_alloc_storage_hit`, `_alloc_prefetch_aux_staging`,
`_handle_prefetch_result`, `_check_hybrid_prefetch_result`,
`write_backup_storage`) with the SWA / Mamba components' `prepare_prefetch`
and `alloc_prefetch_staging`. The tree side (`build_hicache_transfers` and
`commit_hicache_transfers` for `PREFETCH` / `BACKUP_STORAGE`) came with the
tree port. This path was compared with SGLang 297e54fd (the version one integration's
reference runs use); S6-S9 below are the outcome.

| # | Deviation | Reason |
|---|---|---|
| S1 | The file-name suffix is `_<storage format tag>` (`ModelCacheSpec::storage_format_tag`) instead of `_<model name>[_<tp rank>_<tp size>][_<pp size>_<pp rank>]` | Framework code may not name models; the tag also changes with the on-disk page format, so old files never match. Under DP attention every group is TP1/PP1, so upstream's rank parts are constant too |
| S2 | Every DP rank writes (upstream skips backup on `tp_rank != 0` for MLA models) and ranks share one directory | Each DP rank is rank 0 of its own TP1 group, which upstream also lets write; identical prefixes produce identical pages, and tmp-then-rename keeps concurrent writers of one key safe |
| S3 | Storage I/O goes through `HostPageIo` (one page of one pool as bytes) instead of host-pool tensor views; one prefetch thread, one backup thread; no `STORAGE_BATCH_SIZE` batching | No torch tensors; the file backend works page by page anyway |
| S4 | Metadata cache and the ttl cache of `HiCacheFile` not ported | The file system is the source of truth; `exists` is one `stat` |
| S5 | LRU evictor bookkeeping is per backend instance, and each instance rescans the directory when a write would pass the cap and after every `EvictionConfig::resync_bytes` it admitted (default a 64th of the cap), at most once per `resync_min_interval` (default 2 s): the listing and the stats run outside the lock, and under it the difference from the previous scan is applied (files gone since then drop out, files new since then join at the MRU end, known files keep their order). The cap therefore bounds the directory's total, which passes it only by what the other ranks admitted since this one last rescanned (each rank's writes become visible to the others after `max(resync_bytes, what it wrote in resync_min_interval)`). With 250,000 files a rescan takes about 0.8 s outside the lock and holds it at most about 18 ms (measured). Temporary file names carry the process id and a counter shared by every backend of the process | Upstream's evictor tracks only the files it saw at open plus its own writes, so with several DP ranks on one directory (each its own storage owner with the whole cap) the directory reaches up to one cap per rank; rescanning keeps one cap for all of them. A shared counter keeps two backends of one process from writing the same temporary file |
| S6 | `batch_exists_v2` (file backend `exists_prefix`) returns the longest prefix every pool can restore, intersecting each pool's restorable lengths as SGLang 297e54fd does (hicache_storage.py:981-1033), instead of v0.5.22's minimum of the pools' own boundaries (a:619-667) | With a trailing pool beside a shorter all-pages pool, or two trailing pools, v0.5.22's minimum can land on a length a trailing pool cannot restore; the read then fails and the whole prefetch is dropped although a shorter prefix restores. A model with compressed all-pages sidecars next to SWA-anchored trailing state sidecars has exactly that mix |
| S7 | A group of ranks sharing one tree (`RankConsensus::group_size() > 1`) cannot attach the disk tier | Upstream reduces the query and the read across the group (`_sync_prefetch_hit_query`, `_reduce_prefetch_ack`; 297e54fd reduces trailing pools per page); not ported yet, and every integration so far runs one rank per tree. When it is, it takes 297e54fd's form: trailing pools reduce a restorable flag per page across the group, not a minimum length, the multi-rank counterpart of S6 |
| S8 | A per-request SWA ring cannot attach the disk tier | As upstream: a unified_kv SWA has no host pool, so storage holds no SWA; refused rather than serving windows that cannot be rebuilt |
| S9 | 297e54fd changes not taken: `.mamba` keys with a TP suffix for MLA models (the integration rule in `storage/file.rs` gives the same separation: a pool whose page bytes differ by rank needs one directory per rank or the rank in the format tag), the SWA retain window `max(window, draft_swa_window)` (no fused draft SWA pool here; a draft model's SWA here is its own sidecar with the target's window), the timeout policy starting at the first blocking poll (v0.5.22's start at submit is kept), and the D2H write fence on the forward stream, which belongs to the `L2Backend`: its `None` stream must be the stream the forward writes KV on | Each either does not apply to the configurations built here or is the integrator's ordering contract |
| S10 | Sidecars that ride another pool's indices (`indices_from_pool`) take that pool's page hashes and are not re-keyed when the trailing keys are fixed, as in 297e54fd's `_sync_trailing_keys`; v0.5.22 re-syncs them too | Identical outcome without pipeline parallelism, where the source's keys are already the trailing ones; 297e54fd's form stays right when they are not |

## Open items

| # | Item | Status |
|---|---|---|
| O2 | SWA retain window: 297e54fd keeps `max(window, draft_swa_window)` pages; here a pool keeps its own window (S9) | Pending: whether any integration's draft SWA uses a longer window than its target's |

## Upstream issues found

Bugs in SGLang v0.5.22 found while porting, kept here so they can be
reported upstream.

| Ref | Upstream location | Issue |
|---|---|---|
| G8 | `sgl-model-gateway/src/policies/tree.rs`, `Tree::prefix_match_with_counts` (also in 297e54fd) | A match ending on a tenantless node `insert`s the `"empty"` fallback as a tenant of that node, leaving a zero-size `"empty"` tenant that routing can return later; it can also re-add a tenant a concurrent `remove_tenant` dropped. Surfaces as an intermittent failure of upstream's own `test_tree_structure_integrity_after_stress` |
