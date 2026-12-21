//! The official configuration of the DSV41F engine as a compiled-in default
//! (the default configuration is the official one).
//!
//! The engine's adopted environment at its freeze (the freeze recipe with the
//! regenerated cubin pins, 25,263 tok/s: the last optimization round's adoptions
//! on top of the earlier snapshot's adopted environment), minus paths (`*_DIR`,
//! roots, libraries: they become K-class artifacts, the kernels shipped next to
//! the binary),
//! the benchmark-only dispatch ledger, phase directory and tap list, and the
//! per-rank launcher variables; plus the five values the launcher sets
//! (scripts/r11_rust_bench.py) and the serving-only idle-prefill switch.
//! `DS41F_ALLOC_POOL_MB` differs from the benchmark recipe and is picked per
//! launch (see the entry).
//!
//! Until the engine reads a typed configuration, a worker exports these into
//! its own environment before the engine initialises. A variable the user set
//! explicitly is kept and logged as `DEBUG_ENV_SET`.

/// `(name, value)` pairs, sorted by name.
pub const OFFICIAL_ENV: &[(&str, &str)] = &[
    ("D41F_R11_ENGRAM_DI_FETCH", "1"),
    ("DG_USE_PYTORCH_CUBLASLT_HANDLE", "1"),
    ("DS41F_ALLOC_POOL", "1"),
    ("DS41F_ALLOC_POOL_EVICT_LARGEST", "1"),
    ("DS41F_ALLOC_POOL_GEOMETRIC", "1"),
    // Serving default: the geometric pool classes start at 1 MiB,
    // so variable-length prefill buffers reuse retained blocks instead of a cudaMalloc plus
    // evictions per row count. `[scheduler] alloc_pool_geometric_min_mb = 64` restores the
    // engine's own classes.
    ("DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB", "1"),
    // Serving default, picked per launch (`tunables::keep_hot`): the pool keeps up to 20480 MiB
    // of the producer's large blocks beyond its ceiling instead of returning them to the driver,
    // only on the launch it was measured on (the 1M tier, prefix cache off, vision on, the 40960
    // pool); every other launch sets 0. This entry is the default launch's value.
    ("DS41F_ALLOC_POOL_KEEP_HOT_MB", "20480"),
    // The freeze recipe runs 61440, which ran out of memory on the Engram buffers (with the
    // prefix cache's snapshots, and in one run of four without them). Serving picks the pool
    // per launch (`tunables::alloc_pool`, `[scheduler] alloc_pool_mb = 0`): the 32K tier and
    // shorter (an explicit `--max-model-len`) with the prefix cache and vision off gets `ALLOC_POOL_MB_SHORT` (46080), every other launch
    // 40960. This entry is the default launch's value: the 1M tier with vision on takes the
    // 40960 pool.
    ("DS41F_ALLOC_POOL_MB", "40960"),
    ("DS41F_ALLOC_POOL_WORKSPACE_FREE", "1"),
    ("DS41F_ALLOC_SLOTS", "1"),
    // A branched prompt is also captured at its branch point (`[scheduler]
    // cache_branch_snapshot`); without a prefix cache, as here, nothing is captured.
    ("DS41F_CACHE_BRANCH_SNAPSHOT", "1"),
    ("DS41F_COMPRESS_PREFILL_NATIVE_FAST_MATH", "1"),
    ("DS41F_COMPRESS_PROJ_FP32", "1"),
    ("DS41F_COPY_ASYNC", "1"),
    ("DS41F_DECODE_BUFFER_REUSE", "1"),
    ("DS41F_DEVICE_TOP2", "1"),
    // Measured under load: DeepGEMM instances loaded lazily stalled the lockstep group for
    // seconds; every instance of the JIT caches is loaded at backend start.
    ("DS41F_DG_JIT_PRELOAD", "1"),
    // DSpark drafts of sampled requests sampled at their temperature, top-p and top-k and verified
    // by DeepInfer's rejection sampling (`[scheduler] dspark_reject_sampling`); the official
    // benchmark is greedy, so its verify launches keep greedy drafts and equality.
    ("DS41F_DSPARK_REJECT_SAMPLING", "1"),
    ("DS41F_ENGRAM_PARALLEL_SIZE", "8"),
    ("DS41F_ENGRAM_RESIDENT", "0"),
    ("DS41F_EP_SESSION_LIFETIME", "1"),
    ("DS41F_EP_VMM", "1"),
    ("DS41F_FIRST_DECODE_ATTN_AUDIT", "0"),
    ("DS41F_FIRST_DECODE_EXPORT", "0"),
    ("DS41F_FIRST_DECODE_INPUTS", "0"),
    ("DS41F_FIRST_DECODE_MHC_EXPORT", "0"),
    ("DS41F_GRAPH_DEFER_PROMPT_FINGERPRINT", "0"),
    ("DS41F_HEAD_F32", "1"),
    ("DS41F_INDEXER_NATIVE_BF16", "1"),
    ("DS41F_INDEXER_ORACLE", "0"),
    // Serving default: on a KV-arena tier (above 16K, the release
    // tier included) the packed prefill maps a prompt's KV pages on its first chunk, in a few
    // contiguous runs, instead of chunk by chunk: a rank's first 1M-token request made 2,132
    // driver access calls with a tail of tens of milliseconds each, and its extra time over a
    // warm request halved (no change on the official benchmark or
    // perf.mix at 32K). `[scheduler] kv_arena_map_prompt = false` turns it off.
    ("DS41F_KV_ARENA_MAP_PROMPT", "1"),
    ("DS41F_KV_NORM_FORCE_PER_CALL", ""),
    ("DS41F_KV_NORM_RESIDENT", "1"),
    ("DS41F_KV_NORM_RSQRT", "1"),
    ("DS41F_L24_FIRST_DECODE_ATTN_AUDIT", "0"),
    ("DS41F_LOGITS_FULL", "1"),
    ("DS41F_LOGITS_ROW", "1"),
    // Above the 32K tier (two geometries): the KV arena holds one full-length long request
    // beside the short slots, and a long prompt's prefill chunks take the ordinary prefill votes
    // (`[scheduler] long_kv_requests`, `long_prefill_interval` 0); a long dispatch takes 16384
    // rows of the waiting long prompts in order and one tail dispatch every ready long tail
    // (`long_dispatch_rows`, `long_pack`, `long_tails_packed`).
    ("DS41F_LONG_DISPATCH_ROWS", "16384"),
    ("DS41F_LONG_KV_REQUESTS", "1"),
    ("DS41F_LONG_PACK", "1"),
    ("DS41F_LONG_PREFILL_INTERVAL", "0"),
    ("DS41F_LONG_TAILS_PACKED", "1"),
    ("DS41F_MHC_MEGA_ATTN", "1"),
    ("DS41F_MHC_MEGA_FFN", "1"),
    ("DS41F_MHC_NATIVE_DECODE", "1"),
    ("DS41F_MOE_FAST_MATH", "1"),
    // Serving only: the variable-length switches, as its GSM8K recipe runs them
    // together with DS41F_OSS_MAX_MODEL_LEN (which the worker exports from the served length).
    // 128-row partial producer blocks: prefix-cache cut points are 128-aligned, and the
    // invariance holds bit for bit on the deterministic backend.
    ("DS41F_OSS_CHUNK_ALIGN", "128"),
    // Serving only: when the whole group decoded nothing at its last step, prefill is elected
    // with `Any` (one rank with waiting requests suffices) instead of waiting for the `All`
    // cadence; symmetric bench plans never reach it.
    ("DS41F_OSS_IDLE_PREFILL_ANY", "1"),
    // Serving default: the packed prefill's BF16 GEMMs whose M is the
    // round's packed row count run DeepGEMM's run-time-M kernel, so a new row count is no JIT
    // compile in the measurement window (the instances load at start with DS41F_DG_JIT_PRELOAD).
    // `[scheduler] prefill_gemm_dynamic_m = false` turns it off.
    ("DS41F_OSS_PREFILL_GEMM_DYNAMIC_M", "1"),
    // Serving default: after a tail dispatch, one more producer
    // dispatch in the same round when a rank still has producer work, so a prompt the
    // tail-first election skipped does not wait for the next vote.
    // `[scheduler] producer_after_tail = false` turns it off.
    ("DS41F_OSS_PRODUCER_AFTER_TAIL", "1"),
    // Serving default: a tail dispatch leaves free slots for the
    // unstarted prompts ahead of it that still need producer rows, so long prompts are not
    // starved by the short ones. `[scheduler] producer_slot_reserve = false` turns it off.
    ("DS41F_OSS_PRODUCER_SLOT_RESERVE", "1"),
    // Serving default: between the prefill votes (the engine's
    // interval of 70 decode steps), a rank with at least 8 free slots and a ready tail at its
    // queue head asks for a tail-only prefill round. Refill overtake stays off.
    // `[scheduler] refill_slots = 0` turns it off.
    ("DS41F_OSS_REFILL_SLOTS", "8"),
    // Serving default: a prompt of up to 2048 tokens runs whole
    // as one tail dispatch (all 40 layers) instead of a producer chunk and a tail.
    // `[scheduler] short_prompt_max = 0` turns it off.
    ("DS41F_OSS_SHORT_PROMPT_MAX", "2048"),
    // Serving only: a prompt up to the tail block runs as one tail dispatch.
    ("DS41F_OSS_SHORT_PROMPT_TAIL", "1"),
    // Image input on by default (`[scheduler] vision`): the MoE
    // gates' image biases at start, the vision tower on a worker's first image.
    ("DS41F_P4_IMAGES", "1"),
    ("DS41F_PACKED_SF_GEMM", "1"),
    ("DS41F_PREFILL_DIAG", "0"),
    ("DS41F_PREFILL_GRAPH", "0"),
    ("DS41F_PROBE_AT", "0"),
    ("DS41F_QKV_MERGED", "1"),
    ("DS41F_R10_BATCH_DIRECT_K", "1"),
    ("DS41F_R10_BATCH_GRAPH_COMPARE", "0"),
    ("DS41F_R10_BATCH_PACKED_PREFILL", "1"),
    ("DS41F_R10_CAPTURE_TEXT_ENGRAM", "1"),
    ("DS41F_R10_CHUNKED_PREFILL", "1"),
    ("DS41F_R10_CLOSED_LOOP_GRAPH", "1"),
    ("DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH", "1"),
    ("DS41F_R10_ENGRAM_CPU_PREFETCH", "0"),
    ("DS41F_R10_ENGRAM_WAIT14_IN_GRAPH", "0"),
    ("DS41F_R10_MLA_BIND_INPUTS_DIRECT", "1"),
    ("DS41F_R10_MLA_DROP_UNUSED_LSE", "1"),
    ("DS41F_R10_MLA_REUSE_NATIVE_CONTEXT", "1"),
    ("DS41F_R10_MOE_DIRECT_SYM_INPUTS", "0"),
    ("DS41F_R10_NATIVE_DECODE_INDEX_K", "1"),
    ("DS41F_R10_NATIVE_DECODE_KV", "1"),
    ("DS41F_R10_NATIVE_ENGRAM_HASH_COMPARE", "0"),
    ("DS41F_R10_NATIVE_INDEX_CONVERT", "1"),
    ("DS41F_R10_NATIVE_INDEX_K_ALL", "1"),
    ("DS41F_R10_NATIVE_PAGED_INDEX", "1"),
    ("DS41F_R10_NATIVE_PREFILL_CANDIDATES", "1"),
    ("DS41F_R10_NATIVE_PREFILL_INDEX_Q", "1"),
    ("DS41F_R10_NATIVE_PREFILL_INDEX_SELECT", "1"),
    ("DS41F_R10_ORIGINAL_DECODE_CANDIDATES", "1"),
    ("DS41F_R10_ORIGINAL_GRAPH_METADATA", "1"),
    ("DS41F_R10_PACKED_PREFILL_BASELINE", "0"),
    ("DS41F_R10_PACKED_PREFILL_FULL_LOGITS", "0"),
    ("DS41F_R10_PACKED_PREFILL_POST_PUBLICATION_RESET", "0"),
    ("DS41F_R10_PREFILL_EMBED_BEFORE_ENGRAM", "1"),
    ("DS41F_R10_PREFILL_ENGRAM_CPU_PREFETCH", "0"),
    ("DS41F_R10_PREFILL_MLA_REUSE_NATIVE_CONTEXT", "0"),
    ("DS41F_R10_PREFILL_MOE_DIRECT_SYM_INPUTS", "0"),
    ("DS41F_R10_PREFILL_PINNED_IO", "0"),
    ("DS41F_R10_PREFILL_REUSE_GATHERED_KV", "0"),
    ("DS41F_R10_PREFILL_S14_PACKED_SF", "0"),
    ("DS41F_R10_PREFILL_STRIDED_SWA", "0"),
    ("DS41F_R10_RESET_DEVICE_COMPARE", "0"),
    ("DS41F_R10_RESIDENT_CAPTURE_CONSTANTS", "1"),
    ("DS41F_R10_REUSE_PAGED_INDEX_SCHEDULES", "1"),
    ("DS41F_R10_S14_PACKED_SF", "1"),
    ("DS41F_R10_SKIP_PROVEN_GRAPH_CLEARS", "1"),
    ("DS41F_R10_SKIP_PROVEN_MEGA_MHC_CLEARS", "1"),
    ("DS41F_R10_SKIP_REDUNDANT_MHC_SF_CLEAR", "1"),
    ("DS41F_R10_SWA_DEVICE_SEED", "0"),
    ("DS41F_R11_BACKEND_DETERMINISTIC", "0"),
    ("DS41F_R11_CONTINUOUS", "1"),
    ("DS41F_R11_DECBUF_OVERWRITTEN_NO_CLEAR", "1"),
    ("DS41F_R11_DECODE_TRANSIENT_ZEROS", "1"),
    ("DS41F_R11_DEFER_DRAFT_READ", "1"),
    ("DS41F_R11_DIRECT_MOE_INPUTS", "1"),
    ("DS41F_R11_DRAFT_BUCKETS", "1"),
    ("DS41F_R11_DRAFT_GRAPH", "1"),
    ("DS41F_R11_DSPARK_DRAFT", "1"),
    // Serving default: the Engram tables in host memory on every tier;
    // `[scheduler] engram_gpu_storage = true` puts them on the GPU on the 16K / 32K tiers.
    ("DS41F_R11_ENGRAM_GPU_STORAGE", "0"),
    ("DS41F_R11_GRAPH_NO_CLEAR", "1"),
    ("DS41F_R11_NEXTN", "5"),
    ("DS41F_R11_NO_CLEAR_ALL", "1"),
    ("DS41F_R11_PACKED_PREFILL", "1"),
    ("DS41F_R11_PREFILL_BUDGET_TOKENS", "65536"),
    ("DS41F_R11_PREFILL_MLA_NATIVE_CONTEXT", "1"),
    ("DS41F_R11_PREFILL_TRANSIENT_ZEROS", "1"),
    ("DS41F_R11_ROW_SF_WEIGHTS", "1"),
    ("DS41F_R11_TRANSIENT_ZEROS", "skip"),
    ("DS41F_R11_VERIFY_BUCKETS", "1"),
    ("DS41F_R11_VERIFY_IN_PLACE", "1"),
    ("DS41F_R11_YOCO_KEEP", "140"),
    // The last optimization round's adoptions of the freeze recipe.
    ("DS41F_R12_DECODE_VOTE_EARLY", "1"),
    ("DS41F_R12_EXPERT_REPLACE", "1"),
    // The re-placement round after the 10th producer dispatch, as the engine's official recipe:
    // the start-up warm-up (`ServeRank::warm_up`) runs one or two, so
    // the experts are placed from served traffic, not from the synthetic warm-up prompts.
    ("DS41F_R12_EXPERT_REPLACE_AFTER", "10"),
    ("DS41F_R12_MOE_TILE_SKEW", "1"),
    ("DS41F_R12_PREFILL_EAGER", "idle"),
    ("DS41F_R12_VOTE_SPIN_US", "1000"),
    ("DS41F_R9_COMPRESS_REUSE_COMPLETED_PAGES", "1"),
    ("DS41F_R9_PREFILL_BF16_LAST_ROWS", "1"),
    ("DS41F_R9_PREFILL_CONTEXT_LAST_ROW", "1"),
    ("DS41F_R9_PREFILL_LAST_LOGITS_ONLY", "1"),
    ("DS41F_R9_PREFILL_SEED_FINGERPRINT_ONLY", "1"),
    ("DS41F_R9_PREFILL_SWA_SEED_WINDOW", "1"),
    ("DS41F_R9_SEED_BOUND_TABLES", "1"),
    ("DS41F_R9_SWA_SEED_BATCH_SF", "1"),
    ("DS41F_R9_SWA_SEED_TAIL_CHECK", "1"),
    ("DS41F_REF_ARITH", "1"),
    ("DS41F_REPLAY_ALL", "0"),
    ("DS41F_REPLAY_REFILL", "1"),
    ("DS41F_RESIDENT_STAGE_VERIFY_ONCE", "1"),
    ("DS41F_ROPE_BASE_NATIVE", "1"),
    ("DS41F_ROPE_RESIDENT", "1"),
    ("DS41F_ROPE_YARN_NATIVE", "1"),
    ("DS41F_S11_ROPE_RESIDENT", "1"),
    ("DS41F_SF_DEVICE", "1"),
    // Above the 32K tier a long prompt that has waited its pace goes ahead of short prompts
    // (`[scheduler] short_prefill_first`).
    ("DS41F_SHORT_PREFILL_FIRST", "0"),
    ("DS41F_SKIP_POINTER_CLASS_ASSERT", "1"),
    ("DS41F_STEP_HASH_INLINE", "0"),
    ("DS41F_STEP_TIMING", "0"),
    ("DS41F_STEP_TIMING_SITES", "0"),
    ("DS41F_SWA_INDEX_NATIVE", "1"),
    ("DS41F_SWA_SEED_ROPE_NATIVE", "1"),
    ("DS41F_TAPS", "0"),
    ("DS41F_TORCH_MODEL_GRAPH", "0"),
    ("DS41F_TORCH_MODEL_GRAPH_FIRST", "0"),
    ("DS41F_TORCH_TAIL_STREAM_ORDERED", "0"),
    // Lazy long reservations admit with one spare KV chunk (`[scheduler] upgrade_headroom`).
    ("DS41F_UPGRADE_HEADROOM", "0"),
    ("NCCL_CUMEM_ENABLE", "1"),
    ("NCCL_GIN_ERROR_QUERY_SEC", "432000"),
    ("NCCL_NO_CACHE", "NCCL_WIN_STRIDE,NCCL_GIN_TYPE,NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC"),
    ("NCCL_PXN_DISABLE", "1"),
];

/// Inherited variables the official launcher removes (scripts/r11_rust_bench.py): a value
/// from the surrounding environment would change the NCCL / DeepEP transport.
pub const OFFICIAL_UNSET: &[&str] = &[
    "EP_DISABLE_GIN",
    "EP_NUM_MAX_LOCAL_RANKS",
    "NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC",
    "NCCL_GIN_TYPE",
    "NCCL_NVLS_ENABLE",
    "NCCL_WIN_STRIDE",
];

/// libtorch's caching-allocator configuration for the workers (as DeepInfer does in its
/// workers). The vendored DeepGEMM, FlashMLA and DeepEP allocate outputs
/// and workspaces through libtorch, whose cache without expandable segments fragments under
/// variable-length prefill: on the 32K tier, after three passes of 32 variable-length prompts
/// with 256 decode streams, a GPU's idle memory outside the plain pool stood 6-21 GB higher and
/// still stepping up, with expandable segments about 2.2 GB on every GPU; tokens identical,
/// serving throughput unchanged. The frontend sets it on each worker's command
/// ([`worker_alloc_conf`]), so it is in the worker's environment before libtorch loads.
pub const WORKER_ALLOC_CONF: (&str, &str) = ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");

/// The variables libtorch reads its allocator configuration from (the newer name and the CUDA one).
pub const ALLOC_CONF_VARS: [&str; 2] = ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"];

/// The allocator configuration of the workers, from the frontend's environment `env`: the
/// variable to set on each worker's command ([`WORKER_ALLOC_CONF`], or none when the user set
/// either of [`ALLOC_CONF_VARS`], to any value: the workers inherit it) and the start-up line.
pub fn worker_alloc_conf(env: impl Fn(&str) -> Option<String>) -> (Option<(&'static str, &'static str)>, String) {
    let user: Vec<String> = ALLOC_CONF_VARS.iter().filter_map(|name| env(name).map(|value| format!("{name}={value}"))).collect();
    if user.is_empty() {
        let (name, value) = WORKER_ALLOC_CONF;
        (Some(WORKER_ALLOC_CONF), format!("inferground: dsv41f workers {name}={value}"))
    } else {
        (None, format!("inferground: dsv41f workers {} (user)", user.join(" ")))
    }
}

#[cfg(test)]
mod tests {
    use super::{worker_alloc_conf, OFFICIAL_ENV, OFFICIAL_UNSET, WORKER_ALLOC_CONF};

    #[test]
    fn workers_get_expandable_segments_unless_the_user_set_an_allocator_configuration() {
        let (set, line) = worker_alloc_conf(|_| None);
        assert_eq!(set, Some(("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")));
        assert_eq!(line, "inferground: dsv41f workers PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True");
        // Either variable, any value (empty included), is the user's choice: nothing is added.
        for (user, value) in [("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False"), ("PYTORCH_ALLOC_CONF", "backend:native"), ("PYTORCH_CUDA_ALLOC_CONF", "")] {
            let (set, line) = worker_alloc_conf(|name| (name == user).then(|| value.to_string()));
            assert_eq!(set, None);
            assert_eq!(line, format!("inferground: dsv41f workers {user}={value} (user)"));
        }
        // Not a worker-exported switch: libtorch must see it from the worker's start.
        assert!(OFFICIAL_ENV.iter().all(|(name, _)| *name != WORKER_ALLOC_CONF.0));
    }

    #[test]
    fn unset_list_is_sorted_and_disjoint_from_the_table() {
        assert!(OFFICIAL_UNSET.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(OFFICIAL_UNSET.iter().all(|name| OFFICIAL_ENV.iter().all(|(set, _)| set != name)));
    }

    #[test]
    fn table_is_sorted_unique_and_path_free() {
        assert!(OFFICIAL_ENV.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(OFFICIAL_ENV.iter().all(|(name, value)| !name.ends_with("_DIR") && !value.contains('/')));
        let get = |name: &str| OFFICIAL_ENV.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
        assert_eq!(get("DS41F_R11_YOCO_KEEP"), Some("140"));
        assert_eq!(get("DS41F_R11_NEXTN"), Some("5"));
        assert_eq!(get("DS41F_R11_PREFILL_BUDGET_TOKENS"), Some("65536"));
        assert_eq!(get("DS41F_R10_DISPATCH_LEDGER"), None);
        // The last optimization round's adoptions of the freeze recipe; the optional switches stay off.
        assert_eq!(get("DS41F_R12_EXPERT_REPLACE"), Some("1"));
        assert_eq!(get("DS41F_R12_EXPERT_REPLACE_AFTER"), Some("10"));
        // Every DeepGEMM instance of the JIT caches loaded at start (measured: lazy loads under
        // load stalled the lockstep group for seconds).
        assert_eq!(get("DS41F_DG_JIT_PRELOAD"), Some("1"));
        assert_eq!(get("DS41F_R12_MOE_TILE_SKEW"), Some("1"));
        assert_eq!(get("DS41F_R12_DECODE_VOTE_EARLY"), Some("1"));
        assert_eq!(get("DS41F_R12_VOTE_SPIN_US"), Some("1000"));
        assert_eq!(get("DS41F_R12_PREFILL_EAGER"), Some("idle"));
        assert_eq!(get("DS41F_R12_DRAFT_SKIP"), None);
        assert_eq!(get("DS41F_R12_LOOKUP_DRAFT"), None);
        assert_eq!(get("DS41F_ALLOC_POOL_MB"), Some("40960"));
        assert_eq!(get("DS41F_P4_IMAGES"), Some("1"));
        // The variable-length switches; the model length comes from the served length, never the table.
        // Odd prompts prefill whole in the engine; the interim switch is gone.
        assert_eq!(get("DS41F_OSS_ODD_LENGTH_INTERIM"), None);
        assert_eq!(get("DS41F_OSS_SHORT_PROMPT_TAIL"), Some("1"));
        assert_eq!(get("DS41F_OSS_CHUNK_ALIGN"), Some("128"));
        assert_eq!(get("DS41F_OSS_MAX_MODEL_LEN"), None);
        // The serving combination of 2026-11-23: refill at 8 free slots, the producer slot
        // reserve and run-time-M prefill GEMMs on; the engine's vote intervals and no overtake.
        assert_eq!(get("DS41F_OSS_REFILL_SLOTS"), Some("8"));
        assert_eq!(get("DS41F_OSS_PRODUCER_SLOT_RESERVE"), Some("1"));
        assert_eq!(get("DS41F_OSS_PREFILL_GEMM_DYNAMIC_M"), Some("1"));
        assert_eq!(get("DS41F_OSS_PREFILL_INTERVAL"), None);
        assert_eq!(get("DS41F_OSS_PREFILL_ANY_INTERVAL"), None);
        assert_eq!(get("DS41F_OSS_REFILL_OVERTAKE"), None);
        // The serving default: a long prompt's KV pages mapped on its first chunk.
        assert_eq!(get("DS41F_KV_ARENA_MAP_PROMPT"), Some("1"));
        // Two geometries above the 32K tier: one full long request, no pacing of its chunks.
        assert_eq!(get("DS41F_LONG_KV_REQUESTS"), Some("1"));
        assert_eq!(get("DS41F_LONG_PREFILL_INTERVAL"), Some("0"));
        // Long dispatches of 16384 rows packing the waiting long prompts and the ready tails; no
        // headroom, short prompts not first.
        assert_eq!(get("DS41F_LONG_DISPATCH_ROWS"), Some("16384"));
        assert_eq!(get("DS41F_LONG_PACK"), Some("1"));
        assert_eq!(get("DS41F_LONG_TAILS_PACKED"), Some("1"));
        for name in ["DS41F_UPGRADE_HEADROOM", "DS41F_SHORT_PREFILL_FIRST"] {
            assert_eq!(get(name), Some("0"), "{name}");
        }
        assert_eq!(get("DS41F_LONG_PREFILL_MAX_SUM_K"), None);
        // Prompt captures at the branch point and the last page boundary before the tail.
        assert_eq!(get("DS41F_CACHE_BRANCH_SNAPSHOT"), Some("1"));
        // Sampled DSpark drafts and rejection sampling for sampled requests.
        assert_eq!(get("DS41F_DSPARK_REJECT_SAMPLING"), Some("1"));
    }
}
