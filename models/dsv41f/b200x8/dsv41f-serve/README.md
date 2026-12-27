# dsv41f-serve

The DeepSeek-V4.1-Flash backend of `inferground serve` on 8x B200: one worker
process per GPU (`inferground worker`), each running a rank of the DP8 engine,
driven in lockstep by the frontend.

## Configuration

The compiled-in defaults are the official configuration
(`defaults/b200x8.toml`); `inferground serve --print-config` prints the resolved
values. Any key can be overridden in the `[scheduler]` table of `--config`:

| Key | Default | Meaning |
|---|---|---|
| `speculative_nextn` | `5` | DSpark draft block; `0` turns speculative decoding off (as does `--disable-speculative-decoding`). |
| `yoco_keep` | `140` | Prompt rows that run the consumer layers (even, 140..=1024). |
| `prefill_budget_tokens` | `65536` | Packed prefill budget per step (multiple of 1024, at most 65536). Above the 32K tier it must hold one long dispatch, see `long_dispatch_rows`. |
| `alloc_pool_mb` | `0` (auto) | Device allocation pool per rank, MiB. `0` picks per launch from `max-model-len`, the prefix cache and `vision` (`tunables::alloc_pool`: `max-model-len` set to 32768 or less with `prefix_cache_mb = 0` and `vision = false` gets `ALLOC_POOL_MB_SHORT`, 46080, every other launch, the default 1048576 included, 40960). The larger pool is faster on short prompts, but with the prefix cache on it leaves no room for the Engram buffers, with vision on none for the vision tower and its image buffers, and on the 128K and 1M tiers it shrinks the KV block pool. Any other value is used as set; values other than 40960 and 46080 are untested and log a warning (61440, the benchmark recipe's value, ran out of memory in one run of four). `--print-config` and `/get_server_info` show the value in effect as `derived.alloc_pool_mb`, with `alloc_pool_mb_source` (`auto`, `user`, or `env` for an exported `DS41F_ALLOC_POOL_MB`) and `alloc_pool_mb_basis`; the start-up line `dsv41f alloc_pool_mb = …` says the same. On the default launch (the 1M tier, prefix cache off, vision on, the 40960 pool) the pool also keeps up to 20480 MiB of the prefill's large blocks beyond its size instead of returning them to the driver (`tunables::keep_hot`: measured on that launch only, every other launch sets 0). An exported `DS41F_ALLOC_POOL_KEEP_HOT_MB` wins (`0`: off); `derived.alloc_pool_keep_hot_mb` with `_source` and `_basis`, and the start-up line `dsv41f alloc_pool_keep_hot_mb = …`, show the value in effect. |
| `alloc_pool_geometric_min_mb` | `1` | Where the allocation pool's geometric size classes start, MiB (1..=64): variable-length prefill buffers reuse retained blocks instead of a device allocation and evictions per row count. `64` restores the engine's own classes. |
| `short_prompt_max` | `2048` | Prompts of up to this many tokens run whole as one tail dispatch instead of a producer chunk and a tail (at most 8192); `0` turns it off. |
| `producer_after_tail` | `true` | After a tail dispatch, one more producer dispatch in the same round when a rank still has producer work, so a waiting prompt does not miss the round; `false` turns it off. |
| `refill_slots` | `8` | Between the prefill votes, a rank with at least this many free slots and a ready short prompt at its queue head asks for a tail-only prefill round, so freed slots do not stay empty until the next vote (at most 192); `0` turns it off. |
| `producer_slot_reserve` | `true` | A tail dispatch keeps enough free slots for the waiting prompts ahead of it that still need producer rows, so long prompts are not starved by short ones; `false` turns it off. |
| `kv_arena_map_prompt` | `true` | On a tier above 16K (where the KV cache is mapped through the KV arena), the packed prefill maps a prompt's KV pages on its first chunk instead of chunk by chunk, so a rank's first long request makes a few driver access calls instead of one per chunk (its extra time over later requests halved at 1M; no change at 32K); `false` turns it off. |
| `long_kv_requests` | `1` | Above the 32K tier (two geometries: work within 32768 tokens keeps the 32K tier's geometry, a longer request takes the long one): full-length requests of the served tier the KV cache holds per GPU beside the short slots; shorter long requests share that room. At least 1. |
| `long_prefill_interval` | `0` | Above the 32K tier: under load, decode steps per 2,048 rows of a long prompt's prefill (DeepSeek-V4-Pro's unit; `1` is Pro's pace of 4 decode passes per 8,192-row block): one step after each 2,048-row chunk on the 1M tier, eight after each 16,384-row chunk on 128K. While a long prompt is in prefill, the group votes for prefill at that pace instead of every 70 / 100 decode steps. `0`, the default: no wait, a long prompt's chunks take the ordinary prefill votes. Under a long-conversation load at 256 concurrent, the total throughput at `1`, `8` and `16` was 0.89, 0.78 and 0.50 of SGLang's, and 1.01 at `0`; prompts under 8K tokens wait longer for their first token instead. |
| `long_dispatch_rows` | `16384` | Above the 32K tier: rows of one prefill dispatch of long prompts. `0` keeps the tier's index plane bound (2048 rows on the 1M tier, 16384 on 128K); otherwise a multiple of 1024 in 2048..=16384, the packed index selection then runs in equal query-row chunks that fit the plane. With a `prefill_budget_tokens` below it, the default becomes that budget (`0` for a budget of 1024), shown as `derived.long_dispatch_rows` by `--print-config` and in the start-up log; any other value above the budget is refused at start. `long_prefill_interval` keeps its unit (decode steps per 2,048 rows). With `long_pack`, `long_tails_packed` and the compact index-K pages (all on by default): under a long-conversation load at 256 concurrent (multi-turn agent traffic, prefix cache on), 1.05 of SGLang's total throughput on the same replay; with all four off, 0.26. |
| `long_pack` | `true` | Above the 32K tier: a long prefill dispatch takes the waiting long prompts in arrival order, within `long_dispatch_rows` and `DS41F_LONG_PREFILL_MAX_SUM_K` prompt tokens (2,097,152; the first prompt always fits), instead of one long prompt per dispatch. Short prompts never join a long dispatch. |
| `long_tails_packed` | `true` | Above the 32K tier: one tail dispatch takes every ready long tail (several are ready together with `long_pack` or prefix-cache hits), within 8,192 rows, instead of one at a time. |
| `upgrade_headroom` | `false` | With lazy long reservations: a new long request is admitted when the free KV chunks cover it and every request waiting for its upgrade, instead of one spare chunk. |
| `short_prefill_first` | `false` | Above the 32K tier: a GPU with prompts of 32K tokens or less ready prefills them before the next chunk of its long prompts. Off, a long prompt that has waited its pace (always, at `long_prefill_interval` 0) goes first and the short prompts wait for every one of its chunks. |
| `prefill_gemm_dynamic_m` | `true` | The packed prefill's GEMMs whose size is the round's row count use DeepGEMM's run-time-size kernel, so a new row count needs no JIT compile while serving; `false` turns it off. |
| `verify_buckets`, `draft_buckets`, `draft_graph` | `true` | Bucketed verify/draft CUDA graphs. |
| `dspark_reject_sampling` | `true` | Speculative decoding of sampled requests (temperature above 0): their DSpark drafts are sampled at the request's temperature, top-p and top-k and verified by DeepInfer's rejection sampling, which accepts more drafts per step than matching greedy drafts (under a long-conversation load at 256 concurrent, 3.27 tokens per verify step instead of 2.86, and 1.12 instead of 1.05 of SGLang's total throughput). The sampled output follows the same distribution but differs token for token from `false`. Greedy requests, requests with `min_p`, and every step without a sampled request keep greedy drafts verified by matching, exactly as with `false`. Needs the reject-sampling kernel directory `DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR` (in the `tilelang-cubins` release asset); about 66 MB more GPU memory per GPU for the draft logprobs. Off when speculative decoding is off. `false`: greedy drafts for every request. |
| `deterministic` | `false` | Numerics, see below. |
| `engram_gpu_storage` | `false` | Engram tables in host memory (the default on every tier); `true` keeps them in GPU memory on the 16K and 32K tiers (24.6 GB per GPU), see below. |
| `prefix_cache_mb` | `0` | Prefix cache per GPU, MiB (off by default for now); see below. |
| `cache_branch_snapshot` | `true` | With the prefix cache: a prompt that shares another prompt's prefix and then diverges is also captured where they diverge (the branch point), besides its own end, so the next prompt with that prefix hits it; see Prefix cache. `false`: only its own end. |
| `persistent_jit` | `true` | Keep serve's own JIT compiles in `<--cache-dir>/dsv41f/serve-jit` across restarts (about 100 MB at most); `false`: the launch's session directory, removed at shutdown. |
| `vision` | `true` | Image input, on by default. `true`: every worker puts the MoE gates' image biases (`bias_vl`, a few KB) on the device at start and loads the vision tower on its first image request (`DS41F_P4_IMAGES=1`; about 0.35 GiB more on that GPU, measured; that first image takes about 1.4-1.6 s), `/get_server_info` reports `capabilities.vision`, and chat requests may carry images (data URLs; PNG, JPEG and WebP). Requests with images use the prefix cache for their text before the first image. `false`: text only; image parts are refused with 400, the engine loads nothing for images, and `max-model-len` 32768 or less with the prefix cache off gets the 46080 MiB pool instead of 40960. |

The prefill vote intervals and refill overtake are not keys: serving keeps the
engine's defaults, a prefill vote every 70 decode steps (all ranks) or 100
(any rank), and refill only for a ready short prompt at the head of a rank's
queue (overtake off).

Seven of the keys above are serving defaults, not engine defaults:
`alloc_pool_geometric_min_mb`, `short_prompt_max`, `producer_after_tail`,
`refill_slots`, `producer_slot_reserve`, `prefill_gemm_dynamic_m` and
`kv_arena_map_prompt`. They are chosen for mixed traffic (prompts and outputs of varying length arriving at any
time). `inferground serve` turns them on and passes them to every worker; the
engine's own defaults leave them off, so the engine's closed-loop benchmark
(uniform prompts, all requests started together) runs as before. Each one can
be set back to the engine's behavior in `--config`, as the table says.

### Determinism

By default the backend is **non-deterministic** in the same sense as
DeepInfer's default: some reductions (split-K) choose their split by the
number of rows in the step, so a request's result depends slightly on what it
is batched with. Two runs with the same requests in the same order give the
same output, but:

- the same prompt and seed can produce a different continuation when other
  requests share the step;
- a prefix-cache hit and a cold prefill of the same prompt agree
  statistically, not bit for bit (measured: 85-96% of 1024-token greedy
  histories identical across chunk boundaries).

With `deterministic = true` the same requests in the same batch layout give
**bit-identical** results, and a prefix-cache hit is exactly a cold prefill
(engine measurement: all histories identical at six chunk boundaries), at
about **4% lower throughput**. It is not batch-invariant: some kernels still
tile by the number of rows, so a request can continue differently when it is
batched with other requests than when it runs alone. Prompts whose next-token
distribution is flat (very short prompts in particular) show it first.

```toml
[scheduler]
deterministic = true
```

### Prefix cache

Off by default for now: with it on, the official benchmark does not yet stay
within 2% of the throughput without it. With `prefix_cache_mb` set (1024 is a
good start), each GPU keeps the prefixes of recent prompts in a device pool of
`prefix_cache_mb` MiB, reserved at start-up: KV pages of 128 tokens
(113,920 B each with the compact index-K pages, the default; 548,352 B with
DeepInfer's interleaved ones, `DS41F_INDEX_K_COMPACT=0`) and, per cached
prefix, a snapshot of the producer layers'
sliding-window rings (1,415,040 B), one snapshot slot per 16 pages. A request
whose prompt starts with a cached prefix copies those pages instead of
prefilling them and reports them in `usage.prompt_tokens_details.cached_tokens`.
A hit covers whole pages and stops at the last page boundary before the
prompt's final 144 tokens (the YOCO tail, which always runs), so prompts of
272 tokens or fewer never hit. Prefixes are matched per `cache_salt`. Each
GPU caches the prefixes of the requests it served, and with the cache on the
router sends a request to the GPU that holds its prefix by default
(`router_cache_threshold = 0.5`, see Request routing). A prompt that shares
another conversation's prefix (a system prompt and tools) and then diverges is
captured at that branch point as well as at its own end
(`cache_branch_snapshot`), so a new conversation with the same prefix hits the
shared part. The least recently used prefixes are evicted when the pool is full. `--kv-host-cache-size` and the disk cache options do not apply
to this model yet.

### Request routing

The frontend places each request on one of the eight GPUs with a cache-aware
router. How strongly it follows a prompt's prefix is `router_cache_threshold`
(1.0: never by prefix, each request goes to the GPU with the fewest requests
in flight; lower values follow the prefix more often), and it depends on the
prefix cache by default:

| Prefix cache | `router_cache_threshold` | `--print-config` source |
|---|---|---|
| off (`prefix_cache_mb = 0`, the default) | `1.0`: no prefix affinity, least loaded | `default` |
| on (`prefix_cache_mb > 0`) | `0.5`: prefix affinity, a request goes to the GPU that served the longest match of its prompt when that match covers more than half of it | `derived` |
| set in `--config` | your value, with the cache on or off | `user` |

With the cache off, affinity has nothing to reuse and only piles requests onto
one GPU: in a mixed-load measurement one GPU's queue held about twice the
others', and least-loaded routing cut the time to first token at p90 from
2.19 s to 1.22 s at the same throughput. Whatever the prefix cache setting,
`router_balance_abs_threshold = 32` and `router_balance_rel_threshold = 1.1`
send a request to the least-loaded GPU once the GPUs' loads differ by that
much. Below that, a request with a prefix match goes to the GPU holding it even
when that GPU is at its running limit (`router_capacity_divert = false`, the
default, as upstream's cache-aware router): moved elsewhere, it would miss its
whole prefix. Image requests work with any threshold: an earlier build could stop the
server when prefix affinity (a value below 1.0) let the GPUs that do not hold
a shared prefix queue their image requests and encode them all in one step;
this is fixed, and the cache-on, 0.5, mixed text-and-image case passes. With
the cache on, each GPU holds only the prefixes it served, so without affinity
a prompt seen before hits about one time in eight: sending 64 prompts and then
the same 64 again hit on 7 of the 64 repeats at 1.0 and on all 64 at 0.5. The
cost of 0.5 is on a load where every request shares one prefix, where 1.0
spreads it over all GPUs and hits more: 256 GSM8K 5-shot prompts at 256
concurrent with `prefix_cache_mb = 1024`, two runs each, hit on 248 and 247
requests (126,976 and 126,464 tokens) at 1.0 against 226 and 189 requests
(115,968 and 97,024 tokens) at 0.5. To set the threshold yourself:

```toml
[scheduler]
router_cache_threshold = 0.7
```

`inferground serve --print-config` shows the resolved value and its source as
`router.cache_threshold` and `router.cache_threshold_source`.

### Context length

`--max-model-len` (or `max-model-len` in the configuration file) selects the
engine's context tier: 16,384, 32,768, 131,072 or 1,048,576 (the default)
tokens of prompt plus output, the longest the checkpoint supports. On the 128K
and 1M tiers the engine runs two geometries. Work whose context stays within
32,768 tokens runs on the 32K tier's geometry. While a longer request is
decoding, the GPU it runs on takes every decode step with the long geometry,
without CUDA graphs, and a long prompt's prefill chunks take the ordinary
prefill votes (`long_prefill_interval = 0`; a positive value paces them). Per GPU, the KV cache holds
every slot at 32,768 tokens plus one request at the tier's full length, or
shorter long requests of about the same total; `long_kv_requests` raises that.
The Engram tables are in host memory on every tier by default (the engine
prints `DS41F-ENGRAM-STORAGE host` at start). On the 128K and 1M tiers they
stay there even with `engram_gpu_storage = true`.

### GPU memory

By default (as DeepInfer does) the Engram tables are
in host memory and read over PCIe with the same kernel as from GPU memory, and
a GPU peaks at about 130 GB of its 183 GB. Measured against the tables on the
GPU: the official serving method (8192 in, 1024 out, 256 concurrent) shows no
difference beyond run-to-run noise, a prefill-only load (64 concurrent prompts
of about 8K tokens) runs 6-7% slower, serve takes longer to become ready
(about 199 s against 105 s), and host memory grows by the tables (24.6 GB per
GPU). `engram_gpu_storage = true` keeps them in GPU memory on the 16K and 32K
tiers (peak about 157 GB). This leaves much less headroom: under long prompts
at high concurrency on the 32K tier it can run out of GPU memory. In the
measurement above (64 concurrent prompts of about 8K tokens, 48,000 requests)
a 4 GiB allocation failed at the 7,111th request with the tables on the GPU,
while with the default every request completed and each GPU kept at least
14 GB free; this is why host memory is the default. To keep the tables on the
GPU on a long tier as well, start serve with
`DS41F_R11_ENGRAM_GPU_STORAGE=force` in its environment (a variable you set
wins over the built-in configuration).

```toml
[scheduler]
engram_gpu_storage = true
```

The workers start with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
(as DeepInfer does): the vendored DeepGEMM, FlashMLA
and DeepEP allocate through libtorch, whose cache otherwise fragments under
variable-length prefill. On the 32K tier, after three passes of 32
variable-length prompts with 256 decode streams, a GPU's idle memory outside
the plain pool stood 6-21 GB higher without it and about 2.2 GB higher with it;
tokens were identical and serving throughput unchanged. If either
`PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` is set when serve starts, the
workers keep that value instead. The start-up line `dsv41f workers …` shows
which one is in effect.
