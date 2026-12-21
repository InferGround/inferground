# DeepSeek-V4.1-Flash on 8x B200: performance

This page records what this release measures, what the other engines that serve DeepSeek-V4.1-Flash
measure on the same machine with the same method, how far the result is from what the work we can
plan next would reach, and what that work is. Every number below comes from a run we can point to; a
cell that was not measured says so.

Two nodes of the same type were used: node A and node B (same GPUs, driver, CUDA version and power
limit). Every table says which node its numbers come from. Every comparison uses numbers from one node
only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on
the node. The correctness checks score outputs, not speed, so correctness runs on either node are
compared with references recorded on node B.

Sections that were not measured again for this release say so in their first line ("Carried over from
2026.12.14" or "Carried over from 2026.12.7") and keep that release's numbers, dates and builds. What
changed since 2026.12.14, and what each change measured, is in
[changes since 2026.12.14](#27-changes-since-20261214). The page of 2026.12.14 is
[PERFORMANCE-v2026.12.14.md](PERFORMANCE-v2026.12.14.md).

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.21, build `8d6a9ec57`. Sections not measured again keep the numbers of 2026.12.14 or 2026.12.7 and say so |
| Hardware | one node, 8x NVIDIA B200 (183 GB HBM3e each, 1,000 W power limit), NVLink 5 all-to-all; node A and node B are two such nodes |
| Driver / CUDA | driver 580.159.04, CUDA 13.0 |
| Model | DeepSeek-V4.1-Flash, the official checkpoint in Hugging Face format ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)); 40 layers, 384 routed experts top-6 plus one shared expert, DSpark draft (3 layers) |
| Weight formats | routed experts MXFP4 (FP4 weights with an e8m0 scale per 32 values) multiplied with FP8 activations; attention projections, shared expert and Engram projections FP8 (e4m3, 32x32 blocks, ue8m0 scales); router gate, mHC, compressor, vocabulary head BF16 |
| Parallel layout | attention data parallel over 8 GPUs (32 running requests per GPU), experts parallel over 8 GPUs (48 routed experts per GPU) |
| Speculative decoding | DSpark, draft block 5 (up to 6 tokens per verify step), on by default. New in 2026.12.21: for a request with a temperature above 0, the drafts are sampled at the request's temperature, top-p and top-k and accepted by rejection sampling, as in DeepInfer and SGLang (`[scheduler] dspark_reject_sampling = true`); greedy requests and requests with `min_p` keep greedy drafts accepted by exact match |
| Prefill | packed prefill, 65,536 tokens per step per GPU; YOCO: the consumer layers (20-39) run only each prompt's last 144 rows; every Mega mHC call splits its hidden reduction 40 ways (`DS41F_MEGA_MHC_FIXED_SPLITS`, since 2026.12.14). New in 2026.12.21: above 32,768 tokens, one long-prompt dispatch takes up to 16,384 rows and packs the waiting long prompts in arrival order, and one dispatch takes every ready long prompt's final rows (`[scheduler] long_dispatch_rows = 16384`, `long_pack = true`, `long_tails_packed = true`; were 0, `false`, `false`); a long prompt's chunks no longer pause for a decode step after each chunk (`long_prefill_interval = 0`, was 1) |
| Context | 1,048,576 tokens by default (`--max-model-len` selects the 16K, 32K, 128K or 1M tier). On the 1M tier a request whose context stays within 32,768 tokens runs on the 32K tier's geometry (its kernels, index widths, packed prefill rows and decode graphs); a longer one on the 1M tier's. The KV pool holds every running request at 32K plus one full-length 1M request per GPU (`[scheduler] long_kv_requests`) |
| Prefix cache | off by default (`prefix_cache_mb = 0`); supported with `prefix_cache_mb` > 0, and then the router sends a prompt to the GPU that holds its prefix (`router_cache_threshold` 0.5, since 2026.12.14). New in 2026.12.21: it does so even when that GPU is at its running limit (`router_capacity_divert = false`, was `true`); the balance thresholds (32 requests or a factor of 1.1) still send a request to the least-loaded GPU. A prompt that shares the start of another prompt and then differs is cached both where the two differ and at its own end (`cache_branch_snapshot = true`, new key) |
| Index-K pages | since 2026.12.21: compact (`DS41F_INDEX_K_COMPACT`, 1 when unset; was interleaved): the KV cache, the prefix cache and its host tier keep only the index-K bytes a page holds, 113,920 B per 128-token cache page instead of 548,352 B, so the same `prefix_cache_mb` holds 3.1 times the tokens (10.9M instead of 3.5M per GPU at 16384 MiB). Host-tier disk files written by 2026.12.14 are not read back |
| Engram tables | host memory by default (`engram_gpu_storage = false`) |
| Vision | on by default |
| Numerics | non-deterministic split-K order (`deterministic = false`), as the reference engine |
| Allocation pool | 40,960 MiB with image input on; on the default launch it also keeps up to 20,480 MiB of large prefill blocks for the next prefill (`DS41F_ALLOC_POOL_KEEP_HOT_MB`, since 2026.12.14) |
| Output tokens | the end-of-sequence or `stop_token_ids` token that ends an answer counts in `usage.completion_tokens` and has a logprob entry, as in SGLang and vLLM (since 2026.12.14). The official and latency methods use `ignore_eos` and fixed output lengths, so their token counts are unchanged |

All runs on this page use the release defaults of the build they name unless a row says otherwise. The default context changed from 32,768 to 1,048,576 tokens on 2026-12-04: the runs before that date ran on the 32K tier, the default then. [The 1M default against the 32K tier](#22-official-throughput-c256) compares the two in one window.

## 2. Results of this release

### 2.1 Method

- Every number on this page was measured with the project's test kit (`testkit`) against an
  OpenAI-compatible HTTP endpoint, the same client and the same request set for every engine.
- Throughput methods:
  - `perf.official`: 512 requests, 8,192 input and 1,024 output tokens each (`ignore_eos`), 256 in
    flight, closed loop, streaming. Each run starts with 64 untimed warm-up requests and a prefix-cache
    flush; the window runs from the synchronised start to the end of the last request.
  - `perf.latency`: concurrency 1, 16 and 64, short chat prompts, 256 output tokens. Each level first
    runs one untimed round at its own concurrency, then flushes the prefix cache; the timed round has
    32 requests at C1, 256 at C16 and 512 at C64.
  - `perf.mix`: mixed-load phases, described in [mixed load](#24-mixed-load).
  - `perf.agent`: long multi-turn conversations with the prefix cache on, described in
    [long multi-turn conversations](#25-long-multi-turn-conversations-prefix-cache-on).
- The cross-request prefix cache is off on every engine for every throughput number on this page
  (InferGround: release default; vLLM `--no-enable-prefix-caching`; SGLang `--disable-radix-cache`;
  TensorRT-LLM `enable_block_reuse: false`; DeepInfer has none), except the long multi-turn
  conversations, where it is on for both engines.
- `perf.official` runs twice on each server start (`--set perf.repeats=2`). The first run after a
  start is lower for most engines (kernel warm-up and autotuning: InferGround 2-10 % lower, TensorRT-LLM
  up to 29 % lower; vLLM's two runs differ by at most 4 %), so every engine is reported by its second
  run; first runs are listed where they matter.
- The 2026.12.21 release reading is an exception: one server start with one timed run after the
  warm-up. It corresponds to the "First run" column of the other tables, not to their second runs, and
  it is not compared with them ([official throughput](#22-official-throughput-c256)).
- Competitor versions are the latest releases published before 2026-12-02 00:00 UTC; releases after
  that date were not tested.
- Rules for every comparison on this page:
  - A ratio is computed only between numbers from the same node, the same method and the same
    measuring window (InferGround started at the beginning and at the end of each node's window).
    Numbers from elsewhere are listed for reference with "—" in the ratio column.
  - Every engine runs in one layout, InferGround's: data-parallel attention over 8 GPUs and experts
    parallel over 8 GPUs (DP8 + EP8). In it, each engine was run without speculative decoding and with
    the speculative decoding it supports, at two or more draft depths. Where an engine's own recipe uses
    tensor parallelism, its other settings were carried over to DP8 + EP8. Tensor-parallel layouts are
    not compared on this page.
  - Every configuration tried is listed with its reading; the best one goes into the summary table.
  - The best configuration of each engine has at least two server starts, like InferGround; the
    summary reports the mean and every reading.
  - Every compared start passed the test kit's guard (`guard: ok`, its 2 s sampler of client CPU and GPU
    utilisation).
  - Every compared start also ran under a 200 ms GPU sampler of our own (`nvidia-smi` of all GPUs every
    200 ms, load average every 5 s), which is not part of the public test kit. A gap over 1 s inside a
    measured window would have voided the start; none did. A window that ran under a host load burst
    was measured again.
  - Every compared run completed 512 of 512 requests with their full 1,024 output tokens.

### 2.2 Official throughput (C256)

Method: `perf.official` as above, release binary and release defaults.

**2026.12.21 release.** Build `8d6a9ec57`, node B, 2026-12-19/20: one server start with one timed run
after the 64 warm-up requests.

| Server start | Output tok/s (one timed run, the first after the start) | TTFT p50 / p90 | TPOT p50 | Requests ok |
|---|---:|---:|---:|---:|
| 12-19/20, 1 | 23,330.1 | 1.89 s / 3.62 s | 5.37 ms | 512 / 512 |

- This is a first run. The 2026.12.14 and 2026.12.7 tables of this page report the second run of each
  start; for InferGround the first run after a start reads 2-10 % lower than the second
  ([method](#21-method)).
- It is not compared with 2026.12.14's 24,254.7 tok/s below: that is the mean of the second runs of two
  starts on node A, this is the first run of one start on node B, and numbers from the two nodes are
  never compared. The changes of this release were each measured against the build without them, in one
  window, in [changes since 2026.12.14](#27-changes-since-20261214).
- No competitor was measured in this window.

**2026.12.14 release candidate** (carried over from 2026.12.14). Main `3ecb0337a`, which holds the
release's DeepSeek-V4.1-Flash code (the release candidate `436055eeb` adds only a GLM-5.3 start-up change
and the version string to it). Node A, 2026-12-12, 03:59 to 04:18 (UTC+7): two starts alternated with DeepInfer (DeepInfer, InferGround,
InferGround, DeepInfer).
- Every start: guard `ok`, no stall of our 200 ms sampler, no build or gate process on the host, 512 / 512
  requests with their full 1,024 tokens.
- All 8 GPUs reported the default of 40 Mega mHC splits.

| Server start | Output tok/s (second run) | First run | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|---:|
| 12-12, 1 | 24,129.0 | 23,342.0 | 1.75 s / 3.07 s | 5.03 ms / 7.17 ms | 512 / 512 |
| 12-12, 2 | 24,380.4 | 23,229.2 | 1.71 s / 3.11 s | 5.02 ms / 7.26 ms | 512 / 512 |
| **Mean** | **24,254.7** | | | | |

- The comparison with DeepInfer in the same window is in [node A's summary](#32-summary-on-node-a-c256).
- Readings from different windows are not compared on this page. What each change from 2026.12.7 to
  2026.12.14 gained, against the build without it in one window, is in
  [2026.12.14's changes since 2026.12.7](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127).

The rest of this section is carried over from 2026.12.7.

Node A has two windows:

- 2026-12-02: three starts, the first, the middle and the last runs of the window in which the competitors
  of [node A's summary](#32-summary-on-node-a-c256) were measured. SGLang is compared in this window.
- 2026-12-03, 09:58 to 10:37 (UTC+7): two starts, alternated with DeepInfer. DeepInfer is compared in
  this window.
  - The order was an earlier build, these release defaults, these defaults with the Engram tables in GPU
    memory, then DeepInfer; then the same four in reverse.
  - Each of the four had two starts.

The two 2026-12-01 starts are listed as further readings.

| Server start | Output tok/s (second run) | First run | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|---:|
| 12-02, 1 | 23,382.1 | 22,300.1 | 1.90 s / 3.43 s | 4.92 ms / 7.04 ms | 512 / 512 |
| 12-02, 2 | 22,411.9 | 21,866.1 | 1.90 s / 3.46 s | 5.49 ms / 7.78 ms | 512 / 512 |
| 12-02, 3 | 22,876.6 | 20,670.2 | 1.99 s / 3.64 s | 5.05 ms / 7.02 ms | 512 / 512 |
| **Mean of the 12-02 starts** | **22,890.2** | | | | |
| 12-03, 1 | 24,034.8 | 21,554.5 | 1.88 s / 3.36 s | 4.82 ms / 6.84 ms | 512 / 512 |
| 12-03, 2 | 23,740.4 | 22,822.9 | 1.88 s / 3.41 s | 4.99 ms / 6.91 ms | 512 / 512 |
| **Mean of the 12-03 starts** | **23,887.6** | | | | |
| 12-01, 1 | 23,617.0 | 22,123.1 | 1.88 s / 3.34 s | 5.22 ms / 7.43 ms | 512 / 512 |
| 12-01, 2 | 24,270.4 | 22,367.8 | 1.85 s / 3.27 s | 4.96 ms / 6.62 ms | 512 / 512 |

The seven second runs span 22,411.9-24,270.4 tok/s (7.9 % of their mean). The three 12-02 runs span
4.2 %, the two 12-03 runs 1.2 %.
- All seven runs have guard `ok`.
- The 12-02 and 12-03 windows also had our 200 ms sampler, with no stall. The 12-01 starts ran without it.
- Load average was 16-25 in the 12-02 window and 15-16 in the 12-03 window.
  - Most of it is InferGround itself: its 8 rank processes keep about 15 host cores busy while they serve.
  - So a load average of 16 is the floor of an InferGround start, not a sign of other work on the host.
- **Where the spread comes from.**
  - Every start has the same waves of requests and the same decode speed.
  - What differs is how long decoding requests wait while prefill runs: 8.99-11.25 s in the five sampled
    starts above. The reading follows that time.
  - In the 12-03 window, the slow starts ran prefill at about the same SM clock as the fast ones (1,850
    MHz against 1,866 MHz on average). But they drew less power: 855-882 W against 892-898 W. So the GPUs
    waited part of the time; the power cap did not slow them.
  - Node A has 75 starts of this and earlier builds with the same 40,960 MiB allocation pool, from
    2026-11-23 to 12-02. In 14 of them, about one in five, the wait was more than 0.6 s above the mean.
    Those starts read 2.7 % lower on average than the others, at most 5.9 % lower. Start 2 of 12-02 is
    one of them.
  - What the GPUs wait for is not known yet; it is a follow-up in [next optimizations](#6-next-optimizations).
- In the 12-03 window, a build from 2026-11-24 read 23,309.9 and 22,749.6 tok/s. This release does not
  read lower than it.

Node B. The three 2026-12-02/03 starts were the first, the middle and the last runs of the window
(2026-12-02 22:15 to 2026-12-03 04:59, UTC+7) in which the competitors of
[node B's summary](#33-summary-on-node-b-c256) were measured; they are the ones compared. The two
2026-12-01 starts are listed as further readings.

| Server start | Output tok/s (second run) | First run | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|---:|
| 12-02/03, 1 | 23,545.8 | 21,355.3 | 2.08 s / 3.39 s | 4.98 ms / 7.25 ms | 512 / 512 |
| 12-02/03, 2 | 22,993.7 | 22,463.7 | 1.93 s / 3.77 s | 5.03 ms / 7.02 ms | 512 / 512 |
| 12-02/03, 3 | 23,922.4 | 21,745.8 | 1.95 s / 3.62 s | 4.85 ms / 6.86 ms | 512 / 512 |
| **Mean of the 12-02/03 starts** | **23,487.3** | | | | |
| 12-01, 1 | 24,010.0 | 21,829.4 | 1.88 s / 3.34 s | 4.90 ms / 6.71 ms | 512 / 512 |
| 12-01, 2 | 23,577.0 | 22,092.1 | 1.96 s / 3.65 s | 5.01 ms / 7.00 ms | 512 / 512 |

The five second runs span 22,993.7-24,010.0 tok/s (4.3 % of their mean); the three 12-02/03 runs span
4.0 %.
- All five runs have guard `ok`.
- The 12-02/03 window also had our 200 ms sampler: no stall, load average 7-12 inside InferGround's
  measured windows. The 12-01 starts ran without it.

**The 1M default against the 32K tier.** Node B, 2026-12-04, 22:03 to 22:39 (UTC+7): three starts
with `--max-model-len 32768` and three at the 1M default, alternated, 32K first.
- The build is the release's except for requests that run past 32,768 tokens: how they reserve KV
  memory, how they are scheduled and how their long steps run.
- The official requests stay within 32,768 tokens (8K prompts), so every request ran on the 32K
  geometry in both.

| Server start | Output tok/s (second run) | First run | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|---:|
| 32K, 1 | 24,331.0 | 21,873.7 | 1.86 s / 3.40 s | 4.83 ms / 6.62 ms | 512 / 512 |
| 1M, 1 | 23,935.7 | 22,588.3 | 1.97 s / 3.49 s | 4.89 ms / 6.92 ms | 512 / 512 |
| 32K, 2 | 22,881.0 | 22,343.1 | 2.02 s / 3.60 s | 5.50 ms / 7.56 ms | 512 / 512 |
| 1M, 2 | 24,082.3 | 22,383.8 | 1.92 s / 3.55 s | 4.78 ms / 7.11 ms | 512 / 512 |
| 32K, 3 | 24,382.7 | 21,989.3 | 1.87 s / 3.40 s | 4.91 ms / 6.69 ms | 512 / 512 |
| 1M, 3 | 24,553.3 | 22,702.2 | 1.84 s / 3.35 s | 4.68 ms / 6.71 ms | 512 / 512 |
| **Mean, 1M default** | **24,190.4** | | | | |
| **Mean, 32K tier** | **23,864.9** | | | | |

- The 1M default reads 1.4 % above the 32K tier. That is inside the spread of either arm (Welch t 0.62
  on the three runs each), so the two run at the same speed.
- All six runs have guard `ok` and no stall of our 200 ms sampler.
- Peak GPU memory was 148-152 GiB at 1M against 137-142 GiB at 32K. Of that, the KV pool is 4.2 GiB
  larger at 1M (9.1 against 4.9 GiB per GPU), for one full 1M request.
- The mixed load at the 1M default against the 32K tier is in [mixed load](#24-mixed-load).

### 2.3 Other concurrencies

Carried over from 2026.12.14: not measured again for this release.

Method: `perf.latency` as above, release binary and release defaults, node A, one timed round per level.

**2026.12.14 release candidate.** Main `3ecb0337a`, node A, 2026-12-12: the second release-candidate start
of [official throughput](#22-official-throughput-c256), right after its official runs.

| Level | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|
| C1 | 308.8 | 43.9 ms / 57.2 ms | 3.12 ms / 3.94 ms | 32 / 32 |
| C16 | 2,817.8 | 46.5 ms / 65.9 ms | 5.28 ms / 6.70 ms | 256 / 256 |
| C64 | 6,989.6 | 54.0 ms / 71.2 ms | 8.26 ms / 10.75 ms | 512 / 512 |

**2026.12.7** (carried over): one server start of its own.

| Level | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 | Requests ok |
|---|---:|---:|---:|---:|
| C1 | 300.1 | 43.4 ms / 45.7 ms | 3.26 ms / 4.06 ms | 32 / 32 |
| C16 | 2,625.7 | 51.5 ms / 72.2 ms | 5.66 ms / 7.16 ms | 256 / 256 |
| C64 | 6,570.3 | 58.8 ms / 78.0 ms | 8.86 ms / 11.45 ms | 512 / 512 |

The competitors were not measured at these levels.

### 2.4 Mixed load

Carried over from 2026.12.14: not measured again for this release.

**2026.12.14 release candidate against DeepInfer.** Main `3ecb0337a`, node A, 2026-12-12, 04:25 to 04:46
(UTC+7): one server start each, InferGround first, each running `soak_mix` and then `schema10` (method
below).
- Prefix caches are off on both sides.
- Every start ran under our 200 ms sampler with no stall and no build or gate process on the host.
- No request failed or was cut, and DeepInfer's JIT caches did not grow.

| Phase | InferGround tok/s | TTFT p50 / p90 | DeepInfer tok/s | TTFT p50 / p90 | InferGround / DeepInfer |
|---|---:|---:|---:|---:|---:|
| soak_mix | 28,555.4 | 0.190 s / 0.335 s | 26,333.9 | 0.818 s / 1.130 s | **1.08x** |
| schema10 | 33,558.8 | 0.180 s / 0.319 s | 29,058.7 | 0.756 s / 1.054 s | **1.15x** |

- On both phases each of InferGround's 12 batches is above each of DeepInfer's (one-sided Welch test on the
  batch values, p < 1e-9).
- In 2026.12.7's window (below) the same pairs read 0.95x and 1.03x. The changes behind the difference are
  in [2026.12.14's changes since 2026.12.7](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127); the
  largest is that constrained rows no longer wait for their grammar masks before the forward.
- **Output counts.** Since 2026.12.14, InferGround counts the end-of-sequence token that ends an answer, as
  SGLang and vLLM do. Answers that end that way carry 0.13-0.18 % of each side's output tokens. However
  DeepInfer counts that token, the ratios above move by at most that share.
- 2026.12.7 ran `schema10` in one start together with `greedy` and `t07`, and `soak_mix` in a start of its
  own; here both phases share one start, on both sides.

The rest of this section is carried over from 2026.12.7, except the SGLang reading, which is withdrawn
(below).

Method: testkit `perf.mix`. Each phase is a closed loop of streamed chat requests at concurrency 256:

- `greedy`: ShareGPT conversations, temperature 0.
- `t07`: the same at temperature 0.7.
- `schema10`: 10 % of the requests ask for JSON-schema output.
- `disconnect5`: 5 % of the clients disconnect mid-stream.
- `soak_mix`: ShareGPT, long documents, tool calls, structured output and 5 % disconnects together.

A phase warms up for 45 s, measures for 180 s and drains for up to 60 s. The window is cut into 12
batches; the test passes when no phase is significantly slower (output rate) or worse (TTFT p50 / p90)
than the competitor reference, by one-sided Welch tests on the batch values. Prefix caches are off on
both sides.

Node A, all on 2026-12-02 in one window, every run under our 200 ms sampler with no stall:

- InferGround: release binary and release defaults; one server start for `greedy`, `t07` and
  `schema10` together, one for `disconnect5`, one for `soak_mix`.
- DeepInfer: its best official configuration ([DeepInfer](#34-deepinfer)) through the same front, with
  the same split into three server starts.
- One run per phase on each side.

| Phase | InferGround tok/s | TTFT p50 / p90 | DeepInfer tok/s | TTFT p50 / p90 | InferGround / DeepInfer |
|---|---:|---:|---:|---:|---:|
| greedy | 35,423.4 | 0.189 s / 0.356 s | 30,340.7 | 0.730 s / 1.049 s | 1.17x |
| t07 | 35,354.8 | 0.177 s / 0.327 s | 29,811.3 | 0.730 s / 1.038 s | 1.19x |
| schema10 | 30,199.9 | 0.185 s / 0.343 s | 29,238.8 | 0.751 s / 1.048 s | 1.03x |
| disconnect5 | 36,052.4 | 0.169 s / 0.299 s | 29,227.2 | 0.739 s / 1.088 s | 1.23x |
| soak_mix | 25,672.3 | 0.197 s / 0.356 s | 27,117.8 | 0.797 s / 1.105 s | **0.95x** |

- On `soak_mix`, DeepInfer's output rate is 5.6 % higher than ours; our TTFT p50 is 4.1 times lower.
  The cause had not been analysed when this was measured; what was found and changed since is in
  [2026.12.14's changes since 2026.12.7](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127).
- On 2026-12-01 the same `soak_mix` pair read 25,478.2 (InferGround, without our sampler) and
  26,758.9 tok/s (DeepInfer).
- InferGround's first `disconnect5` run of the window read 30,083.0 tok/s.
  - During it, the host's load average fell from 75 to 35.
  - Its first 8 of 12 batches ran at 24-29 thousand tok/s, its last 4 at 36 thousand.
  - It was measured again after the host load had settled; the table has the second run.
- No request failed or was cut in any run of the table.
- **SGLang on `soak_mix`: withdrawn.** The 2026.12.7 page listed one SGLang 0.5.23 start on `soak_mix`
  (2,395.1 tok/s, InferGround 10.7 times its rate). That reading does not meet our rules for comparing engines,
  and this page no longer uses it:
  - a ratio above 3 is treated as a measurement error until its cause is found, and this one was not;
  - SGLang ran `soak_mix` 4.9 times slower than its own official reading (11,700.6 tok/s), which points at its
    scheduling settings, not at the engine;
  - it ran with its official launch command plus a longer context, not with settings tuned for this load
    (for example its prefill-decode interval and scheduling policy), and its first batch (649 tok/s) suggests
    kernels still loading inside the measured window.
  SGLang will be measured again on the mixed load, tuned for it, for a later release.
- vLLM and TensorRT-LLM were not measured on the mixed load.

**The 1M default against the 32K tier.** Node B, 2026-12-04 22:40 to 2026-12-05 00:35 (UTC+7).
- Build: the same as the 1M comparison in [official throughput](#22-official-throughput-c256).
- Starts: `greedy`, `t07` and `schema10` on one server start, `disconnect5` and `soak_mix` on another.
  Each set ran on four starts in the order 32K, 1M, 1M, 32K, so each arm had two starts.
- Every request stayed within 32,768 tokens.

| Phase | 1M tok/s (mean of 2) | 32K tok/s (mean of 2) | 1M / 32K | TTFT p50, 1M / 32K | TTFT p90, 1M / 32K |
|---|---:|---:|---:|---:|---:|
| greedy | 35,371.1 | 35,511.7 | 0.996x | 0.188 s / 0.187 s | 0.357 s / 0.357 s |
| t07 | 35,153.9 | 35,186.4 | 0.999x | 0.179 s / 0.179 s | 0.336 s / 0.334 s |
| schema10 | 30,146.2 | 30,118.2 | 1.001x | 0.183 s / 0.185 s | 0.346 s / 0.346 s |
| disconnect5 | 35,837.6 | 35,937.2 | 0.997x | 0.168 s / 0.168 s | 0.303 s / 0.301 s |
| soak_mix | 25,729.5 | 25,863.8 | 0.995x | 0.198 s / 0.199 s | 0.359 s / 0.358 s |

- Two starts of the same arm differ by up to 0.3 % on a phase.
- On `greedy` and `soak_mix`, both 1M starts read below both 32K starts, by 0.4 % and 0.5 % on the
  means.
- TTFT p50 and p90 are within 1.1 % of each other on every phase.
- All eight starts have guard `ok` and no stall of our sampler; no request failed or was cut.

### 2.5 Long multi-turn conversations (prefix cache on)

The agentic load (`perf.agent`) replays AgentX's corpus of coding-agent sessions with AgentX's own
harness (agentx-harness 1.0.14, corpus agentx-cc-traces-weka-062126): every request sends the session's
whole history with its recorded output length (`ignore_eos`), subagents fan out as recorded, and each
session waits its recorded tool time between turns (capped at 300 s). 256 sessions are in flight; the
window is 900 s after the harness warm-up, on node B. InferGround runs the release defaults with the
prefix cache and the host tier on (`prefix_cache_mb = 16384`, `--kv-host-cache-size auto`, 64 GiB per
GPU) and no other key set. SGLang (nightly image `nightly-dev-20261107-e45e1d0c`) runs its
long-conversation configuration: radix cache and HiCache (ratio 2) on, `--schedule-policy
shortest-prefill-first`, `--prefill-decode-interval 128`, DSpark with 6 draft tokens, DP attention over 8
GPUs and EP8, behind sglang-router 0.3.2 (cache-aware, DP-aware).

| | 2026.12.14 defaults | 2026.12.21 defaults | SGLang e45e1d0c |
|---|---:|---:|---:|
| Total tok/s | 309,297 | 1,187,931 | 908,286 |
| Total / SGLang | 0.34 | **1.31** | — |
| Output tok/s | 2,626 | 9,075 | 6,210 |
| Requests completed in the window | 3,271 | 9,006 | 6,303 |
| Prefix cache hit rate | 0.833 | 0.956 | 0.975 |
| TTFT p50 / p90 | 1.27 / 104 s | 1.98 / 7.82 s | 2.33 / 11.72 s |
| TTFT p90, prompts under 8K / 8K-32K / 32K and over | — | 19.2 / 26.2 / 4.3 s | 12.6 / 72.7 / 9.7 s |
| Decode speed per request, p50 | — | 121 tok/s | 152 tok/s |

Each column is one run. Total throughput with the 2026.12.21 defaults is 1.31 times SGLang's. Of the
2026.12.14 defaults there are two runs, 0.34 and 0.35 times SGLang's; the table shows the one with every
reading. The 2026.12.21 column is build `fc69628ae`; the release adds the page-order fix listed in the
changes below.

Short prompts wait longer for their first token than on SGLang: under 8K tokens p90 is 19.2 s against
12.6 s, because they share prefill steps with long prompts' chunks (see Known limitations in the release
notes). At p90, prompts of 8K tokens and longer, 93 % of the requests, reach their first token sooner
than on SGLang.

**Why this ratio is not the official one.** The official method sends the next request as soon as one
ends, so its ratio measures the engines alone. Here a session's cycle on this load is 26.4 s: 11.5 s for
the request (time to first token and decode) and 14.8 s of waiting, mostly the recorded tool time, which
no engine shortens (SGLang: 16.2 and 21.5 s). Cutting the time per request by a given share therefore
raises throughput by less than half that share, so the two ratios measure different things and are not
compared.

### 2.6 Accuracy and correctness

**Correctness and API, 2026.12.21 release** (build `8d6a9ec57`, node B, the test kit's `correctness` and
`api` suites with the release defaults). Every `correctness` check passed. Every `api` case passed but
one, `api.structured.json_object`: 52 of 150 replies were valid JSON at `max_tokens` 256, and every
failure was a reply cut off at those 256 tokens. SGLang 0.5.23 on the same questions read 41 of 150, with
109 cut off. JSON schema and regular-expression outputs were valid in 150 of 150 on both engines. The
case fails because 256 tokens are too few for these questions on either engine: it is a limit of the test
method, not a defect.

**Long-run stability, 2026.12.21 release.** The 6-hour soak of this build is in progress; its result will
be published on the next release's performance page.

The rest of this section is carried over from 2026.12.14: accuracy was not measured again for this
release.

**2026.12.14 release candidate.** Main `3ecb0337a`, node B, 2026-12-12, 04:35 to 04:58 (UTC+7). The
correctness check of the 40-split change is in
[2026.12.14's changes since 2026.12.7](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127).

Method: testkit `accuracy` suite, greedy decoding (temperature 0), one run per set, release binary with
release defaults. The reference is DeepInfer with the same items and prompts (the reference run of
2026.12.7). A set passes when the paired difference is within 2 standard errors (`z <= 2`). The
2026.12.7 column is that release's reading, for comparison.

| Set | Items | 2026.12.14 release candidate | 2026.12.7 | DeepInfer | z | Verdict |
|---|---:|---:|---:|---:|---:|---|
| GSM8K | 1,319 | 0.9181 | 0.9212 | 0.9158 | 0.21 | PASS |
| GPQA Diamond | 198 | 0.7525 | 0.7323 | 0.7778 | 0.59 | PASS |
| MMMU (image) | 512 | 0.6699 | 0.6699 | 0.6875 | 0.60 | PASS |
| MMLU-Pro | 1,400 | 0.8407 | 0.8493 | 0.8507 | 0.73 | PASS |
| LongBench-v2 (short), 1M context (release default) | 171 | **0.6023** | - | 0.5965 | 0.11 | PASS |
| LongBench-v2 (short), `--max-model-len 65536` | 171 | 0.6023 | 0.6023 | 0.5965 | 0.11 | PASS |

- No request failed in any set.
- Answers cut off by the length limit are about as frequent as DeepInfer's in every set (Fisher p >= 0.37);
  MMMU has no DeepInfer baseline for this.
- LongBench-v2 has items of up to about 61K tokens. In 2026.12.7 both engines were started with
  `--max-model-len 65536` for this set, because the default then was 32,768 tokens and longer requests
  were rejected with a context-length error.
- The default is now 1,048,576 tokens, so the release candidate's LongBench-v2 reading is the run at that
  default. The 65,536-token run is kept as the like-for-like reading against DeepInfer, which is started
  with `--max-model-len 65536`. Both runs score 0.6023 on the same 171 items.
- Every node-B run is wrapped in a GPU sampler that checks each measured throughput window for host
  stalls. An accuracy run has no throughput window, so the sampler reports `NO_WINDOWS` (exit code 6).
  That is expected for an accuracy run and is not a failure. testkit's own verdict is PASS for all four
  runs.

**Correctness, 2026.12.14 release candidate** (`436055eeb`, testkit `correctness` suite in three parts,
node A, 2026-12-12, 07:31 to 08:57 (UTC+7)). The test kit starts each server with the release defaults plus
the prefix cache on (`prefix_cache_mb = 1024`), which it adds to every correctness launch. With the cache on,
the router follows prompt prefixes (`router_cache_threshold` 0.5, the default since 2026.12.14). The cache
checks add the host-memory tier (512 GiB) and the disk tier where they test them. The references are the
test kit's stored results, recorded on node B: DeepInfer for the greedy and sampling checks, SGLang 0.5.23
(tensor parallel 8) for the logprobs.

| Check | Result | Gate |
|---|---|---|
| greedy agreement with DeepInfer, 506 prompts, two passes | 439 / 504 identical outputs (0.871) | >= 0.83 |
| our own run-to-run agreement | 459 / 504 (0.911) | >= 0.85 (DeepInfer's own: 446 / 504) |
| chat-path greedy divergence from DeepInfer | no earlier than DeepInfer's from itself (p = 0.26) | p >= 0.01 |
| logprobs vs SGLang | mean abs. error 0.034, top-1 match 0.999 | <= 0.05, >= 0.98 |
| speculative decoding on vs off, same prompts | 444 / 504 identical outputs (0.881) | >= 0.83 |
| cache hit vs no hit, 64 prompts per tier: GPU / host memory / disk | 0.844 / 0.828 / 0.797 identical (our own run-to-run without hits: 0.875 / 0.813 / 0.781) | >= 0.772 / 0.700 / 0.666 |
| logprobs on GPU cache hits | mean abs. error 0.0 (SGLang's: 0.222), argmax 32 / 32 | <= SGLang's + 0.05, all argmax |
| sampling (self and against DeepInfer, top-k / top-p / min-p limits, not greedy), stop tokens, cache hits on generated text | pass | |

- Chat-path self-consistency (reported by the test kit without a gate: 510 replies, two greedy passes, each
  with its own `cache_salt`, so the second pass does not hit the first one's cache; DeepInfer's is 0.175)
  is lower with the test kit's cache-on launch, not with the release defaults. A single run of this measure
  can vary a lot: three runs of one DeepSeek-V4-Pro binary with one launch read 0.690 to 0.863.
  - release defaults (prefix cache off), node A, 2026-12-12, three runs: 0.922 / 0.941 / 0.922, mean 0.928,
    against 2026.12.7's 0.928 (one run, also with its release defaults, node B). In the same runs the greedy
    checks read 442 / 449 / 447 of 504 (own) and 436 / 430 / 432 (against DeepInfer), all passing;
  - the correctness launch above (`prefix_cache_mb = 1024`), one run: 0.826. Builds of 2026-12-11 read 0.761
    to 0.839 with the same launch.

**Cache and overload, 2026.12.14 release candidate** (`436055eeb`, node A, 2026-12-12, 19:35 to 19:56
(UTC+7)). The cache check runs with the correctness launch above: release defaults plus
`prefix_cache_mb = 1024`, with the router following prompt prefixes. The overload ramp runs with the release
defaults (prefix cache off), as the test kit launches its stability checks. The gates are the test kit's
own; these checks have no competitor reference.

| Check | Result | Gate |
|---|---|---|
| multi-turn chat (`cache` suite): 256 conversations, each turn re-sends the whole history, replies of at most 128 tokens (1,257 turns) | 0.945 of the previous turn's prompt served from the cache | >= 0.8 |
| concurrency ramp (`stability` suite): 120 s each at 0.25, 0.5, 1, 1.5 and 2 times the server's capacity of 1,280 requests (256 running plus 1,024 waiting) | up to 1x every request is answered (32,320 / 34,688 / 35,328); at 1.5x and 2x the requests beyond capacity are refused with 503 (443,314 and 324,176) while 35,328 and 35,584 complete; the server passes its health check afterwards | only 200, 503 or 429; no refusal up to 1x |

- The hit ratio counts only the previous turn's prompt as cacheable, not its reply, so it is a lower bound.

### 2.7 Changes since 2026.12.14

Each change was measured against the build without it, one on top of another (each baseline already had
the changes above it), so their gains do not add up. Long-conversation readings are the load of [long
multi-turn conversations](#25-long-multi-turn-conversations-prefix-cache-on) on node B, one run per build
unless a row says otherwise, given as total throughput over SGLang's. Official readings ran on node A
with one timed run per server start (the first run, not the second run that the 2026.12.14 and 2026.12.7
tables of this page report), the arms alternated.

| Change | Default | Measured | Greedy outputs |
|---|---|---|---|
| Three serving keys for long multi-turn conversations: the router follows a prompt's prefix even to a GPU at its running limit (`router_capacity_divert = false`), long prompts' chunks do not pause for decode steps (`long_prefill_interval = 0`), and a prompt is also cached where it branches off another (`cache_branch_snapshot = true`) | on; the first and third act only with `prefix_cache_mb` > 0, the second only on prompts over 32K tokens | Long conversations, with the four settings of the next row on: 0.64 -> 0.89 (router) -> 1.01 (interval) -> 1.05 (branch snapshot; 1.06 and 1.04 in two runs). A subagent's first turn reuses 29 % of its prompt instead of 8 %. Official, two starts each (ABBA): 22,452 -> 23,670 tok/s (1.054), no loss | unchanged with the prefix cache off; with it on, a branch-snapshot hit gives the same first-token top-5 as an ordinary hit (argmax 32 of 32) |
| Four settings that go with them: long-prompt dispatches of up to 16,384 rows packing several prompts, every ready long prompt's final rows in one dispatch (`long_dispatch_rows`, `long_pack`, `long_tails_packed`), and compact index-K pages (`DS41F_INDEX_K_COMPACT`) | on; the long-prompt keys act only on prompts over 32K tokens | Long conversations: with only the three keys above, 0.26; with all seven, 1.05 (two runs). Without compact pages the device prefix cache holds a third as many tokens, the KV cache runs full, and 286 GB came back from the host tier against 4.7 GB. Official, two starts each (ABBA): 22,793 -> 23,968 tok/s (1.052); only the compact pages act there | changed, within run-to-run variation: of 64 short greedy prompts, 56 gave the same output in both arms, against 57 and 54 between two passes of the same arm (non-deterministic build); a test of sampled outputs found no difference (Bonferroni p 0.61) |
| Rejection sampling for sampled requests (`dspark_reject_sampling`) | on | Long conversations: tokens per verify step 2.86 -> 3.27; 1.05 (two runs) -> 1.08. Official (greedy), two starts each (ABBA): 22,880 -> 23,012 tok/s (1.006). About 64 MiB more memory per GPU | unchanged (greedy requests keep exact-match drafts); sampled outputs change token by token but not in distribution (Bonferroni p 0.08 and 1.0; two runs of the same code 1.0) |
| With the prefix cache on, a finishing request and a prompt's capture copy only the tokens the cache does not hold yet | always | Long conversations: 1.08 -> 1.21. A finishing request cost its GPU 17.7 ms per 100K tokens of conversation, now 3.0 ms; rounds where one GPU was still copying while the others waited fell from 3,884 to 996. The official method runs with the prefix cache off and does not reach this code | unchanged: hits against misses bitwise equal in the four cache-equivalence cases |
| A verify step rewrites only the rows of its block table whose slot changed, in place in the page-locked buffer the graph reads | always | At 60K-token contexts that part of a step's host work went from 0.9 to 0.01 ms with 8 rows and from 1.9 to 0.01 ms with 16 rows, and the step's launch from 11.9 to 10.6 ms and from 13.9 to 11.9 ms. Long conversations: 1.21 -> 1.31. Official, four starts each (ABAB): 23,703 -> 24,083 tok/s (1.016), within run-to-run noise | unchanged: hits against misses bitwise equal in the four cache-equivalence cases |
| With the prefix cache on, freed cache pages come back in ascending order, as in SGLang's sorted free list, so a hit's install and a capture copy runs of pages | always | Once the cache is full, a hit's install and a capture copy runs of consecutive pages instead of one page at a time. The official method runs with the prefix cache off and does not reach this code | unchanged: hits against misses bitwise equal in the four cache-equivalence cases |

- **Cache equivalence.** Each of the last three changes ran the test kit's four cache-equivalence cases
  on node A (device, host tier, first-token logprobs, generated tokens) with the change on; all passed.
- **Official throughput.** The 2026.12.21 release build read 23,330.1 tok/s on node B, one timed run of
  one server start, the first after the warm-up ([official throughput](#22-official-throughput-c256)). It
  is not compared with 2026.12.14's reading, which is the mean of second runs on node A, and no
  competitor was measured in its window.

## 3. Competitors

No competitor was measured again on the official method or the mixed load for 2026.12.21. SGLang was
measured on the long multi-turn conversations of this release
([long multi-turn conversations](#25-long-multi-turn-conversations-prefix-cache-on)); its configuration
there is given in that section. DeepInfer was measured against the 2026.12.14 release candidate on node A
([node A's summary](#32-summary-on-node-a-c256), [mixed load](#24-mixed-load)), carried over from
2026.12.14. Every other competitor reading and ratio below is carried over from 2026.12.7: it was measured in 2026.12.7's windows against
2026.12.7 (engine versions published before 2026-12-02). vLLM 0.35.0 has been released since; it was not
measured for this page.

### 3.1 Which engines support DeepSeek-V4.1-Flash

| Engine | Supports it | Evidence |
|---|---|---|
| DeepInfer | yes, the reference implementation | deepseek-ai/DeepInfer (https://github.com/deepseek-ai/DeepInfer) at commit `774ce244`: its model registry lists `DeepseekV41ForCausalLM`, the architecture of the checkpoint |
| vLLM | yes | vLLM 0.34.0 registers `DeepseekV41ForCausalLM` (`vllm/model_executor/models/registry.py`), with DSpark speculative decoding as method `dspark` |
| SGLang | yes | SGLang 0.5.23 ships `deepseek_v4.py` (with the V4.1 variant), `deepseek_v4_dspark.py` and `deepseek_v41_vit.py` under `python/sglang/srt/models/` |
| TensorRT-LLM | yes | TensorRT-LLM 1.4.0rc4 ships `modeling_deepseekv41.py` in its PyTorch backend (`tensorrt_llm/_torch/models/`) and registers `DeepseekV41ForCausalLM` there |

### 3.2 Summary on node A (C256)

Method: `perf.official`, second run of each server start, in three windows. Every start: guard `ok`, no
stall of our 200 ms sampler, 512 / 512 requests with their full 1,024 tokens. Launch commands are in each
engine's section.

2026-12-12 window, 03:59 to 04:18 (UTC+7): the 2026.12.14 release candidate and DeepInfer alternated,
two starts each (DeepInfer, InferGround, InferGround, DeepInfer).

| Engine | Version | Configuration | Server starts | Output tok/s (each start; mean) | TTFT p50 / p90 (each start) | TPOT p50 / p90 (each start) | InferGround / engine |
|---|---|---|---:|---:|---:|---:|---:|
| **InferGround** | 2026.12.14 release candidate (`3ecb0337a`) | release defaults | 2 | 24,129.0; 24,380.4; **mean 24,254.7** | 1.75 s / 3.07 s; 1.71 s / 3.11 s | 5.03 ms / 7.17 ms; 5.02 ms / 7.26 ms | 1.00x |
| DeepInfer | `774ce244` | DP8 + EP8, DSpark 5 | 2 | 22,774.0; 21,922.1; **mean 22,348.0** | 1.97 s / 3.79 s; 1.94 s / 3.78 s | 4.92 ms / 6.95 ms; 4.96 ms / 7.39 ms | 1.09x |

- **The 2026.12.14 release candidate against DeepInfer: 1.09x (+8.5 %)**, 24,254.7 against 22,348.0 tok/s.
  Both InferGround starts read above both DeepInfer starts.
- DeepInfer's two starts averaged 0.8 % below its six earlier starts on node A (22,536 tok/s), within the
  1.9 % by which one of its starts varies.
- TPOT p50 is 4.9-5.0 ms on both sides; our TTFT p50 is 0.23 s lower (1.73 s against 1.96 s, means of
  the two starts).
- The DeepInfer starts had no first-time kernel loads (its JIT caches did not grow) and no request failed.

The two windows below are 2026.12.7's (carried over).

2026-12-02 window: InferGround started first, between the competitors and last.

| Engine | Version | Configuration | Server starts | Output tok/s (each start; mean) | TTFT p50 / p90 (each start) | TPOT p50 / p90 (each start) | InferGround / engine |
|---|---|---|---:|---:|---:|---:|---:|
| **InferGround** | 2026.12.7 | release defaults | 3 | 23,382.1; 22,411.9; 22,876.6; **mean 22,890.2** | 1.90 s / 3.43 s; 1.90 s / 3.46 s; 1.99 s / 3.64 s | 4.92 ms / 7.04 ms; 5.49 ms / 7.78 ms; 5.05 ms / 7.02 ms | 1.00x |
| DeepInfer | `774ce244` | DP8 + EP8, DSpark 5 | 3 | 22,776.4; 22,936.9; 21,651.9; **mean 22,455.1** | 1.91 s / 3.75 s; 1.88 s / 3.73 s; 1.95 s / 3.75 s | 4.92 ms / 6.91 ms; 4.87 ms / 6.95 ms; 5.36 ms / 7.48 ms | 1.02x |
| SGLang | 0.5.23 | DP8 + EP8, DSpark 3 | 3 | 12,138.1; 11,613.0; 11,350.8; **mean 11,700.6** | 2.21 s / 6.73 s; 2.43 s / 6.82 s; 2.45 s / 6.89 s | 13.04 ms / 17.39 ms; 13.75 ms / 18.34 ms; 13.75 ms / 18.69 ms | 1.96x |

2026-12-03 window, 09:58 to 10:37 (UTC+7): InferGround and DeepInfer alternated, two starts each
([official throughput](#22-official-throughput-c256) gives the order).

| Engine | Version | Configuration | Server starts | Output tok/s (each start; mean) | TTFT p50 / p90 (each start) | TPOT p50 / p90 (each start) | InferGround / engine |
|---|---|---|---:|---:|---:|---:|---:|
| **InferGround** | 2026.12.7 | release defaults | 2 | 24,034.8; 23,740.4; **mean 23,887.6** | 1.88 s / 3.36 s; 1.88 s / 3.41 s | 4.82 ms / 6.84 ms; 4.99 ms / 6.91 ms | 1.00x |
| DeepInfer | `774ce244` | DP8 + EP8, DSpark 5 | 2 | 22,887.4; 22,956.2; **mean 22,921.8** | 2.05 s / 3.77 s; 1.95 s / 3.73 s | 4.93 ms / 6.87 ms; 4.86 ms / 6.96 ms | 1.04x |

- **InferGround against DeepInfer: 1.04x (+4.2 %).** This is the 12-03 window, in which the two
  engines alternated: 23,887.6 against 22,921.8 tok/s.
- **The 12-02 window read 1.02x** (22,890.2 against 22,455.1). It is kept here as a reading, not as the
  comparison.
  - InferGround's three starts there averaged 2.5 % below the mean of 21 starts of this and earlier
    builds with the same defaults on node A, from 2026-11-27 to 12-02 (23,480 tok/s).
  - DeepInfer's three starts averaged 0.4 % below its six starts on node A, from 2026-11-23 to 12-02
    (22,536 tok/s).
  - One start's reading varies by about 2.3 % (standard deviation) for InferGround and 1.9 % for
    DeepInfer. A ratio of three starts against three therefore has a standard error of about 1.7 %. The
    12-02 ratio lies 2.3 points below the 12-03 one, within 1.5 times that error.
  - The variation comes mostly from prefill: in slow starts the GPUs wait during prefill
    ([official throughput](#22-official-throughput-c256)). Start 2 of 12-02 (22,411.9) is such a start.
- **InferGround against SGLang.** SGLang's three starts span 11,350.8-12,138.1 (6.7 %).
- **Other configurations tried.** Each engine's section lists every configuration it was run in. The best
  one is in this table; for SGLang it is DSpark at block 3.
- **TensorRT-LLM, vLLM and SGLang 1.0.0** were measured on node B only
  ([node B's summary](#33-summary-on-node-b-c256)).

### 3.3 Summary on node B (C256)

Method: `perf.official`, second run of each server start, all in the 2026-12-02/03 window (2026-12-02
22:15 to 2026-12-03 04:59, UTC+7). InferGround started first, between the competitors and last. Every
start: guard `ok`, no stall of our 200 ms sampler, 512 / 512 requests with their full 1,024 tokens.
Launch commands are in each engine's section.

| Engine | Version | Configuration | Server starts | Output tok/s (each start; mean) | TTFT p50 / p90 (each start) | TPOT p50 / p90 (each start) | InferGround / engine |
|---|---|---|---:|---:|---:|---:|---:|
| **InferGround** | 2026.12.7 | release defaults | 3 | 23,545.8; 22,993.7; 23,922.4; **mean 23,487.3** | 2.08 s / 3.39 s; 1.93 s / 3.77 s; 1.95 s / 3.62 s | 4.98 ms / 7.25 ms; 5.03 ms / 7.02 ms; 4.85 ms / 6.86 ms | 1.00x |
| TensorRT-LLM | 1.4.0rc4 | DEP8, DSpark 3 | 2 | 20,018.3; 20,206.7; **mean 20,112.5** | 1.39 s / 4.59 s; 1.42 s / 4.64 s | 7.33 ms / 9.88 ms; 7.25 ms / 9.73 ms | 1.17x |
| vLLM | 0.34.0 | DP8 + EP8, DSpark 3 | 2 | 15,666.2; 15,832.9; **mean 15,749.6** | 0.98 s / 4.34 s; 0.99 s / 4.20 s | 10.62 ms / 13.98 ms; 10.49 ms / 13.88 ms | 1.49x |
| SGLang | 1.0.0 | DP8 + EP8, DSpark 3 | 2 | 12,292.9; 12,577.3; **mean 12,435.1** | 2.29 s / 6.60 s; 2.28 s / 6.69 s | 12.72 ms / 17.60 ms; 12.54 ms / 16.83 ms | 1.89x |

- **Spread.** InferGround's three starts span 22,993.7-23,922.4 (4.0 %); each competitor's two starts
  differ by 0.9-2.3 %.
- **Other configurations tried.** Each engine's section lists every configuration it was run in, all of
  them in this window: for TensorRT-LLM and vLLM, no speculation and DSpark at depths 3, 5 and 7; for
  SGLang, no speculation and DSpark at blocks 3 and 5. The best one is in this table: the highest mean
  second-run reading. For all three competitors it is DSpark at draft depth 3.
- **Readings from 2026-12-01** (an earlier window on this node, without our sampler) are listed in the
  engines' sections for reference and are not compared.
- **DeepInfer and SGLang 0.5.23** were measured on node A only
  ([node A's summary](#32-summary-on-node-a-c256)).

### 3.4 DeepInfer

- Version: deepseek-ai/DeepInfer at commit `774ce244`.
- **Front.** DeepInfer has no HTTP server. Every DeepInfer number on this page went through the front in
  [`deepinfer-front/`](deepinfer-front/README.md), whose source ships with this repository (Apache-2.0).
  - It only forwards: 8 rank processes run DeepInfer's `LLMEngine` as DeepInfer's own examples build it.
  - 8 HTTP processes share one port; each request goes to the rank with the fewest requests in flight.
  - Completions take the token-id prompt as it is.
  - Launch command and environment: [how to reproduce](#44-measure-a-competitor) and the front's README.
- **Configuration** (`deepinfer-front/dp8ep8-dspark5.json`):
  - DP8 + EP8, DSpark draft depth 5 (`DEEPINFER_USE_NEXTN_DECODE=5`) with variable-length verify;
  - zero-overhead scheduling;
  - YOCO compact keeping the last 140 rows;
  - Engram tables in GPU memory;
  - `max_num_seqs` 32, `max_num_batched_tokens` 65,536, `max_model_len` 32,768.
- **Configurations tried on node A**, `perf.official`, second run of each start. The table is the 12-02
  window:

  | Draft depth | Server starts | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
  |---|---|---:|---:|---:|
  | 5 | 3 | 22,776.4; 22,936.9; 21,651.9 (mean 22,455.1) | 1.91 s / 3.75 s; 1.88 s / 3.73 s; 1.95 s / 3.75 s | 4.92 ms / 6.91 ms; 4.87 ms / 6.95 ms; 5.36 ms / 7.48 ms |
  | 3 | 1 | 21,576.2 | 2.26 s / 3.80 s | 5.55 ms / 7.28 ms |

  - Depth 5 and YOCO 140 are the defaults of DeepInfer's own benchmark example.
  - In the 12-03 window, alternated with InferGround, depth 5 read 22,887.4 and 22,956.2 tok/s (two
    starts, mean 22,921.8; [node A's summary](#32-summary-on-node-a-c256)).
  - In the 12-12 window, alternated with the 2026.12.14 release candidate, depth 5 read 22,774.0 and
    21,922.1 tok/s (two starts, mean 22,348.0).
  - On 2026-11-24, depth 5 read 22,646.2 and 22,816.9 tok/s through the same front logic (two
    starts, mean 22,731.6).
- **What the front costs.** In the same window and with the same engine settings, model directory and
  tokenizer, DeepInfer's own offline API was also run.
  - Setup: the closed loop of 256 requests run inside the engine processes, request `i` on rank `i mod 8`,
    two timed passes over the same 512 x 8,192 / 1,024 requests.
  - Result: 23,194.5 and 23,254.4 tok/s.
  - The two front starts run next to it (the first two depth-5 starts above) average 22,856.7 tok/s,
    1.7 % lower than the offline second pass. That gap is an upper bound on the front's cost; it also
    includes the test kit's HTTP client and the different request placement.
  - During every measured window each front process used at most 0.35 of a CPU core (one Python
    process per core at most), so the front did not limit the rate.
  - An earlier offline figure, 23,412 tok/s (mean of 5 runs, an external benchmark harness), is kept
    for reference only; it was measured on a different day.
- **Changes made to run DeepInfer on this node.** None of these changes a computed value.
  - Two compatibility shims for torch 2.14, and one that adds the checkpoint's spelling of the image
    placeholder token.
  - An NVLink transport for its Engram fetch in place of DeepEP's RDMA gets. The GPU-attached NICs of
    this node are down, so the RDMA path stalls each 32,768-token prefill step for 5.3 s. The
    replacement returns DeepEP's layouts with the same values.
  - Its model directory holds the checkpoint's `config.json` and weights with the `tokenizer.json` of
    the earlier 0731 release, which DeepInfer's Engram vocabulary was set up with. It has the same base
    vocabulary and merges; nine added special tokens are named differently, with the same ids.
  - Details are in the front's README.
- Results: [node A's summary](#32-summary-on-node-a-c256), [mixed load](#24-mixed-load) and the accuracy
  reference of [accuracy and correctness](#26-accuracy-and-correctness).

### 3.5 TensorRT-LLM

- Version: TensorRT-LLM 1.4.0rc4 (PyTorch backend), the pip wheel.
- Launch command (`<checkpoint>` is a local copy of the Hugging Face checkpoint):

```
trtllm-serve serve <checkpoint> --backend pytorch --trust_remote_code \
  --custom_tokenizer deepseek_v41 --served_model_name deepseek-v4.1-flash \
  --max_num_tokens 16384 --max_seq_len 10240 \
  --reasoning_parser deepseek_v41 --tool_parser deepseek_v41 \
  --tp_size 8 --ep_size 8 --max_batch_size 32 --config dep8-dspark3.yaml
```

with `dep8-dspark3.yaml`:

```yaml
attn_backend: TRTLLM
enable_attention_dp: true
attention_dp_config:
  batching_wait_iters: 0
  enable_balance: true
  timeout_iters: 60
enable_chunked_prefill: true
cuda_graph_config:
  enable_padding: true
  batch_sizes: [1, 2, 4, 8, 16, 32]
kv_cache_config:
  dtype: auto
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.8
speculative_config:
  decoding_type: DSpark
  max_draft_len: 3
  block_size: 3
  speculative_model: <checkpoint>
```

- Why this configuration: DEP8 is data-parallel attention over 8 GPUs with EP8, the layout every engine
  on this page runs in. It is also the shape of TensorRT-LLM's own DeepSeek-V4.1-Flash performance
  configurations for high concurrency, with the DSpark draft embedded in the target checkpoint.
  `max_num_tokens`, `max_batch_size` and the KV memory fraction were not swept.
- Other draft depths: `block_size` must equal `max_draft_len` when it differs from the checkpoint's
  trained block of 5. Depth 7 sets both to 7; depth 5 sets `max_draft_len: 5` only. Without speculation,
  the `speculative_config` section is left out.
- **Configurations tried on node B** (`perf.official`, second run of each start):

  | Configuration | Window | Server starts | Output tok/s | First run | TTFT p50 / p90 | TPOT p50 / p90 |
  |---|---|---:|---:|---:|---:|---:|
  | DEP8, DSpark 3 | 12-02/03 | 2 | 20,018.3; 20,206.7 (mean 20,112.5) | 14,303.3; 14,881.7 | 1.39 s / 4.59 s; 1.42 s / 4.64 s | 7.33 ms / 9.88 ms; 7.25 ms / 9.73 ms |
  | DEP8, DSpark 7 | 12-02/03 | 1 | 19,774.6 | 15,636.5 | 1.42 s / 4.60 s | 6.60 ms / 9.86 ms |
  | DEP8, DSpark 5 | 12-02/03 | 1 | 18,988.9 | 14,666.4 | 1.60 s / 4.63 s | 6.60 ms / 9.98 ms |
  | DEP8, no speculation | 12-02/03 | 1 | 16,338.1 | 14,593.7 | 1.33 s / 4.10 s | 14.01 ms / 14.49 ms |
  | DEP8, DSpark 5 | 12-01 | 1 | 16,912.1 | 14,692.6 | 1.57 s / 4.60 s | 6.97 ms / 10.03 ms |
  | DEP8, no speculation | 12-01 | 1 | 15,008.9 | 13,419.5 | 1.06 s / 4.11 s | 14.42 ms / 16.95 ms |

  - The 12-01 rows ran in an earlier window without our sampler (InferGround: 24,010.0 and 23,577.0
    tok/s) and are listed for reference only. They are 10.9 % and 8.1 % below the same two
    configurations in the 12-02/03 window.
- TensorRT-LLM loads the unversioned `libpython3.12.so`, which the host does not have (it comes with the
  `-dev` package); a directory holding a link to the system `libpython3.12.so.1.0` was put on
  `LD_LIBRARY_PATH`. This changes loading only.
- The first run of each start is 11-29 % lower than the second (the "First run" column).

### 3.6 vLLM

- Version: vLLM 0.34.0, the pip wheel, measured on node B in the 2026-12-02/03 window (carried over from
  2026.12.7). vLLM 0.35.0 has been released since; it was not measured for this page and will be measured
  for a later release.
- Launch command:

```
VLLM_LOGGING_LEVEL=WARNING \
python -m vllm.entrypoints.openai.api_server --model <checkpoint> \
  --trust-remote-code --served-model-name deepseek-v4.1-flash \
  --max-model-len 10240 --no-enable-prefix-caching --gpu-memory-utilization 0.9 \
  --data-parallel-size 8 --enable-expert-parallel --max-num-seqs 32 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3}'
```

- Why this configuration: data-parallel attention over 8 GPUs with expert parallelism over the same 8
  GPUs is the layout every engine on this page runs in, and the one of vLLM's DeepSeek-V4-family
  recipes. With `--data-parallel-size 8`, `--enable-expert-parallel` spreads the experts over the same
  8 GPUs (EP8).
- **Configurations tried on node B** (`perf.official`, second run of each start; `--max-num-batched-tokens`
  is vLLM's default of 16,384 unless the row says otherwise):

  | Configuration | Window | Server starts | Output tok/s | First run | TTFT p50 / p90 | TPOT p50 / p90 |
  |---|---|---:|---:|---:|---:|---:|
  | DP8 + EP8, DSpark 3 | 12-02/03 | 2 | 15,666.2; 15,832.9 (mean 15,749.6) | 15,895.0; 15,577.2 | 0.98 s / 4.34 s; 0.99 s / 4.20 s | 10.62 ms / 13.98 ms; 10.49 ms / 13.88 ms |
  | DP8 + EP8, DSpark 5 | 12-02/03 | 1 | 15,437.6 | 14,830.2 | 0.91 s / 4.22 s | 10.66 ms / 14.96 ms |
  | DP8 + EP8, DSpark 5, `--max-num-batched-tokens 8192` | 12-02/03 | 1 | 14,537.0 | 14,530.2 | 0.84 s / 4.29 s | 11.55 ms / 16.65 ms |
  | DP8 + EP8, DSpark 7 | 12-02/03 | 1 | 14,169.9 | 14,399.4 | 0.85 s / 4.32 s | 11.54 ms / 17.36 ms |
  | DP8 + EP8, no speculation | 12-02/03 | 1 | 12,793.7 | 12,763.0 | 2.91 s / 4.83 s | 17.08 ms / 18.92 ms |
  | DP8 + EP8, DSpark 5 | 12-01 | 1 | 15,215.3 | 14,561.1 | 0.86 s / 4.39 s | 10.59 ms / 15.44 ms |
  | DP8 + EP8, no speculation | 12-01 | 1 | 12,778.3 | 12,722.6 | 2.99 s / 4.90 s | 17.00 ms / 18.85 ms |

  - The 12-01 rows ran in an earlier window without our sampler (InferGround: 24,010.0 and 23,577.0
    tok/s) and are listed for reference only. They are within 1.5 % of the same two configurations in
    the 12-02/03 window.
  - Depth 5 is 2.0 % below depth 3's mean and below both depth-3 starts.
- `VLLM_LOGGING_LEVEL=WARNING` only lowers log verbosity. FlashInfer reports at start-up that fabric
  memory handles are not available on this host and uses POSIX file descriptors instead, its normal
  single-node path.
- `--max-model-len 10240` (prompt plus output of the official method) is smaller than the 32,768
  InferGround was measured with (its default then), which leaves vLLM more KV memory, not less. The same holds for TensorRT-LLM's and
  SGLang's 10,240.

### 3.7 SGLang

- Versions: SGLang 0.5.23 (commit `297e54fd`) on node A; SGLang 1.0.0 (published 2026-12-01) on node B.
- Launch command of the best configuration on node A (SGLang 0.5.23, DP8 + EP8, DSpark block 3):

```
SGLANG_LOGGING_CONFIG_PATH=<logging config> \
python -m sglang.launch_server --model-path <checkpoint> \
  --trust-remote-code --served-model-name deepseek-v4.1-flash \
  --context-length 10240 --disable-radix-cache \
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41 --watchdog-timeout 3600 \
  --tp 8 --dp-size 8 --enable-dp-attention --ep-size 8 --max-running-requests 256 \
  --chunked-prefill-size 65536 --enable-dp-lm-head --mem-fraction-static 0.8 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 3 --cuda-graph-max-bs-decode 64
```

  In SGLang, `--tp 8` names the group of 8 GPUs. With `--dp-size 8 --enable-dp-attention`, attention
  runs data-parallel, and `--ep-size 8` spreads the experts over the 8 GPUs.
- SGLang 1.0.0 on node B, the same configuration in its syntax:

```
PYTHONPATH=<directory with sitecustomize.py> SGLANG_LOGGING_CONFIG_PATH=<logging config> \
python -m sglang.launch_server --model-path <checkpoint> \
  --trust-remote-code --served-model-name deepseek-v4.1-flash \
  --context-length 10240 --disable-radix-cache \
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41 --watchdog-timeout 3600 \
  --tp 8 --attn-dp-size 8 --ep-size 8 --max-running-requests 256 \
  --chunked-prefill-size 65536 --enable-dp-lm-head --mem-fraction-static 0.8 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 3 --cuda-graph-max-bs-decode 64
```

  SGLang 1.0 removed `--enable-dp-attention`. Our first 1.0 start, with the 0.5.23 arguments, stopped
  with "--enable-dp-attention was removed in SGLang 1.0; use --attn-dp-size <N> instead of --dp-size <N>
  --enable-dp-attention.", so the 1.0 runs use `--attn-dp-size 8` without `--dp-size`, as the message
  says. The layout is the same.
- **Why these configurations.**
  - SGLang's DeepSeek-V4.1-Flash cookbook gives a B200 high-throughput recipe without speculation, in a
    tensor-parallel layout. Its DSpark is in the low-latency recipe: "there is no EAGLE or MTP path for
    this model".
  - The recipe's other settings were run in DP8 + EP8, without speculation and with DSpark at blocks 5
    and 3.
  - SGLang requires `--enable-dp-lm-head` for DSpark with data-parallel attention.
  - `--mem-fraction-static 0.8` and `--cuda-graph-max-bs-decode 64` are what the cookbook's DSpark
    recipes set.
- **Configurations tried on node A** (SGLang 0.5.23, `perf.official`, second run of each start, all in
  the 2026-12-02 window under our 200 ms sampler):

  | Configuration | Server starts | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
  |---|---|---:|---:|---:|
  | DP8 + EP8, DSpark 3 | 3 | 12,138.1; 11,613.0; 11,350.8 (mean 11,700.6) | 2.21 s / 6.73 s; 2.43 s / 6.82 s; 2.45 s / 6.89 s | 13.04 ms / 17.39 ms; 13.75 ms / 18.34 ms; 13.75 ms / 18.69 ms |
  | DP8 + EP8, DSpark 5 | 1 | 11,336.0 | 2.77 s / 6.20 s | 13.56 ms / 19.82 ms |
  | DP8 + EP8, no speculation | 1 | 10,539.7 | 3.12 s / 7.31 s | 21.00 ms / 23.11 ms |

  SGLang's decode log reports the accept length (tokens per verify step, the bonus token included). Its
  median over the log lines of each run is 3.7 at block 3 (at most 4) and 4.9 at block 5 (at most 6).
- **Configurations tried on node B** (SGLang 1.0.0, `perf.official`, second run of each start, all in the
  2026-12-02/03 window under our 200 ms sampler):

  | Configuration | Server starts | Output tok/s | First run | TTFT p50 / p90 | TPOT p50 / p90 |
  |---|---|---:|---:|---:|---:|
  | DP8 + EP8, DSpark 3 | 2 | 12,292.9; 12,577.3 (mean 12,435.1) | 11,421.1; 11,913.0 | 2.29 s / 6.60 s; 2.28 s / 6.69 s | 12.72 ms / 17.60 ms; 12.54 ms / 16.83 ms |
  | DP8 + EP8, DSpark 5 | 1 | 11,769.7 | 10,946.3 | 2.70 s / 6.36 s | 13.28 ms / 19.67 ms |
  | DP8 + EP8, no speculation | 1 | 10,883.1 | 10,503.7 | 4.11 s / 7.29 s | 19.26 ms / 22.22 ms |

  The accept length is the same as with 0.5.23: a median of 3.7 at block 3 and 4.9 at block 5.
- **Correction to the page published before this revision.** It said that SGLang's DSpark
  configurations "did not start". They did start: their logs reach "The server is fired up and ready
  to roll!".
  - SGLang's DSpark draft runner tries to capture its metadata preparation as a CUDA graph. The capture
    fails, and SGLang logs that at WARNING with the traceback and keeps preparing it eagerly
    ("Metadata glue-graph capture failed ...; falling back to eager metadata prep permanently").
  - The test kit's start-up check stops a server whose log shows a traceback while one of its child
    processes exits, so it stopped these servers.
  - The runs above therefore set SGLang's own `SGLANG_LOGGING_CONFIG_PATH` to a logging configuration
    that writes that one logger (`sglang.srt.model_executor.runner.metadata_glue_graph`) to a separate
    file. Every other logger stays in the server log at INFO, errors included.
  - The engine and its arguments are unchanged.
- **SGLang 1.0.0** needed the same logging configuration, and one more change, neither of which
  changes a computed value.
  - Its CUDA memory module logs, at WARNING, "CUDA VMM FABRIC backing unavailable ...
    CUDA_ERROR_NOT_PERMITTED" before it selects POSIX file descriptors. The same logging configuration
    also routes that logger (`sglang.srt.utils.cuda_vmm_utils`).
  - With `SGLANG_LOGGING_CONFIG_PATH` set, SGLang 1.0.0's detokenizer process stops at start-up with
    "AttributeError: module 'logging' has no attribute 'config'": its logger setup calls
    `logging.config.dictConfig` but never imports `logging.config`.
  - The 1.0 runs therefore put a directory first on the server's `PYTHONPATH` whose `sitecustomize.py`
    imports the standard library's `logging.config` (and then runs the interpreter's own
    `sitecustomize`). Python runs it at the start of every process the server spawns.

### 3.8 Where the others are better or equal

- **DeepInfer at C256 (node A).**
  - Output rate: we are 1.04x of DeepInfer (+4.2 %) in the 12-03 window, in which the two engines
    alternated. The 12-02 window read 1.02x ([node A's summary](#32-summary-on-node-a-c256) explains
    why it is not the comparison).
  - The figures below cover the five starts of each engine in the two windows.
  - TPOT p50: 4.86-5.36 ms against our 4.82-5.49 ms, a mean of 4.99 ms against 5.05 ms.
  - TTFT p50: 1.88-2.05 s against our 1.88-1.99 s.
  - Its TTFT p90 is higher than ours: 3.73-3.77 s against 3.36-3.64 s.
- **DeepInfer on `soak_mix`.** 5.6 % higher output rate than ours ([mixed load](#24-mixed-load)); its TTFT
  p50 is 4.1 times ours.
- **TTFT p50 at C256 (node B).** In their best configurations, vLLM has a TTFT p50 of 0.98-0.99 s and
  TensorRT-LLM 1.39-1.42 s, against our 1.93-2.08 s. Their p90 is higher than ours: 4.20-4.34 s and
  4.59-4.64 s against 3.39-3.77 s.
- **SGLang on long multi-turn conversations (node B).** Total throughput there is 1.31 times SGLang's, but
  SGLang is ahead on three readings
  ([long multi-turn conversations](#25-long-multi-turn-conversations-prefix-cache-on)):
  - TTFT p90 of prompts under 8K tokens: 12.6 s against our 19.2 s;
  - decode speed per request at p50: 152 tok/s against our 121 tok/s;
  - prefix cache hit rate: 0.975 against our 0.956.
- **Low concurrency.** The competitors were not measured at C1, C16 and C64
  ([other concurrencies](#23-other-concurrencies)), so whether one of them is faster there is not known.
- **Accuracy.** Against the 2026.12.14 release candidate, DeepInfer scores higher on GPQA Diamond, MMMU
  and MMLU-Pro and lower on GSM8K and LongBench-v2. No difference is significant (all `|z| <= 0.73`;
  [accuracy](#26-accuracy-and-correctness)).

## 4. How to reproduce

Every number on this page comes from the test kit in [`testkit/`](../../../testkit/README.md). The
commands below are the ones the numbers were taken with, minus local paths.

### 4.1 What you need

- **Machine.** One node with 8x B200 and nothing else running on it.
- **Weights.** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
  at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`.
  - `testkit weights-id <checkpoint>` prints the weights id the results record:
    `c73f29e8c1f7d830a3902c01e4110f2b450d2fc62292b99ba0f035e41de23f60`.
- **InferGround.** `./build.sh --model dsv41f --hw b200x8 --fa4 on`, which builds
  `target/release/inferground` (see the [quickstart](../../../docs/en/quickstart-dsv41f.md)).
- **Test kit.** `pip install -e 'testkit[corpus]'` with Python 3.10 or newer; the runs used Python 3.12.
  The `corpus` extra is needed only to generate the official corpus. Use the `testkit` command it installs
  (`python -m testkit` works too, from any directory except the repository root).
- **Competitors.** Install each engine as below; their launch commands are in [competitors](#3-competitors).
  - vLLM: `pip install vllm==0.34.0`.
  - TensorRT-LLM: `pip install tensorrt_llm==1.4.0rc4 --extra-index-url https://pypi.nvidia.com`.
  - SGLang 0.5.23: `pip install -e python` in a checkout of sgl-project/sglang at commit `297e54fd`.
    SGLang 1.0.0: `pip install sglang==1.0.0`.
  - DeepInfer: commit `774ce244` with its kernel packages, behind the front in
    [`deepinfer-front/`](deepinfer-front/README.md).

### 4.2 Prepare the official corpus

`perf.official` reads the corpus `official-c256-sharegpt-dsv41f` of `testkit/data/MANIFEST`: 512
ShareGPT prompts of exactly 8,192 tokens each in the model's tokenizer, seed 42. The token ids are not
distributed with the repository; generate them locally:

```
testkit data import official-c256-sharegpt-dsv41f --allow-network
```

- **What it does.** It downloads ShareGPT V3 and the tokenizer files of deepseek-ai/DeepSeek-V4.1-Flash
  at the revision pinned in the manifest, reproduces SGLang `bench_serving`'s random sampling, and writes
  the corpus.
- **Check.** It verifies the result against the manifest's sha256,
  `0f9077696fc8bb1053aff66c0d6ac83fe1de2521059ac78ecd06cbbdec3488f0`; a mismatch is an error.
- **Offline.** `--tokenizer <checkpoint>` uses local tokenizer files instead; with the checkpoint
  revision of [what you need](#41-what-you-need) it gives the same sha256.

### 4.3 Measure InferGround

The numbers were recorded with `testkit baseline`. It measures with no pass or fail against earlier
readings and writes `result.json` to the `--out` directory. The `perf.official` and `perf.mix`
readings also go to `<out>/baselines`; `perf.latency` is report-only and stays in `result.json`.

Official throughput (C256), one server start; run it twice for two starts:

```
testkit baseline --model dsv41f --hw b200x8 --suite perf \
  --only perf.official --set perf.repeats=2 \
  --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
  --launch target/release/inferground --model-path <checkpoint> --ready-timeout 1800 \
  --out runs/inferground-official-1
```

Concurrency 1, 16 and 64:

```
testkit baseline --model dsv41f --hw b200x8 --suite perf \
  --only perf.latency \
  --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
  --launch target/release/inferground --model-path <checkpoint> --ready-timeout 1800 \
  --out runs/inferground-latency
```

Mixed load, all five phases on one start (`soak_mix` at 256 concurrent requests, as on this page):

```
testkit baseline --model dsv41f --hw b200x8 --suite perf \
  --only perf.mix --set perf.mix_soak_concurrency=256 \
  --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
  --launch target/release/inferground --model-path <checkpoint> --ready-timeout 1800 \
  --out runs/inferground-mix
```

- `perf.official` runs twice on one start; this page reports the second run, except the 2026.12.21
  reading of [official throughput](#22-official-throughput-c256), which is the one timed run of its start.
- The summary tables give the mean of at least two server starts per engine and node (three on node A,
  and three of InferGround on node B), and every reading.
- The mixed-load runs on this page split the phases over three starts (`--set perf.mix_phases=...`) to
  fit a 30-minute machine slot; one start with all phases measures the same thing.

### 4.4 Measure a competitor

The test kit starts the server itself (`--launch-cmd`, with `{port}` filled in) and sends the same
requests as to InferGround. Example for vLLM's best configuration:

```
testkit baseline --model dsv41f --hw b200x8 --suite perf \
  --only perf.official --set perf.repeats=2 \
  --engine vllm --engine-version 0.34.0 --engine-config "DP8 + EP8, DSpark 3" \
  --launch-cmd "python -m vllm.entrypoints.openai.api_server --model <checkpoint> --host 127.0.0.1 --port {port} --trust-remote-code --served-model-name deepseek-v4.1-flash --max-model-len 10240 --no-enable-prefix-caching --gpu-memory-utilization 0.9 --data-parallel-size 8 --enable-expert-parallel --max-num-seqs 32 --speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":3}'" \
  --dialect vllm --ready-timeout 3600 --out runs/vllm-official-1
```

- **Other engines.** Put the launch command of each engine's section into `--launch-cmd`.
  - SGLang uses `--engine sglang --dialect sglang`.
  - TensorRT-LLM uses `--engine vllm --dialect vllm`, because its `/v1` front is OpenAI-compatible and
    the test kit has no separate TensorRT-LLM engine name. `--engine-config` says which engine it is.
- **Prefix cache.** The prefix cache is off in every launch command:
  - vLLM: `--no-enable-prefix-caching`;
  - SGLang: `--disable-radix-cache`;
  - TensorRT-LLM: `enable_block_reuse: false`.

  The test kit also flushes it before each timed run (`/flush_cache` or the engine's equivalent) and
  checks that no response reports cached tokens.
- **What was added to make the engines start.** None of it changes a computed value:
  - vLLM: `VLLM_LOGGING_LEVEL=WARNING`;
  - SGLang: `SGLANG_LOGGING_CONFIG_PATH`, and for SGLang 1.0.0 also a `sitecustomize.py` that imports
    `logging.config` (see [SGLang](#37-sglang));
  - TensorRT-LLM: `libpython3.12.so` on `LD_LIBRARY_PATH`;
  - every engine: cache directories for its run-time compilers.
- **DeepInfer.** DeepInfer has no HTTP server. Start the front from
  [`deepinfer-front/`](deepinfer-front/README.md) first, then point the test kit at it:

  ```
  python models/dsv41f/b200x8/deepinfer-front/serve.py \
    --config models/dsv41f/b200x8/deepinfer-front/dp8ep8-dspark5.json \
    --model <DeepInfer model directory> --tokenizer <checkpoint> --encoding <checkpoint>/encoding \
    --deepinfer <DeepInfer>/src --port 30731
  testkit baseline --model dsv41f --hw b200x8 --suite perf \
    --only perf.official --set perf.repeats=2 \
    --engine deepinfer --engine-version 774ce244 --engine-config "DP8 + EP8, DSpark 5, deepinfer-front" \
    --base-url http://127.0.0.1:30731 --dialect sglang --out runs/deepinfer-official-1
  ```

  - For `perf.mix`, use `--dialect deepinfer` and add
    `--set "perf.mix_prefix_cache_evidence=DeepInfer has no cross-request prefix cache"`. The test kit
    cannot read the prefix-cache state from this front, so it needs that statement.
  - The front's environment variables and model directory are in its README.
- **Mixed load for SGLang.** Its 2026.12.7 `soak_mix` reading is withdrawn ([mixed load](#24-mixed-load));
  no SGLang mixed-load command is given until it has been measured again with settings tuned for that load.

### 4.5 Read the result

Each run writes `result.json` in its `--out` directory.

| This page | `result.json` |
|---|---|
| Output tok/s, TTFT, TPOT at C256 | case `perf.official`: `metrics.runs[1].output_tok_per_s`, `.ttft_s.p50` / `.p90`, `.tpot_s.p50` / `.p90` (seconds) |
| Requests ok, short outputs | the same run's `ok`, `requests`, `short_outputs` |
| C1 / C16 / C64 | cases `perf.latency.c1`, `.c16`, `.c64`: `metrics.output_tok_per_s`, `metrics.ttft_s`, `metrics.tpot_s` |
| Mixed load | case `perf.mix`: `metrics.phases.<phase>.output_tok_per_s`, `.ttft_p50_s`, `.ttft_p90_s` |
| Host check | top-level `guard` (`ok`, or why the host limited the run) |

`testkit compare runs/inferground-official-1 runs/vllm-official-1 --reference` compares two runs
case by case; `--reference` marks the second as a competitor, so a case it fails is not counted as a
regression.

### 4.6 Keep the comparison fair

- **Same node.** Run both engines on the same node, alternating server starts. Give each engine at
  least two starts.
- **Clean host.** Keep the host quiet while measuring. Each run's `guard` in `result.json` comes from
  the test kit's 2 s sampler of client CPU and GPU utilisation: `ok`, `HOST_BOUND` (the client or host
  limited the run) or `STALL`.
  - Our runs also had a 200 ms GPU sampler of our own around every compared start, which is not part of
    the public test kit. A gap over 1 s in its samples inside a measured window would have voided the
    start; none did.
  - A start whose window ran under a host load burst was measured again (see [mixed load](#24-mixed-load)).
- **Noise.** For InferGround, the second runs of different starts ranged as follows:

  | Node | One window | All windows |
  |---|---|---|
  | A | 22,411.9-23,382.1 tok/s in the 12-02 window (4.2 % of their mean); 23,740.4-24,034.8 in the 12-03 window (1.2 %) | 22,411.9-24,270.4 over three days (7.9 %) |
  | B | 22,993.7-23,922.4 (4.0 %) | 22,993.7-24,010.0 over two windows (4.3 %) |

  - A difference of that size between single starts of two engines is within noise.
  - Over 75 starts of this and earlier builds on node A, one start's reading had a standard deviation of
    2.4 %. A difference of 2-4 % between two engines therefore needs several starts of each to show.

## 5. Distance to the hardware limit

Carried over from 2026.12.7: the profile, the bound and the share of it reached are 2026.12.7's.

### 5.1 Method

The attainable bound is built from the bottom up. It is the throughput this release measures, plus the
expected gain of each concrete piece of work in [next optimizations](#6-next-optimizations). For each
item that table says:

- what changes;
- its basis: the share of the run it acts on in the profile below, and a measurement of the same
  kernel or of a proxy for it;
- a range for the gain;
- the effort and how sure we are.

Gains are shares of the profile's window, applied to the measured throughput. Where two items act on
the same time, it is counted once. Work that changes the numerics, or whose gain comes from one request
of this corpus, is listed but not counted.

The profile is of the same engine configuration:

- the engine's own offline closed-loop harness on the official corpus;
- all 8 GPUs sampled at 20 kHz with hardware counters, plus a per-kernel trace;
- window 20.9 s at 25,100 tok/s, before the last two lossless changes of this release.

The serving path measured in [results of this release](#2-results-of-this-release) reads lower than
this offline harness; the estimates use the shares, not the absolute times.

### 5.2 Where the time goes

| Step class | Steps | Time | Share of window | Output tokens | Share of output | What limits it |
|---|---:|---:|---:|---:|---:|---|
| Producer prefill (layers 0-19, 64K rows) | 10 | 5.86 s | 28.1 % | - | - | power cap (940 W average; clock at 71-78 % of uncapped); 31 % of GPU time waiting for the busiest rank or in bandwidth-bound kernels |
| Tail prefill (last 144 rows, all layers) | 10 | 0.43 s | 2.1 % | 512 | - | |
| Full-width decode (193-256 requests running) | 310 | 5.06 s | 24.2 % | 401,140 | 76.6 % | power cap (961 W); reads 47.8 GB per step, 43 % of the read bound |
| Mid-width decode (33-192) | 184 | 2.69 s | 12.9 % | 114,339 | 21.8 % | power cap (913 W) |
| Narrow decode (1-32) | 729 | 6.67 s | 32.0 % | 8,297 | 1.6 % | fixed per-kernel latency at a few rows; 3.7 % SM issue, 23 % HBM read, 562 W |
| Empty decode (0) | 17 | 0.15 s | 0.7 % | 0 | 0 | schedule cadence; 16 of them are gone in this release, which starts prefill at once |

- **Producer prefill.** It runs at the power cap. Each GPU computes 63 % of the time and is occupied
  without tensor work for 31 %:
  - about half of that 31 % is waiting for the rank whose routing gave it the most expert rows
    (0.93 s);
  - the rest is bandwidth-bound kernels, mHC among them (item 3 below).

  By kernel: MoE 42 %, projection GEMMs 18 %, attention 16 %, mHC 9 %.
- **Full-width decode.**
  - Per step 16.6 ms: MoE 8.5 ms, projection GEMMs 2.3 ms, attention 1.35 ms, mHC 1.1 ms and the
    vocabulary head 0.5 ms. The head reads at 6.97 TB/s, already at the bandwidth limit.
  - At 961 W these steps are within 4 % of the time their present energy per step needs at a flat
    1,000 W (item 2).
- **Narrow decode, the long tail.** One request in this corpus repeats the same token for 1,023 steps
  and its draft never matches, so the run ends 1,023 verify steps after that request starts.
  - A narrow step runs about 750 kernels. Projection GEMMs, MoE, mHC and attention each have a fixed
    latency of 6-37 us at a few rows while 95 % of the SMs are idle. The gaps between kernels are at
    the launch floor (0.52 ms per step).
  - Each layer is a strict chain: no two of its large kernels are independent, so parallel streams gain
    nothing. Running the GEMMs on fewer SMs does not shorten them. Attention takes the same time at
    1-144 rows and has no setting to tune, and the MoE kernel requires all SMs.
  - Only new kernels move this time (items 1 and 5).
- **Host.** About 220 us per step stays on the critical path: graph launch, sampling hand-off and the
  draft launch. That is 1.4-2.6 % of a step (item 4).

### 5.3 Attainable bound and where this release stands

| | Node A | Node B |
|---|---:|---:|
| Measured, official method (mean; [official throughput](#22-official-throughput-c256)) | 23,887.6 tok/s (the 12-03 window, two starts alternated with DeepInfer) | 23,487.3 tok/s (three starts) |
| Expected gain of the counted work ([next optimizations](#6-next-optimizations)) | +2.4 % to +7.8 % | +2.4 % to +7.8 % |
| **Attainable bound** | **24,460-25,750 tok/s** | **24,050-25,320 tok/s** |
| 2026.12.7 against the attainable bound | 93-98 % | 93-98 % |

- The best competitor on each node reads below 2026.12.7:
  - on node A, DeepInfer at 22,921.8 tok/s, the mean of its two starts in the same 12-03 window;
  - on node B, TensorRT-LLM at 20,112.5 tok/s.
- No engine we measured lies above the bound.
- The serving path reads lower than the engine's offline harness, measured on another day. That
  difference has not been broken down, so no gain is counted for it.

**Theoretical bound, for reference only: 81,000 tok/s.** It assumes an ideal schedule:

- all 256 slots busy, and the two waves of 256 requests in lock step;
- every request done in 200 verify steps, at the measured mean of 5.12 tokens per step.

Each phase is then limited only by its busiest resource, at the peak measured on this machine:

- prefill by tensor work: 3.6 s at the GEMM rates measured at the power cap;
- decode by HBM reads: 2.8 s at 6.75 TB/s. That is 47.8 GB per GPU per step, which hardware counters
  confirm.

The two phases are added, because the tensor cores and HBM share the 1,000 W cap. No planned work
closes most of that distance:

- Acceptance differs from request to request, so the last requests run in narrow steps. Each step is
  bound by the fixed latency of its kernels at a few rows. The kernels known for this model have no
  faster small-row form, apart from the two of item 1.
- Prefill and full-width decode already run at the power cap. Their energy per step, not the peak
  rates, sets their time.
- Each prefill step waits for the rank with the most expert rows.

## 6. Next optimizations

The table and its expected gains are 2026.12.7's (carried over); what happened to each item since then is listed
under "Status since 2026.12.7" below the tables.

The work behind the attainable bound of [where this release stands](#53-attainable-bound-and-where-this-release-stands),
ordered by expected gain on the official method. Gains are shares of the profiled window
([where the time goes](#52-where-the-time-goes)).

| # | Work | What changes | Basis | Expected gain | Effort / confidence |
|---|---|---|---|---|---|
| 1 | Small-row decode kernels | Two new device kernels for steps with a few rows: an FP8 x FP4 GEMM split along K across SMs, with one merge of the partial sums, and a sparse attention that splits one row's keys over several thread blocks | Narrow steps are 32 % of the window; in each, projection GEMMs take 1.91 ms and attention 0.90 ms. The existing GEMM run on the problem a split creates (cold weights) saves 0.23-0.35 ms per step after the merge. A fit of attention latency to key count (6.1 us + 0.026 us per key) gives 0.35-0.49 ms per step | +2.2 % to +3.2 % | high / medium: the accumulation order changes, so the accuracy gates apply; the attention estimate needs a prototype |
| 2 | Full- and mid-width decode MoE | The second half of the decode MoE kernel: about 90 us of each 200 us call runs at 18 % of the HBM read rate | MoE is 8.5 ms of a 16.6 ms full-width step. At 961 W and 913 W, these steps can be at most 4 % and 9.5 % faster at the present energy per step (0.43 s of the window) | 0 to +2.1 % | high / low: that half has not been broken down into computing and waiting; beyond 2.1 % only by lowering the energy per step |
| 3 | Prefill mHC | The mHC kernel of producer prefill | 68 ms of a 675 ms producer step. It is bandwidth-bound, with its reads and writes at about half the copy rate; at the copy rate the window is 0.26 s shorter | 0 to +1.2 % | medium / low: not measured; the step runs at the power cap |
| 4 | Host items | Three host changes: merge the draft step's 8 small host-to-device copies (about 35 us per step); drop the wait between the vocabulary head and sampling (about 50 us); enqueue verify right after the draft, with the draft tokens handed over on the device (about 100 us on about 70 % of steps) | Per-step host timings: about 220 us per step on the critical path | +0.2 % to +0.9 % | medium / medium: an existing switch for the second change read 0.4 % lower in its one run, cause not found, so the low end counts only the first |
| 5 | Adjacent-kernel fusion | Merge 4 pairs of adjacent kernels per layer in narrow steps; the arithmetic order stays the same | Measured launch floor of a kernel in a CUDA graph: 1.05 us. Upper bound 0.17 ms per narrow step | 0 to +0.6 % | medium / low: upper bound only |
| | Overlap | Items 1 and 5 touch the same kernels | | -0.2 % on the high end | |
| | **Counted together** | | | **+2.4 % to +7.8 %** | |

Listed but not counted:

| Work | Expected gain | Why it is not counted |
|---|---|---|
| Skip the draft step on a GPU when none of its requests can use it (lossless; off by default) | +1.3 % to +1.5 %, measured in the engine harness | 342 of the 359 steps skipped per GPU come from the one degenerate request of this corpus |
| Prefill with FP4 activations (W4A4) for the producer layers | about +3 % (0.7 s of prefill, from the energy per producer step at FP4 rate under the power cap) | It changes the numerics; it would be an opt-in after an accuracy check |
| Refill the decode slots as soon as a GPU has a full prefill round of free slots | none on this corpus | The window ends when the degenerate request ends, whatever the refill timing. Free slots wait 10 % of request-steps on average, so it matters for general traffic |
| Balance the expert rows of each prefill step better | 0.93 s of the window is waiting for the busiest rank | One static rebalancing per step is already in this release; moving experts more than once per step costs more than it saves |

Status since 2026.12.7, as of 2026.12.14 (measurements in
[2026.12.14's changes since 2026.12.7](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)):

- **Item 4, host items: done in part.** The draft step's eight host-to-device copies are one upload, the draft
  is read at the start of the next dispatch instead of right after the draft step, and verify contexts are
  written in place: +2.2 % on the official method. Dropping the wait between the vocabulary head and sampling,
  and handing the draft tokens over on the device, are not done.
- **Item 3, prefill mHC: its basis changed.** Every Mega mHC call now uses 40 splits, which makes calls on more
  than 192 rows slower (+13 % at 2,048 rows, +21 % at 8,192 rows per call; prefill +2.3 % per prompt token).
  The item's estimate was made with DeepGEMM's per-call split count and has not been redone.
- **Items 1, 2 and 5** are open.
- **The `soak_mix` gap to DeepInfer** (5.6 % in 2026.12.7): constrained rows no longer wait for their grammar
  masks before the forward (+10.6 % on `soak_mix`). On node B InferGround read 1.076x DeepInfer on
  `soak_mix` in one window on 2026-12-09, and the release candidate reads 1.08x on node A
  ([mixed load](#24-mixed-load)).
- **What the GPUs waited for in slow-prefill starts:** the allocation pool returned large prefill blocks to
  the driver at the end of each long prefill, and all GPUs waited for the driver. Keeping up to 20,480 MiB of
  them for the next prefill removed that wait (+5.0 % on the official method).
- **Still open:** TTFT p50 at C256 against vLLM's and TensorRT-LLM's best configurations; the prefix cache on
  by default (still off; with it on, prompts now follow their prefixes to the GPU that cached them); a larger
  allocation pool for text-only serving by default; Engram tables in GPU memory (not faster, host memory
  stays the default); the cost of `deterministic = true`.
- **Measured again for a later release:** SGLang on the mixed load, tuned for it
  ([mixed load](#24-mixed-load)), and vLLM 0.35.0.

Since 2026.12.14: on long multi-turn conversations, prompts under 8K tokens wait longer for their first
token than on SGLang ([long multi-turn conversations](#25-long-multi-turn-conversations-prefix-cache-on)).
A fix that keeps the total throughput is planned for a later release.

2026.12.7's list of follow-ups, as published:

Known follow-ups after the release:

- Close the `soak_mix` output-rate gap to DeepInfer (5.6 %, [mixed load](#24-mixed-load)); the cause
  has not been analysed yet.
- Bring TTFT p50 at C256 closer to vLLM's and TensorRT-LLM's best configurations
  ([where the others are better](#38-where-the-others-are-better-or-equal)) without losing the p90 and the
  throughput.
- Turn the prefix cache on by default once its throughput cost on the official method is closed
  (it is supported and its correctness passes on this release, see
  [accuracy and correctness](#26-accuracy-and-correctness)).
- Find what the GPUs wait for in InferGround's slow-prefill starts
  ([official throughput](#22-official-throughput-c256)). Take a kernel trace at CUDA-graph level, together
  with the allocation pool's counters, of one fast and one slow start.
- Use a larger allocation pool by default for text-only serving.
  - The 46,080 MiB pool has passed its token-for-token, stability and long-context capacity checks.
  - Today it is used only with `vision = false`. The default, with image input on, uses 40,960 MiB.
  - On node A, 10 starts of earlier builds with a pool of 46,080-61,440 MiB spread less than 75 starts at
    40,960 MiB: a standard deviation of 1.4 % against 2.4 % of the readings. So we expect a narrower
    run-to-run spread.
  - Whether to change the default will be decided after the release.
- Engram tables in GPU memory (`engram_gpu_storage = true`) leave 24.6 GB less per GPU for KV, pool and
  prefix cache.
  - The engine's offline harness measured them up to about 1 % faster on the 16K and 32K tiers.
  - Served in the 12-03 node A window, they read 23,504.1 and 23,375.9 tok/s, against 24,034.8 and
    23,740.4 with the defaults: not faster.
  - We keep host memory as the default.
- `deterministic = true` costs about 4 % today.
