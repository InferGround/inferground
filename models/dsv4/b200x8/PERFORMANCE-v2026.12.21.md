# DeepSeek-V4-Pro on 8×B200: performance

This page records the measured performance of InferGround 2026.12.21 serving DeepSeek-V4-Pro on 8×B200 nodes, what changed since 2026.12.14 and what each change was measured to do, how the release compares with the other serving engines, and how far it is from the hardware limit.

Two nodes of the same type were used: node A and node B (same hardware, driver and CUDA version). Every table says which node its numbers come from. Every comparison uses numbers from one node only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on the node. Numbers that were not measured are marked "not measured". Results that 2026.12.21 did not measure again are those of [2026.12.14's page](PERFORMANCE-v2026.12.14.md) or [2026.12.7's page](PERFORMANCE-v2026.12.7.md), and are marked as such.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.21 |
| Hardware | 1 node, 8× NVIDIA B200 connected by NVLink 5 (node A and node B are two such nodes) |
| Driver / CUDA | NVIDIA driver 580.159.04 (CUDA 13.0) |
| Model | `deepseek-ai/DeepSeek-V4-Pro`, the FP8 checkpoint with its MTP layer (61 layers, hidden 7,168; 384 routed experts with top-6 plus 1 shared expert per MoE layer; compressed sparse attention: 30 layers compress keys 4:1 and select 1,024 of them with an indexer, 31 layers compress 128:1, every layer adds a 128-token sliding window; 1 NextN layer for multi-token prediction) |
| Weights as executed | as in 2026.12.7: routed experts in MXFP4 (as shipped), FP8 activations in decode (W4A8) and MXFP4 activations in prefill steps of whole 8,192-token prompts (W4A4); attention projections, the indexer query projection and the shared experts in FP8 (block-scaled); compressors, the indexer weight projection, the router and the LM head in BF16 |
| KV cache | FP8, 584 B per token per layer (448 B FP8 latent, 64 B BF16 RoPE part, 8 B scales), plus 132 B per compressed token for the indexer keys of the 4:1 layers |
| Parallel layout | data-parallel attention on 8 GPUs + expert parallelism over 8 GPUs (DP8 + EP8), up to 32 running sequences per GPU |

Defaults of the release (what `inferground serve` uses when no flag is given); the rows marked **new** changed since 2026.12.14 ([changes since 2026.12.14](#26-changes-since-20261214)):

| Setting | Default |
|---|---|
| Speculative decoding | MTP with the checkpoint's NextN layer, 1 draft token, on. `--disable-speculative-decoding` turns it off |
| Context limit | 1,048,576 tokens per request (prompt and output). Requests within 9,472 positions run in the short geometry the official recipe uses; for longer ones each GPU sets aside a long-context KV region. See [Long context](../../../docs/en/quickstart-dsv4pro.md#long-context) |
| **new** Selection in the long-context region | the sparse attention of a request in the long-context region selects its 1,024 compressed keys with SGLang 1.0.0's exact top-k (`[scheduler] long_exact_topk`; `false` restores SGLang 297e54f's kernel, which 2026.12.14 used) |
| Prefill | a whole 8,192-token prompt is one GPU's whole step; other prompts share variable steps of up to 2,048 rows per GPU (1,024 with the prefix cache on) |
| Prefill and decode | never in the same step: a prefill step pauses decode on every GPU |
| Waves of whole prompts | when a wave of whole 8,192-token prompts arrives at once, the server decodes 4 passes after every 8 prefill passes of the wave instead of prefilling the whole wave first (`[scheduler] full_wave_decode_every = 8`, `full_wave_decode_passes = 4`; `full_wave_decode_every = 0` restores 2026.12.7's behaviour) |
| Scheduler paths that leave results unchanged | `[scheduler] sampling_fanout`, `varlen_layer_no_sync`, `prebuild_slots` and `bonus_from_graph`, each `true` (setting one to `false` turns it off alone) |
| Prefix cache | off |
| **new** Prefill order with the prefix cache on | shortest prefill first (`[scheduler] shortest_prefill_first`, on where it applies): waiting requests prefill in order of their uncached prompt rows; with the prefix cache off (the default) the key has no effect and the order stays that of 2026.12.14 |
| Long prefix cache | on, where it applies: with the prefix cache on and a long-context region, the prefix cache keeps a long request's whole context instead of its first 9,472 positions (`[scheduler] long_prefix_cache`; about 6.7 GiB more device memory per GPU at the default context limit) |
| Host and disk KV cache tiers | off |

Every InferGround number on this page comes from `inferground serve --model-path <weights> --host 127.0.0.1 --port <port>` of the 2026.12.21 release build (commit `8d6a9ec57`), with no environment variable and no `--config` file, unless a row says otherwise. **Context limit of the measurements:** the 2026.12.21 rows ran at the default context limit of 1,048,576 tokens, so each GPU set aside its long-context KV region; the official prompts fit in the 9,472 positions of the short geometry. SGLang's official figure in [3](#3-competitors) was measured at a context limit of 9,472 (`--context-length 9472`), with no long-context region. **Prefix cache of the measurements:** off for the official throughput (the default); the test kit turns it on (`[scheduler] prefix_cache = true`) for the accuracy, correctness and multi-turn suites, as each section says.

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`, as in 2026.12.14. Each request has an 8,192-token prompt from the ShareGPT-derived official set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256. Each run starts with 64 untimed warmup requests and a prefix-cache flush.

Node B, 2026-12-19/20: the release build (commit `8d6a9ec57`), one server start with one measured run, at the default context limit (1,048,576). All 512 requests completed.

| Metric | 2026.12.21 (node B, one run) |
|---|---|
| Output throughput, tok/s | **8,469.6** |
| TTFT p50 / p90, s | 3.49 / 13.19 |
| TPOT p50, ms | 26.35 |

- **2026.12.14's figure is from another node.** 2026.12.14's official throughput, 8,494.3 tok/s, is the mean of three runs on node A ([2026.12.14, 2.1](PERFORMANCE-v2026.12.14.md#21-official-throughput-c256)); 2026.12.21's 8,469.6 is one run on node B. The two come from different nodes and are not compared with each other.
- **Neither default change of this release acts on this method.** The exact top-k selection applies to requests in the long-context region; requests within 9,472 positions, and with them the official prompts, are unchanged. Shortest prefill first applies only with the prefix cache on, which is off for this method ([changes since 2026.12.14](#26-changes-since-20261214)).

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release (nor on 2026.12.14 or 2026.12.7).

### 2.3 Mixed load

Not measured again with the release build; 2026.12.14's figures: [2026.12.14, 2.3](PERFORMANCE-v2026.12.14.md#23-mixed-load).

**Multi-turn conversations with the prefix cache on (`cache.multi_turn`).** Not run again on the release build; 2026.12.14's run: [2026.12.14, 2.3](PERFORMANCE-v2026.12.14.md#23-mixed-load). Long multi-turn conversations with the prefix cache on and the 2026.12.21 defaults, against SGLang, are in [changes since 2026.12.14](#26-changes-since-20261214).

### 2.4 Accuracy and correctness

**Accuracy.** Not run again on the release build; 2026.12.14's results: [2026.12.14, 2.4](PERFORMANCE-v2026.12.14.md#24-accuracy-and-correctness). The exact top-k selection changes long requests' outputs slightly; its LongBench v2 measurement is in [changes since 2026.12.14](#26-changes-since-20261214). GSM8K, GPQA Diamond and MMLU-Pro do not reach the long-context region.

**API.** `api` suite, node B, the release build: all cases pass.

**Correctness.** `correctness` suite, node B, the release build: all cases pass. The cases and 2026.12.14's per-case figures: [2026.12.14, 2.4](PERFORMANCE-v2026.12.14.md#24-accuracy-and-correctness).

**Lifecycle.** `robust.lifecycle` on the default launch, and `robust.pressure` (prefix cache on, a small long-context region), release build: pass. With the prefix cache on, the agent stage of `robust.lifecycle` did not schedule a 12,000-token prompt within its 15-minute limit while 384 concurrent short requests held the server full: a known limitation of this release, see [CHANGELOG, Known limitations](../../../CHANGELOG.md#known-limitations).

**Soak.** 6-hour soak of the release build: 0 requests failed, and the probe throughput after the soak over before it is 1.019 (the gate is 0.95). Memory grew beyond the soak's limits: server RSS by 91.0 MiB per hour (limit 64) and one GPU's used memory by up to 1,518 MiB (GPU 7; limit 768). It is taken as bounded and listed under [CHANGELOG, Known limitations](../../../CHANGELOG.md#known-limitations); it will be looked into for 2026.12.28.

### 2.5 Long context (up to 1M tokens)

Not measured again for speed; 2026.12.7's figures: [2026.12.7, 2.5](PERFORMANCE-v2026.12.7.md#25-long-context-up-to-1m-tokens). The exact top-k selection of this release applies to the long-context region; its effect on long requests' speed and outputs is in [changes since 2026.12.14](#26-changes-since-20261214).

### 2.6 Changes since 2026.12.14

**Defaults that change speed.**

| Change | Default | Measured effect | Outputs |
|---|---|---|---|
| Shortest prefill first, only with the prefix cache on (`shortest_prefill_first`) | on with the prefix cache; with it off (the default and the official method) nothing changes | Official method with the prefix cache and a 256 GiB host tier on in both arms (node A, same build, 3 and 4 runs, alternated, no prompt repeats so nothing hits): 8,304 / 8,309 output tok/s (1.0006); TTFT p50 3.74 / 3.73 s, p90 13.38 / 13.43 s; TPOT p50 26.76 / 26.75 ms, p90 29.22 / 29.19 ms. Agentic multi-turn load (below) 104,844 -> 208,066 total tok/s (mean of two runs, 194,804 and 221,328) | the order of prefill changes, not the arithmetic; the device, host and logprob cache-equivalence cases pass with it on |

**Long multi-turn conversations.** The agentic load replays 256 concurrent conversations whose prompts grow turn by turn (up to about a million tokens), with the prefix cache and the host tier (`auto`) on; figures are for the first 18 minutes of the measured phase, on the competitors' node.

| | 2026.12.14 defaults | 2026.12.21 defaults (mean of 2) | SGLang 297e54f (long-conversation configuration, mean of 2) |
|---|---:|---:|---:|
| Total tok/s | 104,844 | 208,066 (194,804 / 221,328) | 160,456 |
| Output tok/s | 863 | 1,432 (1,361 / 1,502) | 1,320 |
| Prefix cache hit rate | 0.895 | 0.963 / 0.965 | 0.951 / 0.930 |
| TTFT p50 / p90 | 31.7 / 386 s | 16.7-17.3 / 151-153 s | 7.8-11.4 / 91-100 s |
| Time between tokens p50 / p90 | 24 / 28 ms | 33-36 / 41-45 ms | 15-24 / 17-30 ms |

Total throughput with the 2026.12.21 defaults is 1.30 times SGLang's (mean of two runs, 1.21-1.38).

Shortest prefill first lets a conversation's next turn, whose prompt is mostly cached, prefill before long new prompts. It has two costs on this load. More requests decode at once, so each step is larger and the time between tokens is longer: at p90 it is longer than SGLang's (41-45 against 17-30 ms). And long new prompts wait behind the short ones: the time to first token is still longer than SGLang's (p50 16.7-17.3 against 7.8-11.4 s, p90 151-153 against 91-100 s). The two runs differ by 13.6 %: in the lower one a single rank spent about ten minutes prefilling one long uncached prompt in 1,024-row chunks and hardly decoded; faster long-prompt prefill is being worked on.

**Which SGLang configuration the comparison uses.** SGLang's long-conversation figures come from its long-conversation configuration: its radix cache and HiCache on, `--schedule-policy shortest-prefill-first`, and `--prefill-decode-interval` 128 in one run and 32 in the other. The official comparison runs SGLang's official C256 recipe, which sets neither. Our figures use the 2026.12.21 defaults with the prefix cache and the host tier on, and no other key set.

**Defaults that change outputs.**

| Change | Default | Measured effect | Outputs |
|---|---|---|---|
| Exact top-k for the long-context region (`long_exact_topk`) | on | Node A, same build, only this setting differs: official C256 8,629 → 8,657 output tok/s (4 and 3 runs, +0.3%, inside the 0.9% spread of the 4 runs without it); TTFT p50 7.89 → 7.83 s, p90 14.10 → 14.04 s; TPOT p50 21.67 → 21.67 ms, p90 27.68 → 27.70 ms. On the release build, against the same build without it: 8,532 / 8,550 output tok/s (one run each without a compiler on the host; six runs in all: 0.9989). Long requests, 8 GPUs: quiet decode gap 24.1–24.4 ms either way, decode gap under load 33.4–33.9 ms either way, prefill of a 131,000-token prompt 7,343–7,408 rows a second per GPU either way. 2 MiB more device memory per GPU | long requests' outputs change slightly; requests within 9,472 positions are unchanged. LongBench v2 (178 items, two server starts each way) 0.612 / 0.596 against 0.584 / 0.590, +1.7 points with a standard error of 1.6 over the paired items; GSM8K, GPQA Diamond and MMLU-Pro do not reach the long-context region |

**A check that did not pass.** With the prefix cache on, a request served from the cache should give what the same request gives uncached. On node A, 64 prompts were each sent uncached, then as a cache hit, then uncached again in another order, while all 8 GPUs were busy, with 24 greedy tokens each. With the exact top-k, 19 of 64 first tokens differed between the cache hit and the first uncached run, against 10 of 64 between the two uncached runs; the line we set before the run was at most 2 more. The mean absolute log-probability difference on the common tokens passed: 0.042 for the cache hit against 0.044 between the uncached runs (line: at most twice). Across the 12 runs of that test (both kernels), 36 pairs of a cache hit and an uncached run differ in 11.6 first tokens on average and 30 pairs of the same kind in 11.8 (7 to 17): runs differ this much from each other whether or not they hit the cache. The line was tighter than that variation, and the check is reported here as not passed. The device, host and logprob cache-equivalence cases of the `correctness` suite pass with the exact top-k.

**Fixes.** The fixes of this release are listed in the [CHANGELOG](../../../CHANGELOG.md).

## 3. Competitors

The other engines were not measured again for this release. Their configurations and full results are on [2026.12.7's page](PERFORMANCE-v2026.12.7.md#3-competitors). The long multi-turn comparison with SGLang 297e54f is in [changes since 2026.12.14](#26-changes-since-20261214).

**Official throughput, node A, measured with 2026.12.14.** SGLang 0.5.23 (commit `297e54fd`) with the recipe of [2026.12.7, 3.3](PERFORMANCE-v2026.12.7.md#33-sglang), two server starts alternated with InferGround on 2026-11-24: 7,482.4 and 7,465.6 tok/s, mean **7,474.0**. vLLM and TensorRT-LLM were not measured on node A.

| Engine | Output throughput, tok/s (node A) | InferGround 2026.12.14 over it |
|---|---|---|
| InferGround 2026.12.14 (2026-12-12, three runs, [2026.12.14, 2.1](PERFORMANCE-v2026.12.14.md#21-official-throughput-c256)) | 8,494.3 | — |
| SGLang 0.5.23 (2026-11-24, two runs) | 7,474.0 | **1.137×** |

The two engines were measured 18 days apart on the same node, not alternated, InferGround at its default context limit (with the long-context region) and SGLang at 9,472. 2026.12.7 on this node (8,460.0, at 9,472) over the same SGLang figure was 1.132×. 2026.12.21's official figure ([2.1](#21-official-throughput-c256)) comes from node B and is not compared with this table.

**Node B, 2026-12-02, compared with 2026.12.7 only.** InferGround 2026.12.7 8,468.0, vLLM 0.34.0 5,843.3, SGLang 0.5.23 7,430.2, TensorRT-LLM 1.3.0 7,194.5 tok/s, each the mean of two runs ([2026.12.7, 3.5](PERFORMANCE-v2026.12.7.md#35-comparison)). These were measured with another release and are not compared with 2026.12.21's figure.

**Mixed load.** Not measured again; 2026.12.7's comparison: [2026.12.7, 3.5](PERFORMANCE-v2026.12.7.md#35-comparison).

## 4. How to reproduce

As in [2026.12.7, 4](PERFORMANCE-v2026.12.7.md#4-how-to-reproduce), with the 2026.12.21 build. To measure 2026.12.14's behaviour for this release's two default changes with this build, pass a `--config` file with `[scheduler] long_exact_topk = false` (selection in the long-context region) or `shortest_prefill_first = false` (prefill order with the prefix cache on). To measure 2026.12.7's behaviour for the wave rule, use `[scheduler] full_wave_decode_every = 0`.

## 5. Distance to the hardware limit

### 5.1 Attainable bound

Not priced again for 2026.12.21: neither of its default changes acts on the official method ([2.1](#21-official-throughput-c256)), and its official figure comes from node B, while the bound below is built on 2026.12.14's node A figure. The bound and work list below are 2026.12.14's.

As in 2026.12.7, the attainable bound is the measured throughput plus the expected gains of the work still open. The work list was re-priced on 2026-12-09 against a build with 2026.12.14's scheduler paths (node B, official method, 61.16 s window: 64 prefill steps of 481 ms at the median, 1,023 full decode steps of 28.4 ms, a 0.67 s tail). Each row's own estimate is discounted by how well estimates of its kind came true in the measured changes of the release cycle: 0.6–1.0 for a change measured on the GPU, 0.4–0.8 for a replay or benchmark upper bound, 0.4–0.7 for a profile estimate on the critical path, 0.15–0.45 for a profile estimate from kernel time or a cost model.

| | Official throughput, node A |
|---|---|
| 2026.12.14, measured (default context limit) | 8,494.3 tok/s ([2026.12.14, 2.1](PERFORMANCE-v2026.12.14.md#21-official-throughput-c256)) |
| Gain of the open work (low / middle / high) | +0.8% / +2.4% / +4.7% |
| Attainable bound | 8,560 / 8,700 / 8,890 tok/s |
| 2026.12.14, share of the bound | 99.2% / 97.7% / 95.5% |
| Best competitor on the same node | SGLang 7,474.0 tok/s ([3](#3-competitors)) |

| Work ([2026.12.7, 6](PERFORMANCE-v2026.12.7.md#6-next-optimizations)) | Saving | Gain, low / middle / high |
|---|---|---|
| Replicate the hottest experts (row 6) | decode 0.35–0.71 ms per step, prefill 1.5–3.1 ms per step after the power cap | 0.30 / 0.69 / 1.23% |
| Fuse decode small kernels (row 3) | 0.25–1.0 ms per decode step on the critical path (kernel time 0.55–1.55 ms) | 0.17 / 0.59 / 1.19% |
| Decode host round trip (row 9) | 0.2–0.38 ms per decode step | 0.14 / 0.30 / 0.52% |
| Decode dense GEMMs (row 4) | 0.35–0.77 ms per decode step on the critical path | 0.09 / 0.29 / 0.59% |
| Prefill mHC and quantization at the HBM rate (row 11) | 2.0–5.9 ms per prefill step after the power cap | 0.08 / 0.23 / 0.43% |
| Prefill fused attention (row 10) | 0–9.8 ms per prefill step after the power cap | 0 / 0.15 / 0.46% |
| First prefill step of each wave (request arrival and tokenization ahead of it) | 0.1–0.36 s of the window | 0.03 / 0.12 / 0.27% |
| **All rows** (no two rows count the same time) | | **0.8 / 2.4 / 4.7%** |

- **Smaller than 2026.12.7's +5.8–13.7%.** That range was the rows' own estimates; this one is discounted as above. Three rows left the list: decode fused attention (row 7) saved −0.01 to +0.17 ms per step on the critical path when built, since the C4 layers' query path was hidden under the indexer chain and fusing moved it onto the critical path; prefill host gaps (row 8) have no block that can be moved ahead (8.8–9.1 ms idle per step, the largest single gap 1.3–1.7 ms); the MegaMoE protocol (row 5) needs a branch of the DeepGEMM kernel, which is not planned. The scheduler paths of 2026.12.14 are in the starting point.
- **The wave rule.** The 2026-12-09 window predates decoding inside waves. Under it the official window is 61.7 s ([2026.12.14, 2.1](PERFORMANCE-v2026.12.14.md#21-official-throughput-c256), mean of three runs) and switches between the prefill and decode weight layouts about 12 times instead of about 4. The row gains above are fractions of the 2026-12-09 window, applied to 2026.12.14's throughput; the window was not profiled again.
- **Not in the bound**, as in 2026.12.7: work that changes the release's data types or its single draft token. FP4 × FP4 prefill projections (+5.8% measured, with an accuracy loss); FP4 attention projection weights with FP8 activations (wo_b alone +3.8% measured, code-continuation edit similarity −0.35 points); deeper MTP with two chained drafts (a replay of real outputs gives 0.4–4.0% after discounting; SGLang with two and three drafts measured −4% and −9% on this method).
- **Why the room is small.** Decode is bound by weight reads: a full decode step takes 1.46 times the time to read every GPU's weights once (19.5 ms). Prefill runs at the power cap, 1.68 times its compute time under the cap (about 286 ms). Both gaps are many small pieces: the MegaMoE protocol, bytes in flight, chains of latency-bound small kernels, the expert-parallel exchange and the wait for the slowest-clocked GPU ([2026.12.7, 5.2](PERFORMANCE-v2026.12.7.md#52-where-the-time-goes)).
- **soak_mix** was not measured again on the release build ([2.3](#23-mixed-load)), so its bound is not recomputed.

### 5.2 Theoretical bound

For reference only: unchanged from 2026.12.7, since it depends only on the hardware and the model: 31.4 s for the official window, 16,700 tok/s ([2026.12.7, 5.1](PERFORMANCE-v2026.12.7.md#51-attainable-bound)). 2026.12.14 reached 51% of it on node A.

## 6. Next optimizations

The open work is the table of [5.1](#51-attainable-bound), ordered by its middle gain on the official method. Each row's basis, size and confidence are in [2026.12.7, 6](PERFORMANCE-v2026.12.7.md#6-next-optimizations) under the same row number; 5.1 says which rows left the list and why. The leading items: replicating the hottest experts (+0.30% to +1.23%), fusing decode small kernels (+0.17% to +1.19%), issuing the next decode step before the host has the previous step's results (+0.14% to +0.52%) and a new kernel structure for decode dense GEMMs (+0.09% to +0.59%). All rows together: +0.8% to +4.7%, +2.4% in the middle.

Under mixed load the largest item of 2026.12.7's list, prefill steps that no longer pause decode (row 1), is still open. Its estimate and the list's soak_mix gains (+19% to +61% in 2026.12.7) were not priced again: 2026.12.14's defaults raised soak_mix by 4.58% and then 0.79% ([2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)), and the release build was not profiled under mixed load ([2.3](#23-mixed-load)). On long multi-turn conversations with the prefix cache on, faster prefill of long prompts is being worked on ([changes since 2026.12.14](#26-changes-since-20261214)).
