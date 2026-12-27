# DeepSeek-V4-Pro on 8x B200: performance

This page has what was measured for InferGround 2026.12.28. Anything not measured again stays on the page of the
release that measured it, and this page links to it. Two nodes of the same type are used across releases, node A and
node B. **Every number of this release was measured on node A**; numbers from different nodes are never compared.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.28, build `3d52a5637` |
| Hardware, driver | 8x NVIDIA B200 in one node, NVLink 5; driver 580.159.04, CUDA 13.0 |
| Model, weight formats, KV cache, layout | as on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#1-version-and-setup): the FP8 checkpoint `deepseek-ai/DeepSeek-V4-Pro`, DP8 + EP8, up to 32 running requests per GPU, MTP with 1 draft token |
| **new** With the prefix cache on | short prompts share each prefill step with a long one (`[scheduler] prefill_chunk_sharing = true`), see [2.4](#24-long-agent-conversations) |
| Prefix cache, host and disk tiers | off by default |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. 512 requests, each with an 8,192-token prompt and 1,024 output tokens (`ignore_eos`), run
closed-loop at concurrency 256, after 64 untimed warm-up requests and a prefix-cache flush. Release defaults, prefix
cache off. TTFT and TPOT are the means of each run's percentiles. Two server starts of each build on node A, 2026-12-24.

| | 2026.12.21 (`8d6a9ec57`) | 2026.12.28 (`3d52a5637`) |
|---|---:|---:|
| Output tokens/s, mean | 8,468.3 | **8,478.4** |
| Each start | 8,444.4 / 8,492.1 | 8,468.7 / 8,488.1 |
| TTFT p50 / p90, s | 3.49 / 13.13 | 3.46 / 13.14 |
| TPOT p50 / p90, ms | 26.38 / 28.78 | 26.41 / 28.76 |

Throughput is flat (+0.1%). 2026.12.21's README gave 8,531 on this node, the mean of three starts.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release.

### 2.3 Mixed load

Not measured on this release; 2026.12.14's figures: [2026.12.14, 2.3](PERFORMANCE-v2026.12.14.md#23-mixed-load).

### 2.4 Long agent conversations

> **Correction.** The page of 2026.12.21 gave 1.30x SGLang on long agent conversations, and the README 1.26x. The
> host-memory caches were not the same size: 512 GiB for InferGround, about 160 GB for SGLang. That favoured
> InferGround, by an amount we have not measured. Both ratios are withdrawn until the load is measured again.

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent sessions (harness 1.0.14) with 256 sessions in
flight. Prompts grow turn by turn and mostly repeat the previous turn. Total tokens/s counts prompt and output tokens,
cached prompt tokens included. Release defaults with the prefix cache on and `--kv-host-cache-size auto` (512 GiB on this node),
1,080-second window, 2026-12-25 and 2026-12-26. No other engine was measured on this load for this release.

| | Defaults, mean of 2 runs (each) | `prefill_chunk_sharing = false`, 1 run |
|---|---:|---:|
| Total tokens/s | **254,485** (250,414 / 258,556) | 239,155 |
| Output tokens/s | 1,870 (1,883 / 1,857) | 1,743 |
| TTFT p50 | 6.3 s (6.3 / 6.4) | 16.0 s |
| TTFT p90 | 64 s (61 / 66) | 127 s |
| Output tokens/s per user, p50 | 35.9 (35.0 / 36.9) | 36.8 |
| Time between tokens p50 / p90 | 27.8 / 32.4 ms | 27.2 / 32.4 ms |
| Requests finished / failed | 4,729 / 0 | 2,273 / 0 |

- **What chunk sharing does.** While a long prompt is being prefilled, short ones take part of every step instead of
  waiting for it to end. Total throughput is 6.4% higher and the median time to first token falls from 16.0 to 6.3 s.
- **What it costs.** Long new prompts start later. Comparing the same requests with it on and off, the median time to
  first token is 0.39x with 1,000 to 16,000 uncached tokens, but 1.60x with 16,000 to 64,000 and 2.74x above that (only
  13 pairs). The [quick start](../../../docs/en/quickstart-dsv4pro.md) says how to turn it off.
- These figures are not comparable with 2026.12.21's page, which used the other node.

### 2.5 Accuracy and correctness

Release build. The accuracy gate is a difference of at most 2 standard errors from the reference.

| Check | Result | Reference | Verdict |
|---|---|---|---|
| GSM8K, 1,319 questions | 0.9575 | SGLang 0.9530 | PASS (z = 0.6) |
| GPQA Diamond, 198 questions | 0.7424 | SGLang 0.7323 | PASS (z = 0.2) |
| `correctness` suite | 15 pass, 2 skipped | | PASS |
| `smoke` and `api` suites | 6 pass; 42 pass, 1 skipped | | PASS |

**Lifecycle.** `robust.lifecycle` passes with the defaults. With the prefix cache on it does **not** pass: under an
overload of 384 concurrent requests, none of the test's 16 other requests had an answer after 10 minutes, because shorter
prompts kept going first, and the next round was stuck in the same way when the test ended at 15 minutes. This is a known limitation, see the [changelog](../../../CHANGELOG.md).

**Soak.** The 6-hour soak of the 2026.12.28 build did not pass one of its limits: used memory on one GPU grew by 1,586
MiB (limit 768), and the test is marked **FAIL**. Almost all of it came in the first hour; over the next 5.8 hours no GPU
gained more than 156 MiB. We have not traced it to an allocation. We accept the growth for this release as bounded, because
it levels off, but 6 hours do not show where the bound is. Everything else passed: none of the 20,100 requests failed, the server's memory grew by 45.4
MiB per hour (limit 64; 91.0 on the 2026.12.21 build), and the probe throughput after the soak was 0.992 of the one
before (the gate is 0.95).

### 2.6 Changes since 2026.12.21

- **Prefill chunk sharing** ([2.4](#24-long-agent-conversations)), on by default; it acts only with the prefix cache on.
- **The serving process gives free heap memory back every 10 minutes.** Before, memory used to tokenize long prompts
  stayed with the process. The soak's memory growth fell from 91.0 to 45.4 MiB per hour between the two releases.

The fixes and the options that are off by default are in the [changelog](../../../CHANGELOG.md).

## 3. Competitors

**Official throughput.** SGLang was the fastest other engine for this model in our earlier measurements, so it was
measured again, on node A on 2026-12-24, with the recipe of [2026.12.7, 3.3](PERFORMANCE-v2026.12.7.md#33-sglang) (0.5.23,
commit `297e54fd`). Two server starts with two passes each.

| Engine | Output tokens/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---:|---:|---:|
| InferGround 2026.12.28, 2 starts | **8,478.4** | 3.46 / 13.14 | 26.41 / 28.76 |
| SGLang 0.5.23, 2 starts | 7,190.6 (7,168.7 / 7,212.5) | 7.61 / 17.93 | 27.39 / 33.00 |

InferGround is at **1.18x**. 2026.12.21's README gave 1.14x, with SGLang's reading of 2026-11-24 (7,474.0); InferGround's
own figure has not changed. InferGround ran at its default context limit of 1,048,576 tokens and SGLang at 9,472.

## 4. How to reproduce

The commands are on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#4-how-to-reproduce); run them with the 2026.12.28 build.

## 5. Distance to the hardware limit

Not worked out again. Against [2026.12.14's bound](PERFORMANCE-v2026.12.21.md#51-attainable-bound) of 8,560 to 8,890 tokens/s, this release is
at 95% to 99%. The theoretical bound, for reference only, is unchanged at 16,700 tokens/s.

## 6. Next optimizations

No more work is scheduled for the official method, because less than 5% is left. The list of
[2026.12.21's page](PERFORMANCE-v2026.12.21.md#6-next-optimizations) stays, for reference. The focus is on long agent conversations and mixed
loads; another engine will be measured on long agent conversations under our comparison rules first.
