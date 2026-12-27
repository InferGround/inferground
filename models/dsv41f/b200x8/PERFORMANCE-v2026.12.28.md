# DeepSeek-V4.1-Flash on 8x B200: performance

This page has what was measured for InferGround 2026.12.28. Anything not measured again stays on the page of the
release that measured it, and this page links to it. Two nodes of the same type are used across releases, node A and
node B. **Every number of this release was measured on node A**; numbers from different nodes are never compared.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.28, build `7b5e7fd45` |
| Builds measured | Speed and accuracy (GSM8K, GPQA, MMMU): `3d52a5637`, the build before the [fix for structured output with logprobs](#25-accuracy-and-correctness). The `correctness`, `smoke` and `api` suites, the lifecycle test and that fix: `7b5e7fd45`. The official method was also run once on `7b5e7fd45`, see [2.1](#21-official-throughput-c256) |
| Hardware, driver | 8x NVIDIA B200 in one node, NVLink 5; driver 580.159.04, CUDA 13.0 |
| Checkpoints | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), used for every table unless it says otherwise; **new**: [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), see [2.7](#27-the-1214-checkpoint) |
| Weight formats, layout, defaults | as on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#1-version-and-setup): DP8 + EP8, up to 32 running requests per GPU, DSpark speculative decoding, image input on, 1,048,576 tokens of context, prefix cache off |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. 512 requests, each with an 8,192-token prompt and 1,024 output tokens (`ignore_eos`), run
closed-loop at concurrency 256, after 64 untimed warm-up requests and a prefix-cache flush. Release defaults, prefix
cache off. TTFT and TPOT are the means of each run's percentiles. Two server starts of each build on node A, 2026-12-24. Each start runs the method twice and the second pass
counts, for every engine on this page.

| | 2026.12.21 (`8d6a9ec57`) | 2026.12.28 (`3d52a5637`) |
|---|---:|---:|
| Output tokens/s, mean of the second passes | 24,566.6 | **24,799.0** |
| Second passes | 24,190.0 / 24,943.1 | 24,423.0 / 25,174.9 |
| First passes, not counted | 23,706.5 / 23,461.6 | 23,706.6 / 24,203.4 |
| TTFT p50 / p90, s | 1.75 / 3.19 | 1.74 / 3.13 |
| TPOT p50 / p90, ms | 4.84 / 6.86 | 4.78 / 6.81 |

Throughput is flat (+0.9%, less than the 3% between two starts of one build). 2026.12.21's README gave 24,482 on this
node.

The release build `7b5e7fd45` ran the method once, on 2026-12-27: 25,357.6 on the second pass and 24,598.5 on the first.
The host's page cache was emptied before that start and not before the others, so the table keeps the figures of
`3d52a5637`, and we do not claim a speedup.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release; see [2026.12.21, 2.3](PERFORMANCE-v2026.12.21.md#23-other-concurrencies).

### 2.3 Mixed load

> **Correction.** The page of 2026.12.7 gave 10.7x SGLang on `soak_mix`. SGLang had not been tuned for this load and ran
> at about a fifth of its own official throughput, for a reason we had not found. The ratio was withdrawn in 2026.12.14
> and should not be quoted. It will be measured again.

Not measured on this release; see [2026.12.21, 2.4](PERFORMANCE-v2026.12.21.md#24-mixed-load).

### 2.4 Long agent conversations

> **Correction.** The page of 2026.12.21 gave 1.31x SGLang on long agent conversations. The host-memory caches were not
> the same size: 512 GiB for InferGround, about 1,135 GB for SGLang. That was to InferGround's disadvantage, by an amount
> we have not measured. The table below replaces it. The host caches still differ, about 140 GB per GPU for SGLang
> against our 64 GiB.

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent sessions (harness 1.0.14) with 256 sessions in
flight. Prompts grow turn by turn and mostly repeat the previous turn. Total tokens/s counts prompt and output tokens,
cached prompt tokens included. Both engines ran on node A with the same corpus and seed, a 900-second window and no limit on the session
context, on checkpoint 1017. InferGround ran its release defaults with the prefix cache on (`prefix_cache_mb = 16384`)
and `--kv-host-cache-size auto` (64 GiB per GPU).

**InferGround gives more total throughput, and each user gets tokens more slowly**: 1.17 times SGLang's total
tokens/s, at 0.65 times its output speed per user (128.5 against 196.4 tokens/s at the median).

| | InferGround, mean of 2 runs (each) | SGLang e45e1d0c, 1 run | InferGround / SGLang |
|---|---:|---:|---:|
| Total tokens/s | **1,201,232** (1,201,265 / 1,201,200) | 1,030,359 | **1.17** |
| Output tokens/s per user, p50 | 128.5 (127.6 / 129.4) | **196.4** | **0.65** |
| Output tokens/s | 9,183 (9,184 / 9,182) | 7,163 | 1.28 |
| TTFT p50 | 1.89 s (1.90 / 1.88) | 1.96 s | 0.96 |
| TTFT p90 | 7.4 s (7.7 / 7.1) | 10.1 s | 0.73 |
| Time between tokens p50 / p90 | 7.8 / 12.2 ms | **5.1 / 6.1 ms** | 1.53 / 2.00 |
| Prompt tokens served from the cache | 95.5% | 97.2% | |
| Requests finished / failed | 18,016 / 0 | 7,291 / 0 | |

- SGLang ran its long-conversation configuration: radix cache and HiCache (ratio 2, about 140 GB per GPU, more than
  our 64 GiB), `--schedule-policy shortest-prefill-first`, `--prefill-decode-interval 128`, the prefill delayer on,
  DSpark with 6 draft tokens, DP attention over 8 GPUs with EP8, behind sglang-router 0.3.2.
- An earlier SGLang run with the same configuration compiled kernels inside its timed window and read 1,013,256. It
  is not used.
- 2026.12.21's page gives 1.31. That comparison was on the other node and SGLang ran without the prefill delayer, so
  the two ratios do not show a change in InferGround.

### 2.5 Accuracy and correctness

GSM8K, GPQA and MMMU ran on build `3d52a5637`, the other checks on the release build `7b5e7fd45`, where every check of
the suites had the same verdict as on `3d52a5637`. The accuracy gate is a difference of at most 2 standard errors from the
reference.

| Check | Result | Reference | Verdict |
|---|---|---|---|
| GSM8K, 1,319 questions | 0.9113 | DeepInfer 0.9166 | PASS (z = 0.5) |
| GPQA Diamond, 198 questions | 0.7374 | DeepInfer 0.7778 | PASS (z = 0.9) |
| MMMU, 512 questions | 0.6602 | DeepInfer 0.6875 | PASS (z = 0.9) |
| `correctness` suite | 16 pass, 1 skipped | | PASS |
| `smoke` suite | 6 pass | | PASS |
| `api` suite | 41 pass, 1 fail, 1 skipped | | **FAIL**, below |

`api.structured.json_object` does not pass the test kit's gate: 52 of 150 replies were valid JSON at `max_tokens` 256
(the gate is 98%). The build of 2026.12.21 read 52 of 150 too; SGLang 0.5.23 on the same questions read 41 of 150.
All 98 other replies were cut off at those 256 tokens, and none broke the JSON grammar.

**Structured output with logprobs.** In earlier releases one valid request that asks for both can stop the server (see
the [changelog](../../../CHANGELOG.md)). We reproduced it on 2026.12.21 and on `3d52a5637`. On the release build, on
each of the two checkpoints, 100 such requests sent among about 2,500 ordinary ones were all answered, as were the
ordinary ones, and every health check in between succeeded. The answers to 35 ordinary requests were the same, bit for
bit, as those of `3d52a5637`.

**Lifecycle.** `robust.lifecycle` passes with the defaults and with the prefix cache on.

**Soak.** The 6-hour soak was not run on the 2026.12.28 build. The 2026.12.21 build did not pass it: the server's memory
grew by 321 MiB per hour (limit 64), 996 MiB in all. No request of 166,493 failed, and the probe throughput after the
soak was 1.001 of the one before (the gate is 0.95). The cache-aware router's prefix tree grows until it reaches its
limit of 2^26 tokens per GPU, after an estimated 14 hours under this load; we take the growth to be bounded for that
reason.

### 2.6 Changes since 2026.12.21

The metrics now follow vLLM's way of counting. A request for structured output with logprobs no longer stops the server
([2.5](#25-accuracy-and-correctness)). The fixes and the other changes are in the [changelog](../../../CHANGELOG.md).

### 2.7 The 1214 checkpoint

The other tables are measured on the 1017 checkpoint. This section gives InferGround's own figures on
[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`, on node A. We have not measured other engines on it for speed, so
there is no speed comparison.

**Speed**, 2026.12.28 (build `3d52a5637`), default launch, one start on 2026-12-25; the second of two passes:

| Measurement | Result |
|---|---|
| Official method, 256 concurrent, output tokens/s | 26,787.1 (first pass 25,924.4); 512 of 512 requests completed in both |
| TTFT p50 / p90 | 1.74 s / 3.13 s |
| TPOT p50 / p90 | 4.7 ms / 6.6 ms |

In the official load, which sets `ignore_eos`, a few requests go several seconds without a streamed event:
the model emits end-of-sequence tokens, which have no text (see the
[quick start](../../../docs/en/quickstart-dsv41f.md#streaming-with-ignore_eos)). They count as output
tokens, and they lengthen the longest gap between events of those requests.

**Accuracy and correctness**, 2026.12.21 release (build `8d6a9ec57`), 2026-12-23 and 2026-12-24. The
correctness checks were run again with build `3d52a5637` on 2026-12-25, and all 12 passed at the
first run: agreement with DeepInfer 438 / 504 (0.869), our own run-to-run agreement 471 / 504 (0.935),
speculative decoding on vs off 448 / 504 (0.889), GPU cache hit vs no hit 0.781, sampling against DeepInfer
p = 1.0. All 12 passed again on the release build `7b5e7fd45` on 2026-12-27. GSM8K, MMMU and the `api` suite were not run again. The reference is DeepInfer on the same weights and the
same node, recorded once.

| Check | Result | Gate |
|---|---|---|
| GSM8K, 1,319 questions, greedy, two runs | 0.9249 / 0.9181; DeepInfer 0.9265 | PASS (second run judged: z = 0.8, gate z <= 2; the first ran before there was a reference) |
| MMMU, 512 questions, greedy, two runs | 0.6816 / 0.6699 | not judged: no valid reference on these weights |
| smoke suite | 6 of 6 | PASS |
| `api` suite | 40 pass, 2 fail, 1 skipped (the 401 check: no API key was set) | **FAIL**, below |
| `api.structured.json_object` | 53 of 150 replies valid JSON at `max_tokens` 256 | **FAIL** |
| `api.prompt_lengths`, 7 lengths from 143 to 8,191 tokens | first token 7 / 7, top-1 match 1.000, mean abs. logprob error 0.0539 | **FAIL**: error <= 0.05 |
| greedy agreement with DeepInfer | 437 / 504 identical outputs (0.867) | PASS: >= 0.83 |
| our own run-to-run agreement | 457 / 504 (0.907); DeepInfer's own 450 / 504 | PASS: >= 0.85 |
| speculative decoding on vs off | 445 / 504 (0.883) | PASS: >= 0.83 |
| sampling against DeepInfer | first run p = 3.4e-6; p = 1.0 against DeepInfer without its top-1,024 cut | first **FAIL**, then PASS: p >= 0.001 |
| GPU cache hit vs no hit, 64 prompts, four runs | 0.750, then 0.734 / 0.781 / 0.750 | first **FAIL** (>= 0.7538), then PASS (>= 0.666 / 0.615 / 0.649) |
| host-memory and disk cache hit vs no hit | pass | PASS |
| other sampling checks, stop tokens, cache hits on generated text | pass | PASS |
| logprobs of chosen tokens; logprobs on GPU cache hits | not judged | no SGLang reference on these weights |

- **JSON object.** All 97 invalid replies were cut off at the check's 256 tokens; none broke the grammar. With
  `max_tokens` 2,048, all 150 replies were valid and the longest had 672 tokens.
- **Prompt lengths.** The logprob error is 0.0039 above the gate. The chosen tokens agree everywhere they were
  compared (68 positions).
- **Sampling.** DeepInfer's default recipe draws only from the 1,024 most likely tokens, and InferGround draws
  from all of them. After the first run failed, the reference was recorded again without that cut.
- **GPU cache.** The gate comes from how well the same run repeats itself without hits, so it moves from run to
  run. The first run missed its gate by one prompt in 64. The repeats used newly started servers.

## 3. Competitors

**Official throughput.** DeepInfer was the fastest other engine for this model in our earlier measurements, so it was
measured again, on node A on 2026-12-24, with the configuration of [2026.12.21's page](PERFORMANCE-v2026.12.21.md#34-deepinfer). Two server
starts with two passes each; the second counts.

| Engine | Output tokens/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---:|---:|---:|
| InferGround 2026.12.28, 2 starts | **24,799.0** | 1.74 / 3.13 | 4.78 / 6.81 |
| DeepInfer, 2 starts | 22,120.2 (21,723.9 / 22,516.4) | 2.29 / 3.79 | 4.93 / 6.75 |

InferGround is at **1.12x**. The other engines were not measured again with this method; see
[2026.12.21, 3](PERFORMANCE-v2026.12.21.md#3-competitors).

**Where the others are better.** On long agent conversations each user gets tokens faster with SGLang (196.4 against
128.5 tokens/s). DeepInfer's TPOT at p90 is slightly shorter on the official method.

## 4. How to reproduce

The commands are on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#4-how-to-reproduce); run them with the 2026.12.28 build.

## 5. Distance to the hardware limit

Not worked out again. 2026.12.7 was at 93% to 98% of its bound of 24,460 to 25,750 tokens/s
([2026.12.21, 5.3](PERFORMANCE-v2026.12.21.md#53-attainable-bound-and-where-this-release-stands)). The theoretical bound, for reference only, is
unchanged at 81,000 tokens/s.

## 6. Next optimizations

No more work is scheduled for the official method. The list of [2026.12.21's page](PERFORMANCE-v2026.12.21.md#6-next-optimizations) stays, for
reference. The focus is on long agent conversations, where the speed per user is behind SGLang's.
