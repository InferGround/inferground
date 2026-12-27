# GLM-5.3 on 8x B200: performance

This page has what was measured for InferGround 2026.12.28. Anything not measured again stays on the page of the
release that measured it, and this page links to it. Two nodes of the same type are used across releases, node A and
node B. **Every number of this release was measured on node A**; numbers from different nodes are never compared.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.28, build `fd8bee731` |
| Hardware, driver | 8x NVIDIA B200 in one node, NVLink 5; driver 580.159.04, CUDA 13.0 |
| Model, weight formats, KV cache, layout | as on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#1-version-and-setup): the FP8 checkpoint `zai-org/GLM-5.3`, DP8 + EP8, up to 32 running requests per GPU, MTP with 3 draft tokens |
| **new** Requests with a format constraint or tools | take part in every step (`[scheduler] grammar_overlap = true`); the threads that compute their masks are now counted per GPU (`grammar_mask_threads = 4`). See [2.6](#26-changes-since-20261221) |
| Prefix cache, host and disk tiers | off by default |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. 512 requests, each with an 8,192-token prompt and 1,024 output tokens (`ignore_eos`), run
closed-loop at concurrency 256, after 64 untimed warm-up requests and a prefix-cache flush. Release defaults, prefix
cache off. TTFT and TPOT are the means of each run's percentiles. Three server starts of each build on node A, 2026-12-24 and 2026-12-25.

| | 2026.12.21 (`8d6a9ec57`) | 2026.12.28 (`fd8bee731`) |
|---|---:|---:|
| Output tokens/s, mean | 8,838.0 | **8,851.1** |
| Each start | 8,882.0 / 8,781.5 / 8,850.5 | 8,837.4 / 8,851.1 / 8,864.9 |
| TTFT p50 / p90, s | 2.68 / 17.17 | 2.86 / 17.19 |
| TPOT p50 / p90, ms | 25.22 / 25.51 | 25.05 / 25.36 |

- Throughput is flat (+0.1%).
- 2026.12.21's page gives 8,749, measured on node B; it is not compared with this table.
- One more start of the 2026.12.28 build read 8,791.1. Another job was running on the machine during its timed window,
  so it was replaced by the third start above.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release.

### 2.3 Mixed load

> **Correction.** The pages of 2026.12.7, 2026.12.14 and 2026.12.21 gave 4.52x to 6.27x SGLang on this load (3.93x
> for the soak mix at concurrency 384). Those ratios were too high and are replaced by the table below: SGLang had run
> an older version with its configuration for the official throughput method, without its prefill delayer, and had not
> been tuned for this load.

Output tokens per second at 256 concurrent requests, prefix cache off for both engines, 180 seconds per load, node A,
2026-12-26. InferGround ran at its defaults, build `fd8bee731`: two server starts, one before and one after SGLang's.
SGLang is 0.5.23 (`297e54fd`) with `--enable-prefill-delayer`. **SGLang was run once, with this one configuration**; we
did not try others, such as a prefill-decode interval, in this measurement.

| Load | InferGround, mean of 2 (each) | SGLang, 1 run | InferGround / SGLang |
|---|---:|---:|---:|
| Greedy | 18,745 (18,864 / 18,625) | 10,071 | **1.86** |
| Temperature 0.7 | 15,977 (16,074 / 15,880) | 8,560 | **1.87** |
| JSON schema on 10% of requests | 18,075 (18,166 / 17,984) | 9,347 | **1.93** |
| 5% of clients disconnect | 18,744 (18,750 / 18,738) | 9,855 | **1.90** |
| Soak mix (long documents, tools, structured output) | 12,676 (12,724 / 12,629) | 7,791 | **1.63** |

| TTFT p50 / p90 | InferGround | SGLang |
|---|---:|---:|
| Greedy | 0.073 / 0.082 s | 1.12 / 2.95 s |
| Temperature 0.7 | 0.077 / 0.084 s | 0.95 / 10.2 s |
| JSON schema on 10% of requests | 0.074 / 0.082 s | 1.03 / 5.88 s |
| 5% of clients disconnect | 0.075 / 0.084 s | 1.15 / 2.86 s |
| Soak mix | 0.082 / 0.146 s | 1.14 / 11.4 s |

- No request failed on either side.
- SGLang was not steady within the 180 seconds: at temperature 0.7 its throughput fell from 9,136 to 8,038 tokens/s
  between the first and the last of 12 equal parts of the window, and its TTFT p90 rose from 6.9 to 20.1 s. The ratios
  therefore depend on the length of the window.
- In the soak mix, the p90 latency of every kind of request was lower than SGLang's in these runs: chat 22.2 against
  28.4 s, tool calls 5.0 against 7.8 s, structured output 6.1 against 18.0 s, long documents 1.4 against 11.0 s (time
  to the last token), and for clients that disconnect 0.18 against 12.0 s (time to the first token).

### 2.4 Long agent conversations

> **Correction.** The page of 2026.12.21 gave 1.37x SGLang on long agent conversations, and 1.79x to 1.80x with the
> long-prompt rule on. SGLang was still loading kernels in the first 4 minutes of the measured window, so that run
> should not have been used for a ratio. The table below replaces both.

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent sessions (harness 1.0.14) with 256
sessions in flight. Prompts grow turn by turn and mostly repeat the previous turn. Both engines ran on node A with
the same corpus, seed, 1,800-second window and limit of 850,000 tokens per session context, the prefix cache on and
a 1,536 GiB host-memory tier. Total tokens/s counts prompt and output tokens, cached prompt tokens included.

**With the defaults InferGround is ahead on total throughput (1.14x), but each user gets tokens at 0.81x SGLang's
speed.** The tuned configuration is ahead on both (1.40x and 1.14x). It is not the default: it adds the four keys of the long-prompt rule
(`prefill_decode_interval = 32`, `prefill_interval_long_prompt = 16384`, `prefill_interval_min_decode = 2`,
`prefill_interval_fill = 75`), as in the [quick start](../../../docs/en/quickstart-glm53.md). The rule makes long
uncached prompts wait longer; its costs are on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#26-changes-since-20261214).

| | InferGround, defaults, mean of 2 runs (each) | InferGround, tuned, mean of 2 runs (each) | SGLang 2544c9a |
|---|---:|---:|---:|
| Total tokens/s | **174,217** (172,208 / 176,225) | **214,219** (215,970 / 212,467) | 152,837 |
| Total / SGLang | **1.14** | **1.40** | |
| Output tokens/s | 1,366 (1,344 / 1,388) | 1,688 (1,728 / 1,649) | 1,166 |
| TTFT p50 | 4.4 s (4.0 / 4.8) | 6.6 s (6.8 / 6.4) | 10.1 s |
| TTFT p90 | 102 s (96 / 108) | 81 s (90 / 72) | 142 s |
| Output tokens/s per user, p50 | 28.4 (27.3 / 29.5) | 40.2 (39.6 / 40.8) | 35.2 |
| Time between tokens p50 / p90 | 35.2 / 70.0 ms | 24.9 / 32.5 ms | 28.4 / 33.2 ms |
| Prompt tokens served from the cache | 96.1% | 96.9% | 97.5% |
| Requests finished / failed | 6,259 / 0 | 6,890 / 1 | 2,603 / 0 |

- **SGLang compiled one kernel for the first time inside the timed window**, so testkit reports that run as ERROR and
  not as a valid reference. We use it all the same: an earlier run with the same configuration compiled 21 kernels in
  its window and read 152,466, 0.2% lower. The two runs are the only ones on this node.
- SGLang ran its long-conversation configuration: radix cache and HiCache with write-back,
  `--schedule-policy shortest-prefill-first`, `--prefill-decode-interval 32`, the prefill delayer on, speculative
  decoding with 2 draft tokens, DP attention over 8 GPUs with EP8, behind sglang-router 0.3.2.
- In the second run with the defaults the load generator stalled while writing its summary, after the timed window had
  ended. Its figures were computed afterwards from the request records with the test kit's own functions, which give
  every figure of the first run exactly.
- The host kernel was compacting memory during both windows with the defaults: about 1 CPU core in the first run and
  about 2 in the second. We have not measured what this costs.
- The failed request, in our second tuned run, is a turn that asks for a single token. That token had no visible text, and
  the load generator counts such an answer as failed.
- These figures are not comparable with 2026.12.21's page, which used the other node and a 13-minute window.

### 2.5 Accuracy and correctness

Release build. The accuracy gate is a difference of at most 2 standard errors from the reference.

| Check | Result | Reference | Verdict |
|---|---|---|---|
| GSM8K, 1,319 questions | 0.9212 | SGLang 0.9265 | PASS (z = 0.5) |
| GPQA Diamond, 198 questions | 0.6616; 63 answers reached the token limit | SGLang 0.6313; 67 | PASS (z = 0.6) |
| `correctness` suite | 16 pass, 1 skipped | | PASS |
| `smoke` and `api` suites | 6 pass; 41 pass, 2 skipped | | PASS |

**Lifecycle.** `robust.lifecycle` passes with the defaults. With the prefix cache on it does **not** pass: under an
overload of 384 concurrent requests, 5 of the test's 16 other requests had no answer after 10 minutes, because shorter
prompts kept going first, and the next round was stuck in the same way when the test ended at 15 minutes. This is a known limitation, see the [changelog](../../../CHANGELOG.md).

**Soak.** The 6-hour soak was not run on the 2026.12.28 build. On the 2026.12.21 build it passed: 14,573 requests, none
failed; the probe throughput after the soak was 0.994 of the one before (the gate is 0.95); the server's memory grew by
27.4 MiB per hour (limit 64) and GPU memory by 1.4 MiB per hour (limit 16).

### 2.6 Changes since 2026.12.21

- **Requests with a format constraint or tools take part in every step.** At 256 concurrent requests, a fifth of them
  with a constraint or tools, those took 47% less time and total output throughput rose by 8.4%. Other requests pay for
  it: 3.5% more time per output token for plain chat, 5% more time for long-document requests, and TTFT p90 up from 126
  to 147 ms. Loads without such requests are not affected.
- **The mask threads are counted per GPU**, 4 each by default, 32 in all instead of 8.
- Options that are off by default, and all fixes: see the [changelog](../../../CHANGELOG.md).

## 3. Competitors

**Official throughput.** TensorRT-LLM 1.3.0 was the fastest engine for GLM-5.3 in our earlier measurements, so it was
measured again, on node A on 2026-12-24, in DP8 + EP8 and with the configuration of
[2026.12.21's page](PERFORMANCE-v2026.12.21.md#33-tensorrt-llm). Two server starts with two passes each.

| Engine | Output tokens/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---:|---:|---:|
| InferGround 2026.12.28, 3 starts | **8,851.1** | 2.86 / 17.19 | 25.05 / 25.36 |
| TensorRT-LLM 1.3.0, 2 starts | 5,927.0 (6,038.5 / 5,815.6) | 4.69 / 23.03 | 30.84 / 32.09 |

InferGround is at **1.49x**. TensorRT-LLM's four passes range from 5,746 to 6,331 tokens/s. SGLang and vLLM were not measured again with this method; their earlier results are on
[2026.12.21's page](PERFORMANCE-v2026.12.21.md#31-summary-c256-8192-in--1024-out).

**Mixed load** and **long agent conversations** against SGLang: [2.3](#23-mixed-load) and
[2.4](#24-long-agent-conversations).

**Where the others are better.** On long agent conversations with the defaults, each user gets tokens faster with SGLang
(35.2 against 28.4 tokens/s), and its time between tokens is shorter.

## 4. How to reproduce

The commands are on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#4-how-to-reproduce); run them with the 2026.12.28 build. For the tuned column of
[2.4](#24-long-agent-conversations), pass the four `[scheduler]` keys in a `--config` file, as in the
[quick start](../../../docs/en/quickstart-glm53.md#4-serve).

## 5. Distance to the hardware limit

The attainable bound was not recomputed. The measured throughput is above the bound worked out without the Mega MoE
kernel ([2026.12.21, 5.2](PERFORMANCE-v2026.12.21.md#52-attainable-bound)). The theoretical bound, for reference only, is unchanged at 18,100
tokens/s.

## 6. Next optimizations

The list of [2026.12.21's page](PERFORMANCE-v2026.12.21.md#6-next-optimizations) stays, for reference. The focus is on long agent
conversations and mixed loads.
