# MiMo-V2.6-Flash on 8x B200: performance

This page has what was measured for InferGround 2026.12.28. Anything not measured again stays on the page of the
release that measured it, and this page links to it. Two nodes of the same type are used across releases, node A and
node B. **Every number of this release was measured on node A**; numbers from different nodes are never compared.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.28, build `4a9b0d567`. GSM8K, GPQA, correctness, API and speed were all measured on it |
| Hardware, driver | 8x NVIDIA B200 in one node, NVLink 5; driver 580.159.04, CUDA 13.0 |
| Model, weight formats, KV cache, layout | as on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#1-version-and-setup): `XiaomiMiMo/MiMo-V2.6-Flash-MOPD`, DP8 + EP8, up to 32 running requests per GPU, MTP with 3 draft tokens |
| **new** Host-memory tier | `--kv-host-cache-size`, behind the prefix cache; both off by default |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. 512 requests, each with an 8,192-token prompt and 1,024 output tokens (`ignore_eos`), run
closed-loop at concurrency 256, after 64 untimed warm-up requests and a prefix-cache flush. Release defaults, prefix
cache off. TTFT and TPOT are the means of each run's percentiles. Two server starts of each build on node A, 2026-12-24 (2026.12.21) and 2026-12-25 (2026.12.28).

| | 2026.12.21 (`8d6a9ec57`) | 2026.12.28 (`4a9b0d567`) |
|---|---:|---:|
| Output tokens/s, mean | 12,010.4 | **12,116.9** |
| Each start | 11,975.1 / 12,045.8 | 12,150.4 / 12,083.3 |
| TTFT p50 / p90, s | 5.82 / 11.77 | 5.77 / 11.46 |
| TPOT p50 / p90, ms | 14.36 / 20.83 | 14.18 / 20.21 |

Throughput is flat (+0.9%). 2026.12.21's README gave 12,542, measured on node B; it is not compared with this table.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured.

### 2.3 Mixed load

Not measured on this release; see [2026.12.21, 2.3](PERFORMANCE-v2026.12.21.md#23-mixed-load).

### 2.4 Long agent conversations

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent sessions (harness 1.0.14) with 256 sessions in
flight. Prompts grow turn by turn and mostly repeat the previous turn. Total tokens/s counts prompt and output tokens,
cached prompt tokens included. Both engines ran on node A with the same corpus and seed and a 900-second window, on 2026-12-26.
**InferGround ran the configuration recommended for this load, not the defaults**: shortest prefill first,
`prefill_decode_interval = 4`, `host_swa_ratio = 64` and a 1,532 GiB host tier. It costs 13% of the official throughput
(see the [quick start](../../../docs/en/quickstart-mimo26f.md#recommended-for-long-agent-sessions)).

**Total throughput is on a par with SGLang's**, and each user gets tokens at 1.89x the speed. The slowest tenth of the
requests wait longer for their first token.

| | InferGround, mean of 3 runs (each) | SGLang 0.5.23 with MTP, 1 run | SGLang without MTP, 1 run | InferGround / SGLang with MTP |
|---|---:|---:|---:|---:|
| Total tokens/s | 257,428 (270,752 / 250,797 / 250,734) | 255,114 | 132,220 | on a par (1.01) |
| Output tokens/s | 1,870 (2,003 / 1,875 / 1,733) | 1,871 | 777 | 1.00 |
| Output tokens/s per user, p50 | **38.6** (41.5 / 39.5 / 34.9) | 20.4 | 8.6 | **1.89** |
| TTFT p50 | **1.34 s** (1.02 / 1.16 / 1.82) | 5.37 s | 6.74 s | 0.25 |
| TTFT p90 | 47.5 s (47.5 / 46.7 / 48.2) | **38.1 s** | 95.6 s | 1.25 |
| Time between tokens p50 / p90 | **26.0 / 37.2 ms** | 48.9 / 65.2 ms | 116.6 / 132.4 ms | 0.53 / 0.57 |
| Requests finished / failed | 7,034 / 0 | 2,618 / 0 | 1,359 / 0 | |

- **Why "on a par".** Our three runs are 1.06x, 0.98x and 0.98x SGLang's: two of the three are below it, and the 1%
  between the means is smaller than the difference between our own runs.
- The host kernel was compacting memory during all three of our windows, about 1 CPU core in the first run and about 2 in
  the second and third, and hardly during SGLang's. We have not measured what this costs.
- The third run was made on 2026-12-27, with transparent huge pages off in the load generator. They were on in the other
  runs, SGLang's included.
- SGLang ran shortest prefill first, a prefill-decode interval of 4, its radix cache and HiCache with 1,511 GB of host
  memory (1,642 GB without MTP), in DP8 + EP8. Its MTP needs the loading fix described on
  [2026.12.21's page](PERFORMANCE-v2026.12.21.md#32-sglang).
- 2026.12.21's page gave 0.54x SGLang. InferGround had no host-memory tier then, and those runs were on the other node,
  so the two ratios are not compared.

### 2.5 Accuracy and correctness

Release build. The accuracy gate is a difference of at most 2 standard errors from the reference.

| Check | Result | Reference | Verdict |
|---|---|---|---|
| GSM8K, 1,319 questions | 0.9113 | SGLang 0.8976 | PASS (z = 1.2) |
| GPQA Diamond, 198 questions | 0.5909; 50 answers reached the token limit | SGLang 0.6667; 39 | PASS (z = 1.6) |
| `correctness` suite | 13 pass, 4 skipped | | PASS |
| `smoke` and `api` suites | 6 pass; 42 pass, 1 skipped | | PASS |

GPQA is 7.6 points below SGLang's, which is inside the gate: with 198 questions it stands for 1.6 standard errors.

**Lifecycle.** `robust.lifecycle` passes with the defaults and with the prefix cache on.

**Soak.** No 6-hour soak of MiMo-V2.6-Flash has been completed yet. The one of the 2026.12.21 build, announced on that
release's page, was started and not finished, and it was not run on the 2026.12.28 build.

### 2.6 Changes since 2026.12.21

- The host-memory tier and the configuration for long agent sessions ([2.4](#24-long-agent-conversations)).
- `min_p` now applies to every token of an answer with MTP on; before, only to the first. This and the other fixes are in
  the [changelog](../../../CHANGELOG.md).

## 3. Competitors

**Official throughput.** SGLang 0.5.23 with MTP, on node A on 2026-12-24, with the configuration of
[2026.12.21's page](PERFORMANCE-v2026.12.21.md#32-sglang). Two server starts with two passes each.

| Engine | Output tokens/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---:|---:|---:|
| InferGround 2026.12.28, 2 starts | **12,116.9** | 5.77 / 11.46 | 14.18 / 20.21 |
| SGLang 0.5.23 with MTP, 2 starts | 9,190.6 (9,255.9 / 9,125.4) | 8.17 / 15.34 | 18.67 / 28.26 |

InferGround is at **1.32x**. 2026.12.21's README gave 1.38x, with an earlier reading of SGLang on this node (8,977).

**Where the others are better.** On long agent conversations SGLang's time to first token is shorter at p90 (38.1
against 47.5 s).

## 4. How to reproduce

The commands are on [2026.12.21's page](PERFORMANCE-v2026.12.21.md#4-how-to-reproduce); run them with the 2026.12.28 build. The
configuration of [2.4](#24-long-agent-conversations) is in the
[quick start](../../../docs/en/quickstart-mimo26f.md#recommended-for-long-agent-sessions).

## 5. Distance to the hardware limit

Not computed yet.

## 6. Next optimizations

The attainable bound is worked out first. On long agent conversations, the time to first token at p90 is what is left
behind SGLang.
