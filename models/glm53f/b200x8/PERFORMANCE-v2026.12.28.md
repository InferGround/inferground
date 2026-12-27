# GLM-5.3-Flash on 8×B200: performance, release 2026.12.28

This page records the measured performance of InferGround serving GLM-5.3-Flash on one node with eight B200
GPUs, and vLLM on the same node with the same test methods. 2026.12.28 is the first release with this model,
so there is no earlier release to compare with. All runs are from node A, 2026-12-23 to 2026-12-27.

## 1. Version and setup

| Item | Value |
|---|---|
| InferGround | release 2026.12.28, build `e9ec34176`, at its defaults unless a table says otherwise |
| Builds measured | Speed, except where a table or text names another build: `fd8bee731`, the build before the [fix of the recurrent state](#6-accuracy-and-correctness). That fix, the checks listed with it and a repeat of the official method and of the latency at low concurrency: `e9ec34176`. Long agent conversations and the mixed load were not measured again. The commit tagged for the release can differ from `e9ec34176`; the engine code is the same |
| vLLM | 0.35.0, MTP with 3 draft tokens |
| Model | `zai-org/GLM-5.3-Flash` |
| Layout | data-parallel attention on 8 GPUs and expert parallelism over 8 GPUs (DP8 + EP8) for both engines; up to 32 running requests per GPU for InferGround |

InferGround's defaults that matter here:

| Setting | Default |
|---|---|
| Speculative decoding | MTP with 3 draft tokens, on |
| Prefix cache | **off** (`[scheduler] prefix_cache = true` turns it on) |
| Prompt tokens per GPU per step (`chunk_rows`) | 4,096; 2,048 with the prefix cache on |
| KV pool per GPU | 1,048,576 tokens; 3,145,728 with the prefix cache on |
| Gathered prefill, shortest prefill first, backlog balance | off (see [the option](#41-option-gathered-prefill)) |

## 2. Official throughput (C256)

Prompts of 8,192 tokens, 1,024 output tokens each with `ignore_eos`, 512 requests at concurrency 256, after 64
warmup requests and a cache flush. Prefix cache off.

| | Server starts | Output tokens/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|---|
| InferGround | 6, one pass each | **14,781.2** (14,618.6 to 14,884.4) | 1.64 / 9.78 s | 14.7 / 15.0 ms |
| vLLM 0.35.0 | 2, two passes each | 11,931.7 (11,877.9 to 11,972.9) | 2.58 / 12.42 s | 17.7 / 18.8 ms |

InferGround's output throughput is **1.24 times** vLLM's. All requests finished. For InferGround's runs the GPUs
were not sampled during the timed window, so testkit's check that nothing else ran on them was not made; the
client's timestamps show no pause longer than one prefill step.

The release build `e9ec34176` and `fd8bee731` ran the method again on 2026-12-27, two starts each. The speed is
unchanged, so the table keeps the six earlier starts:

| Order | Build | Output tokens/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|---|
| 1 | `e9ec34176` | 14,953.5 | 1.66 / 9.75 s | 14.5 / 14.9 ms |
| 2 | `fd8bee731` | 14,692.6 | 1.75 / 9.79 s | 14.7 / 15.0 ms |
| 3 | `fd8bee731` | 14,964.3 | 1.74 / 9.78 s | 14.7 / 15.0 ms |
| 4 | `e9ec34176` | 14,713.2 | 1.80 / 9.77 s | 14.6 / 14.9 ms |

The means are 14,833 for `e9ec34176` and 14,828 for `fd8bee731`. As for the six starts, the host's page cache was not
emptied beforehand. During the first start a single-threaded file check was reading from disk on the same machine.

## 3. Latency at low concurrency

Mean of the same six starts, prefix cache off. vLLM was not measured again for this table.

| Concurrency | Output tokens/s | TTFT p50 | TPOT p50 |
|---|---|---|---|
| 1 | 237.1 | 0.044 s | 4.09 ms |
| 16 | 2,577.4 | 0.044 s | 5.69 ms |
| 64 | 7,632.7 | 0.045 s | 7.41 ms |

The release build `e9ec34176` is at the same level. Its two starts of 2026-12-27 gave 238.1 and 237.5 output tokens/s
at concurrency 1, 2,596.2 and 2,574.8 at 16, and 7,737.3 and 7,611.9 at 64. `fd8bee731`, measured in between, gave
237.2 and 237.2, 2,582.6 and 2,571.6, and 7,562.5 and 7,674.9.

## 4. Long agent conversations

256 concurrent sessions of recorded agent work, with long prompts that mostly repeat the previous turn. InferGround
ran with `prefix_cache = true`, which is **not the default**, and `--kv-host-cache-size 896G`. vLLM had its prefix
cache on and the same 896 GiB of host memory. vLLM was measured with 1 (its default), 8 and 32 steps between
prefills. The setting with the highest throughput, 32, was then run a second time.

| | InferGround, 2 runs | vLLM, 32, 2 runs | vLLM, 8, 1 run | vLLM, 1, 1 run |
|---|---|---|---|---|
| Total tokens/s | 387,947 (395,733 / 380,161) | 379,111 (387,893 / 370,328) | 385,822 | 331,604 |
| Output tokens/s | 3,235 | 3,272 | 3,314 | 2,782 |
| TTFT p50 | **0.62 s** | 3.85 s | 1.73 s | 1.02 s |
| TTFT p90 | 8.8 s | 10.7 s | 6.6 s | **2.6 s** |
| TTFT p99 | 71 s | 31 s | 22 s | **14 s** |
| Longest TTFT | 144 s | 74 s | 63 s | **46 s** |
| Output tokens/s per user, p50 | 23.0 | **25.1** | 24.6 | 15.3 |
| Prompt tokens served from cache | 89.2% | 86.8% | 87.0% | 87.1% |
| Requests finished / failed | 8,571 / 1 | 8,388 / 0 | 4,261 / 1 | 3,700 / 0 |

Where there are two runs, the figures are their mean, except the longest TTFT and the request counts.

- **Total throughput is on a par with vLLM's.** The means differ by 2.3%, and each engine's own two runs differ by
  4% to 5%.
- **The first token usually comes sooner, but the slowest ones come much later.** The median is the shortest of the
  four. At p99 InferGround takes 71 s, against 14 to 31 s for vLLM. At p90 vLLM's 1- and 8-step settings are
  faster, and the 8-step setting gives about the same throughput.
- The failed request on our side is a turn that asks for a single token. That token had no visible text, and the
  load generator counts such an answer as failed.

### 4.1 Option: gathered prefill

Three scheduling rules, **off by default**, raise the throughput of this load at a cost to the longest prompts. The
[quick start](../../../docs/en/quickstart-glm53f.md#option-for-many-long-agent-sessions) explains them:

```toml
[scheduler]
prefix_cache = true
prefill_gather_percent = 50
shortest_prefill_first = true
router_prefill_backlog = true
```

| | Default, 2 runs | With the option, 3 runs |
|---|---|---|
| Total tokens/s | 380,161 to 395,733 | 433,648 to 447,230 |
| Output tokens/s per user, p50 | 22.7 to 23.2 | 28.4 to 30.6 |
| TTFT p50 | 0.61 to 0.62 s | 0.57 to 0.59 s |
| TTFT p90 | 8.1 to 9.6 s | 3.6 to 6.2 s |
| TTFT p99 | 67 to 76 s | 45 to 68 s |
| **Longest TTFT** | **130 to 144 s** | **161 to 185 s** |
| TTFT p90, prompts with 64K or more uncached tokens | 67 s | 60 to 83 s |
| TTFT p99, the same prompts | 128 to 130 s | 132 to 158 s |

- Total throughput is 12% to 15% above the mean of the default.
- **The option was measured on development builds, not on the release build**: one run on each of three
  (`5cae51ff2`, `69e6afbd3`, `036c8fd1e`). They differ slightly in how fast a waiting long prompt gains priority and in
  how a GPU is chosen.
- **The option has not been measured on the mixed load.**

## 5. Mixed load

Output tokens per second at 256 concurrent requests, prefix cache off for both engines, 180 seconds per load.
**InferGround is behind vLLM on two of the five loads**: 0.86 times its throughput when requests sample at temperature
0.7, and 0.83 times on the soak mix of long documents, tool calls and structured output. On the other three it is on a
par. We plan to improve both loads in the next release.

InferGround ran at its defaults, build `fd8bee731`, 2026-12-25; the figures are the mean of two server starts, which
differ by at most 0.3%. vLLM 0.35.0 ran on 2026-12-26 with 8 and with 32 steps between prefills, once each. The ratio
is to the better of the two, which is 32 steps; with client disconnects both read the same.

| Load | InferGround | vLLM, 32 | vLLM, 8 | InferGround / best vLLM |
|---|---:|---:|---:|---:|
| Greedy | 27,191 | 27,375 | 27,043 | 0.99 |
| **Temperature 0.7** | 22,689 | **26,263** | 25,974 | **0.86** |
| JSON schema on 10% of requests | 26,345 | 26,892 | 26,024 | 0.98 |
| 5% of clients disconnect | 27,088 | 27,112 | 27,112 | 1.00 |
| **Soak mix** | 18,126 | **21,872** | 20,902 | **0.83** |

The first token comes much sooner with InferGround on every load: at the median in about a quarter or less of vLLM's
time with 32 steps, and about half of its time with 8.

| TTFT p50 / p90 | InferGround | vLLM, 32 | vLLM, 8 |
|---|---:|---:|---:|
| Greedy | **0.073 / 0.124 s** | 0.311 / 0.706 s | 0.152 / 0.258 s |
| Temperature 0.7 | **0.080 / 0.136 s** | 0.307 / 0.718 s | 0.158 / 0.261 s |
| JSON schema on 10% of requests | **0.074 / 0.124 s** | 0.318 / 0.736 s | 0.167 / 0.272 s |
| 5% of clients disconnect | **0.070 / 0.114 s** | 0.330 / 0.728 s | 0.156 / 0.262 s |
| Soak mix | **0.096 / 0.181 s** | 0.487 / 0.892 s | 0.209 / 0.364 s |

No request failed on either side. vLLM's disconnect run with 8 steps was repeated, because other work on the machine
overlapped the first one (26,861); the table has the second.

## 6. Accuracy and correctness

Build `e9ec34176`, the release build; the reference is vLLM 0.35.0.

| Check | Result | Verdict |
|---|---|---|
| GSM8K, 1,319 questions, greedy | 0.9189 (`fd8bee731`: 0.9189); vLLM 0.9212 | PASS |
| GSM8K through the chat API | 0.9606 (`fd8bee731`: 0.9613); vLLM 0.9644; answers cut off: 20, vLLM 18 | PASS |
| smoke suite | 6 of 6 | PASS |
| `api` suite | 41 pass, 2 skipped (no API key was set; the model has no reasoning switch) | PASS |
| `correctness` suite | 13 pass, 3 fail, 1 skipped (batch invariance) | **FAIL**, the next three rows |
| `correctness.sampling.reference` | p = 3e-26, the gate is 0.001 | **FAIL** |
| `correctness.spec_decode_equiv` | first tokens sampled with speculative decoding on and off: p = 4e-13; greedy: 496 of 504 the same, which passes | **FAIL** |
| `correctness.greedy_agreement` | p = 0.0012, the gate is 0.01 | **FAIL** |

- **Sampling against vLLM does not pass.** The check compares how often each first token is drawn over 2,000
  samples. One of its four prompts, "My favourite colour is", differs. Its probabilities change with the number of
  copies of it computed together on a GPU, in both engines: that of " blue" was between 0.21 and 0.56 with
  InferGround and between 0.30 and 0.59 with vLLM. The check that our samples follow the probabilities we report
  (`correctness.sampling.self`) passes.
- **Sampling with speculative decoding on and off does not pass either,** on the same prompt and for the same reason:
  the two runs computed different numbers of copies together. It passed on `fd8bee731`. The fix below is not the
  cause: all 2,000 probabilities recorded for this prompt with speculative decoding on also occur, bit for bit, in
  earlier builds.
- **Greedy agreement does not pass.** The median first difference from vLLM is at character 149; two vLLM runs at
  different concurrency first differ at character 168. Of the five other builds we checked, only `fd8bee731`
  passed, close to the gate (p = 0.0146).
- **Recurrent state fixed after the first measurements.** In `fd8bee731` a step could write a request's recurrent
  state into the slot it was reading, and part of the computation then used the wrong history. No error was reported.
  The release build writes to a separate slot. In its kernel test, with 1 to 32 sequences of up to 15 tokens, the
  results computed together are the same, bit for bit, as those computed alone.
  - With the defaults, this happened when the last piece of a long prompt had 5 to 15 tokens and about 8 or more
    requests ran on the same GPU (16 or more for a piece of 15 tokens). That request's computation was wrong in every
    such kernel test. In our serving test we measured no effect beyond normal variation on the first 8 generated
    tokens; later ones were not checked. For the first token, the mean total variation distance from the same prompt
    sent alone was 0.060 before the fix and 0.043 after it; for last pieces of 16 to 100 tokens, which are not
    affected, it was 0.052 and 0.049. All 8 tokens were the same as when sent alone for 48 of 80 prompts before and
    45 of 80 after (56 and 53 of 80 for the unaffected pieces).
  - With `--disable-speculative-decoding`, this happened when a prompt, or the last piece of one, of 5 to 15 tokens
    was computed in the same step as other requests, with 4 or more requests on the GPU; every request in that step
    was then computed wrongly. Steps that only decode were correct with 1 to 32 requests. In a serving test with
    short prompts and 32 requests per GPU, the mean total variation distance from requests sent one at a time was
    0.105 before the fix and is 0.034 after it. With speculative decoding on it was 0.039 and is 0.035.
  - We saw no error in later pieces of 16 to 4,096 tokens (32 shapes tested).

  How often our runs of `fd8bee731` met the condition, worked out afterwards from the step logs:

  | Load | Requests | Affected |
  |---|---:|---:|
  | [official throughput](#2-official-throughput-c256), the six starts | 3,456 | 0 |
  | Official method, the two repeats of 2026-12-27 | 1,154 | 1 |
  | Official method, four further passes, not on this page | 2,304 | 2 |
  | Mixed load, two runs | 147,703 | 0 (estimate) |
  | GSM8K, both forms | 2,640 | 1 (estimate) |
  | Long agent conversations, two runs | 9,740 | 21 (estimate), about 0.2% |

  In the two repeats on the release build, 2 of 1,154 requests had the same shape; with the fix they are computed
  correctly.

  The logs do not record the length of each piece, so we rebuilt it from the scheduler's rules. For the official
  method every split prompt matched; for the other loads some steps did not, and the agent count may be slightly low.
  The runs of the [option](#41-option-gathered-prefill), on development builds, were not checked.
- **Large images are slow, and too many at once stop the server.** The time to the first token of a request with one
  image, on build `e9ec34176` with nothing else running (three requests each; they differ by less than 0.1 s except at
  896x896):

  | Image, pixels | Prompt tokens | TTFT |
  |---|---:|---:|
  | 896x896 | 1,045 | 0.5 to 0.8 s |
  | 1344x1344 | 2,325 | 2.3 s |
  | 2016x2016 | 5,205 | 10.9 s |
  | 2800x2240 | 8,021 | 25.1 s |

  Every running request on all 8 GPUs waits while an image is encoded. With 240 text requests running, one image of
  2800x2240 paused all of them for about 24.5 s; the longest pause without it was 1.4 s. At 896x896 there was no extra
  pause.

  One request with several images near the largest size stopped the server, and the 16 text requests running beside it
  failed. A fix is planned for the next release. What to do until then is in the
  [quick start](../../../docs/en/quickstart-glm53f.md#5-known-limitations).
- **Soak.** The 6-hour soak was not run for this model.
