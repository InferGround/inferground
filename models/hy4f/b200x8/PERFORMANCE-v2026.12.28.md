# Hy4-Flash on 8×B200: performance, release 2026.12.28

This page records the measured performance of InferGround serving Hy4-Flash on one node with eight B200 GPUs, and
vLLM on the same node with the same test methods. 2026.12.28 is the first release with this model, so there is no
earlier release to compare with. Unless a table says otherwise, the runs are from node A: InferGround's from the
morning of 2026-12-25, vLLM's from the evening before.

## 1. Version and setup

| Item | Value |
|---|---|
| InferGround | build `d2e5c839a`, at its defaults: DFly2 with 5 draft tokens, fused Mega MoE, prefix cache off |
| vLLM | 0.35.0, DFly with 5 draft tokens |
| Layout | data-parallel attention on 8 GPUs and expert parallelism over 8 GPUs (DP8 + EP8) for both engines |

## 2. Official throughput (C256)

Prompts of 8,192 tokens, 1,024 output tokens each with `ignore_eos`, 512 requests at concurrency 256, after 64
warmup requests and a cache flush. Prefix cache off.

| | Server starts | Output tokens/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|---|
| InferGround | 2, one pass each | **12,746.8** (12,796.9 / 12,696.6) | 1.34 / 7.84 s | 11.1 / 17.9 ms |
| vLLM 0.35.0 | 2, two passes each | 8,394.4 (8,054.0 to 8,636.8) | 1.79 / 9.90 s | 17.6 / 27.1 ms |

InferGround's output throughput is **1.52 times** vLLM's. All requests finished. One more vLLM start is left out: the
host was short of contiguous free memory, vLLM's first pass ran at 1,425 tokens/s, and the second did not finish in
the time given.

## 3. Latency, mixed load and long agent conversations

Release build, node A, two runs each (three on long agent conversations), no failed request. No other engine was measured on the mixed load or on long agent
conversations, so no ratio is given for them.

**Latency.** `perf.latency`: short chat prompts, 256 output tokens, prefix cache off. Means of the two runs.

| Concurrency | Output tokens/s | TTFT p50 | TPOT p50 |
|---:|---:|---:|---:|
| 1 | 218 | 44.5 ms | 4.27 ms |
| 16 | 2,555 | 44.5 ms | 5.81 ms |
| 64 | 7,112 | 44.9 ms | 7.77 ms |

**Mixed load.** `perf.mix`: 180 seconds per profile at concurrency 256, prefix cache off.

| Profile | Output tokens/s, mean (each run) | TTFT p50 / p90 |
|---|---:|---:|
| Greedy | **28,151** (28,224 / 28,077) | 0.046 / 0.053 s |
| Temperature 0.7 | **25,855** (25,945 / 25,766) | 0.048 / 0.056 s |
| JSON schema on 10% of requests | **27,379** (27,356 / 27,402) | 0.045 / 0.053 s |
| 5% of clients disconnect | **28,322** (28,217 / 28,428) | 0.047 / 0.054 s |
| Soak mix (long documents, tools, structured output) | **22,344** (22,370 / 22,318) | 0.052 / 0.071 s |

**Long agent conversations.** testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent sessions with 256
sessions in flight; prompts grow turn by turn and mostly repeat the previous turn. Prefix cache on, a 1,536 GiB
host-memory tier, a 900-second window, sessions of up to 1,030,902 tokens. Total tokens/s counts prompt and output
tokens, cached prompt tokens included.

| | Mean | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|---:|
| Total tokens/s | **224,535** | 211,719 | 232,441 | 229,445 |
| Output tokens/s | 1,490 | 1,417 | 1,528 | 1,525 |
| TTFT p50 / p90 | 0.78 / 127 s | 0.74 / 97 s | 0.80 / 150 s | 0.79 / 133 s |
| Output tokens/s per user, p50 | 30.6 | 29.8 | 32.2 | 29.9 |
| Time between tokens p50 / p90 | 32.7 / 132 ms | 33.5 / 142 ms | 31.1 / 128 ms | 33.4 / 125 ms |
| Prompt tokens served from the cache | 88.5% | 89.1% | 88.4% | 87.9% |
| Requests finished | | 1,850 | 1,956 | 1,954 |

- The slowest and the fastest run are 9.8% apart, so all three are given.
- The host kernel was compacting memory on about 1 CPU core during the first run, hardly at all during the second and on
  about a quarter of a core during the third. We have not measured what this costs.
- Transparent huge pages were off in the load generator during the third run and on during the first two.
- With a 1,536 GiB tier the server took about 8 minutes to start.

## 4. Correctness

| Check | Result | Verdict |
|---|---|---|
| smoke suite | 6 of 6 | PASS |
| `api` suite | 41 pass, 1 fail, 1 skipped (the 401 check: no API key was set) | **FAIL**, below |
| `correctness` suite | 14 pass, 3 fail | **FAIL**, below |
| `correctness.greedy_agreement` | p = 0.0005, the gate is 0.01 | **FAIL** |
| `correctness.sampling.reference` | p = 9e-10, the gate is 0.001 | **FAIL** |
| `correctness.logprobs` | mean abs. logprob error 0.0508 (gate 0.05), top-1 match 1.000 over 864 positions | **FAIL** |
| `api.prompt_lengths` | first token 6 / 7, top-1 match 1.000, mean abs. logprob error 0.046 (gate 0.05) | test kit: **FAIL**; accepted after review |

The reference is vLLM 0.35.0. `correctness.batch_invariance` is from a second run on the same build: the first run
lacked the setting that sends a request to a given GPU, so one of the check's three cases did not run and the test
kit counted it as failed. With the setting, all three cases are identical for 32 of 32 prompts.

**Three comparisons with vLLM do not pass.** Our output differs from vLLM's by more than the gates allow:

- Greedy chat answers first differ from vLLM's at character 41 (median); two vLLM runs at different concurrency first
  differ at character 56.
- The frequencies of the first sampled token differ on three of the four test prompts. The check that our samples follow the
  probabilities we report (`correctness.sampling.self`) passes.
- Our own output is stable: 503 of 503 greedy answers are the same in two runs, and with speculation off. vLLM's own
  agreement between two runs is 273 of 503. When the same prompt is sent in 1 to 31 copies at once, vLLM's first-token
  probabilities change with the number of copies on all 12 prompts we tried; ours did not change on any.

We compared both engines with the PyTorch reference described below, in its two variants (they differ in how the Engram
values are rounded). The number is the mean distance between the next-token distributions (total variation over the
tokens that both lists of most likely tokens hold, with all others as one; 0 is identical):

| Positions | InferGround | vLLM |
|---|---|---|
| 48 positions of the logprobs check, drawn at random | 0.074 / 0.065 | 0.069 / 0.061 |
| the 4 prompts of the sampling check | 0.12 / 0.13 | 0.10 / 0.14 |
| the 8 positions of the logprobs check where the two engines differ most | 0.27 / 0.30 | 0.20 / 0.20 |

- **At the 48 random positions we measure no difference between the engines.** InferGround minus vLLM is +0.005 (95%
  interval -0.014 to +0.025) and +0.004 (-0.015 to +0.026); InferGround is farther at 19 of the 48. The positions lie
  in the part of each answer where both engines had chosen the same tokens, so they say nothing about the text after
  that. This row uses one recorded run of each engine and its five most likely tokens.
- On the four sampling prompts the two engines are about equally far from the reference.
- On the eight positions InferGround is farther; the cause is not known. They are not an average: they were chosen
  because our values and one recorded vLLM run differed most there. Ours are the same in every run, while vLLM was
  measured again for this table, so the choice makes InferGround look somewhat farther than it is.
- The last two rows use longer lists of tokens (16 to 20) and the mean over several numbers of copies, so compare the
  engines within a row, not the rows with each other. Our values there are from build `3d52a5637`; its first-token
  sampling counts and its three results above are the same as the release build's.

**Prompt lengths.** The test kit's own verdict is FAIL: at a length of 144 tokens our first token is " no" and vLLM's is
" if". To pass, the first token has to match at all 7 lengths; the gate has not been changed. We accept this length
after a review against a third implementation: a single-GPU PyTorch reference that computes in BF16 and FP32 from the
official FP8 weights. Its first token is " no" as well, and vLLM's " if" is fourth there, 0.41 nat lower. The limits
of that evidence:

- There are no official BF16 weights to compare with; the reference converts the FP8 ones.
- The reference was written by the developers of this model's support, from the upstream implementation. We ran it
  again and got the same numbers; we did not check it line by line against the upstream code.
- The position is a close one: our " no" leads our second choice by 0.01 nat.

**Accuracy.** Release build, one run each. The gate is a difference of at most 2 standard errors from vLLM.

| Check | Result | vLLM 0.35.0 | Verdict |
|---|---|---|---|
| GSM8K, completion format, 1,319 questions | 0.5322 | 0.5504 | PASS (z = 0.9) |
| GSM8K, chat, 1,319 questions | 0.9659 | 0.9560 | PASS (z = 1.3) |
| MMMU, 512 questions with images | 0.6191 | 0.6328 | PASS (z = 0.5) |
| GPQA Diamond, 198 questions | 0.8586 | not measured | no verdict |
| MMLU-Pro, 1,400 questions | 0.8643 | not measured | no verdict |
| LongBench v2, 178 questions | 0.7022 | not measured | no verdict |

## 5. Soak

**The 6-hour soak does not pass.** It ran on node B on 2026-12-22, on build `a115a1aa3`, before the release build, with
the agent load at 256 concurrent requests, the prefix cache on and the host tier off.

| | Result | Gate |
|---|---|---|
| Requests finished / failed | 16,139 / 0 | PASS |
| Speed of a fixed load after the soak, against before | 0.993 | PASS: >= 0.95 |
| Host memory growth, all processes | 206 MiB per hour | **FAIL**: <= 64 |
| GPU memory growth, all eight GPUs | 101 MiB per hour | **FAIL**: <= 16 |

We accept the growth for this release because the sources found are bounded; it had not levelled off when the run
ended. The sources, their limits and the change made since are in the quick start's
[known limitations](../../../docs/en/quickstart-hy4f.md#5-known-limitations). The soak has not been repeated with that
change.
