# Hy4 on 8×B200: performance

This page records the measured performance of InferGround 2026.12.28 serving Hy4 on 8×B200 nodes, the best configurations and results of the other serving engines on the same nodes with the same test methods, how far the release is from the hardware limit, and what we plan to do next.

Two nodes of the same type were used: node A and node B (same hardware, driver and CUDA version). Every table says which node its numbers come from. Every comparison uses numbers from one node only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on the node. Numbers that were not measured are marked "not measured".

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.28, build `3d52a5637`. Measured on it, all on node A, 2026-12-24 and 2026-12-25: [official throughput](#21-official-throughput-c256), [mixed load](#23-mixed-load), three accuracy suites and testkit's correctness and API checks ([accuracy](#24-accuracy)), and [long agent conversations](#36-long-agent-conversations-of-the-competitors); vLLM's official throughput was measured again beside it ([comparison](#34-comparison)). Everything else on this page is from 2026.12.21 or earlier and was not measured again, as each section says. That includes [low concurrency](#22-low-concurrency-c1--c16--c64), [long-run stability](#26-long-run-stability) and the analysis of [distance to the hardware limit](#5-distance-to-the-hardware-limit) |
| Hardware | 1 node, 8× NVIDIA B200 connected by NVLink 5 (node A and node B are two such nodes) |
| Driver / CUDA | NVIDIA driver 580.159.04 (CUDA 13.0) |
| Model | `tencent/Hy4-FP8` (78 layers, hidden 6,144, 256 routed experts with top-8 plus 1 shared expert per MoE layer, MLA attention with a DSA indexer selecting 2,048 keys) |
| Weights as executed | routed experts, attention projections and the indexer in FP8 (block-scaled); shared experts, router, absorbed `kv_b` and the LM head in BF16. The DFly2 drafter shipped in the checkpoint (5 dense layers plus a hidden-state correction and a fusion projection) runs in FP8, with its `kv_b` and fusion projection in BF16 |
| KV cache | FP8 (E4M3), 576 B per token per layer, plus the indexer keys |
| Parallel layout | data-parallel attention on 8 GPUs + expert parallelism over 8 GPUs (DP8 + EP8), up to 32 running sequences per GPU |

Defaults of the release (what `inferground serve` uses when no flag is given):

| Setting | Default |
|---|---|
| Speculative decoding | DFly2 with 5 draft tokens, on (`--disable-speculative-decoding` turns it off) |
| Context limit | 900,086 tokens per request (917,110 with pooled prefill off or with speculation off; with Mega MoE on, 804,086, or 822,390 with pooled prefill off; with bf16_attention_inputs on, 808,310, and with Mega MoE on as well, 710,518) |
| Chunked prefill | 2,240 rows per GPU per step (4,096 with speculation off; 3,840 with speculation off and Mega MoE on); at most 17,920 rows per step over the node |
| Verification under prefill backlog | a GPU skips verification for one step while more than 4,096 admitted prompt tokens wait for prefill on it |
| Batch-invariant kernels | on (a request's output does not depend on what else is in the batch) |
| Prefix cache | on, GPU tier only (`[scheduler] prefix_cache = false` turns it off). The host-memory tier is off; `--kv-host-cache-size 1536G` turns it on, recommended for long conversations ([3.6](#36-long-agent-conversations-of-the-competitors)) |
| Shared expert / MoE combine overlap | on |
| Pooled prefill | on (`[scheduler] pooled_prefill = false` turns it off) |
| Mega MoE | off (`[scheduler] mega_moe = true` turns it on) |
| Fused iHC kernels (hpc-ops) | off (`[scheduler] ihc_hpc = true` turns it on; needs the `ihc` kernel group) |
| Attention input projections | FP8 (`[scheduler] bf16_attention_inputs = true` serves them in BF16, the checkpoint's precision) |

Defaults changed since 2026.12.7 are listed in [changes since 2026.12.7](#25-changes-since-2026127). Two more change in 2026.12.21: the GPU prefix cache is on by default (off in 2026.12.7 and 2026.12.14), and a host-memory tier size given with `--kv-host-cache-size` is reduced at start to the host's free memory ([long agent conversations of the competitors](#36-long-agent-conversations-of-the-competitors)).

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. Each request has an 8,192-token prompt from the ShareGPT-derived official set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256. Each run starts with 64 untimed warmup requests and a prefix-cache flush.

Prefix cache: from 2026.12.21 the official throughput is measured with the release defaults, which turn the GPU prefix cache on (the host-memory tier stays off). Before each run the cache is flushed after the warmup and the flush is checked (the warmed prompt then reports no cached tokens), so no run starts with cached pages; the official prompts share no prefixes. This is the method of 2026.12.7. The 2026.12.7 and 2026.12.14 numbers below were measured with the cache off, their default; with the cache on and flushed the same method gave 3,674.2 tok/s on 2026-12-01, against 3,680.2 off (below).

**2026.12.28 defaults.** Node A, 2026-12-24. Two server starts of the release build `3d52a5637` and two of 2026.12.21's build `8d6a9ec57`, in the order old, new, new, old, one measured run each. Both ran their defaults: pooled prefill on, Mega MoE and the fused iHC kernels off, speculation on (DFly2, 5 draft tokens), GPU prefix cache on (flushed before the run), host-memory and disk tiers off. All 512 requests completed in every run. TTFT and TPOT are the means of the runs' percentiles.

| Metric | 2026.12.21 (`8d6a9ec57`) | 2026.12.28 (`3d52a5637`) |
|---|---|---|
| Output throughput, tok/s, mean | 4,271.7 | **4,267.7** |
| Each start | 4,272.7 / 4,270.6 | 4,276.4 / 4,259.0 |
| TTFT p50 / p90, s | 1.67 / 26.47 | 1.72 / 26.43 |
| TPOT p50 / p90, ms | 35.61 / 59.08 | 35.78 / 58.95 |

Throughput is flat (-0.1%).

**2026.12.21 defaults.** Node B, 2026-12-20. The release build `8d6a9ec57` with its defaults: pooled prefill on, Mega MoE and the fused iHC kernels off, speculation on (DFly2, 5 draft tokens), GPU prefix cache on (flushed before the run), host-memory and disk tiers off. One server start, one measured run; all 512 requests completed. This number is from node B and the 2026.12.14 numbers below are from node A, so the two are not compared.

| Metric | 2026.12.21 defaults (2026-12-20, 1 run) |
|---|---|
| Output throughput, tok/s | **4,268.6** |
| TTFT p50 / p90, s | **1.46** / **26.51** |
| TPOT p50, ms | **35.13** |

**2026.12.14 defaults.** Node A, 2026-12-12. Pooled prefill and the two bitwise changes of [changes since 2026.12.7](#25-changes-since-2026127) on, Mega MoE and the fused iHC kernels off (`[scheduler] mega_moe = false`, `ihc_hpc = false`; [why](#25-changes-since-2026127)), speculation on (DFly2, 5 draft tokens), every cache tier off. Measured on the release build itself. Three server starts in the release's test runs, one measured run per start. Every number is the median of the three runs; all 1,536 requests completed with their full 1,024 tokens. Against 2026.12.7's 3,680.2 tok/s on the same node (below) it is +16.4%.

| Metric | 2026.12.14 defaults (2026-12-12, 3 starts) |
|---|---|
| Output throughput, tok/s | **4,284.6** (runs 4,275.5 / 4,290.2 / 4,284.6; mean 4,283.4) |
| TTFT p50 / p90, s | **1.95** / **26.3** |
| TPOT p50 / p90, ms | **35.5** / **59.1** |

**With Mega MoE and the fused iHC kernels on.** Node A, 2026-12-12. The 2026.12.14 release candidate, the same code as the release build with `[scheduler] mega_moe = true` and `ihc_hpc = true` as its defaults: pooled prefill, Mega MoE and the changes of [changes since 2026.12.7](#25-changes-since-2026127) on, speculation on (DFly2, 5 draft tokens), every cache tier off. Three server starts in the release's test runs, one measured run per start. Every number is the median of the three runs; all 1,536 requests completed with their full 1,024 tokens.

**Supporting measurement.** Node A, 2026-12-11. The build of the Mega MoE branch with `[scheduler] mega_moe = true`: pooled prefill, Mega MoE and the changes of [changes since 2026.12.7](#25-changes-since-2026127) on, speculation on (DFly2, 5 draft tokens), every cache tier off. Four server starts in two sessions, alternating with Mega MoE off (the measurement in 2.5), one measured run per start. Every number is the median of the four runs; all 2,048 requests completed with their full 1,024 tokens.

| Mega MoE and iHC on | Release candidate (2026-12-12, 3 starts) | Supporting measurement (2026-12-11, 4 starts) |
|---|---|---|
| Output throughput, tok/s | **5,212.5** (runs 5,208.8 / 5,212.5 / 5,226.1; mean 5,215.8) | 5,221.7 (runs 5,225.4 / 5,225.3 / 5,218.0 / 5,203.6; mean 5,218.1) |
| TTFT p50 / p90, s | **1.23** / **22.3** | 1.48 / 22.2 |
| TPOT p50 / p90, ms | **29.3** / **50.3** | 29.5 / 50.0 |

The release candidate is 0.2% below the supporting measurement, within the spread of either. Against 2026.12.7's 3,680.2 tok/s on the same node (below) it is +41.6%.

**With Mega MoE, the fused iHC kernels and BF16 attention inputs on.** Node B, 2026-12-21, one build of the 2026.12.21 code plus the switch `bf16_attention_inputs`. Three configurations of that build, six server starts each, in an order that puts every configuration in both halves of the session, one run per start. Speculation on, pooled prefill on and running in all 18 starts, GPU prefix cache on. All requests completed.

| | Release defaults | Mega MoE and iHC on | Mega MoE, iHC and BF16 attention inputs on |
|---|---|---|---|
| Output tok/s, mean of six starts | 4,271.9 | 5,208.5 | 5,045.3 (+18.1% over the defaults) |
| Range of the six starts | 4,243.3–4,280.8 | 5,200.2–5,215.9 | 5,030.6–5,059.2 |
| TTFT p50 / p90 against the defaults | | | −1.6% / −13.1% |
| TPOT p50 / p90 against the defaults | | | −13.4% / −13.9% |
| Context limit, tokens | 900,086 | 804,086 | 710,518 |

- Serving the attention inputs in BF16 costs 3.1% of the throughput with Mega MoE and iHC on, and TTFT p50 is 13.8% higher (1.52 s against 1.33 s).
- The gain needs pooled prefill. A server that starts with too little free GPU memory turns it off and logs `HY4_POOLED_PREFILL_FALLBACK` ([changes](#25-changes-since-2026127)). In that state an earlier build with the same three switched on gave 4,298.7 tok/s (node B, 2026-12-14, six server starts): next to no gain over the defaults' 4,271.9, with the shorter context limit all the same. The two builds and days differ, so this is not an exact comparison.

The rest of this section is 2026.12.7's.

Node A, 2026-12-05, the 2026.12.7 defaults (every cache tier off). Each server start ran three measured runs (`--set perf.repeats=3`). Speculation on and off each had two server starts, so each configuration has six runs: the two starts with speculation on ran back to back, and the two with it off about seven and a half hours later. Every number below is the median of its configuration's six runs. All 3,072 requests of each configuration completed with their full 1,024 tokens.

The same method on 2026-12-01, with the GPU prefix cache on (the default until 12-04) and flushed before each run, gave 3,674.2 tok/s with speculation on and 3,322.3 with it off; the prompts share no prefixes. [Distance to the hardware limit](#5-distance-to-the-hardware-limit) is based on that measurement.

| Metric | Speculation on (default) | Speculation off | On / off |
|---|---|---|---|
| Output throughput, tok/s | **3,680.2** | 3,311.5 | 1.111× |
| Median of each server start's three runs, tok/s | 3,680.1 / 3,680.2 | 3,320.8 / 3,308.3 | |
| TTFT p50 / p90, s | 2.46 / 27.20 | 1.99 / 29.68 | |
| TPOT p50 / p90, ms | 47.1 / 71.5 | 70.1 / 71.0 | |

- **DFly2 acceptance** (measured in the speculation-on C256 runs of 2026-12-01, the basis of [distance to the hardware limit](#5-distance-to-the-hardware-limit); not measured again on 12-05). Steps that verify drafts for full batches produced 4.12 tokens per request per step: about 3.1 accepted drafts plus the bonus token, out of 5 drafts.
  - Averaged over every step a request spends decoding, the figure is 3.42. It includes the steps in which a GPU skips verification while a large prefill backlog waits.
  - Acceptance depends on the text being generated. These figures are for the official prompt set.
- **TTFT with speculation on.** The p50 is 24% higher than with speculation off; the p90 is 8% lower. The cause of either difference has not been analysed.

**With the host-memory tier on.** Node B, 2026-12-22, a build of the 2026.12.21 code whose additions are switched off by default. The same method, speculation on, GPU prefix cache on. Three launches: tier off (the default), `--kv-host-cache-size auto` (512 GiB on this node) and `1536G`, the size recommended for long conversations; six server starts each, one run per start, in an order that puts every launch in both halves of the session. All 512 requests completed in every run. The prompts share no prefixes, so the tier only costs here: every page is also written to host memory.

| | Tier off | 512 GiB (`auto`) | 1536 GiB |
|---|---|---|---|
| Output tok/s, mean of six starts | 4,272.3 | 4,084.9 (−4.4%) | 3,947.5 (−7.6%) |
| Range of the six starts | 4,260.3–4,294.2 | 3,922.0–4,207.1 | 3,892.5–4,006.7 |
| TPOT p50 / p90 against tier off | | +3.7% / +2.1% | +5.3% / +4.1% |
| Server start, mean (longest) | 82 s (109 s) | 137 s (193 s) | 245 s (348 s) |

- The time goes into the steps without prompt rows: at a full batch such a step takes 57.9 ms with the tier off and 69.5 ms with 1536 GiB, on all eight GPUs alike. Steps with prompt rows take the same time.
- With 512 GiB the starts differ: three were about 2% below the tier off, three 5% to 8%. The slower ones are those that took longer to pin the memory (43 to 117 s against about 29 s). The cause has not been established.
- TTFT p50 differs by 10% between the launches' means, but from start to start it moves by 0.3 to 0.5 s in every launch, also with the tier off. No conclusion is drawn from it.
- The 2026.12.21 page gave this cost as 4.2% lower. That was measured with 512 GiB (node A), not with the 1536 GiB the page recommends.

At low concurrency, one server start with the tier and two without:

| p50, against the mean of the two starts without the tier | 512 GiB: TTFT / TPOT | 1536 GiB: TTFT / TPOT |
|---|---|---|
| 1 request | 0% / 0% | +4% / +12% |
| 16 concurrent | +2% / +1% | +26% / +26% |
| 64 concurrent | +3% / +3% | +18% / +15% |

The two starts without the tier differ from each other by at most 2% in these figures.

### 2.2 Low concurrency (C1 / C16 / C64)

Method: `perf.latency`, short chat prompts, 256 output tokens. Each level first runs one untimed round at its own concurrency, then flushes the prefix cache and pauses 1 s before the timed round. The timed round has 32 requests at C1, 256 at C16 and 512 at C64.

Node B. Speculation on and off each had two server starts, in the order off, on, on, off, with one timed round per level per start. Every number below is the mean of its configuration's two values.

| Level | Metric | Speculation on (default) | Speculation off | On / off |
|---|---|---|---|---|
| C1 | Output throughput, tok/s | **78.0** | 34.9 | 2.24× |
| | TTFT p50 / p90, ms | 44.7 / 57.5 | 44.8 / 55.1 | |
| | TPOT p50 / p90, ms | 13.0 / 15.2 | 28.1 / 31.2 | |
| C16 | Output throughput, tok/s | **881.7** | 449.8 | 1.96× |
| | TTFT p50 / p90, ms | 88.6 / 103.3 | 72.5 / 89.3 | |
| | TPOT p50 / p90, ms | 17.3 / 21.3 | 34.9 / 35.6 | |
| C64 | Output throughput, tok/s | **2,795.6** | 1,522.9 | 1.84× |
| | TTFT p50 / p90, ms | 105.4 / 117.5 | 86.6 / 102.5 | |
| | TPOT p50 / p90, ms | 20.3 / 25.6 | 41.0 / 41.4 | |

- With speculation on, TTFT p50 at C16 and C64 is about 22% higher than with it off.
- No kernel was compiled during any of these server starts. The kernel caches were compared before and after each one.

### 2.3 Mixed load

Method: `perf.mix`, five profiles (45 s warmup, 180 s window), the same as for the competitors ([mixed load of the competitors](#35-mixed-load-of-the-competitors)).

**2026.12.28.** Node A, 2026-12-25, build `3d52a5637` at its defaults except for the prefix cache, which was off. Two server starts, each running all five profiles at concurrency 256. No request failed.

| Profile | Output tok/s, mean (each start) | TTFT p50 / p90, s |
|---|---|---|
| greedy | **10,450** (10,449 / 10,451) | 0.127 / 0.142 |
| t07 | **10,111** (10,107 / 10,114) | 0.130 / 0.144 |
| schema10 | **10,325** (10,338 / 10,312) | 0.126 / 0.139 |
| disconnect5 | **10,406** (10,419 / 10,393) | 0.130 / 0.147 |
| soak mix | **8,839** (8,853 / 8,824) | 0.145 / 0.184 |

- The soak mix ran at concurrency 256 here and at 384 in the 2026.12.7 table below, so those two rows are not comparable.
- No other engine was measured on this load for this release, so no ratio is given.
- In the second start, another job read the disk for about 75 seconds, across the end of schema10 and the start of disconnect5. Both profiles are within 0.3% of the first start.

**2026.12.7.** Node A, the 2026.12.7 defaults (prefix cache off, checked with `serve --print-config` before measuring), two server starts: greedy, t07 and schema10 in the first, disconnect5 and soak mix in the second. No request failed or was cut.

| Profile | Concurrency | Output tok/s | TTFT p50 / p90, s |
|---|---|---|---|
| greedy | 256 | **10,046.1** | 0.132 / 0.148 |
| t07 | 256 | **9,780.0** | 0.134 / 0.149 |
| schema10 | 256 | **10,088.3** | 0.129 / 0.143 |
| disconnect5 | 256 | **10,159.6** | 0.134 / 0.151 |
| soak mix | 384 | **7,411.7** | 0.85 / 17.0 |

- These are not to be compared with the competitors' numbers of [mixed load of the competitors](#35-mixed-load-of-the-competitors): SGLang had not been tuned for this load, and most of those runs had the prefix cache on ([correction](#34-comparison)).

**With the prefix cache on.** Node B, `perf.mix` greedy (concurrency 256) and soak mix (concurrency 384, as in the competitors' runs), one server start per run. The prefix cache was on (`[scheduler] prefix_cache = true`) or off (the 2026.12.7 default), alternated off, on, off, on; the host-memory tier was off in both arms. No request failed or was cut. Each figure is the mean of the arm's two runs:

| Phase | Output tok/s, on / off | TTFT p50, on / off | TTFT p90, on / off |
|---|---:|---:|---:|
| greedy | 10,633 / 10,202 (+4.2%) | 0.123 s / 0.129 s | 0.135 s / 0.147 s |
| soak mix | 9,790 / 7,366 (+32.9%) | 1.88 s / 3.30 s | 13.5 s / 15.2 s |

- Throughput rose in both pairs: greedy +4.4% and +4.0%, soak mix +29.5% and +36.3%. Greedy TTFT p50 and p90 were lower with the cache on in both pairs.
- The soak mix's TTFT varied more between the two runs of an arm than between the arms (p50 1.96 and 1.80 s on, 4.52 and 2.09 s off; p90 16.6 and 10.5 s on, 11.0 and 19.4 s off), so these runs do not show what the cache does to it.
- Each phase sends the same 400 requests in a loop, so identical prompts recur many times within a phase. The gains are most likely prefix hits on these repeats; the server's hit counters (`hy4_prefix_*_total` on `/metrics`) were not recorded in these runs. The phases run one after another on the same server without a flush, so the soak mix could also hit prefixes left by the greedy phase.
- What the cache costs when nothing hits was not measured for Hy4 in this release. Cached pages occupy only KV pages that no running request uses, and are evicted first when the pool runs short.

### 2.4 Accuracy

Every engine ran the same requests. GSM8K (chat and completion) uses greedy decoding with reasoning off and 512 output tokens; MMMU (512 questions with images) uses greedy decoding. GPQA Diamond, MMLU-Pro and LongBench v2 use the checkpoint's recommended sampling (temperature 0.9, top_p 1.0) with thinking on and up to 16,384 output tokens, one run each. The judgement compares our accuracy with SGLang's on the same items; |z| ≤ 2 passes. vLLM's numbers were recorded with its own speculative decoding on (DFly, 5 tokens).

**2026.12.28.** Build `3d52a5637`, node A, 2026-12-25, one run each. From this release testkit grades GSM8K by the first `####` answer line, and by the last number only if there is none, which raises the scores of both InferGround and SGLang in the completion format; SGLang's recorded answers were graded again in the same way. The GSM8K scores of the older tables below use the old rule and are not comparable.

| Suite | Items | InferGround | SGLang | z vs SGLang |
|---|---|---|---|---|
| GSM8K (completion) | 1,319 | 0.634 | 0.644 | 0.53 |
| GPQA Diamond | 198 | 0.712 | 0.662 | 1.09 |
| MMMU | 512 | 0.650 | 0.662 | 0.40 |

testkit's API checks all passed (42). Of its 17 correctness checks 16 passed; the sampling reference check (`correctness.sampling.reference`) fails, as in every release since 2026.12.7 and by the same amount as in 2026.12.21. The cause is in the next paragraph.

**2026.12.21.** On the release build `8d6a9ec57` with its defaults (node B, 2026-12-20), testkit's API checks all passed. Of its correctness checks, the sampling reference check (`correctness.sampling.reference`) fails, as it does for 2026.12.14 and 2026.12.7, and by exactly the same amount (the excess over its threshold is bit-identical). The cause: when it loads the weights, InferGround converts the BF16 weights of q_a, kv_a and q_b, and every linear of layer 0, to FP8 ([comparison](#34-comparison)); both competitors load them in BF16. The accuracy suites below were not run again for this release.

**2026.12.14 defaults.** All suites ran on the release build itself with its default settings and the prefix cache on (testkit's launch for the accuracy suites), speculation on, one run each.

| Suite | Items | InferGround | SGLang | vLLM | z vs SGLang |
|---|---|---|---|---|---|
| GSM8K (completion) | 1,319 | 0.566 | 0.569 | 0.589 | 0.16 |
| GPQA Diamond | 198 | 0.636 | 0.662 | 0.646 | 0.53 |
| MMLU-Pro (1,400-item subset) | 1,400 | 0.814 | 0.809 | 0.824 | 0.39 |
| LongBench v2 | 178 | 0.713 | 0.685 | 0.702 | 0.58 |
| MMMU | 512 | 0.650 | 0.662 | 0.633 | 0.40 |

- With the same launch, testkit's batch invariance check (`correctness.batch_invariance`) and its check that speculation leaves greedy outputs unchanged (`correctness.spec_decode_equiv`) passed on the release build.
- With the defaults, testkit's sampling reference check still fails, as it does for 2026.12.7: on two of the four prompts the first-token distribution differs from SGLang's by up to 0.018 more than vLLM's and SGLang's distributions differ from each other (KL 0.037, 0.030, 0.012, 0.034).

**2026.12.7.** All suites ran on the 2026.12.7 release build with its default settings.

| Suite | Items | InferGround | SGLang | vLLM | z vs SGLang |
|---|---|---|---|---|---|
| GSM8K (chat), speculation on | 1,319 | 0.948 | 0.950 | 0.955 | 0.18 |
| GSM8K (chat), speculation off | 1,319 | 0.948 | 0.950 | 0.955 | 0.18 |
| GSM8K (completion), speculation off | 1,319 | 0.566 | 0.569 | 0.589 | 0.16 |
| GPQA Diamond, speculation on | 198 | 0.657 | 0.662 | 0.646 | 0.11 |
| GPQA Diamond, speculation off | 198 | 0.646 | 0.662 | 0.646 | 0.32 |
| MMLU-Pro (1,400-item subset), speculation on | 1,400 | 0.821 | 0.809 | 0.824 | 0.83 |
| MMLU-Pro (1,400-item subset), speculation off | 1,400 | 0.819 | 0.809 | 0.824 | 0.73 |
| LongBench v2, speculation on | 178 | 0.725 | 0.685 | 0.702 | 0.81 |
| LongBench v2, speculation off | 178 | 0.674 | 0.685 | 0.702 | 0.23 |

- Speculative decoding is lossless. A separate check sent 108 requests with greedy decoding (one at a time, concurrently, and with a prefill load) to the release build with speculation off and with 1 to 5 draft tokens. Every request's output was identical, token by token, in all six configurations. A second run raised the prefill backlog above the 4,096-token threshold, and counters confirmed that the path which skips verification ran; its outputs were identical as well.
- The sampled suites (GPQA Diamond, MMLU-Pro, LongBench v2) differ between the speculation-on and speculation-off rows because each row is one sampled run; both rows pass against SGLang.

### 2.5 Changes since 2026.12.7

**2026.12.21 to 2026.12.28.**
- **New switch `[scheduler] bf16_attention_inputs`, off by default.** It serves the attention input projections (q_a, kv_a and q_b on every layer, and every linear of layer 0) in BF16, as the checkpoint ships them, instead of FP8. It is meant for use with Mega MoE and the fused iHC kernels, whose loss on GSM8K (completion) it largely removes. All three stay off by default. With all three on:
  - **Speed:** +18.1% official throughput over the defaults, on a node where pooled prefill ran; without pooled prefill next to nothing of it is left ([official throughput](#21-official-throughput-c256)).
  - **Accuracy:** GSM8K (completion, 1,319 questions) scores 0.625, the release defaults 0.634, Mega MoE and iHC without the switch 0.590 (the 2026.12.14 release candidate). Against the references it is within the limit for SGLang (0.644, z 1.01) and outside it for vLLM (0.668, z 2.32; the limit is 2). These scores use testkit's present reading of the final answer; the 0.566 in [accuracy](#24-accuracy) was scored the older way, so the two are not comparable. On 7,470 other GSM8K questions in the chat format it scores 0.948, as the defaults do (0.948). GPQA Diamond, MMLU-Pro (1,400-item subset), LongBench v2 and MMMU are within |z| ≤ 0.66 of SGLang. Batch invariance and lossless speculation passed. testkit's sampling reference check (`correctness.sampling.reference`) fails, as it does with the defaults: the first-token distribution differs from SGLang's by up to 0.006 more than vLLM's and SGLang's distributions differ from each other, against 0.018 with the defaults.
  - **Memory:** the context limit falls from 900,086 to 710,518 tokens, and little GPU memory is left over (about 146 MB per GPU at start on a node with all NVLinks on; the defaults leave 398 MB). On a node where less memory is free, pooled prefill turns itself off at start and logs `HY4_POOLED_PREFILL_FALLBACK`. This happened on node A on 2026-12-23, with one NVLink per GPU switched off: 216 MiB less was free per GPU. The defaults kept pooled prefill on there. The server still serves, with the context limit of 710,518 but without the gain in throughput; a smaller `[scheduler] resident_tokens` leaves more room. By calculation Mega MoE and iHC alone would fall back there too (139 MB per GPU left over with all links on); this was not run.
  - **Long conversations:** no conclusion. One run each of the [long-conversation replay](#36-long-agent-conversations-of-the-competitors) on node A, 2026-12-23. With the three on, total throughput was 5% lower, output throughput 2% higher, TTFT p90 15% higher and inter-token latency p90 16% lower than with the defaults. The run with the three on had fallen back as above, which makes the pair invalid by the rules set before it; the fallback does not explain the lower total, since the run with the defaults used no pooled step in its measured window. A single run on this load is uncertain by about 7% in total throughput and 25% in p90 latency.
- **The cost of the 1536 GiB host-memory tier is corrected.** It was given as 4.2% of the official throughput, measured with 512 GiB; measured with 1536 GiB it is 7.6%, with higher latency at low concurrency as well ([official throughput](#21-official-throughput-c256)). The tier stays off by default and stays recommended for long multi-turn conversations.

**2026.12.14 to 2026.12.21.** Defaults, memory sizing and fixes; no kernel path changed.
- **GPU prefix cache on by default** (`[scheduler] prefix_cache = true`; `prefix_cache = false` in a `--config` file turns it off). 2026.12.21's official throughput above is measured with it on, flushed before the run. On repeated prompts it raised mixed-load throughput by 4.2% (greedy) and 32.9% (soak mix) ([mixed load](#23-mixed-load)). The host-memory and disk tiers stay off by default.
- **Host-memory tier for long conversations.** `--kv-host-cache-size 1536G` is recommended for long multi-turn conversations: on the long-conversation replay it gives 39.8% more total throughput than the release defaults, at the costs listed in [long agent conversations](#36-long-agent-conversations-of-the-competitors). A size given with `--kv-host-cache-size` is now fitted to the host's free memory at start (less 64 GiB for the server and 64 GiB spare; the tier stays off if less than 8 GiB would be left); before, it was pinned as given.
- **Context limit with Mega MoE on: 804,086 tokens** instead of 805,366. The default KV pool now also counts the start-up memory measured with Mega MoE on, 1,280 tokens per GPU beyond its cut. The default (900,086) and the other modes are unchanged.
- **Fixes.** A request with about 845,000 tokens of context or more, decoding beside many short requests, no longer takes a GPU worker down: the staging buffer that uploads the step's page tables is now sized for that case. `/metrics` lists the cache-tier samples of all eight GPUs together; before, a scraper reading the text format kept only the first and last GPU's. Stopping the server no longer reports a group failure when a GPU worker still busy at the drain deadline is stopped. The server raises its open-file soft limit at start-up. Structured output with speculative decoding no longer gets a wrong token mask on some steps after a draft rollback (in the 2026.12.21 release tests, 28 of 150 `json_object` requests got one on some steps; none failed).

**2026.12.7 to 2026.12.14.** Apart from the 2026.12.21 and 2026.12.14 rows of official throughput and accuracy, the tables above are 2026.12.7's. The changes below were measured on node A with one build, its switches off (the 2026.12.7 configuration, bitwise identical to it) and on, alternating server starts: off, on, on, off in one session and on, off, off, on in another, one official run per start. Speculation was on, with every cache tier off.

| Change | Default | Official tok/s: off / on (4 starts each) | Greedy outputs |
|---|---|---|---|
| Sparse MLA decode in one launch per layer on a static tile scheduler (`[scheduler] static_sparse_decode`), and one activation quantization shared by the attention gate and the QKV-A projection (`[scheduler] share_qkv_gate_quant`) | on | 3,659.4 / 3,740.4, +2.2% | bitwise identical to this release on 8 GPUs, steps of 2,240 and 4,096 rows, 21 rounds each |
| hpc-ops' fused iHC kernels (`[scheduler] ihc_hpc`), measured together with the two above | off | 3,660.5 / 3,925.8, +7.25% | differ from this release at rounding level (another summation order); accuracy below |
| Pooled prefill, row A of the [attainable bound](#53-attainable-bound) (`[scheduler] pooled_prefill`): the GPUs compute slices of each other's prompts in one step, so a prompt-carrying step loads all eight GPUs evenly. Measured against the same build with it off, the three changes above on in both | on | 3,942.8 / 4,475.1, +13.50% | bitwise identical to pooled prefill off |
| Mega MoE (`[scheduler] mega_moe`): DeepGEMM's fused MoE kernel runs each routed layer's dispatch, both expert GEMMs, the SwiGLU and the combine in one launch over a buffer the eight GPUs map into each other; the shared expert runs before it, outside the kernel. Measured against the same build with it off, the four changes above on in both | off | 4,485.7 / 5,218.1, +16.33% | not bitwise identical to Mega MoE off: the kernel quantizes activations to FP8 per 32 columns; checks below |

- **iHC alone** is about +4.9% (1.0725 / 1.0221), by difference of the two measurements; it was not measured alone. On one GPU the fused kernels take 8.6 µs less per prompt row at 2,240 rows per step, and 2.34 ms less per full verify step.
- **With all three on**, against all three off: TTFT p50 0.88× and TPOT p50 0.93× at C256. At low concurrency (node A, the same alternation, perf.latency): output throughput 78.9 / 78.6 tok/s at C1 (−0.4%, within the off arm's own spread of 1.1%), 890.9 / 901.8 at C16 (+1.2%), 2,810.9 / 2,907.9 at C64 (+3.1%); TPOT p50 1.00×, 0.98× and 0.97×.
- **Checks with all three on.** Batch invariance (testkit `correctness.batch_invariance`): 32/32 outputs bitwise identical in both comparisons, in two runs. Lossless speculation: 108 greedy requests gave the same tokens with 1 to 5 draft tokens as with speculation off, and the path that skips verification under a prefill backlog ran. Accuracy against SGLang's reference, the method of [accuracy](#24-accuracy), speculation on:

| Suite | Items | InferGround, all three on | SGLang | z vs SGLang |
|---|---|---|---|---|
| GSM8K (chat) | 1,319 | 0.955 | 0.950 | 0.55 |
| GPQA Diamond | 198 | 0.646 | 0.662 | 0.32 |
| MMLU-Pro (1,400-item subset) | 1,400 | 0.818 | 0.809 | 0.63 |
| LongBench v2 | 178 | 0.702 | 0.685 | 0.35 |

- **Pooled prefill.** +13.63% in the first session and +13.38% in the second; TTFT p50 0.64× and TPOT p50 0.76× at C256. The calibrated replay predicted +15.0%. Each layer's KV allocation keeps its size and lends its last 16,384 slots to the slices from other GPUs, and the exchange takes 640 tokens' worth more, so the KV pool per GPU is 17,024 tokens smaller: a request holds up to 900,086 tokens instead of 917,110 (−1.9%), and `serve --print-config`, `/v1/models`, `/tokenize` and `/get_model_info` report 900,086. With speculative decoding off the pool is larger and the limit stays 917,110. The exchange's communicator takes about 0.62 GB per GPU; a start without that room on some GPU serves with pooled steps off on the same pool and logs `HY4_POOLED_PREFILL_FALLBACK`.
- **Low concurrency with pooled prefill** (node A, the same alternation, perf.latency): output throughput 1.008× and TPOT p50 0.992× at C16, 1.003× and 1.000× at C64. At C1 most requests run on one GPU, and in 2 of the 8 starts (both with pooled prefill off) its decode steps took 33–34 ms instead of about 29 ms; over the other starts, C1 output throughput was 0.987× and TPOT p50 1.013×.
- **Checks with pooled prefill on.** Greedy outputs bitwise identical to pooled prefill off on 59 requests over 8 GPUs; lossless speculation: 108 greedy requests gave the same tokens with 1 to 5 draft tokens as with speculation off; testkit `correctness.batch_invariance` passed.
- **Mega MoE.** +16.55% in the first session and +16.11% in the second; TTFT p50 0.99×, TTFT p90 0.91× and TPOT p50 0.89× at C256. The kernel's buffer (3,840 tokens per GPU) and the routed experts' weight scales at 32-column granularity take 4.5 GB per GPU, 94,720 tokens of the KV pool (96,000 since 2026.12.21, which also counts 1,280 tokens of start-up memory measured with it on), so a request holds up to 804,086 tokens, 10.7% less than with `mega_moe = false` (900,086); 805,366 in 2026.12.14. One kernel call takes a step's rows on a GPU, at most 3,840: with speculation off the default chunk is 3,840 rows instead of 4,096 while Mega MoE is on, and a launch with `batch_invariant = false` or a named `chunk_rows` above 3,840 runs without it. Low concurrency and the long-conversation load were not measured with it.
- **Checks with Mega MoE on.** Lossless speculation: 108 greedy requests gave the same tokens with 1 to 5 draft tokens as with speculation off, and the path that skips verification under a prefill backlog ran. Batch invariance (testkit `correctness.batch_invariance`): 32/32 outputs bitwise identical in both comparisons, in two runs; testkit's suite verdict was ERROR in both because its client used more than one CPU core (its HOST_BOUND guard, client CPU 126–127%), as in the release candidate's runs. GSM8K (chat, 1,319 items): 0.948 against SGLang's 0.950, z 0.27.

**Why Mega MoE and the fused iHC kernels are off by default.** With them on, first-token sampling distributions differ from SGLang's more than in 2026.12.7 on two of the four prompts of testkit's sampling reference check (`correctness.sampling.reference`), and GSM8K in the completion format scores 0.516 against SGLang's 0.569 (z 2.70, outside |z| ≤ 2); GSM8K in the chat format is not affected (0.948 against 0.950). With them off, sampling is identical to 2026.12.7's and GSM8K (completion) scores 0.566.

Both can be turned on (`[scheduler] mega_moe = true`, `ihc_hpc = true`): official throughput rises from 4,284.6 to 5,212.5 tok/s (+21.7%, [official throughput](#21-official-throughput-c256)), the context limit falls from 900,086 to 804,086 tokens (805,366 in 2026.12.14), and GSM8K (completion) falls to 0.516 as above.

Each key set to `false` turns its path off; `ihc_hpc` and `mega_moe` are off by default and turn on with `true`. `ihc_hpc` needs the `ihc` kernel group, which `./build.sh` fetches as a release asset; a server with `ihc_hpc` on refuses to start without it.

**A throughput-leaning setting: `[scheduler] speculative_backlog_tokens = 8192`.** The key (default 4,096) is the number of queued prompt tokens on a GPU above which the requests that are decoding there verify no drafts in a step, which leaves the step's rows to the prompts. A larger value verifies drafts more often, so tokens come out sooner and prompts finish later. The default stays 4,096; set 8,192 when throughput matters more than time to first token. Measured on node B with one build (the three switches above on), 4,096 against 8,192, in the same alternation (two sessions, four starts each):

| C256 | 4,096 (default) | 8,192 |
|---|---|---|
| Official tok/s (mean of 4 starts) | 3,913.6 | 4,007.5 (+2.40%) |
| TPOT p50 | | 0.96× (−4.3%) |
| TTFT p50 | 2.36 s | 2.77 s (+17.7%) |
| TTFT p90 | 24.9 s | 24.9 s (unchanged) |

- The TTFT cost falls on requests that arrive while others are decoding. Of the 512 requests, the 256 sent at once at the start keep their TTFT (p50 about 16 s with either value). The 256 sent later as earlier ones finish wait longer: p50 +0.13 s and p90 +0.45 s.
- At C1 / C16 / C64 no GPU reaches 4,096 queued prompt tokens, so both values run the same steps. Every gap is within the spread of the default's own four starts: output throughput 0.985× / 0.999× / 0.996× and TPOT p50 1.01× / 1.00× / 1.00× (median of the paired starts).

### 2.6 Long-run stability

The 6-hour soak was not run on the 2026.12.28 build. On a build of the 2026.12.21 release candidate it passed. The probe throughput after the soak over before it is 0.974 (5,433.3 / 5,576.4 tok/s; the gate is 0.95). 10,863 requests in 6 h, 0 failed; server RSS slope 18.3 MiB/h (87.5 MiB in total), GPU memory growth 0, no fatal log line, 8 workers throughout. Hourly throughput fell from 547 to 339 tok/s as the load's prompts grew (mean prompt 57K to 93K tokens, share of prompt tokens read from the cache 0.23 to 0.07). 2026.12.14 on the same test: 492 to 275 tok/s, RSS 27.7 MiB/h.

## 3. Competitors

### 3.1 Which engines support Hy4

| Engine | Supports Hy4 | Evidence |
|---|---|---|
| vLLM | yes | official recipe on the `tencent/Hy4-FP8` model card |
| SGLang | yes (pull request #51672) | Hy4 cookbook page in the pull request. The release SGLang 1.0.0 (published 2026-12-01, tag `v1.0.0`) supports the text-only Hy4 preview and Hy4 flash checkpoints (`HYV4ForCausalLM`), not this checkpoint: loading `tencent/Hy4-FP8` stops at its configuration ("model type `hy_v4_vl` … Transformers does not recognize this architecture"), so 1.0.0 was not run and the pull request remains SGLang's reference |
| TensorRT-LLM | no | the supported-models list of TensorRT-LLM 1.3.0rc27 has Hunyuan-A13B and Hunyuan Dense only: https://nvidia.github.io/TensorRT-LLM/1.3.0rc27/models/supported-models.html |
| DeepInfer | no | deepseek-ai/DeepInfer (https://github.com/deepseek-ai/DeepInfer) at commit `774ce244`, the version InferGround builds on: its model registry (`deepinfer/model_executor/models/__init__.py`) lists one architecture, `DeepseekV41ForCausalLM`; Hy4's checkpoint declares `HYV4VLForConditionalGeneration` |

### 3.2 vLLM

- Version: vllm-project/vllm `5790aa81` (the commit of the official `vllm/vllm-openai:hy4` image), kernels from the precompiled wheel of its merge base, torch 2.14.0 + CUDA 13.2, FlashInfer 0.7.4.
- Layout: data-parallel attention on 8 GPUs + expert parallelism over 8, with the FP8 KV cache. Speculation (DFly) was measured off and on, with 3 and 5 draft tokens. At C1 / C16 / C64, DFly with 5 draft tokens was also measured in the official recipe's own layout, tensor parallelism over 8 GPUs (TP8; vLLM's DFly runs Hy4 only with data, pipeline and context parallel sizes of 1).
- Configurations measured at C256 (node A; each value is one server start):

| Configuration | C256, tok/s |
|---|---|
| **No speculation** | **2,593.9 / 2,613.0 / 2,620.7 (median 2,613.0, mean 2,609.2)** |
| DFly, 5 draft tokens | 1,959.9 / 1,977.3 / 1,968.3 (median 1,968.3, mean 1,968.5) ¹ |
| DFly, 3 draft tokens | 1,995.1 / 1,976.8 / 1,952.2 (median 1,976.8, mean 1,974.7) |
| No speculation, TP8 (the official recipe's layout, BF16 KV cache) | not measured |

¹ testkit's own reference run of 2026-11-28 measured this configuration at 1,957.0 tok/s.

- Configurations measured at C1 / C16 / C64 (node B; tok/s, one value per server start):

| Configuration | C1 | C16 | C64 |
|---|---|---|---|
| No speculation | 39.0 / 39.1 | 406.8 / 407.4 | **1,396.0 / 1,439.2** |
| DFly, 5 draft tokens | 74.8 / 74.8 | 451.3 / 457.8 | 819.6 / 849.0 |
| DFly, 3 draft tokens | 70.4 / 70.4 | 445.4 / 445.7 | 844.8 / 834.3 |
| DFly, 5 draft tokens, TP8 (the official recipe's layout) | **117.7 / 119.7** | **579.0 / 575.9** | 1,113.3 / 1,114.8 |

- Best configuration (the bold readings): at C256 and C64, no speculation (DP8 + EP8); at C1 and C16, DFly with 5 draft tokens in TP8. In DP8 + EP8 alone, DFly with 5 draft tokens is best at C1 and C16. The TP8 starts compiled no Triton kernel inside a timed window (the first compiled 3 at start-up, the second none). The launch command without speculation:

```
VLLM_USE_RUST_FRONTEND=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENGINE_READY_TIMEOUT_S=1500 HF_HUB_OFFLINE=1 \
vllm serve tencent/Hy4-FP8 --dtype bfloat16 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enable-auto-tool-choice --reasoning-parser hy_v4 --tool-call-parser hy_v4 \
  --attention-backend FLASHMLA_SPARSE --served-model-name hy4 \
  --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel \
  --kv-cache-dtype fp8_ds_mla --safetensors-load-strategy prefetch \
  --max-model-len 131072 --max-num-seqs 64 --max-num-batched-tokens 8192
```

  DFly adds `--speculative-config '{"num_speculative_tokens":5,"method":"dfly"}'` (5 draft tokens; 3 for DFly 3). The TP8 runs (the official recipe's arguments; BF16 KV cache and batch limits by default):

```
VLLM_USE_RUST_FRONTEND=1 VLLM_SERVER_DEV_MODE=1 \
vllm serve tencent/Hy4-FP8 --dtype bfloat16 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enable-auto-tool-choice --reasoning-parser hy_v4 --tool-call-parser hy_v4 \
  --attention-backend FLASHMLA_SPARSE --served-model-name hy4 \
  --tensor-parallel-size 8 --speculative-config '{"num_speculative_tokens":5,"method":"dfly"}' \
  --safetensors-load-strategy prefetch --max-model-len 131072
```
- Why these settings:
  - The official recipe's arguments on the DP8 + EP8 layout. `fp8_ds_mla` is the only FP8 KV format that vLLM's DFly accepts; `--kv-cache-dtype fp8` stops at start-up (DFly accepts `auto`, `bfloat16` and `fp8_ds_mla`).
  - `--max-num-seqs 64 --max-num-batched-tokens 8192` per data-parallel rank are the batch limits of the C256 runs.
- Environment and what was done to run it. None of these changes the inference path:
  - `VLLM_USE_RUST_FRONTEND=1` is part of the official recipe. `VLLM_SERVER_DEV_MODE=1` only exposes the prefix-cache reset endpoint the test method calls. `VLLM_ENGINE_READY_TIMEOUT_S=1500` lets the frontend wait longer for the engine to start. `HF_HUB_OFFLINE=1` (set in the runs from 2026-12-01 on) stops the engine from contacting the model hub. `--safetensors-load-strategy prefetch` reads the checkpoint into the page cache before loading.
  - CUDA 13.2 (the toolkit of the official image) on `PATH` and in `CUDA_HOME`, and FlashInfer's 0.7.4 kernel wheels installed as the image installs them; without them FlashInfer turns off kernels it compiles at start-up.
  - On node B the CUDA toolkit was copied from node A and its library directory put on `LD_LIBRARY_PATH`, and the Python development headers that Triton's runtime compile needs were put on `CPATH`.
  - The C1 / C16 / C64 runs used a private copy of the engine's Triton cache (node A's cache plus the kernels earlier node-B runs compiled), so a kernel compiled inside a timed window can be seen; such a level is not reported.

### 3.3 SGLang

- Version: sgl-project/sglang pull request #51672 at `74c6c8ee`, built from source. SGLang 1.0.0 cannot load this checkpoint ([which engines support Hy4](#31-which-engines-support-hy4)). Competitor versions released after 2026-12-02 00:00 UTC were not tested.
- Layout: data-parallel attention on 8 GPUs + expert parallelism over 8, with the FP8 KV cache.
- **Speculation does not start in this layout.** SGLang's speculative decoding for Hy4 (DFly2) refuses DP attention at start-up: `HYV4 DFly serves BF16 or compressed-tensors FP8/MXFP4 checkpoints with TP only, breakable or eager prefill, a BF16 KV cache and a draft that inherits the target's KV dtype and quantization. Unsupported: attention DP size=8.`
- Configurations measured at C256 (node A; each value is one server start):

| Configuration | C256, tok/s |
|---|---|
| No speculation | 1,990.5 |
| **The same with the `flashinfer_trtllm` MoE runner** | **2,232.1 / 2,231.1 / 2,221.6 (median 2,231.1, mean 2,228.3)** ² |
| The same with chunked prefill at 8,192 tokens per rank | 2,164.1 |
| The same with the DeepEP all-to-all backend | start-up did not complete |
| DFly2 speculation | refused at start-up (above) |
| The SGLang cookbook's High-Throughput recipe (TP8, no speculation, BF16 KV cache) | not measured |

² testkit's own reference run of 2026-11-28 measured this configuration at 2,235.2 tok/s.

- C1 / C16 / C64 (node B; tok/s, one value per server start), the best configuration measured, and the cookbook recipes for the levels they are for:

| Configuration | C1 | C16 | C64 |
|---|---|---|---|
| **`flashinfer_trtllm` MoE runner, no speculation** | **32.9 ³ / 32.8** | **543.4 / 539.0** | **1,679.4 / 1,677.9** |
| The SGLang cookbook's Low-Latency recipe (TP8, DFly2, BF16 KV cache) | not measured | not measured | — |
| The SGLang cookbook's High-Throughput recipe (TP8, no speculation) | — | — | not measured |

³ In both starts the first 5 of its 32 timed C1 requests waited 11.2–11.6 s for their first token: the first request that each of five of its eight attention data-parallel ranks served (the C1 warmup request reaches only one rank). In the first start those ranks also compiled two small CUDA kernels (a sampling argmax and a position clamp) in that window; in the second the kernels came from the cache and the wait was the same. The other requests had a TTFT of 0.17–0.26 s and a TPOT of about 23 ms. The C16 and C64 windows had no such wait. Without those 5 requests (the other 27 of each start), the two starts give 42.3 / 42.3 tok/s, a TTFT p50 of 190 / 182 ms and a TTFT p90 of 237 / 242 ms. The [comparison](#34-comparison) uses these warm values.

- Launch command of the best configuration:

```
SGLANG_FLASHINFER_WORKSPACE_SIZE=536870912 \
sglang serve --model-path tencent/Hy4-FP8 --served-model-name hy4 \
  --reasoning-parser auto --tool-call-parser auto \
  --tp 8 --attn-dp-size 8 --ep-size 8 --kv-cache-dtype fp8_e4m3 \
  --weight-loader-prefetch-checkpoints \
  --flashinfer-autotune-skip-ops trtllm_batch_decode_mla \
  --cuda-graph-max-bs-decode 64 --mem-fraction-static 0.85 \
  --moe-runner-backend flashinfer_trtllm
```

  (`--tp 8 --attn-dp-size 8` is how SGLang writes DP attention over 8 GPUs.)
- Why these settings:
  - The cookbook's High-Throughput recipe moved to DP attention + EP 8, with the FP8 KV cache.
  - The `flashinfer_trtllm` MoE runner gave the best C256 (2,232 against 1,991 without it). A larger chunked-prefill size matching vLLM's 8,192 tokens per rank lost 3.0% and had a worse TTFT. The DeepEP all-to-all backend did not finish starting.
  - `--flashinfer-autotune-skip-ops trtllm_batch_decode_mla` works around an autotuning workspace failure under DP attention.
- Environment and what was done to run it. None of these changes the inference path:
  - `SGLANG_FLASHINFER_WORKSPACE_SIZE=536870912` (FlashInfer's workspace size) was set in the C256 runs, not in the C1 / C16 / C64 runs. `--weight-loader-prefetch-checkpoints` reads the checkpoint into the page cache before loading.
  - CUDA 13.0 (the toolkit of SGLang's image) on `PATH` and in `CUDA_HOME`; on node B copied from node A, with its library directory on `LD_LIBRARY_PATH`.
  - The C1 / C16 / C64 runs used a private copy of the engine's Triton cache, as vLLM's did.
- **On node B.** SGLang tuned its FlashInfer kernels on that node at its first start; the tuning results are cached for later starts.
  - Its radix cache ran on the Python implementation, because the Rust toolchain that SGLang builds its native one with is not installed there.
  - Its node-B C16 and C64 throughput (543.4 and 1,679.4 tok/s) is 3.1% and 0.6% above its earlier node-A measurement under the same method (527.1 and 1,669.5). This is shown only as a check of the run; no comparison is made across nodes.

### 3.4 Comparison

Ratios are InferGround over the competitor for throughput, and the competitor over InferGround for TTFT and TPOT, so above 1× means InferGround is better. InferGround and SGLang run data-parallel attention on 8 GPUs + expert parallelism over 8 (DP8 + EP8), and so does vLLM except at C1 and C16, where its best measured configuration is its official recipe's TP8 layout with DFly 5; InferGround stays on DP8 + EP8. Each competitor is in its best measured configuration for that level ([vLLM](#32-vllm), [SGLang](#33-sglang)), where every configuration and reading is listed.

Precision of the attention input projections: the checkpoint ships them in BF16. InferGround casts q_a, kv_a and q_b on every layer, and every linear of layer 0, to FP8 when it loads the weights and serves them in FP8, while vLLM and SGLang serve q_a, kv_a and q_b at the checkpoint's BF16. Part of InferGround's throughput lead below may come from this. With Mega MoE and the fused iHC kernels on, serving them in BF16 costs 3.1% of the official throughput (5,045.3 against 5,208.5 tok/s, node B, 2026-12-21, six server starts each, pooled prefill running in all of them) and raises TTFT p50 by 13.8%. An earlier measurement (2026-12-14) gave 17.4%, but that build lacked the GPU memory for pooled prefill and ran without it. The release defaults (Mega MoE and the fused iHC kernels off) were not measured with them in BF16.

**Official throughput, C256, 2026.12.28 (node A, 2026-12-24).** InferGround: two server starts with one run each. vLLM: the no-speculation configuration of [vLLM](#32-vllm), its best at C256, measured again with two server starts and two runs each. All requests completed. SGLang was not measured again.

| Metric | InferGround 2026.12.28 | vLLM | vs vLLM |
|---|---|---|---|
| Output throughput, tok/s, mean | **4,267.7** (4,276.4 / 4,259.0) | 2,621.7 (2,631.0 / 2,633.8 / 2,615.7 / 2,606.2) | 1.63× |
| TTFT p50 / p90, s | **1.72** / **26.43** | 7.28 / 46.10 | 4.2× / 1.74× |
| TPOT p50 / p90, ms | **35.78** / **58.95** | 90.43 / 90.73 | 2.53× / 1.54× |

**Official throughput, C256, 2026.12.14 (node A).**
- InferGround with the 2026.12.14 defaults (Mega MoE and the fused iHC kernels off), node A, 2026-12-12, three server starts with one run each ([official throughput](#21-official-throughput-c256)): 4,275.5 / 4,290.2 / 4,284.6 tok/s, median 4,284.6, mean 4,283.4. With Mega MoE and the fused iHC kernels on, the 2026.12.14 release candidate (the same code with both keys on; pooled prefill on, speculation on, every cache tier off), node A, 2026-12-12, three server starts with one run each ([official throughput](#21-official-throughput-c256)): 5,208.8 / 5,212.5 / 5,226.1 tok/s, median 5,212.5, mean 5,215.8. The 2026.12.7 defaults gave a median of 3,680.2 over six runs on 2026-12-05, 1.41× vLLM and 1.65× SGLang.
- vLLM: no speculation; three server starts: 2,593.9 / 2,613.0 / 2,620.7 tok/s, median 2,613.0, mean 2,609.2.
- SGLang: no speculation; three server starts: 2,232.1 / 2,231.1 / 2,221.6 tok/s, median 2,231.1, mean 2,228.3.
- Every number in the table is the median over that engine's runs. Every run completed all 512 requests with their full 1,024 tokens.

| Metric | InferGround | vLLM | SGLang | vs vLLM | vs SGLang | InferGround, Mega MoE and iHC on | vs vLLM | vs SGLang |
|---|---|---|---|---|---|---|---|---|
| Output throughput, tok/s | **4,284.6** | 2,613.0 | 2,231.1 | 1.64× | 1.92× | 5,212.5 | 1.99× | 2.34× |
| TTFT p50, s | **1.95** | 6.81 | 36.2 | 3.50× | 18.6× | 1.23 | 5.53× | 29.4× |
| TTFT p90, s | **26.3** | 45.6 | 62.3 | 1.74× | 2.37× | 22.3 | 2.05× | 2.80× |
| TPOT p50, ms | **35.5** | 90.9 | 79.9 | 2.56× | 2.25× | 29.3 | 3.10× | 2.73× |
| TPOT p90, ms | **59.1** | 91.2 | 106.6 | 1.54× | 1.80× | 50.3 | 1.81× | 2.12× |

With speculation off, InferGround 2026.12.7's C256 throughput is 3,311.5 tok/s, 1.27× vLLM's and 1.48× SGLang's best; speculation off has not been measured with the 2026.12.14 defaults.

**Low concurrency (node B).** The same method on the same node. InferGround: the 2026.12.7 default, the mean of two server starts ([low concurrency](#22-low-concurrency-c1--c16--c64)). Each competitor: the mean of the server starts of its best configuration at that level:
- vLLM: C1 DFly 5 in TP8, 121.8 / 120.0 tok/s (C1 by the rule below); C16 DFly 5 in TP8, 579.0 / 575.9 tok/s; C64 no speculation in DP8 + EP8, 1,396.0 / 1,439.2 tok/s.
- SGLang: no speculation, C1 42.3 / 42.3 tok/s; C16 543.4 / 539.0 tok/s; C64 1,679.4 / 1,677.9 tok/s.

| Level | Metric | InferGround | vLLM | SGLang | vs vLLM | vs SGLang |
|---|---|---|---|---|---|---|
| C1 | Output throughput, tok/s | 78.5 | **120.9** (TP8) | 42.3 | 0.65× | 1.86× |
| | TTFT p50 / p90, ms | **44.7** / **54.5** | 311 / 354 (TP8) | 186 / 239 | 7.0× / 6.5× | 4.2× / 4.4× |
| | TPOT p50 / p90, ms | 12.9 / 15.1 | **7.1** / **8.4** (TP8) | 23.0 / 23.1 | 0.55× / 0.56× | 1.78× / 1.53× |
| C16 | Output throughput, tok/s | **881.7** | 577.5 (TP8) | 541.2 | 1.53× | 1.63× |
| | TTFT p50 / p90, ms | **88.6** / **103.3** | 352 / 614 (TP8) | 509 / 910 | 4.0× / 5.9× | 5.7× / 8.8× |
| | TPOT p50 / p90, ms | **17.3** / **21.3** | 25.3 / 33.1 (TP8) | 27.3 / 28.4 | 1.46× / 1.55× | 1.58× / 1.33× |
| C64 | Output throughput, tok/s | **2,795.6** | 1,417.6 | 1,678.7 | 1.97× | 1.67× |
| | TTFT p50 / p90, ms | **105.4** / **117.5** | 849 / 1,056 | 2,315 / 4,459 | 8.1× / 9.0× | 22.0× / 37.9× |
| | TPOT p50 / p90, ms | **20.3** / **25.6** | 41.9 / 42.1 | 28.8 / 34.9 | 2.06× / 1.65× | 1.42× / 1.36× |

No Triton kernel was compiled inside any timed window of the competitor runs in this table (the check of [vLLM](#32-vllm) and [SGLang](#33-sglang)). C1 uses the same rule for every engine: each start's 32 timed requests without its first 5, the other 27, as the mean of the two starts. SGLang's first 5 were each the first request on one of its attention data-parallel ranks and waited 11.2–11.6 s for their first token ([SGLang](#33-sglang)); with them its C1 is 32.9 tok/s with a TTFT p90 of 11,320 ms. InferGround's and vLLM's first 5 had no such wait (InferGround 44–75 ms, vLLM in TP8 294–342 ms TTFT); with all 32 requests InferGround's C1 is 78.0 tok/s, TTFT p50 / p90 44.7 / 57.5 ms, TPOT p50 / p90 13.0 / 15.2 ms ([low concurrency](#22-low-concurrency-c1--c16--c64)), and vLLM's in TP8 118.7 tok/s, 312 / 349 ms, 7.2 / 8.9 ms. C16 and C64 use all requests. InferGround compiled nothing in its starts ([low concurrency](#22-low-concurrency-c1--c16--c64)).

**Mixed load.**

> **Correction.** The pages of 2026.12.7, 2026.12.14 and 2026.12.21 gave 3.53x to 4.35x SGLang on the mixed load and said that SGLang is not better on any profile. SGLang had not been tuned for this load, and the ratios were too high. Both are withdrawn until the load is measured again.

**Accuracy.** See [accuracy](#24-accuracy): every suite is within |z| ≤ 2 of SGLang on the same items, with the 2026.12.14 defaults and, for 2026.12.7, with speculation on and off.

**Where a competitor is better:**
- **vLLM at C1, in TP8 with DFly 5.** Throughput 120.9 against our 78.5 tok/s; TPOT p50 7.1 against our 12.9 ms, p90 8.4 against 15.1 ms. InferGround stays on DP8 + EP8; in that layout vLLM's best (DFly 5) gives 75.4 tok/s and TPOT 11.6 / 13.9 ms at C1.
- **Against our speculation-off configuration.** vLLM's best (TP8, DFly 5) beats it in throughput at C1 and C16 (120.9 against 35.0, 577.5 against 449.8 tok/s) and TPOT p50 at C1 and C16 (7.1 against 28.0, 25.3 against 34.9 ms; C1 by the rule above); SGLang's best beats it in throughput at C16 and C64 (541.2 against 449.8, 1,678.7 against 1,522.9 tok/s) and TPOT p50 at C1, C16 and C64 (23.0 against 28.0, 27.3 against 34.9, 28.8 against 41.0 ms).
- At C256 neither competitor is better on any metric of the table.

### 3.5 Mixed load of the competitors

Node A. `perf.mix`, five profiles (45 s warmup, 180 s window), prefix cache on (each engine's default). The two engines ran the configurations of their official method and were not tuned for this load, so no ratio is drawn from these numbers ([correction](#34-comparison)).

| Profile | Concurrency | vLLM tok/s | SGLang tok/s | vLLM TTFT p50 / p90, s | SGLang TTFT p50 / p90, s |
|---|---|---|---|---|---|
| greedy | 256 | 1,952.3 | 2,875.8 | 1.18 / 1.21 | 11.9 / 17.3 |
| t07 | 256 | 1,902.7 | 2,587.9 | 1.19 / 1.24 | 13.3 / 18.1 |
| schema10 | 256 | 1,809.9 | 2,644.0 | 1.21 / 1.46 | 9.8 / 13.2 |
| disconnect5 | 256 | 1,896.1 | 2,535.4 | 1.20 / 1.25 | 14.4 / 17.4 |
| soak_mix | 384 | 2,609.9 | 1,704.5 | 1.20 / 1.25 | 24.7 / 28.5 |

- Each engine ran in DP8 + EP8 ([vLLM](#32-vllm) with DFly 5, [SGLang](#33-sglang) without speculation), two server starts per engine (greedy, t07, schema10 in the first; disconnect5, soak_mix in the second). vLLM's mixed load was measured before its runs without speculation, which are its best at C256; that configuration was not measured on this method.
- testkit's own reference run of 2026-11-28 measured SGLang's configuration again with its prefix cache off (`--disable-radix-cache`): greedy 2,775.2, t07 2,767.5, schema10 2,831.1, disconnect5 2,404.7, soak_mix 1,703.7 tok/s.

### 3.6 Long agent conversations of the competitors

**InferGround 2026.12.28.** Node A, 2026-12-25, build `3d52a5637` in the configuration recommended for long conversations (the defaults plus `--kv-host-cache-size 1536G`), with the method described below: concurrency 256, a 2,700 s window and the same limit of 880,000 tokens per session. Two server starts. No other engine was measured beside it, so no ratio is given.

| | Mean (each run) |
|---|---:|
| Total tok/s | **65,768** (64,018 / 67,519) |
| Output tok/s | 761 (738 / 783) |
| TTFT p50 / p90 | 46.1 s (52.1 / 40.1) / 265 s (278 / 252) |
| Output tok/s per user, p50 | 8.8 (8.5 / 9.0) |
| Inter-token latency p50 / p90 | 114 ms / 174 ms |
| Prompt tokens served from the cache | 80.5% / 82.1% |
| Requests finished / failed | 6,086 / 0 |

**2026.12.21 and the competitors.** Node B, 2026-12-18 and 2026-12-19. testkit's `perf.agent` replay: the AgentX corpus of 393 recorded coding-agent sessions, whose prompts grow turn by turn, at concurrency 256 with the prefix cache on in every engine. Every engine gets the same requests. Sessions whose context would exceed 880,000 tokens are left out for every engine (18 of 393). A warm-up sends each session's first request with one output token; then a 2,700 s window is measured.

A competitor's run is used only if it is healthy:
- no memory-allocation retries or crashes;
- no kernel compiled or first loaded inside the window;
- at most 20% of the window's requests cancelled;
- a median inter-token latency of at most three times the competitor's own TPOT p50 at C256 of the official method ([comparison](#34-comparison)): 240 ms for SGLang;
- no request refused.

A ratio between engines on this load is drawn only from runs that pass the five checks and keep sessions on their cache: of the follow-up turns that start within 5 s of the end of the same session's previous turn (at least 50 such turns), at least 90% must find at least half of the previous prompt cached. A run below that is reported with its own numbers and no ratio. The rule is the same for every engine and was fixed before the runs.

InferGround, held to the same limits (240 ms for the fourth): two runs on `146687317`, the change that set 2026.12.21's cache defaults, one server start each. One with the release defaults (GPU prefix cache only, 2026-12-19), one with the configuration recommended for long conversations, which adds `--kv-host-cache-size 1536G` (2026-12-18). Both passed all five checks.

| | Release defaults | With the 1536 GiB host tier (recommended) |
|---|---:|---:|
| Total tok/s | 45,808.7 | **64,039.1** (+39.8%) |
| Output tok/s | 526.6 | 722.1 |
| TTFT p50 / p90 | 43.5 s / 301.2 s | 42.3 s / 282.1 s |
| Inter-token latency p50 / p90 | 170.2 ms / 253.1 ms | 119.5 ms / 175.6 ms |
| Prompt tokens served from the cache | 27.3% | 80.6% |
| Completed / cancelled in the window | 2,308 / 305 (11.7%) | 2,984 / 292 (8.9%) |
| Follow-up turns that found at least half of the previous prompt cached | 50.6% of 1,163 | 97.5% of 1,606 |

- Total tok/s is testkit's, the mean of its batch means over the window; aiperf's own totals over the window are 45,636.1 and 63,780.2. No request failed or was refused. One run each; the run-to-run noise was not measured.
- The later Hy4 changes in 2026.12.21 leave this launch's KV pool (900,096 tokens per GPU, of which a request can hold 900,086: speculation reserves 10 positions past each request) and its scheduling as they were.
- Without the host tier, the GPUs' KV pool evicts a session's earlier turns within seconds under this load, and only half the follow-up turns found their previous prompt. That run is below the 90% above, so it gives no ratio against another engine: InferGround is compared in its recommended configuration. SGLang's compared configuration is not its default either (its host tier, HiCache, is off by default).
- With the tier, pages the GPUs evict stay in host memory and come back when the session returns: in the window, 102.6 of the 139.2 million cached prompt tokens (74%) came back from host memory.
- What the tier costs:
  - Every page is also written to host memory, so when prompts share nothing the tier only costs: with 1536 GiB the official throughput is 7.6% lower and TPOT p50 5% higher; at 1, 16 and 64 concurrent requests TPOT p50 is 12%, 26% and 15% higher ([official throughput](#21-official-throughput-c256)). The 4.2% of the 2026.12.21 page was measured with 512 GiB.
  - The server pins 1.5 TiB of host memory (192 GiB per GPU) and starts about 3 minutes later (2 to 4.5 minutes in six starts).
  - With another large-memory job on the same host, the tier shrinks at start to the memory left (after 64 GiB for the server and 64 GiB spare; off below 8 GiB).
  - For these reasons it is off by default.

**SGLang: no ratio on this load.**
- Configuration (node B, 2026-12-19): the build of [SGLang](#33-sglang) as one 8-GPU server with data-parallel attention on 8 GPUs + expert parallelism over 8. Radix cache on, with a host-memory tier of 206 GB per GPU (HiCache; about the bytes of InferGround's 1536 GiB tier). sglang-router with cache-aware routing per data-parallel rank in front. GPU memory fraction 0.90, chunked prefill of 2,048 tokens per GPU with mixed chunks, at most 512 running requests, no speculation.
- It kept sessions on their cache (94.8% of 193 follow-up turns), but failed the cancelled-share check: 386 of the window's 1,055 requests (36.6%; limit 20%) were still waiting or running when the window ended. Its median time to first token was 669 s.
- In this run SGLang ran only about 30 requests at a time over the 8 GPUs (2 to 6 per GPU), while 33 to 52 waited on each GPU. The limit is SGLang's admission, not its compute: on each GPU, requests were waiting and none was admitted for 30 s or more during 67% to 90% of the window. SGLang admits a request only if the KV cache can take its whole uncached prompt and the whole prefix it loads back from host memory, and in first-come-first-served order (its default, used here) a request that does not fit holds back every request behind it. Data-parallel attention also divides the chunked-prefill size by 8, to 2,048 tokens per GPU here. These settings came from SGLang's configuration for the official method. The SGLang configurations we use for long agent conversations with other models schedule shortest prefill first, interleave decode steps between prefills and chunk 65,536 tokens (8,192 per GPU); SGLang with those settings was not measured on this load for this release. Each competitor is to be compared in its best configuration, so this run does not show what SGLang can do on this load.
- Its readings, for information and not as a ratio: 27,892.5 total tok/s, 225.4 output tok/s, TTFT p50 / p90 669 s / 1,605 s, inter-token latency p50 / p90 137 ms / 356 ms, 82.7% of prompt tokens served from the cache.
- With a host-memory tier twice its GPU cache (HiCache ratio 2) it failed three checks: 56.2% of the window's requests were cancelled, the median inter-token latency was 318 ms, and only 45 follow-up turns qualified, of which 66.7% found their session's prefix in the cache (at least 50 and 90% are needed).

**vLLM cannot hold this load.**
- Configuration: the C256 configuration of [vLLM](#32-vllm): data-parallel attention on 8 GPUs + expert parallelism over 8, no speculation, `fp8_ds_mla` KV cache.
- The weights take 132.7 GiB of each GPU, and one 880,000-token request needs 44.2 GiB of KV cache.
- What one GPU's KV cache holds, measured on node A after CUDA graph capture and warm-up:
  - 415,552 tokens with vLLM's default (`--gpu-memory-utilization` not set, 1.0).
  - 278,016 tokens at `--gpu-memory-utilization 0.90`.
- With vLLM's HiSparse connector (KV kept in host memory): not measured for this release.
- Leaving out every session longer than vLLM holds would remove most of the load:

| Longest context kept | Sessions left out (of 393) | Share of the corpus's prompt tokens left out |
|---:|---:|---:|
| 880,000 (this comparison) | 18 | 39.1% |
| 415,552 | 96 | 83.2% |
| 278,016 | 162 | 93.2% |

- vLLM with tensor parallelism over 8 GPUs was not measured on this load.

## 4. How to reproduce

Every command runs on one node, with the `testkit` command that `pip install` puts on `PATH` (`python -m testkit` does not work from the repository root, where the `testkit/` directory hides the package). Each `--out` directory must be new.

### 4.1 What you need

- **Hardware.** One node with 8× NVIDIA B200 (NVLink 5), driver 580.159.04 or newer with CUDA 13.0, and no other job on the node while a measurement runs.
- **Weights.** `tencent/Hy4-FP8` at revision `d063b5853ecf56e0776266dab28305fc17a137cc`. Check the download with testkit; it prints the identity every result records:

```
testkit weights-id /path/to/Hy4-FP8
# 701f77f972b0873ba5aa9ac409dc38a8c77c7408766068ae501eba848cfaad10
```

- **InferGround.** `./build.sh --model hy4 --hw b200x8` builds `target/release/inferground` and the kernel directory `target/release/inferground-kernels/` next to it ([quickstart](../../../docs/en/quickstart-hy4.md)). `./target/release/inferground info` reports what the binary carries.
- **testkit.** `pip install -e 'testkit[corpus]'` from the source tree, Python 3.10 or newer (these runs used 3.12). The `corpus` extra pins the tokenizer libraries that generate the official corpus.
- **vLLM.** Source at commit `5790aa81` (the commit of the official `vllm/vllm-openai:hy4` image), installed with the precompiled kernels of its merge base `9c1d45c2` instead of compiling them: `VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION=<that wheel> VLLM_MAIN_CUDA_VERSION=13.2 pip install -e .`, after torch from `requirements/cuda.txt` (PyTorch's cu132 index). FlashInfer's 0.7.4 kernel wheels (`flashinfer-cubin`, `flashinfer-jit-cache`) installed as the image's Dockerfile does (`flashinfer download-kernels`).
- **SGLang.** Pull request #51672 at `74c6c8ee` from source, following its `docker/Dockerfile`: torch from the pins in `python/pyproject.toml` (cu130 index), `pip install sglang-kernel==0.4.11`, `pip install -e "python[all]"`, `flashinfer-cubin==0.7.4` and `flashinfer-jit-cache==0.7.4` (cu130), `nvidia-nccl-cu13==2.31.2`.
- **CUDA toolkit for the competitors.** Each engine compiles some kernels at start-up, with the toolkit its image ships: CUDA 13.2 for vLLM, 13.0 for SGLang. Put it on `PATH` and in `CUDA_HOME` before starting the engine; without it FlashInfer turns those kernels off.
- **Launch commands.** [vLLM](#32-vllm) and [SGLang](#33-sglang) give each engine's command; the commands below reuse them.

### 4.2 Prepare the official corpus

The C256 method reads the corpus `official-c256-sharegpt-hy4` from testkit's data cache: 512 prompts of 8,192 tokens in Hy4's tokenizer, sampled from ShareGPT V3 with seed 42 the way SGLang's `bench_serving` samples its random set. The token ids are not distributed; this command generates them locally from ShareGPT and the `tencent/Hy4-FP8` tokenizer at revision `d063b5853ecf…`, and checks the result against the sha256 in `testkit/data/MANIFEST` (`daa72d0255065d7034071610b3230ec5e3c8be6b92251af819eb38e05e693446`):

```
testkit data import official-c256-sharegpt-hy4 prompts-512 --allow-network
```

The same command also derives `prompts-512` from ShareGPT: the 512 chat prompts the low-concurrency and mixed-load methods send (sha256 `03be3d3bde89d53794954b5e7c1f2b34fdafc216f7e4fdd8792e6a1ea26f6555`). `--tokenizer /path/to/Hy4-FP8` uses the tokenizer files of a local copy of the weights instead of downloading them.

### 4.3 Measure InferGround

C256, speculation on (the release default). One server start, three runs:

```
testkit run --model hy4 --hw b200x8 --suite perf --only perf.official \
    --launch ./target/release/inferground --model-path /path/to/Hy4-FP8 \
    --set perf.repeats=3 --out runs/ig-c256-on-1
```

C256, speculation off: the same command with `--serve-args=--disable-speculative-decoding` (write it with `=`: the value starts with `--`).

C1 / C16 / C64 (one start runs the three levels; add `--serve-args=--disable-speculative-decoding` for speculation off):

```
testkit run --model hy4 --hw b200x8 --suite perf --only perf.latency \
    --launch ./target/release/inferground --model-path /path/to/Hy4-FP8 \
    --out runs/ig-latency-on-1
```

Mixed load, as [measured here](#23-mixed-load). Node A, the five profiles in two starts:

```
testkit run --model hy4 --hw b200x8 --suite perf --only perf.mix \
    --launch ./target/release/inferground --model-path /path/to/Hy4-FP8 \
    --set perf.mix_phases=greedy,t07,schema10 --out runs/ig-mix-a-1
testkit run --model hy4 --hw b200x8 --suite perf --only perf.mix \
    --launch ./target/release/inferground --model-path /path/to/Hy4-FP8 \
    --set perf.mix_phases=disconnect5,soak_mix --set perf.mix_soak_concurrency=384 \
    --out runs/ig-mix-b-1
```

Node B, the prefix-cache comparison (greedy and soak mix, one start per run):

```
testkit run --model hy4 --hw b200x8 --suite perf --only perf.mix \
    --launch ./target/release/inferground --model-path /path/to/Hy4-FP8 \
    --set perf.mix_phases=greedy,soak_mix --set perf.mix_soak_concurrency=384 \
    --out runs/ig-mix-off-1
```

The test kit turns InferGround's prefix cache off for `perf.mix` and checks it with `serve --print-config` before measuring. For the cache-on arm add `--set perf.mix_prefix_cache=on --serve-args="--config prefix-on.toml"`, where `prefix-on.toml` has `prefix_cache = true` under `[scheduler]`: testkit then measures the server as launched and makes no competitor comparison. The phases run one after another on the same server and the cache is not flushed between them.

- `--launch` starts `inferground serve`, waits until it is ready and stops it at the end. This page's C1 / C16 / C64 runs started the server themselves and pointed testkit at it with `--base-url http://127.0.0.1:<port>`; the measurement is the same. The C256 and mixed-load runs used `--launch`.
- What this page reports: [C256](#21-official-throughput-c256), four server starts (two with speculation on, then two with it off), each with the C256 command above; [C1 / C16 / C64](#22-low-concurrency-c1--c16--c64), four starts in the order off, on, on, off, each with the latency command above; [mixed load](#23-mixed-load), two starts on node A with the two node-A commands, and four starts on node B in the order cache off, on, off, on with the node-B command.
- `run` also compares C256 with the InferGround number recorded in `testkit/baselines/hy4/b200x8/perf.json` (six runs at speculation on, recorded on 2026-12-01: mean 3,676.0 tok/s), the regression gate of the profile. With speculation off that gate reports FAIL (about 10% below the speculation-on number); the reading itself is in `result.json` all the same.

### 4.4 Measure a competitor

A competitor's C256 is recorded as a reference: testkit's `baseline` command, which writes the result into the run directory (`<out>/baselines`), not into the repository's baseline tree. For SGLang (its launch command from [SGLang](#33-sglang), with `--host 127.0.0.1 --port {port}` appended; testkit fills in the port):

```
testkit baseline \
    --engine sglang --engine-version 74c6c8ee --engine-config "<the launch command>" \
    --model hy4 --hw b200x8 --suite perf --only perf.official \
    --launch-cmd "<the launch command> --host 127.0.0.1 --port {port}" \
    --dialect sglang --out runs/sglang-c256-1
```

C1 / C16 / C64 (report only, nothing recorded):

```
testkit run --model hy4 --hw b200x8 --suite perf --only perf.latency \
    --launch-cmd "<the launch command> --host 127.0.0.1 --port {port}" \
    --dialect sglang --out runs/sglang-latency-1
```

Mixed load, as [measured here](#35-mixed-load-of-the-competitors): two server starts, the first with `--set perf.mix_phases=greedy,t07,schema10`, the second with `--set perf.mix_phases=disconnect5,soak_mix`, each recorded like the C256 command with `--only perf.mix`.

For vLLM: `--engine vllm --engine-version 5790aa81 --dialect vllm` and its launch command from [vLLM](#32-vllm) with `--port {port}`.

- **Prefix cache.** C256 and C1 / C16 / C64 ran with each engine's prefix cache on (SGLang's and vLLM's default, InferGround's until 12-04 and, for the GPU tier, again from 2026.12.21). Before each timed window testkit flushes it: `/flush_cache` on SGLang and InferGround, `/reset_prefix_cache` on vLLM, which exposes it only with `VLLM_SERVER_DEV_MODE=1`. The prompts of a window share no prefix, except two pairs of identical prompts in the official corpus (prompts 212 and 336, 397 and 447): at most 0.4% of the official prompt tokens can come from the cache.
- **Environment variables** this page's competitor runs set are listed with each launch command. testkit splits `--launch-cmd` into words and runs it without a shell, so write them as `env NAME=value … sglang serve …` (or `env … vllm serve …`).

### 4.5 Read the result

Each run directory holds `result.json`:

| This page | Field in `result.json` |
|---|---|
| C256 output throughput of one run | `cases[id=perf.official].metrics.runs[i].output_tok_per_s` (`metrics.output_tok_per_s` is the median of the runs of that start) |
| C256 TTFT / TPOT | `...runs[i].ttft_s.p50`, `.p90`, `...runs[i].tpot_s.p50`, `.p90` (seconds) |
| Requests completed, short outputs | `...runs[i].ok` (512), `...runs[i].short_outputs` (0) |
| C1 / C16 / C64 | `cases[id=perf.latency.c1]` (and `.c16`, `.c64`) `.metrics.output_tok_per_s`, `.ttft_s`, `.tpot_s` |
| Host and GPU during the window | `guard` (`guard.guard` is `ok`, or why the window is suspect) |

Compare two runs case by case:

```
testkit compare runs/ig-latency-on-1 runs/sglang-latency-1
```

### 4.6 Keep the comparison fair

- **Same node, alternating starts.** Measure both engines on one node, alternate their server starts, and give each configuration at least two starts.
- **A quiet host.** testkit's guard samples the client process, the host CPU and the GPUs every 2 s during each measurement and reports `ok`, `HOST_BOUND` (the host, not the engine, limited the run) or `STALL` in `result.json`. Every run on this page reported `ok`. Internally we also ran a finer 200 ms sampler that is not part of the public testkit.
- **The noise we measured.** The spread between runs of one configuration on one node, from the lowest reading to the highest:
  - C256: InferGround 1.5% over six runs with speculation on (3,648.6–3,702.0 tok/s) and 0.9% with it off; vLLM's best 1.0% and SGLang's best 0.5% over three runs each.
  - C1 / C16 / C64, two server starts: InferGround with speculation on 2.1% / 0.8% / 1.1%, with it off 4.4% / 8.0% / 0.1%; SGLang's best 0.3% / 0.8% / 0.1%; vLLM's best 0.0% / 1.4% / 3.1%.
  - A difference within these ranges is not a difference between the engines.

## 5. Distance to the hardware limit

### 5.1 Method

The attainable bound is what this release would reach once Hy4 runs at the efficiency our own builds of other models already reach on the same machine. It is built bottom-up, part by part, in two scenarios:

- **Neutral: GLM-5.3's efficiency.** Prompt rows cost what they cost in InferGround's GLM-5.3 build per FLOP, with prompt rows spread evenly over the GPUs as in GLM's steps. Verify steps read their bytes at GLM's rate.
- **Optimistic: DeepSeek-V4-Pro's read rate.** As the neutral scenario, but verify steps read their bytes at the rate of InferGround's DeepSeek-V4-Pro build. This depends on a fused MoE kernel for FP8 weights (item D). DeepGEMM's MegaMoE accepts FP8 weights, and InferGround's GLM-5.3 build runs it with FP8 weights on its verify steps since 2026.12.14. On Hy4 the kernel has been timed on its own at Hy4's shapes; it has not been measured end to end.

How the parts are priced:

1. **Unit costs.** Each part of a Hy4 step is set against the same part in the GLM-5.3 and DeepSeek-V4-Pro builds, per GPU and at full load, normalized by structure: rows, layers, bytes and FLOP. The numbers come from the three models' profiles and performance pages ([unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro)).
2. **Structure is deducted separately.** Costs that Hy4's model structure sets are kept at their own price, and each is listed with the seconds it costs: the attention output gate, iHC itself, the BF16 shared expert, DFly2's extra verify rows, and, against Pro, 78 layers instead of 61. A one-request verify step is limited by latency, not by its bytes, so it is priced at what GLM-5.3 measures for one request plus Hy4's structure, never below. The official corpus's one request that accepts no drafts stays in the run.
3. **Each implementation gap is one piece of work** that brings the part to the other build's unit cost, usually by copying that build's mechanism or kernel into Hy4's model directory. Large projects are listed too, with their size and confidence.
4. **Combined in a replay, not added up.** In the measured run, 41% of the output tokens (216,156 of 525,243) come from requests that decode during prompt-carrying steps, so shorter prefill means more verify steps. The items are therefore applied, one after the other, to a replay of the official run:
   - The replay uses the release's scheduler and each request's acceptance length measured on the official corpus.
   - Step times are fitted to the release's measured steps:
     - A step that carries prompt rows takes 34.8 ms + 74.4 µs per row on its busiest GPU + 4.67 µs per row on the whole machine: 257.6 ms for the typical step with 2,240 rows on the busiest GPU and 12,016 on the machine (measured median: 257.5 ms).
     - A verify-only step takes 34.6 ms with one request on its busiest GPU, 50.2 ms with 8 and 63.2 ms with 32 (measured medians, draft pass included).
   - Check against the measured run: the replay gives 3,691 tok/s over 142.1 s, with 380 prompt-carrying steps and 992 verify-only steps. The run analysed in [where the time goes](#54-where-the-time-goes) took 141.6 s, with 374 and 997.
   - Times below are the replay's. Throughputs are scaled to 3,674.2 tok/s, the median of the six speculation-on runs of 2026-12-01 (prefix cache on and flushed). This section uses that measurement throughout; the 2026-12-05 runs with the 2026.12.7 defaults gave 3,680.2 ([official throughput](#21-official-throughput-c256)).
5. **TTFT held at the release's level.** The release keeps the C256 TTFT p50 under 3 s. Both scenarios stay at or below the release's TTFT p50 in the replay: 1.35–1.42 s, against 2.21 s for the release in the replay and 2.49 s measured on 2026-12-01.

The theoretical bound of earlier versions of this page is kept only as a reference.

### 5.2 Unit costs against GLM-5.3 and DeepSeek-V4-Pro

Per GPU, at full load, on the official workload of each model's page. Hy4's prompt-step parts are per row of the busiest GPU of an nsys profile on node B, which slows a step by a few percent. GLM-5.3's are from its page's profile of a 4,096-row mixed step. DeepSeek-V4-Pro's are from a GPU-counter profile on GPU 0 of an 8,192-row prefill step and a verify step, published on its page.

**The models.**

| | Hy4 | GLM-5.3 | DeepSeek-V4-Pro |
|---|---|---|---|
| Layers | 78 (77 MoE) | 78 (75 MoE) | 61 |
| Hidden size | 6,144 | 6,144 | 7,168 |
| Routed experts per GPU / top-k | 32 / 8, FP8 | 32 / 8, FP8 | 48 / 6, MXFP4 |
| Shared expert | BF16 | FP8 | FP8 |
| Attention | MLA, top-2,048 sparse (DSA), with an output gate (100.7M parameters per layer) | MLA, top-2,048 sparse (DSA) | compressed sparse attention |
| Hyper-connections | iHC, 4 streams | none | mHC, 4 streams |
| Speculation, rows per request in a verify step | DFly2, 5 drafts: 6 | MTP, 3 drafts: 4 | MTP, 1 draft: 2 |
| Tokens per request per verify step (official corpus) | 4.12 | 3.98 (MTP plus lookup drafts) | 1.99 |
| Prompt rows per GPU in a prompt step | 2,240 on the busiest GPU, 1,502 on average | 4,096 on every GPU | 8,192 (one whole prompt) |
| TTFT p50 at C256 | 2.49 s | 2.58 s | 8.05 s |
| C256 official throughput | 3,674.2 tok/s | 7,304 tok/s | 8,484.9 tok/s |

**Verify step at full load (32 requests per GPU).**

| | Hy4 | GLM-5.3 | DeepSeek-V4-Pro | Hy4's extra cost is |
|---|---|---|---|---|
| Rows | 192 | 128 | 64 | structure: DFly2's extra rows |
| Bytes read | 130.5 GB | 123.7 GB | 131.5 GB | of Hy4's, 7.9 GB attention gate and 2.9 GB for the shared expert in BF16 instead of FP8 are structure |
| Step | 63.2 ms | 43.8 ms | 28.3 ms | |
| Read rate over the step | 2.1 TB/s | 2.8 TB/s | 4.6 TB/s | implementation (items C, D) |
| Per output token | 0.48 ms | 0.34 ms | 0.44 ms | |
| Routed experts and their exchange | GEMMs 17.1 ms (93 GB read at 5.4 TB/s); exchange 9.9 ms (129 µs per MoE layer); routing, scatter and gather 2.7 ms | GEMMs read at 6.1 TB/s; the low-latency exchange saved 1.7–3 ms per step, measured | 15.2 ms for GEMMs and exchange in one kernel (FP4 weights, plateau 84.5% of peak DRAM rate) | implementation: GLM's low-latency path (C); a fused kernel for FP8 weights (D) |
| Dense GEMMs: attention projections, absorbed `kv_b`, router | FP8 6.4 ms (20.1 GB, 3.1 TB/s); BF16 `kv_b` 3.0 ms (2.3 GB) | 255 small calls at 24–45% of the HBM rate | FP8 4.2 ms at 4.6–4.9 TB/s; BF16 1.1 ms | implementation (C, D) |
| Shared expert | BF16, 4.4 ms (5.8 GB) | FP8 | FP8, inside the fused MoE kernel | structure: twice the bytes |
| Hyper-connections | iHC 4.7 ms (60 µs per layer) | none | mHC 2.0 ms (33 µs per layer) | structure at Pro's per-layer cost; implementation above it (C) |
| Sparse attention | 6.0 ms (0.71 PFLOP/s) | release kernel 1.10 PFLOP/s, best known 1.45 | 1.2 ms (compressed attention) | implementation against GLM, same structure (C) |
| Small kernels: norms, quantization, RoPE, indexer | 4.5 ms | | 1.8 ms, 2,645 kernels per step near the latency floor | implementation (C, D) |
| Draft pass | 4.1–4.5 ms (DFly2: 5 layers and the head; its 3.4 GB are in the bytes above) | MTP layer | NextN layer | implementation (C, D) |
| Host time between steps | 3.7–4.7 ms; no CUDA graphs (batch-invariant extend path) | 0.6 ms idle plus a 1.8 ms step boundary, CUDA graphs | 0.38 ms, CUDA graphs and continued steps | implementation (C, D) |

**Prompt step, per prompt row on the busiest GPU.**

| | Hy4 | GLM-5.3 | DeepSeek-V4-Pro | Hy4's extra cost is |
|---|---|---|---|---|
| FLOP per row | 115 GFLOP (FP8 107, BF16 8.4), of which 15.7 the attention gate | 100 GFLOP (FP8 97.5, BF16 2.7) | 107 GFLOP (FP4 49, FP8 47, BF16 10.5) | structure: the attention gate |
| Step per row | 115 µs (257.5 ms for 2,240 rows; 171 µs per average row) | 88 µs | 58.3 µs | |
| Rows spread over the GPUs | busiest 2,240, average 1,502 | even | even | implementation (item A) |
| MoE exchange | 41.0 µs | 23.3 µs | inside the fused MoE kernel: 15.7 µs with the W4A4 experts | implementation: fewer rows per step share each layer's fixed cost (A, B) |
| Routed experts | 19.2 µs (2.2 PFLOP/s, about 400 rows per expert) | 18.4 µs | | |
| Hyper-connections | iHC 20.7 µs | none | mHC 5.9 µs (6.5 µs scaled to Hy4's layers and hidden size) | implementation down to Pro's cost (B); structure below it |
| Attention gate (GEMM, sigmoid, quantization) | 6.6 µs | none | none | structure |
| Sparse attention | 20.5 µs | 17.5 µs | 9.9 µs (compressed) | implementation against GLM (B) |
| Dense FP8 GEMMs | 14.0 µs (2.9 PFLOP/s) | 16.2 µs | 17.0 µs | none |
| BF16 GEMMs | 14.5 µs: shared expert about 10 on 84 SMs, overlapping the combine; absorbed `kv_b` 4.4 (0.5 PFLOP/s) | in the FP8 GEMMs | 1.6 µs | structure (shared expert); implementation (`kv_b`, B) |
| Small kernels and indexer | 15.7 µs | 16.8 µs | 5.5 µs | none against GLM |
| Host gap before the step | 5.5 ms | | about 16 ms per 8,192-row step, partly hidden | implementation (B) |

What the comparison shows:
- **Prompt rows.** Hy4's rows are dearer than GLM-5.3's for three reasons:
  - Its structure: the attention output gate (+15% FLOP per row), iHC and the BF16 shared expert.
  - Its implementation: iHC costs 3.5 times what Pro's mHC costs per row, attention 17% more than GLM's, and the MoE exchange more per row because fewer rows share each layer's fixed cost.
  - The schedule: per-request acceptance varies from 2.2 to 6 tokens per step, so second-wave requests arrive spread out, a GPU can only prefill its own requests, and each prompt step waits for its busiest GPU. GLM's mixed steps fill all eight GPUs. Larger chunks alone do not help: in the replay, GLM's 4,096 rows per GPU give 3,212 tok/s against 3,691 with 2,240, because every prompt step also carries the running requests' verification.
- **Verify steps.** Hy4 reads the same bytes per step as Pro and takes 2.2 times as long. FP8 experts do not explain it: their bytes are already in the 130.5 GB, and GLM reads FP8 experts at 2.8 TB/s.
- **One-request steps** are already close to GLM-5.3's: 32.3 ms at C1 on node B, against about 29.5 ms for GLM's (its C1 TPOT of 7.4 ms × 3.98 tokens per step). With Hy4's structure added (6.4 ms: gate, BF16 shared expert, iHC), GLM's level is no faster than today.

### 5.3 Attainable bound

**With Mega MoE and the fused iHC kernels on.** The 2026.12.14 and 2026.12.21 defaults turn both off; 2026.12.14's release build measured 4,284.6 tok/s on node A, 82–85% of the neutral scenario (2026.12.21's 4,268.6 tok/s is from node B and is not set against it). With both on, the release candidate (the same code with both keys on) measures 5,212.5 tok/s ([official throughput](#21-official-throughput-c256)), above the neutral scenario below, which was computed on 2026.12.7. Pooled prefill is item A; Mega MoE is DeepSeek-V4-Pro's fused MoE kernel (part of item D) on prompt and verify steps. Set against the neutral scenario's unit costs, each part of a step is already at or below them. Step times are the GPU time of each step class, averaged over the eight GPUs, in a measured C256 run with Mega MoE on (node A, 2026-12-10; the steps after the last cache flush, outside the profiled window), plus the host gaps of [unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro) (5.5 ms before a prompt step, 3.7–4.7 ms before a verify step):

| Part | 2026.12.7 | 2026.12.14, Mega MoE and iHC on | Neutral scenario |
|---|---|---|---|
| Evenly loaded prompt row (step with 2,240 rows on every GPU) | 127.3 µs (replay step model) | 103.9 µs (227.3 ms + 5.5 ms per 2,240 rows; 114.4 µs with Mega MoE off) | 100.5–105.6 µs (item B) |
| Full verify step (32 requests per GPU) | 63.2 ms | 50.8–51.8 ms (47.1 ms GPU time; 57.0 ms with Mega MoE off) | 50.8 ms (item C) |
| One-request verify step | 34.6 ms | 26.7–27.7 ms (23.0 ms GPU time) | 34.6 ms |

So with both on the neutral scenario is reached: the release runs at GLM-5.3's efficiency, structure deducted, and the remaining neutral work is the backlog threshold (C′). Against the neutral scenario's 5,060–5,200 tok/s, the release candidate with both on is at 100–103%. The optimistic scenario (verify steps at DeepSeek-V4-Pro's read rate, a full verify step of about 34.5 ms; CUDA graphs with continued steps) has not been recomputed since 2026.12.7: that needs the replay fitted again to the steps of a build with pooled prefill and Mega MoE, which 2026.12.21 did not do. Its 6,030–6,230 tok/s below is 2026.12.7's, from before pooled prefill and Mega MoE, and no share of it is stated.

The rest of this section is 2026.12.7's.

The work, applied in order to the replay of the official run. The neutral scenario takes A, B, C and C′; the optimistic one takes D in place of C. The same rows are the work of [next optimizations](#6-next-optimizations).

| # | Work | Basis | Scenario | Replay time after it | Saving | Size | Confidence |
|---|---|---|---|---|---|---|---|
| | Release | measured | | 142.1 s | | | |
| A | **Context-parallel prefill**: any GPU computes rows of any admitted prompt, exchanging that prompt's KV between GPUs at each layer and handing it to its own GPU, so every prompt step loads all eight GPUs evenly | the busiest GPU holds a full 2,240-row chunk in 364 of the 374 prompt-carrying steps while the average GPU holds 1,502; GLM-5.3's mixed steps fill all eight GPUs. Priced with 2.5 ms per prompt step for the KV exchange | both | 122.0 s | −20.1 s | large: cross-GPU attention, KV handover, scheduler; none of our builds has it | medium |
| B | **Prompt rows at GLM-5.3's cost per FLOP**: iHC at the per-row cost of Pro's mHC kernels adapted to iHC (−14.2 µs per row; the hpc-ops fused kernel, −7.4 to −8.7 measured, is the first step); attention at GLM's (−3.0 µs; first GLM's one-launch-per-layer schedule, −1.1 to −2.2); the absorbed `kv_b` at the BF16 rate of Hy4's own shared expert (−2.6 µs); prompt-step host gaps with Pro's queueing of eager kernels and continued steps; the exchange's fixed cost shared by more rows | an evenly loaded prompt row costs 127.3 µs today in the replay's step model. GLM: 88 µs for 100 GFLOP, so 87.4 µs for Hy4's 99.3 GFLOP without the gate. With Hy4's structure (gate 6.6, iHC at Pro's cost 6.5, BF16 shared expert 0–5.1): 100.5–105.6 µs | both | 106.3–109.2 s | −12.8 to −15.7 s | medium to large: several kernels, two of them copied from Pro and GLM | medium (hpc-ops and the attention schedule measured; Pro's iHC cost low) |
| C | **Verify steps at GLM-5.3's read rate**: CUDA graphs with Pro's continued steps and a bounded MoE dispatch; GLM's low-latency MoE path and its expert-GEMM read rate (6.1 TB/s); iHC and attention at the costs of item B; dense GEMMs, small kernels and the draft pass at GLM's rate | the non-structural bytes (119.7 GB) at GLM's 2.82 TB/s are 42.4 ms; with Hy4's structure (gate 2.8, BF16 shared expert 1.0, iHC 2.6, extra verify rows 2.0 ms) a full verify step takes 50.8 ms instead of 63.2. One-request steps stay at 34.6 ms ([unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro)) | neutral | 100.7–103.5 s | −5.6 to −5.7 s | medium to large | medium |
| C′ | Backlog threshold 8,192, paid for by the TTFT that A frees | | neutral | 100.3–103.2 s | −0.3 to −0.4 s | small | high |
| D | **Verify steps at DeepSeek-V4-Pro's read rate**: a fused MoE kernel for FP8 weights (dispatch, expert GEMMs and combine in one kernel: DeepGEMM's MegaMoE, which Pro runs with FP4 weights and GLM-5.3, since 2026.12.14, with FP8 weights on its verify steps); dense GEMMs at Pro's 4.6–4.9 TB/s; CUDA graphs with continued steps (Pro's 0.38 ms between steps); small kernels near the latency floor | the non-structural bytes at Pro's 4.65 TB/s are 25.7 ms; with Hy4's structure (gate 1.7, BF16 shared expert 0.6, iHC 2.6, extra verify rows 2.7, 78 instead of 61 layers 1.2 ms) a full verify step takes 34.5 ms. A one-request step is estimated at about 20 ms: about 59 GB on its critical path at 4.65 TB/s (12.7 ms) plus each layer's exchange latency and iHC; Pro has no one-request measurement. DeepGEMM's MegaMoE on B200 accepts FP8 weights (FP8 × FP8) as well as FP4 weights. On Hy4 the kernel has been timed on its own at Hy4's shapes and has not been measured end to end, so the times in this row are the model above, not a measurement | optimistic, in place of C | 83.8–86.6 s (with C′) | −22.5 to −22.6 s after B | medium to large: DeepGEMM's MegaMoE on Hy4's MoE layers, as the GLM-5.3 build integrates it; not a new kernel | low: not measured on Hy4 |

| C256, official workload | Replay time | Output tok/s | 2026.12.7 (3,674.2) |
|---|---|---|---|
| **Attainable bound, neutral** (A, B, C, C′) | 100.3–103.2 s | **5,060–5,200** | **71–73%** |
| **Attainable bound, optimistic** (A, B, D, C′) | 83.8–86.6 s | **6,030–6,230** | **59–61%** |
| Neutral without item A, with level placement of new requests instead | 109.6–113.1 s | 4,610–4,760 | 77–80% |
| InferGround GLM-5.3 / DeepSeek-V4-Pro on the same kind of node, for reference | | 7,304 / 8,484.9 | |
| Best competitor on the same node (vLLM, DP8 + EP8, no speculation; [comparison](#34-comparison)) | | 2,613.0 | 141% |
| Theoretical bound, not attainable (reference only) | | 15,859 | |

**Structural costs, deducted separately.** Each row is the replay time the neutral scenario gains if that structural cost is removed (the BF16 shared expert at the middle of its range).

| Structure | Price in the bound | Seconds |
|---|---|---|
| Attention output gate (Hy4 only, 100.7M parameters per layer) | 6.6 µs per prompt row (measured); 7.9 GB read per verify step | 6.1 s |
| iHC itself, at Pro's mHC cost | 6.5 µs per prompt row; 2.6 ms per verify step (78 × 33 µs) | 5.8 s |
| BF16 shared expert (FP8 in GLM-5.3 and Pro) | 0–5.1 µs per prompt row, partly hidden under the combine; 2.9 GB more per verify step | 2.0 s (0–4 s) |
| DFly2's extra verify rows (6 per request against GLM's 4) | about 2 ms per full verify step: attention and exchange transfer | 0.8 s |
| All four together | | 15.8 s |
| 78 layers instead of Pro's 61 (optimistic scenario only) | about 1.2 ms per verify step: each layer's fixed exchange and kernel latency | 1.3 s |

Without these structural costs the neutral scenario would run in 86.3 s in the replay, about 6,050 tok/s.

**The corpus.** One request of the official corpus is a single token repeated 8,192 times. No draft is ever accepted on it, and it is the last request to finish in every run. Its final 415 steps cost 14.4 s in the neutral scenario (one-request steps unchanged) and about 8.4 s in the optimistic one. Running it as plain decode steps, without drafts, would save about 2 s more; the saving comes from this one request of the corpus, so it is not counted.

**The theoretical bound** prices prefill at FP8 tensor-core time (23.4 s) and decode at the HBM time of its weights and KV cache (9.6 s). It uses the peaks measured with an 8,192³ GEMM and a copy kernel, runs the two phases one after the other in an ideal two-wave schedule, and gives everything else zero time. The rest of the distance to it is not work we can schedule:
- The 1,000 W power cap keeps FP8 GEMMs and HBM streams from reaching their peaks together.
- Every MoE layer exchanges tokens between all eight GPUs twice in every step.
- At the real shapes, GEMMs and sparse attention run well below the large-GEMM peak; no build of ours runs them faster on this machine.
- The real schedule has steps the ideal one leaves out, such as the one-request tail above.

**Low concurrency (C1).** In the neutral scenario a one-request verify step does not get faster ([unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro)). vLLM's TPOT at C1 on the same node (11.7 ms, with CUDA graphs) against our 13.0 ms shows that about 11% is reachable at one request: 87 tok/s against 78.0 today. In the optimistic scenario a one-request step of about 20 ms would give about 130 tok/s; this rests on the estimate in item D and has low confidence.

### 5.4 Where the time goes

One measured C256 run on node A (speculation on): 141.6 s from the first request to the last step, split by step kind. "Busiest GPU" is the GPU with the most rows in the step; every GPU waits for it in the MoE exchange.

| Step kind | Steps | Time | Share | Per step (median) | Host gap before the step (median) |
|---|---|---|---|---|---|
| Carrying prompt rows | 374 | 95.7 s | 67.6% | 257.5 ms | 5.5 ms |
| Verify, full batch (32 requests on the busiest GPU) | 171 | 10.8 s | 7.6% | 63.2 ms | 4.7 ms |
| Verify, partly filled | 411 | 20.7 s | 14.6% | 49.7 ms | 4.1 ms |
| Verify, one request left | 415 | 14.4 s | 10.2% | 34.6 ms | 3.7 ms |

- **Prompt-carrying steps.** In 364 of the 374, the busiest GPU held a full 2,240-row chunk, while the average GPU held 1,502 rows (67%). Over the whole run, every GPU processed the same number of rows to within 5%: the imbalance is within each step, not across the run. The prompt-carrying steps also produced 216,156 of the run's 525,243 output tokens.
- **The last request.** The final 415 steps serve one request alone, one token per step (14.4 s). This is the request of "The corpus" above; the other measured runs end the same way (410–422 steps, 14.3–14.6 s).
- **The profile.** The per-row and per-step parts of [unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro) come from an nsys profile of the same build and workload on node B, during the loaded part of a C256 run: 68 prompt-carrying steps, whose GPUs held 1,451 to 1,881 rows (mean 1,637), and 122 full verify steps. The profiler adds about 8 ms to a verify step, nearly all of it idle time inside the step; kernel times are reliable. The MoE exchange runs on its own stream, beside the shared expert.
- **Host and scheduling.** Before each step the GPU waits for the host: 3.7–4.7 ms before a verify step and 5.5 ms before a prompt-carrying step (medians), 7–11% of a verify step and about 2% of a prompt-carrying step. Inside a step, the MoE dispatch waits on the host once per layer. Batch-invariant mode runs every step through the same extend path, without CUDA graphs, so every kernel is launched from the host: a verify step launches 3,808 kernels.

## 6. Next optimizations

The work is rows A–D of the [attainable bound](#53-attainable-bound) table; their bases, savings, sizes and confidence are given there. Below, each row is split into the pieces we would build, in the order we plan to build them: measured pieces first, then the ones that copy a mechanism our GLM-5.3 or DeepSeek-V4-Pro build already runs, then the large projects. Each copied mechanism or kernel goes into Hy4's model directory with its origin recorded, not shared. Items that change numerics ship behind a switch, default off, and are turned on only after they pass the batch-invariance, lossless-speculation and accuracy checks.

| Order | Piece | Row | First step | Depends on |
|---|---|---|---|---|
| 1 | iHC: the hpc-ops fused post/pre kernel, then Pro's mHC kernel structure adapted to iHC's 8 coefficients and norm | B, C | Done for the hpc-ops kernels, off by default in this release ([changes since 2026.12.7](#25-changes-since-2026127)); next, the adapted kernel | Changes numerics: batch invariance, lossless speculation and accuracy are rerun |
| 2 | Attention: GLM-5.3's one-launch-per-layer schedule, then its kernel on Hy4's shapes; one activation quantization shared by the attention gate and the QKV-A projection | B, C | Done for the one-launch schedule and the shared quantization, on by default and bitwise identical ([changes since 2026.12.7](#25-changes-since-2026127)); next, GLM-5.3's kernel on Hy4's shapes | Bitwise identity of the two schedules |
| 3 | Host gaps: Pro's queueing of eager kernels in prompt steps; CUDA graphs and Pro's continued steps for verify steps, with a bounded MoE dispatch | B, C, D | Measure the launch gaps inside a verify step with a graph-level trace; finish the bounded dispatch | The bounded dispatch (grouped GEMM layout, two kernel-cache entries) |
| 4 | GLM-5.3's low-latency MoE path in verify steps: the exchange on DeepEP's low-latency mode and its masked expert GEMMs | C | Port it and measure it on the full verify step | NVSHMEM, 1.6 GB per GPU; decided together with piece 3, which also changes the dispatch |
| 5 | Decode dense GEMMs, small kernels and the draft pass: Pro's decode GEMM configuration, fused small kernels, the draft pass inside the graph; the absorbed `kv_b` as a batched BF16 GEMM in prefill | B, C, D | Time Pro's decode GEMM configuration on Hy4's projection shapes | Piece 3 for the graph |
| 6 | Context-parallel prefill (large project) | A | Done: pooled prefill, on by default, +13.5% at C256 ([changes since 2026.12.7](#25-changes-since-2026127)) | Attention over KV gathered from other GPUs; the scheduler; then a backlog threshold of 8,192 (C′) |
| 7 | DeepGEMM's MegaMoE with FP8 weights on Hy4's MoE layers (the kernel exists; the GLM-5.3 build runs it on its verify steps) | D | Done: behind `[scheduler] mega_moe`, off by default in this release; +16.3% at C256 when on ([changes since 2026.12.7](#25-changes-since-2026127)) | Changes numerics: batch invariance, lossless speculation and accuracy are rerun. Hy4's BF16 shared expert stays outside the kernel, which takes an FP8 shared expert only |

Before piece 6, placing each new request on the GPU with the fewest pending prompt rows took a small part of row A (+1.4% at the release's backlog threshold, +5.7% with a threshold of 8,192, in the replay).

Known follow-ups after this release:
- With speculative decoding off the context limit is the profile's 917,110 tokens, although its KV pool holds more; a separate limit for speculation off is planned in the front end.
- Measure InferGround on the mixed-load method (`perf.mix`) so that the [competitors' mixed-load table](#35-mixed-load-of-the-competitors) has our own row.
- With speculation on, TTFT p50 at C16 and C64 is about 22% above speculation off ([low concurrency](#22-low-concurrency-c1--c16--c64)); find where the first token's extra time goes.
- At C1, vLLM's TPOT is lower than ours ([where a competitor is better](#34-comparison)); piece 3 is aimed at this.
