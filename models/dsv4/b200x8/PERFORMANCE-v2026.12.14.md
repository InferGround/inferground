# DeepSeek-V4-Pro on 8×B200: performance

This page records the measured performance of InferGround 2026.12.14 serving DeepSeek-V4-Pro on 8×B200 nodes, what changed since 2026.12.7 and what each change was measured to do, how the release compares with the other serving engines, and how far it is from the hardware limit.

Two nodes of the same type were used: node A and node B (same hardware, driver and CUDA version). Every table says which node its numbers come from. Every comparison uses numbers from one node only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on the node. Numbers that were not measured are marked "not measured". Results that 2026.12.14 did not measure again are those of [2026.12.7's page](PERFORMANCE-v2026.12.7.md), and are marked as such.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.14 |
| Hardware | 1 node, 8× NVIDIA B200 connected by NVLink 5 (node A and node B are two such nodes) |
| Driver / CUDA | NVIDIA driver 580.159.04 (CUDA 13.0) |
| Model | `deepseek-ai/DeepSeek-V4-Pro`, the FP8 checkpoint with its MTP layer (61 layers, hidden 7,168; 384 routed experts with top-6 plus 1 shared expert per MoE layer; compressed sparse attention: 30 layers compress keys 4:1 and select 1,024 of them with an indexer, 31 layers compress 128:1, every layer adds a 128-token sliding window; 1 NextN layer for multi-token prediction) |
| Weights as executed | as in 2026.12.7: routed experts in MXFP4 (as shipped), FP8 activations in decode (W4A8) and MXFP4 activations in prefill steps of whole 8,192-token prompts (W4A4); attention projections, the indexer query projection and the shared experts in FP8 (block-scaled); compressors, the indexer weight projection, the router and the LM head in BF16 |
| KV cache | FP8, 584 B per token per layer (448 B FP8 latent, 64 B BF16 RoPE part, 8 B scales), plus 132 B per compressed token for the indexer keys of the 4:1 layers |
| Parallel layout | data-parallel attention on 8 GPUs + expert parallelism over 8 GPUs (DP8 + EP8), up to 32 running sequences per GPU |

Defaults of the release (what `inferground serve` uses when no flag is given); the rows marked **new** changed since 2026.12.7 ([changes since 2026.12.7](#26-changes-since-2026127)):

| Setting | Default |
|---|---|
| Speculative decoding | MTP with the checkpoint's NextN layer, 1 draft token, on. `--disable-speculative-decoding` turns it off |
| Context limit | 1,048,576 tokens per request (prompt and output). Requests within 9,472 positions run in the short geometry the official recipe uses; for longer ones each GPU sets aside a long-context KV region. See [Long context](../../../docs/en/quickstart-dsv4pro.md#long-context) |
| Prefill | a whole 8,192-token prompt is one GPU's whole step; other prompts share variable steps of up to 2,048 rows per GPU (1,024 with the prefix cache on) |
| Prefill and decode | never in the same step: a prefill step pauses decode on every GPU |
| **new** Waves of whole prompts | when a wave of whole 8,192-token prompts arrives at once, the server decodes 4 passes after every 8 prefill passes of the wave instead of prefilling the whole wave first (`[scheduler] full_wave_decode_every = 8`, `full_wave_decode_passes = 4`; `full_wave_decode_every = 0` restores 2026.12.7's behaviour) |
| **new** Scheduler paths that leave results unchanged | `[scheduler] sampling_fanout`, `varlen_layer_no_sync`, `prebuild_slots` and `bonus_from_graph`, each `true` (setting one to `false` turns it off alone) |
| Prefix cache | off |
| **new** Long prefix cache | on, where it applies: with the prefix cache on and a long-context region, the prefix cache keeps a long request's whole context instead of its first 9,472 positions (`[scheduler] long_prefix_cache`; about 6.7 GiB more device memory per GPU at the default context limit) |
| Host and disk KV cache tiers | off |

Every InferGround number on this page comes from `inferground serve --model-path <weights> --host 127.0.0.1 --port <port>` of the 2026.12.14 release build, with no environment variable and no `--config` file, unless a row says otherwise. **Context limit of the measurements:** the 2026.12.14 rows ran at the default context limit of 1,048,576 tokens, so each GPU set aside its long-context KV region; the official prompts and the accuracy items other than LongBench v2 fit in the 9,472 positions of the short geometry. 2026.12.7's figures, and SGLang's official figure in [3](#3-competitors), were measured at a context limit of 9,472 (`--max-model-len 9472`, `--context-length 9472`), with no long-context region. **Prefix cache of the measurements:** off for the official throughput (the default); the test kit turns it on (`[scheduler] prefix_cache = true`) for the accuracy, correctness and multi-turn suites, as each section says.

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`, as in 2026.12.7. Each request has an 8,192-token prompt from the ShareGPT-derived official set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256. Each run starts with 64 untimed warmup requests and a prefix-cache flush.

Node A, 2026-12-12: the release build (commit `436055eeb`), three server starts with one measured run each, at the default context limit (1,048,576; 2026.12.7's runs used 9,472, see [1](#1-version-and-setup)). All 512 requests of every run completed, none short.

| Metric | 2026.12.14 | 2026.12.7 (same node, same method) | Change |
|---|---|---|---|
| Output throughput, tok/s (mean of three runs) | **8,494.3** | 8,460.0 | **+0.4%** |
| The three runs, tok/s | 8,452.4 / 8,515.1 / 8,515.4 (spread 0.7%) | 8,532.6 / 8,511.4 / 8,335.9 (spread 2.3%) | — |
| TTFT p50 / p90, s | 3.46 / 13.05 | 8.05 / 14.45 | −57% / −10% |
| TPOT p50 / p90, ms | 26.4 / 28.7 | 22.0 / 28.1 | +20% / +2% |

- The 2026.12.7 column is 2026.12.7's final release build on node A, three runs ([2026.12.7, 2.1](PERFORMANCE-v2026.12.7.md#21-official-throughput-c256)); its TTFT and TPOT are those of the release candidate's three runs on the same node, the only latencies that page records for node A.
- The 2026.12.14 TTFT and TPOT are the means of the three runs' percentiles (TTFT p50 3.45–3.46 s, TPOT p50 26.3–26.4 ms in every run).
- **Where the change comes from.** Two default changes act on this method, in opposite directions ([changes since 2026.12.7](#26-changes-since-2026127)): the scheduler paths add about +1.8% (measured on node B), and decoding inside a wave of whole prompts gives up about 1% of throughput for a first token about 4.5 s sooner at the median. Together they predict about +0.8%; the measured +0.4% is within the spread of the runs. Throughput is level with 2026.12.7; the change a client sees is the first token: TTFT p50 8.05 → 3.46 s, paid for with TPOT p50 22.0 → 26.4 ms, since the wave's remaining prefill passes now interrupt the decode of the requests that already started.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release (nor on 2026.12.7).

### 2.3 Mixed load

Not measured again with the release build. The default changes were measured on this method against the build without them ([changes since 2026.12.7](#26-changes-since-2026127)): soak_mix +4.58% and a further +0.79%, the other four profiles +1.8–4.7%. 2026.12.7's figures: [2026.12.7, 2.3](PERFORMANCE-v2026.12.7.md#23-mixed-load).

**Multi-turn conversations with the prefix cache on (`cache.multi_turn`).** The prefix cache is off by default ([1](#1-version-and-setup)); this run launches the release build with `[scheduler] prefix_cache = true` at the default context limit. 256 conversations, 16 in flight at a time; each turn sends the previous turn's prompt and reply plus the next user message, with replies of 128 tokens. The hit ratio is the share of each turn's previous prompt, in whole 256-token pages, served from the cache (the reply is not counted, since it can tokenize differently inside the chat template); it is capped at 1. Node A, 2026-12-12, one run:

| Turns | Failed turns | Hit ratio (gate ≥ 0.8) | Prompt tokens per second | Wall time |
|---:|---:|---:|---:|---:|
| 1,257 | 0 | 1.00 | 2,930.8 | 174.0 s |

Over the run, the cached tokens covered all of those pages. Not measured on 2026.12.7.

### 2.4 Accuracy and correctness

Node A, 2026-12-12, the release build at the default context limit, with the prefix cache on (the test kit turns it on for these suites; it is off by default). 2026.12.7 ran them at a context limit of 9,472 with its defaults. The reference engine ran the same requests (SGLang at a context length of 9,472, and 131,072 for LongBench v2); every suite uses greedy decoding with reasoning off and up to 4,096 output tokens, one run each. The judgement compares our accuracy with SGLang 0.5.23's on the same items; |z| ≤ 2 passes.

| Suite | Items | InferGround | SGLang | z vs SGLang |
|---|---|---|---|---|
| GSM8K | 1,319 | 0.955 | 0.952 | 0.28 |
| GPQA Diamond | 198 | 0.753 | 0.732 | 0.46 |
| MMLU-Pro (1,400-item subset) | 1,400 | 0.831 | 0.825 | 0.45 |
| LongBench v2 (178 of the 180 items of its short set; the 2 longest, over 500,000 characters, left out) | 178 | 0.601 | 0.584 | 0.32 |

- No request failed. Replies cut at the token limit: GPQA Diamond 1 of 198 (SGLang 1 of 198), GSM8K, MMLU-Pro and LongBench v2 none (SGLang: MMLU-Pro 1 of 1,400). No reply looped.
- LongBench v2 runs for the first time on this page: its prompts (up to about 102,000 tokens) need the long-context region, which 2026.12.7's measurements at 9,472 did not have.

**API.** Not run again on the release build; 2026.12.7's results: [2026.12.7, 2.4](PERFORMANCE-v2026.12.7.md#24-accuracy).

**Correctness.** `correctness` suite, node A, the release build at the default context limit with the prefix cache on, against SGLang 0.5.23's reference outputs on the same prompts. All cases pass.

| Case | Result | Judgement |
|---|---|---|
| Raw completion, greedy, 504 prompts | 489 identical to SGLang (97.0%); two of our own runs: 492 identical (97.6%) | pass (≥ 0.96) |
| Chat, greedy, 510 prompts | first difference from SGLang at character 61 (median), vLLM 0.34.0's at character 63 (one-sided Mann-Whitney p = 0.62); 3.1% of outputs identical to SGLang's | pass |
| Chat self-consistency (two runs of the same prompts) | release defaults (prefix cache off): 79.5% identical, mean of three runs (69.0 / 86.3 / 83.3%); 2026.12.7's build, same launch: 74.9% (76.9 / 75.1 / 72.8%); this suite's launch with the prefix cache on: 54.0% (53.7 / 59.0 / 49.2%; first difference at character 514 at the median in the first). SGLang 0.5.23's two runs: 7.1%, vLLM 0.34.0's: 4.5% | report only |
| Logprobs on the common prefix | mean absolute error 0.046 against SGLang, top-1 token match 99.4% | pass (≤ 0.05, ≥ 0.98) |
| Sampling (5 cases) | distribution against SGLang p = 0.017 after Bonferroni correction; no top-k, top-p or min-p violation (min-p: 8,192 positions); at temperature 0.8, 64 of 64 outputs differ from greedy | pass |
| Stop tokens | every reply that should end at its stop token does | pass |
| Speculative decoding on against off | raw-completion greedy outputs identical for 490 of 504 prompts | pass (≥ 0.96) |
| Cache equivalence: device, host and disk tiers (prefix cache on; host tier 512 GB for the host and disk cases) | 64 of 64 prompts hit the cache in each case; agreement with the uncached outputs 0.906 / 0.922 / 0.906 against the engine's own run-to-run 0.922 / 0.922 / 0.938; on cache hits, logprob argmax equal on 32 of 32 | pass |

- **Chat self-consistency** is reported, not judged: decode is not bitwise reproducible across batch compositions (the profile turns the batch-invariance case off for this model), and under chat formatting long outputs part on near-tied tokens. Node A, 2026-12-12, 510 prompts per run: the two launches with the prefix cache off ran three times each, interleaved; the cache-on launch ran twice more after this suite's run above. The release defaults match 2026.12.7: the two ranges overlap. The suite's launch with the prefix cache on lowers the figure. Its two extra runs reused no cached tokens, so the drop does not come from reused KV pages but from something else that launch changes, such as prefill steps of up to 1,024 rows instead of 2,048 ([1](#1-version-and-setup)); it was not isolated further. A single run moves by up to 17 points (69.0% to 86.3% for the same build and launch), so one run, such as the 77.5% on 2026.12.7's page (2026-12-02, node B), is not a reliable figure. The raw-completion path, which is judged, is stable in every launch: 488–492 of 504 identical between two runs, 489–493 of 504 identical to SGLang.
- **Cache equivalence** now runs: the suite launches these cases with the prefix cache on. In 2026.12.7 they ran on the default launch (prefix cache off) and found no hits.

**Lifecycle.** `robust.lifecycle` on the default launch and on the agent launch (prefix cache on), and `robust.pressure` (prefix cache on, a small long-context region), node A, release build: all pass.

### 2.5 Long context (up to 1M tokens)

Not measured again for speed; 2026.12.7's figures: [2026.12.7, 2.5](PERFORMANCE-v2026.12.7.md#25-long-context-up-to-1m-tokens). Two faults of the long-context region are fixed in this release ([changes since 2026.12.7](#26-changes-since-2026127)).

### 2.6 Changes since 2026.12.7

**Defaults that change speed.**

| Change | Default | Measured effect | Outputs |
|---|---|---|---|
| Sampling draws fanned out over side streams (`sampling_fanout`), relaxed drains between queued variable-length layers (`varlen_layer_no_sync`), slots of wide steps built ahead (`prebuild_slots`) | on | Node B, four runs each way, alternated: official 8,435.1 → 8,589.5 tok/s (**+1.83%**); soak_mix 8,554.6 → 8,946.8 tok/s (**+4.58%**, each of the four pairs +4.25% to +5.38%); greedy +1.8%, t07 +4.7%, schema10 +2.2%, disconnect5 +2.0%; soak_mix p90 latency lower for all five request kinds. Steady decode step p50 −1.21 ms, prefill step p50 −11.7 ms. A prefill delay change measured in the same runs stays off | bitwise identical: every result is checked on 8 GPUs by a shadow comparison (0 differences), and 16 single-request greedy outputs are identical in all 28 pairs |
| The bonus token taken from the decode graph (`bonus_from_graph`) | on | Node B, four runs each way, alternated, on top of the row above: soak_mix 8,890.4 → 8,960.3 tok/s (**+0.79%**, each pair +0.48% to +0.92%); steady decode step p50 −0.38 to −0.44 ms; official unchanged (one low run of the build without it makes the mean read +0.42%; without that run 0.9985×) | bitwise identical (shadow comparison, 4,192 checks, 0 differences) |
| Decode passes inside a wave of whole prompts (`full_wave_decode_every = 8`, `full_wave_decode_passes = 4`) | on | Node A, official method: TTFT p50 7.96 → **3.46 s**, TPOT p50 21.7 → 26.3 ms, output throughput 8,595 → 8,506 tok/s (**−1.0%**). The new figures are the mean of two server starts; the previous behaviour's figures come from one earlier run on the same node | unchanged in kind: the schedule changes, not the arithmetic |
| Faster switch between the decode and full-prefill weight layouts | always | Each switch converts every layer's routed weights and attention projections in place; the new kernels move the same bytes with fewer passes and drain the device once per step instead of twice per layout. Under the wave rule above, one official run switches about 12 times instead of about 4; in the node A probe before these kernels, the 8 extra round trips cost about 0.8 s of the window, most of that rule's throughput cost. Not measured on its own: its effect is inside the release's official figure ([2.1](#21-official-throughput-c256)) | bitwise identical: the bytes are unchanged; the start-up self-checks run the kernels in use, and `IG_PRO_LAYOUT_SWITCH_VERIFY=1` also runs the previous and the new switch over every layer in both directions and requires the same digest |

How the wave rule was chosen (node A, official method, one run each, 2026.12.7 behaviour 7.90 s TTFT p50): decoding after every 8, 4, 2 or 1 prefill passes of a wave gave TTFT p50 7.50, 5.13, 2.74 and 3.01 s for −0.8%, −2.3%, −5.0% and −10.3% of throughput. Each extra switch between prefill and decode costs about 110 ms (the weight layout switch in both directions and the restart of the decode graph). Decoding 4 passes after every 8 prefill passes groups the wave's first tokens: TTFT p50 3.45 s for −1.3% in that probe; 6 passes gave −1.5%.

**Defaults that change memory or what is cached.**

| Change | Default | Effect |
|---|---|---|
| Long prefix cache (`long_prefix_cache`) | on where it applies (prefix cache on and a long-context region; the prefix cache itself stays off by default) | The next turn of a long conversation starts from where the last one ended instead of prefilling its context again; with the host tier (`--kv-host-cache-size`) those pages are backed up and loaded back too. About 6.7 GiB more device memory per GPU at the default context limit. With the defaults (prefix cache off) nothing changes |

**Fixes.**

| Fix | Effect on speed |
|---|---|
| A step that the short KV region cannot hold while host copies are in flight is refused and retried instead of stopping a worker | none on the measured methods (they run with the host tier off) |
| Cancelling a request after admission and before its first prefill chunk, and pausing a request whose prefill had not finished when the long-context region ran short, no longer stop the server (both present in 2026.12.7) | none |
| With the prefix cache on, prompts around 9,472 tokens and long requests that finished or were cancelled no longer stop the server | none with the defaults |
| The token that ends an answer (end of sequence or a `stop_token_ids` entry) counts as output, as in SGLang and vLLM; tokens speculation produced past a stop string no longer count | none on the official method (`ignore_eos`); `usage.completion_tokens` is one higher for an answer that ends with such a token |
| `ignore_eos` with structured output or a constrained tool call ends with `stop` when the grammar ends | none on the measured methods |

## 3. Competitors

The other engines were not measured again for this release. Their configurations and full results are on [2026.12.7's page](PERFORMANCE-v2026.12.7.md#3-competitors).

**Official throughput, same node as 2.1 (node A).** SGLang 0.5.23 (commit `297e54fd`) with the recipe of [2026.12.7, 3.3](PERFORMANCE-v2026.12.7.md#33-sglang), two server starts alternated with InferGround on 2026-11-24: 7,482.4 and 7,465.6 tok/s, mean **7,474.0**. vLLM and TensorRT-LLM were not measured on node A.

| Engine | Output throughput, tok/s (node A) | InferGround 2026.12.14 over it |
|---|---|---|
| InferGround 2026.12.14 (2026-12-12, three runs, [2.1](#21-official-throughput-c256)) | 8,494.3 | — |
| SGLang 0.5.23 (2026-11-24, two runs) | 7,474.0 | **1.137×** |

The two engines were measured 18 days apart on the same node, not alternated, InferGround at its default context limit (with the long-context region) and SGLang at 9,472. 2026.12.7 on this node (8,460.0, at 9,472) over the same SGLang figure was 1.132×.

**Node B, 2026-12-02, compared with 2026.12.7 only.** InferGround 2026.12.7 8,468.0, vLLM 0.34.0 5,843.3, SGLang 0.5.23 7,430.2, TensorRT-LLM 1.3.0 7,194.5 tok/s, each the mean of two runs ([2026.12.7, 3.5](PERFORMANCE-v2026.12.7.md#35-comparison)). These come from another node and are not compared with 2026.12.14's figures.

**Mixed load.** Not measured again; 2026.12.7's comparison: [2026.12.7, 3.5](PERFORMANCE-v2026.12.7.md#35-comparison).

## 4. How to reproduce

As in [2026.12.7, 4](PERFORMANCE-v2026.12.7.md#4-how-to-reproduce), with the 2026.12.14 build. To measure 2026.12.7's behaviour for the wave rule with this build, pass a `--config` file with `[scheduler] full_wave_decode_every = 0`.

## 5. Distance to the hardware limit

### 5.1 Attainable bound

As in 2026.12.7, the attainable bound is the measured throughput plus the expected gains of the work still open. The work list was re-priced on 2026-12-09 against a build with this release's scheduler paths (node B, official method, 61.16 s window: 64 prefill steps of 481 ms at the median, 1,023 full decode steps of 28.4 ms, a 0.67 s tail). Each row's own estimate is discounted by how well estimates of its kind came true in the measured changes of the release cycle: 0.6–1.0 for a change measured on the GPU, 0.4–0.8 for a replay or benchmark upper bound, 0.4–0.7 for a profile estimate on the critical path, 0.15–0.45 for a profile estimate from kernel time or a cost model.

| | Official throughput, node A |
|---|---|
| Release, measured (default context limit) | 8,494.3 tok/s ([2.1](#21-official-throughput-c256)) |
| Gain of the open work (low / middle / high) | +0.8% / +2.4% / +4.7% |
| Attainable bound | 8,560 / 8,700 / 8,890 tok/s |
| Release, share of the bound | 99.2% / 97.7% / 95.5% |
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

- **Smaller than 2026.12.7's +5.8–13.7%.** That range was the rows' own estimates; this one is discounted as above. Three rows left the list: decode fused attention (row 7) saved −0.01 to +0.17 ms per step on the critical path when built, since the C4 layers' query path was hidden under the indexer chain and fusing moved it onto the critical path; prefill host gaps (row 8) have no block that can be moved ahead (8.8–9.1 ms idle per step, the largest single gap 1.3–1.7 ms); the MegaMoE protocol (row 5) needs a branch of the DeepGEMM kernel, which is not planned. The scheduler paths of this release are in the starting point.
- **The wave rule.** The 2026-12-09 window predates decoding inside waves. Under it the official window is 61.7 s (2.1, mean of three runs) and switches between the prefill and decode weight layouts about 12 times instead of about 4. The row gains above are fractions of the 2026-12-09 window, applied to this release's throughput; the window was not profiled again.
- **Not in the bound**, as in 2026.12.7: work that changes the release's data types or its single draft token. FP4 × FP4 prefill projections (+5.8% measured, with an accuracy loss); FP4 attention projection weights with FP8 activations (wo_b alone +3.8% measured, code-continuation edit similarity −0.35 points); deeper MTP with two chained drafts (a replay of real outputs gives 0.4–4.0% after discounting; SGLang with two and three drafts measured −4% and −9% on this method).
- **Why the room is small.** Decode is bound by weight reads: a full decode step takes 1.46 times the time to read every GPU's weights once (19.5 ms). Prefill runs at the power cap, 1.68 times its compute time under the cap (about 286 ms). Both gaps are many small pieces: the MegaMoE protocol, bytes in flight, chains of latency-bound small kernels, the expert-parallel exchange and the wait for the slowest-clocked GPU ([2026.12.7, 5.2](PERFORMANCE-v2026.12.7.md#52-where-the-time-goes)).
- **soak_mix** was not measured again on the release build ([2.3](#23-mixed-load)), so its bound is not recomputed.

### 5.2 Theoretical bound

For reference only: unchanged from 2026.12.7, since it depends only on the hardware and the model: 31.4 s for the official window, 16,700 tok/s ([2026.12.7, 5.1](PERFORMANCE-v2026.12.7.md#51-attainable-bound)). The release reaches 51% of it.

## 6. Next optimizations

The open work is the table of [5.1](#51-attainable-bound), ordered by its middle gain on the official method. Each row's basis, size and confidence are in [2026.12.7, 6](PERFORMANCE-v2026.12.7.md#6-next-optimizations) under the same row number; 5.1 says which rows left the list and why. The leading items: replicating the hottest experts (+0.30% to +1.23%), fusing decode small kernels (+0.17% to +1.19%), issuing the next decode step before the host has the previous step's results (+0.14% to +0.52%) and a new kernel structure for decode dense GEMMs (+0.09% to +0.59%). All rows together: +0.8% to +4.7%, +2.4% in the middle.

Under mixed load the largest item of 2026.12.7's list, prefill steps that no longer pause decode (row 1), is still open. Its estimate and the list's soak_mix gains (+19% to +61% in 2026.12.7) were not priced again: this release's defaults already raised soak_mix by 4.58% and then 0.79% ([2.6](#26-changes-since-2026127)), and the release build was not profiled under mixed load ([2.3](#23-mixed-load)).
