# MiMo-V2.6-Flash on 8×B200: performance

This page records the measured performance of InferGround 2026.12.21 serving MiMo-V2.6-Flash on
8×B200 nodes, the best configurations and results of the other serving engines on the same nodes
with the same test methods, how far the release is from the hardware limit, and what we plan to
do next.

2026.12.21 is the first release with MiMo-V2.6-Flash, so there is no earlier release to compare
with: where the pages of other models put the previous release next to this one, this page says
"first release".

Every table says which node its numbers come from, and every comparison uses numbers from one
node only. Two nodes of the same build were used, node A and node B (8× B200 each). Accuracy scores do not depend on the node. Numbers that were not measured are marked
"not measured".

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.21 (`8d6a9ec57`). The results in 2.1 and 3.3 were measured on the release-candidate build of `da7f1e3d9`, at its defaults unless a table says otherwise; 2.3 and 2.4 say which builds they used. The release build itself was run once with the official method (2.1) |
| Hardware | 1 node, 8× NVIDIA B200 connected by NVLink 5 |
| Driver / CUDA | 580.159.04 (CUDA 13.0) on both nodes |
| Model | `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` (48 layers, hidden 4,096; 9 global-attention layers and 39 sliding-window layers with a 128-token window; layer 0 has a dense FFN, the other 47 have 256 routed experts with top-8; 3 MTP draft heads; context 1,048,576 tokens). The checkpoint's vision and audio encoders are not served in this release |
| Weights as executed | As the checkpoint stores them, with SGLang 0.5.23's load-time transforms on B200: the routed experts in MXFP4 (4-bit values, one power-of-two scale per 32), run by FlashInfer's TensorRT-LLM MXFP4 MoE kernels; the projections stored in FP8 (QKV, and the dense FFN of layer 0 and of the MTP layers) in block-scaled FP8 (128×128 blocks), requantized to power-of-two block scales for DeepGEMM; the attention output projections, the router, the MTP layers' input projection, the embedding and the output head in BF16 |
| KV cache | BF16: 2,560 bytes per token in each global-attention layer (4 KV heads, 192 key and 128 value dimensions) and 5,120 bytes per token in each sliding-window layer (8 KV heads); 23,040 bytes per token over the 9 global-attention layers. Each GPU's global-attention pool holds 1,048,576 tokens |
| Parallel layout | data-parallel attention on 8 GPUs + expert parallelism over 8 GPUs (DP8 + EP8), with layer 0's dense FFN on each GPU for its own rows; up to 32 running requests per GPU |

Defaults of the release (what `inferground serve` uses when no flag is given):

| Setting | Default |
|---|---|
| Speculative decoding | MTP with the checkpoint's 3 draft heads (3 draft tokens per step), on (`--disable-speculative-decoding` or `[scheduler] mtp = false` turns it off) |
| Context limit | 1,048,576 tokens per request; with MTP on, prompt plus `max_tokens` may be at most 1,048,572 |
| Scheduling | prefill first, as SGLang 0.5.23 per data-parallel rank: a GPU holding a prompt to prefill runs a prompt step, at most 2,048 prompt tokens per GPU per step |
| Prefill-decode interval | 0 (`[scheduler] prefill_decode_interval`, SGLang's `--prefill-decode-interval`; 32 is a manual option, see [mixed load](#23-mixed-load)) |
| Prefix cache | off (`[scheduler] prefix_cache = true` turns it on; GPU memory only, no host or disk tier in this release) |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. Each request has an 8,192-token prompt from the ShareGPT-derived official
set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256.
Each run starts with 64 untimed warmup requests and a prefix-cache flush.

**2026.12.21 defaults.** Node A, 2026-12-16 and 2026-12-19. MTP on, prefill-decode interval 0, prefix
cache off. Two server starts, one run each, alternating with SGLang's (InferGround, SGLang,
InferGround, SGLang; SGLang with MTP, see 3.2). The page's figure is the mean of the two runs; there is
no previous release to compare with (first release).

| Run | Date | Output tok/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---|---:|---:|---:|
| 1 | 2026-12-16 | 12,230.9 | 5.51 / 11.12 | 13.97 / 20.29 |
| 2 | 2026-12-19 | 12,555.2 | 5.46 / 11.04 | 13.70 / 19.58 |
| **Mean** | | **12,393** | | |

The mean MTP acceptance length was 3.95 tokens per step in both runs (3.948 and 3.952). The two runs
differ by 2.6%; testkit's host guard reported `ok` for all four runs (two of each engine).

**The release build.** The release build `8d6a9ec57` was run once with the same method at its
defaults, on node B: 12,541.7 tok/s.

**Decode-heavy shape.** `perf.official` with 512 prompts of 1,024 tokens from ShareGPT (corpus
`sharegpt-1k-mimo26f`), 8,192 output tokens each (`ignore_eos`), closed loop at concurrency 256, 64
untimed warmup requests and a prefix-cache flush. Node B, 2026-12-16, the release-candidate build at its defaults.
Two server starts, one run each, alternating with SGLang's (SGLang with MTP and layer 0's dense FFN at
TP 1, the best of the four SGLang configurations measured on this shape):

| Run | Output tok/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---:|---:|---:|
| 1 | 36,360.7 | 0.549 / 1.307 | 6.16 / 6.53 |
| 2 | 36,866.6 | 0.562 / 1.350 | 6.13 / 6.41 |
| **Mean** | **36,614** | | |

**Long agent conversations, prefix cache on.** The test kit's `perf.agent` replay (the AgentX corpus of
recorded coding-agent sessions, prompts that grow turn by turn and reuse most of their prefix) at
concurrency 256, with a 900 s measurement window after the harness's warm-up. Node B, 2026-12-17, one run
of the release-candidate build at its defaults plus `[scheduler] prefix_cache = true` (GPU memory only):

| Total tok/s | Output tok/s | TTFT p50 / p90, s | Prompt tokens served from the cache | Requests | Failed |
|---:|---:|---:|---:|---:|---:|
| 53,025.7 | 389.7 | 4.23 / 208.9 | 32.9% | 631 | 0 |

This is 0.54× SGLang on the same node (3.3), which keeps the conversations' prefixes in a host-memory
tier that this release does not have: the sessions' prefixes do not fit the 1,048,576 tokens of each
GPU's pool, so two thirds of the prompt tokens are computed instead of read from the cache. A larger
GPU pool and a host-memory tier are planned for the next release, 2026.12.28 (see 6).

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured for this release.

### 2.3 Mixed load

Method: `perf.mix`, the soak phase (`soak_mix`: chat, long documents, tools and structured output,
with disconnecting clients), a closed loop at concurrency 256: 45 s of warm-up, a 180 s measurement
window, then up to 60 s for the requests in flight to finish. The prefix cache is off on both engines.
Node A, 2026-12-15, on builds with the MiMo-V2.6-Flash code of the release candidate of 2.1 (one of them
with another default interval) and an earlier version of the shared framework; MTP and the interval were set
explicitly for each configuration. Each configuration had two server starts, alternating with the other interval
(interval 0, interval 32, interval 0, interval 32). Throughput and TTFT are the means of the two starts;
TPOT is computed from the request records (time after the first token over the output tokens after it)
of the requests that started in the window.

| Configuration | Output throughput, tok/s | TTFT p50 / p90, s | TPOT p50 / p90, ms |
|---|---|---|---|
| **2026.12.21 defaults (MTP on, interval 0)** | **13,966.5** | 0.064 / 0.089 | 18.3 / 24.9 |
| MTP on, interval 32 | 13,403.6 | 1.517 / 3.634 | 11.5 / 15.5 |
| MTP off, interval 0 | 10,946.4 | 0.044 / 0.053 | 23.2 / 24.3 |
| MTP off, interval 32 | 13,116.3 | 0.120 / 0.699 | 18.0 / 18.6 |

The default interval is 0. With MTP on, interval 32 makes each request's decoding faster (TPOT p50
11.5 against 18.3 ms) but holds new prompts back: TTFT p90 rises from 0.089 s to 3.634 s, fewer
requests finish in the closed loop, and throughput falls by 4.0%. With MTP off, interval 32 raises
throughput by 19.8% at a TTFT p90 of 0.699 s instead of 0.053 s; set
`[scheduler] prefill_decode_interval = 32` when running without MTP under a mixed load.

### 2.4 Accuracy

Method: testkit's accuracy suite, scored against SGLang 0.5.23's answers to the same questions with the
same decoding (testkit's recorded reference). Node A, 2026-12-14 and 2026-12-15, a pre-release build
(`e7534e3b7`) with MTP off (its default then) and the prefix cache on, as testkit launches the server for
this suite. The release defaults (MTP on) were not run through the accuracy suite for this release.

| Benchmark | Questions | Decoding | InferGround | SGLang 0.5.23 | Difference (z) |
|---|---:|---|---:|---:|---:|
| GSM8K | 1,319 | greedy | 0.8878 | 0.8650 | +0.0227 (1.78) |
| GPQA Diamond | 198 | sampled, temperature 1.0, top-p 0.95 | 0.6515 | 0.6667 | −0.0152 (0.32) |
| MMLU-Pro | 1,400 | sampled, temperature 1.0, top-p 0.95 | 0.6743 | 0.6843 | −0.0100 (0.57) |

All three are within the suite's two-sided gate (|z| at most 2). MMMU needs the vision encoder, which
this release does not serve, and was skipped.

Correctness at the defaults: on node A, 2026-12-15, a build with the release candidate's MiMo-V2.6-Flash
code (MTP on, interval 0) ran testkit's greedy-agreement test, 510 greedy outputs compared with SGLang's
token by token. The first token where they differ lies at p10 / p50 / p90 = 9 / 93 / 330, against
11 / 98 / 327 between two SGLang runs (at concurrency 1 and 32); a one-sided Mann-Whitney test for "ours
differ earlier" gives p = 0.46. Per-token log-probabilities were not compared with SGLang's for this
release.

### 2.5 Changes since the previous release

First release.

### 2.6 Long-run stability

The 6-hour soak of this build is in progress; its result will be published on the next release's performance page.

## 3. Competitors

### 3.1 Which engines support MiMo-V2.6-Flash

| Engine | Supports MiMo-V2.6-Flash | Evidence |
|---|---|---|
| SGLang | yes | 0.5.23 serves `MiMoV2ForCausalLM`; the model card recommends SGLang and links its [MiMo cookbook](https://docs.sglang.io/cookbook/autoregressive/Xiaomi/MiMo-V2.5) |
| vLLM | yes | the model card's [vLLM recipe](https://recipes.vllm.ai/XiaomiMiMo/MiMo-V2.5); vLLM 0.32.0 started this checkpoint in DP8 + EP8, with and without MTP, and answered our smoke requests. Its throughput was not measured for this release |
| TensorRT-LLM | not checked for this release | |

### 3.2 SGLang

- Version: SGLang 0.5.23. SGLang 1.0.0 (published 2026-12-01) was not measured for this release; it
  does not contain the MTP loading fix described below. Competitor versions released after
  2026-12-02 00:00 UTC were not tested.
- Layout: data-parallel attention on 8 GPUs + expert parallelism over 8, with layer 0's dense
  FFN at TP 1 (`--moe-dense-tp-size 1`) where a configuration says so.
- MTP: multi-layer EAGLE with 3 steps, top-k 1 and 4 draft tokens. In this layout SGLang 0.5.23's
  MTP draft loader stops with a shape error on MiMo-V2.6-Flash; every MTP run on this page applies the
  loading hunks of upstream pull request #45939 (merged only into SGLang's `sglang-miles` branches),
  which do not touch the target model's path.
- Configurations measured (each value is one server start):

| Configuration | C256, tok/s | Mixed load (soak), tok/s |
|---|---|---|
| MTP (node A) | 8,701.0 and 9,252.1 | not measured |
| MTP, layer 0's dense FFN at TP 1, decode-heavy shape of 2.1 (node B) | 34,554.4 and 35,249.4 | not measured |
| No speculation, layer 0's dense FFN at TP 1, radix cache off, token-count load balancing over the data-parallel ranks (`--load-balance-method total_tokens`), prefill-decode interval 32 (node A, 2026-12-15) | not measured | 12,244.7 |
| The same at prefill-decode interval 0 | not measured | 2,881.2 |
| The same at prefill-decode interval 0 with `--enable-prefill-delayer` | not measured | 8,040.6 |
| Long agent conversations (2.1, node B): no speculation, prefix cache on, a GPU pool of 1,061,120 global-attention tokens per GPU (`--mem-fraction-static 0.72 --swa-full-tokens-ratio 0.37`), HiCache host-memory tier at twice the GPU pool (write-back), shortest-prefill-first scheduling with prefill-decode interval 128, `sglang-router` cache-aware routing | 97,805.5 total tok/s (one start, 2026-12-16) | not measured |

Configurations that did not run:

- **FP8 KV cache (`--kv-cache-dtype fp8_e4m3`).** The server starts, then fails on its first
  prompt: SGLang 0.5.23 picks its FA4 attention backend for MiMo-V2.6-Flash on B200 and, in
  prompt steps on FA4, does not convert the queries to the KV cache's FP8 type, so FA4 stops with
  `q.dtype torch.bfloat16 != k.dtype torch.float8_e4m3fn`. The KV cache stays in BF16 in every
  SGLang configuration on this page.

### 3.3 Comparison

Ratios are InferGround over the competitor for throughput, and the competitor over InferGround
for TTFT and TPOT, so above 1× means InferGround is better. Both engines run data-parallel
attention on 8 GPUs + expert parallelism over 8 (DP8 + EP8).

| Metric | InferGround | SGLang | vs SGLang |
|---|---|---|---|
| Official throughput (C256), tok/s, mean of two pairs (node A) | 12,393 | 8,977 | **1.38×** |
| Official C256 TTFT p50 / p90, s (node A, both runs) | 5.46–5.51 / 11.04–11.12 | 7.90–8.64 / 14.93–16.04 | 1.45–1.57× / 1.35–1.44× |
| Official C256 TPOT p50 / p90, ms (node A, both runs) | 13.70–13.97 / 19.58–20.29 | 18.64–20.01 / 28.62–30.24 | 1.36–1.43× / 1.46–1.49× |
| Decode-heavy C256, tok/s, mean of two pairs (node B) | 36,614 | 34,902 | **1.05×** |
| Long agent conversations, total tok/s (node B) | 53,025.7 | 97,805.5 | **0.54×** |
| Mixed load (soak), tok/s (node A) | 13,966.5 | 12,244.7 | **1.14×** |
| Mixed load TTFT p50 / p90, s (node A) | 0.064 / 0.089 | 0.810 / 1.874 | 12.6× / 21.1× |

The official C256 pairs, each one server start of each engine on the release-candidate build of `da7f1e3d9` at its
defaults against SGLang with MTP, alternating (InferGround, SGLang, InferGround, SGLang): 12,230.9 against
8,701.0 (1.41×, 2026-12-16) and 12,555.2 against 9,252.1 (1.36×, 2026-12-19). Both engines keep the KV
cache in BF16. The decode-heavy pairs: 36,360.7 against 34,554.4 (1.05×) and 36,866.6 against 35,249.4
(1.05×); TTFT p50 0.549–0.562 s against 1.135–1.266 s.

The mixed-load comparison is InferGround at its defaults (the mean of two starts, 2.3) against the best of
the three SGLang configurations measured on this load (3.2; one start each, all without speculation): 13,966.5
against 12,244.7 tok/s (1.14×), TTFT p90 0.089 against 1.874 s. SGLang with MTP was not measured on this
load.

SGLang is better on long agent conversations: 97,805.5 against 53,025.7 total tok/s (0.54×), TTFT p90
61.4 s against 208.9 s, with 94.4% of prompt tokens served from its cache against 32.9%. The two runs
are not of equal capacity: SGLang keeps the sessions' prefixes in a host-memory tier twice the size of its
GPU pool (about 3.2 million tokens per GPU in all), and this release keeps them in GPU memory only
(1,048,576 tokens per GPU). It is planned to be fixed in the next release, 2026.12.28 (see 6).

SGLang is also better on the mixed load when InferGround runs without MTP at its default interval 0:
10,946.4 against 12,244.7 tok/s (0.89×), with a much lower TTFT (p90 0.053 against 1.874 s). With MTP off
and interval 32, InferGround gives 13,116.3 tok/s (1.07×) at a TTFT p90 of 0.699 s (2.3).

## 4. How to reproduce

Every command runs on one node, with the `testkit` command that `pip install` puts on `PATH`.
Each `--out` directory must be new.

### 4.1 What you need

- **Hardware.** One node with 8× NVIDIA B200 (NVLink 5), driver 580.159.04 or newer with CUDA
  13.0, and no other job on the node while a measurement runs.
- **Weights.** `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` at revision `a4e75e0c97f418be3bca40d6371c3a09638c0b94`. Check the
  download with testkit; it prints the identity every result records:

```
testkit weights-id /path/to/MiMo-V2.6-Flash-MOPD
# 78df50a3db58ae387b78338ad336b05ad2dbfb6b0ce09c3f90a5093e135c07ac
```

- **InferGround.** `./build.sh --model mimo26f --hw b200x8` builds `target/release/inferground`
  and the kernel directory `target/release/inferground-kernels/` next to it
  ([quickstart](../../../docs/en/quickstart-mimo26f.md)).
- **testkit.** `pip install -e 'testkit[corpus]'` from the source tree, Python 3.10 or newer.
- **SGLang.** 0.5.23 from PyPI, in its own Python 3.12 environment:
  `pip install "sglang[diffusion]==0.5.23" --extra-index-url https://download.pytorch.org/whl/cu130`
  (torch 2.14.1+cu130, sglang-kernel 0.4.10, FlashInfer 0.7.2). SGLang compiles some kernels at start-up with the
  CUDA 13.0 toolkit: put its `bin/` on `PATH` and set `CUDA_HOME` to it (the launch commands below do).
  - **For the MTP configurations,** a copy of that environment with the weight-loading hunks of upstream pull
    request [#45939](https://github.com/sgl-project/sglang/pull/45939) applied (commit `7f9426b4e896` on SGLang's
    `sglang-miles-v0.5.23` branch; not on `main`). They change two files of the installed package,
    `sglang/srt/models/mimo_v2.py` (the MTP layer takes the sliding-window q/k/v shard sizes) and
    `sglang/srt/models/mimo_v2_nextn.py` (the draft loader collects the q/k/v scale tensors and resolves them
    after its loop, as the target model's loader does); apply them in the copy's `site-packages` with
    `patch -p1 -d <site-packages>`. One line differs from the commit, because 0.5.23 lacks the parameter: the
    call to `load_mimo_v2_qkv_proj_weight` does not pass `config=self.config`. The pull request's LoRA hooks and
    its files outside the model code are not taken. The target model's path is unchanged.
  - **For the agent load,** sglang-router 0.3.2 as shipped in the image
    `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c` (the PyPI wheel of 0.3.2 is a different build without
    `--connect-timeout-secs`), and the AgentX harness: `bash testkit/jobs/agentx-setup.sh /path/to/agentx`
    (network needed once; it installs `agentx-harness` 1.0.14 and caches the corpus at its pinned revision).

### 4.2 Prepare the official corpus

The C256 method reads the corpus `official-c256-sharegpt-mimo26f` from testkit's data cache: 512 prompts of 8,192 tokens in MiMo-V2.6-Flash's tokenizer, sampled from ShareGPT V3 with seed 42 the way SGLang's `bench_serving` samples its random set. The token ids are not distributed; this command generates them locally from ShareGPT and the `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` tokenizer at revision `a4e75e0c97f4…`, and checks the result against the sha256 in `testkit/data/MANIFEST` (`2aa9cd15bb05020cfe8c7d550f441dc4b9ced6f440074dd7749a45ee2e2b7db5`):

```
testkit data import official-c256-sharegpt-mimo26f --allow-network
```

It needs testkit's corpus extra (`pip install -e 'testkit[corpus]'`, 4.1). Each request asks for 1,024 output tokens with `ignore_eos`, at 256 concurrent requests after 64 warm-up requests, as for the other models.

### 4.3 Measure InferGround

Every InferGround throughput number on this page was recorded with `testkit baseline`: it measures without a pass or fail
against earlier readings and writes `result.json` to the `--out` directory (the reading also goes to
`<out>/baselines`, not into the repository's baseline tree). testkit starts `inferground serve` at the release
defaults, waits until it is ready, runs the case and stops the server, so each command is one server start.

**Official throughput (C256), node A.** One run per start; the page's figure is the mean of two starts,
alternated with SGLang's (InferGround, SGLang, InferGround, SGLang):

```
testkit baseline --model mimo26f --hw b200x8 --suite perf --only perf.official \
    --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
    --launch ./target/release/inferground --model-path /path/to/MiMo-V2.6-Flash-MOPD \
    --ready-timeout 600 --out runs/ig-c256-1
```

**Decode-heavy shape, node B.** The same method on 1,024-token prompts with 8,192 output tokens. The shape comes
from the model profile, so copy `testkit/profiles/models/mimo26f.toml` to `mimo26f-decode.toml` and, in its
`[perf]` table, set `official_corpus = "sharegpt-1k-mimo26f"` and `official_output_len = 8192`. Generate that
corpus once (512 ShareGPT prompts of 1,024 tokens, seed 42, checked against the sha256 in
`testkit/data/MANIFEST.d/mimo26f.toml`, `eb048bafa69b1b0c7e619456a2604d1cf02c4e01ced31bb5691559e7aee57aca`):

```
testkit data import sharegpt-1k-mimo26f --allow-network
```

Then, once per start (two starts, alternated with SGLang's):

```
testkit baseline --model ./mimo26f-decode.toml --hw b200x8 --suite perf --only perf.official \
    --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
    --launch ./target/release/inferground --model-path /path/to/MiMo-V2.6-Flash-MOPD \
    --ready-timeout 600 --out runs/ig-decode-1
```

**Long agent conversations, node B.** `perf.agent` runs the points of the profile's `perf.agent_points`, which
the release profile does not list: copy the profile to `mimo26f-agent.toml` and add
`agent_points = { c256 = 256 }` to its `[perf]` table. testkit launches the server with the profile's
`[cache.on]` (`[scheduler] prefix_cache = true`) for `--only perf.agent`; no configuration file is needed. One
start:

```
testkit baseline --model ./mimo26f-agent.toml --hw b200x8 --suite perf --only perf.agent \
    --set perf.agent_point=c256 --set perf.agent_home=/path/to/agentx \
    --set perf.agent_tokenizer=/path/to/MiMo-V2.6-Flash-MOPD --set perf.agent_host_tier_bytes=0 \
    --engine inferground --engine-version 2026.12.21 --engine-config "release defaults, prefix cache on" \
    --launch ./target/release/inferground --model-path /path/to/MiMo-V2.6-Flash-MOPD \
    --ready-timeout 1800 --out runs/ig-agent-1
```

With the release testkit this command ends in ERROR for InferGround, with the point's numbers still in
`result.json`: since our run, `perf.agent` declares a point unhealthy when fewer than 90% of the follow-up
turns find the previous prompt cached, and in our run 239 of 305 did (78%; SGLang's run 877 of 882). That
share is the cache capacity of this release described in 2.1.

**Mixed load, node A.** `perf.mix`'s `soak_mix` phase alone, at testkit's default setup (256 concurrent
requests, 45 s warm-up, a 180 s window cut into 12 batches, 60 s drain). testkit starts the server with the
prefix cache off for `perf.mix` (the profile's `[perf.mix_cache_off]`) and checks it with
`serve --print-config` before measuring. The phase draws its requests from `prompts-512` (512 chat prompts) and
`conversations-256` (256 multi-turn conversations), both derived from ShareGPT; generate them once:

```
testkit data import prompts-512 conversations-256 --allow-network
```

The release defaults (MTP on, prefill-decode interval 0), one start:

```
testkit baseline --model mimo26f --hw b200x8 --suite perf --only perf.mix --set perf.mix_phases=soak_mix \
    --engine inferground --engine-version 2026.12.21 --engine-config "release defaults" \
    --launch ./target/release/inferground --model-path /path/to/MiMo-V2.6-Flash-MOPD \
    --ready-timeout 600 --out runs/ig-mix-1
```

The other three rows of [mixed load](#23-mixed-load) add a configuration file with the `[scheduler]` keys of
the row; testkit merges the prefix-cache setting into it:

```
printf '[scheduler]\nprefill_decode_interval = 32\n' > mtp-on-i32.toml
printf '[scheduler]\nmtp = false\n' > mtp-off-i0.toml
printf '[scheduler]\nmtp = false\nprefill_decode_interval = 32\n' > mtp-off-i32.toml
```

```
testkit baseline --model mimo26f --hw b200x8 --suite perf --only perf.mix --set perf.mix_phases=soak_mix \
    --engine inferground --engine-version 2026.12.21 --engine-config "MTP off, interval 32" \
    --launch ./target/release/inferground --model-path /path/to/MiMo-V2.6-Flash-MOPD \
    --serve-args "--config mtp-off-i32.toml" --ready-timeout 600 --out runs/ig-mix-off-i32-1
```

Each configuration had two starts, alternating with the other interval of the same MTP setting (2.3).

### 4.4 Measure a competitor

SGLang is recorded the same way: `testkit baseline` starts the server itself from `--launch-cmd` (it fills in
`{port}`), sends the same requests as to InferGround and writes `result.json` and `<out>/baselines`. testkit
splits `--launch-cmd` into words and runs it without a shell, so environment variables go after `env`. The
variables below hold the commands of [SGLang](#32-sglang); `$SGM` is the patched copy of 4.1, `$SG` the
unpatched environment:

```
W=/path/to/MiMo-V2.6-Flash-MOPD
SG=/path/to/sglang-0.5.23
SGM=/path/to/sglang-0.5.23-mtp
CU=/usr/local/cuda-13.0
ARGS="--model-path $W --trust-remote-code --host 127.0.0.1 --port {port} --tp-size 8 --attn-dp-size 8 \
--ep-size 8 --enable-dp-lm-head --mm-enable-dp-encoder --mem-fraction-static 0.65 --chunked-prefill-size 16384 \
--reasoning-parser mimo --tool-call-parser mimo --served-model-name mimo26f --max-running-requests 256"
MTP="--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 \
--speculative-num-draft-tokens 4 --enable-multi-layer-eagle"
SGL_MTP="env PATH=$SGM/bin:$CU/bin:$PATH CUDA_HOME=$CU FLASHINFER_NO_DOWNLOAD=1 \
$SGM/bin/python -m sglang.launch_server $ARGS $MTP"
SGL="env PATH=$SG/bin:$CU/bin:$PATH CUDA_HOME=$CU FLASHINFER_NO_DOWNLOAD=1 \
$SG/bin/python -m sglang.launch_server $ARGS"
```

**MTP, official C256 (node A).** The SGLang row "MTP (node A)" of 3.2 and the SGLang column of the official rows
of 3.3; two starts, alternated with InferGround's:

```
testkit baseline --model mimo26f --hw b200x8 --suite perf --only perf.official \
    --engine sglang --engine-version 0.5.23 --engine-config "$SGL_MTP" \
    --launch-cmd "$SGL_MTP" --dialect sglang --ready-timeout 1200 --out runs/sglang-c256-1
```

**MTP with layer 0's dense FFN at TP 1, decode-heavy shape (node B).** The row of 3.2 for the decode-heavy shape
of 2.1; two starts, alternated with InferGround's, with the profile copy of 4.3:

```
testkit baseline --model ./mimo26f-decode.toml --hw b200x8 --suite perf --only perf.official \
    --engine sglang --engine-version 0.5.23 --engine-config "$SGL_MTP --moe-dense-tp-size 1" \
    --launch-cmd "$SGL_MTP --moe-dense-tp-size 1" --dialect sglang --ready-timeout 1200 \
    --out runs/sglang-decode-1
```

**No speculation, prefill-decode interval 32 (node A).** The mixed-load row of 3.2, unpatched SGLang with the
radix cache off, layer 0's dense FFN at TP 1 and token-count load balancing over the data-parallel ranks; one
start runs `perf.mix`'s five phases, of which this page reports `soak_mix`:

```
SGL_MIX="$SGL --moe-dense-tp-size 1 --disable-radix-cache --load-balance-method total_tokens \
--prefill-decode-interval 32"
testkit baseline --model mimo26f --hw b200x8 --suite perf --only perf.mix \
    --engine sglang --engine-version 0.5.23 --engine-config "$SGL_MIX" \
    --launch-cmd "$SGL_MIX" --dialect sglang --ready-timeout 1800 --out runs/sglang-mix-1
```

The two other mixed-load configurations measured differ only at the end of `SGL_MIX`: without
`--prefill-decode-interval 32` (interval 0), and with `--enable-prefill-delayer` in its place.

**Long agent conversations (node B).** The agent row of 3.2: one unpatched SGLang server (no speculation,
layer 0's dense FFN at SGLang's default TP) with the radix cache on, HiCache at twice the GPU pool (write-back),
shortest-prefill-first scheduling with prefill-decode interval 128 and a larger global-attention pool
(`--mem-fraction-static 0.72 --swa-full-tokens-ratio 0.37`), behind sglang-router with cache-aware, DP-aware
routing (each session stays on one data-parallel rank). testkit's `--launch-cmd` starts one command, so a script
starts both: the server on a free port of your choice, the router on testkit's port once the server is healthy.
HiCache pins its host tier in host memory: our script refused to start with less than 1,585 GiB available
(the eight GPUs' host pools and 50 GiB).

```
#!/bin/bash
# sglang-agent.sh PORT SERVER_PORT: SGLang on SERVER_PORT, sglang-router on PORT
set -eu
PORT=$1 SP=$2
W=/path/to/MiMo-V2.6-Flash-MOPD SG=/path/to/sglang-0.5.23 CU=/usr/local/cuda-13.0
ROUTER_PY=/path/to/router-env/bin/python      # the image's sglang-router 0.3.2 (4.1)
trap 'kill $(jobs -p) 2>/dev/null' EXIT TERM INT
env PATH=$SG/bin:$CU/bin:$PATH CUDA_HOME=$CU FLASHINFER_NO_DOWNLOAD=1 SGLANG_TIMEOUT_KEEP_ALIVE=900 \
  $SG/bin/python -m sglang.launch_server --model-path $W --trust-remote-code --host 127.0.0.1 --port $SP \
  --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head --mm-enable-dp-encoder \
  --mem-fraction-static 0.72 --chunked-prefill-size 16384 --reasoning-parser mimo --tool-call-parser mimo \
  --served-model-name mimo26f --max-running-requests 256 --enable-metrics --enable-cache-report \
  --watchdog-timeout 3600 --enable-hierarchical-cache --hicache-ratio 2 --hicache-write-policy write_back \
  --prefill-decode-interval 128 --schedule-policy shortest-prefill-first --swa-full-tokens-ratio 0.37 &
until curl -sf -m 5 -o /dev/null http://127.0.0.1:$SP/health; do sleep 5; done
$ROUTER_PY -m sglang_router.launch_router --host 127.0.0.1 --port $PORT --worker-urls http://127.0.0.1:$SP \
  --policy cache_aware --dp-aware --connect-timeout-secs 900 --disable-health-check --disable-retries \
  --request-id-headers x-correlation-id --request-timeout-secs 14400 &
wait
```

```
testkit baseline --model ./mimo26f-agent.toml --hw b200x8 --suite perf --only perf.agent \
    --set perf.agent_point=c256 --set perf.agent_home=/path/to/agentx \
    --set perf.agent_tokenizer=/path/to/MiMo-V2.6-Flash-MOPD --set perf.agent_host_tier_bytes=hicache-ratio-2 \
    --engine sglang --engine-version 0.5.23 --engine-config "<the server and router commands above>" \
    --launch-cmd "bash sglang-agent.sh {port} 31000" --dialect sglang --ready-timeout 3600 \
    --out runs/sglang-agent-1
```

- **Prefix cache.** Official C256 and the decode-heavy shape: SGLang runs with its radix cache on (its default)
  and InferGround with its prefix cache off (its default); before each timed window testkit sends 64 warm-up
  requests and flushes the cache (`/flush_cache` on both). Mixed load: off on both sides (SGLang
  `--disable-radix-cache`; testkit reads SGLang's state from `/get_server_info` and refuses to measure with it
  on). Agent load: on on both sides, with the host tier of SGLang only (`perf.agent_host_tier_bytes` records it).
- **Environment.** `FLASHINFER_NO_DOWNLOAD=1` is as in our runs, whose cache directory (`HOME`) already held
  FlashInfer's kernel files from earlier starts; `SGLANG_TIMEOUT_KEEP_ALIVE=900` (agent load only) keeps the
  connections of slow agent turns open. Neither changes a computed value.
- **Chunked prefill.** With data-parallel attention SGLang 0.5.23 divides `--chunked-prefill-size 16384` over
  the eight ranks: its log reports 2,048 prompt tokens per rank per step, as InferGround's default.

### 4.5 Read the result

Each run directory holds `result.json`:

| This page | Field in `result.json` |
|---|---|
| C256 and decode-heavy output throughput of one start | `cases[id=perf.official].metrics.runs[0].output_tok_per_s` (one run per start; `metrics.output_tok_per_s` is the median of a start's runs) |
| Their TTFT / TPOT | `...runs[0].ttft_s.p50`, `.p90` and `...runs[0].tpot_s.p50`, `.p90`, in seconds (the page gives TPOT in ms) |
| Requests completed, short outputs | `...runs[0].ok` (512 of `requests`), `...runs[0].short_outputs` (0) |
| Mixed load | `cases[id=perf.mix].metrics.phases.soak_mix.output_tok_per_s`, `.ttft_p50_s`, `.ttft_p90_s`; `.requests`, `.failed`; per request kind in `.by_kind`. `perf.mix` records no TPOT |
| Agent load | `cases[id=perf.agent].metrics.points.c256.total_tok_per_s`, `.output_tok_per_s`, `.ttft_p50_s`, `.ttft_p90_s`; prompt tokens served from the cache `.cache_hit_usage` (a fraction); `.requests`, `.ok`, `.failed` |
| Prefix cache as measured | `metrics.prefix_cache.state` of `perf.mix` and `perf.agent` (with the evidence) |
| Host and GPU during the window | `guard.guard` (`ok`, or why the window is suspect) |

The MTP acceptance length of 2.1 is not in `result.json`, and InferGround does not export it on `/metrics` yet
([metrics](../../../docs/en/metrics.md)): the page's figure is (verify steps + accepted draft tokens) / verify
steps, summed over the eight GPUs, from the workers' internal end-of-run counters, which this release does not
publish.

Compare two runs case by case (`--reference` marks the second as a competitor):

```
testkit compare runs/ig-c256-1 runs/sglang-c256-1 --reference
```

### 4.6 Keep the comparison fair

- **Same node, alternating starts.** Measure both engines on one node, alternate their server
  starts, and give each configuration at least two starts.
- **A quiet host.** testkit's guard reports `ok`, `HOST_BOUND` or `STALL` in `result.json` for
  each measurement. Every run of either engine in the results and competitor measurements
  above reported `ok`.
- **The noise we measured.** Between the two server starts of one configuration on one node, the
  output throughput differed by 0.1–3.0% for InferGround (official C256 2.6%, decode-heavy 1.4%,
  mixed load 0.1–3.0%) and by 2.0–6.1% for SGLang (official C256 6.1%, decode-heavy 2.0%), relative to
  their mean.

## 5. Distance to the hardware limit

Not analysed for this release.

## 6. Next optimizations

- **Long agent conversations (2026.12.28).** Raise the 0.54× of 2.1 to at least SGLang's throughput
  with a TTFT p90 no higher than its: first a larger global-attention pool in the GPU memory the
  default pool leaves free (about 2.5 million tokens per GPU), then a host-memory tier for the global-
  attention and sliding-window pages, as SGLang's HiCache keeps them.
- **Mixed load without MTP.** At the default interval 0, InferGround without MTP gives 0.89× SGLang's
  best configuration on the mixed load (3.3); interval 32 gives 1.07× at a higher TTFT. A setting that
  leads on both throughput and TTFT without MTP is not scheduled yet.
- **Competitors still to measure.** vLLM 0.32 (it serves this checkpoint, 3.1), SGLang 1.0.0, and
  SGLang with MTP on the mixed load.
