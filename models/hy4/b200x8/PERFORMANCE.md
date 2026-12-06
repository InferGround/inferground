# Hy4 on 8×B200: performance

This page records the measured performance of InferGround 2026.12.7 serving Hy4 on 8×B200 nodes, the best configurations and results of the other serving engines on the same nodes with the same test methods, how far the release is from the hardware limit, and what we plan to do next.

Two nodes of the same type were used: node A and node B (same hardware, driver and CUDA version). Every table says which node its numbers come from. Every comparison uses numbers from one node only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on the node. Numbers that were not measured are marked "not measured".

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.7 |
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
| Context limit | 917,110 tokens per request |
| Chunked prefill | 2,240 rows per GPU per step (4,096 with speculation off); at most 17,920 rows per step over the node |
| Verification under prefill backlog | a GPU skips verification for one step while more than 4,096 admitted prompt tokens wait for prefill on it |
| Batch-invariant kernels | on (a request's output does not depend on what else is in the batch) |
| Prefix cache | off (`[scheduler] prefix_cache = true` turns the GPU tier on; the host-memory tier also needs `--kv-host-cache-size auto` or a size, see 2.1) |
| Shared expert / MoE combine overlap | on |

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. Each request has an 8,192-token prompt from the ShareGPT-derived official set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256. Each run starts with 64 untimed warmup requests and a prefix-cache flush.

Node A, 2026-12-05, the release defaults (every cache tier off). Each server start ran three measured runs (`--set perf.repeats=3`). Speculation on and off each had two server starts, so each configuration has six runs: the two starts with speculation on ran back to back, and the two with it off about seven and a half hours later. Every number below is the median of its configuration's six runs. All 3,072 requests of each configuration completed with their full 1,024 tokens.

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

**With the host-memory tier on.** Node A, the same method with speculation on and the GPU prefix cache on, four server starts in the order tier off, on, on, off, three runs each: off with `--kv-host-cache-size 0`, on with `auto` (512 GiB on this node, 64 GiB per GPU). With the tier on the two starts' medians are 3,571.8 and 3,411.6 tok/s, mean 3,491.7: 4.2% below the tier off in the same session (3,614.4 and 3,673.9, mean 3,644.2). The medians of each configuration's six runs are 3,486.8 and 3,659.5 (4.7% lower). TPOT p50 is 2.7% and 4.8% higher in the two starts with the tier on; TTFT p50 is about the same. The prompts share no prefixes, so the tier only costs here: every page is also written to host memory. Where the extra decode time goes has not been profiled. Pinning took 60 s and 264 s in the two starts with the tier on.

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

Node A, the release defaults (prefix cache off, checked with `serve --print-config` before measuring), two server starts: greedy, t07 and schema10 in the first, disconnect5 and soak mix in the second. No request failed or was cut.

| Profile | Concurrency | Output tok/s | TTFT p50 / p90, s |
|---|---|---|---|
| greedy | 256 | **10,046.1** | 0.132 / 0.148 |
| t07 | 256 | **9,780.0** | 0.134 / 0.149 |
| schema10 | 256 | **10,088.3** | 0.129 / 0.143 |
| disconnect5 | 256 | **10,159.6** | 0.134 / 0.151 |
| soak mix | 384 | **7,411.7** | 0.85 / 17.0 |

- These are compared with a run of SGLang that also had its prefix cache off in [comparison](#34-comparison). The competitors' other mixed-load numbers ([mixed load of the competitors](#35-mixed-load-of-the-competitors)) were measured with each engine's prefix cache on (their default), so they are not comparable with these.

**With the prefix cache on.** Node B, `perf.mix` greedy (concurrency 256) and soak mix (concurrency 384, as in the competitors' runs), one server start per run. The prefix cache was on (`[scheduler] prefix_cache = true`) or off (the release default), alternated off, on, off, on; the host-memory tier was off in both arms. No request failed or was cut. Each figure is the mean of the arm's two runs:

| Phase | Output tok/s, on / off | TTFT p50, on / off | TTFT p90, on / off |
|---|---:|---:|---:|
| greedy | 10,633 / 10,202 (+4.2%) | 0.123 s / 0.129 s | 0.135 s / 0.147 s |
| soak mix | 9,790 / 7,366 (+32.9%) | 1.88 s / 3.30 s | 13.5 s / 15.2 s |

- Throughput rose in both pairs: greedy +4.4% and +4.0%, soak mix +29.5% and +36.3%. Greedy TTFT p50 and p90 were lower with the cache on in both pairs.
- The soak mix's TTFT varied more between the two runs of an arm than between the arms (p50 1.96 and 1.80 s on, 4.52 and 2.09 s off; p90 16.6 and 10.5 s on, 11.0 and 19.4 s off), so these runs do not show what the cache does to it.
- Each phase sends the same 400 requests in a loop, so identical prompts recur many times within a phase. The gains are most likely prefix hits on these repeats; the server's hit counters (`hy4_prefix_*_total` on `/metrics`) were not recorded in these runs. The phases run one after another on the same server without a flush, so the soak mix could also hit prefixes left by the greedy phase.
- What the cache costs when nothing hits was not measured for Hy4 in this release. Cached pages occupy only KV pages that no running request uses, and are evicted first when the pool runs short.

### 2.4 Accuracy

All suites ran on the release build with its default settings, and every engine ran the same requests. GSM8K (chat and completion) uses greedy decoding with reasoning off and 512 output tokens. GPQA Diamond, MMLU-Pro and LongBench v2 use the checkpoint's recommended sampling (temperature 0.9, top_p 1.0) with thinking on and up to 16,384 output tokens, one run each. The judgement compares our accuracy with SGLang's on the same items; |z| ≤ 2 passes.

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
- Layout: data-parallel attention on 8 GPUs + expert parallelism over 8, the layout of every engine on this page, with the FP8 KV cache. Speculation (DFly) was measured off and on, with 3 and 5 draft tokens.
- Configurations measured at C256 (node A; each value is one server start):

| Configuration | C256, tok/s |
|---|---|
| **No speculation** | **2,593.9 / 2,613.0 / 2,620.7 (median 2,613.0, mean 2,609.2)** |
| DFly, 5 draft tokens | 1,959.9 / 1,977.3 / 1,968.3 (median 1,968.3, mean 1,968.5) ¹ |
| DFly, 3 draft tokens | 1,995.1 / 1,976.8 / 1,952.2 (median 1,976.8, mean 1,974.7) |

¹ testkit's own reference run of 2026-11-28 measured this configuration at 1,957.0 tok/s.

- Configurations measured at C1 / C16 / C64 (node B; tok/s, one value per server start):

| Configuration | C1 | C16 | C64 |
|---|---|---|---|
| No speculation | 39.0 / 39.1 | 406.8 / 407.4 | **1,396.0 / 1,439.2** |
| DFly, 5 draft tokens | **74.8 / 74.8** | **451.3 / 457.8** | 819.6 / 849.0 |
| DFly, 3 draft tokens | 70.4 / 70.4 | 445.4 / 445.7 | 844.8 / 834.3 |

- Best configuration (the bold readings): at C256 and C64, no speculation; at C1 and C16, DFly with 5 draft tokens. The launch command without speculation:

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

  DFly adds `--speculative-config '{"num_speculative_tokens":5,"method":"dfly"}'` (5 draft tokens; 3 for DFly 3).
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

² testkit's own reference run of 2026-11-28 measured this configuration at 2,235.2 tok/s.

- C1 / C16 / C64 (node B; tok/s, one value per server start), the best configuration:

| Configuration | C1 | C16 | C64 |
|---|---|---|---|
| **`flashinfer_trtllm` MoE runner, no speculation** | **32.9 ³ / 32.8** | **543.4 / 539.0** | **1,679.4 / 1,677.9** |

³ In both starts the first 5 of its 32 timed C1 requests waited 11.2–11.6 s for their first token: the first request that each of five of its eight attention data-parallel ranks served (the C1 warmup request reaches only one rank). In the first start those ranks also compiled two small CUDA kernels (a sampling argmax and a position clamp) in that window; in the second the kernels came from the cache and the wait was the same. The other requests had a TTFT of 0.17–0.26 s and a TPOT of about 23 ms. The C16 and C64 windows had no such wait.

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

Ratios are InferGround over the competitor for throughput, and the competitor over InferGround for TTFT and TPOT, so above 1× means InferGround is better. Every engine runs data-parallel attention on 8 GPUs + expert parallelism over 8. Each competitor is in its best measured configuration for that level ([vLLM](#32-vllm), [SGLang](#33-sglang)), where every configuration and reading is listed.

**Official throughput, C256 (node A).**
- InferGround: the release defaults (speculation on, every cache tier off), six runs over two server starts ([official throughput](#21-official-throughput-c256)): 3,674.4 / 3,686.9 / 3,680.1 and 3,680.2 / 3,724.3 / 3,653.0 tok/s, median 3,680.2, mean 3,683.2.
- vLLM: no speculation; three server starts: 2,593.9 / 2,613.0 / 2,620.7 tok/s, median 2,613.0, mean 2,609.2.
- SGLang: no speculation; three server starts: 2,232.1 / 2,231.1 / 2,221.6 tok/s, median 2,231.1, mean 2,228.3.
- Every number in the table is the median over that engine's runs. Every run completed all 512 requests with their full 1,024 tokens.

| Metric | InferGround | vLLM | SGLang | vs vLLM | vs SGLang |
|---|---|---|---|---|---|
| Output throughput, tok/s | **3,680.2** | 2,613.0 | 2,231.1 | 1.41× | 1.65× |
| TTFT p50, s | **2.46** | 6.81 | 36.2 | 2.77× | 14.7× |
| TTFT p90, s | **27.2** | 45.6 | 62.3 | 1.68× | 2.29× |
| TPOT p50, ms | **47.1** | 90.9 | 79.9 | 1.93× | 1.70× |
| TPOT p90, ms | **71.5** | 91.2 | 106.6 | 1.28× | 1.49× |

With speculation off, InferGround's C256 throughput is 3,311.5 tok/s, 1.27× vLLM's and 1.48× SGLang's best.

**Low concurrency (node B).** The same method on the same node. InferGround: the release default, the mean of two server starts ([low concurrency](#22-low-concurrency-c1--c16--c64)). Each competitor: the mean of the server starts of its best configuration at that level:
- vLLM: C1 DFly 5, 74.8 / 74.8 tok/s; C16 DFly 5, 451.3 / 457.8 tok/s; C64 no speculation, 1,396.0 / 1,439.2 tok/s.
- SGLang: no speculation, C1 32.9 / 32.8 tok/s; C16 543.4 / 539.0 tok/s; C64 1,679.4 / 1,677.9 tok/s.

| Level | Metric | InferGround | vLLM | SGLang | vs vLLM | vs SGLang |
|---|---|---|---|---|---|---|
| C1 | Output throughput, tok/s | **78.0** | 74.8 | 32.9 | 1.04× | 2.37× |
| | TTFT p50 / p90, ms | **44.7** / **57.5** | 444 / 465 | 194 / 11,320 | 9.9× / 8.1× | 4.3× / 196.9× |
| | TPOT p50 / p90, ms | 13.0 / 15.2 | **11.7** / **14.3** | 23.0 / 23.1 | 0.90× / 0.94× | 1.77× / 1.52× |
| C16 | Output throughput, tok/s | **881.7** | 454.6 | 541.2 | 1.94× | 1.63× |
| | TTFT p50 / p90, ms | **88.6** / **103.3** | 465 / 831 | 509 / 910 | 5.3× / 8.0× | 5.7× / 8.8× |
| | TPOT p50 / p90, ms | **17.3** / **21.3** | 32.7 / 42.4 | 27.3 / 28.4 | 1.89× / 1.99× | 1.58× / 1.33× |
| C64 | Output throughput, tok/s | **2,795.6** | 1,417.6 | 1,678.7 | 1.97× | 1.67× |
| | TTFT p50 / p90, ms | **105.4** / **117.5** | 849 / 1,056 | 2,315 / 4,459 | 8.1× / 9.0× | 22.0× / 37.9× |
| | TPOT p50 / p90, ms | **20.3** / **25.6** | 41.9 / 42.1 | 28.8 / 34.9 | 2.06× / 1.65× | 1.42× / 1.36× |

No Triton kernel was compiled inside any timed window of the competitor runs in this table (the check of [vLLM](#32-vllm) and [SGLang](#33-sglang)). SGLang's C1 includes, in both of its starts, a first-token wait of 11.2–11.6 s on 5 of its 32 requests ([SGLang](#33-sglang)). InferGround compiled nothing in its starts ([low concurrency](#22-low-concurrency-c1--c16--c64)).

**Mixed load (node A).** InferGround with the release defaults ([mixed load](#23-mixed-load)) against testkit's reference run of SGLang with its prefix cache off (`--disable-radix-cache`; the last item of [mixed load of the competitors](#35-mixed-load-of-the-competitors)). Both servers had the prefix cache off. vLLM's mixed load was measured only with its prefix cache on, so it is not compared.

| Profile | Concurrency | InferGround tok/s | SGLang tok/s | vs SGLang | TTFT p50, s: InferGround / SGLang | TTFT p90, s: InferGround / SGLang |
|---|---|---|---|---|---|---|
| greedy | 256 | **10,046.1** | 2,775.2 | 3.62× | **0.132** / 11.8 | **0.148** / 14.9 |
| t07 | 256 | **9,780.0** | 2,767.5 | 3.53× | **0.134** / 12.0 | **0.149** / 17.5 |
| schema10 | 256 | **10,088.3** | 2,831.1 | 3.56× | **0.129** / 8.86 | **0.143** / 12.5 |
| disconnect5 | 256 | **10,159.6** | 2,404.7 | 4.22× | **0.134** / 12.9 | **0.151** / 17.7 |
| soak mix | 384 | **7,411.7** | 1,703.7 | 4.35× | **0.85** / 23.2 | **17.0** / 27.7 |

**Accuracy.** See [accuracy](#24-accuracy): every suite is within |z| ≤ 2 of SGLang on the same items, with speculation on and off.

**Where a competitor is better:**
- **vLLM at C1.** TPOT p50 11.7 against our 13.0 ms; TPOT p90 14.3 against our 15.2 ms.
- **Against our speculation-off configuration.** vLLM's best beats it in throughput at C1 and C16 (74.8 against 34.9, 454.6 against 449.8 tok/s) and TPOT p50 at C1 and C16 (11.7 against 28.1, 32.7 against 34.9 ms); SGLang's best beats it in throughput at C16 and C64 (541.2 against 449.8, 1,678.7 against 1,522.9 tok/s) and TPOT p50 at C1, C16 and C64 (23.0 against 28.1, 27.3 against 34.9, 28.8 against 41.0 ms).
- At C256 neither competitor is better on any metric of the table.
- **Mixed load.** SGLang with its prefix cache off is not better on any profile, in throughput or in TTFT p50 and p90.

### 3.5 Mixed load of the competitors

Node A. `perf.mix`, five profiles (45 s warmup, 180 s window), prefix cache on (each engine's default). InferGround's numbers with its prefix cache off (the release default) are in [mixed load](#23-mixed-load); [comparison](#34-comparison) sets them against the prefix-cache-off reference run of SGLang (the last item below).

| Profile | Concurrency | vLLM tok/s | SGLang tok/s | vLLM TTFT p50 / p90, s | SGLang TTFT p50 / p90, s |
|---|---|---|---|---|---|
| greedy | 256 | 1,952.3 | 2,875.8 | 1.18 / 1.21 | 11.9 / 17.3 |
| t07 | 256 | 1,902.7 | 2,587.9 | 1.19 / 1.24 | 13.3 / 18.1 |
| schema10 | 256 | 1,809.9 | 2,644.0 | 1.21 / 1.46 | 9.8 / 13.2 |
| disconnect5 | 256 | 1,896.1 | 2,535.4 | 1.20 / 1.25 | 14.4 / 17.4 |
| soak_mix | 384 | 2,609.9 | 1,704.5 | 1.20 / 1.25 | 24.7 / 28.5 |

- Each engine ran in DP8 + EP8 ([vLLM](#32-vllm) with DFly 5, [SGLang](#33-sglang) without speculation), two server starts per engine (greedy, t07, schema10 in the first; disconnect5, soak_mix in the second). vLLM's mixed load was measured before its runs without speculation, which are its best at C256; that configuration was not measured on this method.
- testkit's own reference run of 2026-11-28 measured SGLang's configuration again with its prefix cache off (`--disable-radix-cache`): greedy 2,775.2, t07 2,767.5, schema10 2,831.1, disconnect5 2,404.7, soak_mix 1,703.7 tok/s.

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

- **Prefix cache.** C256 and C1 / C16 / C64 ran with each engine's prefix cache on (SGLang's and vLLM's default, InferGround's until 12-04). Before each timed window testkit flushes it: `/flush_cache` on SGLang and InferGround, `/reset_prefix_cache` on vLLM, which exposes it only with `VLLM_SERVER_DEV_MODE=1`. The prompts of a window share no prefix, except two pairs of identical prompts in the official corpus (prompts 212 and 336, 397 and 447): at most 0.4% of the official prompt tokens can come from the cache.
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
- **Optimistic: DeepSeek-V4-Pro's read rate.** As the neutral scenario, but verify steps read their bytes at the rate of InferGround's DeepSeek-V4-Pro build. This depends on a fused MoE kernel for FP8 weights that does not exist on this hardware today and would have to be written (item D).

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
   - Times below are the replay's. Throughputs are scaled to 3,674.2 tok/s, the median of the six speculation-on runs of 2026-12-01 (prefix cache on and flushed). This section uses that measurement throughout; the 2026-12-05 runs with the release defaults gave 3,680.2 ([official throughput](#21-official-throughput-c256)).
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

The work, applied in order to the replay of the official run. The neutral scenario takes A, B, C and C′; the optimistic one takes D in place of C. The same rows are the work of [next optimizations](#6-next-optimizations).

| # | Work | Basis | Scenario | Replay time after it | Saving | Size | Confidence |
|---|---|---|---|---|---|---|---|
| | Release | measured | | 142.1 s | | | |
| A | **Context-parallel prefill**: any GPU computes rows of any admitted prompt, exchanging that prompt's KV between GPUs at each layer and handing it to its own GPU, so every prompt step loads all eight GPUs evenly | the busiest GPU holds a full 2,240-row chunk in 364 of the 374 prompt-carrying steps while the average GPU holds 1,502; GLM-5.3's mixed steps fill all eight GPUs. Priced with 2.5 ms per prompt step for the KV exchange | both | 122.0 s | −20.1 s | large: cross-GPU attention, KV handover, scheduler; none of our builds has it | medium |
| B | **Prompt rows at GLM-5.3's cost per FLOP**: iHC at the per-row cost of Pro's mHC kernels adapted to iHC (−14.2 µs per row; the hpc-ops fused kernel, −7.4 to −8.7 measured, is the first step); attention at GLM's (−3.0 µs; first GLM's one-launch-per-layer schedule, −1.1 to −2.2); the absorbed `kv_b` at the BF16 rate of Hy4's own shared expert (−2.6 µs); prompt-step host gaps with Pro's queueing of eager kernels and continued steps; the exchange's fixed cost shared by more rows | an evenly loaded prompt row costs 127.3 µs today in the replay's step model. GLM: 88 µs for 100 GFLOP, so 87.4 µs for Hy4's 99.3 GFLOP without the gate. With Hy4's structure (gate 6.6, iHC at Pro's cost 6.5, BF16 shared expert 0–5.1): 100.5–105.6 µs | both | 106.3–109.2 s | −12.8 to −15.7 s | medium to large: several kernels, two of them copied from Pro and GLM | medium (hpc-ops and the attention schedule measured; Pro's iHC cost low) |
| C | **Verify steps at GLM-5.3's read rate**: CUDA graphs with Pro's continued steps and a bounded MoE dispatch; GLM's low-latency MoE path and its expert-GEMM read rate (6.1 TB/s); iHC and attention at the costs of item B; dense GEMMs, small kernels and the draft pass at GLM's rate | the non-structural bytes (119.7 GB) at GLM's 2.82 TB/s are 42.4 ms; with Hy4's structure (gate 2.8, BF16 shared expert 1.0, iHC 2.6, extra verify rows 2.0 ms) a full verify step takes 50.8 ms instead of 63.2. One-request steps stay at 34.6 ms ([unit costs](#52-unit-costs-against-glm-53-and-deepseek-v4-pro)) | neutral | 100.7–103.5 s | −5.6 to −5.7 s | medium to large | medium |
| C′ | Backlog threshold 8,192, paid for by the TTFT that A frees | | neutral | 100.3–103.2 s | −0.3 to −0.4 s | small | high |
| D | **Verify steps at DeepSeek-V4-Pro's read rate**: a fused MoE kernel for FP8 weights (dispatch, expert GEMMs and combine in one kernel, as Pro's MegaMoE does for FP4 weights); dense GEMMs at Pro's 4.6–4.9 TB/s; CUDA graphs with continued steps (Pro's 0.38 ms between steps); small kernels near the latency floor | the non-structural bytes at Pro's 4.65 TB/s are 25.7 ms; with Hy4's structure (gate 1.7, BF16 shared expert 0.6, iHC 2.6, extra verify rows 2.7, 78 instead of 61 layers 1.2 ms) a full verify step takes 34.5 ms. A one-request step is estimated at about 20 ms: about 59 GB on its critical path at 4.65 TB/s (12.7 ms) plus each layer's exchange latency and iHC; Pro has no one-request measurement. DeepGEMM's MegaMoE on B200 implements only FP4 weights (FP8 × FP4, MXFP4 × MXFP4, NVFP4 × NVFP4) | optimistic, in place of C | 83.8–86.6 s (with C′) | −22.5 to −22.6 s after B | large: a new kernel, written by us | low |

| C256, official workload | Replay time | Output tok/s | This release (3,674.2) |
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
| 1 | iHC: the hpc-ops fused post/pre kernel, then Pro's mHC kernel structure adapted to iHC's 8 coefficients and norm | B, C | Time hpc-ops on one GPU with the checks the split-token kernel passed (row-wise invariance across batch sizes, float64 error bounds); then the adapted kernel | Changes numerics: batch invariance, lossless speculation and accuracy are rerun |
| 2 | Attention: GLM-5.3's one-launch-per-layer schedule, then its kernel on Hy4's shapes; one activation quantization shared by the attention gate and the QKV-A projection | B, C | Rebuild the attention library with the static-schedule variant and show it bitwise identical | Bitwise identity of the two schedules |
| 3 | Host gaps: Pro's queueing of eager kernels in prompt steps; CUDA graphs and Pro's continued steps for verify steps, with a bounded MoE dispatch | B, C, D | Measure the launch gaps inside a verify step with a graph-level trace; finish the bounded dispatch | The bounded dispatch (grouped GEMM layout, two kernel-cache entries) |
| 4 | GLM-5.3's low-latency MoE path in verify steps: the exchange on DeepEP's low-latency mode and its masked expert GEMMs | C | Port it and measure it on the full verify step | NVSHMEM, 1.6 GB per GPU; decided together with piece 3, which also changes the dispatch |
| 5 | Decode dense GEMMs, small kernels and the draft pass: Pro's decode GEMM configuration, fused small kernels, the draft pass inside the graph; the absorbed `kv_b` as a batched BF16 GEMM in prefill | B, C, D | Time Pro's decode GEMM configuration on Hy4's projection shapes | Piece 3 for the graph |
| 6 | Context-parallel prefill (large project) | A | Design the per-layer KV exchange for a prompt computed on several GPUs and the handover to its own GPU; measure the exchange on one layer | Attention over KV gathered from other GPUs; the scheduler; then a backlog threshold of 8,192 (C′) |
| 7 | A fused MoE kernel for FP8 weights (large project, written by us; we will ask before writing it) | D | Model its time from Pro's MegaMoE protocol and Hy4's bytes; decide after pieces 3–5 | DeepGEMM's MegaMoE structure; the decision to write a kernel of our own |

Until piece 6 is done, placing each new request on the GPU with the fewest pending prompt rows takes a small part of row A (+1.4% at the release's backlog threshold, +5.7% with a threshold of 8,192, in the replay).

Known follow-ups after this release:
- The context limit with speculative decoding off is the same as with it on (917,110 tokens); a separate limit for speculation off is planned in the front end.
- Measure InferGround on the mixed-load method (`perf.mix`) so that the [competitors' mixed-load table](#35-mixed-load-of-the-competitors) has our own row.
- With speculation on, TTFT p50 at C16 and C64 is about 22% above speculation off ([low concurrency](#22-low-concurrency-c1--c16--c64)); find where the first token's extra time goes.
- At C1, vLLM's TPOT is lower than ours ([where a competitor is better](#34-comparison)); piece 3 is aimed at this.
