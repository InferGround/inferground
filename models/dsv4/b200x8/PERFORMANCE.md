# DeepSeek-V4-Pro on 8×B200: performance

This page records the measured performance of InferGround 2026.12.7 serving DeepSeek-V4-Pro on 8×B200 nodes, the best configurations and results of the other serving engines on the same nodes with the same test methods, how far the release is from the hardware limit, and what we plan to do next.

Two nodes of the same type were used: node A and node B (same hardware, driver and CUDA version). Every table says which node its numbers come from. Every comparison uses numbers from one node only; numbers from the two nodes are never compared with each other. Accuracy scores do not depend on the node. Numbers that were not measured are marked "not measured".

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.7 |
| Hardware | 1 node, 8× NVIDIA B200 connected by NVLink 5 (node A and node B are two such nodes) |
| Driver / CUDA | NVIDIA driver 580.159.04 (CUDA 13.0) |
| Model | `deepseek-ai/DeepSeek-V4-Pro`, the FP8 checkpoint with its MTP layer (61 layers, hidden 7,168; 384 routed experts with top-6 plus 1 shared expert per MoE layer; compressed sparse attention: 30 layers compress keys 4:1 and select 1,024 of them with an indexer, 31 layers compress 128:1, every layer adds a 128-token sliding window; 1 NextN layer for multi-token prediction) |
| Weights as executed | routed experts in MXFP4 (as shipped): FP8 activations in decode (W4A8), MXFP4 activations in prefill steps of whole 8,192-token prompts (W4A4); attention projections, the indexer query projection and the shared experts in FP8 (block-scaled); compressors, the indexer weight projection, the router and the LM head in BF16 |
| KV cache | FP8, 584 B per token per layer (448 B FP8 latent, 64 B BF16 RoPE part, 8 B scales), plus 132 B per compressed token for the indexer keys of the 4:1 layers |
| Parallel layout | data-parallel attention on 8 GPUs + expert parallelism over 8 GPUs (DP8 + EP8), up to 32 running sequences per GPU |

Defaults of the release (what `inferground serve` uses when no flag is given):

| Setting | Default |
|---|---|
| Speculative decoding | MTP with the checkpoint's NextN layer, 1 draft token, on. `--disable-speculative-decoding` turns it off: that configuration serves correctly (raw-completion greedy outputs identical to the default's for 491 of 504 prompts, against 493 of 504 between two runs of the default), but its performance was not measured; speculative decoding is the recommended configuration |
| Context limit | 1,048,576 tokens per request (prompt and output). Requests within 9,472 positions run in the short geometry the official recipe uses; for longer ones each GPU sets aside a long-context KV region (about 5.4 GiB at 1,048,576) and keeps 8 GiB of device memory in reserve instead of 16 GiB. A smaller `--max-model-len` shrinks the region, and 9,472 or less sets aside none. See [Long context](../../../docs/en/quickstart-dsv4pro.md#long-context) |
| Prefill | a whole 8,192-token prompt is one GPU's whole step; other prompts share variable steps of up to 2,048 rows per GPU (1,024 with the prefix cache on) |
| Prefill and decode | never in the same step: a prefill step pauses decode on every GPU |
| Prefix cache | off |
| Host and disk KV cache tiers | off |

Every InferGround number on this page comes from `inferground serve --model-path <weights> --host 127.0.0.1 --port <port>`, with no environment variable; the mixed-load runs also set `DSV4PRO_RUN_DIR`, the directory that receives the workers' logs. **Context limit of the measurements:** the results in [2.1](#21-official-throughput-c256) to [2.4](#24-accuracy), the comparison with other engines ([3](#3-competitors)) and the hardware analysis ([5](#5-distance-to-the-hardware-limit)) ran at a context limit of 9,472 tokens, the default of the builds measured, with no other flag: the same configuration as `--max-model-len 9472` on this release, with no long-context region. The long-context results ([2.5](#25-long-context-up-to-1m-tokens)) ran with `--max-model-len 1048576`, this release's default.

## 2. Results of this release

### 2.1 Official throughput (C256)

Method: `perf.official`. Each request has an 8,192-token prompt from the ShareGPT-derived official set and generates 1,024 tokens (`ignore_eos`). 512 requests run closed-loop at concurrency 256. Each run starts with 64 untimed warmup requests and a prefix-cache flush.

Node A. Three server starts with one measured run each, release defaults at a context limit of 9,472. All 1,536 requests completed with their full 1,024 tokens.

| Metric | Value |
|---|---|
| Output throughput, tok/s (mean of three runs) | **8,484.9** |
| The three runs, tok/s | 8,460.3 / 8,480.9 / 8,513.6 |
| TTFT p50 / p90, s (mean of three runs) | 8.05 / 14.45 |
| TPOT p50 / p90, ms (mean of three runs) | 22.0 / 28.1 |

- These runs used the release candidate before its last fix, which makes `--disable-speculative-decoding` serve and leaves every setting of the default configuration unchanged. The final release build, same node and method, three runs: mean 8,460.0 tok/s (8,532.6 / 8,511.4 / 8,335.9).

- **MTP acceptance.** The verify steps of this method produce 1.99 tokens per request per step, of a maximum of 2 with one draft token.
  - The official prompt set repeats ShareGPT questions to fill 8,192 tokens, and with `ignore_eos` the output mostly continues the repeated text: 98.6% of output tokens equal the next token of that repetition. Drafts are therefore accepted almost every step.
  - Acceptance on other text is lower; the mixed-load numbers below include ordinary chat text.
- **TTFT.** The 512 prompts arrive in two waves of 256. A GPU prefills one whole 8,192-token prompt per step (about 0.48 s), so the last prompt of a wave waits about 32 steps; the TTFT is dominated by this queue.

### 2.2 Low concurrency (C1 / C16 / C64)

Not measured on this release.

### 2.3 Mixed load

Method: `perf.mix`, five profiles on one server start, concurrency 256 for each. Each profile has 45 s of warmup, a 180 s measured window split into 12 batches, and 60 s of drain. Prefix cache off.

| Profile | Requests |
|---|---|
| greedy | ShareGPT chat, temperature 0 |
| t07 | ShareGPT chat, temperature 0.7 |
| schema10 | greedy, plus 10% JSON-schema-constrained requests (temperature 0.7) |
| disconnect5 | greedy, plus 5% streams (temperature 0.7) that disconnect after 3 chunks |
| soak_mix | 64% ShareGPT chat (temperature 0, 0.7 or 1.0; up to 64, 256 or 1,024 output tokens), 12% long documents (up to 28,000 characters, about 8,000 tokens), 10% structured output, 9% tool calls, 5% streams that disconnect early |

Node A, the release build with its defaults at a context limit of 9,472, two server starts (the comparison window of [3.5](#35-comparison)); each figure is the mean of the two. No request failed.

| Profile | Output throughput, tok/s | TTFT p50 / p90, s |
|---|---|---|
| greedy | 11,952.2 | 0.79 / 1.03 |
| t07 | 11,222.6 | 0.83 / 1.05 |
| schema10 | 11,571.8 | 0.75 / 1.03 |
| disconnect5 | 11,324.4 | 0.84 / 1.05 |
| soak_mix | 8,330.1 | 0.89 / 1.26 |

- soak_mix latency p50 / p90 by kind: long documents 2.63 / 3.20 s, structured output 1.75 / 2.25 s, tool calls 2.75 / 4.15 s; ShareGPT chat 7.12 / 28.2 s.
- soak_mix is 30% below the greedy profile: its long prompts take many more prefill steps, and each pauses decode on all GPUs ([where the time goes](#52-where-the-time-goes)).

### 2.4 Accuracy

All suites ran on the release build with its default settings at a context limit of 9,472, and the reference engine ran the same requests. Every suite uses greedy decoding with reasoning off and up to 4,096 output tokens, one run each. The judgement compares our accuracy with SGLang's on the same items; |z| ≤ 2 passes.

| Suite | Items | InferGround | SGLang | z vs SGLang |
|---|---|---|---|---|
| GSM8K | 1,319 | 0.952 | 0.952 | 0.09 |
| GPQA Diamond | 198 | 0.737 | 0.732 | 0.11 |
| MMLU-Pro (1,400-item subset) | 1,400 | 0.821 | 0.825 | 0.25 |
| LongBench v2 | — | not measured | — | — |

- No request failed. Replies cut at the token limit: GPQA Diamond 1 of 198 (SGLang 1 of 198), GSM8K and MMLU-Pro none (SGLang: MMLU-Pro 1 of 1,400). No reply looped.
- LongBench v2 was not run: its prompts exceed the 9,472-token context limit these suites ran at.
- A request generating 3,000 tokens completes; this guards the speculative-decoding journal, whose window a single long output once overflowed in a pre-release build.

**API.** `api` suite (OpenAI and Anthropic endpoints: chat, completions, streaming, stop sequences, token limits, logprobs, tool calls, structured output, reasoning, usage, tokenize, metrics, server info, errors), node B, release defaults at a context limit of 9,472: 40 of 42 cases pass; SGLang 0.5.23 passed 33 of the 41 cases recorded for it (7 failed, 1 skipped).
- `usage.cached_tokens` fails: it expects a prefix-cache hit, and the release serves with the prefix cache off.
- The 401 case is skipped: the server ran without `--api-key`.

**Correctness.** `correctness` suite, node B, release defaults at a context limit of 9,472, against SGLang 0.5.23's reference outputs on the same prompts.

| Case | Result | Judgement |
|---|---|---|
| Raw completion, greedy, 504 prompts | 494 identical to SGLang (98.0%); two of our own runs: 489 identical (97.0%) | pass (≥ 0.96) |
| Chat, greedy, 510 prompts | first difference from SGLang at character 66 (median), vLLM 0.34.0's at character 63 (one-sided Mann-Whitney p = 0.76) | pass |
| Chat self-consistency (two runs) | 77.5% identical (lower bound 0.736) | pass |
| Logprobs on the common prefix | mean absolute error 0.048 against SGLang, top-1 token match 99.4% | pass (≤ 0.05, ≥ 0.98) |
| Sampling (5 cases) | distribution against SGLang p = 0.067; no top-k, top-p or min-p violation; at temperature 0.8, 64 of 64 outputs differ from greedy | pass |
| Speculative decoding on against off (node A) | raw-completion greedy outputs identical for 491 of 504 prompts | pass (≥ 0.96) |

- **Chat outputs.** Under chat formatting, whole outputs rarely match between engines: 3.1% of ours match SGLang's, and 3.5% of vLLM's. About 10% differ from the first character (vLLM against SGLang: 10.8%); in a manual sample of these, both continuations read fluently and differ in wording. The chat judgement therefore compares how early our outputs part from SGLang's with how early another production engine's (vLLM, the same checkpoint, MTP with one draft token, prefix cache off) part from them.
- **Not applicable to the defaults.** The four cache-equivalence cases need prefix-cache hits, and the release serves with the prefix cache off, so they find none and fail. Batch invariance is not part of this model's test profile: decode is not bitwise reproducible across batch compositions.

### 2.5 Long context (up to 1M tokens)

`inferground serve --max-model-len 1048576` (this release's default context limit), otherwise the defaults: a prompt past 9,472 positions prefills on one GPU, the rest of it in 8,192-row blocks, and while other requests decode each block waits 4 decode steps (`[scheduler] long_block_wait`). SGLang 0.5.23 ran its launch command ([SGLang](#33-sglang)) with `--context-length 1048576`; vLLM 0.34.0 ran configuration A ([vLLM](#32-vllm)) with `--max-model-len 1048576`, `--max-num-seqs 64` and CUDA graphs of at most 128 tokens (it does not start at this length with its defaults).

| Long prompts alone (node A) | InferGround | SGLang |
|---|---|---|
| One 1,047,536-token prompt: time to first token | 149.7 s | about 131 s |
| Eight 1,048,512-token prompts at once (one per GPU): all answered | 177.7 s | about 188 s |

One 1,046,512-token prompt (2,048 output tokens) arrives while 64 or 256 streams of 2,048-token prompts with 256 output tokens run; the ratios compare the streams with their own rate before the long prompt arrived. The InferGround rows are means of four runs (64 streams) and two runs (256 streams); the ratios while the long prompt decodes vary between runs (64 streams: 0.88–1.01× and 1.03–1.18×; 256 streams: 0.88–0.93× and 0.92–1.28×):

| Streams | Engine | Long prompt's time to first token | Streams during its prefill: output tok/s (× before), TPOT p50 | Streams while it decodes: output tok/s and TPOT p50 (× before) |
|---|---|---|---|---|
| 64 | InferGround (node A) | 172.3 s | 0.13×, 151 ms | 0.94×, 1.09× |
| 64 | SGLang (node A) | 132.2 s | 0.005×, 533 ms | 0.98×, 1.00× |
| 64 | vLLM (node A) | 125.1 s | 0.03×, 248 ms | 0.83×, 1.27× |
| 256 | InferGround (node A) | 204.4 s | 0.25×, 167 ms | 0.90×, 1.10× |
| 256 | SGLang (node A) | 134.2 s | 0.015×, 550 ms | 0.92×, 1.10× |
| 256 | vLLM (node A) | 125.7 s | 0.05×, 513 ms | 0.86×, 1.23× |

- **Prefill.** A long prompt alone takes about 1.14 times as long to its first token as on SGLang, and 1.3–1.5 times next to other requests: SGLang and vLLM all but stop the other requests while a long prompt prefills, and the default wait keeps them going at 0.13–0.25× of their rate. A longer wait slows the long prompt more and the others less: at 64 streams, 1 decode step gives 154.1 s and 0.04×, 64 decode steps 526.0 s and 0.64×.
- **Decode.** A resident 1M request makes the other requests' decode steps about 6–9% longer (its GPU's attention over 1M positions; the other GPUs wait for it).
- **Memory.** Peak 169.4 GiB per GPU with eight 1M requests, no out-of-memory error.
- **Accuracy against SGLang** (node B): needle retrieval at 131,072 and 1,048,512 positions 3 of 3; first-token logits at 131,072 positions agree on the top-1 token for 97% of the prompts (mean absolute error 0.010, top-20 overlap 0.90), at 1,048,512 positions mean absolute error 0.0002 and top-20 overlap 0.90; 35 concurrent 131,072-token and 11 concurrent 1M-token requests all completed.

## 3. Competitors

### 3.1 Which engines support DeepSeek-V4-Pro

| Engine | Supports DeepSeek-V4-Pro | Evidence |
|---|---|---|
| vLLM | yes | 0.34.0 registers `DeepseekV4ForCausalLM`; official recipe for B200: https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro |
| SGLang | yes | 0.5.23 serves `DeepseekV4ForCausalLM`; 1.0.0 loads it but did not complete the benchmark ([SGLang](#33-sglang)) |
| TensorRT-LLM | yes | the supported-models list of TensorRT-LLM 1.3.0 has `DeepseekV4ForCausalLM` (DeepSeek-V4-Pro), Blackwell only: https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/docs/source/models/supported-models.md |
| DeepInfer | no | deepseek-ai/DeepInfer (https://github.com/deepseek-ai/DeepInfer) at commit `774ce244`, the version InferGround builds on: its model registry (`deepinfer/model_executor/models/__init__.py`) lists one architecture, `DeepseekV41ForCausalLM`; this checkpoint declares `DeepseekV4ForCausalLM` |

Competitor versions released after 2026-12-02 00:00 UTC were not tested.

### 3.2 vLLM

- Version: vLLM 0.34.0 (PyPI, commit `62d4bc3c`).
- Launch command (configuration A):

```
VLLM_USE_RUST_FRONTEND=1 VLLM_SERVER_DEV_MODE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve deepseek-ai/DeepSeek-V4-Pro --trust-remote-code \
  --max-model-len 9472 --kv-cache-dtype fp8 --block-size 256 \
  --enable-expert-parallel --data-parallel-size 8 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}' \
  --attention_config.indexer_kv_dtype=mxfp4 --moe-backend deep_gemm_mega_moe \
  --tokenizer-mode deepseek_v4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

- Why this configuration: it is the official B200 recipe for this checkpoint (single-node data-parallel attention with expert parallelism, FP8 KV cache, the MegaMoE backend), with MTP at one draft token as InferGround runs it and the context limit set to InferGround's 9,472 tokens. `VLLM_SERVER_DEV_MODE` only enables the prefix-cache reset endpoint the test method calls, and `VLLM_ENGINE_READY_TIMEOUT_S` only lengthens the start-up timeout.
- Other environment: the cache directories (`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `XDG_CACHE_HOME`, `HOME`) point at a private directory. The test harness adds `--served-model-name`, `--host` and `--port`. Nothing else was changed to make vLLM run.
- Earlier tuning on vLLM 0.33.0 (node A, SGLang's benchmark client on the same requests): two draft tokens gave 5,239 tok/s and three gave 4,754.
- Configurations measured with vLLM 0.34.0 on node B (official method, one run each):

| Configuration | Change from A | Output throughput, tok/s |
|---|---|---|
| A | — | 4,715.4 |
| B | two draft tokens (`"num_speculative_tokens":2`) | 5,120.5 |
| C | no speculative decoding (no `--speculative-config`) | **5,844.0** |

- Configuration C is vLLM's best on this workload, and the comparison uses it: at 256 concurrent requests, MTP makes vLLM's decode steps longer than it saves (TPOT p50 39.2 ms without speculation, 47.7 ms with one draft token).

### 3.3 SGLang

- Version: SGLang 0.5.23 (tag `v0.5.23`, commit `297e54fd`).
- Launch command:

```
SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=8320 \
python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V4-Pro --trust-remote-code \
  --context-length 9472 --disable-radix-cache --tp 8 --attn-dp-size 8 \
  --moe-a2a-backend megamoe --mem-fraction-static 0.835 --cuda-graph-max-bs-decode 544 \
  --swa-full-tokens-ratio 0.075 --chunked-prefill-size 65536 --tokenizer-worker-num 8 \
  --enable-prefill-delayer \
  --speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 2
```

- Why this configuration: it is SGLang's high-throughput recipe for this model (data-parallel attention on 8 GPUs, which SGLang spells `--tp 8 --attn-dp-size 8`, the MegaMoE expert-parallel all-to-all over the same 8 GPUs, the prefill delayer, FP8 KV cache) with EAGLE speculation at one draft token, the context limit set to InferGround's 9,472 tokens and the radix cache off (the official prompts share no prefix). Tuning on node A with SGLang's own benchmark client on the same requests (8,192 / 1,024 tokens, 512 requests at C256):
  - Kept: speculation with one draft token, 7,458 tok/s (mean of two runs) against 6,205 without speculation.
  - Tried and not kept: three draft tokens (5,397 tok/s; the deeper drafts make every step longer at this batch size); the balanced recipe (32,768-token chunks, a smaller decode graph limit, 7,343 tok/s).
  - MXFP4 activations for the routed experts (W4A4) instead of FP8 (W4A8): 7,458 against 7,465 tok/s, no difference; the recipe keeps W4A8.
- Other environment: the JIT and compile cache variables (`SGLANG_JIT_CACHE_DIR`, `SGLANG_DG_CACHE_DIR`, `DG_JIT_CACHE_DIR`, `DJ_JIT_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TILELANG_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `TORCH_EXTENSIONS_DIR`, `VLLM_CACHE_ROOT`, `CUDA_CACHE_PATH`, `XDG_CACHE_HOME`, `HOME`) point at a private copy of a cache that earlier runs of the same recipe had filled, so no kernel compiles inside a measured window; the virtual environment's `bin` comes first on `PATH`, so a kernel the cache lacks can still be built. The test harness adds `--served-model-name`, `--host` and `--port`. Nothing else was changed to make SGLang run.
- SGLang 1.0.0 (PyPI) with the same launch command starts and answers its health check, but on node B the official benchmark did not finish in either of two attempts (a first start meant to fill its JIT caches, then a second start for the measurement): no benchmark request got a reply within testkit's 900 s read timeout (`ReadTimeout: timed out`). After start-up the server logged no prefill or decode batch for these requests and GPU utilization stayed at 0%, so the requests stalled before they were scheduled. We did not isolate the cause; no SGLang 1.0.0 numbers are reported, and the comparison uses 0.5.23.

### 3.4 TensorRT-LLM

- Version: TensorRT-LLM 1.3.0 (PyPI), PyTorch backend.
- Configuration T1: the throughput configuration of the DeepSeek-V4 example in TensorRT-LLM 1.3.0 (attention data parallelism with balancing over the 8 GPUs of `--tp_size 8`, which `enable_attention_dp: true` turns into data-parallel attention, EP8, FP8 KV cache at 90% of free memory, MTP with one NextN layer, the TRTLLM MoE backend), with `max_seq_len` 9,472 and 32 requests per GPU:

```
trtllm-serve deepseek-ai/DeepSeek-V4-Pro --backend pytorch --tp_size 8 --ep_size 8 \
  --max_seq_len 9472 --max_batch_size 32 --max_num_tokens 8192 \
  --custom_tokenizer deepseek_v4 --config config.yml
```

```
enable_attention_dp: true
attention_dp_config: {batching_wait_iters: 0, enable_balance: true, timeout_iters: 60}
kv_cache_config: {tokens_per_block: 128, dtype: fp8, free_gpu_memory_fraction: 0.9, enable_block_reuse: false}
cuda_graph_config: {enable_padding: true, max_batch_size: 32}
moe_config: {backend: TRTLLM}
speculative_config: {decoding_type: MTP, num_nextn_predict_layers: 1}
enable_chunked_prefill: true
```

- Result on node B: the server did not start. After the KV cache had taken 90% of the free memory, the MoE autotuner of the final warm-up ran out of GPU memory: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 6.56 GiB. GPU 5 has a total capacity of 178.35 GiB of which 6.00 GiB is free.` With the KV cache at 85% of the free memory (`free_gpu_memory_fraction: 0.85`, about 1.8 GiB more left per GPU) it starts.
- Other environment, all configurations: `TLLM_LOG_LEVEL=INFO` (log level); the cache directories (`HOME`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `CUDA_CACHE_PATH`) point at a private directory; `LD_LIBRARY_PATH` points at a directory with `libpython3.12.so`, a symbolic link to the system's `libpython3.12.so.1.0`: TensorRT-LLM loads the library by its unversioned name, which node B does not install. The test harness adds `--served_model_name`, `--host` and `--port`. None of these changes inference.
- Configuration T2: T1 with the MegaMoE backend (`moe_config: {backend: MEGAMOE_DEEPGEMM}`), everything else unchanged.
- Configurations measured on node B (official method, one run each, 512 of 512 requests with full-length outputs). The number of MTP draft tokens is `num_nextn_predict_layers`, which TensorRT-LLM 1.3.0 reads as `max_draft_len`; the checkpoint has one NextN layer, and TensorRT-LLM runs it once per draft token.

| Configuration | MoE backend | MTP draft tokens | KV cache, share of free memory | Output throughput, tok/s | TTFT p50, s | TPOT p50, ms |
|---|---|---|---|---|---|---|
| T1 | TRTLLM | 1 | 0.9 | did not start (above) | — | — |
| T1 | TRTLLM | 1 | 0.85 | 6,892.1 | 4.16 | 31.4 |
| T1 | TRTLLM | 2 | 0.85 | 6,287.7 | 5.49 | 29.6 |
| T1 | TRTLLM | 3 | 0.85 | 6,641.6 | 4.95 | 27.9 |
| T2 | MEGAMOE_DEEPGEMM | 1 | 0.9 | 6,350.6 | 3.44 | 30.2 |
| T2 | MEGAMOE_DEEPGEMM | 2 | 0.9 | 6,102.0 | 6.63 | 30.5 |
| T2 | MEGAMOE_DEEPGEMM | 3 | 0.9 | **6,934.3** | 5.29 | 27.2 |

- The two best, T2 with three draft tokens and T1 with one at 0.85, were 0.6% apart in these single runs. Both were then measured twice more on node B ([comparison](#35-comparison)): T2 with three draft tokens averaged 7,194.5 tok/s (7,263.7 and 7,125.3), T1 with one draft token 6,650.4 (6,900.9 and 6,399.8). The comparison uses T2 with three draft tokens. TensorRT-LLM's throughput varied more between server starts than the other engines' (7.5% between the two starts of T1), so each single run in the table above is a rough figure.
- TensorRT-LLM has no prefix-cache reset endpoint; KV block reuse is off in these configurations, so nothing from the warm-up is reused. testkit marks these runs ERROR only because they ran in system-under-test mode, where the regression gate needs an InferGround baseline; every measurement completed.
- Earlier, a pre-release (1.4.0rc3) with the same example configuration started on node A and reached 755 tok/s with SGLang's benchmark client on the same requests: its decode steps were short (10.5 ms TPOT p50), but its prefill ran at about 6,000 prompt tokens per second, about 1/8 of SGLang's, so the window was bound by prefill.

### 3.5 Comparison

Ratios are InferGround over the competitor for throughput, and the competitor over InferGround for TTFT and TPOT, so above 1× means InferGround is better.

**Official throughput, C256 (node B).** The same method on the same node, on 2026-12-02. InferGround (the release build at a context limit of 9,472), vLLM and SGLang alternated in one window, two server starts each with one measured run; TensorRT-LLM's two best configurations then alternated on the same node the same evening, two starts each. Every run ran under a 200 ms GPU sampler that found no host stall in any measured window, and every run completed all 512 requests with full-length outputs. Each figure is the mean of an engine's two runs.

| Metric | InferGround | vLLM | SGLang | TensorRT-LLM | vs vLLM | vs SGLang | vs TensorRT-LLM |
|---|---|---|---|---|---|---|---|
| Output throughput, tok/s | **8,468.0** | 5,843.3 | 7,430.2 | 7,194.5 | 1.45× | 1.14× | 1.18× |
| TTFT p50, s | 8.09 | 4.89 | 8.07 | **4.54** | **0.60×** | **0.997×** | **0.56×** |
| TTFT p90, s | **14.7** | 16.1 | 16.3 | 16.6 | 1.09× | 1.11× | 1.13× |
| TPOT p50, ms | **21.9** | 39.3 | 26.3 | 26.0 | 1.79× | 1.20× | 1.19× |
| TPOT p90, ms | **28.2** | 40.4 | 32.0 | 35.3 | 1.43× | 1.14× | 1.25× |

- The two runs, tok/s: InferGround 8,471.7 and 8,464.2; vLLM 5,816.8 and 5,869.8; SGLang 7,427.4 and 7,433.1; TensorRT-LLM 7,263.7 and 7,125.3.
- Each competitor in its best configuration: vLLM 0.34.0 configuration C (no speculative decoding; [vLLM](#32-vllm)), SGLang 0.5.23 with the recipe above, TensorRT-LLM 1.3.0 configuration T2 with three MTP draft tokens ([TensorRT-LLM](#34-tensorrt-llm)). TensorRT-LLM's other candidate, T1 with one draft token and the KV cache at 85% of free memory, averaged 6,650.4 tok/s over its two runs in the same evening (6,900.9 and 6,399.8).
- The single runs in the vLLM, SGLang and TensorRT-LLM sections above are earlier tuning runs; this table uses only the runs listed here.
- Node A, earlier SGLang 0.5.23 measurements with the same recipe and method: 7,482 and 7,466 tok/s.

**Where a competitor is better:**
- **Official TTFT p50.** TensorRT-LLM 4.54 s and vLLM 4.89 s against our 8.09 s; SGLang's 8.07 s is level with ours.
- **SGLang, soak_mix throughput and request latency.** 8,965.6 against our 8,330.1 tok/s (we reach 0.93× of SGLang). Under this profile SGLang's ShareGPT chat requests finish sooner (latency p50 6.38 against 7.12 s, p90 24.3 against 28.2 s), and its median long-document, structured-output and tool-call requests finish sooner too (latency p50 2.34, 1.38 and 2.39 s against 2.63, 1.75 and 2.75 s). Cause: the decode of every running request pauses for each of our prefill steps; SGLang also pauses decode for prefill, but gathers arrivals into fewer prefill batches and prefills a long prompt in one chunk.

**Mixed load (node A).** `perf.mix` at concurrency 256, prefix cache off on both engines, InferGround at a context limit of 9,472 ([mixed load](#23-mixed-load)). InferGround and SGLang alternated on node A in one window, two server starts each, every run under a 200 ms GPU sampler that found no host stall in any measured window; each figure is the mean of the two runs. SGLang 0.5.23 with the recipe above, plus its DeepSeek-V4 tool-call and reasoning parsers. vLLM and TensorRT-LLM: not measured.

| Profile | InferGround tok/s | SGLang tok/s | vs SGLang | InferGround TTFT p50 / p90, s | SGLang TTFT p50 / p90, s |
|---|---|---|---|---|---|
| greedy | **11,952.2** | 9,982.5 | 1.20× | **0.79** / **1.03** | 1.03 / 3.23 |
| t07 | **11,222.6** | 9,153.7 | 1.23× | **0.83** / **1.05** | 0.94 / 6.57 |
| schema10 | **11,571.8** | 9,847.2 | 1.18× | **0.75** / **1.03** | 0.97 / 3.05 |
| disconnect5 | **11,324.4** | 9,675.8 | 1.17× | **0.84** / **1.05** | 1.03 / 3.03 |
| soak_mix | 8,330.1 | **8,965.6** | **0.93×** | **0.89** / **1.26** | 1.00 / 4.72 |

- The two runs, tok/s, InferGround / SGLang: greedy 11,980.5 and 11,924.0 / 9,950.3 and 10,014.8; t07 11,266.8 and 11,178.4 / 9,118.4 and 9,189.0; schema10 11,598.2 and 11,545.4 / 9,792.5 and 9,901.9; disconnect5 11,352.7 and 11,296.0 / 9,617.8 and 9,733.9; soak_mix 8,383.5 and 8,276.8 / 8,981.0 and 8,950.2.
- soak_mix latency p50 / p90 by kind, InferGround against SGLang: long documents 2.63 / 3.20 against 2.34 / 5.69 s, structured output 1.75 / 2.25 against 1.38 / 5.29 s, tool calls 2.75 / 4.15 against 2.39 / 4.50 s, ShareGPT chat 7.12 / 28.2 against 6.38 / 24.3 s.

## 4. How to reproduce

The results of this release and the competitor measurements on this page were all measured with testkit (`testkit/` in this repository) and the commands below. Paths in angle brackets are yours. Each command was checked against testkit's CPU fake server before publication. Run them with the `testkit` command that installing testkit puts on your PATH: at the repository root, `python -m testkit` finds the `testkit/` directory before the installed package and fails to import.

### 4.1 What you need

- One node with 8× B200 connected by NVLink 5, NVIDIA driver 580.159.04 (CUDA 13.0). No other job on its GPUs, and no build or other heavy load on its host, while a measurement runs.
- Weights: `deepseek-ai/DeepSeek-V4-Pro` at revision `b5968e9190ef611bbf34a7229255be88a0e937c1`. Put its 64 `model-*.safetensors` shards and its `model.safetensors.index.json`, `config.json`, `generation_config.json`, `tokenizer.json` and `tokenizer_config.json` in one directory, `<weights>`. For exactly these files, `testkit weights-id <weights>` prints `02ae6bc455fe5732599237b72646447dd1e094315db20d2d425f303bb582f7ea`, the identity in testkit's model profile and in every result on this page.
- InferGround: `./build.sh --model dsv4pro --hw b200x8` at the release tag builds `./target/release/inferground` ([quick start](../../../docs/en/quickstart-dsv4pro.md)).
- testkit: `pip install -e 'testkit[corpus]'` (Python 3.10 or newer; we used 3.12). The `corpus` extra adds transformers 5.19.0 and huggingface_hub 1.33.0, which generating the official corpus (4.2) needs.
- Competitors, each in its own Python 3.12 environment:
  - vLLM: `pip install vllm==0.34.0`.
  - SGLang: the source at commit `297e54fd` (tag `v0.5.23`) of https://github.com/sgl-project/sglang, installed with `pip install -e python` from that checkout, over the published CUDA 13.0 wheels of its dependencies (torch 2.14.1+cu130, sglang-kernel 0.4.10, flashinfer-python 0.7.2 with flashinfer-jit-cache 0.7.2+cu130).
  - TensorRT-LLM: `pip install tensorrt_llm==1.3.0`.
  - Their launch commands and environment variables are in [vLLM](#32-vllm), [SGLang](#33-sglang) and [TensorRT-LLM](#34-tensorrt-llm).

### 4.2 Prepare the official corpus

perf.official sends the 512 prompts of the corpus `official-c256-sharegpt-dsv4`: token ids drawn from ShareGPT with the procedure of SGLang bench_serving's `random` data set (input 8,192 tokens, 512 prompts, seed 42) and the DeepSeek-V4-Pro tokenizer at the revision above. Token ids are not distributed. testkit generates the file on your machine: it downloads ShareGPT and the tokenizer files at that revision (no model code runs), generates the prompts and checks the file's sha256 against `testkit/data/MANIFEST`. The same command builds `prompts-512` and `conversations-256`, the ShareGPT prompts and conversations that the mixed load and the low-concurrency cases send:

```
testkit data import official-c256-sharegpt-dsv4 prompts-512 conversations-256 --allow-network
```

It prints each file's sha256 after checking it; a file that differs from the manifest is an ERROR:

```
official-c256-sharegpt-dsv4: ok (0f9077696fc8bb1053aff66c0d6ac83fe1de2521059ac78ecd06cbbdec3488f0)
prompts-512: ok (03be3d3bde89d53794954b5e7c1f2b34fdafc216f7e4fdd8792e6a1ea26f6555)
conversations-256: ok (7b38341c51ced8840918ec37a514fce192d611fd26285e821c5af4d8c9be3247)
```

The first value is the corpus's `generate.sha256` in the manifest. The corpus's `sha256` there (`d1771200…`) is the file we measured with, which holds the same 512 prompts inside a wrapping object; testkit accepts either. The files go to `testkit/data/cache` (set `TESTKIT_DATA` to put them elsewhere). `--tokenizer <weights>` takes the tokenizer from your weights directory instead of downloading it.

### 4.3 Measure InferGround

The commands below pass `--serve-args "--max-model-len 9472"`, the context limit the numbers on this page were measured at; without it the server starts at the default 1,048,576 and sets aside the long-context region.

Official throughput ([2.1](#21-official-throughput-c256), [3.5](#35-comparison)). One command is one server start: 64 untimed warmup requests, a prefix-cache flush, then one measured pass of 512 requests at concurrency 256. The tables on this page are the mean of two starts, so run it twice with different `--out` directories:

```
testkit baseline --engine inferground --engine-version 2026.12.7 \
  --engine-config "inferground serve --max-model-len 9472" --model dsv4pro --hw b200x8 --suite perf --only perf.official \
  --launch ./target/release/inferground --model-path <weights> --serve-args "--max-model-len 9472" \
  --out runs/inferground-official-1
```

`testkit baseline` records the measurement instead of judging it against a stored InferGround number, and writes the record under `<out>/baselines`, leaving `testkit/baselines` as it is. `testkit run` with the same options measures the same way, and its verdict is ERROR when no InferGround number is stored.

Mixed load ([2.3](#23-mixed-load), [3.5](#35-comparison)): the five profiles on one server start, each with 45 s of warmup, a 180 s window and up to 60 s of drain. testkit starts InferGround with the prefix cache off for this case and checks it with `serve --print-config`. Record SGLang's mixed load first ([4.4](#44-measure-a-competitor)): this command judges against it, and without a reference at the same concurrency its verdict is ERROR, with the measurements still in `result.json`.

```
testkit run --model dsv4pro --hw b200x8 --suite perf --only perf.mix \
  --launch ./target/release/inferground --model-path <weights> --serve-args "--max-model-len 9472" \
  --out runs/inferground-mix-1
```

Low concurrency (C1 / C16 / C64; not measured on this page):

```
testkit run --model dsv4pro --hw b200x8 --suite perf --only perf.latency \
  --launch ./target/release/inferground --model-path <weights> --out runs/inferground-latency-1
```

### 4.4 Measure a competitor

testkit starts and stops the engine itself from `--launch-cmd`: the launch command of the engine's section above, as one string, with `--port {port}` (testkit substitutes a free port), `--host 127.0.0.1` and the served name `deepseek-v4-pro` added, and its environment variables in front. Run each command twice, as for InferGround.

vLLM, configuration C. testkit flushes the prefix cache after the warmup through `/reset_prefix_cache`, which `VLLM_SERVER_DEV_MODE=1` enables:

```
testkit baseline --engine vllm --engine-version 0.34.0 \
  --engine-config "vllm serve, configuration C" --model dsv4pro --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "<vLLM launch command>" --dialect vllm --ready-timeout 3600 --out runs/vllm-official-1
```

SGLang, official throughput. The recipe runs with `--disable-radix-cache`; testkit still calls `/flush_cache` after the warmup:

```
testkit baseline --engine sglang --engine-version 0.5.23 \
  --engine-commit 297e54fd --engine-config "sglang launch_server, the recipe above" --model dsv4pro --hw b200x8 \
  --suite perf --only perf.official --launch-cmd "<SGLang launch command>" --dialect sglang --ready-timeout 3600 \
  --out runs/sglang-official-1
```

SGLang, mixed load: the same launch command with `--tool-call-parser deepseekv4 --reasoning-parser deepseek-v4` added. testkit reads `disable_radix_cache` from `/get_server_info` to confirm the cache is off. Then merge the record into `testkit/baselines`, where it replaces the stored SGLang reference, so that the InferGround mixed-load command of 4.3 is judged against your own measurement (without `--apply`, `baseline-merge` only lists what it would add or replace):

```
testkit baseline --engine sglang --engine-version 0.5.23 \
  --engine-commit 297e54fd --engine-config "sglang launch_server, the recipe above with the tool and reasoning parsers" \
  --model dsv4pro --hw b200x8 --suite perf --only perf.mix --launch-cmd "<SGLang launch command with the parsers>" \
  --dialect sglang --ready-timeout 3600 --out runs/sglang-mix-1
testkit baseline-merge runs/sglang-mix-1/baselines --apply
```

TensorRT-LLM: testkit has no engine id for it, so it runs as a server under test with the vLLM request dialect, and its verdict is ERROR for want of an InferGround number; the measurement is complete. `trtllm-serve` has no prefix-cache flush endpoint (testkit records the 404); `enable_block_reuse: false` in its configuration file keeps the warmup from being reused.

```
testkit run --model dsv4pro --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "<trtllm-serve launch command>" --dialect vllm --ready-timeout 3600 --out runs/trtllm-official-1
```

### 4.5 Read the result

Each run writes `<out>/result.json`.

- Official throughput: `cases[0].metrics.runs[0]` holds `output_tok_per_s`, `ttft_s.p50` / `ttft_s.p90` and `tpot_s.p50` / `tpot_s.p90` (seconds; the tables show TPOT in milliseconds), and `ok`, `requests` and `short_outputs`: a run counts only with 512 of 512 requests and no short output.
- Mixed load: `cases[0].metrics.phases.<profile>` holds `output_tok_per_s`, `ttft_p50_s`, `ttft_p90_s` and `failed`; soak_mix's latency by kind is in `phases.soak_mix.by_kind.<kind>.latency_s`.
- `guard` holds averages testkit sampled every 2 s during the run: the load generator's CPU, the host's CPU (`system_cpu_pct`) and the busiest GPU's utilization. `"guard": "ok"` means the load generator was not CPU-bound and the GPUs reported; it does not judge other load on the host, so check `system_cpu_pct` yourself (the runs in the comparison tables: 3–6% during the official runs, 5–6% during the mixed-load runs).
- `testkit compare runs/inferground-official-1 runs/sglang-official-1` prints the two runs case by case.

### 4.6 Keep the comparison fair

- Measure every engine on the same node in one window, alternating the engines, with at least two server starts each, as [3.5](#35-comparison) did.
- Keep the host quiet, and check `system_cpu_pct` in each result (4.5). Our runs also ran under a 200 ms GPU sampler (an internal tool, not part of testkit) that rejects a run when any gap between its samples inside a measured window exceeds 1 s, a sign that the host stalled; none of the runs in the comparison tables was rejected.
- Noise: in the comparison tables, the two starts of an engine differ in official throughput by 0.1% of their mean (InferGround), 0.9% (vLLM), 0.1% (SGLang) and 1.9% (TensorRT-LLM, configuration T2; 7.5% for T1), and in mixed-load throughput by at most 1.3% in any profile. Three starts of the InferGround release build on node A spread over 2.3% (8,335.9 to 8,532.6 tok/s, [official throughput](#21-official-throughput-c256)). Read a difference of about 2% between two runs of InferGround, vLLM or SGLang as noise, and measure TensorRT-LLM more than twice.

## 5. Distance to the hardware limit

### 5.1 Attainable bound

The attainable bound is the measured throughput plus the expected gains of the work listed in [next optimizations](#6-next-optimizations), each row with its basis, a range and a confidence. Both sections use that one table.

| | Official throughput, node A | soak_mix, node A |
|---|---|---|
| Release, measured (context limit 9,472) | 8,484.9 tok/s ([2.1](#21-official-throughput-c256)) | 8,330.1 tok/s ([2.3](#23-mixed-load)) |
| Gain of the planned work | +5.8–13.7% | +19–61% |
| Attainable bound | 8,980–9,650 tok/s | 9,950–13,410 tok/s |
| Release, share of the bound | 88–95% | 62–84% |
| Best competitor on the same node | SGLang 7,482 and 7,466 tok/s (two earlier runs, [3.5](#35-comparison)) | SGLang 8,965.6 tok/s ([3.5](#35-comparison)) |

The rows for the official method were priced on the profiled build with the release's official configuration (8,601 tok/s, mean of four runs on node A), on this composition of its 60.96 s window:

| Phase | Steps | Time | Per step |
|---|---|---|---|
| Prefill | 64 | 30.7 s | 477.5 ms |
| Decode, full batches | 1,022 | 29.2 s | 28.3 ms |
| Decode tail, switches and client edges | 34 | about 1.1 s | — |

- **Official throughput.** A decode row saves its time once per full decode step, a prefill row once per prefill step; the rows together save 3.3–7.4 s of the window, and that fraction of the window is the gain applied to the release's 8,484.9 tok/s. The two rows with high confidence (7 and 8) add +1.2–1.8% on their own.
- **soak_mix.** The decode rows shorten its decode steps (33.7 ms each under this profile), row 2 shortens them further, and row 1 changes how much of the wall clock decode gets; these multiply. Without row 1, which has low confidence, the gain is +13–30%. The release reaches a smaller share of the bound here than in the official method because the largest item, row 1, is a change of structure that the official method does not need: its 512 requests arrive in two waves of 256, so decode seldom waits for prefill.
- **Overlaps and the power cap.** No two rows count the same time: each row lists its own kernels, and rows 5 and 6 split MegaMoE's time below its plateau into the protocol and the imbalance between ranks, as measured ([where the time goes](#52-where-the-time-goes)). Prefill runs under the power cap, where kernel time saved turns into step time only in part; prefill savings count at 2/3 of the kernel time, the share measured twice ([where the time goes](#52-where-the-time-goes)).
- **Not in the bound.** Work that changes the release's data types or its single draft token: FP4 × FP4 prefill projections (+5.8% measured, with an accuracy loss) and deeper MTP (estimated +2–5%; [not planned](#6-next-optimizations)).
- **Theoretical bound, for reference only:** 31.4 s for the official window, 16,700 tok/s. It runs prefill at the tensor-core peaks measured on this hardware (FP8 4.23 PFLOPS and BF16 2.16 PFLOPS with cuBLASLt, FP4 at twice the FP8 rate; 2.06e17 FP4, 1.98e17 FP8 and 4.39e16 BF16 FLOP over the 8 GPUs: 11.4 s) and decode at 6.75 TB/s with every GPU reading all its weights each step (1.08e15 B: 20.0 s), with no other cost and an ideal schedule. The rest of the distance is not work we know how to do on this hardware with the release's data types: prefill runs at the power cap, so a faster kernel mostly lowers the clock of the others; the cross-GPU dispatch and combine of every MoE layer and the wait for the slowest-clocked GPU are costs of expert parallelism that no known kernel removes; and a decode step's 2,645 kernels, which the model's structure sets (mHC with a four-way residual, compressed sparse attention with an indexer, the MTP layer), already run near the latency floor of dependent kernels.

### 5.2 Where the time goes

Profiled with GPU counters on GPU 0 of the same build (profiling slows decode steps by 2.6% and prefill steps by 3.5%).

**Decode**, 29.05 ms per verify step (DRAM read 52.4% of peak over the step, tensor cores 10.5%, clock 2,130 MHz): bound by weight reads.

| Component | ms per step | Share | Utilization |
|---|---|---|---|
| MegaMoE (routed experts, dispatch and combine) | 15.17 | 52.2% | DRAM read 66.3% |
| Dense GEMMs (attention projections) | 4.21 | 14.5% | DRAM read 29.3% |
| mHC chain | 2.03 | 7.0% | latency-bound |
| Sparse attention | 1.21 | 4.2% | |
| No kernel running | 1.20 | 4.1% | |
| cuBLASLt (BF16 projections, router, head) | 1.14 | 3.9% | |
| Quantization and RoPE | 1.11 | 3.8% | |
| Indexer chain | 0.71 | 2.4% | |
| LM head and NCCL | 0.70 | 2.4% | |
| Routing, pre-dispatch, other | 1.03 | 3.5% | |

- **MegaMoE.** A typical call takes 236 µs. From 60 to 180 µs its weight reads run at the plateau, 84.5% of DRAM peak (about 6.75 TB/s). The start loses about 18 µs against the plateau: the dispatch protocol counts the tokens of each expert, waits at a barrier for all ranks and pulls the token rows over NVLink, while only the shared expert can compute. The end loses about 30 µs: about 20 µs of fixed protocol (the last L2 tasks, the combine, the final barrier) and about 10 µs of waiting for the busiest rank. Over the 62 calls of a step that is 3.0 ms. Rebalancing every call perfectly in a benchmark saves 0.71 ms per step (rows 5 and 6 of the [next optimizations](#6-next-optimizations)).
- **Small kernels.** A step launches 2,645 kernels. The gaps between kernels inside a step add up to 0.59 ms, with a median of 0.45 µs: kernels follow each other with no launch delay to recover. Between steps, the host round trip takes 0.38 ms.

**Prefill**, 494.4 ms per step (tensor cores 46.0%, DRAM read 18.3%, clock 1,495 MHz): bound by power.

| Component | ms per step | Share | Utilization |
|---|---|---|---|
| Dense GEMMs (FP8 × FP8: attention projections, shared experts) | 139.5 | 28.2% | tensor 66.7% |
| MegaMoE (W4A4 routed experts) | 128.4 | 26.0% | tensor 45.3%, NVLink 31.5% |
| Fused sparse attention | 81.5 | 16.5% | tensor 53.6% |
| mHC chain | 48.4 | 9.8% | DRAM read 42.5% |
| No kernel running | 33.2 (about 16 unprofiled) | 6.7% | |
| Quantization and RoPE | 22.7 | 4.6% | |
| cuBLASLt | 13.2 | 2.7% | |
| Routing, pre-dispatch, indexer, other | 22.1 | 4.5% | |

- **The power cap.** It is active 99% of the prefill time, and the clock drops to 1.42–1.50 GHz against 1.965 GHz unconstrained. A kernel that keeps more units busy slows the clock of the others, so kernel time saved turns into step time only in part: injecting 12.2 ms of idle time per step lengthened the step by 8.0 ms, and the online expert balancing saved 13.7 ms of MoE kernel time and 8.7 ms of step time. Balancing the MoE perfectly across ranks makes the MoE layer only 4.1–4.2% faster: the clock falls from 1,516 to 1,442 MHz when all 8 GPUs run fully loaded at once.
- **The dense GEMMs** already have the highest tensor-core use of the step. Alone under the cap they run at 2.5–2.8 PFLOPS; no faster FP8 kernel has been measured under the cap.
- **The slowest GPU sets the pace.** Under the same power cap the GPUs run at different clocks (in the profiled window one ran at 1,388 MHz, the others at 1,425–1,493 MHz). Each MoE call waits at its first barrier for the last GPU to arrive: the others wait about 280 µs per call, 4–4.6% of their prefill time. This is a property of the node, not of the engine.
- **MoE exchange.** Even perfectly balanced, a prefill MoE layer takes 14.0 J against about 10.2 J for the same multiplications as plain FP4 GEMMs; the difference, about 30 ms per step, is the cross-GPU dispatch and combine that expert parallelism needs. Its last part, the combine, reads 822 MB per call at up to 62% of DRAM peak, bound by the round trip of each warp (11.8 ms per step).

**Mixed load.** Node B, `perf.mix` at concurrency 256 with the release defaults at a context limit of 9,472, the workers' step timing lines on.

| | greedy profile | soak_mix |
|---|---|---|
| Output throughput, tok/s | 11,993 | 8,515 |
| Wall clock inside decode | 88.9% | 70.8% |
| Decode interruptions per second (each a prefill step and the switches around it) | 0.91 | 1.68 |
| Mean length of an interruption | 122 ms | 174 ms |
| Decode steps per second | 28.7 | 21.0 |
| Wall clock per decode step | 31.0 ms | 33.7 ms |

- A prefill step pauses decode on all 8 GPUs and costs about 103 ms + 47 µs × the tokens of its busiest GPU, so its fixed part dominates. soak_mix has 10% long prompts (104–5,229 tokens), which triples the prefill tokens per second against the greedy profile.
- 132 of soak_mix's 302 decode stretches in the window lasted one step: a wave of new prompts often needs more than one prefill step, and a decode step runs between them.
- A decode step under soak_mix costs 2.7 ms more: a one-step decode stretch cannot use the workers' continued verify steps, two thirds of the requests sample (temperature above 0), and grammar-constrained requests add a mask exchange per step.

## 6. Next optimizations

One row per piece of work; [the attainable bound](#51-attainable-bound) is the measured throughput plus these gains. Rows are ordered by the upper end of their larger gain. A gain for the official method is the time a row saves from the 60.96 s window of [5.1](#51-attainable-bound); a gain for soak_mix is against the release's soak_mix throughput. Confidence says how sure the estimate is: high when the saving was measured with the kernel or change itself, medium when part of it was measured, low when it rests on a model of the cost.

| # | Work | Basis | Saving | Official | soak_mix | Size | Confidence |
|---|---|---|---|---|---|---|---|
| 1 | Prefill steps that stop pausing decode: capture variable prefill steps in graphs, let GPUs without prefill rows skip their MoE work, and run the running requests' decode rows in the same step | soak_mix: 1.68 decode interruptions per second of 174 ms each, 29% of the wall clock; a prefill step costs about 103 ms + 47 µs × the tokens of its busiest GPU; holding new prompts back cut the interruptions but left slots empty, and deferring a wave's continued chunks did not cut them (below) | low end: one decode step per prefill step (1.68 against 21.0 decode steps per second), less the cost of the decode rows in that step; high end: only the prefill's per-token work remains, and decode's share of the wall clock rises from 71% to 88% (the greedy profile has 89%) | — | +6–24% | large: the verify graph beside variable-length prefill in one step | low: the current mixed step runs eagerly and drops drafts (soak_mix −44% with it) |
| 2 | Hide the serve's per-step work under the mixed load (grammar masks and plans) behind the graph replay; send a mask only to the GPU that holds its request | the workers wait 2.5 ms longer per decode step under soak_mix than under the greedy profile | 1.25–2.5 ms per decode step (half or all of it hidden) | — | +4–8% | medium | medium |
| 3 | Fuse decode small kernels: the routing chain, the step's tail, the mHC boundaries, the two q-LoRA norms with their quantization | the routing chain takes 17 µs per layer (gate GEMM, split-K, router, elementwise, pre-dispatch); the step's tail 0.82 ms, of which argmax and head mixing read serially (2 × 73 and 2 × 61 µs); the mHC boundaries 37 µs per layer, of which a fused prototype saved 0–4 µs per boundary; the q-LoRA norms 9.7 µs per layer. The step's small kernels already run near the latency floor of dependent kernels in a graph (1.0 µs for an empty kernel, 5.9 µs for a 64-row kernel), so only fewer kernels help | 0.55–1.55 ms per decode step: routing 0.25–0.6, tail 0.2, mHC 0–0.5, q-LoRA 0.1–0.25 | +0.9–2.7% | +1.7–4.8% | large: several new or rewritten kernels, each in both decode graphs | medium |
| 4 | Decode dense GEMMs (wq_b, wo_b, wqkv_a, WoA; 4.21 ms per step): a kernel structure that keeps more bytes in flight on each SM | they read their weights at 4.6–4.9 TB/s with a cold cache, whatever the tile shape: the bytes each SM must read set the time, and split-K would cut them by 12.5%; MegaMoE streams weights at 6.2–6.75 TB/s in the same step | 0.5–1.1 ms per decode step: split-K at the low end, MegaMoE's rate plus 1.5 µs per call at the high end | +0.8–1.9% | +1.5–3.4% | large: a new GEMM kernel | low |
| 5 | MegaMoE protocol: in decode, a shorter start (expert counts, barrier, token pull) and end (L2-only tail, final barrier) of each call; in prefill, a deeper pipeline for the combine reads | decode: about 40 µs of each call is fixed protocol, in seven or eight steps of 2–9 µs each (clock probes inside the kernel); prefill: the combine takes 11.8 ms per step, bound by the round trip of each warp | decode 11–17 µs per call, 0.68–1.05 ms per step; prefill a sixth to a third of the combine, 1.3–2.6 ms per step after the power cap | +1.3–2.1% | +2.1–3.2% | large: a branch of the DeepGEMM kernel that changes its cross-rank protocol | low: estimated step by step from the probes, not measured |
| 6 | Replicate the hottest experts, so that no rank reads many more expert tiles than the others in a step | the online expert balancing already removed 2/3 of the placement's imbalance; rebalancing every call perfectly in a benchmark saves 0.71 ms per decode step (the busiest rank's tiles fall from 42.0 to 38.9) and makes the prefill MoE 4.1–4.2% faster; one extra copy of one expert in every layer takes 2.2 GB per GPU | half or all of the benchmark: decode 0.35–0.71 ms per step, prefill 1.5–3.1 ms per step after the power cap | +0.8–1.5% | +1.0–2.2% | medium | medium |
| 7 | Decode fused attention: FlashMLA's fused decode kernel (norm, RoPE, attention, inverse RoPE, cast) in both decode graphs, as prefill already does | benchmarked on the step's shapes, then scaled to the step's cache misses: C4 layers 41.3 → about 36.5 µs, C128 layers 21.7 → about 15.8 µs, and the shared schedule metadata (22.7 µs per step) is no longer needed | 0.25–0.45 ms per decode step | +0.4–0.8% | +0.7–1.4% | medium: an existing kernel | high |
| 8 | Prefill host gaps: queue the remaining eagerly launched kernels while long kernels run | about 16 ms per prefill step without profiling; 2/3 of idle time is step time under the power cap | 7–10 ms per prefill step | +0.7–1.1% | — | small: host orchestration only, outputs unchanged | high |
| 9 | Decode host round trip: issue the next step before the host has the previous step's results | 0.38 ms per step between the last kernel of one step and the first of the next | 0.2–0.38 ms per decode step | +0.3–0.6% | +0.6–1.1% | medium: a change of the step protocol | medium |
| 10 | Prefill fused attention: raise its tensor-core use (54%) toward the dense GEMMs' (67%) | FlashMLA's fused kernel is the best known kernel of its kind; at the dense GEMMs' rate it would take 15 ms less per step | 0–9.8 ms per prefill step after the power cap | +0–1.0% | — | large: inside the FlashMLA kernel | low |
| 11 | Prefill mHC and quantization at the HBM rate: the three mHC boundary kernels at the speed of plain copies of the same bytes; the GEMM-input quantizations merged into the kernels that produce their inputs | the mHC kernels run at 86% of copy kernels with the same bytes (up to 44 µs per boundary); a fused pre + quantization prototype saved 24 µs per call; the quantization before wo_b at the HBM rate saves about 50 µs | 2.0–5.9 ms per prefill step after the power cap | +0.2–0.6% | — | medium | medium |
| 12 | Long prompts on one GPU (mixed load): split a long prompt across GPUs, or use variable chunks of 4,096 or 8,192 rows | a step's time is set by its busiest GPU, and a long prompt lands on one GPU; soak_mix prefill steps average 171 ms with 2,048-row chunks, against 120 ms with short prompts only | not estimated | — | not counted | medium | — |
| | **All rows** | no overlaps between rows; prefill savings at 2/3 of kernel time | official: 3.3–7.4 s of the window | **+5.8–13.7%** | **+19–61%** | | |

Tried and not adopted:
- **A minimum interval between prefill waves** (mixed load, node B, `perf.mix` at 256). Holding new prompts until 1.4 / 1.8 / 2.2 s after the last wave cut decode interruptions from 1.78 to 1.22–1.35 per second.
  - soak_mix rose by 1.2% / 3.7% / 3.6%, and the greedy profile fell by 1.1% / 3.4% / 6.7%: slots freed while a wave waits stay empty.
  - The release keeps the interval off.
- **A wave's continued chunks wait for the next wave** (mixed load, node B, `perf.mix` at 256). One-step decode stretches fell from 132 to 108, but decode interruptions did not (302 to 319 in the window): at concurrency 256 new prompts arrive in almost every pass. soak_mix changed by −1.0%. The release keeps it off; row 1 is the next attempt at these interruptions.

Not planned:
- **FP4 × FP4 prefill projections and shared experts.** Measured: +5.8% official throughput. A code-continuation accuracy test fell by 0.67 points of edit similarity, beyond its noise, so this stays out of the defaults.
- **Deeper MTP.** Replaying the release's own official outputs, a second draft chained from the NextN layer's own guess is accepted 68% of the time (2.68 tokens per step against 2.00), while each extra draft pass lengthens the step (SGLang, same kernels: 30.5 ms with one draft, 33.3 ms with two); the estimate is +2–5%, and the verify graph would need more lanes.

Known gaps of this page: low concurrency (C1 / C16 / C64) was not measured; LongBench v2 was not run (its prompts exceed the 9,472-token context limit the accuracy suites ran at); the official and mixed-load numbers were measured at a context limit of 9,472, not at the default 1,048,576.
