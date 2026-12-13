# GLM-5.3 on 8x B200: performance

This page records what this release measures, what the other engines that serve GLM-5.3 measure on the
same machine with the same method, how far the result is from what the hardware can physically do, and
what we plan to do next. Every number comes from a run we can point to; a cell that was not measured
says so.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.7 |
| Hardware | 8x NVIDIA B200 (183 GB HBM3e each, 1,000 W power limit), NVLink 5 all-to-all, in one node. Every result on this page comes from one node, except the newer-version checks and tuning sweeps of the competitor section, which ran on a second, identical node (same GPUs, driver and power limit) and are compared only with runs on that second node |
| Driver / CUDA | driver 580.159.04, CUDA 13.0 |
| Model | GLM-5.3 (`zai-org/GLM-5.3`, the FP8 checkpoint): 78 layers (3 dense, 75 MoE), 256 routed experts top-8 plus one shared expert, DeepSeek sparse attention (MLA with a top-2048 indexer; 21 layers run the indexer, the other 57 reuse the previous indexer's top-k), one MTP layer |
| Weight formats | FP8 e4m3 with 128x128 block scales for every projection and expert; router gate, MTP `eh_proj` and the vocabulary head BF16 |
| KV cache | FP8 e4m3 latent (576 B per token per layer) plus the FP8 indexer key (132 B per token per indexer layer) |
| Parallel layout | attention data parallel over 8 GPUs (32 running requests per GPU), experts parallel over 8 GPUs (32 routed experts per GPU); no tensor parallel |
| Speculative decoding | MTP with 3 draft tokens plus lookup drafts from the request's own history, on by default |
| Prefill | chunked, 4,096 rows per GPU per step; prompt rows and verify rows share a step (mixed steps) |
| Context | up to 1,048,576 tokens per request (`--max-model-len`); with MTP drafts on, prompt plus `max_tokens` at most 1,048,572 |
| Prefix cache | off by default (`[scheduler] prefix_cache = true` turns on the GPU tier; the host-memory tier also needs `--kv-host-cache-size auto` or a size, see 2.2); every performance run below states its setting |

All runs on this page use the release defaults unless a row says otherwise.

## 2. Results of this release

### 2.1 Method

All numbers come from the test kit shipped in this repository (`testkit/`), run against a server the kit
starts itself.

- **Official throughput (`perf.official`)**: 512 requests, each 8,192 prompt tokens (ShareGPT text
  tokenized to fixed length, sent as token ids) and exactly 1,024 output tokens (`ignore_eos`), 256
  concurrent clients in a closed loop, greedy, streamed `/v1/completions`. The method follows SGLang's
  `bench_serving`: 64 warm-up requests, then a prefix-cache flush, 1 s pause, a synchronised start, and
  the window from release to the last response. Throughput is output tokens over that window.
  The InferGround runs use the release defaults, prefix cache off. The prompts share no prefixes, so
  with the cache on the window has no cache hits either; turning it on then moves throughput by -0.1%
  (see 2.2) and by -0.3% in an earlier set of four runs per arm, both within the run-to-run spread.
  TTFT and TPOT are per request percentiles. Every run's test-kit guard is `ok` (the client and the
  host did not limit it). An internal 200 ms GPU and host sampler, not part of this release, also runs
  beside each timed run; a host stall over 1 s inside the window voids the run.
- **Latency tiers (`perf.latency.c1/c16/c64`)**: closed-loop clients at concurrency 1, 16 and 64 sending
  short chat requests: the test kit's ShareGPT prompt set `prompts-512` (prompt text of 4 to 675 tokens,
  median 29, plus the chat template), streamed `/v1/chat/completions`, greedy, exactly 256 output tokens
  (`ignore_eos`); 32, 256 and 512 requests per tier. Each tier has an untimed warm-up at the same
  concurrency and a cache flush before it; TTFT and TPOT are per request percentiles. These requests are
  much shorter than the official ones, so the tiers show the decode step at small batches, not the
  official workload at lower concurrency.
- **Mixed load (`perf.mix`)**: five phases of 180 s each, real ShareGPT conversations plus the phase's
  special requests (greedy, temperature 0.7, JSON-schema output, client disconnects, and a soak mix of
  long documents, tools and structured output), all at concurrency 256; prefix cache off on both sides; the
  ratio is our output tokens per second over the competitor's on the same phase.
- **Correctness and accuracy**: the `correctness` and `accuracy` suites; references are SGLang and vLLM
  on the same machine.

Each reading says how many runs it is and whether it is a mean or a median.

### 2.2 Official throughput (C256, 8,192 in / 1,024 out)

| Run | Prefix cache | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---:|---:|---:|
| start 1 | off | 7,319.3 | 2.59 s / 19.4 s | 30.3 ms / 30.6 ms |
| start 2 | on | 7,371.1 | 2.58 s / 19.3 s | 30.3 ms / 30.6 ms |
| start 3 | on | 7,345.5 | 2.58 s / 19.4 s | 30.4 ms / 30.7 ms |
| start 4 | off | 7,357.7 | 2.61 s / 19.4 s | 30.1 ms / 30.5 ms |
| start 5 | off | 7,427.5 | 2.59 s / 19.3 s | 30.2 ms / 30.6 ms |
| **mean, cache off (default)** | | **7,368** (3 runs) | | |
| mean, cache on | | 7,358 (2 runs) | | |

Five server starts of the release candidate on one node, one run each: off, on, on, off, then one more
run with the cache off, because a build was using the host's CPUs during the first two (load average
41 and 35 against 11-18 for the others). Every run was judged clean by the sampler (no host stall in the
timed window), so all count. With the prefix cache on the mean is 0.1% lower, within the spread of the
cache-off runs (1.5%). The test kit's baseline for this release (three starts on an earlier build) is
7,377 with a run-to-run spread of 0.85%.

With the host-memory tier on as well (`--kv-host-cache-size auto`, 512 GiB on this host) the same test gives
7,157.6 tok/s (mean of 2: 7,157.8, 7,157.4), 1.9% below the tier off measured in the same session
(7,299.1, mean of 2: 7,335.4, 7,262.7), with TPOT p50 about 2% higher and TTFT about the same. The
prompts share no prefixes, so the tier only costs here: every page is also written to host memory.

The high TTFT p90 is the burst at the start of the test: 256 requests, about 2.1 million prompt tokens,
arrive at once and queue for prefill.

### 2.3 Other concurrencies

Closed loop, short chat prompts (median 29 prompt tokens) / 256 out, one run per tier (see "Method"):

| Concurrency | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---:|---:|---:|---:|
| 1 | 129.3 | 44 ms / 288 ms | 7.4 ms / 8.3 ms |
| 16 | 1,220.5 | 75 ms / 91 ms | 12.4 ms / 13.8 ms |
| 64 | 3,831.7 | 88 ms / 101 ms | 15.3 ms / 17.4 ms |

The comparison with the other engines at these concurrencies is under "Latency tiers" in the competitor
section.

### 2.4 Mixed load

Same machine, prefix cache off on both sides, against SGLang (the configuration given in its competitor
entry), all phases at concurrency 256. Ratio of output tokens per second, mean over 12 batches of each
180 s phase:

| Phase | Concurrency | InferGround / SGLang |
|---|---:|---:|
| greedy | 256 | 5.57x |
| temperature 0.7 | 256 | 5.23x |
| JSON schema (10%) | 256 | 5.45x |
| client disconnects (5%) | 256 | 6.27x |
| soak mix (long documents, tools, structured output) | 256 | 4.52x |

The soak mix in detail: 9,490 against 2,100 output tok/s; TTFT p50 0.104 s against 0.596 s and p90
0.151 s against 22.5 s; 6,375 requests, none failed or cut short. Every request kind of the mix has a
lower p90 latency than on SGLang.

TTFT p50 and p90 are lower than SGLang's in every phase. The SGLang side is its stored baseline on the
same machine with the same phase definitions: SGLang at 20a491d1 with the launch command of its
competitor entry, except a context length of 20,480 (the mix has longer requests). The soak mix used
chunked prefill 65,536, the setting of its competitor entry. The four other phases were recorded earlier
with SGLang's published 32,768. At C256 that setting is about 10% slower on the official workload (4,424
against 4,903, both on the second node), so those four ratios would be somewhat lower against 65,536. We
have not rerun them.

Note: the soak mix was first defined at concurrency 384, where the ratio is 3.93x. It now runs at 256 like
the other phases.

With the prefix cache on (off is the release default), on the same machine, two runs per arm
alternated on, off, on, off, all at concurrency 256 and none failed:

| Phase | Output tok/s, on / off | TTFT p50, on / off | TTFT p90, on / off |
|---|---:|---:|---:|
| greedy | 14,527 / 14,392 (+0.9%) | 0.096 s / 0.096 s | 0.102 s / 0.106 s |
| soak mix | 10,848 / 9,467 (+14.6%) | 0.098 s / 0.103 s | 0.106 s / 0.158 s |

Turning the cache on cost no throughput or latency in either phase. The gain is most likely from prefix
hits among the soak mix's requests (the server's hit counters were not recorded in these runs); the
greedy phase moves within 1%. With no hits at all the cache costs at most 0.3% (see Method, official
throughput). What the cache takes is GPU memory: it holds pages in GPU memory that running requests do
not need and evicts them when they do.

### 2.5 Accuracy and correctness

**Correctness** (release candidate, one run of the `correctness` suite, SGLang as the reference):

| Check | Result | Gate |
|---|---|---|
| greedy agreement, 506 prompts of 8,192 in / 1,024 out, two passes | 487 / 504 identical outputs vs SGLang (0.966) | >= 0.96, and not below the SGLang-vLLM pair on the same prompts (482 / 504) |
| our own run-to-run agreement | 494 / 504 | >= 0.94 (SGLang's own: 486 / 504) |
| logprobs vs SGLang | mean abs. error 0.030, top-1 match 0.995 | pass |
| sampling, device cache equivalence, device logprobs, speculative-decoding equivalence | pass | |

Greedy outputs of large MoE models are not bit-reproducible across engines (or across runs of one
engine) at batch 256; the gate is that we disagree with SGLang no more than SGLang and vLLM disagree
with each other.

**Accuracy** (one run each; references are SGLang and vLLM on the same machine). LongBench v2 was rerun on
the release candidate: 0.629 against SGLang's 0.657, z 0.55, the same as on the earlier build; outputs cut
at the length limit 18 / 178 against 13 / 178 (Fisher exact test p = 0.23). The other three suites were
measured on an earlier build of this release line on 2026-11-22 and not rerun:

| Suite | Questions | Mode | InferGround | SGLang | vLLM | z vs SGLang |
|---|---:|---|---:|---:|---:|---:|
| GPQA Diamond | 198 | sampled | 0.667 | 0.631 | 0.641 | 0.74 |
| GSM8K | 1,319 | greedy | 0.921 | 0.926 | 0.922 | 0.44 |
| MMLU-Pro (subset) | 1,400 | sampled | 0.830 | 0.813 | 0.816 | 1.19 |
| LongBench v2 | 178 | sampled | 0.629 | 0.657 | 0.635 | 0.55 |

z is the paired difference over its standard error; all four are within noise (|z| < 2). LongBench v2
skips 2 of 180 questions longer than 500,000 characters.

## 3. Competitors

Same machine, same weights, same test kit and method as described under "Method" above (`perf.official` and
`perf.latency`; how each engine's prefix cache is handled before the timed window is under "Measure a
competitor" in "How to reproduce"), all engines on the same node.
Each engine was tuned for this workload; below are its version, the best configuration we found, the
full launch command and why we believe it is the best. Engine versions released after 2026-12-02
00:00 UTC were not tested.

Every engine runs the same layout as InferGround: attention data parallel over 8 GPUs and experts
parallel over 8 GPUs (DP8 + EP8). Tensor-parallel layouts are not compared. In the SGLang and
TensorRT-LLM launch commands, `--tp 8` and `--tp_size 8` set the number of GPUs; attention data
parallel (`--enable-dp-attention --dp 8`, `enable_attention_dp: true`) replaces tensor parallel for
attention, and `--ep 8` / `--ep_size 8` puts the experts in expert parallel.

### 3.1 Summary (C256, 8,192 in / 1,024 out)

| Engine | Version | Output tok/s | Runs | TTFT p50 / p90 | TPOT p50 / p90 | InferGround / engine |
|---|---|---:|---|---:|---:|---:|
| InferGround | 2026.12.7 | 7,368 | mean of 3 (7,319.3, 7,357.7, 7,427.5) | 2.59-2.61 s / 19.3-19.4 s | 30.1-30.3 ms / 30.5-30.6 ms | 1.00x |
| TensorRT-LLM | 1.3.0 | 6,176 | mean of 2 (6,392.9, 5,959.5) | 4.71-5.06 s / 22.6 s | 29.5-30.2 ms / 31.1-31.5 ms | 1.19x |
| SGLang | main at 20a491d1 | 4,891.6 | mean of 2 (4,912.4, 4,870.7) | 18.1 s / 31.0-31.1 s | 32.8-33.2 ms / 45.6-46.1 ms | 1.51x |
| vLLM | 0.33.0 | 4,820.4 | mean of 2 (4,854.8, 4,785.9) | 5.04-5.05 s / 33.0-33.4 s | 44.8-45.7 ms / 45.5-46.4 ms | 1.53x |
| DeepInfer | | not supported | | | | |

Every run above was judged clean by the sampler (no host stall in the timed window). The host was
busier during the second TensorRT-LLM run (load average 33 against 9-14 for the other rows); its
window had no stall, so both runs count.

**Newer versions** (second node, one run each, same launch command as the engine's row above):

| Engine | Version | Output tok/s | Against the version used above, same node |
|---|---|---:|---|
| SGLang | 20a491d1 (used above) | 4,903.3 | |
| SGLang | 0.5.23 | 5,000.4 | +2.0% |
| SGLang | 1.0.0 | 4,962.7 | +1.2% |
| vLLM | 0.33.0 (used above) | 4,793 (mean of 2) | |
| vLLM | 0.34.0 | 4,825.6 | +0.7% |

All three differences are within the run-to-run noise of a single sample, so the comparison keeps the
versions that were tuned. Using the best newer number would move InferGround / SGLang from 1.51x to
about 1.48x. vLLM 0.34.0 turns FlashInfer off when the `flashinfer-cubin` package is absent and no CUDA
compiler is on `PATH`. FlashInfer 0.7.3 ships its kernels in `flashinfer-jit-cache` and publishes no
`flashinfer-cubin`, so 0.34.0 needs `VLLM_HAS_FLASHINFER_CUBIN=1` to start with this launch command.

### 3.2 Latency tiers (short chat prompts / 256 out, closed loop, one run per tier)

Same requests as under "Other concurrencies": the test kit's `prompts-512` chat prompts (median 29
prompt tokens), 256 output tokens each.

| Concurrency | Engine | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---:|---|---:|---:|---:|
| 1 | InferGround | 129.3 | 44 ms / 288 ms | 7.4 ms / 8.3 ms |
| 1 | TensorRT-LLM | 123.5 | 248 ms / 279 ms | 7.1 ms / 7.8 ms |
| 1 | SGLang | 89.5 | 243 ms / 252 ms | 10.2 ms / 10.6 ms |
| 1 | vLLM | 158.0 | 81 ms / 98 ms | 6.0 ms / 6.7 ms |
| 16 | InferGround | 1,220.5 | 75 ms / 91 ms | 12.4 ms / 13.8 ms |
| 16 | TensorRT-LLM | 976.1 | 906 ms / 1,754 ms | 11.8 ms / 13.8 ms |
| 16 | SGLang | 668.4 | 266 ms / 452 ms | 22.8 ms / 25.2 ms |
| 16 | vLLM | 1,260.0 | 95 ms / 144 ms | 11.2 ms / 15.1 ms |
| 64 | InferGround | 3,831.7 | 88 ms / 101 ms | 15.3 ms / 17.4 ms |
| 64 | TensorRT-LLM | 3,185.7 | 595 ms / 2,183 ms | 14.3 ms / 17.3 ms |
| 64 | SGLang | 1,618.6 | 424 ms / 607 ms | 39.1 ms / 45.6 ms |
| 64 | vLLM | 3,301.5 | 125 ms / 400 ms | 17.5 ms / 22.1 ms |

The host was busy during the TensorRT-LLM latency run (load average up to 118, against under 18 for the
other engines). The latency tiers have no stall check, so its TTFT figures may be pessimistic. TPOT is
less sensitive to host load.

### 3.3 TensorRT-LLM

- **Version**: 1.3.0 (PyPI wheel, PyTorch backend), torch 2.14.0+cu130.
- **Launch**:

  ```bash
  trtllm-serve serve <weights> --served_model_name glm-5.3 --tp_size 8 --ep_size 8 --pp_size 1 \
    --max_batch_size 32 --max_num_tokens 8192 --max_seq_len 10240 --config config.yml
  ```

  ```yaml
  cuda_graph_config: {enable_padding: true, max_batch_size: 32}
  enable_attention_dp: true
  attention_dp_config: {batching_wait_iters: 0, enable_balance: true, timeout_iters: 60}
  enable_chunked_prefill: true
  kv_cache_config: {enable_block_reuse: false, free_gpu_memory_fraction: 0.8, dtype: fp8}
  speculative_config: {decoding_type: MTP, num_nextn_predict_layers: 3}
  stream_interval: 10
  moe_config: {backend: DEEPGEMM}
  ```

- **Why this configuration**: the layout (attention data parallel over 8 GPUs, experts parallel, 32
  requests per GPU) is the one TensorRT-LLM's own C256 throughput tests use for DeepSeek sparse attention
  models; the FP8 MoE backend is the one the GLM-5 deployment guide prescribes on B200. Tried (second
  node, one run each):

  | Variant | Output tok/s | Note |
  |---|---:|---|
  | MTP 3, max_num_tokens 8192 (chosen) | 6,298.7 and 5,983.5 | the host was busy during both runs; the clean runs are in the summary table |
  | MTP 1 | 5,161.4 | TPOT p50 38.7 ms |
  | MTP 3, max_num_tokens 16384 (KV fraction 0.8, and again at 0.6) | did not start | out of memory: the DeepGEMM MoE workspace for 16,384 tokens (48 GiB per GPU) is requested before the KV pool is sized, so a smaller KV fraction does not help |

### 3.4 SGLang

- **Version**: main at commit 20a491d1 (2026-08-27), the version the configuration was tuned on; the
  releases 0.5.23 and 1.0.0 were measured with the same command (see "Newer versions").
- **Launch** (the three `NVSHMEM_*` variables turn off the network transport on a single node):

  ```bash
  NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST=mlx5_99 NVSHMEM_REMOTE_TRANSPORT=none \
  python -m sglang.launch_server --model-path <weights> --served-model-name glm-5.3 --tp 8 --dp 8 \
    --enable-dp-attention --ep 8 --moe-a2a-backend deepep --deepep-mode auto --kv-cache-dtype fp8_e4m3 \
    --context-length 10240 --disable-radix-cache --enable-metrics --stream-interval 1 \
    --mem-fraction-static 0.85 --chunked-prefill-size 65536 --max-running-requests 256 \
    --speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 --tool-call-parser glm47 --reasoning-parser glm45
  ```

- **Why this configuration**: it is SGLang's published balanced GLM-5 recipe for B200 (data-parallel
  attention, DeepEP, EAGLE 1-1-2), with the chunked prefill size raised from 32,768 to 65,536 (8,192 rows
  per GPU), the best of the sweep below. The sweep ran on the second node during tuning, with an earlier
  version of the client; the chosen and base configurations were re-measured with this page's method:

  | Variant | Output tok/s (tuning) | This page's method |
  |---|---:|---:|
  | chunked prefill 65,536 (chosen) | 4,901 | 4,891.6 (mean of 2, summary table) |
  | chunked prefill 131,072 | 4,851 | |
  | chunked prefill 32,768 (published recipe) | 4,398 | 4,424 (mean of 2) |
  | chunked prefill 32,768 with `SGLANG_ENABLE_SPEC_V2=1` | 4,398 | |
  | EAGLE 3-1-4 | did not start | new kernel-cache misses during CUDA graph capture in four consecutive attempts |
  | two-batch overlap | not supported | SGLang refuses it with GLM-5.3's shared indexer top-k ("not supported with DSA index-topk sharing") |

### 3.5 vLLM

- **Version**: 0.33.0; 0.34.0 measured as well (see "Newer versions").
- **Launch** (0.34.0 additionally needs `VLLM_HAS_FLASHINFER_CUBIN=1`, see "Newer versions"):

  ```bash
  python -m vllm.entrypoints.openai.api_server --model <weights> --served-model-name glm-5.3 \
    --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
    --all2all-backend flashinfer_nvlink_one_sided --attention-backend FLASHINFER_MLA_SPARSE \
    --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.90 --max-model-len 10240 --max-num-seqs 40 \
    --max-num-batched-tokens 4096 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45
  ```

- **Why this configuration**: speculative depth and batch-token sweep (second node):

  | Variant | Output tok/s |
  |---|---:|
  | MTP 3, max-num-batched-tokens 4096 (chosen) | 4,791 |
  | MTP 2 | 4,573 |
  | MTP 1 | 4,337 |
  | MTP 3, max-num-batched-tokens 8192 | 4,326 |

  Dual-batch overlap and expert load balancing (EPLB) did not run with this model.

### 3.6 DeepInfer

Not supported: DeepInfer (github.com/deepseek-ai/DeepInfer, checked at commit a679bb86) implements only the
DeepSeek and DeepSeek-VL model families (`deepinfer/model_executor/models`); there is no GLM model.

### 3.7 Where the others are better or equal

- **vLLM at low concurrency.** At concurrency 1 its TPOT p50 is 6.0 ms against our 7.4 ms, and it delivers
  158 against 129 output tok/s. At concurrency 16 it is still ahead: 11.2 against 12.4 ms, 1,260 against
  1,221 tok/s. Our TTFT is lower at both (44 against 81 ms, 75 against 95 ms). From concurrency 64 on we are
  ahead on both.
- **TensorRT-LLM's decode step.** Its TPOT p50 is as fast as ours or slightly faster at every
  concurrency measured: 7.1 / 11.8 / 14.3 ms against our 7.4 / 12.4 / 15.3 ms at 1 / 16 / 64, and
  29.5-30.2 ms against 30.3-30.4 ms at 256. Its throughput gap is on the prefill side: TTFT p50 at
  C256 is 4.7-5.1 s against our 2.6 s.
- **SGLang**: none of the measured points.

## 4. How to reproduce

Every number on this page comes from the test kit in `testkit/`. The commands below are the ones we
ran, with machine-specific paths replaced by variables.

### 4.1 What you need

- **Machine**: one node with 8x B200, nothing else running on it. Results from different machines are
  not comparable; compare engines only on the same node.
- **Weights**: `zai-org/GLM-5.3` at revision `c5087a76d148760811ffbdedfe6ff9f194e46e38`. Every weight,
  configuration, tokenizer and chat-template file we ran matches that revision by SHA-256. The next
  revision (`ba32f8c1`) changes only the chat template's reordering of tool results. Throughput runs
  send token ids and do not use the template.

  ```bash
  hf download zai-org/GLM-5.3 --revision c5087a76d148760811ffbdedfe6ff9f194e46e38 --local-dir $W
  ```

- **InferGround**: the 2026.12.7 release, built as in the GLM-5.3 quick start
  (`docs/en/quickstart-glm53.md`):

  ```bash
  ./build.sh --model glm53 --hw b200x8      # produces target/release/inferground
  export IG=$PWD/target/release/inferground
  ```

- **Test kit**: Python 3.10 or newer (we used 3.12). The `corpus` extra is needed once, to generate
  the official corpus. Install it from the repository root:

  ```bash
  python3 -m venv ~/tk && . ~/tk/bin/activate
  pip install -e 'testkit[corpus]'
  ```

  The commands below use the `testkit` command that this puts on the `PATH`, which works from any
  directory. `python -m testkit` works too, except at the repository root, where the `testkit/`
  directory shadows the installed package.

- **Competitors**, each in its own Python 3.12 environment. The launch commands and the reasons for each
  configuration are in the engine's own entry in the competitor section above.
  - TensorRT-LLM: `pip install tensorrt_llm==1.3.0 --extra-index-url https://pypi.nvidia.com`
    (torch 2.14.0+cu130).
  - SGLang: source at commit `20a491d1d311553bbab3f22e19bbafb86ef3c0cc`, with torch 2.14.1+cu130,
    sglang-kernel 0.4.10 and FlashInfer 0.7.2. The newer releases measured as a check install with
    `pip install sglang==0.5.23` or `sglang==1.0.0`.
  - vLLM: `pip install vllm==0.33.0` (torch 2.14.0+cu130, FlashInfer 0.7.2). The newer release measured
    as a check installs with `pip install vllm==0.34.0`.

### 4.2 Prepare the official corpus

The official workload is the corpus `official-c256-sharegpt-glm53` of `testkit/data/MANIFEST`: 512
prompts of exactly 8,192 GLM-5.3 tokens, built from ShareGPT the way SGLang's `bench_serving` builds
its random dataset (seed 42). The token ids are not distributed; you generate them locally:

```bash
testkit data import official-c256-sharegpt-glm53 --allow-network
# prints: official-c256-sharegpt-glm53: ok (34ac28687315e7d585712aa9ea7e64f5d1a92c58dedcc38cb268d1f5134d3813)
```

The command downloads ShareGPT and the tokenizer files of `zai-org/GLM-5.3` at the revision pinned in
the manifest (`aca966e4e02791568aa6a4ced368624b3d897f42`; no model code runs; its `tokenizer.json`
and `tokenizer_config.json` are byte-identical to those of the weights revision above), samples the
prompts,
and checks the result against the manifest's SHA-256,
`34ac28687315e7d585712aa9ea7e64f5d1a92c58dedcc38cb268d1f5134d3813`. A mismatch is an error, and a
run on a corpus that does not match is not comparable with this page. `--tokenizer DIR` uses a local
tokenizer directory instead of downloading one. The corpus is cached in `testkit/data/cache` (or
`$TESTKIT_DATA`) for the runs below.

### 4.3 Measure InferGround

The test kit starts the server with the release defaults, waits until it is ready, runs the case and
stops it. Start it once per run: the official number on this page is the mean of two starts.

```bash
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-official-1
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-official-2

testkit run --model glm53 --hw b200x8 --suite perf --only perf.latency \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-latency
```

`perf.official` runs once per start by default; `--set perf.repeats=N` repeats it inside one start and
reports the median. The page reports one run per start.

The verdict of `perf.official` compares the result against the baseline stored in `testkit/baselines`
and fails above 2% regression. The numbers themselves are in `result.json` (see "Read the result"
below).

`perf.mix` needs a competitor's `perf.mix` baseline from the same machine (see "Measure a competitor"
below). Without one the case is an error. With the baseline merged:

```bash
testkit run --model glm53 --hw b200x8 --suite perf --only perf.mix \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-mix
```

The test kit turns InferGround's prefix cache off for `perf.mix` and checks it with
`serve --print-config` before measuring.
Add `--set perf.mix_prefix_cache=on` to measure it with the prefix cache on instead (no competitor
comparison; pass `--serve-args "--config <file>"` with `prefix_cache = true` under `[scheduler]`).
The phases run one after another on the same server and the cache is not flushed between them, so with
the cache on a phase can also hit prefixes left by the phases before it.

### 4.4 Measure a competitor

Competitors are measured with `testkit baseline`. It runs the same cases and records the result with
its provenance in `<out>/baselines`; the baselines in your checkout are not touched (`--into-tree`
would replace them). `--launch-cmd` is split like a shell command line but not run
through a shell: put environment variables after `env`, and keep `{port}`, which the test kit fills in.

```bash
SGL="env NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST=mlx5_99 NVSHMEM_REMOTE_TRANSPORT=none \
python -m sglang.launch_server --model-path $W --served-model-name glm-5.3 --host 127.0.0.1 --port {port} \
--tp 8 --dp 8 --enable-dp-attention --ep 8 --moe-a2a-backend deepep --deepep-mode auto \
--kv-cache-dtype fp8_e4m3 --context-length 10240 --disable-radix-cache --enable-metrics \
--stream-interval 1 --mem-fraction-static 0.85 --chunked-prefill-size 65536 --max-running-requests 256 \
--speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
--speculative-num-draft-tokens 2 --tool-call-parser glm47 --reasoning-parser glm45"

# once, untimed: lets the engine compile its JIT kernels for every shape the timed runs will use
testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGL" \
  --model glm53 --hw b200x8 --suite perf --only perf.official --prewarm --quick --warmup-sweep 10240 \
  --launch-cmd "$SGL" --dialect sglang --ready-timeout 1500 --out runs/sgl-prewarm

testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGL" \
  --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$SGL" --dialect sglang --ready-timeout 1500 --out runs/sgl-official-1
```

Repeat the timed command for the second start (`--out runs/sgl-official-2`), and use
`--only perf.latency` for the latency tiers.

vLLM and TensorRT-LLM run the same way:

```bash
VLLM="python -m vllm.entrypoints.openai.api_server --model $W --served-model-name glm-5.3 \
--host 127.0.0.1 --port {port} --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
--all2all-backend flashinfer_nvlink_one_sided --attention-backend FLASHINFER_MLA_SPARSE \
--kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.90 --max-model-len 10240 --max-num-seqs 40 \
--max-num-batched-tokens 4096 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}' \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45"
testkit baseline --engine vllm --engine-version 0.33.0 --engine-config "$VLLM" \
  --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$VLLM" --dialect vllm --ready-timeout 1500 --out runs/vllm-official-1

TRT="trtllm-serve serve $W --served_model_name glm-5.3 --host 127.0.0.1 --port {port} --tp_size 8 \
--ep_size 8 --pp_size 1 --max_batch_size 32 --max_num_tokens 8192 --max_seq_len 10240 --config $PWD/config.yml"
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$TRT" --dialect vllm --ready-timeout 1800 --out runs/trt-official-1
```

`config.yml` is the TensorRT-LLM file in its competitor entry. `testkit baseline` has no TensorRT-LLM
engine name, so TensorRT-LLM runs with `testkit run`, which speaks to its OpenAI-compatible server in
the vLLM dialect. Its `perf.official` verdict then compares it against InferGround's baseline and
fails; read its numbers from `result.json` as for the others.

How each engine's cache is handled before the timed window:

- **InferGround and SGLang**: the test kit calls `/flush_cache` after the 64 warm-up requests. SGLang
  also runs with `--disable-radix-cache`.
- **TensorRT-LLM**: block reuse is off in `config.yml`. The flush call returns 404, and there is
  nothing to flush.
- **vLLM**: prefix caching is on (its default). Its flush endpoint `/reset_prefix_cache` is served only
  with `VLLM_SERVER_DEV_MODE=1`, which our runs did not set, so the call returned 404. The 64 warm-up
  copies of the first prompt therefore stay cached. Everything else in the window is a different
  8,192-token prompt. vLLM's own prefix-cache hit rate at the end of the run was 9.6%, about what the
  warm-up copies alone account for. Any effect favours vLLM.

For `perf.mix`, record the competitor's baseline with the context length raised to 20,480 (the mix has
longer requests), merge it into the baseline tree, then run InferGround's `perf.mix`:

```bash
SGLMIX=${SGL/--context-length 10240/--context-length 20480}
testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGLMIX" \
  --model glm53 --hw b200x8 --suite perf --only perf.mix \
  --launch-cmd "$SGLMIX" --dialect sglang --ready-timeout 1500 --out runs/sgl-mix
testkit baseline-merge runs/sgl-mix/baselines --apply
```

The test kit reads SGLang's prefix-cache state from `/get_server_info` and refuses to measure if the
cache is on.

### 4.5 Read the result

Each run writes `<out>/result.json`. The page's tables come from these fields:

| Page | `result.json` |
|---|---|
| official output tok/s | `cases[].metrics.runs[].output_tok_per_s` of `perf.official` |
| official TTFT / TPOT p50, p90 | `cases[].metrics.runs[].ttft_s.p50`, `.p90`, and `tpot_s.p50`, `.p90` |
| latency tiers | `cases[].metrics` of `perf.latency.c1`, `.c16`, `.c64`: `output_tok_per_s`, `ttft_s`, `tpot_s` |
| mixed load, per phase | `cases[].metrics.phases.<phase>.output_tok_per_s`, `ttft_p50_s`, `ttft_p90_s`; the ratio to the competitor in `cases[].metrics.vs_reference` |
| host check | `guard.guard` (`ok` when the client and host were not the bottleneck) |

```bash
python - runs/ig-official-1/result.json <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
for c in r["cases"]:
    for s in c["metrics"].get("runs", [c["metrics"]]):
        print(c["id"], s["output_tok_per_s"], s["ttft_s"]["p50"], s["tpot_s"]["p50"])
print("guard", r["guard"]["guard"])
EOF
```

`testkit compare A B` lists two runs case by case (verdicts and the metrics that changed). Add
`--reference` when `B` is a competitor.

### 4.6 Keep the comparison fair

- **One node, starts alternated.** Run every engine on the same node in the same session, alternating
  engines between starts, and take at least two starts per engine. Report the mean and each run.
- **Clean host.** While a perf case runs, the test kit's guard samples the client and the host every
  2 s and records whether either limited the run: `guard.guard` in `result.json` is `ok`,
  `TEST_BOUND`, `HOST_BOUND`, `STALL` or `HOST_BOUND_UNKNOWN`. Discard runs that are not `ok`. Every
  run on this page is `ok`. Our runs also had a finer internal check beside them, a 200 ms GPU and
  host sampler that voids a run on any host stall over 1 s inside the timed window; it is not part of
  this release.
- **Warm JIT caches first.** Engines that compile kernels at run time (SGLang, TensorRT-LLM, vLLM)
  should get the untimed prewarm run above before the timed starts. Otherwise the first timed start
  pays for compilation.
- **Expected spread.** Our two official starts differ by 0.9% (7,336.9 and 7,270.1). The test kit's
  baseline for this release has a run-to-run spread of 0.85% over three starts. SGLang's two starts
  differ by 0.9% and vLLM's by 1.4%; TensorRT-LLM's differ by 7% on a busier host. A difference of 2%
  or less between two single runs is within noise.

## 5. Distance to the hardware limit

### 5.1 Method

The attainable bound is built from the work we can actually do next: the measured time of this release
minus the expected gain of each concrete item under "Next optimizations", with the overlap between
items taken out. Each item states what changes, the measurement it rests on, a gain range and how
confident we are. The bound therefore moves only when an item is added, measured or dropped.

A theoretical bound, from the workload's demand and the peaks measured on this machine, is shown
for reference only; the text says why the distance to it is not work we can do today.

### 5.2 Attainable bound

The measured run takes 71.2 s (524,288 output tokens / 7,368 tok/s). The items under "Next
optimizations" save, together:

| | Pessimistic | Neutral | Optimistic |
|---|---:|---:|---:|
| Sum of the items | 3.0 s | 8.1 s | 15.7 s |
| Overlap taken out (see below) | 0 s | -1.0 s | -2.5 s |
| Saved | 3.0 s | 7.1 s | 13.2 s |
| **Attainable run time** | 68.2 s | **64.1 s** | 58.0 s |
| **Attainable throughput** | 7,690 tok/s | **8,180 tok/s** | 9,040 tok/s |
| **This release reaches** | 96% | **90%** | 82% |

Overlap: two-batch overlap (item 3) hides the prefill exchange behind the GEMMs, attention and small
kernels of the other half; once items 2, 4, 5 and 6 make that compute faster, there is less to hide
behind, so the gains of item 3 and of those items do not fully add. The deduction is our estimate of
that interaction. Items 2 and 5 also raise the power drawn during prefill, where the MoE GEMMs already
run at the clock the 1,000 W cap allows; part of their gain may come back as a lower clock, which the
pessimistic values allow for.

For reference, the best engine measured on the same node, TensorRT-LLM, reaches 6,176 tok/s.

**Theoretical bound, for reference.** Dividing the workload's demand by the peaks measured on this
machine (FP8 GEMM 2.76 PFLOP/s at 8192^3 under the power cap, HBM read 6.75 TB/s, NVLink all-to-all
611 GB/s per GPU), with all 256 slots always full and every request accepting the same number of drafts,
gives 29.1 s (18,100 tok/s). The distance from the attainable bound to it is not work we can name
today:
- the prefill MoE GEMMs already run at the power-capped limit (84% of the GEMM peak at 1.30 GHz);
- expert parallelism synchronises all GPUs twice per MoE layer and waits for the most loaded GPU
  (max/mean expert load 1.17 per step), which the model's routing decides;
- small row counts in verify steps keep GEMMs, the exchange and the small kernels at their per-call
  latency rather than at a bandwidth or compute peak;
- the sparse attention kernels known today reach about half of the GEMM peak;
- a few requests per run fall into repetition loops on the official corpus and set the length of the
  run's tail.

### 5.3 Where the time goes

The step-level profile below was taken on the tuning build that this release's GPU path comes from
(same kernels and schedule; its official throughput was within 2.5% of this release's), over four runs
of 69.8 s:

| Step kind | Time | Share | Steps | GPU busy share of the step |
|---|---:|---:|---:|---:|
| Mixed steps (4,096 prompt rows per GPU, verify rows ride along) | 47.7 s | 68% | 132 x 361 ms | 98.6% |
| Full-batch verify | 17.0 s | 24% | 385 x 43.8 ms | 92.3% |
| Partly filled verify | 3.1 s | 4% | 63 | 90.4% |
| Tail (32 or fewer requests left) | 2.0 s | 3% | 76 x 22.6 ms | 92.4% |

GPUs are busy 96.5% of the run, so the host side has nothing left to recover; the gap is inside the steps.

**Mixed steps.** Per GPU and step (361 ms):

| Part | Measured ms/step | Limiting resource and its use | Item |
|---|---:|---|---|
| Expert-parallel dispatch + combine | 95.6 | NVLink: the transfer itself runs at 72-74% of a link; the rest is waiting for the most loaded GPU (max/mean expert load 1.17) at two all-GPU sync points per MoE layer | 3, 8 |
| Sparse MLA attention | 71.8 | Tensor 59%, 1.10 PFLOP/s; the best known kernel of this kind reaches about 1.45 | 4 |
| Dense GEMMs (projections) | 66.3 | Tensor 58%, 2.03 PFLOP/s, against 2.29-2.98 measured for the MoE gate/up shape at 1,024-8,192 rows | 5 |
| Small fused kernels (1,826 launches: quantize, RoPE, norms, scatter/gather) | 54.9 | HBM read 25%; 37.0 ms if each kernel read and wrote HBM once | 2 |
| MoE gate/up GEMM | 48.4 | Tensor 84%, 2.57 PFLOP/s; clock held at 1.30 GHz by the power cap | — |
| MoE down GEMM | 26.9 | Tensor 70% | — |
| DSA indexer (851 launches) | 13.8 | Tensor 6%; 1.1 ms of Tensor work | 6 |
| No kernel running | 7.0 | — | 3 |

(Parts overlap: the shared expert's GEMM hides inside the combine, so the column adds up to more than
the step.) The MoE GEMMs are at the power-capped limit and have no item.

**Verify steps.** A full-batch verify step must read 123.7 GB per GPU (119.8 GB of it weights), 18.3 ms
at the measured HBM rate; it takes 43.8 ms. An earlier per-part counter profile of this step (taken
with 2 drafts) shows where: the MoE GEMMs read at the HBM limit; the expert-parallel exchange takes
about 185 µs per MoE layer for a few MB, where SGLang's low-latency mode takes about 75 µs (item 1); the
projections at small row counts are bound by the time per GEMM call and read their weights at 24-45%
of the HBM rate; small kernels and the gaps between them take the rest. The partly filled steps and the
tail (5.1 s) come mostly from a few requests per run that fall into repetition loops on the official
corpus: they accept 2.5-3.3 tokens per step instead of 4 and need up to 415 verify steps instead of
about 256.

This release's run is 2.0 s longer than the profiled runs, within the spread between builds and runs.

## 6. Next optimizations

This is the table the attainable bound is built from. Gains are seconds off the 71.2 s run
(pessimistic / neutral / optimistic), with the throughput change at the neutral value. Effort and
confidence are high, medium or low.

| # | What changes | Basis | Gain | Effort | Confidence |
|---|---|---|---|---|---|
| 1 | Verify steps: expert-parallel exchange on the low-latency path, plus a zero-fill kernel for the MoE overflow flags | measured on the full-batch verify step: -1.7 to -3 ms and -1.0 ms per step, times about 600 verify and tail steps; both are implemented and off | -1.5 / -1.9 / -2.3 s, about +2.7% | low | high; needs a re-measure on this release, and the low-latency exchange costs 1.6 GB per GPU, 11 s of start-up, an NVSHMEM dependency, and its greedy agreement was one output lower than the reference pair's |
| 2 | Prefill: second round of small-kernel fusion (quantize, RoPE, scatter/gather into their neighbours) | 54.9 ms per mixed step against 37 ms if each kernel only read and wrote HBM once; fusing into neighbours can save more | -0.7 / -1.5 / -2.4 s, about +2% | medium (new device kernels) | medium |
| 3 | Prefill: two-batch overlap of the expert-parallel exchange | a per-layer model calibrated to the measured 4,335 µs per MoE layer (it reproduces 4,325 µs); the halves keep 0.68 of the GEMM throughput (measured) and pay a fixed 20-40 µs per half per phase (bound only) | 0 / -1.4 / -4.0 s, about +2% | high (host orchestration; rebuilding the GEMM kernel cache for the half-size shapes) | low to medium |
| 4 | Prefill: a faster sparse MLA attention kernel | the current kernel reaches 1.10 PFLOP/s; the best public kernel of this kind about 1.45 | 0 / -1.0 / -2.3 s, about +1.4% | high (no kernel for GLM-5.3's head shape today) | low |
| 5 | Prefill: dense GEMMs at their weak shapes (small-N projections) | 2.03 PFLOP/s against 2.29-2.98 measured for the MoE gate/up shape at 1,024-8,192 rows; per-shape split not yet measured at 4,096 rows | -0.3 / -1.0 / -2.2 s, about +1.4% | medium (regenerated or replaced GEMM kernels) | medium |
| 6 | Prefill: DSA indexer, merge the per-1,024-row launches | 13.8 ms per mixed step at 6% Tensor use; 851 launches per step for 1.1 ms of Tensor work | 0 / -0.5 / -1.4 s, about +0.7% | medium | medium |
| 7 | Last layer computes only the rows that produce logits | structure: 1 of 76 MoE layers; prompt rows other than the last need no attention output or MoE there | -0.3 / -0.5 / -0.5 s, about +0.7% | medium (host plan and a per-layer branch) | high |
| 8 | Expert placement by co-activation | max/mean expert load 1.17 per GPU, 1.128 with the placement on held-out routing | -0.2 / -0.3 / -0.6 s, about +0.4% | low (loading and routing table) | medium |
| | **Sum** | | -3.0 / -8.1 / -15.7 s | | |
| | **Overlap of 3 with 2, 4, 5, 6** (see "Attainable bound") | | 0 / +1.0 / +2.5 s | | |
| | **Together** | | -3.0 / -7.1 / -13.2 s, about +11% | | |

None of the items is large on its own: the structural steps (mixed steps, 4,096-row prefill chunks,
3 drafts, per-request draft source) are already in this release, and what is left is spread over
several parts (see "Where the time goes").

Low concurrency is outside these estimates. At concurrency 1 and 16, vLLM's decode step is 19% and 10%
faster than ours, and TensorRT-LLM's is 4-7% faster at 1, 16 and 64 (see "Where the others are better or
equal"). We have not yet profiled where our small-batch verify step spends its time, so we give no gain
estimate for it. It does not change the official workload, whose steps are full.

Known follow-ups after the release:
- The norm kernel group ships prebuilt. A build-time generation path exists (it produces byte-identical
  libraries) and is off by default; it becomes the default once its build dependencies are cleared for
  distribution.
- One attention module (the FlashInfer FMHA library) is compiled on the user's machine at build time,
  not shipped.
