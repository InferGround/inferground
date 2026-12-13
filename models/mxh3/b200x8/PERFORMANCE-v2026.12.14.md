# MiniMax-H3 on 8×B200: performance

This page records the measured performance of InferGround 2026.12.14 serving MiniMax-H3 (text, key
frames or references to video with audio) on one 8×B200 node, against SGLang 0.5.23 and vLLM-Omni
0.34.0 on the same node with the same requests. MiniMax-H3 is new in this release. Numbers that were
not measured are marked "not measured".

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.14. Measured with the release candidate build (commit `436055eeb`, `./build.sh --model mxh3`), which pins the versions of its runtime libraries as the release does. The later MiniMax-H3 changes of the release check requests (at most 12 reference files, as the model card states; SGLang's error texts) and record jobs cut by a stop; none of them runs on the measured path |
| Node | Node A, one of two identical 8×B200 nodes the release pages call node A and node B; every engine on this page ran on node A |
| Hardware | 1 node, 8× NVIDIA B200 (183 GiB each) connected by NVLink 5, power limit 1,000 W per GPU |
| Driver / CUDA | NVIDIA driver 580.159.04 (CUDA 13.0) |
| Model | `MiniMaxAI/MiniMax-H3`: two diffusion transformers (FL2VA for `t2va` and `fl2va`, Ref2VA for `ref2va`), Qwen3-VL text encoder, video and audio VAEs, all in BF16 as in SGLang |
| Parallel layout | Ulysses sequence parallelism over the 8 GPUs (SGLang's `sp_size` 8); the text encoder in tensor parallelism over the 8 GPUs; one job at a time |
| Deployment | One merged service for all tasks (the release default, `server.task = "all"`): the FL2VA transformer stays resident and the server switches to Ref2VA for `ref2va` jobs, and back to FL2VA after 1 s without a `ref2va` job |
| Reference engine | SGLang 0.5.23, its recommended deployment: one server on the 8 GPUs (Ulysses 8). SGLang serves one transformer per server, so it ran an FL2VA server for `t2va` and `fl2va` and a Ref2VA server for `ref2va` |
| Other engine | vLLM-Omni 0.34.0: one server on the 8 GPUs (Ulysses 8), its text encoder in tensor parallelism over the 8 GPUs, its default attention backend on B200 (`TRTLLM_ATTN`). Its default layout does not load on this node; see [2.2](#22-throughput-under-a-latency-limit) |

Defaults of the release that the measurements use:

| Setting | Default |
|---|---|
| Ref2VA prefetch (`mxh3.ref2va_prefetch`) | on: while a job runs, the next queued `ref2va` job's reference media are decoded |
| Async finish (`mxh3.async_finish`) | on: the MP4 is finished on a separate thread while the next job starts |
| DELETE abort check | every 5 denoising steps |
| Output encoder | the pinned static `ffmpeg` 4.2.2 of `imageio-ffmpeg` 0.5.1, as in SGLang |

## 2. Results of this release

### 2.1 Outputs

Every InferGround output that could be compared with SGLang 0.5.23's was the same MP4, byte for
byte, for the same request index:

- `t2va`: 9 of 9 against each of SGLang's two runs of 2026-12-11, and 3 of 3 against a SGLang run
  of 2026-12-12.
- `ref2va` case F': 9 of 9 against SGLang's run, and 9 of 9 against a second InferGround run.
- `fl2va` and `ref2va` case A: the 2026-12-12 requests carry new key frames and references (one set
  per request), which SGLang did not serve. On the 2026-12-11 requests of the same shapes, the
  development build's outputs equalled SGLang's for every index (9 of 9 per pair of runs).

vLLM-Omni's outputs are different files (0 of 9 equal for `t2va`); their quality was not compared.

### 2.2 Throughput under a latency limit

**Method.** For each task, each engine served the same request set closed-loop on a freshly started
server: two untimed warm-up requests, then one request at a time (N = 1, 3 requests), then two at a
time (N = 2, 6 requests). Every request has its own prompt (no request repeats an earlier prompt, so
the text encoder's cache never hits) and its own seed. The numbers are:

- **Latency limit.** A request's end-to-end time, queueing included, must stay within twice
  SGLang's single-request time for that task (T_ref, SGLang's mean latency at N = 1 in its first
  run), at the 90th percentile.
- **Estimated capacity under the limit** (requests per hour). Not a measured arrival rate: it is
  estimated from each run's N = 1 and N = 2 measurements. From the run's single-request latency and
  its saturation throughput (the higher of N = 1 and N = 2), it is the highest Poisson arrival rate
  whose simulated 90th-percentile time in the system stays within the limit. Each request holds the
  GPUs for the run's measured time per request at saturation and ends one single-request latency
  after it starts.
- **Ratio.** InferGround's estimated capacity divided by the best run of the other engine.
- **Saturation throughput.** The measured throughput at N = 2 (requests per hour), reported as
  measured.

The tasks and request shapes:

| Task | Request | Steps |
|---|---|---|
| `t2va` | text only, 1344×768, 5 s (124 frames), 24 fps | 50 (default) |
| `fl2va` | first key frame (a 1920×1080 PNG), 1344×768, 5 s | 50 (default) |
| `ref2va` case A | one reference video with its soundtrack, 1344×768, 4 s | 8 |
| `ref2va` case F' | 6 reference images, 3 reference videos with their soundtracks and 3 reference soundtracks: 12 files, the model card's limit; 1344×768, 15 s | 8 |

The two `ref2va` shapes use 8 steps (`num_inference_steps: 8`), the setting of SGLang's own GPU
test case for this model; the other requests use the default of 50.

The runs, all on node A:

| Engine | Build and settings | Server starts per task | Date |
|---|---|---|---|
| InferGround | the release candidate build, release defaults, no configuration file | 1 | 2026-12-12 |
| SGLang 0.5.23 | as in [1](#1-version-and-setup) | 2 for `t2va`, `fl2va` and case A; 1 for case F' | 2026-12-11; case F' 2026-12-12 |
| vLLM-Omni 0.34.0 | as in [1](#1-version-and-setup) | 2; 1 for case F' | 2026-12-12 |

InferGround ran one server start per task; the ratios use the other engines' better run.

Estimated capacity under the limit, requests per hour:

| Task | T_ref (SGLang, N = 1) | InferGround N = 1 latency | vLLM-Omni N = 1 latency | InferGround | SGLang 0.5.23 | vLLM-Omni 0.34.0 | Ratio to SGLang | Ratio to vLLM-Omni |
|---|---|---|---|---|---|---|---|---|
| `t2va` | 20.88 s | 20.41 s | 23.49 s | 72.5 | 66.8 | 45.2 | **1.085** | **1.604** |
| `fl2va` | 22.91 s | 22.56 s | 25.85 s | 65.1 | 61.4 | 40.5 | **1.060** | **1.607** |
| `ref2va` case A | 12.65 s | 11.75 s | 15.27 s | 144.8 | 116.5 | 58.6 | **1.243** | **2.471** |
| `ref2va` case F' | 83.76 s | 82.75 s | 92.16 s | 17.8 | 16.6 | 12.1 | **1.072** | **1.471** |

With the release defaults, InferGround's estimated capacity is 1.06× to 1.24× that of SGLang 0.5.23
and 1.47× to 2.47× that of vLLM-Omni 0.34.0. Its single-request latency is below T_ref in every task
(0.93–0.99 T_ref); vLLM-Omni's is 1.10–1.21 T_ref.

- **Not alternated.** The engines were measured one after another, not alternated, and SGLang's
  first three tasks a day earlier. On 2026-12-12 SGLang 0.5.23's `t2va` single-request time was
  21.17 s, 1.4% above the 20.88 s used as T_ref. On 2026-12-11 the development build, alternated
  with SGLang (SGLang, InferGround, SGLang, InferGround), gave ratios of 1.090 (`t2va`), 1.065
  (`fl2va`) and 1.238 (case A). Those runs are the same-window check of the comparison rules of
  [docs/en/performance.md](../../../docs/en/performance.md), and they agree with the ratios above.
- **Newer SGLang.** In one lease, SGLang 1.0.0 served `t2va` at N = 1 in 20.98 s against 21.17 s for
  0.5.23 (0.9% faster), within the variation the power cap causes; the lead over SGLang 1.0.0 may be
  about one point smaller.
- **vLLM-Omni's layout.** Its default layout, the whole text encoder on GPU 0, runs out of memory
  while loading: the two transformers (about 124 GB) and the text encoder (51.5 GB) exceed the
  178.35 GiB a GPU has free. Two servers on 4 GPUs each would hit the same limit (by the same memory arithmetic, since each server's GPU 0 would hold the same weights; not tried). Its FA4 attention
  backend fails at the first request with the dependencies of the 0.34.0 release (`flash-attn-4`
  4.0.0b18 calls `quack.activation.sub_packed_f32x2`, which the pinned `quack-kernels` 0.6.5 lacks);
  vLLM-Omni's recipe for this model gives FA4 as within 2% of `TRTLLM_ATTN`. One of its two `fl2va`
  servers had a 90th-percentile latency of 71.03 s at N = 2 (the other 50.57 s): one request
  queued longer.
- **The merged service's switch.** In the `ref2va` runs InferGround switches back to FL2VA after 1 s
  without a `ref2va` job (the release default), so the first request after each pause switches to
  Ref2VA again, about 1.1 s; the measured times include it.
- **The 15-file case F.** The earlier case F (9 reference images, 3 reference videos and 3 reference
  soundtracks, 15 files) exceeds the model card's limit of 12 files. InferGround 2026.12.14 refuses it
  with 400, and so does vLLM-Omni ("MiniMax H3 accepts at most 12 total references."); SGLang 0.5.23
  serves it.
  Measured on 2026-12-11 with the development build: T_ref 89.12 s, InferGround 86.02 s, 17.4
  against 15.7 requests per hour (1.110, from the unrounded values), saturation 42.9 against 40.5.

Saturation throughput at N = 2, requests per hour:

| Task | InferGround | SGLang run 1 / run 2 | vLLM-Omni run 1 / run 2 | InferGround / best SGLang | InferGround / best vLLM-Omni |
|---|---|---|---|---|---|
| `t2va` | 180.8 | 171.6 / 172.7 | 159.9 / 159.6 | 1.047 | 1.131 |
| `fl2va` | 163.6 | 158.0 / 156.4 | 144.9 / 144.5 | 1.035 | 1.129 |
| `ref2va` case A | 331.5 | 292.8 / 294.4 | 250.6 / 249.7 | 1.126 | 1.323 |
| `ref2va` case F' | 44.8 | 42.9 | 40.4 | 1.044 | 1.109 |

The engines run against the GPUs' 1,000 W power limit for most of each request. The software power
cap was active in this share of the samples (N = 1 and N = 2):

| Task | InferGround | SGLang | vLLM-Omni |
|---|---|---|---|
| `t2va`, `fl2va` | 96–100% | 92–100% (with the development build's runs of 2026-12-11) | 91–97% |
| `ref2va` case A | 71–80% | 66–79% (likewise) | 56–61% |
| `ref2va` case F' | 86–89% | 85% | 77–81% |

### 2.3 Start-up

From process start until the server answers: 122–126 s for InferGround's release build (162 s in
the first of its four starts), 139–150 s for SGLang's FL2VA server and 204 s for its Ref2VA server,
110–126 s for vLLM-Omni. InferGround loads both transformers and warms up before it opens its port.

### 2.4 Not measured in this release

- Mixed loads (requests of several tasks interleaved on the merged service).
- Concurrency above 2 and other request shapes (resolutions, durations, `n > 1`).
- Host memory and power over a long run.
- Multi-instance layouts (for example two servers on 4 GPUs each).

## 3. How to reproduce

The SGLang side ran `sglang serve --model-path <MiniMax-H3> --model-variant fl2va` (or `ref2va`)
`--num-gpus 8 --ulysses-degree 8 --performance-mode speed`. The vLLM-Omni side ran
`vllm serve <MiniMax-H3> --omni --trust-remote-code --num-gpus 8 --usp 8 --ring 1`
`--vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling --text-encoder-tp-size 8`.
The InferGround side ran `inferground serve --model-path <MiniMax-H3>` with the release defaults.
All received the same request bodies through `POST /v1/videos`, polled the job and downloaded the
MP4.
