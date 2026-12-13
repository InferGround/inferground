# InferGround

<!-- non-english:begin -->
**English** | [简体中文](README.zh-CN.md)
<!-- non-english:end -->

**Exploring the physical limits of inference.**

InferGround is an LLM inference engine written in Rust and CUDA for single-node
NVIDIA Blackwell servers. The model and the hardware are chosen when you
build: one build produces one `inferground` binary specialized for one model
on one hardware profile, with the official serving configuration compiled in.
After the build, `inferground serve` starts an OpenAI- and Anthropic-compatible
server. No environment variables or tuning flags are needed.

> Status: release 2026.12.14 (the first public release was 2026.12.7). What changed:
> [CHANGELOG.md](CHANGELOG.md). The validated scope is listed under
> [Validated scope](#validated-scope). Anything outside it is experimental.

## Mission

How many bytes a chip can read and write per second, how many multiply-adds
it can do, and how much data it can exchange with its neighbours are fixed
physical quantities. Together they decide how fast a model can produce tokens
on a machine.

**InferGround's mission is to explore the physical limits of inference.**

We care less about "how much faster than the last version" and more about
"how far from the limit, and which resource is in the way". Every
optimization starts from the hardware: measure how much of each resource is
used, work out the bound, then start where the gap is largest.

Every number we publish comes with two distances:

- the **attainable bound**: where we land once every concrete piece of work
  we can already name and have planned is done;
- the **theoretical bound**: where the chip's compute, bandwidth and power
  alone would allow us to go.

The first is where we go next. The second is further away, and today no one
knows how to cover much of that distance. Turning it, step by step, into work
that can be scheduled is what InferGround is for.

## Who it is for

InferGround targets the mainstream models and devices that run in data
centres. It is not a general framework that tries to run on every piece of
hardware: it is an **inference engine built for the device**. For one device
and one model, it aims to use as much of that hardware as possible.

The first release supports four models on one node of 8x NVIDIA B200:
GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4. Release 2026.12.14
adds MiniMax-H3, a model that generates video with audio.

## Design: one model, one device, one codebase

To go after peak performance we made an unusual choice: **every model
version on every device is its own codebase.**

- **Coupled at build time, not at run time.** The model and the device are
  chosen when you build. One build produces one binary that serves only that
  model on that device, with the official serving configuration compiled in.
  There is no model switching at run time and no abstraction layer added to
  support many kinds of hardware.
- **No sharing of model- or device-specific code.** Each combination has its
  own kernels, its own scheduling and its own memory layout. Only the serving
  layer, which depends on neither the model nor the device (the HTTP API,
  tokenization, the cross-request cache framework and so on), is shared.

So an optimization never has to be traded off between several models that
share a module, and changing a shared module never means re-testing a long
list of other users. All attention goes to the combination at hand and to
the physical limits of its hardware.

### Why each optimization costs O(1)

With shared modules, one kernel or one scheduling policy often serves many
models and many devices. The larger the project, the more an edit has to
care about: you must show it does no harm to the other N combinations and run
their regressions. The cost of each optimization grows with the project: it
is O(N).

In InferGround an optimization touches one model x device combination, so its
regression scope is that one combination, whatever the size of the project:
it is O(1). With optimizations this cheap we can keep closing in on the
physical limit of every combination, instead of having to slow down as the
project grows.

There is a price: the same idea is implemented again in each combination,
and there is more code in total. For peak performance we think the price is
worth it. It is also why the shared serving layer is kept as small as
possible: every change to it is still O(N).

## How far from the limit

8x B200, the [official method](#benchmark-principles), each model with its
release defaults. The 2026.12.7 column is the previous release, measured on
the same node with the same method. How the two bounds are estimated, and
every item behind them, is on each model's performance page.

| Model | 2026.12.7 (tok/s) | 2026.12.14 (tok/s) | Change | Attainable bound (tok/s) | Share of the attainable bound | Theoretical bound (tok/s, reference only) |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3¹ | 7,304 | 8,558 | +17.2% | not recomputed¹ | not stated¹ | 18,100 |
| DeepSeek-V4-Pro³ | 8,460 | 8,494 | +0.4% | 8,560-8,890 | 95-99% | 16,700 |
| DeepSeek-V4.1-Flash⁴ | 23,888 | 24,255 | +1.5% | 24,460-25,750 (2026.12.7's)⁴ | not recomputed⁴ | 81,000 |
| Hy4 | 3,680 | 4,285 | +16.4% | neutral 5,060-5,200; optimistic not stated² | neutral 82-85%; optimistic not stated² | 15,859 |

- For the first three models the attainable bound is the measured throughput
  plus the expected gain of each planned item on the page's list. Each item
  has its basis, a range and a confidence, and overlaps are counted once.
- Hy4 is the youngest line of the release. Its attainable bound is
  "reaching the efficiency our own GLM-5.3 and DeepSeek-V4-Pro builds already
  reach on the same machine". The 2026.12.14 defaults measure 4,285 tok/s,
  82-85% of the neutral scenario (5,060-5,200 tok/s, the efficiency of
  GLM-5.3). With Mega MoE and the fused iHC kernels on, the same code
  measures 5,212.5 tok/s and every part of a step is at or near the neutral
  scenario's unit cost. They are off by default because with them on,
  first-token sampling distributions move further from SGLang's on two of
  the four prompts of the sampling reference check, and GSM8K in the
  completion format scores 0.516 against SGLang's 0.569, outside noise. So
  the defaults do not reach the neutral scenario.

¹ GLM-5.3 is measured on node B, the node where its competitors were
measured. The 2026.12.7 value was measured there on 2026-12-02 in the same
session as the competitors, on an earlier 2026.12.7 release candidate. The
release adds to that code the host and disk cache tiers, off by default, and turns the
prefix cache off by default; on and off differ by 0.1% in this test. The
2026.12.7 README showed
7,368, which was measured on node A. The attainable bound on the GLM-5.3 page
is worked out for the path without Mega MoE (7,500-7,630 tok/s). With Mega MoE
on by default, 2026.12.14 measures above it, and the bound has not been
recomputed for Mega MoE.

² The optimistic scenario (also DeepSeek-V4-Pro's decode read bandwidth,
6,030-6,230 tok/s) was computed for 2026.12.7, before pooled prefill and Mega
MoE. It has not been recomputed on the 2026.12.14 build, so no share of it
is stated.

³ DeepSeek-V4-Pro's throughput is level with 2026.12.7, within the spread of
runs. 2026.12.14 is measured at its default context limit (1,048,576 tokens,
for which each GPU sets aside a long-context region); 2026.12.7 used 9,472.
The median time to first token fell from 8.05 s to 3.46 s, and the median
time per output token rose from 22.0 ms to 26.4 ms. The 2026.12.7 README
showed 8,485, measured on the candidate before a last fix; 8,460 is the
release build.

⁴ The two DeepSeek-V4.1-Flash values come from different measurement windows
on node A. Single readings of 2026.12.7 on that node spread by up to 7.9%
across three windows, and the window means by about 4.4%, so +1.5% is within
that spread. The attainable bound is 2026.12.7's and was not recomputed, so
no share is stated for 2026.12.14 (2026.12.7: 93-98%). Against DeepInfer,
measured in one
window with each release, the ratio rose from 1.04x to 1.09x. The 2026.12.7
README showed 23,487 here, measured on node B, where 2026.12.14 was not
measured.

**Why the theoretical bound is out of reach today.** It assumes each phase is
limited only by its tightest resource, a perfect schedule and zero cost for
everything else. The distance from the attainable bound to it is the part we
cannot yet name concrete work for. It has four main causes:

- **The power cap.** Under the 1,000 W limit, with the tensor cores fully
  loaded, the SM clock falls from about 1,965 MHz to 1,250-1,500 MHz, and the
  tensor cores and HBM cannot both run at their peaks. Prefill and full-batch
  decode already run at the power cap, so part of the time one kernel saves
  turns into a lower clock for the others.
- **Expert-parallel synchronization.** Every MoE layer exchanges data between
  the 8 GPUs twice and waits for the busiest, or slowest-clocked, GPU. Which
  GPU is busiest is decided by the model's routing.
- **Kernels at real shapes.** A decode step has only tens to hundreds of rows.
  GEMMs, the expert exchange and small kernels are bound by the fixed latency
  of each call, not by bandwidth or compute. Sparse attention at real shapes
  also runs well below the peak of a large GEMM.
- **A real schedule.** In the ideal schedule all requests start and finish
  together. In the real test corpus a few requests never get a draft
  accepted, and at the end of the run only one or two requests are left.

## Fellow travellers

SGLang, vLLM, TensorRT-LLM and DeepInfer are fellow travellers on the road to
the physical limit, and we have learned a lot from their implementations. To
give readers a reference on the same machine, we measured them with the same
method, each in its best configuration we found, in the same parallel layout
(DP8 + EP8):

| Model | Node | InferGround 2026.12.14 (tok/s) | Other open-source engines on the same node, each in its best configuration (tok/s) | InferGround's ratio to each, 2026.12.7 → 2026.12.14 |
|---|---|---:|---|---|
| GLM-5.3 | B | 8,558 | TensorRT-LLM 6,176; SGLang 4,892; vLLM 4,820 | 1.18x → 1.39x; 1.49x → 1.75x; 1.52x → 1.78x |
| DeepSeek-V4-Pro | A | 8,494 | SGLang 7,474⁵ | 1.132x → 1.137x |
| DeepSeek-V4.1-Flash | A | 24,255 | DeepInfer 22,348 | 1.04x → 1.09x |
| Hy4⁶ | A | 4,285 | vLLM 2,613; SGLang 2,231 | 1.41x → 1.64x; 1.65x → 1.92x |

Nodes A and B are two identical 8x B200 nodes; numbers are compared only
within one node. The other engines were measured for 2026.12.7 and not again,
except DeepInfer, which alternated with InferGround on one node in one
window for each release (22,922 tok/s in the 2026.12.7 window). On node B we
also measured two models only against 2026.12.7, which was not measured there
again:

- DeepSeek-V4-Pro, 2026.12.7 at 8,468: SGLang 7,430, TensorRT-LLM 7,195,
  vLLM 5,843 (1.14x, 1.18x, 1.45x).
- DeepSeek-V4.1-Flash, 2026.12.7 at 23,487: TensorRT-LLM 20,113, vLLM 15,750,
  SGLang 12,435 (1.17x, 1.49x, 1.89x).

⁵ SGLang was measured on 2026-11-24 at context 9,472, not alternated with
InferGround; 2026.12.14 runs at its default context limit of 1,048,576.

⁶ The checkpoint ships Hy4's attention input projections in BF16. InferGround
casts q_a, kv_a and q_b on every layer, and every linear of layer 0, to FP8
when it loads the weights, while vLLM and SGLang serve them in BF16. Part of
the lead may come from this; the cost of serving them in BF16 will be
measured for the next release.

MiniMax-H3, new in 2026.12.14, runs one job at a time on all eight GPUs of
one node. With the release defaults, under a latency limit of twice SGLang's
single-request time at the 90th percentile, its estimated capacity is 1.06x
to 1.24x that of SGLang 0.5.23 and 1.47x to 2.47x that of vLLM-Omni 0.34.0,
for the same requests, across `t2va`, `fl2va` and two `ref2va` shapes.
Capacity is the request rate it can take with the 90th percentile within the
limit, estimated from runs at one and two concurrent requests. The engines
were measured one after another, not alternated. vLLM-Omni's default layout
does not load on this node, so it ran with its text encoder over the 8 GPUs.
See its
[performance page](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md).

With this method, all four language models run faster than any open-source
engine we measured on the same machine. For 2026.12.14 that comparison uses
the other engines' readings taken for 2026.12.7, except DeepInfer's, which
was measured again.
That was not the goal we set; it is where the road toward the physical limit
led. Our peers do better on some scenarios and metrics, and each performance
page lists them in "Where the others are better"; they are all on our to-do
list.

On the scale of the physical limit, every engine on that machine, ours
included, is still far from the theoretical bound. We are all still halfway
there.

## Supported models and hardware

| Model | Feature | Hardware | Feature | Status |
|---|---|---|---|---|
| GLM-5.3 | `model-glm53` | 8x B200 | `hw-b200x8` | Active |
| DeepSeek-V4-Pro | `model-dsv4pro` | 8x B200 | `hw-b200x8` | Active |
| DeepSeek-V4.1-Flash | `model-dsv41f` | 8x B200 | `hw-b200x8` | Active |
| Hy4 | `model-hy4` | 8x B200 | `hw-b200x8` | Active |
| MiniMax-H3 (video) | none: `./build.sh --model mxh3` | 8x B200 | none: `--hw b200x8` | Active |

The status of each model and the release that last changed it: [MODELS.md](MODELS.md).

## Performance

Each model's performance page gives its output throughput on 8x B200 (512 requests of 8K input and
1K output tokens, 256 concurrent requests), its latency at low concurrency and under mixed workloads,
its accuracy against a reference engine on the same weights, how it compares with other engines
measured on the same machine in the same layout (DP8 + EP8), its distance to the hardware limit and the
planned work, with the commands to reproduce every number:

| Model | 2026.12.14 | Previous release |
|---|---|---|
| GLM-5.3 | [PERFORMANCE-v2026.12.14.md](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md) | [PERFORMANCE-v2026.12.7.md](models/glm53/b200x8/PERFORMANCE-v2026.12.7.md) |
| DeepSeek-V4-Pro | [PERFORMANCE-v2026.12.14.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.14.md) | [PERFORMANCE-v2026.12.7.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.7.md) |
| DeepSeek-V4.1-Flash | [PERFORMANCE-v2026.12.14.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.14.md) | [PERFORMANCE-v2026.12.7.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.7.md) |
| Hy4 | [PERFORMANCE-v2026.12.14.md](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md) | [PERFORMANCE-v2026.12.7.md](models/hy4/b200x8/PERFORMANCE-v2026.12.7.md) |

A page is frozen once its release is out; each model's `PERFORMANCE.md` lists all of them. Each
language model's 2026.12.14 page has a section on what changed since 2026.12.7, including what got
worse.
[docs/en/performance.md](docs/en/performance.md) describes the method the pages share, the rules for
comparing engines and how to prepare the official corpora.

MiniMax-H3 generates video, so its page uses its own method (requests per hour under a latency
limit, against SGLang and vLLM-Omni on the same machine):
[models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md).

## Quick start

```bash
# 1. Build for one model and one hardware profile: about 5-10 minutes of
#    compiling on a 32-thread host, plus 2.7-4.7 GB of downloads the first time.
./build.sh --model glm53 --hw b200x8

# 2. Serve. On first start the runtime artifacts are prepared from the
#    official weights and cached under ~/.cache/inferground (under a second
#    for GLM-5.3; about 2 minutes for DeepSeek-V4.1-Flash).
./target/release/inferground serve --model-path /path/to/GLM-5.3 --port 30000

# 3. Send a request.
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "glm-5.3", "messages": [{"role": "user", "content": "Hello"}]}'
```

Per-model guides:
[GLM-5.3](docs/en/quickstart-glm53.md) ·
[DeepSeek-V4-Pro](docs/en/quickstart-dsv4pro.md) ·
[DeepSeek-V4.1-Flash](docs/en/quickstart-dsv41f.md) ·
[Hy4](docs/en/quickstart-hy4.md) ·
[MiniMax-H3](docs/en/quickstart-mxh3.md).
Building from source and in Docker: [docs/en/build.md](docs/en/build.md).

## Features

These are the features of the language models. MiniMax-H3 has its own HTTP API,
which follows SGLang's video server (`/v1/videos`): see
[docs/en/api-mxh3.md](docs/en/api-mxh3.md).

- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
  Anthropic `/v1/messages`, `/tokenize`, `/detokenize`, `/health`,
  `/health_generate`, `/metrics` (Prometheus), `/get_server_info`, abort. Health checks and metrics:
  [docs/en/metrics.md](docs/en/metrics.md).
- **Requests**: streaming with usage; temperature, top-p, top-k, min-p, seed;
  presence, frequency and repetition penalties; logit bias; stop strings and
  token ids; min and max tokens; logprobs and top logprobs; structured output
  (JSON schema, JSON object, regex); tool calling (auto, required, named);
  separate reasoning content, switchable through `chat_template_kwargs`. The
  end-of-sequence or stop token that ends an answer is not in the text, but
  `usage` counts it and the logprobs have an entry for it, as in SGLang and
  vLLM.
- **Engine**: data-parallel attention with expert-parallel MoE across 8 GPUs,
  continuous batching, chunked prefill, multi-token-prediction speculative
  decoding that works together with sampling and structured output, CUDA
  graphs, FP8.
- **Cross-request cache**: GPU prefix cache (radix tree over page hashes),
  host-memory tier and disk tier, with cache-aware routing across
  data-parallel ranks. All three are off by default and one option turns
  each on; they suit a shared system prompt, multi-turn chat and agents.
  Unlike SGLang and vLLM, the prefix cache is off by default: at high
  concurrency GPU memory is tight and the hit rate low, and the
  implementation still has an overhead. [docs/en/cache.md](docs/en/cache.md)
  and each model's quickstart give the options and their cost.
- **Operations**: overload returns 503 with a bounded queue, warm-up,
  graceful shutdown, request logging, Docker image.

## Architecture: built for any device

InferGround is written in **Rust**. The server is a single binary: the front
end starts one worker process per GPU from the same binary, so the front end
and the workers always come from the same build. The server process starts
no Python interpreter and depends on no other inference framework.

The first release supports only NVIDIA B200, but InferGround was not designed
for one vendor. Its structure lets a device be supported and optimized **with
the vendor's own software libraries only**.

### Two layers: a shared serving layer, a separate device layer

| Layer | What it holds | Relation to the device |
|---|---|---|
| Serving layer (shared by every model and every device) | HTTP API (OpenAI and Anthropic protocols, streaming, overload control), tokenization and chat templates, tool-call and reasoning parsing, structured-output constraints, the cross-request cache framework (prefix index, host-memory tier, disk tier), process management | device-independent, holds no device code |
| Device layer (one per model x device) | batching and scheduling, prefill and decode steps, speculative decoding, on-device sampling, memory and weight layout, multi-GPU parallelism and communication, every device kernel | written for this one device only |

The interface between the two layers says what the model does (take a batch
of requests, run a step, hand back tokens), not on which device. The device
is chosen at build time: each device is a hardware feature, and its code
lives in its own directory under the model's directory. Adding a device means
adding such a directory; the serving layer does not change.

Without a common abstraction layer for many kinds of hardware, there is no
lowest common denominator either. A new device's special instructions, memory
hierarchy and interconnect topology can be used directly and fully in its own
device layer.

### What a device has to provide

Most of the device layer is host-side orchestration written in Rust:
scheduling, batching, memory management, the control flow of speculative
decoding, multi-GPU coordination. It calls the device software stack through
a C interface, and needs only a few basic capabilities:

- **a runtime**: device memory allocation, streams and events, kernel loading
  and launch;
- **a kernel compiler**: kernels are compiled into device images at build
  time, never while serving;
- **a collective communication library**: all-to-all, all-reduce and so on
  between GPUs;
- **math libraries (optional)**: GEMMs and other basic operators, which
  hand-written kernels can also replace.

The software stacks of the mainstream accelerator vendors all provide these.
The weight layout is also generated per device: on first start the official
weights are converted to the layout that suits this device's kernels and
cached, so different devices can lay out their data entirely differently.

### Which existing implementations the first release reuses

To make the first release, part of the device kernels on B200 reuse mature
open-source implementations (attention, MoE, GEMM, communication),
regenerated for each model's actual shapes. The device layer calls them as
prebuilt kernels or separate libraries through a C interface.

They are all enclosed in their own model x device directory, invisible to the
serving layer and to other combinations. Host-side scheduling, batching,
caching, speculative decoding and sampling orchestration are InferGround's
own Rust code and do not depend on where these kernels come from. They are a
choice of the first release, not an architectural dependency: on B200 we will
replace them, by expected gain, with implementations closer to the physical
limit; on other devices the same places can hold the vendor's own kernel
libraries, or kernels written for that hardware.

### What this means for hardware vendors

- **Write the device layer; the rest is ready.** Supporting a new device
  means kernels, memory management and multi-GPU communication. The serving
  layer's API compatibility, chat templates and parsing, structured output
  and cross-request cache work as they are, and users see the same serving
  behaviour as on B200.
- **Only the vendor's own software stack.** There is no third-party inference
  framework or third-party language runtime to port first, and no waiting for
  an upstream project to accept patches.
- **Optimizations are not held back by other devices.** Each optimization on
  your device has a regression scope of that one combination (the O(1)
  above). You do not need to prove it does no harm to other vendors' devices,
  and their changes do not slow you down.
- **The same yardstick.** The same black-box test system (correctness,
  accuracy, stability, performance), the same official method and the same
  "distance to the bound" reporting. Results on different devices can be read
  side by side, comparing each one's distance to its own physical limit.

## Benchmark principles

InferGround chooses its benchmark by one rule:

> **Maximize the tokens a given device produces per second, without hurting
> the user's experience.**

In practice:

- **Workload**: each request has 8,192 input tokens and 1,024 output tokens;
  256 concurrent requests in a closed loop, 512 requests in all; one node of
  8x B200.
- **Throughput**: the mean output tokens per second over the whole timed
  window.
- **User-experience threshold**: the mean time per output token after the
  first (TPOT) of each request is at most 100 ms, that is at least about
  10 tokens per second per request, about as fast as a person reads.
- **Time to first token (TTFT)**: no threshold; its distribution is reported.
  The test releases 256 requests at once, about 2 million input tokens that
  queue for prefill, so the high percentiles of TTFT mostly reflect that
  burst, not steady-state waiting.
- **No accuracy discount**: every model is compared with a reference engine
  on the same questions, and the differences must be within statistical
  noise.

The full method and the fairness rules (same machine, weights, client and
requests for every engine; the same DP8 + EP8 layout; each engine tuned and
started at least twice; runs with a host stall in the window discarded) are
in [docs/en/performance.md](docs/en/performance.md) and each performance page.

## Requirements and known limitations

- 8x NVIDIA B200 on one node, CUDA 13.0, Rust 1.98.1; the full list is in
  [docs/en/build.md](docs/en/build.md#dependency-matrix).
- **GLM-5.3 host prerequisites:** the NVIDIA driver (`libcuda.so.1`) and the
  system `libpython3.12`; no CUDA toolkit is needed to run it (building needs
  the toolkit as listed in the dependency matrix).
- **DeepSeek-V4.1-Flash host prerequisites:** the NVIDIA driver, the system
  `libpython3.12` (the Engram library the build compiles links it) and `g++`
  (GCC 13), which DeepGEMM drives at prepare time and at server start with
  the pinned CUDA compiler the build downloads; no CUDA toolkit is needed on
  the host. Its build stops until you choose FA4 vision attention on or off
  (`--fa4 on` or `--fa4 off`, see the license note below).
- **MiniMax-H3 host prerequisites:** the NVIDIA driver, and `ffprobe` and
  `ffmpeg` 6.0 or newer on `PATH`, which the default service needs to start;
  no CUDA toolkit is needed on the host to run it.

## Validated scope

What the release tests of each language model cover, from its performance page
("Version and setup" for the defaults, "Results of this release" for the results):

| | GLM-5.3 | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash | Hy4 |
|---|---|---|---|---|
| GPUs | 8x B200, one node | 8x B200, one node | 8x B200, one node | 8x B200, one node |
| Parallel layout | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 |
| Running requests | up to 32 per GPU, 256 per node; more wait in the queue | same | same | same |
| Concurrency measured | 256 (1, 16 and 64 carried over from 2026.12.7) | 256 (1, 16 and 64 not measured on this release) | 1, 16, 64 and 256 | 256 (1, 16 and 64 carried over from 2026.12.7) |
| Context limit by default | 1,048,576 tokens | 1,048,576 tokens | 1,048,576 tokens | 900,086 tokens (917,110 with pooled prefill off or with speculative decoding off; 805,366 with Mega MoE on, 822,390 with Mega MoE on and pooled prefill off) |
| Input | text | text | text and images | text and images |
| Speculative decoding | on (MTP) | on (MTP) | on (DSpark) | on (DFly2) |
| Prefix cache by default | off | off | off | off |

Every language model is served and tested through the OpenAI-compatible HTTP API
with the test kit in `testkit/`; each page reports its correctness, accuracy
and performance results against the reference engines, including anything that
did not pass. Only 8x B200 in one node is supported. A request longer than the
context limit is rejected with an error.

MiniMax-H3 runs one job at a time on all eight GPUs of one node. Its
[performance page](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md) lists what was measured
and what was not.

## Next steps

Each model has a list of work ordered by expected gain, every item with its
basis and confidence, in the "Next optimizations" section of its performance
page. The leading items:

| Model | Leading work | Expected gain (official method) |
|---|---|---|
| GLM-5.3 | prefill expert-parallel balance (redundant expert copies chosen per step) with the expert exchange overlapped by compute | about +3% neutral, estimated before Mega MoE was on by default and not recomputed; the eight items of 2026.12.7 are done or closed |
| DeepSeek-V4-Pro | replicating the hottest experts; decode small-kernel fusion; issuing the next decode step before the host has the previous step's results; a new kernel structure for decode dense GEMMs | seven items together +0.8% to +4.7%, about +2.4% in the middle, each discounted by how well estimates of its kind came true |
| DeepSeek-V4.1-Flash | small-row decode kernels (+2.2% to +3.2%); full- and mid-width decode MoE (0 to +2.1%); prefill mHC; adjacent-kernel fusion; the rest of the host-side items | 2026.12.7's +2.4% to +7.8%, not recomputed; part of the host-side items is done (+2.2% measured), so what is left is smaller |
| Hy4 | Mega MoE and the fused iHC kernels on by default once their numerics pass the accuracy and sampling checks; iHC at the per-row cost of DeepSeek-V4-Pro's mHC kernels; CUDA graphs with continued steps for verify steps; GLM-5.3's attention kernel and low-latency MoE path in verify steps | neutral +18% to +21% (to 5,060-5,200 tok/s; the same code with both on measures +21.7%); optimistic not stated until recomputed |

Under mixed load, the largest open item for DeepSeek-V4-Pro is still prefill
steps that no longer pause decode. This release's defaults raised its soak
scenario by 5.4%, and the remaining gain was not estimated again.

DeepSeek-V4-Pro has reached 95-99% of its attainable bound. DeepSeek-V4.1-Flash
reached 93-98% of its bound with 2026.12.7, and the bound was not recomputed.
GLM-5.3 measures above the bound worked out without Mega MoE, and Hy4's
defaults reach 82-85% of its neutral scenario.
Beyond that lies the distance we cannot yet name concrete work for: sharing
the power cap between tensor cores and HBM, making expert parallelism wait
less, and keeping small-row steps from being dominated by fixed latency.
Turning these problems, one by one, into work that can be scheduled is what
moves the attainable bound toward the theoretical one. It is a long road, and
it is why InferGround exists.

## Explore with us

**Use InferGround as your baseline.** InferGround is open source under the
Apache License 2.0. Anyone is welcome to use it as a baseline to keep
exploring the physical limits of inference: another parallel layout, a better
kernel, a new schedule. Each combination's code is separate, so a change to
one combination never has to worry about the others. See
[Contributing](#contributing) below.

**Call for devices.** If you have a data-centre device InferGround does not
support yet, tell us. The InferGround team will work with you to take
inference on that device to its limit, and report how far it is from its
bounds with the method above. Please open an issue on
[InferGround/inferground](https://github.com/InferGround/inferground/issues)
with:

- the device model, the number of devices per node and the interconnect;
- the vendor software stack and its version;
- the models you want to run;
- the access you can offer.

## Contributing

**We welcome pull requests. This repository does not merge them directly.**

InferGround is system software. A mistake in a kernel or in the scheduler can
give wrong answers, crash a server under load or cost throughput, and much of
that shows only on the target hardware, under the full set of tests. So every
commit on this repository's `main` is a release. Each release was developed in
our private repository, passed the full release tests on 8x B200, and was
published on its release day, usually once a week. Our own changes take
exactly the same path. Nobody commits to this repository directly.

A pull request goes through four steps:

1. **Review here.** You open a pull request against `main`. CI runs the CPU
   checks, and the maintainers review it and discuss it with you on the pull
   request. For anything larger than a bug fix, open an issue first, so we can
   agree on the design before you write code.
2. **Into the private repository.** Once the change is accepted, a maintainer
   applies your commits to our private repository. If they need adapting to
   changes made there since, the adaptations go in separate commits and are
   explained on the pull request.
3. **Full tests.** Your change runs through the same release tests as every
   other change on 8x B200:
   - correctness and accuracy against reference engines;
   - stability and robustness under load;
   - the official performance method.

   If a test fails, we post the result on the pull request and keep it open
   for a fix.
4. **Release.** The change is published with the first release whose tests it
   passes. We then close the pull request with a link to that release. GitHub
   shows the pull request as closed, not merged, because each release is
   published as one commit. You are credited on that commit as a co-author
   (`Co-authored-by`) and in the [changelog](CHANGELOG.md).

**Test before you open a pull request.** Every test we run is in
[`testkit/`](testkit/README.md). The more of them you run first, the faster
your change goes through:

| Your change | Run first |
|---|---|
| Any change | the CPU checks, no GPU needed: `IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh --only cargo` |
| testkit itself | its self-test, CPU only: `pytest -q testkit/tests` |
| Anything that runs on the GPU, if you have 8x B200 | testkit `smoke,api,correctness` for each model you changed; also `accuracy` if numerics change, and the official performance method before and after if speed changes. Attach the `result.json` files to the pull request |

No 8x B200? Send the pull request anyway and say so in it; we run the GPU
tests. [CONTRIBUTING.md](CONTRIBUTING.md) has the details and the exact
commands. Report security issues as [SECURITY.md](SECURITY.md) describes, not
in a pull request.

## Documentation

- [Architecture overview](docs/en/architecture.md)
- [Performance: method, comparison rules and corpora](docs/en/performance.md)
- [Cross-request KV cache: tiers, options, routing and cost](docs/en/cache.md)
- [Health checks and Prometheus metrics](docs/en/metrics.md)
- [Testing (correctness, accuracy, stability)](testkit/README.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
  [Code of conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)

## Third-party runtime components

The build downloads some components that are not open source, directly from
NVIDIA, and you accept their license terms by building InferGround:

- the CuTe DSL runtime (`libcute_dsl_runtime.so`, from the
  `nvidia-cutlass-dsl` package) under the NVIDIA Software License Agreement;
- NVSHMEM (`nvidia-nvshmem-cu13`) and the CUDA runtime libraries under
  NVIDIA's End User License Agreements;
- for DeepSeek-V4.1-Flash, the CUDA 13.2.86 compiler (`nvidia-cuda-nvcc`,
  `nvidia-nvvm`, `nvidia-cuda-crt`, `nvidia-cuda-cccl`) under the NVIDIA CUDA
  EULA, used to compile kernels on your machine;
- for DeepSeek-V4.1-Flash, only if you build with FA4 vision attention
  (`./build.sh --model dsv41f --hw b200x8 --fa4 on`; the build stops until
  you choose `--fa4 on` or `--fa4 off`): the CuTe DSL (`nvidia-cutlass-dsl`
  and its `nvidia-cutlass-dsl-libs-*` wheels, downloaded from PyPI) under the
  NVIDIA Software License Agreement, not Apache-2.0; building with
  `--fa4 on` means accepting those terms. It is used with the open-source FA4
  sources (`flash-attn-4`, BSD-3-Clause) and their Python dependencies to
  generate the FA4 library on your machine. The generated library, the CuTe
  DSL runtime and the downloaded wheels (`inferground-kernels/fa4/`,
  `inferground-sources/fa4-wheels/`) must not be redistributed: remove them
  before you pass on a build directory or image. `--fa4 off` builds without
  them; the vision tower then uses the built-in attention, about 12 times
  slower per image (mixed image and text throughput about 0.43 of
  `--fa4 on`; text-only requests are not affected).

For MiniMax-H3 the build also downloads, from PyPI, the `imageio-ffmpeg` wheel.
The `ffmpeg` program inside it is open source, under GPL-3.0-or-later; the
server runs it as a separate process to write MP4 files.

InferGround does not redistribute these components. The full list of build
inputs, with versions, sources and licenses, is in
[docs/en/build.md](docs/en/build.md#third-party-build-inputs) and
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## License

InferGround is licensed under the [Apache License 2.0](LICENSE). It contains
code ported from or derived from other open-source projects; their notices
are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights are not
part of this repository and are subject to their own licenses.

The Hy4 weights are licensed by Tencent under the Tencent Hy License 1.0.
It is derived from the Apache License 2.0 but adds commercial terms (section
10, large-scale model-as-a-service use), so it is not the Apache License.
You download the weights yourself from Hugging Face (`tencent/Hy4`,
`tencent/Hy4-FP8`), ModelScope (`Tencent-Hunyuan/Hy4`) or GitCode, and your
use of them is governed by Tencent's license. InferGround does not distribute
the weights.

The MiniMax-H3 weights are licensed by MiniMax under the MiniMax H3 Community
License Agreement, which is not an open-source license. It does not cover the
European Union, the United Kingdom, the Republic of Korea or the United States
of America, and it adds commercial terms (section IV) and use restrictions
(section V and Exhibit A). You download the weights yourself from Hugging Face
(`MiniMaxAI/MiniMax-H3`), and your use of them is governed by MiniMax's
license. InferGround does not distribute the weights. See the
[quick start](docs/en/quickstart-mxh3.md#1-requirements).
