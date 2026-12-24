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

> **Security:** in releases 2026.12.7 to 2026.12.21, a crafted JSON request can
> stop the server. Upgrade to 2026.12.24; see the
> [security advisories](https://github.com/InferGround/inferground/security/advisories).

> Status: release 2026.12.24, which is 2026.12.21 with that fix (the first
> public release was 2026.12.7). The performance figures below are those
> published with 2026.12.21. What changed:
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
adds MiniMax-H3, a model that generates video with audio. Release 2026.12.21
adds MiMo-V2.6-Flash.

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

We report two kinds of load with equal weight, both on 8x B200 with each
model's release defaults:

- **The [official method](#benchmark-principles)**: 256 concurrent requests
  with fixed 8,192-token prompts, a closed loop, output tokens per second.
- **[Long agent conversations](#long-agent-conversations)**: recorded
  coding-agent sessions replayed at concurrency 256, whose prompts grow turn
  by turn and reuse most of their prefix, with the prefix cache on; total
  tokens per second.

This release's main work was on the second: on the three models measured
both ways, long agent conversations with the 2026.12.21 defaults run 2.0 to
3.8 times as fast as with the 2026.12.14 defaults (same node and method,
pre-release builds), while the official throughput held (GLM-5.3 +2.2%, the other
three within ±2%).

### Official method

The 2026.12.14 column is the previous release, as its README gives it. In
each row both values come from the same node and the same method; the notes
say which node and how many runs. How the two
bounds are estimated, and every item behind them, is on each model's
performance page.

| Model | 2026.12.14 (tok/s) | 2026.12.21 (tok/s) | Change | Attainable bound (tok/s) | Share of the attainable bound | Theoretical bound (tok/s, reference only) |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3[¹](docs/en/benchmark-notes-v2026.12.21.md#o1) | 8,558 | 8,749 | +2.2% | not recomputed[¹](docs/en/benchmark-notes-v2026.12.21.md#o1) | not stated[¹](docs/en/benchmark-notes-v2026.12.21.md#o1) | 18,100 |
| DeepSeek-V4-Pro[³](docs/en/benchmark-notes-v2026.12.21.md#o3) | 8,494 | 8,531 | flat (within ±2%)[³](docs/en/benchmark-notes-v2026.12.21.md#o3) | 8,560-8,890 (2026.12.14's) | 95-99% | 16,700 |
| DeepSeek-V4.1-Flash[⁴](docs/en/benchmark-notes-v2026.12.21.md#o4) | 24,255 | 24,482 | flat (within ±2%)[⁴](docs/en/benchmark-notes-v2026.12.21.md#o4) | 24,460-25,750 (2026.12.7's)[⁴](docs/en/benchmark-notes-v2026.12.21.md#o4) | not recomputed[⁴](docs/en/benchmark-notes-v2026.12.21.md#o4) | 81,000 |
| Hy4[⁷](docs/en/benchmark-notes-v2026.12.21.md#o7) | 4,285 | 4,281 | flat (within ±2%)[⁷](docs/en/benchmark-notes-v2026.12.21.md#o7) | neutral 5,060-5,200; optimistic not stated[²](docs/en/benchmark-notes-v2026.12.21.md#o2) | neutral 82-85%; optimistic not stated[²](docs/en/benchmark-notes-v2026.12.21.md#o2) | 15,859 |
| MiMo-V2.6-Flash[⁸](docs/en/benchmark-notes-v2026.12.21.md#o8) | - | 12,542 | new model[⁸](docs/en/benchmark-notes-v2026.12.21.md#o8) | not computed | not computed | not computed |

Each row compares the two releases on the same node with the same method;
a change within ±2% is written as flat. Each superscript links
to its note: node, runs, builds and how the bounds are estimated.
Why the theoretical bound is out of reach today, and every note of this
table: [benchmark notes](docs/en/benchmark-notes-v2026.12.21.md#official-method).

### Long agent conversations

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent
sessions: every request re-sends the session's whole history, prompts grow
turn by turn up to about a million tokens, and 256 sessions are in flight.
The prefix cache is on in every engine. The figure is total tokens per second
(prompt and output) over the measured window. Node B for every row.

| Model | 2026.12.14 defaults (total tok/s) | 2026.12.21 defaults (total tok/s) | Change | 2026.12.21 defaults (output tok/s) | Other engine on the same node, long-conversation configuration (total tok/s) | Other engine (output tok/s) | InferGround's ratio (total tok/s) |
|---|---:|---:|---:|---:|---|---:|---:|
| GLM-5.3[ᵃ](docs/en/benchmark-notes-v2026.12.21.md#ag-a) | 85,671 | 188,174 | +120% | 1,281 | SGLang 2544c9a 137,599 | 975 | 1.37x[ᵃ](docs/en/benchmark-notes-v2026.12.21.md#ag-a) |
| DeepSeek-V4-Pro[ᵇ](docs/en/benchmark-notes-v2026.12.21.md#ag-b) | 104,844 | 208,066 | +98% | 1,432 | SGLang 0.5.23 165,105 | 1,356 | 1.26x[ᵇ](docs/en/benchmark-notes-v2026.12.21.md#ag-b) |
| DeepSeek-V4.1-Flash[ᶜ](docs/en/benchmark-notes-v2026.12.21.md#ag-c) | 309,297 / 320,923 | 1,187,931 | +284% / +270% | 9,075 | SGLang nightly e45e1d0c 908,286 | 6,210 | 1.31x[ᶜ](docs/en/benchmark-notes-v2026.12.21.md#ag-c) |
| Hy4[ᵈ](docs/en/benchmark-notes-v2026.12.21.md#ag-d) | not measured | 64,039 | - | 722 | no healthy run | - | not stated |
| MiMo-V2.6-Flash[ᵉ](docs/en/benchmark-notes-v2026.12.21.md#ag-e) | - (new) | 53,026 | - | 390 | SGLang 0.5.23 97,806 | 822 | 0.54x |

Total tok/s is (prompt + output tokens) / window seconds, the prompt tokens
including those served from the prefix cache (AgentX's definition), so most
of it is cached input. Ratios use total tok/s. Rows come from pre-release
builds and windows of different lengths and are not compared with each other.
Builds, runs and each other engine's conditions:
[benchmark notes](docs/en/benchmark-notes-v2026.12.21.md#long-agent-conversations).

## Fellow travellers

SGLang, vLLM, TensorRT-LLM and DeepInfer are fellow travellers on the road to
the physical limit, and we have learned a lot from their implementations. To
give readers a reference on the same machine, we measured them with the same
method, each in its best configuration we found, in the same parallel layout
(DP8 + EP8):

| Model | Node | InferGround 2026.12.21 (tok/s) | Other open-source engines on the same node, each in its best configuration (tok/s) | InferGround's ratio to each, 2026.12.14 → 2026.12.21 |
|---|---|---:|---|---|
| GLM-5.3 | B | 8,749 | TensorRT-LLM 6,176; SGLang 4,892; vLLM 4,820 | 1.39x → 1.42x; 1.75x → 1.79x; 1.78x → 1.81x |
| DeepSeek-V4-Pro | A | 8,531 | SGLang 7,474[⁵](docs/en/benchmark-notes-v2026.12.21.md#f5) | 1.137x → 1.141x |
| DeepSeek-V4.1-Flash | A | 24,482 | DeepInfer 22,348[⁹](docs/en/benchmark-notes-v2026.12.21.md#f9) | 1.09x → 1.10x |
| Hy4[⁶](docs/en/benchmark-notes-v2026.12.21.md#f6) | A | 4,281 | vLLM 2,613; SGLang 2,231 | 1.64x → 1.64x; 1.92x → 1.92x |

Each engine runs in its best configuration we found, and numbers are compared
only within one node (A and B are two identical 8x B200 nodes). MiMo-V2.6-Flash
and MiniMax-H3 against other engines, older readings and each row's
conditions: [benchmark notes](docs/en/benchmark-notes-v2026.12.21.md#fellow-travellers).

With this method, all four language models run faster than any open-source
engine we measured on the same machine. For 2026.12.14 and 2026.12.21 that
comparison uses the other engines' readings taken for 2026.12.7, except
DeepInfer's, which was measured again for 2026.12.14.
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
| MiMo-V2.6-Flash | `model-mimo26f` | 8x B200 | `hw-b200x8` | Active |

The status of each model and the release that last changed it: [MODELS.md](MODELS.md).

## Performance

Each model's performance page gives its output throughput on 8x B200 (512 requests of 8K input and
1K output tokens, 256 concurrent requests), its latency at low concurrency and under mixed workloads,
its accuracy against a reference engine on the same weights, how it compares with other engines
measured on the same machine in the same layout (DP8 + EP8), its distance to the hardware limit and the
planned work, with the commands to reproduce every number:

| Model | 2026.12.21 | Previous release |
|---|---|---|
| GLM-5.3 | [PERFORMANCE-v2026.12.21.md](models/glm53/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md) |
| DeepSeek-V4-Pro | [PERFORMANCE-v2026.12.21.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.14.md) |
| DeepSeek-V4.1-Flash | [PERFORMANCE-v2026.12.21.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.14.md) |
| Hy4 | [PERFORMANCE-v2026.12.21.md](models/hy4/b200x8/PERFORMANCE-v2026.12.21.md) | [PERFORMANCE-v2026.12.14.md](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md) |
| MiMo-V2.6-Flash | [PERFORMANCE-v2026.12.21.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md) | new in 2026.12.21 |

A page is frozen once its release is out; each model's `PERFORMANCE.md` lists all of them. Each
language model's 2026.12.21 page has a section on what changed since 2026.12.14, including what got
worse. The 6-hour soak of the 2026.12.21 build is complete for Hy4 (passed) and in progress for the
other language models; those results go on the next release's pages.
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
[MiniMax-H3](docs/en/quickstart-mxh3.md) ·
[MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md).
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
| Context limit by default | 1,048,576 tokens | 1,048,576 tokens | 1,048,576 tokens | 900,086 tokens (917,110 with pooled prefill off or with speculative decoding off; 804,086 with Mega MoE on, 822,390 with Mega MoE on and pooled prefill off) |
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

**Official method: models with less than 5% left are no longer optimized for
it.** Official throughput stays as a regression gate: no change may make it
worse. The room left is counted against the attainable bound, as each model's
performance page defines it.
- DeepSeek-V4-Pro is at 95-99% of its attainable bound; no more official-method
  work is scheduled for it.
- DeepSeek-V4.1-Flash was at 93-98% of its bound in 2026.12.7; none is
  scheduled for it either.
- GLM-5.3 measures above the bound worked out without Mega MoE. Once the
  attainable bound is recomputed for this release, the same rule applies.
- Hy4's defaults are at 82-85% of the neutral scenario. Most of the room left
  is in turning Mega MoE and the fused iHC kernels on by default: they stay
  off in this release because the accuracy checks did not pass, and are being
  fixed, with 2026.12.28 as the target.
- MiMo-V2.6-Flash: its attainable bound is worked out first, then the same
  rule applies.

The lists under "Next optimizations" on each model's performance page stay,
for reference.

**The focus moves to long agent conversations.** On this load this release
runs 2.0 to 3.8 times as fast as the previous release's defaults, and from
now on it counts as much as the official method:
- MiMo-V2.6-Flash: total throughput is 0.54x SGLang's, because it has no
  host-memory cache tier yet; 33% of prompt tokens come from the prefix cache,
  against SGLang's 94%. Next: a host-memory tier, with the goal of not
  trailing.
- DeepSeek-V4-Pro: 1.26x on total throughput but only 1.06x on output. First
  find out whether the difference comes from the two sides' prompt lengths in
  the window or from a higher cost per output token.
- Hy4: first get a healthy run of another engine to compare with, then judge
  the gap.
- GLM-5.3 and DeepSeek-V4.1-Flash: the other engines are measured again with
  their latest release and best configuration, in the same window as ours,
  and the ratios follow the new measurement.
- Method: agent figures are measured on the release build, at least twice
  each, and become part of every release's tests, on an equal footing with
  the official method.

Between the official method and the theoretical bound lies a distance we
cannot yet name concrete work for: dividing the tensor cores' and HBM's work
within the power cap, making expert parallelism wait less, and keeping steps
with few rows from being dominated by fixed latency. Only as these problems
become work that can be scheduled, one by one, will the attainable bound keep
moving toward the theoretical one. It is a long road, and it is why
InferGround exists.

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

The MiMo-V2.6-Flash weights are licensed by Xiaomi under the MIT License. Their
model card also carries a usage notice, which Xiaomi states does not amend the
license. You download the weights yourself from Hugging Face
(`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`), and InferGround does not distribute them.
