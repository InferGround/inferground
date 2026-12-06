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

> Status: first public release (2026.12.7). The validated scope is listed under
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
GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4.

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
release defaults. How the two bounds are estimated, and every item behind
them, is on each model's performance page.

| Model | Output throughput (tok/s) | Attainable bound (tok/s) | Share of the attainable bound | Theoretical bound (tok/s, reference only) |
|---|---:|---:|---:|---:|
| GLM-5.3 | 7,368 | 7,690-9,040 (neutral 8,180) | 82-96% (neutral 90%) | 18,100 |
| DeepSeek-V4-Pro | 8,485 | 8,980-9,650 | 88-95% | 16,700 |
| DeepSeek-V4.1-Flash | 23,487 | 24,050-25,320 | 93-98% | 81,000 |
| Hy4 | 3,674 | neutral 5,060-5,200; optimistic 6,030-6,230 | 71-73%; 59-61% | 15,859 |

- For the first three models the attainable bound is the measured throughput
  plus the expected gain of each planned item on the page's list. Each item
  has its basis, a range and a confidence, and overlaps are counted once.
- Hy4 is the youngest line of the release. Its attainable bound is
  "reaching the efficiency our own GLM-5.3 and DeepSeek-V4-Pro builds already
  reach on the same machine": the neutral scenario matches GLM-5.3, the
  optimistic one also matches DeepSeek-V4-Pro's decode read bandwidth. Its
  row uses the measurement the bound is built on; the release defaults
  measured 3,680 tok/s.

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

| Model | InferGround (tok/s) | Other open-source engines on the same machine, each in its best configuration (tok/s) |
|---|---:|---|
| GLM-5.3 | 7,368 | TensorRT-LLM 6,176; SGLang 4,892; vLLM 4,820 |
| DeepSeek-V4-Pro | 8,468 | SGLang 7,430; TensorRT-LLM 7,195; vLLM 5,843 |
| DeepSeek-V4.1-Flash | 23,888 | DeepInfer 22,922 |
| | 23,487¹ | TensorRT-LLM 20,113; vLLM 15,750; SGLang 12,435 |
| Hy4 | 3,680 | vLLM 2,613; SGLang 2,231 |

¹ Measured on a second, identical node, compared only with the engines
measured on that node. DeepInfer and InferGround alternated on one node in
one window.

With this method, all four models of the first release run faster than any
open-source engine we measured on the same machine. That was not the goal we
set; it is where the road toward the physical limit led. Our peers do better
on some scenarios and metrics, and each performance page lists them in
"Where the others are better"; they are all on our to-do list.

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

The status of each model and the release that last changed it: [MODELS.md](MODELS.md).

## Performance

Each model's performance page gives its output throughput on 8x B200 (512 requests of 8K input and
1K output tokens, 256 concurrent requests), its latency at low concurrency and under mixed workloads,
its accuracy against a reference engine on the same weights, how it compares with other engines
measured on the same machine in the same layout (DP8 + EP8), its distance to the hardware limit and the
planned work, with the commands to reproduce every number:

| Model | Performance page |
|---|---|
| GLM-5.3 | [models/glm53/b200x8/PERFORMANCE.md](models/glm53/b200x8/PERFORMANCE.md) |
| DeepSeek-V4-Pro | [models/dsv4/b200x8/PERFORMANCE.md](models/dsv4/b200x8/PERFORMANCE.md) |
| DeepSeek-V4.1-Flash | [models/dsv41f/b200x8/PERFORMANCE.md](models/dsv41f/b200x8/PERFORMANCE.md) |
| Hy4 | [models/hy4/b200x8/PERFORMANCE.md](models/hy4/b200x8/PERFORMANCE.md) |

[docs/en/performance.md](docs/en/performance.md) describes the method the pages share, the rules for
comparing engines and how to prepare the official corpora.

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
[Hy4](docs/en/quickstart-hy4.md).
Building from source and in Docker: [docs/en/build.md](docs/en/build.md).

## Features

- **API**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
  Anthropic `/v1/messages`, `/tokenize`, `/detokenize`, `/health`,
  `/health_generate`, `/metrics` (Prometheus), `/get_server_info`, abort.
- **Requests**: streaming with usage; temperature, top-p, top-k, min-p, seed;
  presence, frequency and repetition penalties; logit bias; stop strings and
  token ids; min and max tokens; logprobs and top logprobs; structured output
  (JSON schema, JSON object, regex); tool calling (auto, required, named);
  separate reasoning content, switchable through `chat_template_kwargs`.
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

## Validated scope

What the release tests of each model cover, from its performance page
("Version and setup" for the defaults, "Results of this release" for the results):

| | GLM-5.3 | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash | Hy4 |
|---|---|---|---|---|
| GPUs | 8x B200, one node | 8x B200, one node | 8x B200, one node | 8x B200, one node |
| Parallel layout | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 |
| Running requests | up to 32 per GPU, 256 per node; more wait in the queue | same | same | same |
| Concurrency measured | 1, 16, 64 and 256 | 256 (1, 16 and 64 not measured on this release) | 1, 16, 64 and 256 | 1, 16, 64 and 256 |
| Context limit by default | 1,048,576 tokens | 1,048,576 tokens | 1,048,576 tokens | 917,110 tokens |
| Input | text | text | text and images | text and images |
| Speculative decoding | on (MTP) | on (MTP) | on (DSpark) | on (DFly2) |
| Prefix cache by default | off | off | off | off |

Every model is served and tested through the OpenAI-compatible HTTP API
with the test kit in `testkit/`; each page reports its correctness, accuracy
and performance results against the reference engines, including anything that
did not pass. Only 8x B200 in one node is supported. A request longer than the
context limit is rejected with an error.

## Next steps

Each model has a list of work ordered by expected gain, every item with its
basis and confidence, in the "Next optimizations" section of its performance
page. The leading items:

| Model | Leading work | Expected gain (official method) |
|---|---|---|
| GLM-5.3 | expert exchange of verify steps on the low-latency path; a second round of prefill small-kernel fusion; two-batch overlap of the prefill expert exchange; a faster sparse MLA attention | eight items together +4% to +23%, about +11% neutral |
| DeepSeek-V4-Pro | decode small-kernel fusion; a new kernel structure for decode dense GEMMs; a shorter MegaMoE cross-GPU protocol; replicating the hottest experts | twelve items together +5.8% to +13.7% |
| DeepSeek-V4.1-Flash | small-row decode kernels (GEMM split along K, sparse attention split over keys); the second half of the decode MoE kernel; prefill mHC; host-side items | five items together +2.4% to +7.8% |
| Hy4 | context-parallel prefill, so every prefill step loads the 8 GPUs evenly; prefill cost per row down to GLM-5.3's; verify-step read bandwidth at GLM-5.3's, and at DeepSeek-V4-Pro's in the optimistic scenario | neutral +38% to +42%, optimistic +64% to +70% |

Under mixed load, the largest item for DeepSeek-V4-Pro is prefill steps that
no longer pause decode; with the other items, its soak scenario is expected
to gain +19% to +61%.

The first three models have reached about 90% of their attainable bounds.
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
[CONTRIBUTING.md](CONTRIBUTING.md).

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

## Documentation

- [Architecture overview](docs/en/architecture.md)
- [Performance: method, comparison rules and corpora](docs/en/performance.md)
- [Cross-request KV cache: tiers, options, routing and cost](docs/en/cache.md)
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
  EULA, used to compile kernels on your machine.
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
