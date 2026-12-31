# InferGround

<!-- non-english:begin -->
**English** | [简体中文](README.zh-CN.md)
<!-- non-english:end -->

**Exploring the physical limits of inference.**

[Website](https://inferground.com/en/) | [Blog](https://inferground.org/blog/)

InferGround is an LLM inference engine written in Rust and CUDA for single-node
NVIDIA Blackwell servers. The model and the hardware are chosen when you
build: one build produces one `inferground` binary specialized for one model
on one hardware profile, with the official serving configuration compiled in.
After the build, `inferground serve` starts an OpenAI- and Anthropic-compatible
server. No environment variables or tuning flags are needed.

> **Security:** in releases 2026.12.7 to 2026.12.28, one request can stop the
> server. This affects GLM-5.3, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Hy4 and
> Hy4-Flash. Upgrade to 2026.12.29; see the
> [security advisories](https://github.com/InferGround/inferground/security/advisories).

> Status: release 2026.12.29, which is 2026.12.28 with that fix and a fix to the
> attention of GLM-5.3-Flash (the first public release was 2026.12.7). The
> performance figures below are those published with 2026.12.28, compared with
> 2026.12.21. What changed: [CHANGELOG.md](CHANGELOG.md). The validated
> scope is listed under [Validated scope](#validated-scope). Anything outside
> it is experimental.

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
adds MiMo-V2.6-Flash. Release 2026.12.28 adds Hy4-Flash and GLM-5.3-Flash.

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
model's release defaults unless a row says otherwise:

- **The [official method](#benchmark-principles)**: 256 concurrent requests
  with fixed 8,192-token prompts, a closed loop, output tokens per second.
- **[Long agent conversations](#long-agent-conversations)**: recorded
  coding-agent sessions replayed at concurrency 256, whose prompts grow turn
  by turn and reuse most of their prefix, with the prefix cache on; total
  tokens per second.

What is new in this release:

- **Two new models**: Hy4-Flash at 12,747 tok/s and GLM-5.3-Flash at 14,781
  tok/s with the official method, 1.52x and 1.24x vLLM on the same node.
- **MiMo-V2.6-Flash has a host-memory cache tier**, which it lacked on long
  agent conversations in 2026.12.21.
- **The official throughput of the other five language models is unchanged**
  (within ±2%).
- **Other engines were measured for this release** on the same node: with the
  official method for all seven language models, and on long agent
  conversations for four of them.

InferGround is not ahead everywhere. GLM-5.3-Flash is behind vLLM on two
mixed loads (0.86x and 0.83x). On long agent conversations each user gets
tokens more slowly than with SGLang on DeepSeek-V4.1-Flash (0.65x) and, with
the defaults, on GLM-5.3 (0.81x), although total throughput is higher.

### Official method

All values in tok/s. The change compares the two releases measured on node A
within two days, so it leaves out differences between nodes and dates. The
2026.12.21 column gives that new reading, with the figure 2026.12.21's README
published in parentheses.

| Model | 2026.12.21, measured again (published) | 2026.12.28 | Change | Attainable bound | Share of the attainable bound | Theoretical bound (reference only) |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3 | 8,838 (8,749, node B) | 8,851 | flat | not recomputed | not stated | 18,100 |
| DeepSeek-V4-Pro | 8,468 (8,531) | 8,478 | flat | 8,560-8,890 (2026.12.14's) | 95-99% | 16,700 |
| DeepSeek-V4.1-Flash | 24,567 (24,482) | 24,799 | flat | 24,460-25,750 (2026.12.7's) | not recomputed | 81,000 |
| Hy4 | 4,272 (4,281) | 4,268 | flat | neutral 5,060-5,200 | 82-84% | 15,859 |
| MiMo-V2.6-Flash | 12,010 (12,542, node B) | 12,117 | flat | not computed | not computed | not computed |
| Hy4-Flash | - | 12,747 | new model | not computed | not computed | not computed |
| GLM-5.3-Flash | - | 14,781 | new model | not computed | not computed | not computed |

- "Flat" is a change within ±2%.
- Each value is the mean of two server starts, except GLM-5.3 (three) and
  GLM-5.3-Flash (six). For DeepSeek-V4.1-Flash the second run after each start
  counts, for both releases. One more GLM-5.3 start (8,791) was replaced, because
  another job was running on the machine during its timed window.
- DeepSeek-V4.1-Flash's row is checkpoint 1017. The 1214 checkpoint, supported
  from this release, reads 26,787 tok/s (one start).

How the two bounds are estimated is on each model's performance page; why the
theoretical bound is out of reach today is in the
[benchmark notes](docs/en/benchmark-notes-v2026.12.21.md#theoretical-bound).

### Long agent conversations

testkit's `perf.agent` replays the AgentX corpus of recorded coding-agent
sessions: every request re-sends the session's whole history, prompts grow
turn by turn up to about a million tokens, and 256 sessions are in flight.
The prefix cache and a host-memory cache tier are on in every engine. Every
row was measured on node A.

Total tok/s is (prompt + output tokens) / window seconds. The prompt tokens
include those served from the prefix cache (AgentX's definition), so most of
the total is cached input. "Per user" is the median output speed that one
session sees.

| Model | Total tok/s | Output tok/s | Per user, tok/s | Other engine on the same node: total tok/s | Other engine: per user, tok/s | Ratio, total tok/s | Ratio, per user |
|---|---:|---:|---:|---|---:|---:|---:|
| GLM-5.3, defaults | 174,217 | 1,366 | 28.4 | SGLang 152,837 | 35.2 | 1.14x | 0.81x |
| GLM-5.3, tuned | 214,219 | 1,688 | 40.2 | SGLang 152,837 | 35.2 | 1.40x | 1.14x |
| DeepSeek-V4.1-Flash | 1,201,232 | 9,183 | 128.5 | SGLang 1,030,359 | 196.4 | 1.17x | **0.65x** |
| GLM-5.3-Flash | 387,947 | 3,235 | 23.0 | vLLM 379,111 | 25.1 | on a par (1.02x) | 0.92x |
| MiMo-V2.6-Flash, tuned | 257,428 (270,752 / 250,797 / 250,734) | 1,870 | 38.6 | SGLang with MTP 255,114 | 20.4 | on a par (1.01x) | 1.89x |
| DeepSeek-V4-Pro | 254,485 | 1,870 | 35.9 | not measured again | - | not stated | - |
| Hy4-Flash | 224,535 (211,719 / 232,441 / 229,445) | 1,490 | 30.6 | not measured | - | not stated | - |
| Hy4 | 65,768 | 761 | 8.8 | not measured again | - | not stated | - |

- InferGround's figures are the mean of two runs, or of three for
  MiMo-V2.6-Flash and Hy4-Flash. For these two the slowest and the fastest run
  are 8.0% and 9.8% apart, so every run is given.
- **"Tuned" is not the default configuration.** For
  [GLM-5.3](docs/en/quickstart-glm53.md#4-serve) it is four `[scheduler]` keys
  that make long uncached prompts wait longer; the median time to first token
  goes from 4.4 to 6.6 s. For
  [MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md#recommended-for-long-agent-sessions)
  it is the configuration recommended for this load, which costs 13% of the
  official throughput.
- The other rows use the release defaults with the prefix cache and the
  host-memory tier turned on. Both are off by default, except Hy4's prefix
  cache, which is on.
- **GLM-5.3 with the defaults**: 172,208 and 176,225 tok/s. In the second run
  the load generator stalled while writing its summary, after the timed window;
  the figures were computed afterwards from its request records by the same
  method, which gives the first run's figures exactly. The host was compacting
  memory during both windows, more so in the second.
- **GLM-5.3 against SGLang**: SGLang was run once for this figure and compiled
  one kernel inside the timed window. An earlier run, with 21 kernels compiled
  in its window, read 152,466.
- **DeepSeek-V4.1-Flash against SGLang**: SGLang was run once, with about
  140 GB of host cache per GPU against our 64 GiB.
- **GLM-5.3-Flash against vLLM**: the median time to first token is shorter
  (0.6 against 3.9 s), but the slowest requests wait longer (71 against 31 s at
  p99).
- **MiMo-V2.6-Flash against SGLang**: on a par on total throughput. Our
  three runs are 1.06x, 0.98x and 0.98x SGLang's; the 1.01x is their mean, a
  difference smaller than the one between our own runs. Each user gets tokens
  at 1.89x the speed and the median time to first token is shorter (1.3 against
  5.4 s), but at p90 it is 25% longer (47.5 against 38.1 s). SGLang was run
  once.
- Rows use windows of different lengths (15 to 45 minutes) and are not compared
  with each other.

**Why there is no change against 2026.12.21.** Its README gave GLM-5.3 188,174,
DeepSeek-V4-Pro 208,066, DeepSeek-V4.1-Flash 1,187,931, Hy4 64,039 and
MiMo-V2.6-Flash 53,026 total tok/s. Those runs were on node B and on
pre-release builds, GLM-5.3's window was 13 minutes instead of 30, and
MiMo-V2.6-Flash had no host-memory tier, so the difference to the table above
does not measure a gain or a loss. Three ratios to SGLang published there,
1.37x for GLM-5.3, 1.26x for DeepSeek-V4-Pro and 1.31x for
DeepSeek-V4.1-Flash, should no longer be quoted: see
[Corrections](CHANGELOG.md#corrections).

## Fellow travellers

SGLang, vLLM, TensorRT-LLM and DeepInfer are fellow travellers on the road to
the physical limit, and we have learned a lot from their implementations. To
give readers a reference on the same machine, we measured, with the official
method, the engine that was fastest for each model in our earlier
measurements, in the best configuration we found and the same parallel layout
(DP8 + EP8). For the two new models that is vLLM, the only other engine we
measured:

| Model | InferGround 2026.12.28 (tok/s) | Other engine (tok/s) | Ratio, 2026.12.21 → 2026.12.28 |
|---|---:|---|---|
| GLM-5.3 | 8,851 | TensorRT-LLM 5,927 | 1.42x → 1.49x |
| DeepSeek-V4-Pro | 8,478 | SGLang 7,191 | 1.14x → 1.18x |
| DeepSeek-V4.1-Flash | 24,799 | DeepInfer 22,120 | 1.10x → 1.12x |
| Hy4 | 4,268 | vLLM 2,622 | 1.64x → 1.63x |
| MiMo-V2.6-Flash | 12,117 | SGLang with MTP 9,191 | 1.38x → 1.32x |
| Hy4-Flash | 12,747 | vLLM 8,394 | new → 1.52x |
| GLM-5.3-Flash | 14,781 | vLLM 11,932 | new → 1.24x |

- **The ratios moved because both sides were measured again, not because
  InferGround got faster or slower.** Its own throughput is flat (the table
  above). This time both sides ran on node A within two days; the earlier
  ratios used older readings, and GLM-5.3's came from node B.
- Each other engine's figure is the mean of two server starts. TensorRT-LLM's
  runs vary more than the others', from 5,746 to 6,331.
- Hy4: InferGround runs some of the attention layers in FP8 that vLLM runs in
  BF16, the checkpoint's precision, and part of the lead may come from this.
- Engines not measured again for this release:
  [benchmark notes of 2026.12.21](docs/en/benchmark-notes-v2026.12.21.md#fellow-travellers).

With this method, InferGround is ahead of the engine measured in every row.
That does not hold for every load:

- **GLM-5.3-Flash is behind vLLM on two of five mixed loads**: 0.86x with
  sampling at temperature 0.7, and 0.83x on a mix of long documents, tool
  calls and structured output. On the other three it is on a par (0.98x to
  1.00x). We plan to improve both in the next release.
- **GLM-5.3 on the same five mixed loads** is at 1.63x to 1.93x SGLang, which
  was run once, with one configuration.
- On long agent conversations the picture is mixed: see
  [the table above](#long-agent-conversations).

The mixed-load and agent ratios published with earlier releases have been
withdrawn or corrected: see [Corrections](CHANGELOG.md#corrections). Each
performance page also lists where the other engines are better; those points
are on our to-do list.

MiniMax-H3 generates video and is measured differently: see its
[performance page](models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md).

On the scale of the physical limit, every engine on that machine, ours
included, is still far from the theoretical bound. We are all still halfway
there.

## Supported models and hardware

| Model | Feature | Hardware | Feature | Status |
|---|---|---|---|---|
| GLM-5.3 | `model-glm53` | 8x B200 | `hw-b200x8` | Active |
| DeepSeek-V4-Pro | `model-dsv4pro` | 8x B200 | `hw-b200x8` | Active |
| DeepSeek-V4.1-Flash (checkpoints 1017 and 1214) | `model-dsv41f` | 8x B200 | `hw-b200x8` | Active |
| Hy4 | `model-hy4` | 8x B200 | `hw-b200x8` | Active |
| MiniMax-H3 (video) | none: `./build.sh --model mxh3` | 8x B200 | none: `--hw b200x8` | Active |
| MiMo-V2.6-Flash | `model-mimo26f` | 8x B200 | `hw-b200x8` | Active |
| Hy4-Flash | `model-hy4f` | 8x B200 | `hw-b200x8` | Active |
| GLM-5.3-Flash | `model-glm53f` | 8x B200 | `hw-b200x8` | Active |

The status of each model and the release that last changed it: [MODELS.md](MODELS.md).

## Performance

Each model's performance page gives its output throughput on 8x B200 (512 requests of 8K input and
1K output tokens, 256 concurrent requests), its latency at low concurrency and under mixed workloads,
its accuracy against a reference engine on the same weights, how it compares with other engines
measured on the same machine in the same layout (DP8 + EP8), its distance to the hardware limit and the
planned work, with the commands to reproduce every number:

| Model | 2026.12.28 | Previous release |
|---|---|---|
| GLM-5.3 | [PERFORMANCE-v2026.12.28.md](models/glm53/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/glm53/b200x8/PERFORMANCE-v2026.12.21.md) |
| DeepSeek-V4-Pro | [PERFORMANCE-v2026.12.28.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/dsv4/b200x8/PERFORMANCE-v2026.12.21.md) |
| DeepSeek-V4.1-Flash | [PERFORMANCE-v2026.12.28.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/dsv41f/b200x8/PERFORMANCE-v2026.12.21.md) |
| Hy4 | [PERFORMANCE-v2026.12.28.md](models/hy4/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/hy4/b200x8/PERFORMANCE-v2026.12.21.md) |
| MiMo-V2.6-Flash | [PERFORMANCE-v2026.12.28.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.28.md) | [PERFORMANCE-v2026.12.21.md](models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md) |
| Hy4-Flash | [PERFORMANCE-v2026.12.28.md](models/hy4f/b200x8/PERFORMANCE-v2026.12.28.md) | new in 2026.12.28 |
| GLM-5.3-Flash | [PERFORMANCE-v2026.12.28.md](models/glm53f/b200x8/PERFORMANCE-v2026.12.28.md); after the fixes: [PERFORMANCE-v2026.12.29.md](models/glm53f/b200x8/PERFORMANCE-v2026.12.29.md) | new in 2026.12.28 |

A page is frozen once its release is out; each model's `PERFORMANCE.md` lists all of them. The pages
also give each model's latest 6-hour soak test, most of them on earlier builds. On this release's
build only DeepSeek-V4-Pro was run: none of its 20,100 requests failed, and throughput after the
load was 0.992 of that before. Used memory on one GPU grew by 1,586 MiB, over the test's limit of
768, so the test is marked as failed. Almost all of it came in the first hour, and no GPU gained more
than 156 MiB after that. We accept it for this release as bounded growth, though 6 hours do not show
where the bound is.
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
[MiMo-V2.6-Flash](docs/en/quickstart-mimo26f.md) ·
[Hy4-Flash](docs/en/quickstart-hy4f.md) ·
[GLM-5.3-Flash](docs/en/quickstart-glm53f.md).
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
  data-parallel ranks. All three are off by default (only Hy4's GPU prefix
  cache is on), and one option turns each on; they suit a shared system prompt,
  multi-turn chat and agents.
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

| | GPUs and layout | Concurrency measured on this release | Context limit by default (tokens) | Input | Speculative decoding |
|---|---|---|---:|---|---|
| GLM-5.3 | 8x B200, DP8 + EP8 | 256 | 1,048,576 | text | on (MTP) |
| DeepSeek-V4-Pro | 8x B200, DP8 + EP8 | 256 | 1,048,576 | text | on (MTP) |
| DeepSeek-V4.1-Flash | 8x B200, DP8 + EP8 | 256 | 1,048,576 | text and images | on (DSpark) |
| Hy4 | 8x B200, DP8 + EP8 | 256 | 900,086 | text and images | on (DFly2) |
| MiMo-V2.6-Flash | 8x B200, DP8 + EP8 | 256 | 1,048,576 | text | on (MTP) |
| Hy4-Flash | 8x B200, DP8 + EP8 | 1, 16, 64 and 256 | 1,048,566 | text and images | on (DFly2) |
| GLM-5.3-Flash | 8x B200, DP8 + EP8 | 1, 16, 64 and 256 | 1,048,576 | text and images | on (MTP) |

For every model, up to 32 requests run per GPU, 256 per node, and more wait in
the queue. The prefix cache is off by default, except for Hy4, where it is on.
Hy4's context limit changes
with some options: see its [quick start](docs/en/quickstart-hy4.md).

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
- DeepSeek-V4-Pro is at 95-99% of its attainable bound, and
  DeepSeek-V4.1-Flash was at 93-98% of its bound in 2026.12.7. No more
  official-method work is scheduled for either.
- GLM-5.3 measures above the bound worked out without Mega MoE; the bound has
  not been recomputed yet.
- Hy4's defaults are at 82-84% of the neutral scenario. We had planned to turn
  Mega MoE and the fused iHC kernels on by default in this release. They stay
  off: a new option that serves the attention inputs in BF16
  (`bf16_attention_inputs`) makes the three together 18% faster than the
  defaults, but one accuracy check (GSM8K in the completion format) is still
  outside its limit against vLLM, and the context limit is shorter.
- MiMo-V2.6-Flash, Hy4-Flash and GLM-5.3-Flash: the attainable bound is worked
  out first, then the same rule applies.

The lists under "Next optimizations" on each model's performance page stay,
for reference.

**The focus is on long agent conversations and mixed loads**, which count as
much as the official method:
- GLM-5.3-Flash: catch up with vLLM on the two mixed loads where it is behind,
  planned for the next release, and shorten the longest waits for a first
  token on long agent conversations.
- DeepSeek-V4.1-Flash: total throughput is ahead of SGLang's on long agent
  conversations, but each user gets tokens at 0.65x the speed.
- MiMo-V2.6-Flash: the host-memory tier planned in 2026.12.21 is in this
  release. With it, long agent conversations are on a par with SGLang on total
  throughput (1.01x, SGLang run once), and each user gets tokens at 1.89x the
  speed; the time to first token at p90 is still 25% longer than SGLang's.
- GLM-5.3 and DeepSeek-V4-Pro: with the prefix cache on, some requests can wait
  without end under sustained extreme overload (a known limitation, see the
  [changelog](CHANGELOG.md)).
- DeepSeek-V4-Pro, Hy4 and Hy4-Flash: measure another engine on this load
  under our comparison rules, then judge the gap.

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
- [Load balancing across servers](docs/en/load-balancing.md)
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

The Hy4 and Hy4-Flash weights are licensed by Tencent under the Tencent Hy
License 1.0. It is derived from the Apache License 2.0 but adds commercial
terms (section 10, large-scale model-as-a-service use), so it is not the
Apache License. You download the weights yourself from Hugging Face
(`tencent/Hy4`, `tencent/Hy4-FP8`; Hy4-Flash: `tencent/Hy4-flash-FP8`), or
for Hy4 also from ModelScope (`Tencent-Hunyuan/Hy4`) or GitCode, and your
use of them is governed by Tencent's license. InferGround does not
distribute the weights.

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

The GLM-5.3-Flash weights are published by Z.ai under the MIT License. You
download them yourself from Hugging Face (`zai-org/GLM-5.3-Flash`), and
InferGround does not distribute them.
