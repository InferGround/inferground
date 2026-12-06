# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Each release
is named after its release day, `YEAR.MONTH.DAY` without leading zeros, and
tagged `v` plus that name.

## [2026.12.7] - 2026-12-07

First public release. Throughput of the release build: see the Performance section of
[README.md](README.md#performance).

### Added

- Compile-time selection of model (`model-glm53`, `model-dsv4pro`,
  `model-dsv41f`, `model-hy4`) and hardware (`hw-b200x8`); a single
  `inferground` binary with `serve`, `prepare` and `info` subcommands.
- Tencent Hy4 on 8x B200. Its weights are under the Tencent Hy License 1.0
  (derived from Apache-2.0, with commercial terms in section 10); users
  download them from Tencent's publications, and InferGround does not
  distribute them. DFly2 speculative decoding is on by default
  (`--disable-speculative-decoding` turns it off); the longest request is
  917,110 tokens (prompt plus output), with speculative decoding on or off.
- OpenAI-compatible and Anthropic-compatible HTTP API with streaming,
  sampling, penalties, logprobs, stop conditions, tool calling, reasoning
  content and structured output.
- Cross-request KV cache with GPU prefix cache, host-memory and disk
  tiers, on all four models. All three are off by default, and one option
  turns each on. They suit workloads that repeat a prefix: a shared system
  prompt, multi-turn chat, agents. [docs/en/cache.md](docs/en/cache.md) and
  each model's quickstart name the options and what turning them on costs. SGLang and vLLM turn the prefix cache on
  by default; InferGround does not, because at high concurrency in a data
  center GPU memory is tight and the hit rate is low, and our implementation
  still has an overhead. `--kv-host-cache-size` turns the host-memory tier on
  with a size (for example `--kv-host-cache-size 64G`) or `auto`, which takes
  half of the host memory left after the model's own use and 64 GiB, at most
  512 GiB, and stays off below 8 GiB; pinning that memory adds about 1 to 3
  minutes to startup at 512 GiB (measured: 107-112 s on Hy4, 48-193 s on
  GLM-5.3), less for a smaller size. `--kv-disk-cache-dir` (an absolute
  path) turns the disk tier on, with `--kv-disk-cache-size` as its limit.
  `--print-config` and `/get_server_info` show the tiers in effect under
  `cache_tiers`.
- Automatic preparation of runtime artifacts from the official weights.
- Test system (`testkit/`) for API, correctness, accuracy, stability and
  performance, parameterized by model and hardware profiles.
- Dockerfile and CPU-only CI gates.

### Requirements

- DeepSeek-V4.1-Flash needs about 560 GiB of host memory per 8x B200 host
  on every context tier, the 1M default included: its Engram tables are in
  host memory by default. With `[scheduler] engram_gpu_storage = true` and
  `--max-model-len` up to 32768 it needs about 377 GiB. Add what the
  operating system and other processes use, plus 10% headroom.
  Measured for the whole server at full-length load; see
  [docs/en/quickstart-dsv41f.md](docs/en/quickstart-dsv41f.md).

### Known limitations

- DeepSeek-V4-Pro: the context is 1048576 tokens (prompt plus output) by
  default, as on the other models. For requests past 9472 tokens each GPU
  sets aside a long-context KV region (about 5.4 GiB at 1048576) and keeps
  8 GiB of device memory in reserve instead of 16 GiB, even when only short
  requests come. A smaller `--max-model-len` shrinks the region, and 9472 or
  less sets aside none and refuses longer requests with 400. A request is
  admitted on its prompt, and its long-context KV grows as it generates.
  When a GPU's region runs short, the server pauses the request that is
  cheapest to redo and resumes it later by prefilling its prompt and output
  again; no request fails for it. See
  [docs/en/quickstart-dsv4pro.md](docs/en/quickstart-dsv4pro.md#long-context).
- Hy4: the context is at most 917,110 tokens (prompt plus output), with
  speculative decoding on or off; longer requests are refused. See
  [docs/en/quickstart-hy4.md](docs/en/quickstart-hy4.md).
- Hy4: image input is limited to one image per prompt; more are refused with
  400 ("At most 1 image(s) may be provided in one prompt."). Images are taken
  only as data URLs, in PNG, JPEG or WebP. The vision encoder runs in BF16; the language
  model's BF16 linear layers are converted to FP8 at load time. See
  [docs/en/quickstart-hy4.md](docs/en/quickstart-hy4.md).
- DeepSeek-V4.1-Flash: requests with images use the prefix cache only for
  their text before the first image; the same image in two prompts is not
  matched yet.
