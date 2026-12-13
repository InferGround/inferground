# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Each release
is named after its release day, `YEAR.MONTH.DAY` without leading zeros, and
tagged `v` plus that name.

## [2026.12.14] - 2026-12-14

### Added

- MiniMax-H3 on 8x B200 (`./build.sh --model mxh3 --hw b200x8`), the first
  video model: text to video (`t2va`), key frames to video (`fl2va`) and
  references to video (`ref2va`), all with audio, from one server. The HTTP
  API follows SGLang 0.5.23's `/v1/videos` server; jobs run one at a time on
  all eight GPUs. A `ref2va` request takes at most 12 reference files, of
  which at most 9 images, 3 videos and 3 audio clips (the model card's
  limits); a request over any of them gets 400 before it is queued, where
  SGLang 0.5.23 accepts it. The weights are under the MiniMax H3 Community License
  Agreement, which does not cover the European Union, the United Kingdom,
  the Republic of Korea or the United States of America and adds commercial
  terms and use restrictions; users download them from MiniMax, and
  InferGround does not distribute them. See the
  [quick start](docs/en/quickstart-mxh3.md), the
  [API](docs/en/api-mxh3.md) and the
  [performance page](models/mxh3/b200x8/PERFORMANCE.md).
- DeepSeek-V4-Pro: a long prefix cache, on by default where it applies. With
  the prefix cache on (`[scheduler] prefix_cache = true`, off by default) and a
  long-context region (`--max-model-len` past 9472), the prefix cache keeps a
  long request's whole context instead of its first 9472 positions, so the
  next turn of a long conversation starts from where the last one ended
  instead of prefilling it again. It works with the host tier
  (`--kv-host-cache-size`), which backs up and loads back those pages too. At
  the default `--max-model-len` it takes about 6.7 GiB more device memory per
  GPU. `[scheduler] long_prefix_cache = false` turns it off. See the
  [quick start](docs/en/quickstart-dsv4pro.md#known-limitations).

### Fixed

- DeepSeek-V4-Pro: two cases that stopped the server, both present in
  2026.12.7. One was cancelling a request (a client disconnect or timeout
  included) after the server had admitted it and before its first prefill
  chunk ran. The other came up when a GPU's long-context KV region ran short
  and the server paused a request whose prefill had not started or had not
  finished.
- DeepSeek-V4-Pro with the prefix cache on (it is off by default): prompts
  around 9,472 tokens, and long requests that finished or were cancelled,
  could stop the server. 2026.12.7 has this fault too.
- DeepSeek-V4-Pro: once 512 requests were live, the server answered 503 to
  new ones. It held at most 64 requests per GPU, running and waiting
  together, and ignored `--max-queued-requests`. Requests it cannot run yet
  now wait, oldest first, as in SGLang; only requests past the 256 running
  plus `--max-queued-requests` (512 by default) get 503. 2026.12.7 has this
  fault too.
- DeepSeek-V4-Pro: under a long load where many requests wait for their
  prefill, the server process's memory grew for hours. Each request built
  its draft lookup index over its whole prompt when it arrived, and the
  memory allocator kept those pages after the request ended. The index is
  now built when the request produces its first token; outputs are
  unchanged. 2026.12.7 has this fault too.
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: an answer that ends
  at a stop string has a logprob entry for every token it counts, the ones
  that complete the stop string included, as in SGLang; their entries were
  missing. Tokens that speculative decoding produced past the stop string in
  the same step are no longer counted in `usage.completion_tokens`. 2026.12.7
  has both faults.
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: a request with
  `ignore_eos` and structured output or a constrained tool call ends with
  `stop` when its grammar ends, as in SGLang. It went on producing
  end-of-sequence tokens up to the token limit and ended with `length`,
  in 2026.12.7 too. While it reasons, `ignore_eos` now keeps it from
  producing an end-of-sequence token at all.

### Changed

- New page [docs/en/metrics.md](docs/en/metrics.md): the health checks and every Prometheus
  metric of the four language models, with their SGLang counterparts, example probes and queries.
- How pull requests are accepted is now written down in the README and in
  CONTRIBUTING.md: this repository does not merge them directly. An accepted
  change goes into the maintainers' private repository, runs the full release
  tests on 8x B200 and is published with the next release that passes them,
  with its author credited as a co-author of the release commit. Both files
  also list the testkit runs to do before opening a pull request.
- Hy4: InferGround serves the attention input projections that the checkpoint
  ships in BF16 (q_a, kv_a and q_b on every layer, and every linear of layer
  0) in FP8, cast when it loads the weights, as 2026.12.7 did; vLLM and SGLang
  serve q_a, kv_a and q_b in BF16. Part of the throughput lead over them may
  come from this. The cost of serving them in BF16 will be measured for the
  next release. See the
  [performance page](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#34-comparison).
- DeepSeek-V4-Pro: when a wave of whole 8192-token prompts arrives at once,
  the server now decodes 4 passes after every 8 prefill passes of the wave
  instead of prefilling the whole wave first (`[scheduler]
  full_wave_decode_every = 8`, `full_wave_decode_passes = 4`, the new
  defaults). The wave's first requests reach their first token much sooner,
  for a little less output throughput. Measured on 8x B200 with the official
  throughput test, the mean of two server starts with this release's build:
  median time to first token 3.46 s instead of 7.96 s, median time per output
  token 26.3 ms instead of 21.7 ms, output throughput 8,506 instead of 8,595
  tokens/s (-1.0%). The previous behavior's figures come from one earlier run
  on the same machine, not from the same session as the new ones.
  `full_wave_decode_every = 0` in the `--config` file brings back the previous
  behavior; a configuration with `no_mixed_steps = false` runs as before. See
  the
  [quick start](docs/en/quickstart-dsv4pro.md#known-limitations).
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: the
  end-of-sequence token or the `stop_token_ids` entry that ends an answer now
  counts as output, as in SGLang and vLLM. `usage.completion_tokens`
  (`usage.output_tokens` on `/v1/messages`) is one higher for such an answer,
  a request for logprobs gets one more entry, the last, for that token, and
  the generated-token metrics include it. The text is unchanged: it never
  shows the token. Answers that end at a stop string or at the token limit
  are counted as before.
- Device code moved out of the shared crates. The device sampling kernels
  and the host/device KV transfer kernels (`crates/inferground-sampling-cuda`
  and `crates/inferground-kvio-cuda`) are now copied into the hardware layer
  of each model that uses them, for example
  `models/glm53/b200x8/glm53-sampling-cuda`; `crates/` holds no CUDA source,
  nvcc call or architecture default, and the new `devicefree` CPU gate keeps
  it that way. Behavior is unchanged: the same compiler flags, kernel
  instances and pinned header assets, and the same device code in every
  official binary. DeepSeek-V4-Pro's kernel stamp changes, because a comment
  in its `kernels.toml` names the new location.
- Hy4: two kernel paths are on by default: sparse MLA decode in one launch
  per layer on a static tile scheduler (`[scheduler] static_sparse_decode`)
  and one activation quantization shared by the attention gate and the QKV-A
  projection (`[scheduler] share_qkv_gate_quant`); both keep greedy outputs
  bitwise identical. hpc-ops' fused iHC kernels are new and off by default
  (`[scheduler] ihc_hpc = true` turns them on). The three together: official
  throughput +7.25% on 8x B200 (3,660.5 to 3,925.8 tok/s), C16 +1.2% and
  C64 +3.1%, C1 unchanged. The iHC kernels sum in another order, so with them
  on outputs differ from 2026.12.7 at rounding level, with batch invariance
  and lossless speculation kept. Accuracy with them on and Mega MoE off
  stayed within noise of SGLang's on GSM8K (chat), GPQA Diamond, MMLU-Pro
  (1,400-item subset) and LongBench v2; with Mega MoE on as well, GSM8K in
  the completion format does not (see the bullet on both being off by
  default, below). Setting a key to `false` turns its path off. `ihc_hpc`
  needs the `ihc` kernel group, which `./build.sh` fetches as a release
  asset; without it a server with `ihc_hpc` on refuses to start. See
  [changes since 2026.12.7](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#25-changes-since-2026127)
  in Hy4's performance page for 2026.12.14.
- GLM-5.3: the eight GPUs start their prompts in the same prefill steps
  (`[scheduler] aligned_prefill`), now on by default with the default
  `policy = "prefill_first"`; `aligned_prefill = false` turns it off, and it
  is off under `policy = "compatible"`. Official throughput +0.8% on 8x B200;
  greedy outputs are bitwise identical. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- GLM-5.3: the MoE clears its overflow flags with a one-word kernel on idle
  SMs instead of a memset node (`sm_status_reset` in the `moe` kernel asset,
  now `glm53-moe-ffa1952f8f0d`). Full-batch verify steps are 1.1 ms faster
  and official throughput +0.5% on 8x B200; greedy outputs are bitwise
  identical. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- GLM-5.3: each sparse-attention indexer chunk scores only its own range of
  keys, so at 256 concurrent requests a prompt's rows run in chunks of 1,024
  instead of about 570: fewer indexer launches per prefill step, with
  outputs unchanged.
- GLM-5.3: the MoE layers run DeepGEMM's Mega MoE kernel (expert-parallel
  exchange, both expert GEMMs and SwiGLU in one kernel) on verify steps and on
  prefill and mixed steps, on by default (deepgemm kernel group
  `glm53-deepgemm-7b75ce2b40d8`). On 8x B200, verify steps alone gave +5.8%
  official throughput and the prefill and mixed steps a further +9.55%
  (alternated runs). Greedy outputs are not bitwise those of 2026.12.7; the
  release's correctness and accuracy checks pass. It takes 5.48 GiB more
  memory per GPU (the KV cache keeps its size) and about 6.6 s more start-up.
  `GLM53_MEGA_MOE_EXTEND=0` keeps prefill and mixed steps on the release
  kernels, `GLM53_MEGA_MOE_VERIFY=0` turns both off. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- DeepSeek-V4.1-Flash: a verify step with constrained rows launches its
  forward before it waits for the grammar masks, which it applies before
  sampling, so the wait overlaps the GPUs (`DS41F_GRAMMAR_OVERLAP`, on by
  default; `0` waits first as before). Mixed-load soak +10.6% and the
  schema10 mix +11.2% on 8x B200; the official run has no constrained
  requests and is unchanged. Greedy outputs are bitwise identical.
- DeepSeek-V4.1-Flash: three host-side changes shorten the gaps in the
  full-width decode step: verify contexts written in place, one upload for
  the draft step's inputs, and the draft read deferred
  (`DS41F_HOSTGAP_VERIFY_IDS_IN_PLACE`, `DS41F_HOSTGAP_DRAFT_ONE_UPLOAD`,
  `DS41F_HOSTGAP_DEFER_DRAFT_READ`, each on by default, `0` turns it off).
  Official throughput +2.2% on 8x B200; greedy outputs are bitwise
  identical.
- DeepSeek-V4.1-Flash: on the default launch (1M context, prefix cache off,
  image input on, allocation pool 40960 MiB) the pool keeps up to 20,480 MiB
  of large prefill blocks beyond its size instead of returning them to the
  driver, which removes a stall at the end of long prefills. Other launches
  are unchanged, and `DS41F_ALLOC_POOL_KEEP_HOT_MB=0` turns it off. Official
  throughput +5.0% on 8x B200, greedy outputs bitwise identical, and a
  4-hour soak kept at least 31 GiB free on every GPU. These three were
  measured one on top of another, so the percentages do not add up.
- DeepSeek-V4.1-Flash: with the prefix cache on (`prefix_cache_mb > 0`; it
  is off by default) the router follows prompt prefixes by default
  (`router_cache_threshold` 0.5, was 1.0). Each GPU caches only the prefixes
  it served, so without affinity a repeated prompt hit about one time in
  eight: 64 prompts sent twice hit on 7 of the 64 repeats at 1.0 and on all
  64 at 0.5. A load where every request shares one prefix hits less at 0.5;
  `router_cache_threshold = 1.0` in `--config` keeps the previous routing.
  With the cache off nothing changes. See
  [Request routing](docs/en/quickstart-dsv41f.md#request-routing).
- DeepSeek-V4.1-Flash: every Mega mHC call uses 40 splits of its hidden
  reduction by default (`DS41F_MEGA_MHC_FIXED_SPLITS`, default `40`; `off`
  keeps DeepGEMM's per-call choice). DeepGEMM picks the count from the row
  count of the call (40 up to 192 rows, then 27, 20 and 16), so a prompt that
  shared a large prefill step, such as many copies of one prompt routed to
  one GPU by prefix affinity, could get a different first-token
  distribution than when served alone. Decode and prefill steps of up to 192
  rows keep the count they had; larger prefill steps cost more per call
  (+13% at 2048 rows, +21% at 8192 rows). The official throughput test is
  unchanged within its run-to-run spread (24,785 against 24,760 output
  tokens/s on 8x B200). See
  [Packed prefill steps](docs/en/quickstart-dsv41f.md#packed-prefill-steps).
- DeepSeek-V4-Pro: four scheduler changes that leave results unchanged are
  on by default, `[scheduler] sampling_fanout`, `varlen_layer_no_sync`,
  `prebuild_slots` and `bonus_from_graph` (each `true`; setting one to
  `false` turns it off alone). Measured on 8x B200, four runs each way: the
  first three, measured together with a prefill delay change that stays
  off, +1.8% output tokens/s on the official throughput test and +4.6% on
  the mixed-load soak; `bonus_from_graph` on top of them a further +0.8% on
  the soak, official throughput unchanged.
- Hy4: pooled prefill is on by default (`[scheduler] pooled_prefill`): the
  GPUs compute slices of each other's prompts in one step, so a step that
  carries prompts loads all eight GPUs evenly. Official throughput +13.5% on
  8x B200 (3,942.8 to 4,475.1 tok/s, four runs each way, measured with the
  fused iHC kernels on); greedy outputs are
  bitwise identical to pooled prefill off. Each GPU's KV pool lends slots to
  the other GPUs' slices, so the default context limit drops from 917,110 to
  900,086 tokens (prompt plus output; 805,366 with Mega MoE on, below); with
  `pooled_prefill = false` or with speculative decoding off it stays 917,110. See
  [changes since 2026.12.7](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#25-changes-since-2026127)
  in Hy4's performance page for 2026.12.14.
- Hy4: Mega MoE is new and off by default (`[scheduler] mega_moe = true`
  turns it on): DeepGEMM's fused
  MoE kernel runs each routed layer's dispatch, both expert GEMMs, the
  SwiGLU and the combine in one launch. Official throughput +16.3% on 8x B200
  (4,485.7 to 5,218.1 tok/s, four runs each way, pooled prefill on in both).
  Outputs are not bitwise identical to `mega_moe = false` (activations are
  quantized to FP8 per 32 columns); speculation stays lossless and batch
  invariance holds. Its buffer and weight scales take 94,720 tokens of each
  GPU's KV pool, so with it on the context limit is 805,366 tokens (822,390
  with `pooled_prefill = false`); the default stays 900,086 (917,110 with
  `pooled_prefill = false` or with speculative decoding off).
- Hy4: Mega MoE and the fused iHC kernels are off by default. With them on,
  first-token sampling distributions differ from SGLang's more than in
  2026.12.7 on two of the four prompts of testkit's sampling reference
  check, and GSM8K in the completion format scores 0.516 against SGLang's
  0.569 (0.566 with them off; the chat format is not affected). With them
  off, sampling is identical to 2026.12.7's. With the defaults, testkit's
  sampling reference check still fails, as it does for 2026.12.7: on two of
  the four prompts the first-token distribution differs from SGLang's by up
  to 0.018 more than vLLM's and SGLang's distributions differ from each
  other (KL 0.037, 0.030, 0.012, 0.034). Turning both on
  (`[scheduler] mega_moe = true`, `ihc_hpc = true`) raises official
  throughput from 4,284.6 to 5,212.5 tok/s (+21.7%) and lowers the context
  limit from 900,086 to 805,366 tokens.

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
