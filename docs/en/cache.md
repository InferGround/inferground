# Cross-request KV cache

InferGround can keep the KV cache of earlier prompts and reuse it when a later
request starts with the same tokens: the matched part of the prompt is not
prefilled again. This page covers what GLM-5.3,
DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, Hy4, Hy4-Flash and GLM-5.3-Flash have in common: the
tiers, the options that turn them on, routing, the API and what turning the
cache on has cost in our measurements. Each model's quickstart has the details
of its own implementation.

**Every tier is off by default, except Hy4's GPU prefix cache.** Hy4 turns
its GPU prefix cache on by default (its host and disk tiers stay off; see
[its quickstart](quickstart-hy4.md#prefix-cache-and-host-memory-tier)), as
SGLang and vLLM keep theirs. The other models do not, because at high
concurrency GPU memory is tight, the hit rate of chat and batch traffic is low,
and turning the cache on has a cost (see [What it costs](#what-it-costs)).
Turn it on for workloads that repeat long prefixes: a long system prompt or
tool list shared by many requests, multi-turn chat that resends the
conversation, agents that resend their history, several questions about one
document.

## The three tiers

| Tier | What it holds | Where | Turned on by |
|---|---|---|---|
| GPU prefix cache | KV pages of earlier prompts, indexed by a radix tree over the prompt tokens | GPU memory of each of the 8 GPUs | A `[scheduler]` key in the `--config` file (table below) |
| Host-memory tier | Pages the GPU cache evicts, so they can be copied back on a later hit | Pinned host memory, split evenly over the 8 GPUs | `--kv-host-cache-size <size>` or `auto`, with the GPU prefix cache on |
| Disk tier | Pages behind the host tier, as files | One directory shared by the 8 GPUs | `--kv-disk-cache-dir` and `--kv-disk-cache-size`, with the host tier on |

Each tier needs the one above it. The host tier is used only with the GPU
prefix cache on, and the disk tier only with the host tier on; without them it
stays off and `serve --print-config` says why.

Each GPU has its own GPU prefix cache and its own share of the host tier: a
prefix cached on one GPU does not help a request placed on another (see
[Routing](#routing)). The disk tier is shared, so a prefix any GPU wrote can be
found by all of them, also after a restart. After a restart the GPU and host
tiers start empty.

## Turning the tiers on

| Model | GPU prefix cache | Host-memory tier `auto`: host memory set aside first | Notes |
|---|---|---|---|
| GLM-5.3 | `prefix_cache = true` | 128 GiB (64 GiB for the server, 64 GiB more) | Uses free pages of the KV pool; no size of its own |
| DeepSeek-V4-Pro | `prefix_cache = true` | 96 GiB (32 GiB for the server, 64 GiB more) | Turns late binding off and changes how prompts are cut into prefill steps; see [its quickstart](quickstart-dsv4pro.md#known-limitations) |
| DeepSeek-V4.1-Flash | `prefix_cache_mb = N` (GPU memory per GPU in MiB, at most 16384) | 688 GiB (624 GiB for the server, 64 GiB more) | Reserved at start, so it leaves less memory for running requests; also caches a finished request's output |
| Hy4 | on by default (`prefix_cache = false` turns it off) | 128 GiB (64 GiB for the server, 64 GiB more) | Uses free pages of the KV pool; no size of its own. A host tier size you give (`1536G` for long conversations) shrinks at startup to the host memory left after the same 128 GiB |
| Hy4-Flash | `prefix_cache = true` | 240 GiB (176 GiB for the server, 64 GiB more) | Uses free pages of the KV pool; no size of its own |
| GLM-5.3-Flash | `prefix_cache = true` | 176 GiB (112 GiB for the server, 64 GiB more) | Makes each GPU's KV pool larger; also keeps snapshots of the linear-attention state, and a request can continue only from a position that has one. The snapshots also count toward the host and disk sizes; see [its quickstart](quickstart-glm53f.md#prefix-cache-host-memory-and-disk-tiers) |

For example, the GPU prefix cache and an automatic host tier on DeepSeek-V4-Pro,
in a file passed with `--config`:

```toml
kv-host-cache-size = "auto"

[scheduler]
prefix_cache = true
```

and a disk tier behind them:

```bash
inferground serve --model-path /path/to/weights --config cache.toml \
  --kv-disk-cache-dir /nvme/inferground-kv --kv-disk-cache-size 256G
```

**Host-memory tier size.** `--kv-host-cache-size` is the total for the server,
split evenly over the 8 GPUs and pinned at startup. It takes a size (`64G`;
`K`, `M`, `G` and `T` are binary multiples) or `auto`. `0`, the default, keeps
the tier off. `auto` reads the host memory available at startup (the smaller of
`MemAvailable` and the cgroup's remaining limit), sets aside the model's amount
from the table, and takes half of the rest, at most 512 GiB; below 8 GiB the
tier stays off. Pinning makes startup longer, up to a few minutes at 512 GiB;
each model's quickstart gives its measured time, and each GPU logs one
`HOST_TIER` line with its share and the time pinning took (`pin_ms`). A GPU
that cannot pin its share retries with half, then a quarter of it, and then
serves without the host tier; the server does not stop.

**Disk tier.** `--kv-disk-cache-dir` must be an absolute path, and it needs a
non-zero `--kv-disk-cache-size`; giving only one of the two, or a relative
path, stops `serve` with an error. Use a local NVMe filesystem and a directory
used by nothing else. The size is not a hard limit: the GPUs' workers write at
the same time, so the files can take more than it for a short time, and may stay
slightly above it after writing stops. Leave room for that on the filesystem.
How the size limit is kept, what happens to an unusable
directory and whether a directory may be shared between different weights
differ by model: see its quickstart. After upgrading InferGround, or changing
the model or its KV format, clear the directory before starting the server:
pages of another storage format are never read, do not count toward
`--kv-disk-cache-size` and are not evicted. `serve` prints a `WARNING` line with
their number and size when it finds any; it does not delete them.

The three options are also accepted as environment variables
(`INFERGROUND_KV_HOST_CACHE_SIZE`, `INFERGROUND_KV_DISK_CACHE_DIR`,
`INFERGROUND_KV_DISK_CACHE_SIZE`) and as top-level keys of the `--config` file
(`kv-host-cache-size`, `kv-disk-cache-dir`, `kv-disk-cache-size`).

**Checking what a launch builds.** `inferground serve ... --print-config`
prints the resolved configuration and exits; `/get_server_info` returns the
same from a running server. `cache_tiers` lists the tiers the launch builds,
and for each tier that is off, why. `kv_host_cache_bytes` is the host-tier size
and `kv_host_cache_source` where it came from: `auto`, `user` (a size you gave,
`0` included), or `off(default)`.

## Routing

The front end places each request on one GPU. With prefix affinity on, a
request whose prompt matches more than `router_cache_threshold` of what a GPU
recently served goes to that GPU, unless the GPUs' loads differ too much; with
the threshold at `1.0` there is no affinity and a request goes to the GPU with
the fewest requests in flight.

| Model | `router_cache_threshold` default |
|---|---|
| GLM-5.3, Hy4, Hy4-Flash | `0.3`, prefix cache on or off |
| DeepSeek-V4-Pro, GLM-5.3-Flash | `1.0` with the prefix cache off, `0.3` with it on |
| DeepSeek-V4.1-Flash | `1.0` with the prefix cache off, `0.5` with it on (why: [its quickstart](quickstart-dsv41f.md#request-routing)) |

A value in the `[scheduler]` table of the `--config` file replaces the default.
`--print-config` shows the value in effect as `router.cache_threshold` and
where it came from as `router.cache_threshold_source` (`default`, `derived`
from the prefix cache setting, or `user`).

## API

- **Cached tokens.** Responses report the prompt tokens taken from the cache
  instead of prefilled: `usage.prompt_tokens_details.cached_tokens` on the
  OpenAI API, `usage.cache_read_input_tokens` on the Anthropic API. It is 0 on
  a miss and with the cache off. The Prometheus counter
  `prompt_tokens_cached_total` sums it over requests; each model also counts
  its tiers' traffic per GPU (`<model>_prefix_*_total`, listed in its
  quickstart).
- **`cache_salt`.** A string field of the request body (OpenAI chat and
  completions, Anthropic messages). Requests share cached prefixes only with
  requests that carry the same salt; no salt and an empty salt are the same.
  A salt may have at most 4,096 bytes; a longer one gets 400. The salt also
  enters the router's key. Use it to keep tenants from reusing each other's
  cache.
- **`/flush_cache`.** `POST /flush_cache?tier=device|host|storage|all&timeout=S`
  (`tier` defaults to `all`, `timeout` to 0 seconds) drops cached prefixes and
  answers `{"flushed": "<tier>"}`. A flush runs only while no request is in
  flight; until then the server retries for up to `timeout` seconds and then
  answers 400 with a `busy` message. `device` empties the GPU prefix cache,
  `host` the host tier, `all` both. With the prefix cache off, `device` and
  `all` succeed and clear nothing; `host` without a host tier is refused (the
  models' quickstarts give the exact answers). `storage` always answers 400: to clear the disk tier, stop the server and
  delete the files in its directory.

## What it costs

Measured on 8x B200, the cache on against the defaults. *Official* is the
official throughput test (8,192-token prompts that share no prefixes, at
concurrency 256: the cache can only cost there). *Mixed load* is the test kit's
`perf.mix`, whose phases send the same set of requests in a loop, so prompts
repeat; its greedy phase sends short chat prompts, its soak phase long
documents, tools and structured output.

Output throughput:

| Model | Official: prefix cache on, against off | Official: host tier on, against the prefix cache alone | Mixed load: prefix cache on, against off |
|---|---|---|---|
| GLM-5.3 | -0.3% | -1.9% (512 GiB) | greedy +0.9%, soak +14.6% (both at concurrency 256) |
| DeepSeek-V4-Pro | about the same, measured with the host tier (`auto`) on as well | (included in the column before) | greedy -13%, soak -16% (concurrency 256; most of it from turning late binding off and the prefill cuts, see [its quickstart](quickstart-dsv4pro.md#known-limitations)) |
| DeepSeek-V4.1-Flash | -2.6% (`prefix_cache_mb = 1024`) | -6.0% against the prefix cache off (512 GiB), measured in another window than the column before | lower, with a less even time to first token |
| Hy4 | not measured | -4.4% (512 GiB), -7.6% (1,536 GiB) | greedy +4.2% (concurrency 256), soak +32.9% (concurrency 384) |
| Hy4-Flash | not measured | not measured | not measured |
| GLM-5.3-Flash | not measured | not measured | not measured |

Each model's quickstart and performance page give the runs behind these
numbers, their conditions (number of runs, hit rates where they were recorded)
and the time-to-first-token effects. The mixed-load gains of GLM-5.3 and Hy4
are most likely prefix hits on the repeated requests, but their hit counters
were not recorded in those runs. The gain on a real workload depends on how
much of each prompt repeats; none of these runs measures a production
workload.

## Prompt tokenize cache

Separate from the KV cache above, the front end can keep the token ids of the
chat prompts it rendered, so that the next request of a growing conversation
(an agent loop, a long chat) tokenizes only what it added. On a 180,000-token
prompt tokenization takes 0.15-0.4 s of one CPU core before the request reaches
the GPUs.

```bash
inferground serve ... --tokenize-cache-size 1G
```

- Off by default (`--tokenize-cache-size 0`); the config file key is
  `tokenize-cache-size`. It holds host memory only, at most the given size;
  the least recently used chunks go first.
- The prompt is cut into chunks after added tokens whose matching does not
  depend on the text around them (role and turn markers), or after the
  control tokens of the DeepSeek encoders, and each chunk is looked up by its
  exact bytes. The ids are the ones the tokenizer returns for the whole
  prompt; a tokenizer for which that cannot be shown (truncation, padding, or
  a pre-tokenizer that treats the first split differently) is tokenized in
  full, with a line in the log at start.
- One request in 1,024 served with cached chunks is tokenized again in full on
  a background thread. A difference turns the cache off for the rest of the
  process, counts in `inferground:tokenize_cache_mismatch_total` and logs a
  warning with the model and the first differing chunk and token.
- Raw `/v1/completions` prompts are not cached.

