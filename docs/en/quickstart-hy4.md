# Quick start: Hy4 on 8x B200

This guide takes you from a clean host to a running Hy4 server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node. Hy4 always uses all eight: the workers get `CUDA_VISIBLE_DEVICES=0,...,7` whatever you set |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md); building needs the CUDA 13.0 toolkit |
| CUDA toolkit on the host | Not needed at run time: the install ships placeholder `nvcc` and `cuobjdump`, answered by the compiler guard built into inferground |
| Host memory | About 55 GiB resident for the whole server (the front end and its eight engine processes) at its peak, during startup, under the official throughput test, measured without the host KV cache tier; the host's used memory rose by up to 62 GiB. The host KV cache tier is off by default. With `--kv-host-cache-size 1536G`, recommended for long multi-turn conversations ([below](#prefix-cache-and-host-memory-tier)), it pins 1536 GiB more (192 GiB per GPU) at startup, which adds about 3 minutes to startup (measured); whole, it needs about 1,664 GiB free (1536 GiB, 64 GiB for the server and 64 GiB spare), and with less free memory it shrinks to what is left at startup. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 733 GB, plus about 21 GB of free disk for the build: the build tree takes about 16 GB (`inferground-kernels/` next to the binary alone unpacks to about 12.5 GB, including the runtime wheels such as torch) and the download cache under `~/.cache/inferground/downloads` about 5 GB |
| Weights | The Hy4-FP8 checkpoint in Hugging Face format: [tencent/Hy4-FP8](https://huggingface.co/tencent/Hy4-FP8), under the Tencent Hy License 1.0 on its model card. InferGround does not distribute the weights |
| Host libraries | `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`); the build downloads the rest (torch, NVSHMEM, NCCL) into `inferground-kernels/runtime/` |

The Tencent Hy License 1.0 is derived from Apache-2.0 but is not Apache-2.0:
section 10 adds terms for offering the model as a service. Read it before you
deploy.

### Run-time host prerequisites

Host prerequisites: the NVIDIA driver (`libcuda.so.1`) and the system
`libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`),
both found by the dynamic loader. No CUDA toolkit is needed at run time. The
CUDA runtime the server uses comes from the pinned wheels the build unpacks
into `inferground-kernels/runtime/`, and the binary finds them there.

Leave `LD_PRELOAD`, `LD_LIBRARY_PATH` and `CUDA_HOME` unset; the workers get
their own values. The server starts its workers with a clean environment and
writes their settings itself, so nothing else needs to be exported.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model hy4 --hw b200x8
./target/release/inferground info
```

From a clean clone, compiling takes about 5 minutes on a 32-thread host
(about 12 minutes on 2 cores). The first build also downloads about 4.7 GB of
pinned third-party inputs (runtime wheels, upstream kernel images and
InferGround release assets), checks each by SHA-256 and needs network access;
how long that takes depends on your connection, and a later build reuses the
download cache under `~/.cache/inferground/downloads`. Some inputs are under NVIDIA's own license terms, which you accept by
downloading them. `inferground info` prints the compiled-in model, hardware
profile, CUDA architecture and dependency versions.

- If `nvcc` is not at `/usr/local/cuda/bin/nvcc`, set `IG_NVCC` and
  `IG_CUDA_LIB_DIR`.
- Two kernel libraries, `libfmha.so` (text attention) and `libhy4_vit.so`
  (vision attention), are compiled on your host rather than downloaded: the
  build fetches the pinned `flashinfer-python` 0.7.4 wheel from PyPI and
  compiles them with CUDA 13.0 (`nvcc` must report V13.0.88; set
  `INFERGROUND_NATIVE_CUDA_HOME` or `CUDA_HOME` to that toolkit) and your C++
  compiler. Recommended: GCC 13.3. Other GCC versions print a warning; if the
  compiled GPU code does not match the validated build, the build stops with
  a "device digest" error and installs nothing (rebuild with GCC 13.3).
- For an offline build, put the release assets in a directory and pass
  `--mirror DIR` (or set `INFERGROUND_ARTIFACT_MIRROR`) together with
  `--offline`; see [build.md](build.md#third-party-build-inputs).
- When building from a source tarball rather than a git checkout, set
  `INFERGROUND_GIT_SHA` to the 40-digit release commit.

## 3. Serve

```bash
./target/release/inferground serve --model-path /path/to/Hy4-FP8 --port 30000
```

The server listens on `127.0.0.1:30000` by default; use `--port` to change
the port, `--host 0.0.0.0` to accept remote clients and `--api-key KEY` to
require a bearer token. The weights directory can also be given as
`INFERGROUND_MODEL_PATH`. The default configuration is the official one:
prefill-first scheduling, DFly2 speculative decoding with 5 drafts per step,
2240 batch rows per GPU (4096 with speculative decoding off), FP8 KV cache,
prefix caching on the GPUs (the host-memory tier off, see below), batch-invariant kernels. Greedy outputs are the same with
speculative decoding on and off. Common options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `hy4` | Name reported by `/v1/models` |
| `--max-model-len` | `900086` | Longest prompt plus output: 900086 with the defaults (pooled prefill on, Mega MoE off), 917110 with `[scheduler] pooled_prefill = false` or with speculative decoding off; with `[scheduler] mega_moe = true`, 804086 (822390 with pooled prefill off as well); with bf16_attention_inputs = true, 808310, and 710518 with mega_moe = true as well. A larger value is lowered to it at start, and `/v1/models` and `serve --print-config` report the length served |
| `--disable-speculative-decoding` | off | Decode one token per step (DFly2 off) |
| `--max-queued-requests` | `256` | Requests waiting beyond the running ones (32 per GPU); more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the server (split evenly over the 8 GPUs, pinned at startup); used only with the prefix cache on (the default). A size such as `1536G` (recommended for long conversations: 192 GiB per GPU) is fitted to the host at startup: it shrinks to the host memory left after 64 GiB for the server and 64 GiB spare, and it is off below 8 GiB. `auto` is the smaller of 512 GiB and half of that memory. `serve --print-config` shows the size asked for and where it came from, the startup log what was pinned and why it shrank. Pinning 192 GiB per GPU adds about 3 minutes to startup (2 to 4.5 minutes in six starts). Costs and gains: [prefix cache](#prefix-cache-and-host-memory-tier) below |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier, so it needs `--kv-host-cache-size` too (without it the disk tier stays off, and `serve --print-config` says why): an absolute directory shared by the 8 GPUs and the size limit of its files, which they can pass for a short time, so [leave room](cache.md#turning-the-tiers-on) |
| `--cache-dir` | `~/.cache/inferground` | The server's state (prepare manifests and locks) |
| `--config FILE.toml` | none | Override any option above |

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.
With the host KV cache tier on, this takes longer: each GPU pins its share of
host memory at startup (about 3 minutes more for 192 GiB per GPU with `1536G`,
the 8 GPUs in parallel). The log then has a line with the size, and why it shrank if
it did, and once the GPUs have pinned one line such as
`HY4_HOST_TIER pinned 1536.0 GiB of host memory over 8 ranks (192.0 GiB planned per rank), longest pin 118.8 s; below the plan: none`.
A smaller `--kv-host-cache-size` starts faster. Stopping the server can also
take more than a minute with the tier on.

### Prefix cache and host-memory tier

The prefix cache keeps finished requests' KV for later requests with the same
prefix. It is on by default on the GPUs; `[scheduler] prefix_cache = false` in a
`--config` file turns it off. It helps when requests repeat long prefixes:
multi-turn chat and agents, a long system prompt or tool list shared by many
requests, several questions about the same document or image. On the
mixed-load test, which sends the same chat prompts many times, turning it on
raised output throughput by 4% in the greedy phase (256 concurrent) and by 33%
in the soak phase (chat, long documents, tools and structured output; 384
concurrent), with greedy TTFT p50 about 5% lower. When prompts share nothing
(the official throughput test is such a workload) it cost nothing measurable:
3,674.2 tok/s on and flushed, 3,680.2 off (both in
[PERFORMANCE-v2026.12.7.md](../../models/hy4/b200x8/PERFORMANCE-v2026.12.7.md)).
What it does: each request is matched against the cache when it is admitted
and its pages are added when it finishes, and when the GPU's KV pool runs
short the least recently used cached pages are evicted first, all on the
server's step thread between steps. Cached pages only occupy free KV pages, so
the number of requests that can run is unchanged.

**Long multi-turn conversations: add the host-memory tier.** Conversations that
come back with longer and longer prompts outgrow the GPUs' KV pool, and the GPU
cache alone has to recompute their earlier turns. For them, start the server
with `--kv-host-cache-size 1536G`: pages the GPUs evict stay in 1536 GiB of
host memory (192 GiB per GPU) and are copied back when a conversation returns.

- Gain: on a long multi-turn agent load (256 concurrent conversations of up to
  about 900K tokens, see [PERFORMANCE.md](../../models/hy4/b200x8/PERFORMANCE.md)),
  total throughput 39.8% higher than with the GPU cache alone, TTFT p90 6.3%
  and inter-token latency p50 29.8% lower.
- Cost when prompts share nothing: every page is still written to host memory.
  Measured against the same build without the tier:

  | | `1536G` | `auto` (512 GiB) |
  |---|---|---|
  | Official test, output throughput | 7.6% lower | 4.4% lower |
  | Official test, TPOT p50 | 5% higher | 4% higher |
  | 1, 16 and 64 concurrent requests, TPOT p50 | 12%, 26% and 15% higher | within 3% |
  | 1, 16 and 64 concurrent requests, TTFT p50 | 4%, 26% and 18% higher | within 3% |
  | Start of the server | about 3 minutes later (2 to 4.5) | about 1 minute later |

  The official test ran six server starts per column, the 1, 16 and 64
  concurrent requests one start. The 4.2% that the 2026.12.21 documentation
  gave as the cost was measured with 512 GiB, not with the recommended
  1536 GiB.
- Host memory: the server pins the whole 1536 GiB. Run it alone on the host:
  with another large-memory job on the host the tier shrinks at startup to the
  memory left (after 64 GiB for the server and 64 GiB spare; off below 8 GiB),
  and a job started after the server pinned may not find its memory.
- So leave the tier off when conversations are short or prompts share little,
  and when latency at low concurrency matters more than throughput on long
  conversations.

Behind the host tier, pages can also stay on disk (off by default), where they
survive a restart. `inferground serve --print-config` shows the tiers a launch
builds (`"cache_tiers"`, with the host size asked for), and the `HY4_HOST_TIER`
line at startup what the GPUs pinned. A GPU that cannot pin its share of host
memory retries with half and then a quarter of it, then runs without the host
tier; the line names it. `POST /flush_cache?tier=device|host|all` empties the
GPU cache (host copies stay), the host tier, or both; to clear the disk tier,
stop the server and delete the files in its directory. `/metrics` counts the
tiers' traffic per GPU (`hy4_prefix_host_hit_tokens_total` and the other
`hy4_prefix_*_total` counters, and `hy4_prefix_host_tier_pinned_bytes`).

### Where files go

- The build keeps its downloads under `$XDG_CACHE_HOME/inferground/downloads`
  and `inferground serve` keeps its state under `$XDG_CACHE_HOME/inferground`
  (default `~/.cache/inferground`; or pass `--cache-dir`). If your home
  directory is small, set `XDG_CACHE_HOME` to a larger disk for both steps.
- Each start creates a run directory `$TMPDIR/inferground-hy4-<session>`
  (default `/tmp`) holding the worker logs (`control/actor-<rank>.stderr`)
  and the compiler guard the workers preload. It is not removed when the
  server stops. `TMPDIR` must be a local file system that is not mounted
  `noexec`.

## 4. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "hy4", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="hy4",
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

### Images

One image per prompt, given as a data URL in PNG, JPEG or WebP:

```python
import base64

with open("photo.png", "rb") as f:
    url = "data:image/png;base64," + base64.b64encode(f.read()).decode()
resp = client.chat.completions.create(
    model="hy4",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe this image."},
    ]}],
    max_tokens=512,
)
```

A second image in the same prompt is refused with 400 ("At most 1 image(s)
may be provided in one prompt."), as in vLLM's official recipe for Hy4. Video
input is not supported in this release. Both are planned after the release.
Remote image URLs are not fetched. With the prefix cache on, requests with an
image use it as well: requests that carry the same image (compared by content)
share the cached pages of their common prefix, and pages of different images are
never shared.
The vision encoder runs in BF16.

### Tool calling, structured output and reasoning

Tool calls use the Hy4 tool-call format; pass `tools` and `tool_choice` as
with the OpenAI API. Structured output accepts `response_format` with
`json_schema` or `json_object`.

For structured output and for tool calls that are forced or strict, the server
computes on the host which tokens each step may produce. `[scheduler]
grammar_mask_threads` threads for each GPU do this (default 4, so 32 in all; up
to 2026.12.21, 8 in all). They sleep when no such request is running. The server
does not bind them, or its other threads, to cores; on a host with fewer cores
than that to spare, set a lower value in a `--config` file, for example
`grammar_mask_threads = 1` for 8 threads in all.

Reasoning is on by default and is returned in `reasoning_content`, separate
from `content`. Switch it per request with `reasoning_effort`. The Hy4 chat
template has a single reasoning level, so every value that keeps reasoning on
gives the same prompt:

| `reasoning_effort` | Reasoning |
|---|---|
| Not set (default) | On |
| `medium`, `high`, `xhigh`, `max` | On, the same as not set |
| `none` or `no_think` | Off: the prompt closes the reasoning block and the model answers in `content` |
| `minimal`, `low` | Refused with 400 (`reasoning_effort error : low, should be no_think/high`): the template has no lower level |
| Any other value | Refused with 400 |

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "hy4", "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

With the OpenAI Python SDK, pass `reasoning_effort="none"` to
`client.chat.completions.create`. The same switch is also accepted as
`"reasoning": {"effort": "none"}` or as
`"chat_template_kwargs": {"reasoning_effort": "no_think"}`; `reasoning_effort`
and `reasoning.effort` take precedence over `chat_template_kwargs`. The
switches other templates read have no effect on Hy4, and reasoning stays on
with `"chat_template_kwargs": {"enable_thinking": false}` (or `"thinking"`) and
with `"reasoning": {"enabled": false}`. On the Anthropic `/v1/messages`
endpoint, `"thinking": {"type": "disabled"}` turns reasoning off and
`"thinking": {"type": "enabled", ...}` keeps it on. No server flag changes the
default.

## 5. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model hy4 --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/hy4-smoke
```

See [testkit/README.md](../../testkit/README.md) for the full correctness,
accuracy and stability suites.

## 6. Known limitations

**Some `[scheduler]` values pass `serve --print-config`, but the server refuses them at start.** The default
configuration is not affected, and a server that starts is not affected either: the start fails, nothing is served
with a wrong setting.

| Value | What happens at start | Use instead |
|---|---|---|
| `mixed_steps = false` | After the weights are loaded: `more than three MTP drafts per request need mixed steps` (the message means the DFly2 drafts) | Also set `speculative_drafts = 3` or less, or `speculative = "off"` |
| `policy = "compatible"` | After the weights are loaded: `Mixed steps need the prefill-first policy` | Leave the key out; or also set `mixed_steps = false`, `pooled_prefill = false` and `speculative_drafts = 3` or less |
| `prefill_delay = 0` | After the weights are loaded: `A prefill delay must be at least one pass` | Leave the key out (no delay), or set 1 or more |
| `active_per_rank` above 32 | `rank, initial NN rows, resident extent or physical four-row score budget refused` | 1 to 32 |
| `chunk_rows` above 4096, or 64 and less | Above 4096: the same message as for `active_per_rank`. 64 and less: `DFly2 takes mtp_drafts from 1 to 5, more than 64 rows per step and no verify graph` | 65 to 4096 |
| `resident_tokens` not a multiple of 128, or too large | The same message as for `active_per_rank` | A multiple of 128, at most 1,048,576 together with the tokens that pooled prefill reserves |
| `resident_tokens` too small for the default context length | The start names the `--max-model-len` to pass | Pass that `--max-model-len` |

The messages and the values to use come from the code; we have not started a server with each of them. The next release
will refuse these values in `--print-config` too.
Affected: every release with Hy4 so far, 2026.12.7 to 2026.12.28. `pooled_prefill` exists since 2026.12.14.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The server refuses to start its workers | `IG_NO_CUDA` is set, or `CUDA_VISIBLE_DEVICES` is set to an empty value; unset both |
| `requires 8 GPUs` at start | The `hw-b200x8` build refuses to run on fewer GPUs; there is no degraded mode |
| A kernel group or runtime directory is missing at start | `inferground-kernels/` next to the binary is incomplete; rebuild with `./build.sh` |
| `kernel stamp mismatch` | The binary and `inferground-kernels/` come from different builds; rebuild |
| A worker failed | Read `control/actor-<rank>.stderr` in the run directory under `$TMPDIR` |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
