# Quick start: Hy4-Flash on 8x B200

This guide takes you from a clean host to a running Hy4-Flash server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node. Hy4-Flash always uses all eight: the workers get `CUDA_VISIBLE_DEVICES=0,...,7` whatever you set |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md); building needs the CUDA 13.0 toolkit |
| CUDA toolkit on the host | Not needed at run time: the install ships placeholder `nvcc` and `cuobjdump`, answered by the compiler guard built into inferground |
| Host memory | About 143 GiB resident in total for the server's nine processes (the front end and eight engine processes) at the end of a 6-hour agent load with the prefix cache on and the host KV cache tier off, still rising slowly; the host's available memory fell by about 150 GiB, load generator included. That run was made before the engine processes fixed glibc's `mmap` threshold at 128 KiB, which lowers what the eight hold after startup from about 113 to about 95 GiB; the long load has not been repeated since. If you set `MALLOC_MMAP_THRESHOLD_`, your value is used instead. The host KV cache tier is off by default; when you turn it on ([below](#prefix-cache-and-host-memory-tier)) it pins the size you give at startup on top of that. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 287 GB, plus free disk for the build: `inferground-kernels/` next to the binary unpacks to about 12 GB (including the runtime wheels such as torch) and the download cache under `~/.cache/inferground/downloads` takes about 4.7 GB. The compiler output in `target/` and the Rust crates cargo downloads are not counted |
| Weights | The Hy4-flash-FP8 checkpoint in Hugging Face format: [tencent/Hy4-flash-FP8](https://huggingface.co/tencent/Hy4-flash-FP8), under the Tencent Hy License 1.0 on its model card. InferGround does not distribute the weights |
| Host libraries | `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`) and the GCC OpenMP runtime (`libgomp1`); the build downloads the rest (torch, NVSHMEM, NCCL) into `inferground-kernels/runtime/` |

The Tencent Hy License 1.0 is derived from Apache-2.0 but is not Apache-2.0:
it adds commercial terms for large Model-as-a-Service businesses. Read it
before you deploy.

To download the weights with the Hugging Face CLI:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download tencent/Hy4-flash-FP8 --local-dir /path/to/Hy4-flash-FP8
```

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
./build.sh --model hy4f --hw b200x8
./target/release/inferground info
```

The first build downloads about 4.7 GB of pinned third-party
inputs (runtime wheels, upstream kernel images and the sixteen InferGround
kernel groups published as release assets), checks each by SHA-256 and needs
network access; how long that takes depends on your connection, and a later
build reuses the download cache under `~/.cache/inferground/downloads`. Some
inputs are under NVIDIA's own license terms, which you accept by downloading
them. `inferground info` prints the compiled-in model, hardware profile, CUDA
architecture, kernel groups and dependency versions.

- If `nvcc` is not at `/usr/local/cuda/bin/nvcc`, set `IG_NVCC` and
  `IG_CUDA_LIB_DIR`.
- Two kernel libraries, `libfmha.so` (text attention) and `libhy4f_vit.so`
  (vision tower), are compiled on your host rather than downloaded: the
  build fetches the pinned `flashinfer-python` 0.7.4 wheel from PyPI and
  compiles them with CUDA 13.0 (`nvcc` must report V13.0.88; set
  `INFERGROUND_NATIVE_CUDA_HOME` or `CUDA_HOME` to that toolkit) and your C++
  compiler. The vision library also needs the toolkit's cuBLAS development
  files (Ubuntu package `libcublas-dev-13-0`) and binutils. Recommended:
  GCC 13.3. Other GCC versions print a warning; if the compiled GPU code does
  not match the validated build, the build stops (a "device digest" error for
  `libfmha.so`, "the device code differs from the pinned build" for
  `libhy4f_vit.so`) and does not install that library (rebuild with GCC 13.3).
- For an offline build, put the release assets in a directory and pass
  `--mirror DIR` (or set `INFERGROUND_ARTIFACT_MIRROR`) together with
  `--offline`; see [build.md](build.md#third-party-build-inputs).
- No Hy4-Flash Docker image is published, because it would hold the two
  libraries compiled from your FlashInfer download. To run in a container,
  build the image yourself with `--build-arg MODEL=hy4f`; see
  [build.md](build.md#docker).
- When building from a source tarball rather than a git checkout, set
  `INFERGROUND_GIT_SHA` to the 40-digit release commit.

## 3. Serve

```bash
./target/release/inferground serve --model-path /path/to/Hy4-flash-FP8 --port 30000
```

The server listens on `127.0.0.1:30000` by default; use `--port` to change
the port, `--host 0.0.0.0` to accept remote clients and `--api-key KEY` to
require a bearer token. The weights directory can also be given as
`INFERGROUND_MODEL_PATH`.

The default configuration is the official one: data-parallel attention on the
8 GPUs with the routed experts spread over all of them (DP8 + EP8), up to 32
running requests per GPU, prefill-first scheduling with 2,240 rows per GPU per
step, DFly2 speculative decoding with 5 drafts per step, the fused Mega MoE
kernels, pooled prefill, FP8 KV cache, batch-invariant kernels, image input on,
and the prefix cache off. Common options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `hy4f` | Name reported by `/v1/models` |
| `--max-model-len` | `1048566` | Longest prompt plus output. A larger value is refused at start; `/v1/models` and `serve --print-config` report the length served |
| `--disable-speculative-decoding` | off | Decode one token per step (DFly2 off) |
| `--max-queued-requests` | `256` | Requests waiting beyond the running ones; more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the server (split evenly over the 8 GPUs, pinned at startup); used only with the prefix cache on. See [below](#prefix-cache-and-host-memory-tier) |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier, so it needs `--kv-host-cache-size` too (without it the disk tier stays off, and `serve --print-config` says why): an absolute directory shared by the 8 GPUs and the size limit of its files, which they can pass for a short time, so [leave room](cache.md#turning-the-tiers-on) |
| `--cache-dir` | `~/.cache/inferground` | The server's state (prepare manifests and locks) |
| `--config FILE.toml` | none | Override any option above and the `[scheduler]` settings below |

Some `[scheduler]` settings that can be set in a `--config` file:

| Setting | Default | Meaning |
|---|---|---|
| `prefix_cache` | `false` | Keep finished requests' KV for later requests with the same prefix (see below) |
| `vision` | `true` | Image input. `false` does not load the vision tower and refuses requests with an image (400) |
| `mega_moe` | `true` | Run each routed MoE layer's dispatch, expert GEMMs and combine as one fused kernel. It runs only with `batch_invariant = true` and a `chunk_rows` within its limit; otherwise the server runs without it |
| `pooled_prefill` | `true` | Pooled prefill: the GPUs compute slices of each other's prompts in one step |

`serve --print-config` prints the resolved configuration as JSON and exits.

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

### Prefix cache and host-memory tier

The prefix cache keeps finished requests' KV for later requests with the same
prefix. It is off by default; `[scheduler] prefix_cache = true` in a
`--config` file turns it on. Turn it on when requests repeat long prefixes:
multi-turn chat and agents, a long system prompt or tool list shared by many
requests, several questions about the same document or image. It does not help
when prompts share nothing (the official throughput test is such a workload).
With it on, the front end sends a request to the GPU that holds the longest
matching prefix when that prefix covers at least 30% of the prompt and the
GPUs' loads are not too uneven, and otherwise to the least-loaded GPU.

With the prefix cache on, `--kv-host-cache-size` adds a host-memory tier:
pages the GPUs evict stay in pinned host memory and are copied back when a
conversation returns. A size such as `512G` is split evenly over the 8 GPUs;
`auto` is the smaller of 512 GiB and half of the host memory left after 176 GiB
for the server and 64 GiB spare; with less than 256 GiB of host memory free at
startup it leaves the tier off. A GPU that cannot pin
its share retries with half and then a quarter of it, then runs without the
host tier; the startup log has one line per GPU with what it pinned. Pinning
adds to startup time. Run the server alone on the host with the tier on: a job
started after the server pinned may not find its memory.

Behind the host tier, pages can also stay on disk (off by default).
`inferground serve --print-config` shows the tiers a launch builds
(`"cache_tiers"`, with the reason a tier is off). `POST
/flush_cache?tier=device|host|all` empties the GPU cache (host copies stay),
the host tier, or both; to clear the disk tier, stop the server and delete the
files in its directory. `/metrics` counts the tiers' traffic per GPU
(`hy4f_prefix_host_hit_tokens_total` and the other `hy4f_prefix_*_total`
counters).

For the measured effect of these settings, see
Hy4-Flash's
[performance pages](../../models/hy4f/b200x8/PERFORMANCE.md).

### Where files go

- The build keeps its downloads under `$XDG_CACHE_HOME/inferground/downloads`
  and `inferground serve` keeps its state under `$XDG_CACHE_HOME/inferground`
  (default `~/.cache/inferground`; or pass `--cache-dir`). If your home
  directory is small, set `XDG_CACHE_HOME` to a larger disk for both steps.
- Each start creates a run directory `$TMPDIR/inferground-hy4f-<session>`
  (default `/tmp`) holding the workers' configurations in `configs/`, the
  worker logs (`control/actor-<rank>.stderr`) and the compiler guard the
  workers preload, and a directory `/dev/shm/inferground-hy4f-<session>` for
  the workers' synchronization. The run directory is not removed when the
  server stops. `TMPDIR` must be a local file system that is not mounted
  `noexec`.

## 4. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "hy4f", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="hy4f",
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
    model="hy4f",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe this image."},
    ]}],
    max_tokens=512,
)
```

A second image in the same prompt is refused with 400 ("At most 1 image(s)
may be provided in one prompt."). Video input is not supported in this
release. Remote image URLs are not fetched. The vision encoder runs in BF16.

### Tool calling, structured output and reasoning

Tool calls use the Hy4 tool-call format (the `hunyuan` parser); pass `tools`
and `tool_choice` as with the OpenAI API. Structured output accepts
`response_format` with `json_schema` or `json_object`.

For structured output and for tool calls that are forced or strict, the server
computes on the host which tokens each step may produce, with `[scheduler]
grammar_mask_threads` threads for each GPU (default 4, so 32 in all). They sleep
when no such request is running. On a host with few cores to spare, set a lower
value in a `--config` file.

Reasoning is on by default and is returned in `reasoning_content`, separate
from `content`. Switch it per request with `reasoning_effort`. The Hy4-Flash
chat template has a single reasoning level, so every value that keeps
reasoning on gives the same prompt:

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
  -d '{"model": "hy4f", "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

With the OpenAI Python SDK, pass `reasoning_effort="none"` to
`client.chat.completions.create`. The same switch is also accepted as
`"reasoning": {"effort": "none"}` or as
`"chat_template_kwargs": {"reasoning_effort": "no_think"}`; `reasoning_effort`
and `reasoning.effort` take precedence over `chat_template_kwargs`. On the Anthropic
`/v1/messages` endpoint, `"thinking": {"type": "disabled"}` turns reasoning off
and `"thinking": {"type": "enabled", ...}` keeps it on. No server flag changes
the default.

## 5. Known limitations

**At one prompt length the first token differs from vLLM's.** The testkit check `api.prompt_lengths` does not pass:
at 144 tokens our greedy first token is " no" and vLLM 0.35.0's is " if"; the other six lengths agree. We accept this
after a review against a third implementation, which also gives " no". The evidence and its limits are on the
[performance page](../../models/hy4f/b200x8/PERFORMANCE-v2026.12.28.md#4-correctness).

**Three testkit comparisons with vLLM do not pass:** `correctness.greedy_agreement`,
`correctness.sampling.reference` and `correctness.logprobs`. The most likely token agrees at all 864 positions of the
logprobs check, but the probabilities differ by slightly more than the gate allows. The numbers, and how far both
engines are from a third implementation, are on the
[performance page](../../models/hy4f/b200x8/PERFORMANCE-v2026.12.28.md#4-correctness).

**Memory grows slowly under a long load, and the 6-hour soak test does not pass for it.** The run (agent
load at 256 concurrent requests, prefix cache on, host tier off, 2026-12-22) finished 16,139 requests
with none failed. A fixed load after it ran at 0.993 of the speed before it (the gate is 0.95).

| Growth over the 6 hours | Measured | Gate |
|---|---|---|
| Host memory, all nine processes | 206 MiB per hour | 64: **FAIL** |
| GPU memory, all eight GPUs together | 101 MiB per hour | 16: **FAIL** |

We accept this for the release because the sources found have an upper limit. The growth had not levelled
off when the run ended, so the limits below come from the code and the logs, not from a measured plateau.

- **GPU memory:** every step up came with a newly captured CUDA graph, one for each new batch shape, about
  4.7 MiB each. A GPU keeps at most 256 graphs and had 108 to 147 at the end, so at most about 0.7 to 1.2 GiB
  more per GPU.
- **Host memory, front end:** about half of its growth is the index that routes requests to cached prefixes.
  The index has a size limit; at most about 1.2 GiB more. The rest was not traced.
- **Host memory, engine processes:** about half comes with the same graphs. The model's developers put their
  limit at 10 to 15 GiB more for the eight processes together. The rest is memory that was freed but not
  returned to the system, not a leak, by the developers' analysis: glibc keeps large freed buffers, and
  asking it to release them lowered the resident memory at once.

The release has a fix for that last part: the engine processes now fix glibc's `mmap` threshold at 128 KiB.
After startup the eight hold 95 GiB instead of 113 GiB, and in a short load test the freed memory they kept
stayed near 25 MiB instead of about 4.6 GiB. **The 6-hour soak has not been repeated with the fix.** Plan for
the host memory in [requirements](#1-requirements) plus this growth.

**Some regex constraints cut the answer short without an error.** In a regex, say where one item ends: write
`\w+( \w+){0,98}` rather than `(\w+\s?){1,99}`. When the separator is optional, one text can be split into items in many
ways, and a large repeat count can exceed the grammar engine's work limit after a few tokens. The answer then ends there
with `finish_reason` still `stop`, or the request fails with 500. The server and the other requests go on. On a server
of release 2026.12.28, which behaves the same:

| Regex | Speculative decoding on (the default) | Off |
|---|---|---|
| `(\w+\s?){1,99}` | 13 of 13 answers ended after 5 tokens | 6 of 6 ended after 5 tokens |
| `((a{1,999}){1,999}){1,999}` | 44 of 60 requests failed with 500 | None of 60 failed; in another test, 6 of 6 answers ended after 6 to 9 tokens |

Turning speculative decoding off is therefore not a way around it. Thirteen other regexes and JSON schemas, among them a
phone number, a list of dates and a bullet list, showed neither problem. With counts nested two deep, such as
`(a{1,99}){1,9}`, no request failed, but a few answers were short and we do not know why.

The rewrite takes one space between words and none at the end; to accept the same texts as `(\w+\s?){1,99}`, write
`\w+(\s\w+){0,98}\s?`. Both were checked on the grammar engine with this model's tokenizer, not on a server. Keep the
count as small as you can: a very large one makes each step slower. A clear error instead of a short answer is planned
for the next release.

**Two `[scheduler]` settings are accepted but do nothing.** `kv_cache_dtype = "bf16"`: the KV cache stays in FP8
(`fp8_e4m3`), the only layout this release serves. `ihc_hpc = true`: the server checks for and opens the extra kernel
group but does not compute with it. Leave both keys out. The next release will change this.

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
| `resident_tokens` not a multiple of 128, or too large | The same message as for `active_per_rank` | A multiple of 128, at most 3,670,016 together with the tokens that pooled prefill reserves |
| `resident_tokens` too small for the default context length | The start names the `--max-model-len` to pass | Pass that `--max-model-len` |

The messages and the values to use come from the code; we have not started a server with each of them. The next release
will refuse these values in `--print-config` too.

## 6. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model hy4f --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/hy4f-smoke
```

See [testkit/README.md](../../testkit/README.md) for the full correctness,
accuracy and stability suites.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The checkpoint is refused at start | The server checks `config.json` against the Hy4-Flash geometry it is built for; point `--model-path` at the Hy4-flash-FP8 checkpoint |
| `Hy4f image input is on ([scheduler] vision = true), but the kernel group ... is not installed` | `libhy4f_vit.so` was not built; rebuild with `./build.sh` (and GCC 13.3), or set `[scheduler] vision = false` to serve text only |
| `inferground-kernels/STAMP missing` at start | `inferground-kernels/` next to the binary is missing or incomplete; rebuild with `./build.sh` |
| `kernel artifacts in ... have stamp ... but this binary expects ...` | The binary and `inferground-kernels/` come from different builds; rebuild |
| A worker failed | Read `control/actor-<rank>.stderr` in the run directory under `$TMPDIR` |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
