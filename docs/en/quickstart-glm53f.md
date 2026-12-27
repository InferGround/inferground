# Quick start: GLM-5.3-Flash on 8x B200

This guide takes you from a clean host to a running GLM-5.3-Flash server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md); building needs the CUDA 13.0 toolkit |
| CUDA toolkit on the host | Not needed at run time: the install ships placeholder `nvcc` and `cuobjdump`, answered by the compiler guard built into inferground |
| Host memory | About 92 GiB resident at its peak for the whole server (about 82 GiB in the eight engine processes and 10 GiB in the front end) at 256 concurrent requests, measured during development without the host KV cache tier. The host KV cache tier is off by default; when you turn it on ([below](#prefix-cache-host-memory-and-disk-tiers)) it takes the size you give on top of that. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 328 GB, plus free disk for the build: `inferground-kernels/` next to the binary unpacks to about 12 GB (including the runtime wheels such as torch) and the download cache under `~/.cache/inferground/downloads` takes about 4.5 GB. The compiler output in `target/` and the Rust crates cargo downloads are not counted |
| Weights | The official GLM-5.3-Flash checkpoint in Hugging Face format: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash), under the MIT license on its model card. InferGround does not distribute the weights |
| Host libraries | `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`) and the GCC OpenMP runtime (`libgomp1`); the build downloads the rest (torch, NVSHMEM, NCCL) into `inferground-kernels/runtime/` |

To download the weights:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download zai-org/GLM-5.3-Flash --local-dir /path/to/GLM-5.3-Flash
```

### Run-time host prerequisites

Host prerequisites: the NVIDIA driver (`libcuda.so.1`) and the system
`libpython3.12` and `libgomp1`, found by the dynamic loader. No CUDA toolkit is
needed at run time. The CUDA runtime the server uses comes from the pinned
wheels the build unpacks into `inferground-kernels/runtime/`, and the binary
finds them there.

Leave `LD_PRELOAD`, `LD_LIBRARY_PATH` and `CUDA_HOME` unset; the workers get
their own values.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model glm53f --hw b200x8
./target/release/inferground info
```

The first build downloads about 4.5 GB of pinned third-party inputs (runtime
wheels, upstream kernel images and the fifteen InferGround kernel groups
published as release assets), checks each by SHA-256 and needs network access;
how long that takes depends on your connection, and a later build reuses the
download cache under `~/.cache/inferground/downloads`. Some inputs are under
NVIDIA's own license terms, which you accept by downloading them.
`inferground info` prints the compiled-in model, hardware profile, CUDA
architecture, kernel groups and dependency versions.

- If `nvcc` is not at `/usr/local/cuda/bin/nvcc`, set `IG_NVCC` and
  `IG_CUDA_LIB_DIR`.
- One kernel library, `libfmha.so` of the sparse attention, is compiled on
  your host rather than downloaded: the build fetches the pinned
  `flashinfer-python` 0.7.4 wheel from PyPI and compiles it with CUDA 13.0
  (`nvcc` must report V13.0.88; set `INFERGROUND_NATIVE_CUDA_HOME` or
  `CUDA_HOME` to that toolkit) and your C++ compiler. Recommended: GCC 13.3.
  Other GCC versions print a warning; if the compiled GPU code does not match
  the validated build, the build stops with a "device digest" error and does
  not install the library (rebuild with GCC 13.3).
- For an offline build, put the release assets in a directory and pass
  `--mirror DIR` (or set `INFERGROUND_ARTIFACT_MIRROR`) together with
  `--offline`; see [build.md](build.md#third-party-build-inputs).
- No GLM-5.3-Flash Docker image is published, because it would hold the
  library compiled from your FlashInfer download. To run in a container, build
  the image yourself with `--build-arg MODEL=glm53f`; see
  [build.md](build.md#docker).
- When building from a source tarball rather than a git checkout, set
  `INFERGROUND_GIT_SHA` to the 40-digit release commit.

## 3. Serve

```bash
./target/release/inferground serve --model-path /path/to/GLM-5.3-Flash --port 30000
```

The server listens on `127.0.0.1:30000` by default; use `--port` to change
the port, `--host 0.0.0.0` to accept remote clients and `--api-key KEY` to
require a bearer token. The weights directory can also be given as
`INFERGROUND_MODEL_PATH`.

The default configuration is the official one: data-parallel attention on the
8 GPUs with the routed experts spread over all of them (DP8 + EP8), up to 32
running requests per GPU, prefill-first scheduling with 4,096 rows per GPU per
step, multi-token prediction (MTP) with 3 draft tokens plus lookup drafts, the
fused Mega MoE kernels, image input on, and the prefix cache off. Common
options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `glm-5.3-flash` | Name reported by `/v1/models` |
| `--max-model-len` | `1048576` | Longest prompt plus output; a larger value is refused at start. With MTP drafts on (the default) a request also reserves 4 positions past its output, so `prompt + max_tokens` can be at most 1,048,572; a longer request gets HTTP 400 naming the longest prompt that fits |
| `--disable-speculative-decoding` | off | Decode one token per step (no MTP or lookup drafts) |
| `--max-queued-requests` | `256` | Requests waiting beyond the running ones; more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the server (split evenly over the 8 GPUs); used only with the prefix cache on. See [below](#prefix-cache-host-memory-and-disk-tiers) |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier, so it needs `--kv-host-cache-size` too (without it the disk tier stays off, and `serve --print-config` says why): an absolute directory shared by the 8 GPUs and the size limit of its files, linear-attention snapshots included; the files can pass it for a short time, so [leave room](cache.md#turning-the-tiers-on) |
| `--cache-dir` | `~/.cache/inferground` | The server's state (prepare manifests and locks) |
| `--config FILE.toml` | none | Override any option above and the `[scheduler]` settings below |

Some `[scheduler]` settings that can be set in a `--config` file:

| Setting | Default | Meaning |
|---|---|---|
| `prefix_cache` | `false` | Keep finished requests' state for later requests with the same prefix (see below) |
| `vision` | `true` | Image input. `false` refuses requests with an image (400) |
| `batch_invariant` | `false` | `true` uses matrix kernels whose result for a row does not depend on the other rows of the batch. The default uses cuBLAS kernels, chosen for throughput |

`serve --print-config` prints the resolved configuration as JSON and exits. Its
`derived` table shows the values in effect for the settings that follow others:
the KV pool of each GPU (`resident_tokens`), the grammar threads of each GPU
(`grammar_mask_threads`), and `mixed_steps` and `aligned_prefill`, which belong
to the default `policy = "prefill_first"` and are off under `policy =
"compatible"`, even when `true` is written.

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

The eight workers use the GPUs listed in `CUDA_VISIBLE_DEVICES`, unchanged
(worker R runs on the R-th listed card); when it is unset they use GPUs 0..7
and the server prints a line saying so.

### Prefix cache, host-memory and disk tiers

The prefix cache keeps finished requests' state for later requests with the
same prefix. It is off by default; turn it on in a `--config` file:

```toml
[scheduler]
prefix_cache = true
```

Turn it on when requests repeat long prefixes: multi-turn chat and agents, a
long system prompt or tool list shared by many requests, several questions
about the same document or image. It does not help when prompts share nothing
(the official throughput test is such a workload). GLM-5.3-Flash mixes sparse
and linear attention, so the cache keeps two things for a prefix: the KV pages
of the sparse-attention layers and snapshots of the linear-attention layers'
state. A request can continue only from a position that has a snapshot, so it
may reuse less than the longest prefix it shares with an earlier one. With the
prefix cache on, each GPU's KV pool is larger (3,145,728 tokens instead of
1,048,576), each GPU takes 2,048 prompt rows per step instead of 4,096
(`[scheduler] chunk_rows`; a value you set is used either way), and the front end sends a request to the GPU that holds the longest
matching prefix when that prefix covers at least 30% of the prompt and the
GPUs' loads are not too uneven; with it off, a request goes to the least-loaded
GPU.

With the prefix cache on, `--kv-host-cache-size` adds a host-memory tier: what
the GPUs evict stays in host memory and is copied back when a conversation
returns. A size such as `512G` is split evenly over the 8 GPUs and covers both
the KV pages and the snapshots: with more than 128 GiB the snapshots get 40% of
it (`[scheduler] host_snapshot_percent`, 1 to 50), with less, half. When their
room is full, snapshots inside a long prompt go before the ones a next turn
continues from (`host_anchors_first = false` drops the oldest first instead).
`auto` is the smaller of 512 GiB and half of the
host memory left after 112 GiB for the server and 64 GiB spare, and is off
below 8 GiB. Memory is pinned at startup, which makes startup longer. Run the
server alone on the host with the tier on: a job started after the server
pinned may not find its memory.

Behind the host tier, `--kv-disk-cache-dir` and `--kv-disk-cache-size` keep
pages and snapshots on disk (off by default), where they survive a restart:

- The size covers both kinds of files. The snapshots, about 141 MiB each, are
  in the subdirectory `kda/` and get three quarters of the size; the KV pages
  get the rest. A size that leaves no room for a few snapshots is of little
  use, because a request can continue only from one.
- When the snapshots reach their share, or a new one would leave less than
  1 GiB free on the file system, the least recently used are deleted. A request
  whose snapshot is gone continues from a shorter one, or computes its prompt
  again.
- Use a local disk and a directory of its own for each set of weights.

`serve --print-config` shows the tiers a launch builds (`"cache_tiers"`, with
the reason a tier is off). `POST /flush_cache?tier=device|host|all` empties the
GPU cache (host copies stay), the host tier, or both; to clear the disk tier,
stop the server and delete the files in its directory. `/metrics` counts the
tiers' traffic per GPU (`glm53f_prefix_host_hit_tokens_total` and the other
`glm53f_prefix_*_total` counters).

#### Option for many long agent sessions

Three scheduling rules, all off by default, raise throughput when many long
conversations run at once. To turn them on, with the prefix cache:

```toml
[scheduler]
prefix_cache = true
prefill_gather_percent = 50
shortest_prefill_first = true
router_prefill_backlog = true
```

- Gathered prefill (`prefill_gather_percent`, 0 is off): while at least 96
  requests are generating, prompt tokens wait until the 8 GPUs together can
  fill this share of a step, for at most 8 generating steps in a row
  (`prefill_gather_max_steps`). A step lasts as long as its fullest GPU needs,
  so a prompt on one GPU holds up the other seven.
- Shortest prefill first (`shortest_prefill_first`): prompts with the fewest
  tokens left to compute go first. A waiting prompt gains 384 tokens of
  priority with every step, so an admitted prompt does not wait without end.
- `router_prefill_backlog`: a request without a cached prefix goes to the GPU
  with the fewest prompt tokens left to compute, among those with a free slot
  when there is one (each GPU runs 32 requests at a time).

Measured with 256 concurrent agent sessions and a host tier of 896 GiB: three
runs of the option, on successive development builds of it (one gave 128
tokens of priority per step instead of 384, and only the last one looked for a
free slot), and two runs each of the defaults and of vLLM 0.35.0 with 32 steps
between prefills.

| | Defaults, 2 runs | Option, 3 runs | vLLM 0.35.0, 2 runs |
|---|---|---|---|
| Total tokens/s | 380,161 to 395,733 | 433,648 to 447,230 | 370,328 to 387,893 |
| Time to first token, p50 | 0.61 to 0.62 s | 0.57 to 0.59 s | 3.7 to 4.0 s |
| Time to first token, p90 | 8.1 to 9.6 s | 3.6 to 6.2 s | 10.1 to 11.3 s |
| Time to first token, p99 | 67 to 76 s | 45 to 68 s | 30 to 31 s |
| Longest time to first token | 130 to 144 s | 161 to 185 s | 72 to 74 s |

The cost falls on long prompts. The longest wait for a first token is longer
than with the defaults, and requests with 64K or more uncached prompt tokens
still get their first token later than with vLLM: 60 to 83 s against 43 to 44 s
at p90. A prompt of 1M uncached tokens can be passed by shorter ones for about
3.6 minutes (an estimate from the rule at 80 ms per step, not a measurement).
The option has not been measured on the mixed load.

Each key works on its own. The first two need `policy = "prefill_first"` (the
default), and gathered prefill replaces `prefill_delay`: the server refuses the
two together. `serve --print-config` shows the first two under `derived`, with
`auto` for a default and `set` for a value of yours, and
`router_prefill_backlog` under `scheduler`: `true` there means that you turned
it on.

For measurements, see GLM-5.3-Flash's
[performance pages](../../models/glm53f/b200x8/PERFORMANCE.md).

### Where files go

- The build keeps its downloads under `$XDG_CACHE_HOME/inferground/downloads`
  and `inferground serve` keeps its state under `$XDG_CACHE_HOME/inferground`
  (default `~/.cache/inferground`; or pass `--cache-dir`). If your home
  directory is small, set `XDG_CACHE_HOME` to a larger disk for both steps.
- Each start creates a run directory `$TMPDIR/inferground-glm53f-<session>`
  (default `/tmp`) holding the workers' configurations in `configs/` and the
  worker logs (`control/actor-<rank>.stderr`), and a directory
  `/dev/shm/inferground-glm53f-<session>` for the workers' synchronization. The
  run directory is not removed when the server stops. `TMPDIR` must be a local
  file system that is not mounted `noexec`.

## 4. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "glm-5.3-flash", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="glm-5.3-flash",
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
    max_tokens=2048,
)
print(resp.choices[0].message.content)
```

### Images

Up to 8 images per prompt, each given as a data URL in PNG, JPEG or WebP:

```python
import base64

with open("photo.png", "rb") as f:
    url = "data:image/png;base64," + base64.b64encode(f.read()).decode()
resp = client.chat.completions.create(
    model="glm-5.3-flash",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe this image."},
    ]}],
    max_tokens=2048,
)
```

Scale large images down first: several at once can stop the server (see
[Known limitations](#5-known-limitations)). A ninth image in the same prompt is
refused with 400. Video input is not
supported in this release, and remote image URLs are not fetched.

### Tool calling and structured output

Tool calls use the GLM tool-call format (the `glm47` parser); pass `tools` and
`tool_choice` as with the OpenAI API. Structured output accepts
`response_format` with `json_schema` or `json_object`; a regular expression goes
in the top-level `regex` field and an EBNF grammar in `ebnf`, as with SGLang.

For these requests the server computes on the host which tokens each step may
produce, with 4 threads for each GPU (32 in all), or an eighth of the CPUs for
each GPU on a host with fewer than 32. They sleep when no such request is
running. To use fewer, set `[scheduler] grammar_mask_threads` to a value below 4 in
a `--config` file; a larger value has no effect on this model.

### Reasoning content

Reasoning is returned in `reasoning_content`, separate from `content`.
GLM-5.3-Flash always thinks: its chat template starts every reply inside a
`<think>` block and has no switch to turn thinking off, so
`"chat_template_kwargs": {"enable_thinking": false}`, `"reasoning": {"enabled":
false}` and `"reasoning_effort": "none"` change nothing. A request can set how
much the model thinks with `"reasoning_effort": "low"` or `"high"` (also accepted
as `"reasoning": {"effort": ...}` or in `chat_template_kwargs`); any other value,
or none, gives the template's maximum effort. Leave room for the reasoning in
`max_tokens`: a reply cut off inside it has no `content`.

## 5. Known limitations

- **Large images are slow, and too many at once stop the server.** The time to
  encode an image grows much faster than its size: a request with one image of
  1344x1344 pixels has its first token after about 2.3 s, 2016x2016 after 11 s
  and 2800x2240 after 25 s. The images that start together on a GPU are encoded
  one after another, and every running request on all 8 GPUs waits: with one
  image of 2800x2240, 240 running text requests all paused for about 24.5 s. At
  896x896 (about 0.5 s) we saw no extra pause. The server stops when encoding takes
  more than 120 s, or when the images of one request are too large together. In
  our test one request with several images near the largest size stopped it. A
  fix is planned for the next release. Until then:
  - scale images down to about 900x900 or less before you send them, and avoid many
    image requests at once;
  - if you do not need images, or cannot control what clients send, set
    `vision = false` under `[scheduler]`. Requests with an image are then
    refused with 400.
- **Three of testkit's correctness checks do not pass.** Two are about sampled
  first tokens: against vLLM 0.35.0 (`correctness.sampling.reference`) and with
  speculative decoding on and off (`correctness.spec_decode_equiv`), one of the
  four test prompts gives other frequencies. In both engines the probabilities
  for this prompt change with the number of copies computed together. The third
  compares greedy answers with vLLM's (`correctness.greedy_agreement`): they
  differ sooner than the gate allows. See the
  [performance page](../../models/glm53f/b200x8/PERFORMANCE-v2026.12.28.md#6-accuracy-and-correctness).
- **Lower throughput than vLLM with sampling and on a mixed load.** At 256
  concurrent requests, output throughput is 0.86 times vLLM 0.35.0's with
  sampling at temperature 0.7, and 0.83 times on a mix of long documents, tool
  calls and structured output. The first token comes sooner on both. An
  improvement is planned for the next release; see the
  [performance page](../../models/glm53f/b200x8/PERFORMANCE-v2026.12.28.md#5-mixed-load).
- **No long run yet.** The 6-hour soak test has not been run for this model.
- **A long tail of the time to first token under agent load.** With 256
  concurrent agent sessions, the prefix cache on and a host tier of 896 GiB,
  the time to first token was 0.62 s at the median, 8.8 s at p90 and 71 s at
  p99 (mean of two runs). See the
  [option for many long agent sessions](#option-for-many-long-agent-sessions).

## 6. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model glm53f --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/glm53f-smoke
```

See [testkit/README.md](../../testkit/README.md) for the full correctness,
accuracy and stability suites.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `CUDA_VISIBLE_DEVICES is empty` or `IG_NO_CUDA is set` at start | The shell hides the GPUs; unset both, or set `CUDA_VISIBLE_DEVICES` to the eight cards to use |
| `--max-model-len ... exceeds what this model supports (1048576)` | Give at most 1048576 |
| `kernel artifacts in ... have stamp ... but this binary expects ...` | The binary and `inferground-kernels/` come from different builds; rebuild |
| A worker failed | Read `control/actor-<rank>.stderr` in the run directory under `$TMPDIR` |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
