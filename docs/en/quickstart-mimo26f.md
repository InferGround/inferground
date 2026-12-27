# Quick start: MiMo-V2.6-Flash on 8x B200

This guide takes you from a clean host to a running MiMo-V2.6-Flash server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node. MiMo-V2.6-Flash always uses all eight |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md); building needs the CUDA 13.0 toolkit |
| Host memory | At the end of the official throughput test the eight workers held 32.7–33.3 GiB resident in total (two runs); the peak during the test and the front end's own memory were not measured for this release. Without the host KV cache tier (off by default); `--kv-host-cache-size` adds its whole size. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 166 GB, plus about 17 GB for the build: `inferground-kernels/` next to the binary takes about 11 GB, the compiler output in `target/` about 0.8 GB, and the download cache under `~/.cache/inferground/downloads` about 4.6 GB (the Rust crates cargo downloads are not counted) |
| Weights | The MiMo-V2.6-Flash-MOPD checkpoint in Hugging Face format: [XiaomiMiMo/MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD), under the MIT license on its model card. InferGround does not distribute the weights |
| Host libraries | The NVIDIA driver's `libcuda.so.1`, `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`) and the C and C++ runtime libraries (glibc, `libstdc++`, `libgcc_s`); the server needs no CUDA toolkit at run time. The build downloads the rest (torch, NVSHMEM, NCCL and the CUDA 13 runtime libraries) into `inferground-kernels/runtime/` |

The checkpoint also holds vision and audio encoders. This release serves the language
model only: text in, text out.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model mimo26f --hw b200x8
./target/release/inferground info
```

From a clean clone, compiling takes about 3 minutes on a 32-thread host (2 min 48 s to 2 min 59 s in
three builds with an empty `target/`, downloads not counted). The first build also downloads about
4.6 GB of pinned third-party inputs (runtime wheels, upstream kernel images and
InferGround release assets), checks each by SHA-256 and needs network access; a later build
reuses the download cache under `~/.cache/inferground/downloads`. Some inputs are under
NVIDIA's own license terms, which you accept by downloading them. `inferground info` prints the
compiled-in model, hardware profile, CUDA architecture, kernel groups and dependency versions.

- If `nvcc` is not at `/usr/local/cuda/bin/nvcc`, set `IG_NVCC` and `IG_CUDA_LIB_DIR`.
- For an offline build, put the release assets in a directory and pass `--mirror DIR` (or set
  `INFERGROUND_ARTIFACT_MIRROR`) together with `--offline`; see
  [build.md](build.md#third-party-build-inputs).
- When building from a source tarball rather than a git checkout, set `INFERGROUND_GIT_SHA` to
  the 40-digit release commit.

## 3. Serve

```bash
./target/release/inferground serve --model-path /path/to/MiMo-V2.6-Flash-MOPD --port 30000
```

The server listens on `127.0.0.1:30000` by default; use `--port` to change the port,
`--host 0.0.0.0` to accept remote clients and `--api-key KEY` to require a bearer token. The
weights directory can also be given as `INFERGROUND_MODEL_PATH`.

The default configuration is the official one: data-parallel attention on the 8 GPUs with the
routed experts spread over all of them (DP8 + EP8), up to 32 running requests per GPU,
prefill-first scheduling with at most 2,048 prompt tokens per GPU per step, multi-token
prediction (MTP) with the checkpoint's three draft heads, and the prefix cache off. Common
options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `mimo26f` | Name reported by `/v1/models` |
| `--max-model-len` | `1048576` | Longest prompt plus output. With MTP on, a request also needs room for the 4 draft positions a step writes, so prompt plus `max_tokens` may be at most 1,048,572 |
| `--disable-speculative-decoding` | off | Decode one token per step (MTP off) |
| `--max-queued-requests` | `256` | Requests waiting beyond the running ones; more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the server (split evenly over the 8 GPUs, pinned at startup); used only with the prefix cache on. A size such as `512G`, or `auto` (see [below](#prefix-cache-and-host-memory-tier)) |
| `--cache-dir` | `~/.cache/inferground` | The server's state |
| `--config FILE.toml` | none | Override any option above and the `[scheduler]` settings below |

These `[scheduler]` settings can be set in a `--config` file:

| Setting | Default | Meaning |
|---|---|---|
| `prefix_cache` | `false` | Keep finished requests' KV on the GPUs for later requests with the same prefix (see below) |
| `prefill_decode_interval` | `0` | SGLang's `--prefill-decode-interval`: after a step in which any GPU took a piece of a prompt, that many following steps on every GPU take no prompt piece and only decode. `0` never defers a prompt. A value such as `32` can raise throughput when many prompts arrive at once, but with MTP on it makes the first token much slower (on the [mixed-load test](../../models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md#23-mixed-load), TTFT p50 / p90 1.52 / 3.63 s with 32 against 0.064 / 0.089 s with 0, and 4% less throughput). Without MTP, 32 raised mixed-load throughput by 20% at a TTFT p90 of 0.70 s instead of 0.05 s |
| `schedule_policy` | `fcfs` | SGLang's `--schedule-policy`: the order in which a GPU takes its waiting requests. `shortest-prefill-first` takes the request with the fewest prompt tokens that are in no cache tier first, and lets short requests prefill beside a long prompt; it needs the prefix cache (without it the order stays `fcfs`). A long uncached prompt then has no bound on its wait: it runs last while shorter ones keep coming |
| `prefill_delayer_max_delay_passes` | `0` (off) | SGLang's prefill delayer (`--enable-prefill-delayer`, whose default is `30`): a GPU holds a new prompt back until every GPU has one to take, for at most this many steps less one, so that the GPUs prefill in the same steps |
| `prefill_delayer_low_watermark` | `0` (none) | With the delayer: a GPU that has a prompt to take and uses less than this share of its KV memory ends the wait |
| `grammar_mask_threads` | `4` | Host threads for each GPU that compute the masks of allowed tokens for requests with a format constraint or a forced tool call: 32 in all, asleep when no such request is running and not bound to cores. On a host with fewer cores to spare, set a lower value |

`serve --print-config` prints the resolved configuration as JSON and exits.

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

### Prefix cache and host-memory tier

The prefix cache keeps finished requests' KV pages on the GPUs for later requests with the same
prefix. It is off by default; `[scheduler] prefix_cache = true` turns it on. Turn it on when
requests repeat long prefixes: multi-turn chat, a long system prompt or tool list shared by many
requests. It does not help when prompts share nothing (the official throughput test is such a
workload). With it on, the front end sends a request to the GPU that holds the longest matching
prefix when that prefix covers at least 30% of the prompt and the GPUs' loads are not too uneven,
and otherwise to the least-loaded GPU.
Its effect on the mixed-load test was not measured for this release.

Long conversations that come back with longer and longer prompts outgrow the GPUs' KV pool, and the
GPU cache alone has to recompute their earlier turns. `--kv-host-cache-size SIZE` keeps the pages
the GPUs evict in host memory and copies them back when a conversation returns:

- It needs the prefix cache on. With the cache off, or with less than one unit of pages per GPU, the
  tier stays off; `serve --print-config` and the startup log say why.
- The size is the total for the server. Each GPU pins its eighth at startup, so the server becomes
  ready later: about 5 minutes for `1532G` (285 to 317 s measured). A smaller size starts faster.
  Stopping the server also takes longer, while the memory is released.
- Leave room for the server itself and for the rest of the host: the size is pinned and cannot be
  swapped out.

#### Recommended for long agent sessions

When the server mostly runs long agent conversations, start it with a host tier as large as the host allows
(we used `--kv-host-cache-size 1532G`) and this `--config` file:

```toml
[scheduler]
prefix_cache = true
schedule_policy = "shortest-prefill-first"
prefill_decode_interval = 4
host_swa_ratio = 64
```

`host_swa_ratio` is the number of full-attention pages the host tier holds for each unit of sliding-window
pages (default 16); a larger value leaves more room for long prompts.

Measured on 8x B200 with testkit's `perf.agent`: recorded agent sessions, 256 at once, 15 minutes, one run
each. Both runs had the prefix cache, `host_swa_ratio = 64` and the 1,532 GiB host tier; only the order and
the interval differ:

| | `fcfs`, interval 0 (the defaults) | The file above |
|---|---|---|
| Total throughput (prompt, cached included, plus output) | 116,057 tok/s | 275,149 tok/s |
| Output throughput | 929 tok/s | 1,966 tok/s |
| Time to first token p50 / p90, finished requests | 1.11 / 62.9 s | 1.09 / 49.9 s |
| Requests finished / still open at the end | 1,337 / 396 | 2,469 / 281 |

It is not the default because of what it costs elsewhere (prefix cache off, two runs each):

- **Official throughput test:** 13% less output throughput, and the median time to first token doubles
  (5.9 to 11.7 s).
- **Mixed load:** 11% more throughput, but the time to first token at p90 goes from 90 to 234 ms.
- **Long requests can wait a long time.** Shorter ones keep going first, with no limit on the wait.

With either order, when many long prompts arrive at once, some requests can wait about 10 minutes for their
first token. A request starts only when its GPU's KV pool has room for its whole prompt plus its output limit,
so a burst of long prompts fills the pool and the rest wait. In both runs above this happened when several
hundred sessions with long prompts resumed at the same moment. A lower `max_tokens` reserves less.

These runs were made with a development build. The 2026.12.28 release build, which also has a later fix that
keeps a step within its prompt-token budget under this order, read 270,752, 250,797 and 250,734 tok/s with the
same file in three runs, on a par with SGLang (see the
[performance page](../../models/mimo26f/b200x8/PERFORMANCE-v2026.12.28.md#24-long-agent-conversations)).

There is no disk tier for this model: `--kv-disk-cache-dir` is accepted but has no effect, and
`serve --print-config` says so.

### Where files go

- The build keeps its downloads under `$XDG_CACHE_HOME/inferground/downloads` and
  `inferground serve` keeps its state under `$XDG_CACHE_HOME/inferground` (default
  `~/.cache/inferground`; or pass `--cache-dir`). If your home directory is small, set
  `XDG_CACHE_HOME` to a larger disk for both steps.
- Each start creates a run directory `$TMPDIR/inferground-mimo26f-<session id>` (under `/tmp` when
  `TMPDIR` is unset) with the workers' configurations in `configs/`, each worker's log in
  `control/actor-<rank>.stderr` and, when the workers stop, each worker's report in
  `out/rank-<rank>.json`. The server does not delete it; remove old run directories yourself.

## 4. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "mimo26f", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="mimo26f",
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

Images, audio and video are not accepted in this release: a chat request with an image or video
part gets HTTP 400 with the message `this model does not accept image or video input` (on the
Anthropic Messages API, `this model does not accept image or document input`).

### Tool calling, structured output and reasoning

Tool calls use the MiMo tool-call format (the one SGLang reads with `--tool-call-parser mimo`);
pass `tools` and `tool_choice` as with the OpenAI API. Structured output accepts
`response_format` with `json_schema` or `json_object`.

Reasoning is on by default and is returned in `reasoning_content`, separate from `content`.
The chat template turns it off with `enable_thinking`:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "mimo26f", "chat_template_kwargs": {"enable_thinking": false},
        "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

`chat_template_kwargs.enable_thinking` decides when it is given. Otherwise `reasoning_effort` (or
`"reasoning": {"effort": ...}`) only switches reasoning: `"none"` turns it off and any other value
leaves it on, since the MiMo template has no effort levels; `"reasoning": {"enabled": true}` keeps it
on, and `"enabled": false` does not turn it off. On the Anthropic Messages API,
`"thinking": {"type": "enabled"}` turns reasoning on and `{"type": "disabled"}` off; without the field
it stays on, and `budget_tokens` is not used.

## 5. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model mimo26f --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/mimo26f-smoke
```

See [testkit/README.md](../../testkit/README.md) for the full correctness, accuracy and
stability suites.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The server refuses to start its workers | `IG_NO_CUDA` is set, or `CUDA_VISIBLE_DEVICES` is set to an empty value; unset both |
| `requires 8 GPUs` at start | The `hw-b200x8` build refuses to run on fewer GPUs; there is no degraded mode |
| The checkpoint is refused at start | The server checks `config.json` against the MiMo-V2.6-Flash geometry it is built for and names the fields that differ; point `--model-path` at the MiMo-V2.6-Flash-MOPD checkpoint |
| A kernel group or runtime directory is missing at start | `inferground-kernels/` next to the binary is incomplete; rebuild with `./build.sh` |
| `kernel stamp mismatch` | The binary and `inferground-kernels/` come from different builds; rebuild |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
