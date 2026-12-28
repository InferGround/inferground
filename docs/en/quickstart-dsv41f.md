# Quick start: DeepSeek-V4.1-Flash on 8x B200

This guide takes you from a clean host to a running DeepSeek-V4.1-Flash server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md) |
| Host memory | Per host, for the whole server (the eight engine processes and the front end) about 560 GiB (70 GiB per engine process, measured at the 32K and 1M tiers under load) on every tier, the Engram tables being in host memory by default; about 377 GiB (measured) with `[scheduler] engram_gpu_storage = true` and `--max-model-len` up to 32768. Add what the operating system and other processes use, plus 10% headroom. With the prefix cache on and the host KV cache tier turned on (`--kv-host-cache-size`, below; off by default), the tier comes on top of this: with `auto`, half of the host memory free at startup after setting aside 688 GiB (624 GiB reserved for the server, its measured peak of about 560 GiB plus 10%, and 64 GiB more), at most 512 GiB, off below 8 GiB. Pinning it adds about 90 s to startup at 512 GiB |
| Disk | Weights 510 GB (475 GiB in 48 safetensors files); prepared artifacts about 0.55 GB under `~/.cache/inferground`; build inputs about 6.6 GB: `inferground-kernels/` next to the binary about 4 GB (runtime wheels such as torch unpacked, and the kernel packages) and the download cache under `~/.cache/inferground/downloads` about 2.7 GB |
| Weights | One of the two official DeepSeek-V4.1-Flash checkpoints in Hugging Face format, 1017 or 1214 (see [The two checkpoints](#the-two-checkpoints)), each under the MIT license of its model card. Use the tokenizer files of the checkpoint's own repository, which are the same in both: an earlier tokenizer assigns nine added special tokens differently (among them the System and deepseek_image tokens) |
| Host libraries | `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`; the Engram library `inferground-kernels/dsv41f-deps/engram/libd41f_engram_r11.so` links it, and building it needs `python3.12-dev` and the elfutils headers `libdw-dev`); the build downloads the rest into `inferground-kernels/runtime/` |
| Host C++ compiler at run time | `g++` (GCC 13, Ubuntu package `g++`): DeepGEMM compiles some kernels while the runtime artifacts are prepared and when the server starts, with a pinned CUDA 13.2.86 compiler that the build downloads and prepare assembles under the cache directory; no CUDA toolkit is needed on the host. To use a CUDA toolkit of your own instead, set `DS41F_CUDA_HOME` to it (an absolute path with `bin/nvcc` and `include/`) for both prepare and serve: CUDA 13.2.86 gives the same kernels; another CUDA 13 version works but changes DeepGEMM's kernel cache keys, so its kernels are compiled again. Serve checks the compiler and the DeepGEMM headers before it starts any GPU worker and names what is missing |
| FA4 vision attention (a build choice) | The build stops until you choose `--fa4 on` or `--fa4 off` (see [FA4 vision attention](#fa4-vision-attention-on-or-off)). `--fa4 on` needs Python 3.12 (`python3.12` with `venv`) and a C++17 compiler on the build host and downloads about 560 MiB from PyPI, among it NVIDIA's `nvidia-cutlass-dsl` under the NVIDIA Software License Agreement; `--fa4 off` needs neither |
| CUDA toolkit on the build host | Not needed by default: `./build.sh` assembles the CUDA 13.2.86 compiler for the Engram library from the pinned wheels and links it against the host's `libcuda` (the installed driver, or a toolkit's stub). `DS41F_CUDA_HOME` (a CUDA 13.2.86 toolkit) overrides it, and a full CUDA 13.2.86 toolkit at `CUDA_HOME`, `/usr/local/cuda-13.2` or `/usr/local/cuda` is the fallback; see [build.md](build.md#dependency-matrix). The host that only runs the server needs no toolkit |

### The two checkpoints

The same binary serves both checkpoints; there is nothing to choose at build time. They have the same
configuration, tokenizer, tensor names and shapes, and the server renders and tokenizes prompts for both in
the same way. The weight values differ, so expect different answers, and do not carry accuracy or speed
figures over from one to the other.

| Checkpoint | Repository | Revision |
|---|---|---|
| 1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `08c8657f02291e11b6f6b63e0e16014f8e748518` |
| 1214 | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | `1589ebaad349c28fa53ee02584ff0b48c1728522` |

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir /path/to/DeepSeek-V4.1-Flash-1214
```

You choose the checkpoint with `--model-path`: give `prepare` and `serve` the directory of the one you
want. Two things follow the checkpoint:

- **Prepared artifacts.** They are stored under a key made from the weights, so each checkpoint has its own
  (about 0.55 GB each, side by side in the same cache directory). `serve` prepares the missing ones at its
  first start with a checkpoint. If you start it with `--no-auto-prepare`, or on a machine that gets a
  copied cache directory, run `prepare` for that checkpoint first: artifacts prepared for the other one are
  not used, and the server stops and says they are missing.
- **The model name.** Both are served as `deepseek-v4.1-flash` unless you set `--served-model-name`.

What the test kit found on 1214, with the 2026.12.21 build: the smoke suite passed, and GSM8K was level with
DeepInfer on the same weights. The correctness checks we could judge passed, two of them not at the first run:
device-cache hits missed the limit by one prompt in 64 and passed three repeats, and sampling agreed with
DeepInfer once DeepInfer's own cut to the 1,024 most likely tokens was turned off. Two `api` checks fail:

- `api.structured.json_object`: 53 of 150 replies were valid JSON at the check's limit of 256 tokens; the other
  97 were cut off there. With a limit of 2,048 tokens all 150 were valid, the longest at 672 tokens. Leave
  room in `max_tokens` when you ask for a JSON object.
- `api.prompt_lengths`: the mean difference between our top-1 logprobs and DeepInfer's is 0.054, above the
  check's limit of 0.05. The first token agreed at all 7 prompt lengths, and the top-1 token at every
  position compared.

With the 2026.12.28 build, all 12 correctness checks we could judge passed at the first run, those two among
them. GSM8K and the `api` checks were not run again on 1214.

Logprobs of the chosen tokens, and logprobs on cache hits, have not been compared with another engine on 1214.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model dsv41f --hw b200x8 --fa4 on   # or --fa4 off: see below
./target/release/inferground info
```

From a clean clone, compiling takes about 9.5 minutes on a 32-thread host
(about 17 minutes on 2 cores). The first build also downloads about 2.7 GB of
pinned third-party inputs (runtime wheels, upstream kernel images and
InferGround release assets), checks each by SHA-256 and needs network access;
how long that takes depends on your connection, and a later build reuses the
download cache under `~/.cache/inferground/downloads`; see [build.md](build.md#third-party-build-inputs) for offline builds.
Some inputs are under NVIDIA's own license terms, which you accept by
downloading them. `inferground info` prints
the compiled-in model, hardware profile, CUDA architecture and dependency
versions. To build in Docker instead (`docker build --build-arg MODEL=dsv41f
--build-arg INFERGROUND_GIT_SHA=$(git rev-parse HEAD) .`), see
[build.md](build.md#docker); the image does not include FA4.

### FA4 vision attention: on or off

The build stops, before it downloads anything, until you choose `--fa4 on` or
`--fa4 off` (for CI, `INFERGROUND_FA4=on` or `off` in the environment; `--fa4`
wins).

- `--fa4 on` downloads `nvidia-cutlass-dsl` and its `nvidia-cutlass-dsl-libs-*`
  wheels from PyPI to generate DeepInfer's FA4 vision attention kernels on your
  machine. That software is licensed by NVIDIA under the NVIDIA Software License
  Agreement, not under Apache-2.0 (the text is the `LICENSE` file of those
  wheels, also on [PyPI](https://pypi.org/project/nvidia-cutlass-dsl/4.8.0/));
  building with `--fa4 on` means you accept those terms, and the build prints a
  line saying so before its first download. The generated library, the CuTe DSL
  runtime and the downloaded wheels (`inferground-kernels/fa4/`,
  `inferground-sources/fa4-wheels/`) must not be redistributed: remove them before
  you pass on your build directory or an image made from it. It needs Python 3.12
  and a C++17 compiler, no GPU and no CUDA toolkit; it downloads about 560 MiB
  and adds about 40 s to the build once the wheels are downloaded.
- `--fa4 off` downloads and runs none of this. The vision tower then uses the
  built-in attention: measured on 8x B200, about 12 times slower per image (a
  1344-pixel image in 6.1 s against 0.48 s), and mixed image and text throughput
  about 0.43 of `--fa4 on` (1,577 against 3,652 output tokens/s, 256 concurrent
  requests). Text-only requests are not affected.

## 3. Prepare runtime artifacts (optional)

`inferground serve` prepares missing artifacts automatically on first start.
To do it ahead of time, for example while another job is using the GPUs:

```bash
./target/release/inferground prepare --model-path /path/to/DeepSeek-V4.1-Flash
```

This reads the weights (never writes to them) and compiles the DeepGEMM and
DeepEP kernels the server needs (about 800 JIT instances, one `nvcc` per two
CPU threads, at most 32 at a time) into
`~/.cache/inferground/artifacts/dsv41f/b200x8/`. It takes about 2 minutes on a
32-thread host and about 0.55 GB of disk. A second run only verifies
checksums.

If you use both checkpoints, prepare each one. `--plan` builds nothing and shows whether a checkpoint's
artifacts are there (`ok`) or `missing`:

```bash
./target/release/inferground prepare --model-path /path/to/DeepSeek-V4.1-Flash-1017
./target/release/inferground prepare --model-path /path/to/DeepSeek-V4.1-Flash-1214
./target/release/inferground prepare --model-path /path/to/DeepSeek-V4.1-Flash-1214 --plan
```

## 4. Serve

```bash
./target/release/inferground serve --model-path /path/to/DeepSeek-V4.1-Flash --port 30000
```

The server binds to `127.0.0.1` by default; add `--host 0.0.0.0` to accept
remote clients and `--api-key KEY` to require a bearer token.

The default configuration is the official one, which the
[performance page](../../models/dsv41f/b200x8/PERFORMANCE-v2026.12.7.md) measures:

- DSpark speculative decoding with draft block 5;
- packed prefill of 65,536 tokens per step;
- the 1M context tier (`--max-model-len 1048576`);
- the prefix cache off, and the host-memory and disk KV cache tiers with it;
- the Engram tables in host memory;
- image input on;
- non-deterministic numerics (`deterministic = false`).

It is compiled into the binary from
[`defaults/b200x8.toml`](../../models/dsv41f/b200x8/dsv41f-serve/defaults/b200x8.toml),
which explains every key. To see the configuration a launch will use, add
`--print-config`. It prints the resolved values as JSON (built-in defaults,
then your `--config` file, environment and options) and exits without
starting the server:

```bash
./target/release/inferground serve --model-path /path/to/DeepSeek-V4.1-Flash --print-config
```

Common options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `deepseek-v4.1-flash` | Name reported by `/v1/models` |
| `--max-model-len` | `1048576` | Longest prompt plus output; selects the context tier (16384, 32768, 131072 or 1048576). On the 131072 and 1048576 tiers, a request whose prompt plus output stays within 32768 tokens runs on the 32K tier's geometry. While a longer request is decoding, the GPU it runs on takes every decode step with the long geometry, without CUDA graphs, and under load a long prompt's prefill waits one decode step per 2048 of its rows. Each GPU holds one full-length 1048576-token request at a time, or shorter long requests of about the same total (`[scheduler] long_kv_requests` raises this). The Engram tables are in host memory on every tier by default (`[scheduler] engram_gpu_storage = true` keeps them on the GPU on 16384 and 32768; `DS41F_R11_ENGRAM_GPU_STORAGE=force` on every tier). |
| `--max-queued-requests` | `1024` | Queue bound; requests beyond it get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier behind the prefix cache, total for the deployment (split across the 8 ranks, in pinned memory); in effect only with `prefix_cache_mb` above 0. Off by default; a size (for example `64G`) or `auto` turns it on. `auto`: half of the host memory free at startup after setting aside 688 GiB (624 GiB reserved for the server, its measured peak of about 560 GiB plus 10%, and 64 GiB more), at most 512 GiB, off below 8 GiB. Measured at 512 GiB on one B200 host with 2 TB of memory, most of it page cache: startup about 90 s longer (pinning; each rank's `HOST_TIER` log line gives its `pin_ms`), and official-benchmark throughput 6.0% below the prefix cache off, where the prefix cache alone was 2.6% below it (each against the cache off in the same window), because the kernel keeps compacting memory around the pinned pages. A smaller size shortens startup, but 328 GB showed the same compaction. Prefixes the GPU cache evicts move here and are loaded back on a hit. A hit here is copied back to the GPU before the request's prefill, and a prefix found on the disk tier is first read into host memory while the request is admitted (cancelled after 30 s, when the request recomputes its prompt); neither wait overlaps serving, and since the eight GPUs step together, every GPU's decode waits with it. `--print-config` shows the size in use (`kv_host_cache_bytes`, `kv_host_cache_source`) and the tiers built (`cache_tiers`) |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier: an absolute directory shared by the 8 ranks, and its size, which the files can pass for a short time, so [leave room](cache.md#turning-the-tiers-on). Needs the prefix cache and the host tier (`--kv-host-cache-size`, off by default); without either the server warns, leaves the disk tier off and starts (`--print-config` gives the reason, `cache_tiers.disk_off_reason`). Cached prefixes survive a restart; files written by another build or other weights are never read. `/flush_cache` does not clear it: delete the directory with the server stopped |
| `--config FILE.toml` | none | Override any option above |
| `[scheduler] prefix_cache_mb` (in the `--config` file) | `0` (off) | Cross-request prefix cache: GPU memory per GPU in MiB, at most 16384. Off by default. It pays off when requests share long prefixes (multi-turn chat, a common system prompt, questions about the same document): with it on, a finished request's output is cached too, up to its last 128-token boundary, so the next turn of a conversation hits past the previous prompt. When prompts share nothing, it only costs: with `prefix_cache_mb = 1024` and no host tier, official-benchmark throughput was 2.6% lower than with the cache off (three server starts each, alternated on one host); on a mixed load of short chat requests the cost was larger and the time to first token less even (a higher p99). See [Known limitations](../../CHANGELOG.md#known-limitations) |
| `[scheduler] persistent_jit` (in the `--config` file) | `true` | Kernels serve compiles on the fly (a rare request shape compiles once, about 40 s, while all 8 GPUs wait) are kept in `dsv41f/serve-jit/` under the cache directory (`--cache-dir`, default `~/.cache/inferground`) and loaded at the next start before the server is ready. The directory only grows, to about 100 MB at most. If it is not writable, serve warns and uses the launch's temporary directory. `false`: nothing is kept; on-the-fly compiles are deleted at shutdown and repeat after every restart |
| `[scheduler] vision` (in the `--config` file) | `true` | Image input, on by default: chat requests may carry PNG, JPEG or WebP images; each GPU loads the vision tower when it gets its first image (about 0.35 GiB more memory there, and that first request takes about 1.4-1.6 s); requests with images use the prefix cache for their text before the first image. `false` serves text only (image parts get 400) and, with `--max-model-len` 32768 or less and the prefix cache off, gives the larger 46080 MiB pool |
| `[scheduler] alloc_pool_mb` (in the `--config` file) | `0` (auto) | Device allocation pool per GPU, in MiB. `0` picks it at start from `--max-model-len`, the prefix cache and image input; 46080 with `--max-model-len` set to 32768 or less and the prefix cache and `vision` off, 40960 otherwise, the default 1048576 included. A value you set is used as is; only 40960 and 46080 are tested, and other values log a warning (a larger pool can run out of memory and leaves less room for long requests). `--print-config` shows the value in use as `derived.alloc_pool_mb`, with where it came from (`alloc_pool_mb_source`) and why (`alloc_pool_mb_basis`). On the default launch only (1M, the prefix cache and the pool at their defaults, `vision` on) the pool also keeps up to 20480 MiB of large prefill blocks beyond its size, which removes a stall at the end of long prefills; `DS41F_ALLOC_POOL_KEEP_HOT_MB=0` in the environment turns this off, and `derived.alloc_pool_keep_hot_mb` shows the value in use |
| `[scheduler] long_kv_requests` (in the `--config` file) | `1` | Above the 32K tier: full-length requests of the tier that each GPU's KV cache holds beside its short requests; shorter long requests share that room. At least 1; each one more takes the KV memory of one full-length request (about 4.2 GiB per GPU at 1048576) |
| `[scheduler] long_prefill_interval` (in the `--config` file) | `0` | Above the 32K tier: while other requests decode, decode steps per 2048 rows of a long prompt's prefill (as DeepSeek-V4-Pro's key; `1` matches Pro's pace of 4 decode steps per 8192-row block): one step after each 2048-row chunk on the 1048576 tier, eight after each 16384-row chunk on 131072. `0`, the default: no wait, the long prompt's chunks are scheduled like any other prompt's. A positive value gives short prompts their first token sooner while long prompts wait longer, and lowers the total throughput: in a long multi-turn conversation load at 256 concurrent, the total throughput was 0.89 of SGLang's at `1` and 1.01 at `0` |
| `[scheduler] cache_branch_snapshot` (in the `--config` file) | `true` | With the prefix cache on: a prompt that shares the start of an earlier prompt (a system prompt and tools) and then differs is cached both where the two differ and at its own end, so a new conversation with the same start reuses that part. `false`: only at its own end |
| `[scheduler] alloc_pool_geometric_min_mb` (in the `--config` file) | `1` | Where the size classes of the device allocation pool start, in MiB (1 to 64). Prompts of varying length then reuse pooled buffers instead of allocating new ones for each length, which would stall all 8 GPUs. `64` restores the engine's own classes |
| `[scheduler] short_prompt_max` (in the `--config` file) | `2048` | Prompts of up to this many tokens are prefilled in one step instead of two, which shortens their time to first token under mixed load (at most 8192). `0` turns it off |
| `[scheduler] producer_after_tail` (in the `--config` file) | `true` | When a prefill step finishes and prompts are still waiting to start, one more prefill step runs right away instead of in the next scheduling round. `false` turns it off |

The three mixed-load switches above are on by default. To turn them all off,
put this in the `--config` file:

```toml
[scheduler]
alloc_pool_geometric_min_mb = 64
short_prompt_max = 0
producer_after_tail = false
```

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

### Request routing

`inferground serve` places each request on one of the eight GPUs with a cache-aware router.
By default it follows prompt prefixes only when the prefix cache is on:

| Prefix cache | `router_cache_threshold` | Behaviour |
|---|---|---|
| off (`prefix_cache_mb = 0`, the default) | `1.0` | No prefix affinity: each request goes to the GPU with the fewest requests in flight |
| on (`prefix_cache_mb > 0`) | `0.5` | Prefix affinity: a request goes to the GPU that recently served the longest match of its prompt, when that match covers more than half of the prompt |

With the cache off there is nothing to reuse, and affinity would only pile requests onto one GPU.
With the cache on, each GPU caches only the prefixes of the requests it served, so without affinity a
prompt seen before hits only when it lands on that GPU again, about one time in eight: sending 64
prompts and then the same 64 again hit on 7 of the 64 repeats at `1.0` and on all 64 at `0.5`.
Whatever the prefix cache setting, a request goes to the least-loaded GPU once the GPUs' loads differ by
32 requests or by a factor of 1.1 (`router_balance_abs_threshold`, `router_balance_rel_threshold`).
Below that, a request whose prefix a GPU holds goes to that GPU even when it is busy: sent to another GPU,
it would recompute its whole prefix.

Image requests (image input is on by default) work with any threshold. An earlier build could stop the
server when prefix affinity (a value below 1.0) let the GPUs that do not hold a shared prefix queue their
image requests and encode them all in one step; this is fixed, and a mixed text-and-image load with the
cache on at `0.5` passes. The cost of `0.5` is on a load where every request shares one prefix: there
`1.0` spreads that prefix over all eight GPUs and hits more. 256 GSM8K 5-shot prompts at 256 concurrent
with `prefix_cache_mb = 1024`, two runs each, hit on 248 and 247 requests (126,976 and 126,464 tokens) at
`1.0` against 226 and 189 requests (115,968 and 97,024 tokens) at `0.5`. For such a load, set
`router_cache_threshold = 1.0` (below).

To choose the threshold yourself, set it in the `[scheduler]` table of the `--config` file. Your value
applies with the cache on or off:

```toml
[scheduler]
router_cache_threshold = 0.7
```

`inferground serve --print-config` prints the resolved value and where it came from
(`router.cache_threshold`, and `router.cache_threshold_source`: `default`, `derived` or `user`).

### Packed prefill steps

Each GPU packs the prompts of several requests into one prefill step. DeepGEMM's Mega mHC kernel
splits its hidden reduction into a number of parts it picks from the row count of the call: 40 up to
192 rows, then 27, 20 and 16. The parts are added in a different order for each count, so a prompt
that shared a large prefill step could get a slightly different first-token distribution than when
served alone. Prefix affinity makes such steps common with the prefix cache on: many requests for one
prompt go to the same GPU and are prefilled together. Sending each of four prompts 2000 times at
temperature 1 with the prefix cache and affinity on, one prompt's two most likely first tokens came
out at 0.63 and 0.30; with affinity off, where the steps stay small, at 0.44 and 0.49.

By default every Mega mHC call uses 40 splits, the count DeepGEMM itself picks for calls of up to 192
rows. Decode steps and prefill steps of up to 192 rows keep the count they had; a larger prefill step
gives each row the same split count as a step of its own, and the prompt above then samples 0.44 and
0.49 with affinity on as well. The cost is in large prefill steps only. Measured per call on 8x B200:

| Rows in the call | DeepGEMM's choice | 40 splits |
|---|---|---|
| 512 | 25.6 µs (16 splits) | 26.0 µs |
| 2048 | 61.6 µs (16 splits) | 69.6 µs |
| 8192 | 189.1 µs (16 splits) | 228.7 µs |

A prefill step makes about 80 such calls (two per layer), so a step of 8192 rows takes about 3 ms
longer (estimated from the attention-side call above). On the official throughput test (512 requests
of 8,192 prompt and 1,024 output tokens, the default launch with the prefix cache off), two launches
with 40 splits and two with DeepGEMM's choice, alternated, gave 24,785 and 24,760 output tokens/s on
the second pass of each launch: +0.1%, inside the spread between launches of the same setting (2.1%
and 3.3%). Prefill took 2.3% longer per prompt token (15.68 against 15.32 µs); the median time to
first token was 1.73 s against 1.76 s.

`DS41F_MEGA_MHC_FIXED_SPLITS=off` in the environment of `inferground serve` keeps DeepGEMM's per-call
choice; `DS41F_MEGA_MHC_FIXED_SPLITS=<n>` (1 to 64) sets another count. Each GPU prints its setting at
start, for example `DS41F-MEGA-MHC-SPLITS rank=0 splits=40 source=default`. A smaller dependence on the
row count remains in a cuBLASLt GEMM whose algorithm also changes with the row count; it moves
first-token distributions much less.

## 5. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
    temperature=0.6,
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

### Anthropic Python SDK

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:30000", api_key="unused")
msg = client.messages.create(
    model="deepseek-v4.1-flash",
    max_tokens=512,
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
)
print(msg.content[0].text)
```

### Tool calling and structured output

Tool calls use the DeepSeek-V4 tool-call format (deepseekv4 parser); pass `tools` and `tool_choice` as with the
OpenAI API. Structured output accepts `response_format` with `json_schema`
or `json_object`; a regular expression goes in the top-level `regex` field
and an EBNF grammar in `ebnf`, as with SGLang.

You can ask for logprobs together with structured output. A token that the
constraint does not allow is reported with the lowest finite 32-bit value,
about -3.4e38. **In releases up to 2026.12.24 such a request can stop the
server**: do not combine the two there, and upgrade (see the
[changelog](../../CHANGELOG.md)).

### Streaming with `ignore_eos`

With `"ignore_eos": true` the model keeps generating after its answer is
complete, and what it generates then can be a long run of end-of-sequence
tokens. They count as output tokens but have no text, so a streamed response
sends no event until the next visible text. In our official throughput load on
the 1214 checkpoint, 2 of the 512 requests went about 9 s without an event for
this reason. If your client times out on such a silence, or measures the time
between events, send `"skip_special_tokens": false`: the tokens then appear in
the text. Requests without `ignore_eos` end at the first such token and are not
affected.

### Reasoning content

Reasoning is returned in `reasoning_content`, separate from `content`.
Thinking is off by default: as in the chat mode of the checkpoint's own
encoder, the prompt closes the thinking block right away. Choose it per
request:

| Request field | Thinking |
|---|---|
| none of the fields below | off |
| `"chat_template_kwargs": {"thinking": true}` | on |
| `"chat_template_kwargs": {"thinking": false}` | off |
| `"reasoning_effort"` (or `"reasoning": {"effort": ...}`) other than `"none"`, for example `"high"` | on |
| `"reasoning_effort": "none"` | off |
| `"reasoning": {"enabled": true}` | on |

- `chat_template_kwargs.thinking` wins over the other fields.
- `"reasoning": {"enabled": false}` and `chat_template_kwargs.enable_thinking`
  change nothing on this model: thinking stays at the default, off.

With thinking on, the prompt opens with `Reasoning Effort: N (range 1-100,
the higher the value, the more thorough the reasoning)`, as the checkpoint's
own encoder writes it. With thinking off, the effort is not written anywhere.
The effort comes from `reasoning_effort` (or `reasoning.effort`), or else from
`chat_template_kwargs.reasoning_effort`:

| Effort | N |
|---|---|
| `"low"` | 50 |
| `"high"`, `"xhigh"` | 75 |
| `"max"` | 100 |
| a number from 0 to 0.99, for example `0.3` | the number times 100, rounded half to even, at least 1 (`0.3` gives 30) |
| none given, for example only `"chat_template_kwargs": {"thinking": true}` | 75 |
| `"minimal"`, `"medium"`, or any other number, integers included (`50` gives 75) | 75 |

A string that is neither one of the tiers above, `"none"`, nor a number is
rejected.

### Image input

Image input is on by default (`[scheduler] vision = false` in a `--config` file turns it
off); images are sent as base64 data URLs:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$(base64 -w0 cat.png)"'"}},
        {"type": "text", "text": "What is in this picture?"}]}]}'
```

The first image request a GPU receives also loads the vision tower; measured end to end it
took about 1.4-1.6 s.

Supported image formats and limits: PNG, JPEG and WebP (decoded as Pillow 11.3.0 decodes
them, with the libjpeg-turbo and libwebp versions it bundles; an animated WebP gives its
first frame).
Data URLs only (the server does not fetch remote URLs), at most 32 MiB encoded and
64 Mi pixels decoded per image (larger images get 400; the reference engine has no pixel
limit). The images of one request may take at most 216 MiB together, counted after
resizing at three bytes per pixel, which is room for at least 41 images of the largest
size. A request over that gets 400. EXIF orientation is not applied, as the reference
engine does not apply it.

**Many large images in one request pause the other requests.** While the images of a
request are encoded, every running request on all 8 GPUs waits, about 0.25 s for each
large image. With 240 text requests running, the longest pause was 0.7 s for one image of
1344x1344, 2.3 and 2.9 s for eight in two runs, and 9.4 s for 36. 2026.12.28 does the same
(9.2 s for 36). The server goes on and no request fails. An
improvement is planned for the next release; until then, limit the number of images in a
request if you control the clients.

## 6. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model dsv41f --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/dsv41f-smoke
```

The smoke suite takes about 10 minutes. See [testkit/README.md](../../testkit/README.md)
for the full correctness, accuracy and stability suites.

## Known deviations from the reference

InferGround renders DeepSeek-V4.1-Flash prompts as the encoder shipped in the
checkpoints' repositories does (`encoding/encoding.py`; 1017 and 1214 render the
same text). For both checkpoints it tokenizes the prompt by the rule 1214's
encoder added: a special token's spelling inside a message is plain text, not
the special token. SGLang (0.5.22 and later builds we checked) still
renders as an earlier revision of that encoder, so the two differ in two cases:

- A user message holding only tool results does not start a new turn. With
  thinking on and no `tools` in the request, the reasoning of the current
  turn's earlier assistant messages (before their tool calls) stays in the
  prompt; SGLang drops it. Requests that include `tools` render the same in
  both.
- Images are collected after tool results are sorted into call order, so the
  image list follows the placeholders in the prompt. When parallel tool
  results arrive out of call order and carry images, SGLang's image list is in
  a different order.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `requires 8 GPUs` at start | The `hw-b200x8` build refuses to run on fewer GPUs; there is no degraded mode |
| `artifact checksum mismatch` | A cached artifact is damaged; it is rebuilt automatically, otherwise delete the directory printed in the error |
| `kernel stamp mismatch` | The binary and `inferground-kernels/` come from different builds; rebuild |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
