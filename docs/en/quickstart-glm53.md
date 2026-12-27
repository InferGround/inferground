# Quick start: GLM-5.3 on 8x B200

This guide takes you from a clean host to a running GLM-5.3 server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md) |
| CUDA toolkit on the host | Not needed at run time: the install ships placeholder `nvcc` and `cuobjdump`, answered by the compiler guard built into inferground (building still needs the toolkit, see [build.md](build.md)) |
| Host memory | About 53 GiB resident for the whole server (the front end and its eight engine processes) at its peak, during startup, with the default configuration and under the official throughput test (measured before the host KV cache tier was added); the host's used memory rose by up to 61 GiB. The host KV cache tier is off by default; with `--kv-host-cache-size auto` it takes half of the host memory free at startup after setting aside 128 GiB (64 GiB for the server and 64 GiB more), at most 512 GiB (pinned at startup; off below 8 GiB), and pinning makes startup 1 to 3 minutes longer; a size such as `64G` takes that much. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 756 GB; prepared artifacts a few kilobytes under `~/.cache/inferground`; build inputs about 16 GB: `inferground-kernels/` next to the binary about 11.5 GB (runtime wheels such as torch unpacked, and the kernel packages) and the download cache under `~/.cache/inferground/downloads` about 4.5 GB |
| Weights | Official GLM-5.3 checkpoint in Hugging Face format: [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3), under the license on its model card |
| Host libraries | `libpython3.12` (`libpython3.12.so.1.0`, Ubuntu package `libpython3.12t64`) and `libgomp1`; the build downloads the rest (torch, NVSHMEM, NCCL) into `inferground-kernels/runtime/` |

### Run-time host prerequisites

Host prerequisites: the NVIDIA driver (`libcuda.so.1`) and the system
`libpython3.12`; no CUDA toolkit is needed. The CUDA runtime the server uses
(`libcudart.so.13`) comes from the pinned wheel the build unpacks into
`inferground-kernels/runtime/`, and the binary finds it there through its
RPATH. `inferground-kernels/` also carries placeholder `nvcc` and `cuobjdump`
executables, answered by the compiler guard built into inferground, so nothing
is compiled when the server starts. This was validated on a host with only
the driver installed and `LD_LIBRARY_PATH`, `LD_PRELOAD` and `CUDA_HOME`
unset.

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model glm53 --hw b200x8
./target/release/inferground info
```

From a clean clone, compiling takes about 4.5 minutes on a 32-thread host
(about 8 minutes on 2 cores). The first build also downloads about 4.5 GB of
pinned third-party inputs (runtime wheels, upstream kernel images and
InferGround release assets), checks each by SHA-256 and needs network access;
how long that takes depends on your connection, and a later build reuses the
download cache under `~/.cache/inferground/downloads`; see [build.md](build.md#third-party-build-inputs) for offline builds.
Some inputs are under NVIDIA's own license terms, which you accept by
downloading them. One kernel library, `libfmha.so` of the sparse-MLA attention,
is compiled on your host rather than downloaded: the build fetches the pinned
`flashinfer-python` 0.7.1 wheel from PyPI and compiles the module with CUDA 13.0
(`nvcc` must report V13.0.88; set `INFERGROUND_NATIVE_CUDA_HOME` or `CUDA_HOME` to
that toolkit) and your C++ compiler, about 2 minutes, then checks its device
code against the pinned digest. Recommended: GCC 13.3. Other GCC versions print a
warning; if the compiled GPU code does not match the validated build, the build
stops with a "device digest" error and installs nothing (rebuild with GCC 13.3). `inferground info` prints
the compiled-in model, hardware profile, CUDA architecture and dependency
versions. To build in Docker instead (`docker build --build-arg MODEL=glm53
--build-arg INFERGROUND_GIT_SHA=$(git rev-parse HEAD) .`), see
[build.md](build.md#docker).

## 3. Prepare runtime artifacts (optional)

`inferground serve` prepares missing artifacts automatically on first start.
To do it ahead of time, for example while another job is using the GPUs:

```bash
./target/release/inferground prepare --model-path /path/to/GLM-5.3
```

This reads the weights (never writes to them) and records what it checked in
a manifest under `~/.cache/inferground/artifacts/glm53/b200x8/`. This release has
no runtime artifacts to derive for this model, so it takes under a second and a
few kilobytes of disk.

## 4. Serve

```bash
./target/release/inferground serve --model-path /path/to/GLM-5.3 --port 30000
```

The server binds to `127.0.0.1` by default; add `--host 0.0.0.0` to accept
remote clients and `--api-key KEY` to require a bearer token. The default
configuration is the official one: Multi-token prediction with 3 draft tokens plus lookup drafts, prefill-first scheduling, 4096 batch rows. Common options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `glm-5.3` | Name reported by `/v1/models` |
| `--max-model-len` | `1048576` | Longest prompt plus output. With MTP drafts on (the default) a request also reserves 4 positions past its output, so `prompt + max_tokens` can be at most 1,048,572; a longer request gets HTTP 400 naming the longest prompt that fits |
| `--max-queued-requests` | `256` | Requests waiting beyond the running ones (32 per GPU); more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the deployment (split across the 8 GPUs, pinned at startup); used only with the prefix cache on (see below). A size such as `64G`, or `auto`: half of the free host memory left after 128 GiB, at most 512 GiB. `serve --print-config` shows the size and where it came from. Every GPU pins its share before the server reports ready: in our runs 512 GiB added 1 to 3 minutes to startup, 1,536 GiB 2 to 13 minutes (see [PERFORMANCE-v2026.12.14.md](../../models/glm53/b200x8/PERFORMANCE-v2026.12.14.md), 2.2); with the tier on, official throughput is 1.9% lower (see [PERFORMANCE-v2026.12.7.md](../../models/glm53/b200x8/PERFORMANCE-v2026.12.7.md)) |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier, so it needs `--kv-host-cache-size` too (the server warns and leaves the disk tier off without it): an absolute directory shared by the 8 GPUs, and the total size of its files, which they can pass for a short time, so [leave room](cache.md#turning-the-tiers-on). Keep one directory per set of weights |
| `--config FILE.toml` | none | Override any option above |

The prefix cache (reuse of the KV cache of an earlier request's prompt) is off
by default: under high
concurrency the GPU memory goes to running requests, and chat or batch traffic
rarely repeats a long prefix. Turn it on with `prefix_cache = true` under
`[scheduler]` in a `--config` file when requests share long prefixes
(multi-turn conversations, a long common system prompt or document, agents
that resend their history): a request then skips the prefill of the whole
128-token pages it shares with an earlier one. With no hits it costs at most
0.3% of official throughput, within the run-to-run spread; on the mixed
load's soak phase (long documents, tools, structured output; 256 concurrent) it
raised output throughput by 15% and cut TTFT p90 by a third; on its greedy phase it moved within 1% (see
PERFORMANCE-v2026.12.7.md, mixed load). Cached pages use GPU memory that running requests
are not using and are evicted when they need it; with the host tier on as well,
official throughput is 1.9% lower (above). The host-memory and disk tiers above
extend it and need it on; `serve --print-config` shows all three under
`cache_tiers`.

With the prefix cache on, three settings default to what long multi-turn
conversations need: the waiting requests with the least uncached prompt are
prefilled first (`shortest_prefill_first`), the host tier takes pages when the
GPU evicts them and the steps run on while they copy
(`host_cache_write_policy = "write_back_async"`, with the host tier on and the
disk tier off), and each GPU's KV pool holds
1,146,880 tokens (about 3.1 GiB of GPU memory more than without the prefix
cache). On prompts that share nothing they cost 0.9% of output throughput and
1.8% of the time per output token. Set a key to change one of them; `serve
--print-config` shows the pool and the prefill order in effect under
`derived`, and the write policy under `cache_tiers`. Without the prefix cache
shortest prefill first does not apply, even when `shortest_prefill_first =
true` is written: the server starts, and `derived` shows it off. Under shortest
prefill first a steady stream of short prompts can hold a longer one back
without end; `shortest_prefill_aging_factor` (SGLang's
`--shortest-prefill-aging-factor`; default 0, no aging) bounds that wait: for
the order, a waiting request's uncached prompt counts as shorter by the factor
times the prompt tokens its GPU has prefilled since it arrived. A factor above
0 needs shortest prefill first in effect. `shortest_prefill_aging_grace_tokens`
(default 0) holds the aging back until the GPU has prefilled that many prompt
tokens since the request arrived, so that the order stays shortest first for
all but the requests that have waited longest; a grace above 0 needs a factor
above 0. The write-back
policy applies only with the host tier (`--kv-host-cache-size`) on and the disk
tier (`--kv-disk-cache-dir`) off; the default stays write-through otherwise, so
that the disk tier holds every cached page across a restart. With a write-back
policy written and the disk tier on, a page reaches the disk only after the GPU
evicts it.

For loads of long multi-turn conversations, four more keys hold back the
prefill of long prompts so that decoding runs between them. They are off by
default; this turns them on:

```toml
[scheduler]
prefix_cache = true
prefill_decode_interval = 32
prefill_interval_long_prompt = 16384
prefill_interval_min_decode = 2
prefill_interval_fill = 75
```

`prefill_decode_interval` is the number of decode passes between two prefill
steps that run long prompts. With `prefill_interval_long_prompt` only prompts
longer than that many tokens (their cached prefix included) wait for it;
shorter ones prefill at once. With `prefill_interval_min_decode` it holds
prefill only while the GPUs decode at least that many requests each on
average, so a long prompt that arrives while few requests decode is not held
for them. With `prefill_interval_fill` a prefill step that the waiting prompts
fill to that percent of the GPUs' prefill rows does not wait. Each of the last
three needs `prefill_decode_interval`; `serve --print-config` shows all four
under `scheduler`.

On an agentic multi-turn load (256 concurrent conversations whose prompts grow
turn by turn up to about a million tokens, with the prefix cache and a
1,536 GiB host tier on; 8x B200, the first 13 minutes, two runs) they raise
total throughput from 188,174 tokens/s with the defaults to 246,409-247,737.
Measured again for 2026.12.28 on the other node with a 30-minute window: from
174,217 to 214,219 tokens/s, 1.14 and 1.40 times SGLang's; each user gets tokens
at 0.81 and 1.14 times SGLang's speed. These replace the ratios this page gave
before (see the [corrections](../../CHANGELOG.md#corrections); SGLang was run
once). In the 13-minute runs, the time
between tokens at p90 falls from 109 ms to 34-35 ms (median 32 to 24-25 ms),
and the time to first token at p90 over all requests from 87 s to 53-57 s.
The costs, from the same runs:

- prompts with more than 32,768 uncached tokens get their first token later:
  median 11.4 s to 18.1-22.4 s, p90 28 s to 71-83 s;
- prompts with at most 2,048 uncached tokens start 0.8-1.4 s later at the
  median (1.8 s to 2.6-3.2 s);
- the slowest decode steps are slower: p99 38 ms to 79-88 ms;
- on a separate test with 16 requests decoding, a new 106,000-token prompt got
  its first token about 20 s later.

The official method is not affected: with the four keys on, output throughput
is 0.997 of the default's with its 8,192-token prompts and 0.998 with
32,768-token prompts.

New prompts are not held back while other GPUs still decode (no
`[scheduler] prefill_delay`, the default since 2026.12.7): in two A/B rounds on
8x B200, against the earlier default of 30, it cut the median time to first token
at 16 concurrent clients from 593 ms to 70 ms and at 64 from 274 ms to 84 ms, with
the official throughput unchanged (-0.1%) and the time per output token about 6%
higher. `prefill_delay = 30` in a `--config` file brings back the earlier
behaviour: slower first tokens under load, about 6% faster tokens after them,
the same total throughput.

The eight GPUs start their prompts in the same prefill steps
(`[scheduler] aligned_prefill`, on by default after 2026.12.7): on every other
prefill step each GPU takes the prompts it has not started before the ones it
is partway through, so the cheap first rows of new prompts fall on the same
steps everywhere and no GPU waits on another's long-context rows. On 8x B200
it raised official throughput by 0.8% (alternated runs, see
[changes since 2026.12.7](../../models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)),
with greedy outputs bitwise identical.
`aligned_prefill = false` turns it off.

Aligned prompts and mixed steps (`[scheduler] mixed_steps`, on by default:
decoding requests take part in the prefill steps) belong to `policy =
"prefill_first"`, the default. With `policy = "compatible"` both are off, even
when `true` is written: the server starts, and `serve --print-config` shows
them off under `derived`.

The MoE layers of verify steps run DeepGEMM's Mega MoE kernel, which does the
expert-parallel exchange, both expert GEMMs and SwiGLU in one kernel (on by
default since 2026.12.14). On 8x B200 it raised official throughput by 5.8%
(alternated runs, see
[changes since 2026.12.7](../../models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)).
Greedy outputs are not bitwise those of 2026.12.7; the release's correctness and
accuracy checks pass. It takes 4.07 GiB more memory per GPU (the KV cache keeps
its size, so the number of running requests does not change) and about 6 s
more start-up. `GLM53_MEGA_MOE_VERIFY=0` in the server's environment turns it
off: the server passes it to the eight workers itself, and refuses any value
other than `0` or `1`.

The prefill and mixed steps run the Mega MoE kernel too (on by default since
2026.12.14): +9.55% official throughput over Mega MoE on the verify steps alone,
1.41 GiB more memory per GPU and about 0.6 s more start-up.
`GLM53_MEGA_MOE_EXTEND=0` keeps those steps on the release kernels;
`GLM53_MEGA_MOE_VERIFY=0` turns both off.

Requests with a format constraint (`response_format`, regex, EBNF) or tools need
a mask of the allowed tokens for each step, which the server computes on the
CPU from the tokens of the step before. Such a request takes part in every step
(`[scheduler] grammar_overlap`, on by default since 2026.12.28): the step
launches the model first and waits for the masks only before it samples. With it
off, the request sits out one step while its masks are computed, so under load
it decodes at half the rate of the other requests. The masks, and so the
outputs' validity, are the same either way; which requests share a step differs.

Measured on 8x B200 with 256 concurrent requests, on against off:

| Load | A fifth with a constraint or tools (mixed with chat and long documents) | A tenth with a JSON schema, the rest chat |
|---|---|---|
| Requests with a constraint, whole answer, median | -48% | -49% |
| Requests with tools, whole answer, median | -47% | none in this load |
| Total output throughput | +8.4% | +6.6% |
| Plain chat, time per output token, median / p90 | +3.5% / +3.6% | +0.9% / +1.1% |
| Streamed requests, time to first token, median | 80 to 82 ms | 73 to 74 ms |
| Streamed requests, time to first token, p90 | 126 to 147 ms | 81 to 82 ms |
| Long-document requests, whole answer, median / p90 | +5.3% / +4.3% | none in this load |

(Two server starts with each setting for the first load, one for the second.)
The other requests pay because each step now serves more requests. Loads without
a constraint or tools are not affected.

To turn it off, put `grammar_overlap = false` under `[scheduler]` in a `--config`
file, or set `GLM53_GRAMMAR_OVERLAP=0` in the server's environment. The variable,
`0` or `1`, wins over the key; the server passes it to the eight workers itself
and refuses any other value. `serve --print-config` shows the value in effect and
where it comes from under `derived`.

The masks are computed by `[scheduler] grammar_mask_threads` threads for each GPU
(default 4, so 32 in all). The server does not bind them, or its other threads, to
cores; on a host with fewer cores than that to spare, set a lower value.

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

The eight workers use the GPUs listed in `CUDA_VISIBLE_DEVICES`, unchanged (worker
R runs on the R-th listed card), so `export CUDA_VISIBLE_DEVICES=...` picks other
cards or another order. When it is unset they use GPUs 0..7 and the server prints a
line saying so. An empty `CUDA_VISIBLE_DEVICES`, or `IG_NO_CUDA` set, means the
process may not use the GPUs: `serve` then refuses to start the workers
(`serve --print-config` still works).

## 5. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "glm-5.3", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="glm-5.3",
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
    model="glm-5.3",
    max_tokens=512,
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
)
print(msg.content[0].text)
```

### Tool calling and structured output

Tool calls use the GLM tool-call format (glm47 parser); pass `tools` and `tool_choice` as with the
OpenAI API. Structured output accepts `response_format` with `json_schema`
or `json_object`; a regular expression goes in the top-level `regex` field
and an EBNF grammar in `ebnf`, as with SGLang.

### Sampling parameters

`temperature`, `top_p`, `top_k`, `min_p` and `seed` apply to every generated
token, including the tokens accepted from the speculative (MTP) drafts. This
differs from SGLang v0.5.22 for `min_p`: its speculative verify applies only
`top_k` and `top_p`, so there `min_p` constrains the tokens sampled without
speculation only.

### Reasoning content

Reasoning is returned in `reasoning_content`, separate from `content`. GLM-5.3
always thinks: its chat template starts every reply inside a `<think>` block and
has no switch to turn thinking off, so `"chat_template_kwargs": {"enable_thinking": false}`,
`"reasoning": {"enabled": false}` and `"reasoning_effort": "none"` change nothing.
A request can set how much the model thinks with `"reasoning_effort": "low"` or
`"high"` (also accepted as `"reasoning": {"effort": ...}` or in
`chat_template_kwargs`); any other value, or none, gives the template's maximum
effort. Low effort keeps the reasoning short, for example when a reply must fit a
small `max_tokens`. SGLang and vLLM render the same template and behave the same.

## 6. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model glm53 --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/glm53-smoke
```

The smoke suite takes about 10 minutes. See [testkit/README.md](../../testkit/README.md)
for the full correctness, accuracy and stability suites.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `requires 8 GPUs` at start | The `hw-b200x8` build refuses to run on fewer GPUs; there is no degraded mode |
| `CUDA_VISIBLE_DEVICES is empty` or `IG_NO_CUDA is set` at start | The shell hides the GPUs; unset both, or set `CUDA_VISIBLE_DEVICES` to the eight cards to use |
| `GLM53_MEGA_MOE_VERIFY takes 0 (off) or 1 (on, the default)` at start | The variable holds another value; unset it (Mega MoE on) or set it to `0` (off) |
| `GLM53_MEGA_MOE_EXTEND takes 0 (off) or 1 (on, the default with Mega MoE verify)` or `GLM53_MEGA_MOE_EXTEND=1 needs GLM53_MEGA_MOE_VERIFY on` at start | Unset `GLM53_MEGA_MOE_EXTEND` (it follows `GLM53_MEGA_MOE_VERIFY`) or set it to `0`; it cannot be on with `GLM53_MEGA_MOE_VERIFY=0` |
| `GLM53_GRAMMAR_OVERLAP takes 0 (off) or 1 (on, the default)` at start | The variable holds another value; set it to `0` or `1`, or unset it (then `[scheduler] grammar_overlap` decides, on by default) |
| `artifact checksum mismatch` | A cached artifact is damaged; it is rebuilt automatically, otherwise delete the directory printed in the error |
| `kernel stamp mismatch` | The binary and `inferground-kernels/` come from different builds; rebuild |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
