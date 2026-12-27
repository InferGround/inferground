# Quick start: DeepSeek-V4-Pro on 8x B200

This guide takes you from a clean host to a running DeepSeek-V4-Pro server.

## 1. Requirements

| Item | Requirement |
|---|---|
| GPUs | 8x NVIDIA B200 (183 GiB each), one node |
| Driver, CUDA, NCCL, Rust | See the dependency matrix in [build.md](build.md) |
| Host memory | About 27 GiB resident for the whole server (the front end and its eight engine processes) at its peak, during startup, with the default configuration at a context limit of 9472 and under the official throughput test (measured before the host KV cache tier was added); the host's used memory rose by up to 21 GiB. Under a long agentic load with many prompts of hundreds of thousands of tokens waiting at once, the whole server held about 60 GiB (the server process up to 30 GiB, the GPU worker processes 30 GiB); see Known limitations in the changelog. The host KV cache tier is off by default. With `[scheduler] prefix_cache` on, `--kv-host-cache-size` adds it on top: the size given, or with `auto` half of the host memory free at startup after setting aside 96 GiB (32 GiB for the server and 64 GiB more), at most 512 GiB (pinned at startup; off below 8 GiB). Pinning 512 GiB adds about 30 s to 3.5 minutes to startup on this model (about a minute on half of the starts measured), a smaller size less. Add what the operating system and other processes use, plus 10% headroom |
| Disk | Weights about 865 GB; prepared artifacts a few kilobytes under `~/.cache/inferground`; build inputs about 8 GB: `inferground-kernels/` next to the binary about 4.9 GB (runtime wheels such as torch unpacked, and the kernel packages) and the download cache under `~/.cache/inferground/downloads` about 3.1 GB |
| Weights | Official DeepSeek-V4-Pro checkpoint in Hugging Face format: [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) at revision `b5968e9190ef611bbf34a7229255be88a0e937c1`, under the MIT license of its model card. InferGround does not distribute the weights |

## 2. Build

```bash
git clone https://github.com/InferGround/inferground.git
cd inferground
./build.sh --model dsv4pro --hw b200x8
./target/release/inferground info
```

From a clean clone, compiling takes about 5 minutes on a 32-thread host
(about 13.5 minutes on 2 cores). The first build also downloads about 3.1 GB of
pinned third-party inputs (runtime wheels, upstream kernel images and
InferGround release assets), checks each by SHA-256 and needs network access;
how long that takes depends on your connection, and a later build reuses the
download cache under `~/.cache/inferground/downloads`; see [build.md](build.md#third-party-build-inputs) for offline builds.
Some inputs are under NVIDIA's own license terms, which you accept by
downloading them. `inferground info` prints
the compiled-in model, hardware profile, CUDA architecture and dependency
versions. To build in Docker instead (`docker build --build-arg MODEL=dsv4pro
--build-arg INFERGROUND_GIT_SHA=$(git rev-parse HEAD) .`), see
[build.md](build.md#docker).

## 3. Prepare runtime artifacts (optional)

`inferground serve` prepares missing artifacts automatically on first start.
To do it ahead of time, for example while another job is using the GPUs:

```bash
./target/release/inferground prepare --model-path /path/to/DeepSeek-V4-Pro
```

This reads the weights (never writes to them) and records what it checked in
a manifest under `~/.cache/inferground/artifacts/dsv4pro/b200x8/`. This release has
no runtime artifacts to derive for this model, so it takes under a second and a
few kilobytes of disk.

## 4. Serve

```bash
./target/release/inferground serve --model-path /path/to/DeepSeek-V4-Pro --port 30000
```

The server uses GPUs 0-7. To use other GPUs, export `CUDA_VISIBLE_DEVICES` with eight device
IDs before starting it; an empty value is refused, since the workers need the GPUs.

The server binds to `127.0.0.1` by default; add `--host 0.0.0.0` to accept
remote clients and `--api-key KEY` to require a bearer token. The default
configuration is the official one, compiled into the binary: data-parallel attention and expert
parallelism over the eight GPUs with up to 32 running sequences per GPU, multi-token prediction with
the checkpoint's NextN layer (1 draft token per step), routed experts in the checkpoint's MXFP4 with
FP8 activations in decode, FP8 KV cache, prefill and decode in separate steps (a whole 8,192-token
prompt per GPU per prefill step, other prompts in steps of up to 2,048 rows per GPU), prefix cache
off. To print every setting in effect as JSON and exit without serving:

```bash
./target/release/inferground serve --model-path /path/to/DeepSeek-V4-Pro --print-config
```

`scheduler` lists every scheduler key, and `derived` the values the server picks at start, with the
reason for each. Common options:

| Option | Default | Meaning |
|---|---|---|
| `--served-model-name` | `deepseek-v4-pro` | Name reported by `/v1/models` |
| `--max-model-len` | `1048576` | Longest prompt plus output, up to `1048576`. For requests past 9472 each GPU sets aside a long-context KV region sized from it (about 5.4 GiB per GPU at 1048576) and keeps 8 GiB of device memory in reserve instead of 16 GiB. A smaller value shrinks the region; 9472 or less sets aside none and refuses longer requests. See [Long context](#long-context) |
| `--max-queued-requests` | `512` | Requests waiting beyond the running ones (32 per GPU, 256 in all); more get 503 |
| `--kv-host-cache-size` | `0` (off) | Host-memory KV cache tier, total for the deployment (split across the 8 workers, pinned at startup); used only with `[scheduler] prefix_cache` on. A size (for example `64G`), or `auto`: half of the free host memory left after 96 GiB (32 GiB for the server and 64 GiB more), at most 512 GiB, off below 8 GiB. Pinning makes startup longer, see [Known limitations](#known-limitations). `serve --print-config` shows the size and where it came from |
| `--kv-disk-cache-dir`, `--kv-disk-cache-size` | off | Disk KV cache tier behind the host tier: an absolute directory (a relative path is refused) shared by the eight workers, and the total size of its files |
| `--config FILE.toml` | none | Override any option above |

The server is ready when `curl http://127.0.0.1:30000/health` returns 200.

## 5. Send requests

### curl

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4-pro", "stream": true,
        "messages": [{"role": "user", "content": "Explain KV caching in one paragraph."}]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="deepseek-v4-pro",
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
    model="deepseek-v4-pro",
    max_tokens=512,
    messages=[{"role": "user", "content": "Explain KV caching in one paragraph."}],
)
print(msg.content[0].text)
```

### Tool calling and structured output

Tool calls use the DeepSeek-V4 tool-call format (deepseekv4 parser); pass `tools` and `tool_choice` as with the
OpenAI API (`"auto"`, `"required"` or a named tool). Structured output accepts `response_format` with
`json_schema` or `json_object`, a regular expression in the top-level `regex` field and an EBNF grammar
in the `ebnf` field, as with SGLang. Forced tool calls and structured output decode under a grammar on the
GPU: every token is one the grammar allows.

### Reasoning content

Thinking is off by default, as in SGLang: the prompt closes the thinking block
and the model answers directly. Turn it on per request with
`"chat_template_kwargs": {"thinking": true}`, with `"reasoning": {"enabled": true}`,
or with `"reasoning_effort"` set to `"low"`, `"high"` or `"max"` (`"low"` and `"high"`
give the same prompt; `"max"` adds the checkpoint's maximum-effort instruction).
`"reasoning_effort": "none"` or `"chat_template_kwargs": {"thinking": false}` keeps it
off, and a `thinking` key in `chat_template_kwargs` wins over the other two fields.
`"reasoning": {"enabled": false}` and an `enable_thinking` key change nothing. On
`/v1/messages`, `"thinking": {"type": "enabled", "budget_tokens": N}` turns it on; the
budget is not enforced. The reasoning is returned in `reasoning_content` (a `thinking`
block on `/v1/messages`), separate from `content`.

## 6. Check the installation

```bash
pip install -e testkit        # once; Python 3.10 or newer
python -m testkit run --model dsv4pro --hw b200x8 --suite smoke \
    --base-url http://127.0.0.1:30000 --out runs/dsv4pro-smoke
```

The smoke suite takes about 10 minutes. See [testkit/README.md](../../testkit/README.md)
for the full correctness, accuracy and stability suites.

## Long context

The default `--max-model-len` of 1048576 serves prompts up to the checkpoint's full context. Each GPU sets aside a
long-context KV region sized from `--max-model-len` (about 5.4 GiB per GPU at 1048576) and keeps 8 GiB of device memory
in reserve instead of 16 GiB, whether or not long requests come. A smaller `--max-model-len` shrinks the region; 9472 or
less sets aside none, and longer requests are then refused with 400 (`This model's maximum context length is 9472
tokens ...`):

```bash
./target/release/inferground serve --model-path /path/to/DeepSeek-V4-Pro --max-model-len 9472
```

- Admission looks at the prompt, not at `max_tokens`: a request whose prompt fits 9472 positions is admitted as a
  short request whatever its `max_tokens` (a chat request without `max_tokens` may use the rest of the context), and
  its KV cache grows as it generates. Steps whose requests all stay within 9472 positions run as with
  `--max-model-len 9472`, on the same CUDA graphs and tables. Once a request's positions pass 9472, it continues in the
  long geometry on its GPU, in that GPU's long-context KV region, without prefilling again.
- A prompt longer than 9472 tokens is admitted when its GPU's long region holds the prompt plus an estimate of the
  output still to come for it and for the long requests already running there; otherwise it waits in the queue. Pages
  are taken as positions grow. At 1048576 the region holds one request of the full length per GPU. `serve
  --print-config` shows the region under `derived` (`long_pool_pages`, its source and its bytes per GPU).
- When a GPU's long region runs short, the server takes the request with the fewest positions there out of its slot
  (never the GPU's last request in the region), puts it back at the front of that GPU's queue, and later prefills its
  prompt and its output so far again; it then continues where it stopped. The client sees a pause, no error and no
  repeated token. `/metrics` counts these as `dsv4pro_retractions_total`.
- Long prompts prefill between the other requests' steps on the long request's GPU: the first 9472 positions in
  2048-row chunks, the rest in blocks of 8192 rows. While other requests decode, the next long chunk waits
  `long_block_wait` decode steps (`[scheduler]`, default 4). `long_prefill_interval = 0` (`[scheduler]`, default 16)
  removes the wait; a nonzero value needs `no_mixed_steps = true`, the default. With the prefix cache on, a long prompt
  prefills in 1024-row chunks and each waits `long_prefill_interval` decode steps instead. A smaller wait gives the long
  prompt its first token sooner and slows the other requests more meanwhile. Measured on 8x B200 with a
  1,046,512-token prompt next to 64 streams of 2K-token prompts and 256 output tokens (about 19 ms per output token
  before the long prompt arrives):

  | `long_block_wait` | Time to the long prompt's first token | Other requests' output tok/s meanwhile | Their time per output token meanwhile (p50) |
  |---|---|---|---|
  | 1 | about 154 s | about 0.04 x their rate before | about 460 ms |
  | 4 (default) | about 172 s | about 0.13 x | about 150 ms |
  | 64 | about 526 s | about 0.64 x | about 32 ms |

  With 256 streams the 1M prompt takes about 204 s at the default, and the other requests keep about 0.25 x their
  rate. For comparison, SGLang 0.5.23 on the same machine gives the 1M prompt its first token in about 133 s and
  pauses the other requests' output for that time (about 0.005 x their rate with 64 streams).
- While a long request decodes, it runs in CUDA graphs of the long geometry with MTP drafts, about 18 ms per step at
  1M positions with no other load. The other requests' decode steps take about 8% longer while some request past 9472
  positions is resident.

## Known limitations

- **The long-context region takes device memory on every GPU by default.** At the default `--max-model-len` of
  1048576 each GPU sets aside about 5.4 GiB for long requests and keeps 8 GiB of device memory in reserve instead of
  16 GiB, even when only short requests come. `--max-model-len 9472` sets aside none: a prompt of 9472 tokens or more,
  or a `max_tokens` that takes prompt plus output past 9472, is then refused with 400; without `max_tokens`, output
  stops when prompt plus output reach 9472. See [Long context](#long-context).
- **Requests past 9472 positions share their GPU's long-context region.** When several requests on one GPU grow
  past 9472 positions at once and the region runs short, the server retracts some of them and prefills their prompt
  and output so far again later, so they pause for that prefill. See [Long context](#long-context).
- **A long prompt prefills slower than on SGLang.** A standalone 1M-token prompt takes about 1.14 times as long to
  its first token as on SGLang 0.5.23 on the same machine (about 150 s against about 131 s there), see
  [Long context](#long-context).
- **Grammar-constrained requests decode without MTP drafts.** Tool calls with a forced `tool_choice`,
  `response_format` (JSON schema, JSON object), `regex` and `ebnf` commit one token per step: the
  grammar's mask follows the committed tokens only. Every other request verifies NextN drafts: sampled
  requests (`temperature` above 0, `top_k`, `top_p`, `min_p`, `logit_bias`) through target sampling on the
  verify graph, and requests with `presence_penalty` / `frequency_penalty` / `repetition_penalty` with the
  penalties applied per draft position. Measured on 8x B200 with 8K-token prompts and 1K output tokens at
  256 concurrent requests: greedy 8,654 output tokens/s, T=1 sampling 6,474 (median of three runs,
  6,423-6,695; SGLang on the same machine: 6,885), greedy with `frequency_penalty` 0.5 5,351. Set to `false`, the `[scheduler]` keys `sampled_drafts` and
  `penalty_drafts` (both `true` by default) turn the drafts off for those requests; `sampled_drafts = false` also turns
  off `verify_continue_sampled`, which needs them (`serve --print-config` shows it under `derived`).
- **A burst of whole prompts trades some throughput for a sooner first token.** When a wave of
  8192-token prompts arrives at once, the server decodes 4 passes after every 8 prefill passes of the
  wave (`[scheduler] full_wave_decode_every = 8` and `full_wave_decode_passes = 4`, the defaults)
  instead of prefilling the whole wave first, so its first requests start streaming sooner and the
  rest later. Measured once on 8x B200 with the official throughput test (256 concurrent requests,
  8K-token prompts, 1K output tokens): median time to first token 3.57 s instead of 7.96 s, median
  time per output token 26.3 ms instead of 21.7 ms, output throughput 8,499 instead of 8,595 tokens/s
  (-1.1%). For the previous behavior, in the `--config` file (the passes then default to 1;
  `no_mixed_steps = false` turns both off too, and
  `long_prefill_interval` with them, and `serve --print-config` shows the values in effect
  under `derived`):

  ```toml
  [scheduler]
  full_wave_decode_every = 0
  ```
- **Results can change with the prompts prefilled alongside.** Prompts admitted in the same prefill step
  are computed in one forward pass, and its FP8 arithmetic depends on which prompts the step holds. The
  same greedy request can therefore return a different token, or logprobs that differ by about 0.1,
  depending on what was prefilled with it. Measured on 8x B200 with 256 natural-language prompts
  (completions API, `max_tokens` 1, `temperature` 0): sent all at once and then one at a time, 29 of 256
  first tokens differed, and where the first token was the same its logprob moved by 0.08 at the median
  and 0.55 at the 99th percentile. Requests that are decoding at the same time did not change results: a
  request prefilled on its own gave bit-identical tokens and top-20 logprobs over 32 output tokens
  whether the server was idle or decoding 15 other requests. SGLang's default configuration also
  returns different outputs when the batch changes.
- **Prompts of more than 4,096 tokens may not repeat bit for bit.** The sparse attention keeps 1,024
  compressed entries of 4 tokens each, so past 4,096 tokens it has to choose. Run on its own, the GPU
  kernel that chooses returned the same entries every time but in a changing order, and the order of a
  sum changes its rounding; this is the likely cause. Measured on 8x B200, each prompt sent four times
  on an otherwise idle server without cache hits (`max_tokens` 1, `temperature` 0): the 24 prompts of
  3,000 to 4,080 tokens gave bit-identical top-20 logprobs every time, and none of the 56 prompts of
  4,120 to 8,180 tokens did. For those, the logprobs of the likely tokens moved by about 0.16 on average
  between runs, and 17 of the 56 did not return the same first token all four times. SGLang 0.5.23,
  which has the same kernel, did the same on the same prompts: none of the 56 bit-identical, 0.16 on
  average, 14 of 56.
- **`logit_bias` values are clamped.** Values beyond [-100, 100] are clamped to the range by the OpenAI
  frontend instead of being refused.
- **What `/metrics` reports per GPU for load balancers.** `vllm:kv_cache_usage_perc`,
  `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total` and `vllm:cache_config_info` (and
  the same names under `inferground:`, see [metrics](metrics.md)) count as vLLM 0.35 does. The usage is
  the share of a GPU's KV pages, 256 positions each, over its short and long-context regions, that its
  running requests hold; a page several requests share counts once, and cached pages that no running
  request reads count as free. It is as of the GPU's last step, and 0 when the GPU has no request. A
  request is looked up once, when it is admitted, with its whole prompt; matching it again after it was
  taken out of its slot adds nothing. Hits are tokens found in GPU memory: what the host or disk tier
  supplies is not in them (`dsv4pro_prefix_host_hit_tokens_total` counts it). Prompts of exactly 8,192
  tokens skip the lookup and are in neither counter. With the prefix cache off, the default, both
  counters are present and stay 0.
- **The prefix cache and its host and disk tiers are off by default.** `[scheduler] prefix_cache = true`
  (in the `--config` file) keeps finished and prefilled prompts on the GPU for later requests, and
  `--kv-host-cache-size` adds a host-memory tier behind it. Turn them on together for workloads whose
  requests share long prompt prefixes: one system prompt in front of many users' questions, multi-turn
  chats that resend the conversation so far, agents that resend their instructions, tool definitions
  and history at every step. In the `--config` file:

  ```toml
  kv-host-cache-size = "auto"

  [scheduler]
  prefix_cache = true
  ```

  SGLang and vLLM keep their prefix caches on by default. This build does not, because on this model
  the cache costs throughput when little of each prompt is reused, as on testkit's mixed load (measured
  below), and because it turns late binding off. Late binding (`late_binding`, on by default) fills
  vacant slots across workers and does not yet run with the prefix cache, so the mixed-load throughput
  it adds is lost with the cache on (it is part of the cost below). `--print-config` shows the value
  in effect and why under `derived` (`late_binding`, `late_binding_source`, `late_binding_basis`).
  With the cache on, the waiting requests with the least uncached prompt are prefilled first
  (`shortest_prefill_first`, on by default; SGLang's policy of that name). A steady stream of short
  prompts can then hold a longer one back without end; `shortest_prefill_aging_factor` (SGLang's
  `--shortest-prefill-aging-factor`; default 0, no aging) bounds that wait: for the order, a waiting
  request's uncached prompt counts as shorter by the factor times the prompt tokens its worker has
  prefilled since it arrived. A factor above 0 needs shortest prefill first in effect.
  `shortest_prefill_aging_grace_tokens` (default 0) holds the aging back until the worker has
  prefilled that many prompt tokens since the request arrived, so that the order stays shortest
  first for all but the requests that have waited longest; a grace above 0 needs a factor above 0.
  `prefill_chunk_sharing` (on by default, with the prefix cache only) decides what happens to short
  prompts that arrive while a long one is being prefilled. On, they take a share of every prefill
  step beside it, and the long prompt keeps at least 128 tokens a step. Off, a prompt that does not
  fit the step whole waits until the long one is done. On long multi-turn conversations at high
  concurrency, turning it on raises total throughput and cuts the wait for the first token of most
  requests. The cost falls on new prompts with more than 64,000 uncached tokens: their first token and
  their last one come later. The [performance page](../../models/dsv4/b200x8/PERFORMANCE.md) has the
  figures of each release. Turn it off when the first token of such long new prompts matters more to
  you than throughput and the wait of short ones:

  ```toml
  [scheduler]
  prefix_cache = true
  prefill_chunk_sharing = false
  ```

  The host tier is split evenly over the eight workers and pinned at startup. `--kv-host-cache-size`
  takes a size (for example `--kv-host-cache-size 64G`) or
  `auto`, which takes half of the host memory left after the model's own use and 64 GiB, at most
  512 GiB, and stays off below 8 GiB. Pinning 512 GiB adds about 30 s to 3.5 minutes to startup
  (about a minute on half of the starts measured); a smaller size takes less. Each worker logs one
  `HOST_TIER` line at
  startup with its share and the time pinning took (`pin_ms`). A worker that cannot pin its share
  retries with half, then a quarter of it, and otherwise serves without the host tier (and without the
  disk tier), logging `HOST_TIER rank=<r> off`. `--kv-disk-cache-dir` with
  `--kv-disk-cache-size` adds a disk tier behind it. The eight workers share the directory, so a prompt
  prefix any worker wrote is found by all of them, also after a restart. The workers write the last
  prompts to the host and disk tiers once the server is idle, and a server stopping normally waits up to
  20 s for those writes; prompts that finished just before a server was killed may not be on disk. `--kv-disk-cache-size` is a soft limit on the
  directory's total, all workers together: each worker rescans the directory after it wrote a 64th of
  the size, at most once every 2 s, so while all eight write at once the directory can pass the size
  by up to about 7 x max(size/64, what one worker writes in 2 s). With `--kv-disk-cache-size 256G` and
  no worker writing faster than 2 GB/s that is about 28 GiB over; leave that much room on the
  filesystem. The tier keeps 1 GiB of the filesystem free. Earlier builds wrote below
  `<dir>/rank-<r>`; those subdirectories are no longer read and can be deleted.
  Measured on 8x B200, the cache on (host tier `auto`) against the defaults, two runs each: the
  official benchmark (8192-token prompts at concurrency 256) gives the same output with the cache on.
  On testkit's mixed load at concurrency 256 the cache on gives 13% less output on the greedy phase
  (short chat prompts; 5% of the requests hit, 21% of the prompt tokens) and 16% less on the soak phase
  (20% of the requests hit, 48% of the prompt tokens), with a median time to first token about 10%
  longer on both. About 5 points of the greedy cost and all of the soak cost come from the settings the
  cache changes (late binding off, and the prefill cuts below); the other 8 points on greedy are the
  cache's own work, mostly the prefix lookup, which waits for the workers' answer before the next step.
  With those settings held the same, the cache itself gives about 4% more output on the soak phase.
  The cache also changes how prompts that are not exactly 8192 tokens are prefilled.
  With it off (the default) each prefill step gives a prompt as many of its remaining tokens as the
  step has room for (`[scheduler] whole_spans_without_prefix_cache`, on by default). With it on, prompts
  are cut at 1024 tokens, then 512, then the rest, so a request that hits a cached prefix ending at a cut
  computes exactly as the uncached prompt does (to the bit up to 4,096 tokens, see above). After a hit
  that ends anywhere else, or on pages a reply left in the cache, the prompt has been computed in other
  pieces than in the uncached run
  (a reply's tokens one step at a time), and that changes the rounding: logprobs differ, and a close first
  token can change. Measured on 8x B200 with 64 prompts of 2,700 to 3,015 tokens (`max_tokens` 1,
  `temperature` 0): hits at a cut gave bit-identical top-20 logprobs; hits elsewhere moved the logprobs of
  the likely tokens by 0.15 to 0.19 on average and changed 10 to 17 of the 64 first tokens. SGLang's cache
  hits differ from its uncached runs by a similar amount.
  Measured on 8x B200 with testkit's mixed load, the cache-off
  cuts give about 5% more output on its soak phase and up to 2.5% more on its interactive phases, with a
  median time to first token about 5-11% longer on two of the interactive phases. `--print-config`
  shows the cuts in effect under `derived`.
  **Long prefix cache.** With the prefix cache on and a long-context region (`--max-model-len` past
  9472), `[scheduler] long_prefix_cache` is on by default: the prefix cache keeps a long request's
  whole context, its pages in the long-context region included, instead of only its first 9472
  positions, so the next turn of a long conversation starts from where the last one ended instead of
  prefilling it again. Those pages are evicted when the long region runs short, and a request the
  server takes out of its slot is matched against them again before it prefills anew. With
  `--kv-host-cache-size` the host tier backs up and loads back those pages too. With the prefix cache
  off, or with `--max-model-len` at 9472 or less, the key has no effect. At the default
  `--max-model-len` of 1048576 it makes the long region at least 9,068 pages per GPU (about 12.1 GiB
  instead of 5.4 GiB), so it takes about 6.7 GiB more device memory per GPU; `serve --print-config`
  shows the region under `derived` (`long_pool_pages`). To keep the prefix cache and turn the long
  prefix cache off, in the `--config` file:

  ```toml
  [scheduler]
  prefix_cache = true
  long_prefix_cache = false
  ```

  `--print-config` shows the value in effect and why under `derived` (`long_prefix_cache`,
  `long_prefix_cache_source`, `long_prefix_cache_basis`). Long-conversation throughput with it on:
  not yet measured.
- **Disk tier hits have no counter of their own.** A prefix found on disk is first read into host
  memory and then counts as a host-tier hit (`dsv4pro_prefix_host_hit_tokens_total`), together with the
  hits the host tier still held. `dsv4pro_prefix_disk_prefetched_tokens_total` counts the tokens read in
  from disk, `dsv4pro_prefix_disk_prefetch_unfulfilled_tokens_total` the tokens a disk lookup found but
  could not load, and `dsv4pro_prefix_disk_backup_pages_total` the pages written to disk; each is summed
  over the eight workers.
- **A hit on the host or disk tier is copied back before its prefill.** A request whose prefix sits in host
  memory waits for the whole prefix to be copied to the GPU before its prefill starts; the copy does not
  yet overlap the forward pass layer by layer. A prefix found on disk is first read into host memory while
  the request is admitted. The read is not overlapped with serving and is cancelled after 30 s, in which
  case the request recomputes its prompt.
- **`/flush_cache` does not clear the disk tier.** `tier=device`, `host` and `all` evict the GPU and host
  tiers (refused with a busy error while requests are in flight). `tier=storage` is refused: to drop the
  disk tier, stop the server and remove the files below `--kv-disk-cache-dir`. With the prefix cache off
  (the default), `/flush_cache` of the device tier (`tier=device`, `tier=all` or no `tier`) succeeds and evicts
  nothing, as SGLang does with `--disable-radix-cache`; `tier=host` is refused.
- **An unusable disk directory turns the disk tier off.** If the directory cannot be created, the workers
  log `PRO_DISK_TIER_OFF` and serve from the GPU and host tiers. A write that fails, or that would cross
  the free-space floor, drops that backup only.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `requires 8 GPUs` at start | The `hw-b200x8` build refuses to run on fewer GPUs; there is no degraded mode |
| `CUDA_VISIBLE_DEVICES is empty` at start | The GPUs are hidden from the server; unset the variable (GPUs 0-7) or export eight device IDs |
| `artifact checksum mismatch` | A cached artifact is damaged; it is rebuilt automatically, otherwise delete the directory printed in the error |
| `kernel stamp mismatch` | The binary and `inferground-kernels/` come from different builds; rebuild |
| 503 responses | The request queue is full; raise `--max-queued-requests` or add capacity |
