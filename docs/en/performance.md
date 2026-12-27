# Performance

Each model's results, its competitors and the exact commands to reproduce them are on the model's own
performance page. This page describes what the pages have in common: how throughput is measured, how
engines are compared, and how to prepare the official corpora. It holds no numbers of its own; every
number is on a model page.

MiniMax-H3 generates video and is measured by a method of its own, described on
[its performance pages](../../models/mxh3/b200x8/PERFORMANCE.md). The rest of this page is about the
language models.

## Model pages

| Model | Performance page | Official corpus |
|---|---|---|
| GLM-5.3 | [models/glm53/b200x8/PERFORMANCE-v2026.12.7.md](../../models/glm53/b200x8/PERFORMANCE-v2026.12.7.md) | `official-c256-sharegpt-glm53` |
| DeepSeek-V4-Pro | [models/dsv4/b200x8/PERFORMANCE-v2026.12.7.md](../../models/dsv4/b200x8/PERFORMANCE-v2026.12.7.md) | `official-c256-sharegpt-dsv4` |
| DeepSeek-V4.1-Flash | [models/dsv41f/b200x8/PERFORMANCE-v2026.12.7.md](../../models/dsv41f/b200x8/PERFORMANCE-v2026.12.7.md) | `official-c256-sharegpt-dsv41f` |
| Hy4 | [models/hy4/b200x8/PERFORMANCE-v2026.12.7.md](../../models/hy4/b200x8/PERFORMANCE-v2026.12.7.md) | `official-c256-sharegpt-hy4` |
| MiMo-V2.6-Flash | [models/mimo26f/b200x8/PERFORMANCE.md](../../models/mimo26f/b200x8/PERFORMANCE.md) | `official-c256-sharegpt-mimo26f` |
| Hy4-Flash | [models/hy4f/b200x8/PERFORMANCE.md](../../models/hy4f/b200x8/PERFORMANCE.md) | `official-c256-sharegpt-hy4` (Hy4's corpus) |
| GLM-5.3-Flash | [models/glm53f/b200x8/PERFORMANCE.md](../../models/glm53f/b200x8/PERFORMANCE.md) | `official-c256-sharegpt-glm53` (GLM-5.3's corpus) |

Each page has the same sections: version and setup, results of this release, competitors (with the
cases where a competitor is better or equal), how to reproduce, distance to the hardware limit, and
next optimizations.

Each release has its own page, `PERFORMANCE-v<release>.md`, and a page is frozen once its release is
out: later measurements, changed defaults and corrections go into the page of the next release. The
table above links the latest release's pages; `PERFORMANCE.md` in each model directory lists every
release's page, including the next release's while it is being written.

## How throughput is measured

Every number on the model pages is measured with the test kit in `testkit/`, against an
OpenAI-compatible HTTP server, with the same client and the same requests for every engine.

| Item | Value |
|---|---|
| Hardware | One node with 8x B200, nothing else running on it |
| InferGround | The release build (`./build.sh --model <model> --hw b200x8`), started by `inferground serve` with its default configuration |
| Parallel layout | Data-parallel attention over 8 GPUs and experts parallel over 8 GPUs (DP8 + EP8), for InferGround and every competitor |
| Prefix cache | `perf.official` and `perf.latency` run InferGround with its default prefix-cache setting (off on all five models; where a published run had it on, as some GLM-5.3 and Hy4 runs did, the model's page says so) and each competitor with its own default, and flush the cache (`/flush_cache`, or `/reset_prefix_cache` on vLLM) before each timed window. The `perf.official` prompts share practically no prefixes (on Hy4, two pairs of the 512 prompts are identical: at most 0.4% of the prompt tokens can hit), so the official numbers include practically no cache hits. `perf.mix` runs every engine with the prefix cache off, and the test kit checks that it is off before it measures |
| Client | testkit; each run writes a `result.json` |

The test kit has three throughput methods:

- **`perf.official`** (the official method): 512 requests from the model's official corpus, each
  8,192 prompt tokens sent as token ids and exactly 1,024 output tokens (`ignore_eos`), 256 concurrent
  clients in a closed loop, greedy, streamed. Each run starts with 64 untimed warm-up requests, a
  prefix-cache flush and a 1 s pause; the window runs from the synchronised start to the end of the last
  request. The reported value is output tokens per second over that window, with TTFT and TPOT
  percentiles per request.
- **`perf.latency`**: closed-loop clients at concurrency 1, 16 and 64 (`perf.latency.c1`, `.c16`,
  `.c64`). Each level first runs one untimed round at its own concurrency, then flushes the prefix
  cache; the timed round has 32, 256 and 512 requests. The request shape of each model is stated on its
  page.
- **`perf.mix`**: output throughput and TTFT while different kinds of requests share the batch. Five
  phases, each a closed loop of streamed chat requests at concurrency 256 (ShareGPT prompts, thinking
  off, `max_tokens` 64, 256 or 1,024 at random), with 45 s of warm-up and a 180 s measured window:

  | Phase | Requests |
  |---|---|
  | `greedy` | temperature 0 |
  | `t07` | temperature 0.7 |
  | `schema10` | greedy, plus 10% `json_schema` requests (temperature 0.7, not streamed) |
  | `disconnect5` | greedy, plus 5% streams (temperature 0.7) that disconnect after 3 chunks |
  | `soak_mix` | the mix of the `stability.soak` suite, including long documents, tool calls and structured output |

  `perf.mix` compares InferGround against a competitor's `perf.mix` baseline recorded on the same
  machine, phase by phase.

Each model page states how many server starts and runs every number is, and which run of a start it
reports.

## How engines are compared

Every comparison on the model pages follows the same rules:

1. **Same node, same method, same window.** A ratio between two engines uses only numbers from the same
   machine, the same test-kit method and the same measuring session, with the engines started in turn.
   Numbers from another machine may be listed as a check, without a ratio.
2. **One layout, DP8 + EP8.** Every engine runs in InferGround's layout. Tensor-parallel layouts are not
   compared. Where an engine's own recipe uses tensor parallelism, its other settings are carried over
   to DP8 + EP8. Each engine is run without speculative decoding and with the speculative decoding it
   supports, at two or more draft depths. Where a combination does not start, the page quotes the error.
3. **The best configuration, with every configuration tried.** Each page lists every configuration
   tried with its reading; the best one goes into the comparison table.
4. **The same number of runs.** The best configuration of each competitor has at least two server
   starts, like InferGround; the page reports the mean and every reading.
5. **Reproducible versions and commands.** Each page gives every engine's version or commit, the full
   launch command and the environment variables, and every change made to get an engine running, with
   why it does not change inference. Competitor versions are the latest released before 2026-12-02
   00:00 UTC.
6. **Results where a competitor is better are reported.** Every metric where a competitor is better or
   equal (TTFT, TPOT, low concurrency, mixed load) is listed in the page's competitor section.

A run counts only when it is clean: every request completed with its full output, and the test kit's
guard reported `ok` (`guard.guard` in `result.json`: the client and the host did not limit the run).
Our own runs also had a finer internal check beside them, a 200 ms GPU and host sampler that voids a run
on any host stall over 1 s inside the timed window; it is not part of this release.

### Comparing your own numbers

- **Measure on your machine.** Compare engines on the same node, alternating them between starts. Do not
  compare your number with one on a model page; it was measured on another machine.
- **Use the same client.** Do not compare a `perf.official` number with one from another benchmark
  client. SGLang `bench_serving`'s `random` dataset samples ShareGPT text and tokenizes it again, while
  `perf.official` sends a fixed token-id corpus; with speculative decoding, how many drafts are accepted
  depends on the prompt content, so the two give different numbers for the same server.
- **Use the official corpus.** A run on a corpus whose sha256 differs from the manifest is not comparable
  with the model pages.
- **Know the noise.** Each model page gives the spread it measured between starts; a difference within
  that spread is noise.

## Prepare the official corpora

The official corpus of each model is 512 prompts of exactly 8,192 tokens in that model's tokenizer,
sampled from ShareGPT V3 with seed 42 the way SGLang `bench_serving` samples its `random` dataset. The
token ids are not distributed with the repository; the test kit generates them on your machine and
checks them against `testkit/data/MANIFEST`.

Install the test kit with its `corpus` extra (Python 3.10 or newer), from the repository root:

```bash
python3 -m venv ~/tk && . ~/tk/bin/activate
pip install -e 'testkit[corpus]'
```

Then generate the corpus of each model you measure, together with the ShareGPT prompts and
conversations that `perf.latency` and `perf.mix` send:

```bash
testkit data import official-c256-sharegpt-glm53 --allow-network
testkit data import official-c256-sharegpt-dsv4 --allow-network
testkit data import official-c256-sharegpt-dsv41f --allow-network
testkit data import official-c256-sharegpt-hy4 --allow-network
testkit data import official-c256-sharegpt-mimo26f --allow-network
testkit data import prompts-512 conversations-256 --allow-network
```

The command downloads ShareGPT and the tokenizer files of the model at the revision pinned in the
manifest (no model code runs), samples the prompts and prints each file's sha256 after checking it. A
file that differs from the manifest is an error. The expected values:

| Corpus | sha256 |
|---|---|
| `official-c256-sharegpt-glm53` | `34ac28687315e7d585712aa9ea7e64f5d1a92c58dedcc38cb268d1f5134d3813` |
| `official-c256-sharegpt-dsv4` | `0f9077696fc8bb1053aff66c0d6ac83fe1de2521059ac78ecd06cbbdec3488f0` |
| `official-c256-sharegpt-dsv41f` | `0f9077696fc8bb1053aff66c0d6ac83fe1de2521059ac78ecd06cbbdec3488f0` |
| `official-c256-sharegpt-hy4` | `daa72d0255065d7034071610b3230ec5e3c8be6b92251af819eb38e05e693446` |
| `official-c256-sharegpt-mimo26f` | `2aa9cd15bb05020cfe8c7d550f441dc4b9ced6f440074dd7749a45ee2e2b7db5` |
| `prompts-512` | `03be3d3bde89d53794954b5e7c1f2b34fdafc216f7e4fdd8792e6a1ea26f6555` |
| `conversations-256` | `7b38341c51ced8840918ec37a514fce192d611fd26285e821c5af4d8c9be3247` |

DeepSeek-V4-Pro and DeepSeek-V4.1-Flash share one tokenizer, so their corpora hold the same prompts.

- **Offline tokenizer.** `--tokenizer <dir>` takes the tokenizer files from a local directory, such as
  your copy of the weights, instead of downloading them. With the weights revision given on the model
  page it gives the same sha256.
- **Where the files go.** `testkit/data/cache`, or `$TESTKIT_DATA` when it is set.
- **`testkit` or `python -m testkit`.** The commands use the `testkit` command that the install puts on
  the `PATH`. `python -m testkit` works too, except at the repository root, where the `testkit/`
  directory shadows the installed package.

## Run the test kit

The model pages give the full commands for each engine. They all have this shape.

InferGround, started and stopped by the test kit with the release defaults:

```bash
testkit run --model <model> --hw b200x8 --suite perf --only perf.official \
  --launch target/release/inferground --model-path <weights> --ready-timeout 1800 --out runs/ig-official-1
```

Use `--only perf.latency` or `--only perf.mix` for the other methods. A competitor is recorded with
`testkit baseline`, which starts the engine from `--launch-cmd` (the test kit fills in `{port}`) and
talks to it in its own dialect (`--dialect sglang`, `vllm` or `deepinfer`):

```bash
testkit baseline --engine <engine> --engine-version <version> --engine-config "<command>" \
  --model <model> --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "<command>" --dialect <dialect> --ready-timeout 1500 --out runs/<engine>-official-1
```

`--base-url` measures a server that is already running instead. `perf.mix` needs the competitor's
`perf.mix` baseline: record it, merge it with `testkit baseline-merge <out>/baselines --apply`, then run
InferGround's `perf.mix`.

Each run writes `<out>/result.json`. The official output throughput is
`cases[].metrics.runs[].output_tok_per_s` of `perf.official`, with `ttft_s` and `tpot_s` percentiles
beside it; `perf.mix` reports each phase under `cases[].metrics.phases.<phase>`. `testkit compare A B`
lists two runs case by case; add `--reference` when `B` is a competitor.
