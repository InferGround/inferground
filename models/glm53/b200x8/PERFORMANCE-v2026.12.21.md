# GLM-5.3 on 8x B200: performance

This page records what this release measures, what the other engines that serve GLM-5.3 measure on the
same machine with the same method, how far the result is from what the hardware can physically do, and
what we plan to do next. Every number comes from a run we can point to; a cell that was not measured
says so.

## 1. Version and setup

| Item | Value |
|---|---|
| Release | InferGround 2026.12.21, build `8d6a9ec57`. The official throughput ([2.2](#22-official-throughput-c256-8192-in--1024-out), [3.1](#31-summary-c256-8192-in--1024-out)) and the `correctness` and `api` suites ([2.5](#25-accuracy-and-correctness)) have been measured on this build, and each change since 2026.12.14 as [2.6](#26-changes-since-20261214) says; the accuracy, correctness and cache tables in 2.5 are those of the 2026.12.14 release candidate, and the other results on this page are those of 2026.12.7 |
| Hardware | 8x NVIDIA B200 (183 GB HBM3e each, 1,000 W power limit), NVLink 5 all-to-all, in one node. Two such nodes were used (same GPUs, driver and power limit). Node B, called "the node of 3.1" or "the competitors' node" below, ran the competitor comparisons, the official runs of this release and of 2026.12.14 at the top of 2.2, and the long-conversation comparison in 2.6. Results marked "second node" ran on node A: among them the measurements of the changes in 2.6 unless they say otherwise, the step times of 5, 2026.12.14's release gates, and the newer-version checks and tuning sweeps of the competitor section; they are compared only with runs on node A, except the accuracy in 2.5, which is compared with SGLang's stored result from node B |
| Driver / CUDA | driver 580.159.04, CUDA 13.0 |
| Model | GLM-5.3 (`zai-org/GLM-5.3`, the FP8 checkpoint): 78 layers (3 dense, 75 MoE), 256 routed experts top-8 plus one shared expert, DeepSeek sparse attention (MLA with a top-2048 indexer; 21 layers run the indexer, the other 57 reuse the previous indexer's top-k), one MTP layer |
| Weight formats | FP8 e4m3 with 128x128 block scales for every projection and expert; router gate, MTP `eh_proj` and the vocabulary head BF16 |
| KV cache | FP8 e4m3 latent (576 B per token per layer) plus the FP8 indexer key (132 B per token per indexer layer) |
| Parallel layout | attention data parallel over 8 GPUs (32 running requests per GPU), experts parallel over 8 GPUs (32 routed experts per GPU); no tensor parallel |
| Speculative decoding | MTP with 3 draft tokens plus lookup drafts from the request's own history, on by default |
| MoE on verify and extend steps | DeepGEMM's Mega MoE kernel (dispatch, both expert GEMMs, SwiGLU and combine in one kernel), on by default since 2026.12.14 and not bitwise identical to 2026.12.7; `GLM53_MEGA_MOE_EXTEND=0` keeps prefill and mixed steps on the release kernels, `GLM53_MEGA_MOE_VERIFY=0` turns both off (see [2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)) |
| Prefill | chunked, 4,096 rows per GPU per step; prompt rows and verify rows share a step (mixed steps) |
| Context | up to 1,048,576 tokens per request (`--max-model-len`); with MTP drafts on, prompt plus `max_tokens` at most 1,048,572 |
| Prefix cache | off by default (`[scheduler] prefix_cache = true` turns on the GPU tier; the host-memory tier also needs `--kv-host-cache-size auto` or a size, see 2.2); every performance run below states its setting |
| **new** With the prefix cache on | `shortest_prefill_first = true`, `host_cache_write_policy = "write_back_async"` (with the host tier on and the disk tier off; write-through otherwise) and a KV pool of 1,146,880 tokens per GPU (`resident_tokens = 0`, auto); with the prefix cache off (the default) these stay as in 2026.12.14: arrival order, `write_through`, 1,048,576 tokens |

All runs on this page use the release defaults unless a row says otherwise.

## 2. Results of this release

### 2.1 Method

All numbers come from the test kit shipped in this repository (`testkit/`), run against a server the kit
starts itself.

- **Official throughput (`perf.official`)**: 512 requests, each 8,192 prompt tokens (ShareGPT text
  tokenized to fixed length, sent as token ids) and exactly 1,024 output tokens (`ignore_eos`), 256
  concurrent clients in a closed loop, greedy, streamed `/v1/completions`. The method follows SGLang's
  `bench_serving`: 64 warm-up requests, then a prefix-cache flush, 1 s pause, a synchronised start, and
  the window from release to the last response. Throughput is output tokens over that window.
  The InferGround runs use the release defaults, prefix cache off. The prompts share no prefixes, so
  with the cache on the window has no cache hits either; with 2026.12.7, turning it on moved throughput
  by -0.1% ([2026.12.14, 2.2](PERFORMANCE-v2026.12.14.md#22-official-throughput-c256-8192-in--1024-out))
  and by -0.3% in an earlier set of four runs per arm, both within the run-to-run spread. In
  2026.12.21 the prefix cache also turns on three defaults (1); with the cache on in both arms, they
  cost 0.9% on this method (2.6).
  TTFT and TPOT are per request percentiles. Every run's test-kit guard is `ok` (the client and the
  host did not limit it). An internal 200 ms GPU and host sampler, not part of this release, also runs
  beside each timed run; a host stall over 1 s inside the window voids the run.
- **Latency tiers (`perf.latency.c1/c16/c64`)**: closed-loop clients at concurrency 1, 16 and 64 sending
  short chat requests: the test kit's ShareGPT prompt set `prompts-512` (prompt text of 4 to 675 tokens,
  median 29, plus the chat template), streamed `/v1/chat/completions`, greedy, exactly 256 output tokens
  (`ignore_eos`); 32, 256 and 512 requests per tier. Each tier has an untimed warm-up at the same
  concurrency and a cache flush before it; TTFT and TPOT are per request percentiles. These requests are
  much shorter than the official ones, so the tiers show the decode step at small batches, not the
  official workload at lower concurrency.
- **Mixed load (`perf.mix`)**: five phases of 180 s each, real ShareGPT conversations plus the phase's
  special requests (greedy, temperature 0.7, JSON-schema output, client disconnects, and a soak mix of
  long documents, tools and structured output), all at concurrency 256; prefix cache off on both sides; the
  ratio is our output tokens per second over the competitor's on the same phase.
- **Correctness, accuracy and cache**: the `correctness` and `accuracy` suites, compared with the test kit's
  stored SGLang and vLLM results for the same weights and questions (2.5 says where each side ran), and
  the `cache` suite against the test kit's own gates.

Each reading says how many runs it is and whether it is a mean or a median.

### 2.2 Official throughput (C256, 8,192 in / 1,024 out)

**2026.12.21.** Build `8d6a9ec57`, release defaults (prefix cache off), node B (the node of the
competitor table in 3.1), 2026-12-19 to 2026-12-20: three runs.

| Run | Output tok/s | TTFT p50 / p90 | TPOT p50 |
|---|---:|---:|---:|
| 1 | 8,745.8 | 3.19 s / 17.41 s | 25.52 ms |
| 2 | 8,730.9 | 2.66 s / 17.39 s | 25.71 ms |
| 3 | 8,770.1 | 2.56 s / 17.37 s | 25.54 ms |
| **mean** | **8,748.9** (3 runs) | | |

- All 512 requests completed in every run, the test kit's guard was `ok`, and the sampler judged every
  run clean (no host stall in the timed window).
- Against 2026.12.14 on the same node (8,557.6, mean of 3, below) this is **+2.2%**. The changes since
  2026.12.14 are in [2.6](#26-changes-since-20261214).

**2026.12.14** (the release before, as on [its page](PERFORMANCE-v2026.12.14.md#22-official-throughput-c256-8192-in--1024-out);
node B, 2026-12-12, measured on main `3ecb0337a`, which the release candidate differs from only in the
start-up order of the host-memory tier and the version string): three server starts, one run each.

| Run | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---:|---:|---:|
| start 1 | 8,443.6 | 2.80 s / 17.5 s | 25.6 ms / 25.9 ms |
| start 2 | 8,606.3 | 2.92 s / 17.5 s | 25.6 ms / 25.9 ms |
| start 3 | 8,622.8 | 2.92 s / 17.5 s | 25.5 ms / 25.8 ms |
| **mean** | **8,557.6** (3 runs) | | |

Its comparison with 2026.12.7 on the same node (+17.2%, most of it DeepGEMM's Mega MoE kernel) is on
its page.

**Host-memory tier on** (measured with 2026.12.7, second node). With the host-memory tier on as well
(`--kv-host-cache-size auto`, 512 GiB on the second node) the same test gives
7,157.6 tok/s (mean of 2: 7,157.8, 7,157.4), 1.9% below the tier off measured in the same session
(7,299.1, mean of 2: 7,335.4, 7,262.7), with TPOT p50 about 2% higher and TTFT about the same. The
prompts share no prefixes, so the tier only costs here: every page is also written to host memory.
A large host-memory tier makes start-up longer: each GPU pins its share of the tier before the server
reports ready, so the slowest GPU decides when the server is ready. With 1,536 GiB (192 GiB per GPU) that
took 2 to 13 minutes in four starts on the two nodes. At most about 2 minutes of it is the kernel
reclaiming page cache, which is full right after the weights are read; the rest is the pinning itself,
which is slower than SGLang's (see 6).

**TTFT** (2026.12.14 against 2026.12.7, as on 2026.12.14's page). On the node of 3.1, 2026.12.14's
median TTFT is higher than 2026.12.7's (2.80-2.92 s against 2.58 s),
while the mean and the p90 are lower (6.72-6.80 s against 7.22-7.26 s, and 17.5 s against 19.5 s).
The requests of this test come in two groups. The first 256 arrive at once, about 2.1 million prompt
tokens, and queue for prefill: their TTFT runs from 0.9 to 21 s (mean 11.4 s, against 12.5 s), which
makes the high p90. The other 256 arrive one by one as earlier requests finish and wait for little more
than their own prompt: 0.7 to 3.6 s. The median falls at about the 90th percentile of this second group,
so it moves in whole mixed steps of about 0.3 s: start 1 has 2.80 s and starts 2 and 3 have 2.92 s, with
the same code. These requests wait longer since aligned prompt phases went on by default in 2026.12.14
([its 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)): on every
other prefill step each GPU starts the prompts it has not begun before continuing those it has, so a
prompt already begun waits one more step whenever a new one arrives, and first tokens now come eight at a
time every 0.64 s instead of one or seven every 0.36 s. The second group's mean TTFT went from
1.93-2.02 s to 2.06-2.22 s. In the measurement that turned the change on (second node), the median
went from 2.58-2.59 s to 2.93-3.31 s for +0.8% official throughput; Mega MoE on the prefill steps has
since shortened each step and taken back part of that. The median is below every competitor's in 3.1
(4.71 s and above). Keeping the throughput gain without the extra wait is a follow-up (see 6). In
2026.12.21's three runs the median is 2.56-3.19 s and the p90 17.37-17.41 s.

**Long agent conversations, host-memory tier on** (2026.12.14 release candidate's code and defaults).
The test kit's `perf.agent` replay (the AgentX corpus
of recorded coding-agent sessions, prompts that grow turn by turn and reuse 98% of their prefix) at
concurrency 256, with the prefix cache on and a 1,536 GiB host-memory tier, on the node of the
competitor table in 3.1, 2026-12-12, one run of the release candidate's code (`3ac1a64be`, the release
candidate without its version string):

| Total tok/s | Output tok/s | TTFT p50 / p90 | Prompt tokens served from the cache | Requests | Failed |
|---:|---:|---:|---:|---:|---:|
| 73,108 | 801.6 | 41.5 s / 250.4 s | 81.2% | 3,159 | 0 |

All eight GPUs had pinned their share (6.6 minutes for the slowest) before the server reported ready, and
the test's warm-up started after that. The SGLang run we had at the time used its default host tier,
about a third of this size, so its cache hit rate and throughput are not comparable with these. This
release's defaults with the prefix cache on, and SGLang with a 1,536 GiB host tier, on long multi-turn
conversations: see [2.6](#26-changes-since-20261214).
### 2.3 Other concurrencies

Measured with 2026.12.7. Closed loop, short chat prompts (median 29 prompt tokens) / 256 out, one run per
tier (see "Method"):

| Concurrency | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---:|---:|---:|---:|
| 1 | 129.3 | 44 ms / 288 ms | 7.4 ms / 8.3 ms |
| 16 | 1,220.5 | 75 ms / 91 ms | 12.4 ms / 13.8 ms |
| 64 | 3,831.7 | 88 ms / 101 ms | 15.3 ms / 17.4 ms |

The comparison with the other engines at these concurrencies is under "Latency tiers" in the competitor
section.

### 2.4 Mixed load

Measured with 2026.12.7. Same machine, prefix cache off on both sides, against SGLang (the configuration
given in its competitor entry), all phases at concurrency 256. Ratio of output tokens per second, mean over 12 batches of each
180 s phase:

| Phase | Concurrency | InferGround / SGLang |
|---|---:|---:|
| greedy | 256 | 5.57x |
| temperature 0.7 | 256 | 5.23x |
| JSON schema (10%) | 256 | 5.45x |
| client disconnects (5%) | 256 | 6.27x |
| soak mix (long documents, tools, structured output) | 256 | 4.52x |

The soak mix in detail: 9,490 against 2,100 output tok/s; TTFT p50 0.104 s against 0.596 s and p90
0.151 s against 22.5 s; 6,375 requests, none failed or cut short. Every request kind of the mix has a
lower p90 latency than on SGLang.

TTFT p50 and p90 are lower than SGLang's in every phase. The SGLang side is its stored baseline on the
same machine with the same phase definitions: SGLang at 20a491d1 with the launch command of its
competitor entry, except a context length of 20,480 (the mix has longer requests). The soak mix used
chunked prefill 65,536, the setting of its competitor entry. The four other phases were recorded earlier
with SGLang's published 32,768. At C256 that setting is about 10% slower on the official workload (4,424
against 4,903, both on the second node), so those four ratios would be somewhat lower against 65,536. We
have not rerun them.

Note: the soak mix was first defined at concurrency 384, where the ratio is 3.93x. It now runs at 256 like
the other phases.

With the prefix cache on (off is the release default), on the same machine, two runs per arm
alternated on, off, on, off, all at concurrency 256 and none failed:

| Phase | Output tok/s, on / off | TTFT p50, on / off | TTFT p90, on / off |
|---|---:|---:|---:|
| greedy | 14,527 / 14,392 (+0.9%) | 0.096 s / 0.096 s | 0.102 s / 0.106 s |
| soak mix | 10,848 / 9,467 (+14.6%) | 0.098 s / 0.103 s | 0.106 s / 0.158 s |

Turning the cache on cost no throughput or latency in either phase. The gain is most likely from prefix
hits among the soak mix's requests (the server's hit counters were not recorded in these runs); the
greedy phase moves within 1%. With no hits at all the cache costs at most 0.3% (see Method, official
throughput). What the cache takes is GPU memory: it holds pages in GPU memory that running requests do
not need and evicts them when they do.

### 2.5 Accuracy and correctness

**2026.12.21** (build `8d6a9ec57`, node B, 2026-12-19 to 2026-12-20): the `correctness` and `api`
suites pass; some cases are skipped, as in 2026.12.14. The tables below are those of the 2026.12.14
release candidate.

**Correctness** (2026.12.14 release candidate `436055eeb`, one run of the `correctness` suite in two parts, second
node, 2026-12-12 07:03 to 07:31 (UTC+7), SGLang as the reference). The launch is the one of the accuracy
rows below: release defaults plus the GPU prefix cache on, which the test kit adds. The cache checks add
the host-memory tier (512 GiB) and the disk tier where they test them. The two greedy passes flush the
cache first and had no cache hits. SGLang's and vLLM's figures are the test kit's stored results, also
recorded on the second node.

| Check | Result | Gate |
|---|---|---|
| greedy agreement, 506 prompts of 8,192 in / 1,024 out, two passes | 488 / 504 identical outputs vs SGLang (0.968) | >= 0.96, and not below the SGLang-vLLM pair on the same prompts (482 / 504) |
| our own run-to-run agreement | 493 / 504 | >= 0.94 (SGLang's own: 486 / 504) |
| logprobs vs SGLang | mean abs. error 0.033, top-1 match 0.994 | <= 0.05, >= 0.98 |
| speculative decoding on vs off, same prompts | 489 / 504 identical outputs (0.970) | >= 0.96 |
| cache hit vs no hit, 64 prompts per tier: GPU / host memory / disk | 0.844 / 0.813 / 0.828 identical (our own run-to-run without hits: 0.797 / 0.859 / 0.859) | >= 0.683 / 0.754 / 0.754 |
| logprobs on GPU cache hits | mean abs. error 0.571 (SGLang's: 0.683), argmax 32 / 32 | <= SGLang's + 0.05, all argmax |
| chat-path greedy divergence from SGLang (no earlier than vLLM's), sampling (distribution, top-k / top-p / min-p limits, not greedy), stop tokens, cache hits on generated text | pass | |

Greedy outputs of large MoE models are not bit-reproducible across engines (or across runs of one
engine) at batch 256; the gate is that we disagree with SGLang no more than SGLang and vLLM disagree
with each other.

**Cache** (2026.12.14 release candidate `436055eeb`, two checks of the `cache` suite, second node, 2026-12-12 19:20
to 19:35 (UTC+7)). The launch is the one above: release defaults plus the GPU prefix cache on. The
eviction check restarts the server with a 512 GiB host-memory tier and restores the launch afterwards.

| Check | Result | Gate |
|---|---|---|
| multi-turn chat: 256 conversations, each turn re-sends the whole history, replies of at most 128 tokens (1,257 turns) | 0.995 of the previous turn's prompt served from the cache | >= 0.8 |
| eviction under pressure: a working set twice the host-memory tier (2,486 documents of 32,000 characters), sent twice so that the second pass evicts what the first wrote | 0 failed requests (passes of 179.9 s and 180.3 s); the server passes its health check afterwards | 0 failed requests |

- The hit ratio counts only the previous turn's prompt as cacheable, not its reply, so it is a lower bound.
- The gates are the test kit's own; these checks have no competitor reference.

**Accuracy** (2026.12.14 release candidate `436055eeb`, one run per suite, second node, 2026-12-12 15:56 to 16:37
(UTC+7), three server starts: GPQA Diamond and GSM8K share one, MMLU-Pro and LongBench v2 have one each).
The test kit starts the server with the release defaults plus the GPU prefix cache on: it adds
`[scheduler] prefix_cache = true` to every accuracy and correctness launch. The host-memory tier is off.
The cache served 760,960 prompt tokens in GSM8K, whose five examples open every prompt, 768 in MMLU-Pro
and none in GPQA Diamond or LongBench v2. The reference is the test kit's stored SGLang result: SGLang
`20a491d1` with its official GLM-5.3 recipe (radix cache off), one run per suite on the node of 3.1 on
2026-11-21, with the same weights and the same questions.

| Suite | Questions | Decoding | InferGround | SGLang | z | Failed requests | Looping | Cut at the length limit |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| GPQA Diamond | 198 | sampled | 0.606 | 0.631 | 0.52 | 0 / 0 | 1 / 0 | 75 / 67 (p = 0.23) |
| GSM8K | 1,319 | greedy | 0.922 | 0.926 | 0.37 | 0 / 0 | 1 / 0 | 1 / 0 (p = 0.50) |
| MMLU-Pro (subset) | 1,400 | sampled | 0.827 | 0.813 | 0.98 | 0 / 0 | 1 / 1 | 106 / 118 |
| LongBench v2 | 178 | sampled | 0.640 | 0.657 | 0.33 | 0 / 0 | 2 / 0 | 11 / 13 |

- Columns with two numbers are InferGround / SGLang.
- Sampled is the model's recommended decoding (temperature 1.0, top-p 0.95) with reasoning on and at most
  16,384 output tokens. GSM8K is the 5-shot completion prompt, greedy, at most 512 tokens.
- z is the score difference over the combined standard error of the two scores. The gate is z <= 2;
  all four pass.
- Cut at the length limit: replies that reached the token limit with no answer yet. Where ours is higher,
  p is the one-sided Fisher exact test that this happens by chance.
- Looping: cut replies whose last 200 characters occur at least three times near their end. We read all
  five of ours. Four are reasoning that circles back on itself until the 16,384-token limit; the GSM8K one
  repeats the question in the few-shot format. None is malformed text. Over the four suites it is 5 of
  3,095 replies against SGLang's 1 of 3,095 (Fisher exact test p = 0.11).
- LongBench v2 skips the same 2 of 180 questions, longer than 500,000 characters, on both sides.
- These rows replace an earlier build's (2026-11-22: GPQA Diamond 0.667, GSM8K 0.921, MMLU-Pro 0.830,
  LongBench v2 0.629). The largest change, GPQA Diamond's 0.667 to 0.606, is 1.3 combined standard
  errors with sampled decoding over 198 questions.

**Lifecycle.** With the prefix cache on, the agent stage of `robust.lifecycle` did not schedule a 10,000-token prompt within its 15-minute limit while 384 concurrent short requests held the server full: a known limitation of this release, see [CHANGELOG, Known limitations](../../../CHANGELOG.md#known-limitations).

**Soak.** The 6-hour soak of this build is in progress; its result will be published on the next
release's performance page.

### 2.6 Changes since 2026.12.14

The official throughput at the top of 2.2 and the suite results at the top of 2.5 are this release's;
the other tables above are those of earlier releases, as each says. The changes of 2026.12.14 (Mega MoE
on all steps, aligned prompt phases and the others) and their measurements are on
[2026.12.14's page](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127). Each change below was measured
against the same build without it; each row and paragraph says how, and the runs are on the second node
unless they say otherwise.

| Change | Default | Official tok/s: without / with the change | Steps and latency | Greedy outputs |
|---|---|---|---|---|
| Sparse-attention selection with SGLang 1.0.0's deterministic top-k kernel | always | 8,682 / 8,747 (4 runs each), +0.75%, every run with the change above every run without it | TTFT p50 2.84 -> 2.96 s, p90 17.43 -> 17.30 s; TPOT p50 25.50 -> 25.38 ms, p90 25.82 -> 25.68 ms. Long contexts, 8 requests a GPU, GPU time of a decode step: 26.3-26.6 -> 25.2-25.4 ms with a longest request of 120,000 tokens, 29.8-29.9 -> 26.0 ms with 320,000, 34.5-34.8 -> 26.2 ms with 600,000 (2 runs each) | same selected rows, except where the 2,048th score is exactly zero (see below) |

The new selection kernel can differ from the old one in one case. When the
2,048th score of a row is exactly zero, and the zero scores of that row are
partly +0 and partly -0, the old kernel ranks +0 above -0, while the new one
treats them as equal and keeps the smaller position. The scores of the rows
kept are equal in both. This has only been seen with made-up scores: none of
the 60 sets of scores stored from real requests has a zero score, and on all
of them the two kernels give the same result byte for byte.

**Defaults that change speed.**

| Change | Default | Official method: without / with the change | Other measurements | Outputs |
|---|---|---|---|---|
| Shortest prefill first, write-back with the steps running on (host tier on, disk tier off), and a 9.4% larger KV pool, all three only with the prefix cache on | on with the prefix cache; with it off (the default and the official method) nothing changes | Official method with the prefix cache and a 256 GiB host tier on in both arms (second node, three runs each, alternated, no prompt repeats so nothing hits): 8,634 / 8,559 output tok/s (-0.9%); TTFT p50 2.73 -> 2.28 s, p90 17.27 -> 17.52 s; TPOT p50 25.43 -> 25.89 ms (+1.8%, every run with them slower than every run without), p90 25.73 -> 26.11 ms. Agentic multi-turn load (below) 85,671 -> 188,174 total tok/s | the schedule and the cache's copies change, not the arithmetic; cache equivalence: see below |

**Long multi-turn conversations.** The agentic load replays 256 concurrent
conversations whose prompts grow turn by turn (up to about a million tokens),
with the prefix cache and a 1,536 GiB host tier on; figures are for the first
13 minutes, on the competitors' node. One run of each configuration, except
the long-prompt rule (two runs, both shown) and the interval alone (mean of
three).

| | 2026.12.14 defaults | 2026.12.21 defaults | with the long-prompt rule (off by default; two runs) | with `prefill_decode_interval = 32` alone | SGLang 2544c9a (long-conversation configuration, see below) |
|---|---:|---:|---:|---:|---:|
| Total tok/s | 85,671 | 188,174 | 246,409 / 247,737 | 243,071 | 137,599 |
| Output tok/s | 736 | 1,281 | 1,684 / 1,758 | 1,741 | 975 |
| Prefix cache hit rate | 0.73 | 0.96 | 0.964 / 0.966 | 0.97 | 0.97 |
| TTFT p50 / p90 | 22.1 / 106 s | 4.7 / 87 s | 4.9 / 57 s, 4.3 / 53 s | 5.9 / 78 s | 13.3 / 115 s |
| Time between tokens p50 / p90 | 117 / 171 ms | 32 / 109 ms | 24 / 35 ms, 25 / 34 ms | 23 / 29 ms | 28 / 33 ms |

**Known shortfall: time between tokens at p90.** With the 2026.12.21
defaults, our time between tokens at p90 on this load is 109 ms against
SGLang's 33 ms (median 32 against 28 ms). A prefill step stops decoding on its
GPU for the whole step, and with long prompts many such steps run while few
requests decode. The long-prompt rule holds prefill back only for long
prompts, so that decoding runs between them; it is off by default and four
keys turn it on (see the quick start, "Serve"):
`prefill_decode_interval = 32`, `prefill_interval_long_prompt = 16384`,
`prefill_interval_min_decode = 2`, `prefill_interval_fill = 75`. On this load
it brings that p90 to 34-35 ms and the total to 246,409-247,737 tok/s (two
runs). Its costs, from the same runs against the defaults:

| | 2026.12.21 defaults | with the long-prompt rule (two runs) |
|---|---:|---:|
| First token, more than 32,768 uncached tokens, p50 / p90 | 11.4 / 28 s | 18.1-22.4 / 71-83 s |
| First token, at most 2,048 uncached tokens, p50 / p90 | 1.8 / 28 s | 2.6-3.2 / 19-20 s |
| Decode step p99 | 38.0 ms | 78.9-87.8 ms |

With 16 requests decoding, a new 106,496-token prompt got its first token
19.9 s later (26.9 s instead of 7.1 s; second node, mean of three); with 0 and
2 requests decoding it took 0.981 and 0.989 of the default's time. The rule goes by prompt length, and the official
method is not affected: with the four keys on, output throughput is 0.997 of
the default's with its 8,192-token prompts and 0.998 with 32,768-token prompts
(second node, three runs each, alternated). `prefill_decode_interval = 32`
alone, as SGLang's long-conversation configuration runs it, also brings the
p90 down (29 ms) but costs 61% of the official throughput (3,460 against
8,803 output tok/s), because it holds back every prompt.

**Which SGLang configuration each comparison uses.** The two SGLang figures
come from different configurations, each SGLang's best configuration for that
load, and no single SGLang configuration serves both. The official comparison
runs SGLang's official C256 recipe (no prefill-decode interval, radix cache
off). The long-conversation comparison runs SGLang 2544c9a with its radix cache
and HiCache (write-back, 1,536 GiB host tier), shortest-prefill-first
scheduling and `--prefill-decode-interval 32`. SGLang's interval rule holds
back prefill at least as strictly as ours: after every prefill step, the next
32 rounds decode even when the running batch is small. Its official recipe
prefills each 8,192-token prompt in two 4,096-token steps per GPU, as we do,
so we expect SGLang's official run with the interval on to be held back as
our interval alone is (0.39 of default in our measurement); we have not
measured SGLang this way.

With the 2026.12.21 defaults our long-conversation total is 1.37 times
SGLang's, and our official throughput 1.79 times SGLang's (each measured on the
same node as the SGLang run it is compared with). With the long-prompt rule
turned on, the long-conversation total is 1.79-1.80 times SGLang's (two runs),
at the costs above, while the official throughput stays as with the defaults.

One run of the cache equivalence check with the long-conversation settings
fell short of its line (host tier: 0.844 of outputs equal to the uncached
ones, line 0.85, one prompt short). Six more runs of the same build, three
with write-back and three with write-through, alternated, all passed (159 and
157 of 192 equal); the check does not separate the two policies.

## 3. Competitors

Same machine, same weights, same test kit and method as described under "Method" above (`perf.official` and
`perf.latency`; how each engine's prefix cache is handled before the timed window is under "Measure a
competitor" in "How to reproduce"), all engines on the same node.
Each engine was tuned for this workload; below are its version, the best configuration we found, the
full launch command and why we believe it is the best. Engine versions released after 2026-12-02
00:00 UTC were not tested.

Every engine runs the same layout as InferGround: attention data parallel over 8 GPUs and experts
parallel over 8 GPUs (DP8 + EP8). Tensor-parallel layouts are not compared. In the SGLang and
TensorRT-LLM launch commands, `--tp 8` and `--tp_size 8` set the number of GPUs; attention data
parallel (`--enable-dp-attention --dp 8`, `enable_attention_dp: true`) replaces tensor parallel for
attention, and `--ep 8` / `--ep_size 8` puts the experts in expert parallel.

### 3.1 Summary (C256, 8,192 in / 1,024 out)

| Engine | Version | Output tok/s | Runs | TTFT p50 / p90 | TPOT p50 / p90 | 2026.12.21 / engine | 2026.12.14 / engine |
|---|---|---:|---|---:|---:|---:|---:|
| InferGround | 2026.12.21 (build `8d6a9ec57`, see 2.2), 2026-12-19 to 2026-12-20 | 8,748.9 | mean of 3 (8,745.8, 8,730.9, 8,770.1) | 2.56-3.19 s / 17.37-17.41 s | 25.52-25.71 ms / 25.79-25.81 ms | 1.00x | |
| InferGround | 2026.12.14 (measured on `3ecb0337a`, see 2.2), 2026-12-12 | 8,557.6 | mean of 3 (8,443.6, 8,606.3, 8,622.8) | 2.80-2.92 s / 17.5 s | 25.5-25.6 ms / 25.8-25.9 ms | | 1.00x |
| TensorRT-LLM | 1.3.0 | 6,176 | mean of 2 (6,392.9, 5,959.5) | 4.71-5.06 s / 22.6 s | 29.5-30.2 ms / 31.1-31.5 ms | 1.42x | 1.39x |
| SGLang | main at 20a491d1 | 4,891.6 | mean of 2 (4,912.4, 4,870.7) | 18.1 s / 31.0-31.1 s | 32.8-33.2 ms / 45.6-46.1 ms | 1.79x | 1.75x |
| vLLM | 0.33.0 | 4,820.4 | mean of 2 (4,854.8, 4,785.9) | 5.04-5.05 s / 33.0-33.4 s | 44.8-45.7 ms / 45.5-46.4 ms | 1.81x | 1.78x |
| DeepInfer | | not supported | | | | | |

All rows are from the same node (node B). The competitor rows are from the 2026.12.7 measurements
(engine versions available on 2026-12-02); the 2026.12.14 row was measured on 2026-12-12 and the
2026.12.21 row on 2026-12-19 to 2026-12-20, and the competitors were not run again in those windows.
The comparison with 2026.12.7 is on [2026.12.14's page](PERFORMANCE-v2026.12.14.md#31-summary-c256-8192-in--1024-out).

Every run above was judged clean by the sampler (no host stall in the timed window). The host was
busier during the second TensorRT-LLM run (load average 33 against 9-14 for the other rows); its
window had no stall, so both runs count.

**Newer versions** (second node, one run each, same launch command as the engine's row above):

| Engine | Version | Output tok/s | Against the version used above, same node |
|---|---|---:|---|
| SGLang | 20a491d1 (used above) | 4,903.3 | |
| SGLang | 0.5.23 | 5,000.4 | +2.0% |
| SGLang | 1.0.0 | 4,962.7 | +1.2% |
| vLLM | 0.33.0 (used above) | 4,793 (mean of 2) | |
| vLLM | 0.34.0 | 4,825.6 | +0.7% |

All three differences are within the run-to-run noise of a single sample, so the comparison keeps the
versions that were tuned. Using the best newer number would move 2026.12.21 / SGLang from 1.79x to
about 1.75x. vLLM 0.34.0 turns FlashInfer off when the `flashinfer-cubin` package is absent and no CUDA
compiler is on `PATH`. FlashInfer 0.7.3 ships its kernels in `flashinfer-jit-cache` and publishes no
`flashinfer-cubin`, so 0.34.0 needs `VLLM_HAS_FLASHINFER_CUBIN=1` to start with this launch command.

### 3.2 Latency tiers (short chat prompts / 256 out, closed loop, one run per tier)

Measured with 2026.12.7. Same requests as under "Other concurrencies": the test kit's `prompts-512` chat prompts (median 29
prompt tokens), 256 output tokens each.

| Concurrency | Engine | Output tok/s | TTFT p50 / p90 | TPOT p50 / p90 |
|---:|---|---:|---:|---:|
| 1 | InferGround | 129.3 | 44 ms / 288 ms | 7.4 ms / 8.3 ms |
| 1 | TensorRT-LLM | 123.5 | 248 ms / 279 ms | 7.1 ms / 7.8 ms |
| 1 | SGLang | 89.5 | 243 ms / 252 ms | 10.2 ms / 10.6 ms |
| 1 | vLLM | 158.0 | 81 ms / 98 ms | 6.0 ms / 6.7 ms |
| 16 | InferGround | 1,220.5 | 75 ms / 91 ms | 12.4 ms / 13.8 ms |
| 16 | TensorRT-LLM | 976.1 | 906 ms / 1,754 ms | 11.8 ms / 13.8 ms |
| 16 | SGLang | 668.4 | 266 ms / 452 ms | 22.8 ms / 25.2 ms |
| 16 | vLLM | 1,260.0 | 95 ms / 144 ms | 11.2 ms / 15.1 ms |
| 64 | InferGround | 3,831.7 | 88 ms / 101 ms | 15.3 ms / 17.4 ms |
| 64 | TensorRT-LLM | 3,185.7 | 595 ms / 2,183 ms | 14.3 ms / 17.3 ms |
| 64 | SGLang | 1,618.6 | 424 ms / 607 ms | 39.1 ms / 45.6 ms |
| 64 | vLLM | 3,301.5 | 125 ms / 400 ms | 17.5 ms / 22.1 ms |

The host was busy during the TensorRT-LLM latency run (load average up to 118, against under 18 for the
other engines). The latency tiers have no stall check, so its TTFT figures may be pessimistic. TPOT is
less sensitive to host load.

### 3.3 TensorRT-LLM

- **Version**: 1.3.0 (PyPI wheel, PyTorch backend), torch 2.14.0+cu130.
- **Launch**:

  ```bash
  trtllm-serve serve <weights> --served_model_name glm-5.3 --tp_size 8 --ep_size 8 --pp_size 1 \
    --max_batch_size 32 --max_num_tokens 8192 --max_seq_len 10240 --config config.yml
  ```

  ```yaml
  cuda_graph_config: {enable_padding: true, max_batch_size: 32}
  enable_attention_dp: true
  attention_dp_config: {batching_wait_iters: 0, enable_balance: true, timeout_iters: 60}
  enable_chunked_prefill: true
  kv_cache_config: {enable_block_reuse: false, free_gpu_memory_fraction: 0.8, dtype: fp8}
  speculative_config: {decoding_type: MTP, num_nextn_predict_layers: 3}
  stream_interval: 10
  moe_config: {backend: DEEPGEMM}
  ```

- **Why this configuration**: the layout (attention data parallel over 8 GPUs, experts parallel, 32
  requests per GPU) is the one TensorRT-LLM's own C256 throughput tests use for DeepSeek sparse attention
  models; the FP8 MoE backend is the one the GLM-5 deployment guide prescribes on B200. Tried (second
  node, one run each):

  | Variant | Output tok/s | Note |
  |---|---:|---|
  | MTP 3, max_num_tokens 8192 (chosen) | 6,298.7 and 5,983.5 | the host was busy during both runs; the clean runs are in the summary table |
  | MTP 1 | 5,161.4 | TPOT p50 38.7 ms |
  | MTP 3, max_num_tokens 16384 (KV fraction 0.8, and again at 0.6) | did not start | out of memory: the DeepGEMM MoE workspace for 16,384 tokens (48 GiB per GPU) is requested before the KV pool is sized, so a smaller KV fraction does not help |

### 3.4 SGLang

- **Version**: main at commit 20a491d1 (2026-08-27), the version the configuration was tuned on; the
  releases 0.5.23 and 1.0.0 were measured with the same command (see "Newer versions").
- **Launch** (the three `NVSHMEM_*` variables turn off the network transport on a single node):

  ```bash
  NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST=mlx5_99 NVSHMEM_REMOTE_TRANSPORT=none \
  python -m sglang.launch_server --model-path <weights> --served-model-name glm-5.3 --tp 8 --dp 8 \
    --enable-dp-attention --ep 8 --moe-a2a-backend deepep --deepep-mode auto --kv-cache-dtype fp8_e4m3 \
    --context-length 10240 --disable-radix-cache --enable-metrics --stream-interval 1 \
    --mem-fraction-static 0.85 --chunked-prefill-size 65536 --max-running-requests 256 \
    --speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 --tool-call-parser glm47 --reasoning-parser glm45
  ```

- **Why this configuration**: it is SGLang's published balanced GLM-5 recipe for B200 (data-parallel
  attention, DeepEP, EAGLE 1-1-2), with the chunked prefill size raised from 32,768 to 65,536 (8,192 rows
  per GPU), the best of the sweep below. The sweep ran on the second node during tuning, with an earlier
  version of the client; the chosen and base configurations were re-measured with this page's method:

  | Variant | Output tok/s (tuning) | This page's method |
  |---|---:|---:|
  | chunked prefill 65,536 (chosen) | 4,901 | 4,891.6 (mean of 2, summary table) |
  | chunked prefill 131,072 | 4,851 | |
  | chunked prefill 32,768 (published recipe) | 4,398 | 4,424 (mean of 2) |
  | chunked prefill 32,768 with `SGLANG_ENABLE_SPEC_V2=1` | 4,398 | |
  | EAGLE 3-1-4 | did not start | new kernel-cache misses during CUDA graph capture in four consecutive attempts |
  | two-batch overlap | not supported | SGLang refuses it with GLM-5.3's shared indexer top-k ("not supported with DSA index-topk sharing") |

### 3.5 vLLM

- **Version**: 0.33.0; 0.34.0 measured as well (see "Newer versions").
- **Launch** (0.34.0 additionally needs `VLLM_HAS_FLASHINFER_CUBIN=1`, see "Newer versions"):

  ```bash
  python -m vllm.entrypoints.openai.api_server --model <weights> --served-model-name glm-5.3 \
    --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
    --all2all-backend flashinfer_nvlink_one_sided --attention-backend FLASHINFER_MLA_SPARSE \
    --kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.90 --max-model-len 10240 --max-num-seqs 40 \
    --max-num-batched-tokens 4096 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45
  ```

- **Why this configuration**: speculative depth and batch-token sweep (second node):

  | Variant | Output tok/s |
  |---|---:|
  | MTP 3, max-num-batched-tokens 4096 (chosen) | 4,791 |
  | MTP 2 | 4,573 |
  | MTP 1 | 4,337 |
  | MTP 3, max-num-batched-tokens 8192 | 4,326 |

  Dual-batch overlap and expert load balancing (EPLB) did not run with this model.

### 3.6 DeepInfer

Not supported: DeepInfer (github.com/deepseek-ai/DeepInfer, checked at commit a679bb86) implements only the
DeepSeek and DeepSeek-VL model families (`deepinfer/model_executor/models`); there is no GLM model.

### 3.7 Where the others are better or equal

- **vLLM at low concurrency.** At concurrency 1 its TPOT p50 is 6.0 ms against our 7.4 ms, and it delivers
  158 against 129 output tok/s. At concurrency 16 it is still ahead: 11.2 against 12.4 ms, 1,260 against
  1,221 tok/s. Our TTFT is lower at both (44 against 81 ms, 75 against 95 ms). From concurrency 64 on we are
  ahead on both.
- **TensorRT-LLM's decode step.** Its TPOT p50 is as fast as ours or slightly faster at every
  concurrency measured with 2026.12.7: 7.1 / 11.8 / 14.3 ms against our 7.4 / 12.4 / 15.3 ms at
  1 / 16 / 64, and 29.5-30.2 ms against 30.3-30.4 ms at 256. At 256 2026.12.21 is faster
  (25.52-25.71 ms; 2026.12.14: 25.5-25.6 ms); 1 / 16 / 64 have not been measured on 2026.12.14 or
  2026.12.21 yet. Its throughput gap is on the prefill side: TTFT p50 at C256 is 4.7-5.1 s against our
  2.6 s with 2026.12.7 (2.56-3.19 s with 2026.12.21).
- **SGLang**: none of the measured points.

## 4. How to reproduce

Every number on this page comes from the test kit in `testkit/`. The commands below are the ones we
ran, with machine-specific paths replaced by variables.

### 4.1 What you need

- **Machine**: one node with 8x B200, nothing else running on it. Results from different machines are
  not comparable; compare engines only on the same node.
- **Weights**: `zai-org/GLM-5.3` at revision `c5087a76d148760811ffbdedfe6ff9f194e46e38`. Every weight,
  configuration, tokenizer and chat-template file we ran matches that revision by SHA-256. The next
  revision (`ba32f8c1`) changes only the chat template's reordering of tool results. Throughput runs
  send token ids and do not use the template.

  ```bash
  hf download zai-org/GLM-5.3 --revision c5087a76d148760811ffbdedfe6ff9f194e46e38 --local-dir $W
  ```

- **InferGround**: the 2026.12.21 release, built as in the GLM-5.3 quick start
  (`docs/en/quickstart-glm53.md`):

  ```bash
  ./build.sh --model glm53 --hw b200x8      # produces target/release/inferground
  export IG=$PWD/target/release/inferground
  ```

- **Test kit**: Python 3.10 or newer (we used 3.12). The `corpus` extra is needed once, to generate
  the official corpus. Install it from the repository root:

  ```bash
  python3 -m venv ~/tk && . ~/tk/bin/activate
  pip install -e 'testkit[corpus]'
  ```

  The commands below use the `testkit` command that this puts on the `PATH`, which works from any
  directory. `python -m testkit` works too, except at the repository root, where the `testkit/`
  directory shadows the installed package.

- **Competitors**, each in its own Python 3.12 environment. The launch commands and the reasons for each
  configuration are in the engine's own entry in the competitor section above.
  - TensorRT-LLM: `pip install tensorrt_llm==1.3.0 --extra-index-url https://pypi.nvidia.com`
    (torch 2.14.0+cu130).
  - SGLang: source at commit `20a491d1d311553bbab3f22e19bbafb86ef3c0cc`, with torch 2.14.1+cu130,
    sglang-kernel 0.4.10 and FlashInfer 0.7.2. The newer releases measured as a check install with
    `pip install sglang==0.5.23` or `sglang==1.0.0`.
  - vLLM: `pip install vllm==0.33.0` (torch 2.14.0+cu130, FlashInfer 0.7.2). The newer release measured
    as a check installs with `pip install vllm==0.34.0`.

### 4.2 Prepare the official corpus

The official workload is the corpus `official-c256-sharegpt-glm53` of `testkit/data/MANIFEST`: 512
prompts of exactly 8,192 GLM-5.3 tokens, built from ShareGPT the way SGLang's `bench_serving` builds
its random dataset (seed 42). The token ids are not distributed; you generate them locally:

```bash
testkit data import official-c256-sharegpt-glm53 --allow-network
# prints: official-c256-sharegpt-glm53: ok (34ac28687315e7d585712aa9ea7e64f5d1a92c58dedcc38cb268d1f5134d3813)
```

The command downloads ShareGPT and the tokenizer files of `zai-org/GLM-5.3` at the revision pinned in
the manifest (`aca966e4e02791568aa6a4ced368624b3d897f42`; no model code runs; its `tokenizer.json`
and `tokenizer_config.json` are byte-identical to those of the weights revision above), samples the
prompts,
and checks the result against the manifest's SHA-256,
`34ac28687315e7d585712aa9ea7e64f5d1a92c58dedcc38cb268d1f5134d3813`. A mismatch is an error, and a
run on a corpus that does not match is not comparable with this page. `--tokenizer DIR` uses a local
tokenizer directory instead of downloading one. The corpus is cached in `testkit/data/cache` (or
`$TESTKIT_DATA`) for the runs below.

### 4.3 Measure InferGround

The test kit starts the server with the release defaults, waits until it is ready, runs the case and
stops it. Start it once per run: the official number on this page is the mean of three runs.

```bash
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-official-1
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-official-2
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-official-3

testkit run --model glm53 --hw b200x8 --suite perf --only perf.latency \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-latency
```

`perf.official` runs once per start by default; `--set perf.repeats=N` repeats it inside one start and
reports the median. The page reports one run per start.

The verdict of `perf.official` compares the result against the baseline stored in `testkit/baselines`
and fails above 2% regression. The numbers themselves are in `result.json` (see "Read the result"
below).

`perf.mix` needs a competitor's `perf.mix` baseline from the same machine (see "Measure a competitor"
below). Without one the case is an error. With the baseline merged:

```bash
testkit run --model glm53 --hw b200x8 --suite perf --only perf.mix \
  --launch $IG --model-path $W --ready-timeout 1800 --out runs/ig-mix
```

The test kit turns InferGround's prefix cache off for `perf.mix` and checks it with
`serve --print-config` before measuring.
Add `--set perf.mix_prefix_cache=on` to measure it with the prefix cache on instead (no competitor
comparison; pass `--serve-args "--config <file>"` with `prefix_cache = true` under `[scheduler]`).
The phases run one after another on the same server and the cache is not flushed between them, so with
the cache on a phase can also hit prefixes left by the phases before it.

### 4.4 Measure a competitor

Competitors are measured with `testkit baseline`. It runs the same cases and records the result with
its provenance in `<out>/baselines`; the baselines in your checkout are not touched (`--into-tree`
would replace them). `--launch-cmd` is split like a shell command line but not run
through a shell: put environment variables after `env`, and keep `{port}`, which the test kit fills in.

```bash
SGL="env NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST=mlx5_99 NVSHMEM_REMOTE_TRANSPORT=none \
python -m sglang.launch_server --model-path $W --served-model-name glm-5.3 --host 127.0.0.1 --port {port} \
--tp 8 --dp 8 --enable-dp-attention --ep 8 --moe-a2a-backend deepep --deepep-mode auto \
--kv-cache-dtype fp8_e4m3 --context-length 10240 --disable-radix-cache --enable-metrics \
--stream-interval 1 --mem-fraction-static 0.85 --chunked-prefill-size 65536 --max-running-requests 256 \
--speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
--speculative-num-draft-tokens 2 --tool-call-parser glm47 --reasoning-parser glm45"

# once, untimed: lets the engine compile its JIT kernels for every shape the timed runs will use
testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGL" \
  --model glm53 --hw b200x8 --suite perf --only perf.official --prewarm --quick --warmup-sweep 10240 \
  --launch-cmd "$SGL" --dialect sglang --ready-timeout 1500 --out runs/sgl-prewarm

testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGL" \
  --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$SGL" --dialect sglang --ready-timeout 1500 --out runs/sgl-official-1
```

Repeat the timed command for the second start (`--out runs/sgl-official-2`), and use
`--only perf.latency` for the latency tiers.

vLLM and TensorRT-LLM run the same way:

```bash
VLLM="python -m vllm.entrypoints.openai.api_server --model $W --served-model-name glm-5.3 \
--host 127.0.0.1 --port {port} --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
--all2all-backend flashinfer_nvlink_one_sided --attention-backend FLASHINFER_MLA_SPARSE \
--kv-cache-dtype fp8_e4m3 --gpu-memory-utilization 0.90 --max-model-len 10240 --max-num-seqs 40 \
--max-num-batched-tokens 4096 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":3}' \
--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm45"
testkit baseline --engine vllm --engine-version 0.33.0 --engine-config "$VLLM" \
  --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$VLLM" --dialect vllm --ready-timeout 1500 --out runs/vllm-official-1

TRT="trtllm-serve serve $W --served_model_name glm-5.3 --host 127.0.0.1 --port {port} --tp_size 8 \
--ep_size 8 --pp_size 1 --max_batch_size 32 --max_num_tokens 8192 --max_seq_len 10240 --config $PWD/config.yml"
testkit run --model glm53 --hw b200x8 --suite perf --only perf.official \
  --launch-cmd "$TRT" --dialect vllm --ready-timeout 1800 --out runs/trt-official-1
```

`config.yml` is the TensorRT-LLM file in its competitor entry. `testkit baseline` has no TensorRT-LLM
engine name, so TensorRT-LLM runs with `testkit run`, which speaks to its OpenAI-compatible server in
the vLLM dialect. Its `perf.official` verdict then compares it against InferGround's baseline and
fails; read its numbers from `result.json` as for the others.

How each engine's cache is handled before the timed window:

- **InferGround and SGLang**: the test kit calls `/flush_cache` after the 64 warm-up requests. SGLang
  also runs with `--disable-radix-cache`.
- **TensorRT-LLM**: block reuse is off in `config.yml`. The flush call returns 404, and there is
  nothing to flush.
- **vLLM**: prefix caching is on (its default). Its flush endpoint `/reset_prefix_cache` is served only
  with `VLLM_SERVER_DEV_MODE=1`, which our runs did not set, so the call returned 404. The 64 warm-up
  copies of the first prompt therefore stay cached. Everything else in the window is a different
  8,192-token prompt. vLLM's own prefix-cache hit rate at the end of the run was 9.6%, about what the
  warm-up copies alone account for. Any effect favours vLLM.

For `perf.mix`, record the competitor's baseline with the context length raised to 20,480 (the mix has
longer requests), merge it into the baseline tree, then run InferGround's `perf.mix`:

```bash
SGLMIX=${SGL/--context-length 10240/--context-length 20480}
testkit baseline --engine sglang --engine-version 20a491d1 --engine-config "$SGLMIX" \
  --model glm53 --hw b200x8 --suite perf --only perf.mix \
  --launch-cmd "$SGLMIX" --dialect sglang --ready-timeout 1500 --out runs/sgl-mix
testkit baseline-merge runs/sgl-mix/baselines --apply
```

The test kit reads SGLang's prefix-cache state from `/get_server_info` and refuses to measure if the
cache is on.

### 4.5 Read the result

Each run writes `<out>/result.json`. The page's tables come from these fields:

| Page | `result.json` |
|---|---|
| official output tok/s | `cases[].metrics.runs[].output_tok_per_s` of `perf.official` |
| official TTFT / TPOT p50, p90 | `cases[].metrics.runs[].ttft_s.p50`, `.p90`, and `tpot_s.p50`, `.p90` |
| latency tiers | `cases[].metrics` of `perf.latency.c1`, `.c16`, `.c64`: `output_tok_per_s`, `ttft_s`, `tpot_s` |
| mixed load, per phase | `cases[].metrics.phases.<phase>.output_tok_per_s`, `ttft_p50_s`, `ttft_p90_s`; the ratio to the competitor in `cases[].metrics.vs_reference` |
| host check | `guard.guard` (`ok` when the client and host were not the bottleneck) |

```bash
python - runs/ig-official-1/result.json <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
for c in r["cases"]:
    for s in c["metrics"].get("runs", [c["metrics"]]):
        print(c["id"], s["output_tok_per_s"], s["ttft_s"]["p50"], s["tpot_s"]["p50"])
print("guard", r["guard"]["guard"])
EOF
```

`testkit compare A B` lists two runs case by case (verdicts and the metrics that changed). Add
`--reference` when `B` is a competitor.

### 4.6 Keep the comparison fair

- **One node, starts alternated.** Run every engine on the same node in the same session, alternating
  engines between starts, and take at least two starts per engine. Report the mean and each run.
- **Clean host.** While a perf case runs, the test kit's guard samples the client and the host every
  2 s and records whether either limited the run: `guard.guard` in `result.json` is `ok`,
  `TEST_BOUND`, `HOST_BOUND`, `STALL` or `HOST_BOUND_UNKNOWN`. Discard runs that are not `ok`. Every
  run on this page is `ok`. Our runs also had a finer internal check beside them, a 200 ms GPU and
  host sampler that voids a run on any host stall over 1 s inside the timed window; it is not part of
  this release.
- **Warm JIT caches first.** Engines that compile kernels at run time (SGLang, TensorRT-LLM, vLLM)
  should get the untimed prewarm run above before the timed starts. Otherwise the first timed start
  pays for compilation.
- **Expected spread.** Our three official runs of this release differ by up to 0.45% (8,730.9 to
  8,770.1); 2026.12.7's two starts differed by 0.9% (7,336.9 and 7,270.1), and the test kit's baseline
  for 2026.12.7 had a run-to-run spread of 0.85% over three starts. SGLang's two starts
  differ by 0.9% and vLLM's by 1.4%; TensorRT-LLM's differ by 7% on a busier host. A difference of 2%
  or less between two single runs is within noise.

## 5. Distance to the hardware limit

### 5.1 Method

The attainable bound is built from the work we can actually do next: the measured time of this tree
minus the expected gain of each concrete item under "Next optimizations", with the overlap between
items taken out. Each item states what changes, the measurement it rests on, a gain range and the
constraint it runs into. The bound therefore moves only when an item is added, measured or dropped.

It counts only items that fit the rules this work runs under: the same numerical precision, greedy
outputs bitwise identical to the release, and kernels taken from existing implementations. New device
kernels, generated GEMM kernels and changes to a GEMM's implementation are each decided separately.
Items that need one of these rules relaxed are shown separately.

A theoretical bound, from the workload's demand and the peaks measured on this machine, is shown
for reference only; the text says why the distance to it is not work we can do today.

### 5.2 Attainable bound

This section was worked out before Mega MoE was on by default and has not been recomputed for it or
for 2026.12.21: it describes the path without Mega MoE (`GLM53_MEGA_MOE_VERIFY=0`). 2026.12.21 measures
8,748.9 tok/s (2.2), above the attainable bound below and at 48% of the theoretical bound; with Mega MoE
on, items 1 and 3 of [Next optimizations](#6-next-optimizations) no longer apply.

On the second node, where this section's step times were measured, 2026.12.7's run takes 71.2 s
(524,288 output tokens / 7,368 tok/s); the mean over the 11 release runs measured since is the same,
71.24 s. The tree of this section, with the three changes in [2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127), saves 1.35 s
outside the tail, so with a tail of average length it runs about 69.9 s (about 7,500 tok/s; see the same
place for how this relates to the measured +0.48%).

An earlier version of this section put the neutral bound at 8,180 tok/s (90% for 2026.12.7), from
eight items worth 7.1 s together. Every one of them has since been measured or checked; [Next optimizations](#6-next-optimizations) says
what closed each. Under the rules above one item is left:

| | Pessimistic | Neutral | Optimistic |
|---|---:|---:|---:|
| This tree, average tail | 69.9 s | 69.9 s | 69.9 s |
| Item 1, verify-step expert GEMM | 0 s | -0.6 s | -1.2 s |
| **Attainable run time** | 69.9 s | **69.3 s** | 68.7 s |
| **Attainable throughput** | 7,500 tok/s | **7,570 tok/s** | 7,630 tok/s |
| **2026.12.7 reaches** | 98% | **97%** | 97% |

Items 2 and 3 need a rule relaxed: both change the order of a sum, so outputs are no longer bitwise
identical to the release (at the same precision), and item 2 also needs generated GEMM kernels. With
them as well, the run would take 68.7 / 66.6 / 63.6 s (7,630 / 7,870 / 8,240 tok/s). Items 1 and 3 act
on different parts of the verify step and item 2 on the prefill steps, so no overlap is taken out.
Verify steps already run near the 1,000 W cap (962 W), so part of item 1's gain may come back as a
lower clock, which its pessimistic value allows for.

For reference, the best engine measured on the same node, TensorRT-LLM, reaches 6,176 tok/s.

**Theoretical bound, for reference.** Dividing the workload's demand by the peaks measured on this
machine (FP8 GEMM 2.76 PFLOP/s at 8192^3 under the power cap, HBM read 6.75 TB/s, NVLink all-to-all
611 GB/s per GPU), with all 256 slots always full and every request accepting the same number of drafts,
gives 29.1 s (18,100 tok/s). Pure-read kernels measured since reach 7.21 TB/s on this GPU; the bound
is not recomputed with it and would fall slightly. The distance from the attainable bound to it is not
work we can name under the rules above:
- the prefill MoE GEMMs already run at the power-capped limit (84% of the GEMM peak at 1.30 GHz). The
  clock limiter follows the running kernel within about 0.3 ms, so energy saved elsewhere in a step
  does not raise the GEMM clock. At the production shapes the only visible GEMM headroom is with
  per-tensor FP8 scales (10.7 ms per prefill step), which are less precise than the release's
  128-element blocks;
- expert parallelism synchronises all GPUs twice per MoE layer and waits for the most loaded GPU
  (1.31 times the mean by routed rows on the official corpus), which the model's routing decides;
  item 2 addresses part of it;
- small row counts in verify steps keep GEMMs, the exchange and the small kernels at their per-call
  latency rather than at a bandwidth or compute peak; items 1 and 3 address part of it;
- the sparse attention kernels known today reach about half of the GEMM peak. None of the 47 FP8
  variants of the release's kernel family in the installed kernel library is faster without a known
  race;
- a few requests per run fall into repetition loops on the official corpus and set the length of the
  run's tail (one of them finishes last in every run measured; see [2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)).

### 5.3 Where the time goes

The step-level profile below was taken on the tuning build that 2026.12.7's GPU path comes from
(same kernels and schedule; its official throughput was within 2.5% of 2026.12.7's), over four runs
of 69.8 s:

| Step kind | Time | Share | Steps | GPU busy share of the step |
|---|---:|---:|---:|---:|
| Mixed steps (4,096 prompt rows per GPU, verify rows ride along) | 47.7 s | 68% | 132 x 361 ms | 98.6% |
| Full-batch verify | 17.0 s | 24% | 385 x 43.8 ms | 92.3% |
| Partly filled verify | 3.1 s | 4% | 63 | 90.4% |
| Tail (32 or fewer requests left) | 2.0 s | 3% | 76 x 22.6 ms | 92.4% |

GPUs are busy 96.5% of the run, so the host side has nothing left to recover; the gap is inside the steps.

**Mixed steps.** Per GPU and step (361 ms):

| Part | Measured ms/step | Limiting resource and its use | Item |
|---|---:|---|---|
| Expert-parallel dispatch + combine | 95.6 | NVLink: while it transfers, each GPU moves 580-595 GB/s, about 95% of the 611 GB/s all-to-all peak measured on this machine (65-74% of the raw link rate by the link counters), so the transfer is bandwidth-bound; the rest is waiting for the most loaded GPU (max/mean expert load 1.17) at two all-GPU sync points per MoE layer | 2 |
| Sparse MLA attention | 71.8 | Tensor 59%, 1.10 PFLOP/s; the best known kernel of this kind reaches about 1.45 | — |
| Dense GEMMs (projections) | 66.3 | Tensor 58%, 2.03 PFLOP/s, against 2.29-2.98 measured for the MoE gate/up shape at 1,024-8,192 rows | — |
| Small fused kernels (1,826 launches: quantize, RoPE, norms, scatter/gather) | 54.9 | HBM read 25%; 37.0 ms if each kernel read and wrote HBM once | — |
| MoE gate/up GEMM | 48.4 | Tensor 84%, 2.57 PFLOP/s; clock held at 1.30 GHz by the power cap | — |
| MoE down GEMM | 26.9 | Tensor 70% | — |
| DSA indexer (851 launches) | 13.8 | Tensor 6%; 1.1 ms of Tensor work | — |
| No kernel running | 7.0 | — | — |

(Parts overlap: the shared expert's GEMM hides inside the combine, so the column adds up to more than
the step.) The MoE GEMMs are at the power-capped limit and have no item. The other parts had items in
an earlier version of [Next optimizations](#6-next-optimizations); what closed each is listed there.

**Verify steps.** A full-batch verify step must read 123.7 GB per GPU (119.8 GB of it weights), 18.3 ms
at the HBM rate measured then (17.2 ms at the 7.21 TB/s read ceiling measured since); it takes 43.8 ms. An earlier per-part counter profile of this step (taken
with 2 drafts) shows where: the MoE GEMMs read close to the HBM limit (measured since: 85% of the read ceiling for
gate/up and 72% for down; item 1); the expert-parallel exchange takes about 185 µs per MoE layer for a
few MB, where SGLang's low-latency mode takes about 75 µs (item 3); the
projections at small row counts are bound by the time per GEMM call and read their weights at 24-45%
of the HBM rate; small kernels and the gaps between them take the rest. The partly filled steps and the
tail (5.1 s) come mostly from a few requests per run that fall into repetition loops on the official
corpus: they accept 2.5-3.3 tokens per step instead of 4 and need up to 415 verify steps instead of
about 256.

2026.12.7's run is 2.0 s longer than the profiled runs, within the spread between builds and runs.

## 6. Next optimizations

This is the table the attainable bound is built from. Gains are seconds off the run (pessimistic /
neutral / optimistic). Item 1 fits the rules in 5.1; items 2 and 3 each need one of them relaxed, which
the last column says.

| # | What changes | Basis (measured) | Gain | Constraint |
|---|---|---|---|---|
| 1 | Verify steps: the expert GEMM streams its FP8 weights closer to the HBM read ceiling | Pure-read kernels reach 7.21 TB/s on this GPU (two kernel families agree within 0.2%). Called as serving calls it, the masked grouped expert GEMM reads 840.8 MB (gate/up) and 414.3 MB (down) per call at 85% and 72% of that rate. Each call takes 15-22 µs longer than its bytes need at the ceiling, which points to a fixed cost per call rather than a slow stream (not yet established). Time above the ceiling: 1.16-1.40 s per run over the 443 full and partly filled verify steps | 0 / -0.6 / -1.2 s, about +0.9% | Same precision and bitwise outputs are possible. It changes the GEMM's launch or implementation, which is decided separately. The neutral value assumes half of the time above the ceiling can be recovered; the first step is to measure whether the excess is a fixed cost per call |
| 2 | Prefill: expert-parallel structure, i.e. load balance through redundant expert copies chosen per step, together with overlap of the exchange and compute in two batches | Per prefill step, waiting for the most loaded GPU takes 38.1 ms and the transfer 47.7 ms (together 11.7 s per run, not reachable); the transfer runs at about 95% of the all-to-all peak, so it can only be hidden or made smaller, not sped up. The most loaded GPU has 1.31 times the mean routed rows on the official corpus; with 2 copies per GPU split per step, 1.07 in simulation. The per-layer balance step measured 42.3 µs per layer on one GPU, against a 40 µs budget. A GEMM next to the exchange keeps its isolated speed: the power cap does not penalise overlap | -0.7 / -2.0 / -4.2 s, about +3% | Not bitwise: a copy moves an expert's output into another GPU's partial sum, so the order of the cross-GPU sum changes (same precision). The balance step needs a cheaper count exchange than an all-gather. The overlap needs a two-batch layer graph and transport, plus 84-SM GEMM variants, which are generated kernels. The largest engineering effort here |
| 3 | Verify steps: expert-parallel exchange on the low-latency path | Implemented and off. Full-batch verify step 43.72 -> 42.38 ms, partly filled 49.4 -> 47.2 ms, tail step 22.7 -> 21.7 ms; official +1.2% in one run | -0.5 / -0.7 / -0.9 s, about +1% | Not bitwise: the low-latency combine adds in a different order (same precision). Greedy agreement with the release is 492/504 and 490/504, against 494-496 between release runs. It costs +4.55 GiB per GPU, +11.3 s of start-up and an NVSHMEM runtime dependency, and turning it on changes a default |

With Mega MoE on the verify steps (on by default since 2026.12.14, see [its 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)), those steps run neither
the masked grouped expert GEMM of item 1 nor the exchange of item 3, so both items apply only with
`GLM53_MEGA_MOE_VERIFY=0`. This table, the step times in 5.3 and below it, and the bound in 5.2 were
worked out before Mega MoE was on by default and have not been recomputed for it (nor for Mega MoE
on the prefill and mixed steps, which shortens the mixed step from 359.7 to 323.7 ms): they describe
the path without Mega. With Mega on, the measured official throughput (7,968 tok/s, see [2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)) is already
above that bound, and a full-batch verify step takes 34.66 ms instead of 42.6 ms.

**Closed since the earlier version of this table** (eight items, neutral 7.1 s together):

| Earlier item | What closed it |
|---|---|
| Low-latency exchange plus zero-fill kernel in verify steps | The zero-fill half is done ([2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)). The low-latency half is item 3: measured -1.34 ms per full-batch verify step, but not bitwise |
| Second round of small-kernel fusion in prefill | Not pursued. At the HBM floor about 19 ms per prefill step could go, against a 20 ms threshold for starting; competitor kernels use other scale and data layouts, so most kernels would have to be written |
| Two-batch overlap in prefill | Not pursued on its own; part of item 2. Of the exchange time, only the 47.7 ms of transfer can be hidden: the 38.1 ms of waiting is imbalance, and on the most loaded GPU there is nothing to hide it behind |
| Faster sparse MLA attention kernel | None of the 47 FP8 variants of the release's kernel family in the installed kernel library is faster without a known race. The only faster one (6%) uses the persistent scheduler, which races on this launch shape; the 2-CTA variants refuse 64 heads |
| Dense GEMMs at their weak shapes | At the production shapes, ready block-scaled implementations (scale blocks no larger than the release's 128 elements) recover 2.2 ms per prefill step in total. The large projections run the tensor pipe at 88-89% at the power-capped clock |
| DSA indexer launches | Per-chunk key windows are done ([2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)). A single 4,096-row call would save a further 0.76 ms per prefill step, about 0.1 s per run, measured without tracing; not pursued. Top-k is latency-bound and has no ready implementation with the same tie semantics (written before 2026.12.21, which selects the rows with SGLang 1.0.0's deterministic top-k kernel, see [2.6](#26-changes-since-20261214)) |
| Last layer computes only the rows that produce logits | Not possible: the MTP layer needs every prompt row's last-layer hidden state to write its own KV |
| Expert placement by co-activation | A static placement reaches only 1.13-1.15; a per-step choice is item 2 |

Two further candidates were checked and closed. Keeping the MTP passes on the device would remove
only about 0.3 ms of host gap per verify step: most of the 3.4 ms that looked idle is the passes' own
GPU work. Energy saved elsewhere in a prefill step does not raise the GEMM clock: the limiter follows
the running kernel within about 0.3 ms, which bounds the effect at 0.09 s per run.

Without Mega MoE the verify step is 42.6 ms against an HBM floor of 17.2 ms (34.66 ms with it, see [2026.12.14, 2.6](PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)). Items 1 and 3 address about 4 ms of
that gap. The rest is time per call: 78 layers, each a chain of a few dozen short kernels and two exchange
phases at about 128 rows per GPU. The projections at small row counts take about 4 ms per step more
than their weights need, because they use only 21-48 of the 148 SMs. Splitting their K dimension
would recover an estimated 0.8-1.3 ms per full-batch step (0.7-1.1 s per run), but is not bitwise. Running the shared expert next to the exchange
measured no gain with the current kernels and would need generated 84-SM kernels.

Low concurrency is outside these estimates. At concurrency 1 and 16, vLLM's decode step is 19% and 10%
faster than ours, and TensorRT-LLM's is 4-7% faster at 1, 16 and 64 (see "Where the others are better or
equal"). We have not yet profiled where our small-batch verify step spends its time, so we give no gain
estimate for it. It does not change the official workload, whose steps are full.

Known follow-ups after the release:
- Start-up with a large host-memory tier: done in 2026.12.21. The tier was allocated and pinned by the CUDA
  driver in one call; it now maps the memory, fills its pages, then registers it with CUDA, as SGLang does.
  In the test of 2026.12.14 that pins 192 GiB on each of the 8 GPUs at once on one node, the old way took
  268 s to more than 480 s per GPU against SGLang's 102 to 191 s.
- Median TTFT under aligned prompt phases (TTFT in 2.2): a prompt already begun waits one more step
  whenever a new one arrives, which put about 0.3 s on the official test's median for +0.8% throughput.
  The aim is to keep the throughput gain without that wait.
- The norm kernel group ships prebuilt. A build-time generation path exists (it produces byte-identical
  libraries) and is off by default; it becomes the default once its build dependencies are cleared for
  distribution.
- One attention module (the FlashInfer FMHA library) is compiled on the user's machine at build time,
  not shipped.
