# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Each release
is named after its release day, `YEAR.MONTH.DAY` without leading zeros, and
tagged `v` plus that name.

## [2026.12.24] - 2026-12-24

2026.12.21 with one library updated. Models, kernels, defaults and prebuilt
assets are the same.

### Security

- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, Hy4 and MiMo-V2.6-Flash: a
  crafted JSON request could make the server process exit
  ([RUSTSEC-2026-0650](https://rustsec.org/advisories/RUSTSEC-2026-0650.html)
  in `serde_json`). Only availability is affected. `serde_json` is now
  1.0.157, and the server answers such a request with an error and goes on.
  Affected: 2026.12.7, 2026.12.14 and 2026.12.21. MiniMax-H3's server was not
  affected; its lock file is updated too. For older releases, the
  [security advisory](https://github.com/InferGround/inferground/security/advisories)
  says how to update the library or limit who can reach the server.

## [2026.12.21] - 2026-12-21

### Added

- GLM-5.3: a rule for loads of long multi-turn conversations that holds back
  the prefill of long prompts so that decoding runs between them, off by
  default. Four keys under `[scheduler]` turn it on:
  `prefill_decode_interval = 32`, `prefill_interval_long_prompt = 16384`,
  `prefill_interval_min_decode = 2` and `prefill_interval_fill = 75` (the
  last three need the first; see the
  [quick start](docs/en/quickstart-glm53.md#4-serve)). On an agentic
  multi-turn load at 256 concurrent conversations with the prefix cache on
  (8x B200, the first 13 minutes, two runs), total throughput rises from
  188,174 to 246,409-247,737 tokens/s and the time between tokens at p90
  falls from 109 to 34-35 ms. The costs, from the same runs: prompts with
  more than 32,768 uncached tokens get their first token later (p90 28 s to
  71-83 s), prompts with at most 2,048 uncached tokens 0.8-1.4 s later at the
  median, and decode steps at p99 take 79-88 ms instead of 38 ms; with 16
  requests decoding, a new 106,000-token prompt got its first token about
  20 s later. The official method is not affected (0.997 of the default's
  output throughput with 8,192-token prompts, 0.998 with 32,768-token
  prompts).

- MiMo-V2.6-Flash on 8x B200 (`./build.sh --model mimo26f --hw b200x8`,
  feature `model-mimo26f`), text in and text out, in DP8 + EP8 with a
  context of up to 1,048,576 tokens. Multi-token prediction with the
  checkpoint's three draft heads is on by default (`[scheduler] mtp = false`
  or `--disable-speculative-decoding` turns it off); the prefix cache is off
  by default and there is no host or disk tier yet. The weights are under the
  MIT License; users download them from Xiaomi, and InferGround does not
  distribute them. See the [quick start](docs/en/quickstart-mimo26f.md) and
  the [performance page](models/mimo26f/b200x8/PERFORMANCE.md).
- `robust.thresholds`: prompts of exactly T-1, T and T+1 tokens, and batches
  of B-1, B and B+1, around each threshold where the engine switches path
  (listed in the model profile), plus the context limit. Every reply must
  read back a code word hidden at the start of its prompt.
- `robust.pairs`: request features (streaming, logprobs, n, stop strings,
  JSON schema, tool calls, images, long prompts, prefix hits, thinking)
  combined so that every pair of them is tested together; each reply must
  keep the contract of its own features.
- `round-summary --escapes FILE --release VERSION` lists the defects found
  after a release that the gates now catch, each with the run that proves it,
  and fails the round when one has no proof.

### Changed

- GLM-5.3 selects the rows of its sparse attention with the deterministic
  top-k kernel of SGLang 1.0.0 instead of FlashInfer's. Decode steps no longer
  grow with the longest context on the machine: with one request of 600,000
  tokens on each GPU, a step takes 26 ms instead of 35 ms. The official
  throughput does not go down (8,682 to 8,747 output tok/s, four runs each).
  The selected rows are the same as before except in one case: when the
  2,048th score of a row is exactly zero and the zero scores of that row are
  partly +0 and partly -0, another position with the same score can be chosen.
  This has only been seen with made-up scores; on 60 sets of scores stored
  from real requests the result is the same byte for byte.
- GLM-5.3: with the prefix cache on (`prefix_cache = true`), three settings now
  default to the values long multi-turn conversations need: the waiting
  requests with the least uncached prompt go first
  (`shortest_prefill_first`), cached pages are copied to the host tier when
  the GPU evicts them, with the steps running on while they copy
  (`host_cache_write_policy = "write_back_async"`, with the host tier on and
  the disk tier off),
  and each GPU's KV pool
  holds 1,146,880 tokens instead of 1,048,576 (`resident_tokens`). With the
  prefix cache off, the default and the official benchmark's setting,
  nothing changes. In an agentic multi-turn load at 256 concurrent
  conversations (8x B200, the first 13 minutes), total throughput rises
  from 85,671 to 188,174 tokens/s and the median time to first token falls
  from 22.1 to 4.7 s. The costs: with the prefix cache on and prompts that
  share nothing, output throughput is 0.9% lower (8,634 to 8,559 tokens/s,
  three runs each) and the time per output token 1.8% longer (25.43 to
  25.89 ms at the median); each GPU has about 3.1 GiB less free memory once
  the server is ready. Setting a key restores its previous behaviour:
  `shortest_prefill_first = false`, `host_cache_write_policy =
  "write_through"`, `resident_tokens = 1048576`. `shortest_prefill_first =
  true` without the prefix cache is no longer refused at start: the policy
  stays off there. The write-back default applies only with the host tier
  on and the disk tier off; otherwise the policy stays write-through, so
  that with the disk tier every cached page is on disk across a restart
  (under write-back a page reaches the disk only after the GPU evicts it). `serve --print-config`
  shows the pool and the prefill order in effect under `derived` and the
  write policy under `cache_tiers`.

- Hy4 turns its GPU prefix cache on by default (`[scheduler] prefix_cache =
  true` in its built-in configuration; `prefix_cache = false` in a
  `--config` file turns it off). The host-memory and disk tiers stay off by
  default. For long multi-turn conversations `--kv-host-cache-size 1536G` is
  recommended; the Hy4 quickstart gives its gain and its costs (official
  throughput about 4% lower, 1.5 TiB of pinned host memory, about 2 minutes
  longer startup).
- Hy4 fits a host tier size given with `--kv-host-cache-size` to the host's
  free memory at startup. Before, a given size was pinned as given; now it
  is capped at the free memory less 64 GiB for the server and 64 GiB spare,
  and the host tier, with the disk tier, stays off if less than 8 GiB would
  be left. If free memory cannot be read, the size is used as given.
  `serve --print-config` shows the size given; the startup log shows the
  fitted size and why it shrank. `auto` is unchanged.
- Hy4 with `[scheduler] mega_moe = true` serves 804,086 tokens per request
  instead of 805,366: its default KV pool now also counts the start-up
  memory measured with Mega MoE on. The default launch (900,086) and the
  other modes are unchanged.
- testkit's `correctness.self_consistency` now makes three greedy runs of the
  chat prompts instead of two and reports how often outputs are identical as
  a range over every pair of runs (`correctness.self_runs`, default 3). One
  pair can differ from the next by many points, so a single rate was not a
  sound comparison between releases. The gates are unchanged.
- `correctness.cache_logprobs_routed_dp` pins
  correctness.cache_equiv.device_logprobs alone to DP rank j % N, ahead of
  `cache_routed_dp`. The MiMo-V2.6-Flash profile sets it to 8, the condition
  its SGLang reference was recorded under: one prompt's hit-vs-miss readings
  change with the rank there, on SGLang too. No other profile sets it, and
  cache_equiv.device stays unpinned.
- video.restart takes `video.restart_cut_extra`, fields added to the two
  jobs the stop cuts. The fake video server holds a job that carries
  `fake_hold` in progress until it is stopped, so the testkit's own test
  of the case no longer races the stop.
- A run against an SGLang server testkit launched is ERROR when SGLang's
  custom allreduce did not come up and it fell back to NCCL, which changes
  its throughput and outputs while it still serves.
- A server testkit launches gets a port between 12000 and 21999 whose
  offsets an engine also binds (SGLang with DP attention: +13 and
  +233 to +240) are free, instead of any free port from the ephemeral range,
  where an outgoing connection could already hold one of them.
- When a server testkit launched crashes, testkit now restarts it (twice per
  suite by default, `runner.crash_restarts`) and runs the remaining cases
  instead of marking them all as not run. The case the server crashed under
  is FAIL. Throughput and stability cases that ran on a restarted server are
  marked void. Each crash leaves a `crash-<n>/` directory with the server
  log, its last metrics, nvidia-smi output, the kernel log tail and the
  process stacks, and servers start with `RUST_BACKTRACE=1`.
- testkit scores GSM8K by the first answer line: the first `#### N` in a
  reply is its answer, and only a reply without one (a chat reply) is scored
  by its last number, as before. A reply that wrote its answer line and then
  went on writing (another question, a re-solved example) was scored by the
  last number it wrote and counted wrong. Completion and chat GSM8K use the
  same rule; the stop strings are unchanged. Hy4's GSM8K in the
  completion format moves up by about 7 percentage points (0.569 to 0.644
  for the SGLang reference), so its numbers are not comparable with those of
  earlier releases; GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and the
  chat format move by at most 0.1 point. The references were rescored from
  their recorded outputs, which are now kept with them, and record the rule
  they were scored with; a run is compared only with a reference scored the
  same way. The published numbers of 2026.12.7 and 2026.12.14 stay as they
  were.

- DeepSeek-V4.1-Flash: seven serving defaults change for long multi-turn
  conversations with the prefix cache on (agent conversations with
  subagents, 256 concurrent, `prefix_cache_mb = 16384`). On that load, the
  release build with its new defaults runs at 1.31 of SGLang's total
  throughput on the same replay and the same 8x B200 (one run);
  v2026.12.14's defaults ran at 0.34 and 0.35 (two runs). The seven defaults
  alone gave 1.05 (1.06 and 1.04 in two runs), the rejection sampling below
  took it to 1.08 (one run), the prefix-cache fix under Fixed to 1.21, and
  the graph metadata fix under Fixed to 1.31. Output throughput is 1.46 of
  SGLang's, and the overall time to first token at p90 is 7.8 s against
  SGLang's 11.7 s.
  - `router_capacity_divert = false`. A request whose prompt prefix a GPU
    holds now goes to that GPU even when that GPU is at its running limit,
    as in SGLang's cache-aware router. Before, it went to another GPU and
    recomputed its whole prefix there. The balance thresholds (32 requests
    or a factor of 1.1) still send a request to the least-loaded GPU once
    the loads differ that much. On this load, with the four settings further
    down already on, the change alone took the total from 0.64 to 0.89 of
    SGLang's.
  - `long_prefill_interval = 0` (was 1). A prompt longer than 32K tokens no
    longer pauses its prefill for a decode step after every chunk; its
    chunks are scheduled like any other prompt's. 0.89 to 1.01.
  - `cache_branch_snapshot = true` (new key). With the prefix cache on, a
    prompt that shares the start of another prompt (a system prompt and
    tools) and then differs is cached both where the two differ and at its
    own end. A new conversation with the same start, such as a subagent's
    first turn, now reuses that part: such first turns reuse 29% of their
    prompt instead of 8%. Later turns hit as before. 1.01 to 1.05.
  - `long_dispatch_rows = 16384` (was 0), `long_pack = true` and
    `long_tails_packed = true` (were `false`). Above 32K tokens, one prefill
    dispatch of long prompts takes up to 16,384 rows and packs the waiting
    long prompts in arrival order, and one dispatch takes every ready long
    prompt's final rows. Before, a dispatch took one long prompt, in
    2,048-row chunks on the 1M tier.
  - Compact index-K pages (the engine variable `DS41F_INDEX_K_COMPACT`, now
    1 when unset). The KV cache, the prefix cache and its host tier keep
    only the index-K bytes a page holds: 113,920 B per 128-token cache page
    instead of 548,352 B. The same `prefix_cache_mb` now holds 3.1 times the
    tokens (10.9M instead of 3.5M tokens per GPU at 16384 MiB). The host
    tier's disk files written by v2026.12.14 are not read back: their tags
    carry the old layout.

  The last four go together. With only the first three keys changed, the
  load ran at 0.26 of SGLang's. The device prefix cache then held a third as
  many tokens, the KV cache ran full, and 286 GB came back from the host
  tier, against 4.7 GB with all seven.

  With the prefix cache off, the default, the prefix-cache keys have no
  effect, and the long-prompt keys act only on prompts over 32K tokens. The
  official benchmark (8K prompts, no prefix cache) does not lose. In A/B
  runs of the official C256 benchmark (four runs, ABBA), the three keys
  measured 23,670 against 22,452 tokens/s, within run-to-run noise. The four
  further settings measured 5% more output throughput (1.05 times). Only the
  compact pages act there.

  To restore the previous behaviour, set the keys back in the `[scheduler]`
  table of `--config`: `router_capacity_divert = true`,
  `long_prefill_interval = 1`, `cache_branch_snapshot = false`,
  `long_dispatch_rows = 0`, `long_pack = false`, `long_tails_packed =
  false`. For the interleaved index-K pages, also export
  `DS41F_INDEX_K_COMPACT=0`.

- DeepSeek-V4.1-Flash: speculative decoding of sampled requests now uses
  rejection sampling. This is the new `[scheduler]` key
  `dspark_reject_sampling`, default `true`.
  - What changes: for a request with a temperature above 0, the DSpark
    drafts are now sampled at the request's own temperature, top-p and
    top-k. DeepInfer's rejection sampling then accepts or rejects them, and
    a rejected position is resampled from the remaining probability, as
    DeepInfer and SGLang do. Before, the drafts were greedy and accepted
    only where the sampled token equalled them.
  - Sampled requests now give different text, token for token, than in
    v2026.12.14 for the same prompt and sampling parameters. The
    distribution they sample from does not change: rejection sampling
    samples exactly from the model's distribution. A statistical test of
    sampled outputs against the previous code found no difference
    (Bonferroni p 0.08 and 1.0; two runs of the same code gave 1.0).
  - Unchanged: greedy requests (temperature 0), requests with `min_p`, and
    every step without a sampled request keep greedy drafts accepted by
    exact match, so their output does not change. The official benchmark
    (greedy) measured the same throughput, 1.006 times over four runs
    (ABBA).
  - Measured gain: on the long-conversation load above, the tokens per
    verify step went from 2.86 to 3.27, and the total throughput from 1.05
    of SGLang's with the seven defaults alone (two runs) to 1.08 with them
    and the rejection sampling (one run, before the prefix-cache fix under
    Fixed).
  - Cost and install: each GPU uses about 64 MiB more memory for the drafts'
    log-probabilities. The kernel is one more instance in the
    `tilelang-cubins` release asset, `dsv41f-tilelang-cubins-774ce244-r1`
    (61 kernels); the build fetches it.
  - To turn it off: `dspark_reject_sampling = false` restores greedy drafts
    for every request.

### Fixed

- The 2026.12.14 notes said that DeepSeek-V4-Pro's server process no longer
  grew in memory under long loads, because each request now builds its draft
  lookup index when it produces its first token. That change matters only
  with lookup drafts on (an experimental setting, off by default): with the
  default settings the index is never built, and the growth comes from
  elsewhere (see Known limitations). The 2026.12.14 release notes on GitHub
  are corrected.
- Hy4's `/metrics` lists each cache-tier metric's samples of all eight GPUs
  together. Before, the samples went out GPU by GPU, so other metrics split
  a metric's samples, and a scraper reading the text format kept only part
  of them (the first GPU's under the counter, the last GPU's under a
  separate untyped family); host-tier hits could not be summed over the
  GPUs.
- Stopping a Hy4 server no longer reports a group failure
  (`HY4_CAPACITY_FRONT_FAILURE ... worker closed its output`) when a GPU
  worker still busy at the drain deadline is stopped; every request is
  cancelled by then. Each worker that did not stop on its own gets one
  `HY4_CAPACITY_FRONT_STOP` line: killed at the deadline, exited with a
  code, or ended by a signal.
- Hy4: a request with about 845,000 tokens of context or more, decoding
  beside many short requests, no longer takes a GPU worker down; the staging
  buffer for the step's page-table uploads was 8 MiB and is now 10.7 MiB per
  GPU.
- DeepSeek-V4-Pro: fixed a server exit when several requests grew past 9472
  positions while decoding and one of them finished before another request
  arrived.
- DeepSeek-V4.1-Flash: with the prefix cache on, a finishing request no
  longer copies its whole cached prefix again. When a request finished, the
  cache reserved new pages for every token of its conversation, copied them
  all, and then freed the copies of the part the cache already held; to make
  room it also evicted other conversations. A prompt's capture likewise
  copied its cache hit back over the cache's own pages. Both now copy only
  the tokens the cache does not hold yet, as SGLang's radix cache does. The
  cache ends up with the same contents, so outputs do not change: hits
  against misses stay bitwise equal in the cache-equivalence tests, and the
  generated-token test reads the same as in v2026.12.14. On the
  long-conversation load above, a finishing request cost its GPU 17.7 ms per
  100K tokens of conversation, and the other seven GPUs waited for it; now
  it costs 3.0 ms. The total went from 1.08 to 1.21 of SGLang's. With the
  prefix cache off, the default, nothing changes.
- DeepSeek-V4.1-Flash: a speculative verify step no longer rebuilds its
  graph inputs' whole block table. Every step, the host rebuilt and copied
  the full table of every row (up to 8,192 page ids a row on the 1M tier),
  although a row's table changes only when another request takes its slot.
  It now rewrites only the rows whose slot changed, in place in the
  page-locked buffer the graph reads. At 60K-token contexts, that part of a
  step's host work went from 0.9 to 0.01 ms with 8 rows and from 1.9 to 0.01
  ms with 16 rows, and the step's launch from 11.9 to 10.6 ms and from 13.9
  to 11.9 ms. Outputs do not change: hits against misses stay bitwise equal
  in the cache-equivalence tests. On the long-conversation load above, the
  total went from 1.21 to 1.31 of SGLang's (one run each). The official
  benchmark measured 1.016 times over four runs each (ABAB), within
  run-to-run noise.
- DeepSeek-V4.1-Flash: with the prefix cache on, the cache handed pages it
  had freed out again in descending order. Its copies merge only pages in
  ascending order, so once the cache was full, a hit's install and a capture
  copied their pages one at a time. Freed pages now come back in ascending
  order, as in SGLang's sorted free list, and are copied as runs of
  consecutive pages. Only which cache pages hold which tokens changes: hits
  against misses stay bitwise equal in the cache-equivalence tests. With the
  prefix cache off, the default, nothing changes.
- DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5.3, Hy4, MiMo-V2.6-Flash and
  MiniMax-H3: the server raises its open-file soft limit to 65,535 (or to the
  hard limit, when that is lower) at start-up, as SGLang and vLLM do; under a
  shell's usual limit of 1,024, a burst of more than about a thousand
  connections could get neither replies nor 503s for the requests past the
  capacity until the clients timed out, and now those requests get a 503 at
  once.
- Structured output and constrained tool calls with speculative decoding no
  longer fail now and then with HTTP 500 ("the grammar rejected a token") on
  a token the grammar allows, and no longer get a wrong token mask for some
  steps; inside an object key such a mask could forbid ending the key, so the
  output ran on in the key up to the length limit. The grammar library
  (llguidance 1.9.1) kept its last token mask across a rollback, and the
  masks for a draft chain roll back after each step, so a later step in
  another part of the output (an object key rather than a string in an
  array, say) could get that mask. The mask is now dropped after every
  rollback, as llguidance does itself since 1.10.0. In the 2026.12.21
  release tests four GLM-5.3 `json_object` requests in 150 failed this way
  (one with HTTP 500, three at the length limit), and 25 of the 150 got
  wrong masks on some steps (Hy4: 28 of 150, none failed) without any token
  outside the grammar being drawn; JSON schema, regular expression and tool
  call outputs showed no difference.

### Known limitations

- DeepSeek-V4-Pro: under a long load with many long prompts, the server
  process's memory rises in steps, quickly in the first hours and more and
  more slowly after. It is memory the allocator keeps for reuse, not a leak.
  Prompts are tokenized on the server's HTTP threads, and each thread keeps
  the working memory of the longest prompt it has tokenized, 150 to 290
  bytes per token; each request also holds about 90 bytes per prompt token
  while it waits for its prefill. In a 6-hour agentic load at a client
  concurrency of 256 with prompts up to 950K tokens, the server process
  held 22 to 30 GiB and the whole server about 60 GiB. We estimate the
  server process stays under about 40 GiB under this load however long it
  runs; the GPU worker processes stay flat at about 30 GiB. The cache-aware
  router's prefix tree adds about 11 MiB per hour until it reaches its
  limit of 2^26 tokens per GPU. Each GPU's used memory rises in steps as the
  engine caches temporary buffers and drops by 1.3 to 2.3 GiB when free
  memory reaches the 8 GiB reserve, so it stays below the GPU's total minus
  about 9 GiB; no request fails for it.
- DeepSeek-V4-Pro, 6-hour soak of the 2026.12.21 release build: no request
  failed, and the probe throughput after the soak was 1.019 of the one
  before (the gate is 0.95). Memory still grew beyond the soak's limits:
  the server process by 91.0 MiB per hour (limit 64) and one GPU's used
  memory by up to 1,518 MiB (GPU 7; limit 768). We take this growth to be
  bounded, as in the previous item, and will look into it for 2026.12.28.
- DeepSeek-V4.1-Flash: in the long multi-turn conversation load above, short
  prompts wait longer for their first token than on SGLang. Prompts under 8K
  tokens reach p90 at 19 s, against SGLang's 12 s, because they now share
  prefill steps with long prompts' chunks. The overall p90 is below SGLang's
  (7.8 s against 11.7 s). Setting `long_prefill_interval = 1` brings their
  p90 down to about 1.3 s, at the cost of total throughput (measured before
  the rejection sampling and the prefix-cache fix: 0.89 instead of 1.01 of
  SGLang's). A fix that keeps both is planned for a later release.
- GLM-5.3 and DeepSeek-V4-Pro, prefix cache on: under sustained extreme
  overload, a prompt with a long uncached part can wait until the overload
  ends. With the prefix cache on, both models prefill the waiting requests
  with the least uncached prompt first (`shortest_prefill_first`, on by
  default then). When short requests keep arriving faster than the server
  takes them, a new prompt of thousands of uncached tokens stays queued: in
  our robustness test, with 384 concurrent short requests holding the server
  full, a 10,000-token (GLM-5.3) or 12,000-token (DeepSeek-V4-Pro) prompt was
  not scheduled within 15 minutes. Workaround: set
  `shortest_prefill_first = false` under `[scheduler]`; requests are then
  admitted in arrival order, at the cost of long multi-turn conversation
  throughput (about half on both models in our 256-session agent replay).
  SGLang's `--schedule-policy shortest-prefill-first`
  orders its queue the same way at its default
  `--shortest-prefill-aging-factor 0`. The prefix cache is off by default,
  and then shortest prefill first does not apply.

## [2026.12.14] - 2026-12-14

### Added

- MiniMax-H3 on 8x B200 (`./build.sh --model mxh3 --hw b200x8`), the first
  video model: text to video (`t2va`), key frames to video (`fl2va`) and
  references to video (`ref2va`), all with audio, from one server. The HTTP
  API follows SGLang 0.5.23's `/v1/videos` server; jobs run one at a time on
  all eight GPUs. A `ref2va` request takes at most 12 reference files, of
  which at most 9 images, 3 videos and 3 audio clips (the model card's
  limits); a request over any of them gets 400 before it is queued, where
  SGLang 0.5.23 accepts it. The weights are under the MiniMax H3 Community License
  Agreement, which does not cover the European Union, the United Kingdom,
  the Republic of Korea or the United States of America and adds commercial
  terms and use restrictions; users download them from MiniMax, and
  InferGround does not distribute them. See the
  [quick start](docs/en/quickstart-mxh3.md), the
  [API](docs/en/api-mxh3.md) and the
  [performance page](models/mxh3/b200x8/PERFORMANCE.md).
- DeepSeek-V4-Pro: a long prefix cache, on by default where it applies. With
  the prefix cache on (`[scheduler] prefix_cache = true`, off by default) and a
  long-context region (`--max-model-len` past 9472), the prefix cache keeps a
  long request's whole context instead of its first 9472 positions, so the
  next turn of a long conversation starts from where the last one ended
  instead of prefilling it again. It works with the host tier
  (`--kv-host-cache-size`), which backs up and loads back those pages too. At
  the default `--max-model-len` it takes about 6.7 GiB more device memory per
  GPU. `[scheduler] long_prefix_cache = false` turns it off. See the
  [quick start](docs/en/quickstart-dsv4pro.md#known-limitations).

### Fixed

- DeepSeek-V4-Pro: two cases that stopped the server, both present in
  2026.12.7. One was cancelling a request (a client disconnect or timeout
  included) after the server had admitted it and before its first prefill
  chunk ran. The other came up when a GPU's long-context KV region ran short
  and the server paused a request whose prefill had not started or had not
  finished.
- DeepSeek-V4-Pro with the prefix cache on (it is off by default): prompts
  around 9,472 tokens, and long requests that finished or were cancelled,
  could stop the server. 2026.12.7 has this fault too.
- DeepSeek-V4-Pro: once 512 requests were live, the server answered 503 to
  new ones. It held at most 64 requests per GPU, running and waiting
  together, and ignored `--max-queued-requests`. Requests it cannot run yet
  now wait, oldest first, as in SGLang; only requests past the 256 running
  plus `--max-queued-requests` (512 by default) get 503. 2026.12.7 has this
  fault too.
- DeepSeek-V4-Pro: under a long load where many requests wait for their
  prefill, the server process's memory grew for hours. Each request built
  its draft lookup index over its whole prompt when it arrived, and the
  memory allocator kept those pages after the request ended. The index is
  now built when the request produces its first token; outputs are
  unchanged. 2026.12.7 has this fault too.
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: an answer that ends
  at a stop string has a logprob entry for every token it counts, the ones
  that complete the stop string included, as in SGLang; their entries were
  missing. Tokens that speculative decoding produced past the stop string in
  the same step are no longer counted in `usage.completion_tokens`. 2026.12.7
  has both faults.
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: a request with
  `ignore_eos` and structured output or a constrained tool call ends with
  `stop` when its grammar ends, as in SGLang. It went on producing
  end-of-sequence tokens up to the token limit and ended with `length`,
  in 2026.12.7 too. While it reasons, `ignore_eos` now keeps it from
  producing an end-of-sequence token at all.

### Changed

- New page [docs/en/metrics.md](docs/en/metrics.md): the health checks and every Prometheus
  metric of the four language models, with their SGLang counterparts, example probes and queries.
- How pull requests are accepted is now written down in the README and in
  CONTRIBUTING.md: this repository does not merge them directly. An accepted
  change goes into the maintainers' private repository, runs the full release
  tests on 8x B200 and is published with the next release that passes them,
  with its author credited as a co-author of the release commit. Both files
  also list the testkit runs to do before opening a pull request.
- Hy4: InferGround serves the attention input projections that the checkpoint
  ships in BF16 (q_a, kv_a and q_b on every layer, and every linear of layer
  0) in FP8, cast when it loads the weights, as 2026.12.7 did; vLLM and SGLang
  serve q_a, kv_a and q_b in BF16. Part of the throughput lead over them may
  come from this. The cost of serving them in BF16 will be measured for the
  next release. See the
  [performance page](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#34-comparison).
- DeepSeek-V4-Pro: when a wave of whole 8192-token prompts arrives at once,
  the server now decodes 4 passes after every 8 prefill passes of the wave
  instead of prefilling the whole wave first (`[scheduler]
  full_wave_decode_every = 8`, `full_wave_decode_passes = 4`, the new
  defaults). The wave's first requests reach their first token much sooner,
  for a little less output throughput. Measured on 8x B200 with the official
  throughput test, the mean of two server starts with this release's build:
  median time to first token 3.46 s instead of 7.96 s, median time per output
  token 26.3 ms instead of 21.7 ms, output throughput 8,506 instead of 8,595
  tokens/s (-1.0%). The previous behavior's figures come from one earlier run
  on the same machine, not from the same session as the new ones.
  `full_wave_decode_every = 0` in the `--config` file brings back the previous
  behavior; a configuration with `no_mixed_steps = false` runs as before. See
  the
  [quick start](docs/en/quickstart-dsv4pro.md#known-limitations).
- GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4: the
  end-of-sequence token or the `stop_token_ids` entry that ends an answer now
  counts as output, as in SGLang and vLLM. `usage.completion_tokens`
  (`usage.output_tokens` on `/v1/messages`) is one higher for such an answer,
  a request for logprobs gets one more entry, the last, for that token, and
  the generated-token metrics include it. The text is unchanged: it never
  shows the token. Answers that end at a stop string or at the token limit
  are counted as before.
- Device code moved out of the shared crates. The device sampling kernels
  and the host/device KV transfer kernels (`crates/inferground-sampling-cuda`
  and `crates/inferground-kvio-cuda`) are now copied into the hardware layer
  of each model that uses them, for example
  `models/glm53/b200x8/glm53-sampling-cuda`; `crates/` holds no CUDA source,
  nvcc call or architecture default, and the new `devicefree` CPU gate keeps
  it that way. Behavior is unchanged: the same compiler flags, kernel
  instances and pinned header assets, and the same device code in every
  official binary. DeepSeek-V4-Pro's kernel stamp changes, because a comment
  in its `kernels.toml` names the new location.
- Hy4: two kernel paths are on by default: sparse MLA decode in one launch
  per layer on a static tile scheduler (`[scheduler] static_sparse_decode`)
  and one activation quantization shared by the attention gate and the QKV-A
  projection (`[scheduler] share_qkv_gate_quant`); both keep greedy outputs
  bitwise identical. hpc-ops' fused iHC kernels are new and off by default
  (`[scheduler] ihc_hpc = true` turns them on). The three together: official
  throughput +7.25% on 8x B200 (3,660.5 to 3,925.8 tok/s), C16 +1.2% and
  C64 +3.1%, C1 unchanged. The iHC kernels sum in another order, so with them
  on outputs differ from 2026.12.7 at rounding level, with batch invariance
  and lossless speculation kept. Accuracy with them on and Mega MoE off
  stayed within noise of SGLang's on GSM8K (chat), GPQA Diamond, MMLU-Pro
  (1,400-item subset) and LongBench v2; with Mega MoE on as well, GSM8K in
  the completion format does not (see the bullet on both being off by
  default, below). Setting a key to `false` turns its path off. `ihc_hpc`
  needs the `ihc` kernel group, which `./build.sh` fetches as a release
  asset; without it a server with `ihc_hpc` on refuses to start. See
  [changes since 2026.12.7](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#25-changes-since-2026127)
  in Hy4's performance page for 2026.12.14.
- GLM-5.3: the eight GPUs start their prompts in the same prefill steps
  (`[scheduler] aligned_prefill`), now on by default with the default
  `policy = "prefill_first"`; `aligned_prefill = false` turns it off, and it
  is off under `policy = "compatible"`. Official throughput +0.8% on 8x B200;
  greedy outputs are bitwise identical. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- GLM-5.3: the MoE clears its overflow flags with a one-word kernel on idle
  SMs instead of a memset node (`sm_status_reset` in the `moe` kernel asset,
  now `glm53-moe-ffa1952f8f0d`). Full-batch verify steps are 1.1 ms faster
  and official throughput +0.5% on 8x B200; greedy outputs are bitwise
  identical. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- GLM-5.3: each sparse-attention indexer chunk scores only its own range of
  keys, so at 256 concurrent requests a prompt's rows run in chunks of 1,024
  instead of about 570: fewer indexer launches per prefill step, with
  outputs unchanged.
- GLM-5.3: the MoE layers run DeepGEMM's Mega MoE kernel (expert-parallel
  exchange, both expert GEMMs and SwiGLU in one kernel) on verify steps and on
  prefill and mixed steps, on by default (deepgemm kernel group
  `glm53-deepgemm-7b75ce2b40d8`). On 8x B200, verify steps alone gave +5.8%
  official throughput and the prefill and mixed steps a further +9.55%
  (alternated runs). Greedy outputs are not bitwise those of 2026.12.7; the
  release's correctness and accuracy checks pass. It takes 5.48 GiB more
  memory per GPU (the KV cache keeps its size) and about 6.6 s more start-up.
  `GLM53_MEGA_MOE_EXTEND=0` keeps prefill and mixed steps on the release
  kernels, `GLM53_MEGA_MOE_VERIFY=0` turns both off. See
  [changes since 2026.12.7](models/glm53/b200x8/PERFORMANCE-v2026.12.14.md#26-changes-since-2026127)
  in GLM-5.3's performance page for 2026.12.14.
- DeepSeek-V4.1-Flash: a verify step with constrained rows launches its
  forward before it waits for the grammar masks, which it applies before
  sampling, so the wait overlaps the GPUs (`DS41F_GRAMMAR_OVERLAP`, on by
  default; `0` waits first as before). Mixed-load soak +10.6% and the
  schema10 mix +11.2% on 8x B200; the official run has no constrained
  requests and is unchanged. Greedy outputs are bitwise identical.
- DeepSeek-V4.1-Flash: three host-side changes shorten the gaps in the
  full-width decode step: verify contexts written in place, one upload for
  the draft step's inputs, and the draft read deferred
  (`DS41F_HOSTGAP_VERIFY_IDS_IN_PLACE`, `DS41F_HOSTGAP_DRAFT_ONE_UPLOAD`,
  `DS41F_HOSTGAP_DEFER_DRAFT_READ`, each on by default, `0` turns it off).
  Official throughput +2.2% on 8x B200; greedy outputs are bitwise
  identical.
- DeepSeek-V4.1-Flash: on the default launch (1M context, prefix cache off,
  image input on, allocation pool 40960 MiB) the pool keeps up to 20,480 MiB
  of large prefill blocks beyond its size instead of returning them to the
  driver, which removes a stall at the end of long prefills. Other launches
  are unchanged, and `DS41F_ALLOC_POOL_KEEP_HOT_MB=0` turns it off. Official
  throughput +5.0% on 8x B200, greedy outputs bitwise identical, and a
  4-hour soak kept at least 31 GiB free on every GPU. These three were
  measured one on top of another, so the percentages do not add up.
- DeepSeek-V4.1-Flash: with the prefix cache on (`prefix_cache_mb > 0`; it
  is off by default) the router follows prompt prefixes by default
  (`router_cache_threshold` 0.5, was 1.0). Each GPU caches only the prefixes
  it served, so without affinity a repeated prompt hit about one time in
  eight: 64 prompts sent twice hit on 7 of the 64 repeats at 1.0 and on all
  64 at 0.5. A load where every request shares one prefix hits less at 0.5;
  `router_cache_threshold = 1.0` in `--config` keeps the previous routing.
  With the cache off nothing changes. See
  [Request routing](docs/en/quickstart-dsv41f.md#request-routing).
- DeepSeek-V4.1-Flash: every Mega mHC call uses 40 splits of its hidden
  reduction by default (`DS41F_MEGA_MHC_FIXED_SPLITS`, default `40`; `off`
  keeps DeepGEMM's per-call choice). DeepGEMM picks the count from the row
  count of the call (40 up to 192 rows, then 27, 20 and 16), so a prompt that
  shared a large prefill step, such as many copies of one prompt routed to
  one GPU by prefix affinity, could get a different first-token
  distribution than when served alone. Decode and prefill steps of up to 192
  rows keep the count they had; larger prefill steps cost more per call
  (+13% at 2048 rows, +21% at 8192 rows). The official throughput test is
  unchanged within its run-to-run spread (24,785 against 24,760 output
  tokens/s on 8x B200). See
  [Packed prefill steps](docs/en/quickstart-dsv41f.md#packed-prefill-steps).
- DeepSeek-V4-Pro: four scheduler changes that leave results unchanged are
  on by default, `[scheduler] sampling_fanout`, `varlen_layer_no_sync`,
  `prebuild_slots` and `bonus_from_graph` (each `true`; setting one to
  `false` turns it off alone). Measured on 8x B200, four runs each way: the
  first three, measured together with a prefill delay change that stays
  off, +1.8% output tokens/s on the official throughput test and +4.6% on
  the mixed-load soak; `bonus_from_graph` on top of them a further +0.8% on
  the soak, official throughput unchanged.
- Hy4: pooled prefill is on by default (`[scheduler] pooled_prefill`): the
  GPUs compute slices of each other's prompts in one step, so a step that
  carries prompts loads all eight GPUs evenly. Official throughput +13.5% on
  8x B200 (3,942.8 to 4,475.1 tok/s, four runs each way, measured with the
  fused iHC kernels on); greedy outputs are
  bitwise identical to pooled prefill off. Each GPU's KV pool lends slots to
  the other GPUs' slices, so the default context limit drops from 917,110 to
  900,086 tokens (prompt plus output; 805,366 with Mega MoE on, below); with
  `pooled_prefill = false` or with speculative decoding off it stays 917,110. See
  [changes since 2026.12.7](models/hy4/b200x8/PERFORMANCE-v2026.12.14.md#25-changes-since-2026127)
  in Hy4's performance page for 2026.12.14.
- Hy4: Mega MoE is new and off by default (`[scheduler] mega_moe = true`
  turns it on): DeepGEMM's fused
  MoE kernel runs each routed layer's dispatch, both expert GEMMs, the
  SwiGLU and the combine in one launch. Official throughput +16.3% on 8x B200
  (4,485.7 to 5,218.1 tok/s, four runs each way, pooled prefill on in both).
  Outputs are not bitwise identical to `mega_moe = false` (activations are
  quantized to FP8 per 32 columns); speculation stays lossless and batch
  invariance holds. Its buffer and weight scales take 94,720 tokens of each
  GPU's KV pool, so with it on the context limit is 805,366 tokens (822,390
  with `pooled_prefill = false`); the default stays 900,086 (917,110 with
  `pooled_prefill = false` or with speculative decoding off).
- Hy4: Mega MoE and the fused iHC kernels are off by default. With them on,
  first-token sampling distributions differ from SGLang's more than in
  2026.12.7 on two of the four prompts of testkit's sampling reference
  check, and GSM8K in the completion format scores 0.516 against SGLang's
  0.569 (0.566 with them off; the chat format is not affected). With them
  off, sampling is identical to 2026.12.7's. With the defaults, testkit's
  sampling reference check still fails, as it does for 2026.12.7: on two of
  the four prompts the first-token distribution differs from SGLang's by up
  to 0.018 more than vLLM's and SGLang's distributions differ from each
  other (KL 0.037, 0.030, 0.012, 0.034). Turning both on
  (`[scheduler] mega_moe = true`, `ihc_hpc = true`) raises official
  throughput from 4,284.6 to 5,212.5 tok/s (+21.7%) and lowers the context
  limit from 900,086 to 805,366 tokens.

### Known limitations

- DeepSeek-V4-Pro: the server can exit when several requests grow past 9472
  positions while decoding. When two or more requests with prompts shorter
  than 9472 tokens pass 9472 positions (prompt plus output) while they
  decode, and one of them finishes before another request arrives, the
  server can stop with the error "Pro MTP verify replay requires the same
  requests at their committed ends, tokens and drafts". To avoid it, set
  `episode_free_decode = false` under `[scheduler]` in the `--config` file;
  in the official C256 benchmark this made no measurable difference (8,504
  against 8,531 output tokens/s, three runs each, ranges overlapping). The
  next release fixes it.

## [2026.12.7] - 2026-12-07

First public release. Throughput of the release build: see the Performance section of
[README.md](README.md#performance).

### Added

- Compile-time selection of model (`model-glm53`, `model-dsv4pro`,
  `model-dsv41f`, `model-hy4`) and hardware (`hw-b200x8`); a single
  `inferground` binary with `serve`, `prepare` and `info` subcommands.
- Tencent Hy4 on 8x B200. Its weights are under the Tencent Hy License 1.0
  (derived from Apache-2.0, with commercial terms in section 10); users
  download them from Tencent's publications, and InferGround does not
  distribute them. DFly2 speculative decoding is on by default
  (`--disable-speculative-decoding` turns it off); the longest request is
  917,110 tokens (prompt plus output), with speculative decoding on or off.
- OpenAI-compatible and Anthropic-compatible HTTP API with streaming,
  sampling, penalties, logprobs, stop conditions, tool calling, reasoning
  content and structured output.
- Cross-request KV cache with GPU prefix cache, host-memory and disk
  tiers, on all four models. All three are off by default, and one option
  turns each on. They suit workloads that repeat a prefix: a shared system
  prompt, multi-turn chat, agents. [docs/en/cache.md](docs/en/cache.md) and
  each model's quickstart name the options and what turning them on costs. SGLang and vLLM turn the prefix cache on
  by default; InferGround does not, because at high concurrency in a data
  center GPU memory is tight and the hit rate is low, and our implementation
  still has an overhead. `--kv-host-cache-size` turns the host-memory tier on
  with a size (for example `--kv-host-cache-size 64G`) or `auto`, which takes
  half of the host memory left after the model's own use and 64 GiB, at most
  512 GiB, and stays off below 8 GiB; pinning that memory adds about 1 to 3
  minutes to startup at 512 GiB (measured: 107-112 s on Hy4, 48-193 s on
  GLM-5.3), less for a smaller size. `--kv-disk-cache-dir` (an absolute
  path) turns the disk tier on, with `--kv-disk-cache-size` as its limit.
  `--print-config` and `/get_server_info` show the tiers in effect under
  `cache_tiers`.
- Automatic preparation of runtime artifacts from the official weights.
- Test system (`testkit/`) for API, correctness, accuracy, stability and
  performance, parameterized by model and hardware profiles.
- Dockerfile and CPU-only CI gates.

### Requirements

- DeepSeek-V4.1-Flash needs about 560 GiB of host memory per 8x B200 host
  on every context tier, the 1M default included: its Engram tables are in
  host memory by default. With `[scheduler] engram_gpu_storage = true` and
  `--max-model-len` up to 32768 it needs about 377 GiB. Add what the
  operating system and other processes use, plus 10% headroom.
  Measured for the whole server at full-length load; see
  [docs/en/quickstart-dsv41f.md](docs/en/quickstart-dsv41f.md).

### Known limitations

- DeepSeek-V4-Pro: the context is 1048576 tokens (prompt plus output) by
  default, as on the other models. For requests past 9472 tokens each GPU
  sets aside a long-context KV region (about 5.4 GiB at 1048576) and keeps
  8 GiB of device memory in reserve instead of 16 GiB, even when only short
  requests come. A smaller `--max-model-len` shrinks the region, and 9472 or
  less sets aside none and refuses longer requests with 400. A request is
  admitted on its prompt, and its long-context KV grows as it generates.
  When a GPU's region runs short, the server pauses the request that is
  cheapest to redo and resumes it later by prefilling its prompt and output
  again; no request fails for it. See
  [docs/en/quickstart-dsv4pro.md](docs/en/quickstart-dsv4pro.md#long-context).
- Hy4: the context is at most 917,110 tokens (prompt plus output), with
  speculative decoding on or off; longer requests are refused. See
  [docs/en/quickstart-hy4.md](docs/en/quickstart-hy4.md).
- Hy4: image input is limited to one image per prompt; more are refused with
  400 ("At most 1 image(s) may be provided in one prompt."). Images are taken
  only as data URLs, in PNG, JPEG or WebP. The vision encoder runs in BF16; the language
  model's BF16 linear layers are converted to FP8 at load time. See
  [docs/en/quickstart-hy4.md](docs/en/quickstart-hy4.md).
- DeepSeek-V4.1-Flash: requests with images use the prefix cache only for
  their text before the first image; the same image in two prompts is not
  matched yet.
