# Benchmark notes, release 2026.12.21

The notes behind the tables of the [README](../../README.md)'s "How far from
the limit" and "Fellow travellers". Each superscript in those tables links to
its entry here. Nodes A and B are two identical 8x B200 nodes.

## Official method

- For the first three models the attainable bound is the measured throughput
  plus the expected gain of each planned item on the page's list. Each item
  has its basis, a range and a confidence, and overlaps are counted once.
- Hy4 is the youngest line of the release. Its attainable bound is
  "reaching the efficiency our own GLM-5.3 and DeepSeek-V4-Pro builds already
  reach on the same machine". The 2026.12.21 defaults measure 4,281 tok/s
  on node A, 82-85% of the neutral scenario (5,060-5,200 tok/s, the efficiency of
  GLM-5.3). With Mega MoE and the fused iHC kernels on, the same code
  measures 5,212.5 tok/s and every part of a step is at or near the neutral
  scenario's unit cost. They are off by default because with them on,
  first-token sampling distributions move further from SGLang's on two of
  the four prompts of the sampling reference check, and GSM8K in the
  completion format scores 0.516 against SGLang's 0.569, outside noise. So
  the defaults do not reach the neutral scenario. Their numerics are being
  fixed, with 2026.12.28 as the target for turning them on by default.

<a id="o1"></a>
¹ GLM-5.3 is measured on node B, the node where its competitors were
measured, in both releases: 2026.12.14 as the mean of three starts, 2026.12.21
as the mean of three runs of the release build (8,746, 8,731 and 8,770). The
attainable bound on the GLM-5.3 page is worked out for the path without Mega
MoE (7,500-7,630 tok/s). With Mega MoE on by default, both releases measure
above it, and the bound has not been recomputed for Mega MoE.

<a id="o2"></a>
² The optimistic scenario (also DeepSeek-V4-Pro's decode read bandwidth,
6,030-6,230 tok/s) was computed for 2026.12.7, before pooled prefill and Mega
MoE. It has not been recomputed since, so no share of it is stated.

<a id="o3"></a>
³ DeepSeek-V4-Pro: both values on node A with the official method of
2026.12.14's page, at the default context limit of 1,048,576 tokens.
Each is the mean of three server starts with one run each: 2026.12.14
8,494.3 (its README's figure), 2026.12.21 8,531.3 (8,547.9, 8,521.1 and
8,524.9), the release build on 2026-12-21; +0.4%. On node B, the 2026.12.14 build
measured again for this release and the 2026.12.21 release build read 8,460
and 8,470 tok/s (one run each, +0.1%), as supporting evidence.

<a id="o4"></a>
⁴ DeepSeek-V4.1-Flash: both values on node A, each the second timed run
after a server start. 2026.12.14 is the mean of two starts of its release
candidate, alternated with DeepInfer (its README's figure); 2026.12.21 is
the mean of two starts of the release build on 2026-12-21 (24,730.4 and
24,234.0), +0.9%. In the same window, alternated with it (ABBA), the
2026.12.14 release build read 24,675.6 and 24,641.7 (mean 24,658.7), so
2026.12.21 was 0.72% lower there, less than the 2.0% between its own two
starts. Two runs within one
DeepSeek-V4.1-Flash start have differed by about 3%, so a difference within
2% either way, in this row or the two others, is not read as a gain or a
loss. On node B, the 2026.12.14 build measured again for this release and
the 2026.12.21 release build read 23,745 and 23,330 tok/s (the first run of
one start each, −1.7%), as supporting evidence. The attainable bound is 2026.12.7's and was not
recomputed, so no share is stated (2026.12.7: 93-98%).

<a id="o7"></a>
⁷ Hy4: both values on node A, each the median of three server starts with
one run each: 2026.12.14 4,284.6 (its README's figure), 2026.12.21 4,280.5
(4,278.7, 4,280.5 and 4,298.3; mean 4,285.8), the release build on
2026-12-21; −0.1%. On node B, the
2026.12.14 build measured again for this release and the 2026.12.21 release
build read 4,285 and 4,269 tok/s (one run each, −0.4%), as supporting evidence. From 2026.12.21
Hy4's GPU prefix cache is on by default; the official prompts share no
prefixes, so the official window has no cache hits.

<a id="o8"></a>
⁸ MiMo-V2.6-Flash is new in 2026.12.21: one run of the release build
(`8d6a9ec57`) on node B, 12,541.7 tok/s. Against another engine it was
measured on node A with the release-candidate build `da7f1e3d9`, a different
node and build: 12,393 tok/s, the mean of two pairs alternated with SGLang
0.5.23 with MTP (8,977), 1.38x. The distance to the hardware limit has not
been analysed for it yet.

<a id="theoretical-bound"></a>
**Why the theoretical bound is out of reach today.** It assumes each phase is
limited only by its tightest resource, a perfect schedule and zero cost for
everything else. The distance from the attainable bound to it is the part we
cannot yet name concrete work for. It has four main causes:

- **The power cap.** Under the 1,000 W limit, with the tensor cores fully
  loaded, the SM clock falls from about 1,965 MHz to 1,250-1,500 MHz, and the
  tensor cores and HBM cannot both run at their peaks. Prefill and full-batch
  decode already run at the power cap, so part of the time one kernel saves
  turns into a lower clock for the others.
- **Expert-parallel synchronization.** Every MoE layer exchanges data between
  the 8 GPUs twice and waits for the busiest, or slowest-clocked, GPU. Which
  GPU is busiest is decided by the model's routing.
- **Kernels at real shapes.** A decode step has only tens to hundreds of rows.
  GEMMs, the expert exchange and small kernels are bound by the fixed latency
  of each call, not by bandwidth or compute. Sparse attention at real shapes
  also runs well below the peak of a large GEMM.
- **A real schedule.** In the ideal schedule all requests start and finish
  together. In the real test corpus a few requests never get a draft
  accepted, and at the end of the run only one or two requests are left.

## Long agent conversations

- Total tok/s is (prompt + output tokens) / window seconds, where the prompt
  tokens include those served from the prefix cache. This is AgentX's
  definition, so most of the total is cached prompt tokens. Output tok/s is
  the tokens generated per second. Both come from the same run and window.
- No row was measured on the release build. Each figure is a pre-release
  build with that release's defaults; the two columns of a row use the same
  node, command and window length. The notes give the builds. The
  2026.12.14 column is not the 2026.12.14 release build.
- Each model's run uses its own window (13 minutes for GLM-5.3, 18 for
  DeepSeek-V4-Pro, 15 for DeepSeek-V4.1-Flash and MiMo-V2.6-Flash, 45 for
  Hy4), so the rows are not compared with each other.
- Most cells are one run; the notes say which are more. Run-to-run noise on
  this load is larger than on the official method (two runs of
  DeepSeek-V4-Pro differ by 13.6%).
- This load and the official method measure different things. Here a session
  also waits its recorded tool time between turns, which no engine shortens,
  so a faster engine gains less than on the official method.
- The conditions of each other engine's run are in the notes. The GLM-5.3
  and DeepSeek-V4.1-Flash runs of SGLang do not meet all of our comparison
  rules, and their notes say where.

<a id="ag-a"></a>
ᵃ GLM-5.3: the 2026.12.21 defaults on pre-release build `131be818a` and the
2026.12.14 defaults on build `c05f33b61`, with the prefix cache and a
1,536 GiB host-memory tier on, one run each. Both runs lasted 780 s, below
the harness's 900 s minimum, and the figure is their first 13 minutes. With
the long-prompt rule (off by default, four keys) the total is 246,409 and
247,737 at a longer first-token time for long prompts. SGLang (source commit
`2544c9a`, not a release) ran its long-conversation configuration once, with
a 1,536 GiB host-memory tier; the figure is the first 13 minutes of the
measured window. In the first 4 minutes of that window it was still loading
Triton kernels for the first time (35 loads) with 0.07-0.29 GiB of GPU memory
free, and its warm-up had 21 retried memory allocations. Our comparison
rules set aside a run that loads kernels inside the window; the 1.37x is
stated with these conditions. See its
[page](../../models/glm53/b200x8/PERFORMANCE-v2026.12.21.md#26-changes-since-20261214).

<a id="ag-b"></a>
ᵇ DeepSeek-V4-Pro: the 2026.12.21 defaults on pre-release build `f68bac7e6`
(mean of two runs, 194,804 and 221,328) and the 2026.12.14 defaults on build
`4b800f0c4` (one run), with the prefix cache and the host-memory tier
(`auto`) on; first 18 minutes. SGLang 0.5.23 (`297e54f`) in its
long-conversation configuration was run once at prefill-decode interval 128
(155,806) and once at 32 (165,105); the ratio uses the better one. SGLang was
measured 7 days before InferGround, and the single-run ratios lie between
1.18x and 1.34x. On output tok/s the ratio is 1.06x (1,432 against 1,356;
single runs 1.00x-1.11x): in the window our prompts averaged 118,000-123,000
tokens and SGLang's 91,000-102,000, so the same output carries more prompt
tokens on our side. Time to first token and time between tokens are longer than
SGLang's. See its
[page](../../models/dsv4/b200x8/PERFORMANCE-v2026.12.21.md#26-changes-since-20261214).

<a id="ag-c"></a>
ᶜ DeepSeek-V4.1-Flash: the 2026.12.21 defaults on pre-release build
`fc69628ae` (the release adds one fix to page order), one run, with the
prefix cache and the host-memory tier (`auto`) on. The 2026.12.14 defaults
were run twice, on build `9acdfcf7f` (309,297, +284%) and on build
`467f7a3e2` (320,923, +270%), the second closer to the 2026.12.14 release.
The two columns were measured 9 and 7 days apart. SGLang ran a nightly
image (`e45e1d0c`), not a release, in one long-conversation configuration
(radix cache and HiCache at ratio 2, shortest prefill first, prefill-decode
interval 128, DSpark with 6 drafts, DP8 + EP8, sglang-router), one run on
2026-12-09, nine days before our 2026.12.21 run. Our comparison rules ask for
the latest release, several configurations and the same measuring window;
the 1.31x is stated with these conditions. See its
[page](../../models/dsv41f/b200x8/PERFORMANCE-v2026.12.21.md#25-long-multi-turn-conversations-prefix-cache-on).

<a id="ag-d"></a>
ᵈ Hy4: the configuration recommended for long conversations, which adds a
1,536 GiB host-memory tier (`--kv-host-cache-size 1536G`), one run of build
`146687317`, the change that set 2026.12.21's cache defaults; with the
release defaults 45,809. SGLang ran with its configuration for the official
method, not its long-conversation one, and failed the health checks (37% of
the window's requests cancelled), so no ratio is stated; vLLM's KV cache
cannot hold this load. See its
[page](../../models/hy4/b200x8/PERFORMANCE-v2026.12.21.md#36-long-agent-conversations-of-the-competitors).

<a id="ag-e"></a>
ᵉ MiMo-V2.6-Flash: the release-candidate build `da7f1e3d9` at its defaults
plus `[scheduler] prefix_cache = true` (GPU memory only), one run each. SGLang
keeps the sessions' prefixes in a host-memory tier twice its GPU pool, which
this release does not have for MiMo-V2.6-Flash: two thirds of our prompt
tokens are computed instead of read from the cache. A host-memory tier is
planned for the next release. See its
[page](../../models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md#21-official-throughput-c256).

## Fellow travellers

Each row's InferGround value is the 2026.12.21 value of the official table
above, on the same node as the other engines.

MiMo-V2.6-Flash, new in 2026.12.21, is 1.38x SGLang with MTP on the
official method (note ⁸). On long agent conversations SGLang is ahead
(0.54x): it keeps the sessions' prefixes in a host-memory tier, which this
release does not have for MiMo-V2.6-Flash yet. See its
[performance page](../../models/mimo26f/b200x8/PERFORMANCE-v2026.12.21.md).

Nodes A and B are two identical 8x B200 nodes; numbers are compared only
within one node. The other engines were measured for 2026.12.7 and not again,
except DeepInfer, which alternated with InferGround on one node in one
window for 2026.12.7 and 2026.12.14 (22,922 tok/s in the 2026.12.7 window)
but was not measured again for 2026.12.21. On node B we
also measured two models only against 2026.12.7, which was not measured there
again:

- DeepSeek-V4-Pro, 2026.12.7 at 8,468: SGLang 7,430, TensorRT-LLM 7,195,
  vLLM 5,843 (1.14x, 1.18x, 1.45x).
- DeepSeek-V4.1-Flash, 2026.12.7 at 23,487: TensorRT-LLM 20,113, vLLM 15,750,
  SGLang 12,435 (1.17x, 1.49x, 1.89x).

<a id="f5"></a>
⁵ SGLang was measured on 2026-11-24 at context 9,472, not alternated with
InferGround; InferGround runs at its default context limit of 1,048,576.

<a id="f9"></a>
⁹ DeepInfer was not measured again for 2026.12.21. 22,348 is its reading in
2026.12.14's window on node A, alternated with InferGround then; the
2026.12.21 ratio sets this release's node A value against it.

<a id="f6"></a>
⁶ The checkpoint ships Hy4's attention input projections in BF16. InferGround
casts q_a, kv_a and q_b on every layer, and every linear of layer 0, to FP8
when it loads the weights, while vLLM and SGLang serve them in BF16. Part of
the lead may come from this; the cost of serving them in BF16 will be
measured for the next release.

MiniMax-H3, new in 2026.12.14, runs one job at a time on all eight GPUs of
one node. With the release defaults, under a latency limit of twice SGLang's
single-request time at the 90th percentile, its estimated capacity is 1.06x
to 1.24x that of SGLang 0.5.23 and 1.47x to 2.47x that of vLLM-Omni 0.34.0,
for the same requests, across `t2va`, `fl2va` and two `ref2va` shapes.
Capacity is the request rate it can take with the 90th percentile within the
limit, estimated from runs at one and two concurrent requests. The engines
were measured one after another, not alternated. vLLM-Omni's default layout
does not load on this node, so it ran with its text encoder over the 8 GPUs.
See its
[performance page](../../models/mxh3/b200x8/PERFORMANCE-v2026.12.14.md).
