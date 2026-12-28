# InferGround testkit reference

The details behind [README.md](README.md): every suite, what each gate
compares, the profile keys, the result format and the data sets. Read the README first for what the
test kit is for, how a test is run and how its result is judged.

## Layout

| Path | What |
|---|---|
| `profiles/models/<model>.toml` | served name, context length, tool / reasoning formats, features, per-model gates |
| `profiles/hw/<hw>.toml` | GPUs, memory, cache tier sizes, per-suite wall-clock budgets, client fan-out |
| `baselines/<model>/<hw>/<suite>.json` | reference numbers; every entry carries provenance (engine, version, recipe, weights, date, job ids: the job ids of the scheduler that ran the measurement, kept as a record of origin; they cannot be looked up from outside) |
| `data/MANIFEST` | every eval set with its sha256; raw data is never committed |
| `testkit/suites/` | smoke, api, correctness, accuracy, cache, stability, perf, robust, video |
| `testkit/fake_server.py` | CPU fake OpenAI/Anthropic server with fault injection, for the self-test |
| `tests/` | self-test: clean run passes, every injected defect is caught |

## Profiles

A profile is plain TOML; every value is read by its dotted key (`perf.mix_concurrency` is
`mix_concurrency` in `[perf]`), and `--set KEY=VALUE` overrides one for a single run.

Model profile, `profiles/models/<model>.toml`:

| Section | Holds |
|---|---|
| `[model]` | `id` (the name used everywhere else), `served_name`, `weights_sha256` (the weights a baseline belongs to, from `testkit weights-id`), `weights_aliases` (ids of the same tensors reached through other directories; a run uses only references recorded on its own weights: the id of `--model-path`, matched through these), `max_model_len`, `chat_format`, `tool_call_format`, `reasoning` (`parser`, the request `toggle`, `default_on`; `toggle_on` / `toggle_off` when the switch takes values other than true / false), `vision`, `spec_decode`, `bitwise_deterministic` |
| `[features]` | what the server claims (tools, parallel tools, reasoning, structured-output kinds, Anthropic API, top logprobs, cache tiers); a case whose feature is absent is skipped, not failed |
| `[sampling]` | the model's recommended sampling defaults |
| `[api]`, `[correctness]`, `[accuracy]`, `[cache]`, `[stability]`, `[perf]` | per-suite settings: lengths, concurrency, corpora (data/MANIFEST ids), character budgets for long inputs |
| `[video]` | a video model (`[model] kind = "video"`): the case file and the reference file (recorded by `python -m testkit.video`), frame rate and alignment |
| `[lifecycle]`, `[paths]`, `[robust.launches.NAME]` | the robustness gates: long-prompt length, counters that tell an injection point was reached, gauges that must return to zero, fatal log substrings; the required paths of path coverage (a `/metrics` series or a log pattern each), the paths without a counter (reported, not judged), launches of their own |
| `[gates]` | per-model thresholds; a key absent here takes the generic value in `testkit/core.py` (`GENERIC_GATES`) |

The cache tier cases attribute hits to a tier by `cached_tokens_total{source="device|host|storage"}` in
`/metrics`; for a server that exports its own counter instead, `[cache] tier_hit_metrics` maps a tier to
it (summed over its labels), e.g. `{ storage = "<server>_disk_prefetched_tokens_total" }`.

Hardware profile, `profiles/hw/<hw>.toml`: `[hw]` (`id`, GPU count and memory, host memory, the
host and disk cache tier sizes the cache suite uses), `[budgets]` (wall clock per suite; a suite
past its budget is TEST_BOUND) and `[load]` (client processes, overload concurrency, soak length).

`testkit profiles-check` lists transition-only switches still on (`--release` fails on any).

## Suites

| Suite | Cases | Verdict |
|---|---|---|
| smoke | startup, `/health`, `/health_generate`, chat, streaming chat, `/v1/models`, graceful shutdown | all pass |
| api | field-level schemas, SSE framing and `[DONE]`, `include_usage`, stop / stop_token_ids / max_tokens / min_tokens, logprobs, error codes (400, 401, 413, 404, 503), tool calls (auto, required, named, parallel, streaming), reasoning split and toggle, json_schema / json_object / regex validity, Anthropic `/v1/messages`, official SDK compatibility, `/tokenize` round trip, `/metrics` | protocol cases item by item; validity rates >= gates |
| correctness | run-to-run self agreement; greedy agreement with the reference; logprob error; sampling distribution vs own logprobs and vs the reference (chi-square, KL); top-k / top-p / min-p support; speculative decoding on vs off; cache hit vs miss for device, host and disk tiers | see "Determinism" |
| accuracy | GSM8K (1319, 5-shot; the first `#### N` answer line, else the last number), MMLU-Pro (1400, seeded subset), GPQA-Diamond (198), LongBench-v2 (short); MMMU validation (seeded 512 of 900, image_1 only, greedy 256 tokens) for vision models | abs(delta) <= sigma x combined stderr |
| cache | multi-turn, shared system prompt, long document: hit ratio and throughput; eviction pressure at twice the host tier (twice the device pool, with no relaunch, for a model with no host tier that gives cache.device_pool_tokens); disk tier after restart | hit ratio >= gate; no errors |
| stability | mixed soak (ShareGPT, long input, tools, structured, 5% disconnects); concurrency ramp to 2x capacity; disconnect storm; fuzzing; max context boundary; SIGTERM drain; worker kill | no crash; RSS / VRAM / fd trends within gates; errors only where expected |
| robust | lifecycle injection under overload (client-ended requests while queued, after admission before the first prefill chunk, mid prefill, mid decode, at the response headers, by client timeout, cancelled then resent, mid speculative verify); the C256 agent load for hours with 2 % injections (soak) | healthy throughout, no restart; untouched requests' greedy output as without injection; gauges back to zero; no fatal log line; soak: failure share, last hour vs first hour, no leak |
| video | a video server (profile `kind = "video"`; its rounds are this suite alone): MP4s byte-identical to the reference engine's, API replies the reference's or an approved difference, requests beyond the model card's limits refused with an error naming the limit, container and streams, mixed task order, jobs deleted while queued / denoising / encoding, broken uploads and downloads, a full queue, restart during a job, hours of mixed load | every output the reference's bytes; no leak; every listed path reached |
| perf | official C256 8K/1K closed loop (gated against the InferGround baseline; measured as SGLang bench_serving does since 2026-11-19: warmup, flush, synchronised start, window from release to the last request's end); C1 / C16 / C64 TTFT, TPOT, ITL percentiles (ITL per streamed event and per decode step, with tokens per event: with speculative decoding one engine sends each token as an event and another the whole step, so per-event ITL compares only a run with the same engine; across engines compare TPOT or the per-step ITL); cache-hit throughput; mixed-load phases (`perf.mix`: greedy, T=0.7, 10% json_schema, 5% disconnects, the soak mix; output rate and TTFT p50 / p90 per phase); agent load (`perf.agent`: AgentX corpus and harness, prefix cache on, per-point tok/s, TTFT p50 / p90, interactivity) | official regression <= gate (baseline of the same method only); perf.mix: no phase significantly slower than the same-machine competitor baseline (see "Mixed load"); perf.agent: same test per point, failed requests <= 10 % (see "Agent load"); rest reported |

### Reference runs and long context

A reference runs the same decode path as the engine under test: speculative decoding on when the
engine's release form uses it, off when it does not (the reference's speculation changes the numeric
path of every token after the first, which logprob comparisons see). A reference recorded on another
path says so in its entry (`generation_note`). Where a case compares logprobs point by point
(api.prompt_lengths), each reference is three cold runs that agree on every length's first token; with
two references the case is judged against the one with the lower own run-to-run error, and its MAE
threshold is the larger of the gate and the error between the two references' means. The measured MAE
and that threshold are taken on the same positions: per length, the common token prefix of the engine
and every run of both references. With fewer than 20 such positions in all, the one-reference rule
applies instead (the result's `positions_rule_used` says which): the engine's common prefix with the
judging reference and the gate alone; with fewer than 20 there too, the result is an infrastructure
error, not a pass or a fail.

Every length's first generated token must be the judging reference's, with two exceptions from
testkit 2026.12.21 on (earlier trees, including those released with 2026.12.7 and 2026.12.14,
required the judging reference's first token at every length and keep that rule):

- A length where the second reference, on the same prompt, chose another first token is not
  judged: the references themselves disagree there, so an engine that agrees with either one would
  otherwise fail by construction. The result lists these lengths (`first_token_references_disagree`).
- A different first token still matches when the judging reference, averaged over its runs, scores
  it within `logprob_mae_max` (0.05 unless the profile sets another) of its own first token: a tie
  the reference cannot tell apart either. A token missing from any run's top list never matches this
  way. The result lists each such length with both tokens and the gap (`first_token_ties`).

Both cases are recorded in the result next to `first_token_match`; the rule itself is in
`first_token_rule`.

Long context (api.long_context, run when the profile sets `[long_context] run = true`): one request
per length, 16K, 32K, 64K, 128K, 256K, 512K and 1M - 32 tokens, cut at the context the server
serves (the cap itself is then the last length; `--set api.long_context_lengths=...` picks others).
The prompts are prefixes of one token stream, the profile's official corpus prompts joined end to
end; every request is cold (its own cache_salt), greedy, 16 tokens with top-5 logprobs. Each length
must come back with exactly that many prompt tokens, a finite continuation and a healthy server; a
profile's `long_context.required_max` above the served context fails. A reference is two cold runs;
against it every length's first token must match (lengths where the reference's two runs disagree
are reported only) and the logprob MAE on the common greedy prefix is gated as in
api.prompt_lengths. A reference that cannot serve the longest lengths records the ones it served.

### Mixed load (perf.mix)

perf.official measures one shape; a server can lead there and fall far behind once sampled,
constrained, disconnecting or long-input requests share the batch. perf.mix runs five phases
(`perf.mix_phases`), each a closed loop of streamed chat requests: `greedy`, `t07`, `schema10`
and `disconnect5` at `perf.mix_concurrency` (256), `soak_mix` (stability.soak's mix) at
`perf.mix_soak_concurrency` (256, the same as the other four phases; it was 384 before 2026-12-01,
with no recorded reason; a reference only matches a run at the same concurrency, so a 384 baseline
is never compared with a 256 result); its long documents are cut to `perf.mix_long_chars` when the
profile sets one (a context the documents must fit), else to `stability.long_chars`. A phase warms up 45 s, measures 180 s and drains up to 60 s
(`perf.mix_warmup_s`, `_window_s`, `_drain_s`); output tokens come from usage and are counted in
the window in proportion to each request's chunks there.

Both sides run with the cross-request prefix cache off (decided 2026-11-24). For a InferGround binary
it launches, testkit passes the profile's `[perf.mix_cache_off] config`, and before measuring it
checks the state: `serve --print-config` against `[perf.mix_cache_off] check`; for other engines
`/get_server_info` (SGLang `disable_radix_cache`, or `prefix_cache` / `enable_prefix_caching`) or the
launch command (`--no-enable-prefix-caching`); an engine that reports none of these needs
`--set perf.mix_prefix_cache_evidence=TEXT`. A cache that is on, or a state that cannot be
established, is an ERROR. Every entry records `prefix_cache` (and its evidence), and a reference
matches only with the same value, so an entry recorded without it is not compared.

The gate follows the sampling reference test: the window is cut into `perf.mix_batches` (12)
batches, and per phase one-sided Welch t-tests on the batch values ask whether the output rate is
below (1 - `perf.mix_tok_s_tolerance`) x the reference's, and whether the log TTFT p50 / p90 is
above (1 + `perf.mix_ttft_tolerance`) x the reference's; both tolerances are 0 (every phase at
least the competitor's rate, TTFT no worse). The smallest p times the number of tests must be
>= `mix_pvalue_min` (0.001); a mean behind without significance is listed in
`behind_not_significant`. The references are every competitor with a perf.mix baseline
(SGLang, vLLM or DeepInfer, recorded with `testkit baseline --only perf.mix`) of the same method,
concurrency, window and batch count; without any the case is an ERROR. Each phase (and kind) is
compared with each of them, the number of tests counting every comparison: a phase passes only when
it is not significantly behind any competitor. `vs_reference_all` lists every competitor's
comparison, `vs_reference` the least favourable one per phase. A profile's `perf.mix_known_gaps`
(`"phase@engine"` or `"phase.metric@engine"` = reason) reports those comparisons under `known_gap`
with whether they are significant and leaves them out of the gates; `testkit profiles-check` lists
them.

A minority kind cannot move a phase's TTFT p90 (soak_mix has 2 % long documents), so each phase
also reports TTFT and end-to-end latency p50 / p90 / p99 per request kind (`by_kind`) and TTFT per
prompt-length band (`by_prompt_len`: prompt_tokens <= 2048, > 2048, unknown without usage), and
gates every kind the reference has data for (`mix_kind_pvalue_min`, 0.001): TTFT for a streamed
kind, end-to-end latency for one that is not (long, tools, structured in soak_mix). The count of
the kind's values above the reference kind's p90 x (1 + `perf.mix_ttft_tolerance`) is tested
one-sided (binomial, against 10 %), Bonferroni across the kinds; a kind with requests but no value
in the window fails. A reference without per-kind entries is listed in `kind_not_gated` (`phase.kind.metric@engine`).

What the test does not see: the batches all come from one server start, so the t-test measures the
noise within a run, not between starts. Two starts of the same binary and configuration have
differed by about 1-1.5% in output rate, in either direction (to be measured exactly). A single run
against a single reference therefore cannot settle a difference below that; the tolerances stay 0,
and such a result is read with that noise in mind. (A mode that measures start-to-start noise with
two starts of the same configuration is an idea, not scheduled.)

### Agent load (perf.agent)

perf.agent replays the InferenceX AgentX corpus (393 Claude Code sessions: prompts with a median of
142K tokens that grow turn by turn, recorded tool-execution gaps, sub-agent fan-out) with AgentX's own
harness (`agentx-harness` 1.0.14, its `agentx` scenario), so the numbers use the conventions of its
public dashboard. `jobs/agentx-setup.sh HOME` installs the harness exactly as `jobs/agentx-requirements.txt`
(three packages there are newer than the harness declares, for security fixes; its header says which)
and caches the corpus at the pinned revision (data/MANIFEST `agentx-cc-traces-weka-062126`); runs are
offline. Each point of `perf.agent_points` (`{name = concurrency}`) runs `perf.agent_duration_s` (900, the
AgentX minimum) after the harness warm-up on a freshly started server; against an external server pass
`--set perf.agent_point=NAME`. Run it on its own (`--suite perf --only perf.agent`): testkit then launches
the server with the prefix cache on (`[cache.on]`), on both sides, unlike perf.mix. Agent prompts reuse
98 % of their prefix, so a cache-off run would only measure long prefill. Metrics per point: total and
output tok/s, TTFT p50 / p90 and interactivity (1 / ITL p50); gate as perf.mix (batch means, one-sided
Welch against every competitor with a matching baseline, Bonferroni, `gates.agent_pvalue_min`), plus
failed requests <= 10 %. A point whose client dispatch lag p99 exceeds `perf.agent_client_lag_p99_max_s`
(1 s) is invalid (the client may be the bottleneck); the harness' CPU use is reported. Also reported:
the usage-based cache hit rate of both sides, the theoretical one, and both sides' speculative
acceptance length next to the AgentX golden one (`perf.agent_golden_al`; AgentX simulates acceptance,
perf.agent verifies for real). `perf.agent_known_gaps` works as perf.mix's (`all@engine` covers a whole
competitor). Requests are never pinned to a DP rank: the replay measures the deployment as it routes. A DP
engine that spreads one session over its ranks (load balancing rather than prefix affinity) loses hits,
so each side's routing is recorded (`dp_routing`: the routing and prefix-cache keys of
/get_server_info, plus `perf.agent_dp_routing` for a router in front of the server, e.g. sglang-router's
policy) next to the usage hit rate per session (`cache_hit_by_session`: quantiles over sessions, also
without each session's first request in the window). A point is `name = C` or a table with `side`
(`ours` / `reference` for one side's own variant), `compare_with`, `report_only` and a server `config`
merged on top of the profile's `[perf.agent_launch]` (config and env for every point); such a point runs on
its own launch. The acceptance length is read from the server's /metrics counters or, for a launch testkit
manages, from step-log verify lines (`emitted=` / `rows=`); the same log's queueing (`waiting=`) is reported.

### Robustness (robust, path coverage)

Three release gates, for two kinds of defect the other suites do not reach: a cancel after admission but
before the first prefill chunk (only under overload with clients that give up), and a hang that needs a
prefill of 2,048 tokens or more.

- **Path coverage.** Every run writes `metrics.final.json`: the server's `/metrics` at the end of the run
  and before each restart (one snapshot per server generation; their counters add), and the count of
  each log-evidenced path in the server log. `testkit path-coverage --model M DIR...` adds them over the
  runs of one build (runs of more than one build: ERROR) and fails when a `[paths] required` entry stayed
  at 0 ("path not reached: NAME"); a series the server never printed reads as 0. `gaps` (paths without a
  counter) and `not_applicable` are listed only. round-summary does the same over the round's stages,
  and needs every robust run (lifecycle on the default and the agent launch, soak, pressure): a missing one
  is an ERROR. `round-summary --partial` is for development rounds: the verdict is PARTIAL, never PASS, with
  the list of what was not run. `round-summary --escapes FILE --release VERSION` lists the records of an
  escapes file (defects found after a release, see `testkit/escapes.py`) that the gates catch from VERSION on,
  each with the run that proves it; a record without one fails the round. Several
  robust.lifecycle runs of one round each take a directory of their own (`--out ROUND/lc-agent`).
- **robust.lifecycle** (`--suite robust --only robust.lifecycle`, 30 min). The server runs above its running limit
  (closed loops of greedy requests; a queue forms) while requests are ended by the client at each point,
  each at least `lifecycle.per_point` (20) times; a point with a counter in `lifecycle.point_counters` is
  judged by the counter, the rest as the client saw it. Control prompts (number runs to continue, greedy) are
  sent at idle, under the load alone (reported) and after each point: identical on a bitwise-deterministic model, otherwise at least
  `gates.self_agreement_floor`. After the load every gauge of `lifecycle.zero_gauges` (and the generic
  running, queued and router in-flight gauges) returns to 0 and `kv_used_pages` to its idle value within
  `lifecycle.drain_s`; where the server has vLLM's gauge names, `num_requests_waiting` was above 0 under the
  load (`lifecycle.queue_gauge = false`: not asked) and `kv_cache_usage_perc` within 0 to 1 on every rank; `/health` stays 200 every second, the worker count and the server generation do not
  change, and the server log from the case start holds none of `lifecycle.fatal_log` (plus `panicked at`
  and `inferground: backend failed:`). Launches: the release default; `--set robust.launch=agent` the C256
  agent launch (perf.agent's, prefix cache on: the resend point runs, half of the long prompts share a
  cached preamble); `--set robust.launch=NAME` a `[robust.launches.NAME]` of the profile.
- **robust.pressure** (profiles with `[lifecycle.pressure]`; `--suite robust --only robust.pressure
  --set robust.launch=<its launch>`). For paths that need memory pressure (cache eviction,
  requests taken out of their slot and prefilled again): a launch with a smaller context, hence a
  smaller KV region, and the profile's phases one after another ("distinct": prompts with nothing in common;
  "branch": prompts that leave a cached conversation part way). Each counter of the profile must move by its
  count, every request return all its tokens, and the server stay healthy as in robust.lifecycle.
- **robust.thresholds** (profiles with `[[robust.thresholds]]`; `--suite robust --only robust.thresholds`). Inputs
  on both sides of each threshold where the engine switches path. Each entry has a `name`, a `kind`, `at` and
  `where` (the code that switches there). `tokens`: prompts of exactly T-1, T and T+1 tokens (built with
  /tokenize), `n` (8) per length, each hiding a code word at its start and asking for it at its end, greedy with
  16 new tokens. `batch`: B-1, B and B+1 such prompts of 512 tokens at once. `limit`: T is the longest prompt
  the server accepts; T-1 and T are accepted and T+1 is refused with a 4xx. Gates: every reply reads back its
  code word (no tolerance), the server stays up with no fatal log line, and a bitwise-deterministic model gives
  the same output at the three batch sizes (other models list the prompts whose output changed). A miss is
  labelled with the reference's answer to the same prompt from its own baseline run of this case ("reference
  also wrong" is reported; the case still fails).
- **robust.pairs** (`--suite robust --only robust.pairs`). Request features in pairs: streaming, logprobs, n=2,
  stop strings, json_schema, tool calls (tool_choice required), images, long prompts (`robust.pairs.long_tokens`,
  else `lifecycle.long_prompt_tokens`), a prefix hit (the same request sent twice) and thinking, those the profile
  claims less `robust.pairs.skip`. A pairwise cover (every pair of on / off values in at least one combination;
  json_schema, tools and stop strings never together) gives about ten combinations of
  `robust.pairs.prompts` (4) prompts each. Gates: every reply keeps its own features' contract (as many choices
  as asked, a known finish reason, no stop string in the text, JSON that follows the schema and tool calls that
  parse unless cut by max_tokens, one logprob per completion token), no fatal log line, no restart. The case
  runs on one launch; `[robust.pairs] launches` lists the launches to run it on (default, agent or a
  `[robust.launches.NAME]`), at most four, one run each with `--set robust.launch=NAME`.
- **robust.soak** (`--suite robust --only robust.soak`). perf.agent's harness at the `robust.soak_point` (c256) for
  `robust.soak_hours` (6) of measurement after its warm-up, on the agent launch, with
  `robust.soak_inject_share` (2 %) of its request rate added as client-ended requests. Gates: failed
  requests of the harness (injections excluded) <= `robust_fail_share_max` (0.1 %); a fixed probe run on the
  same server before the load and after its drain (prefix cache flushed, `robust.soak_probe_concurrency` 128
  slots of unique prompts of `robust.soak_probe_isl` ~2,048 tokens and `robust.soak_probe_osl` 512 output
  tokens for `robust.soak_probe_seconds` 600, output tokens over the window after `robust.soak_probe_warm_s`
  120): after / before >= `robust_probe_after_before_min` (95 %); each watched gauge's hourly minimum
  not above 1.05 x the first hour's + 2; host RSS, VRAM and fds as stability.soak judges them; the
  gauges back at zero after the load; no fatal log line. Reported, not judged: the agent load's output per
  hour (by request end, `last_over_first_hour`, and from the server's own counters, `server_by_hour`) and
  its make-up per hour with a load-normalised prefill view (`load_breakdown`): the replayed sessions
  deepen as the hours go and replacement sessions start cold, so its hours are not the same load.

### Greedy gates (two paths)

- **Raw completion path** (`correctness.greedy_raw`): token-id prompts of the official corpus
  through `/v1/completions`, no chat template, greedy, `ignore_eos`, ~1K tokens at the official
  concurrency. Whole-output identity is gated here: run-to-run (`self_agreement_floor`), against
  the reference (`greedy_agreement_min`) and not below the SGLang <-> vLLM agreement (its point value;
  `[correctness] cross_engine_bound = "wilson95"` gates at its Wilson 95 % lower bound instead, for a
  model whose references agree with themselves less than with each other).
- **Chat path** (`correctness.self_consistency`, `correctness.greedy_agreement`): a thinking model
  reasons for the whole budget behind its chat template, where near-tied tokens make whole-output
  identity meaningless between runs. Identity is reported only; the wide gate is that outputs do
  not diverge from the reference significantly earlier than a null distribution does (one-sided
  Mann-Whitney on first-divergence positions): the reference against itself, or, with
  `correctness.chat_divergence_null = "cross_reference"`, the second reference engine against the
  reference (for engines whose own runs agree far longer than any two engines do). Plus the logprob
  error along the common prefix (`correctness.logprobs`).
  `correctness.self_consistency` reports its identity rate as a range: min, median and max over every
  pair of `correctness.self_runs` greedy runs (default 3), since one pair of runs can differ from the
  next by many points; builds are compared by the range, not by one pair.

### Constrained output

`api.structured.*` and the forced `api.tools.required` / `api.tools.named` send 150 requests at
16-way concurrency (T=0.7, seeds 0..149). Gates: valid rate >= 0.98; no grammar violation (an
output that ended normally yet does not satisfy its constraint); and, against a reference engine's
recorded rate, not significantly lower (one-sided Fisher exact test, p >= 0.01). Failures are
reported as grammar violations, length truncations (the model ran out of tokens, e.g. a
repetition loop) and other errors.

`api.structured.logprobs.json_schema` and `api.structured.logprobs.regex` ask for 5 and 20 logprobs on
top of the constraint, on completions and chat, whole and streamed: first one request at a time, with
`/health` and an ordinary request after each, then all combinations at once beside unconstrained
requests. Every logprob must be a finite number (a token the constraint forbids may be left out or
given the engine's lowest value, not null), one entry per output token, and a finished text must
satisfy its constraint. These are pass or fail, without a rate.

`api.bounds.fields` sends about 50 requests, one at a time, each with one field at or past its limit
(`stop_token_ids` outside the vocabulary or by the million, a very long `cache_salt`, `stop` or `rid`,
negative, fractional and very large numbers, empty prompts). `api.bounds.images` (models with image
input) sends unreadable images and the largest number of large images in one request
(`[api] bounds_images`, `bounds_image_size` of the profile). Each must be answered or refused with a
4xx; after each, `/health` and 16 ordinary requests must succeed.

### Sampling

`correctness.sampling.self` draws one token per request at T=1 and tests the counts against the
distribution each request reported for itself (the sum of per-request top-20 probabilities; only
tokens inside every request's top-20 get their own bin, the rest share one), so batch-to-batch
numerics do not enter. It also reports, without gating, how often requests finishing in the same
engine step drew the same token against the rate their own distributions predict
(`concurrent_match_excess`).
Concurrent requests must sample independently: an engine that shares one random stream across
data-parallel ranks fails this case (SGLang with DP attention, which broadcasts one seed to every
rank, does). A reference that fails it records no histogram, and `correctness.sampling.reference`
uses the next reference engine that passed. With two reference engines,
`correctness.sampling.reference` gates the KL between the system under test and that reference per
prompt at no more than the KL between the two reference engines (decided 2026-11-21: SGLang
and vLLM differ from each other more than InferGround differs from vLLM); its chi-square is reported
only. With one reference engine it gates the chi-square homogeneity test (Bonferroni across
prompts, `sampling_chi2_pvalue_min`) and reports the KL only (decided 2026-11-22: the
smoothed KL is biased upward by roughly (bins - 1) / 2 * (1/n1 + 1/n2), so a fixed KL threshold
fails engines that sample the same distribution). A reference whose samples are replicated
(e.g. seeds synced across DP ranks) may record its de-duplicated draws with the effective n.
`correctness.sampling.truncation`
judges top-k support per request against that request's own reported ranking.

### Against a reference run

`testkit compare --reference RUN REF` (and `round-summary --reference SUITE=REF`) label each case
against a reference engine's run of the same cases. Verdicts stay absolute: a case the reference
itself fails or never ran is labelled "reference non-compliant; judged by absolute gates" and is
never counted as a regression; only a case that fails where the reference passes is.

### Reference engines with managed lifecycle

`--launch-cmd "<engine command with {port}>"` lets testkit start and stop a reference engine, which
the managed-only cases need (`correctness.spec_decode_equiv` restarts with speculation off).
How speculation goes off is per engine: `[correctness.spec_off.<dialect>]` with `add` (options to
append) and `drop` (option names to remove from the launch command, fnmatch patterns such as
`--speculative-*`; an option's value goes with it). vLLM has no switch, so its entry drops
`--speculative-config`. Without an entry, only the InferGround dialect falls back to
`[correctness].spec_off_args`; a `drop` that matches nothing in the launch command is an ERROR
(speculation would stay on).

`--set correctness.cache_routed_dp=N` pins request j to DP rank j % N in the cache equivalence
cases. `correctness.cache_logprobs_routed_dp=N` (profile or `--set`) pins correctness.cache_equiv.device_logprobs
alone, for a model whose hit-vs-miss readings depend on the rank; it takes precedence there over
`cache_routed_dp`. The rank goes where the engine reads it: SGLang's `routed_dp_rank` body field, vLLM's
`X-data-parallel-rank` header. For diagnostic runs of the raw path (greedy_raw, spec_decode_equiv),
`--set correctness.raw_routed_dp=N` pins prompt j the same way and `--set correctness.raw_limit=N`
keeps the first N prompts (output length unchanged); both are recorded in the cases' `raw_setup`.

`correctness.stop_token` checks that the token that ends a reply (the end of sequence or a
`stop_token_ids` token) is counted in `completion_tokens`, has the last logprob entry and is not in
the text. A profile that promises it sets `[correctness].stop_token_counted = true`: a build that
leaves the token out then fails. For an older build, `--set correctness.stop_token_counted=false`
makes it SKIP (not applicable); the run is recorded as not release evidence. A build that does it by
halves fails either way.

The output rates of `perf.mix` and `stability.soak` count what the server reports. Their replies may
end by themselves, so a build that counts the token that ends a reply reads slightly higher than an
InferGround build before 2026.12.14, which did not. `output_tok_per_s_less_stop_token` takes one
token off each such reply: compare that number, not `output_tok_per_s`, with the older build's
`output_tok_per_s`. (SGLang, vLLM and the DeepInfer front count the token, so the gated comparison
of `perf.mix` is like for like.) `perf.official`, `perf.latency` and `perf.agent` use `ignore_eos`
and are not affected.

### Determinism

Equivalence cases (speculation on / off, cache hit / miss) compare whole outputs on the raw
completion path, as `correctness.greedy_raw` does; the chat path only reports where outputs part
(decided 2026-11-21, following the 2026-11-18 gate scheme).

Systems that are not bitwise deterministic (speculative decoding, batch-dependent
kernels) are first measured against themselves: two runs, same config. Every
equivalence case (cache hit vs miss, speculation on vs off) must reach
agreement >= min(lower bound of the self agreement, profile threshold). A
non-bitwise result is never by itself a pass or a fail.

## result.json

One per suite, in the run's output directory:

```json
{"job_id": "...", "suite": "correctness", "verdict": "PASS|FAIL|ERROR|TEST_BOUND",
 "config": {"model": "...", "hw": "...", "profile_sha": "...", "baseline_sha": "..."},
 "env": {"binary_sha256": "...", "git_sha": "...", "binary_info": {}, "driver": "...", "cuda": "...",
         "weights_sha256": "...", "launch": "managed|external"},
 "guard": {"client_cpu_pct": 0, "client_cpu_max_pct": 0, "system_cpu_pct": 0, "gpu_util_pct": 0, "guard": "ok"},
 "cases": [{"id": "correctness.cache_equiv.host", "verdict": "PASS", "metrics": {}, "gates": [], "artifacts": []}],
 "n_runs": 1, "medians": {}, "artifacts": []}
```

Case ids are fixed (`<suite>.<case>[.<variant>]`) so the same case can be
compared across models, machines and engines. Every result carries the three
guard numbers (client CPU, system CPU, GPU utilization); without them the
suite verdict is ERROR. The guard samples every 2 s; its state is `ok`, `HOST_BOUND`
(a client process near one full core), `TEST_BOUND` (over the suite's time budget) or `STALL` (the
sampler woke 10 s or more late: the host or the client process was not running for that long;
`stall_max_s` gives the longest delay), and HOST_BOUND or STALL also makes the verdict ERROR. Large outputs are stored as artifacts and only their
md5 and line count appear in `result.json`.

When a server testkit launched crashes during a suite, the case it crashed under is FAIL ("server crashed
during this case"), testkit restarts it (`runner.crash_restarts`, 2 per suite by default; 0 ends the suite
at the first crash, the rest of the cases ERROR "not run") and runs the remaining cases. In `perf` and
`robust`, whose numbers depend on the server's uptime and load history, a case that ran on a restarted
server keeps its numbers but is ERROR, marked void (`void_after_restart`). Each crash, and a suite that ran
out of time with its server still up, leaves `crash-<n>/` in the output directory: that generation's
server log, its last /metrics if it still answered, nvidia-smi, the kernel log tail when readable, and each
live server process's stack (eu-stack or gdb; on a host that lets only an ancestor attach, the note says so,
and a Rust engine's panic stack is in its log, since testkit starts servers with `RUST_BACKTRACE=1`).
`result.json` lists them under `server_crashes`, `restarts` and `forensics`; a suite that recovered from a
crash is FAIL, one that did not is ERROR.

With `--dialect sglang` and a server testkit launched, every server generation's log must show that SGLang's
custom allreduce came up ("All Reduce config", or a symmetric workspace that lists custom_all_reduce) and no
"Setup Custom allreduce failed": SGLang otherwise falls back to NCCL and still serves, with other numbers
(for example when a long TMPDIR puts its socket path over the unix limit). A generation that fails this
makes the suite ERROR; `sglang_allreduce` in result.json lists each one. A single-GPU server (tp_size 1) is
exempt.

A server testkit launches never outlives the run. Every process it spawns carries
`TESTKIT_RUN_ID`; at the end of a run, on an error, on Ctrl-C, SIGTERM or SIGHUP, testkit
stops the server's process group and every marked process (TERM, then KILL). If testkit
itself is killed (SIGKILL, a harness timeout), a small helper process (`testkit/reaper.py`) sees
it go and does the same after a 10 s grace, so no stray server keeps its port or GPU memory.

## Self-test

```bash
pip install -e 'testkit[dev]'
pytest -q testkit/tests       # CPU only, some 20 minutes
```

Run it when no other heavy build or test (a parallel compile, for one) shares the machine: many
cases start CPU fake servers and wait on them with wall-clock timeouts, and a starved run can time out.

## Data

`python -m testkit data import` copies each raw set from a local directory
listed in `$TESTKIT_DATA_SOURCES` (matched by sha256) or, with
`--allow-network`, downloads it from the URL in `data/MANIFEST`. Derived sets
(fixed subsets and prompt lists) are rebuilt deterministically and must hash to
the manifest's sha256. Local additions go in `data/MANIFEST.d/*.toml` (same format; an id
may appear once). The cache lives in `$TESTKIT_DATA` (default
`testkit/data/cache`). MMMU is pinned to a dataset revision per subject; its
derived set `mmmu-validation` carries image_1 as base64 of its original bytes,
so building it needs the `[fetch]` extra (pyarrow) and running it does not.
Public baselines keep scores and item ids only.

The official C256 corpora (`official-c256-sharegpt-<model>`, read by `perf.official` and the raw
correctness cases) are token ids, so they are not distributed: each is generated locally from
ShareGPT and the tokenizer of a pinned Hugging Face revision, with the procedure of SGLang
bench_serving's random dataset (input 8192, 512 prompts, seed 42; `testkit/bench/official_corpus.py`),
and checked against the manifest's sha256 like any import. This needs the `[corpus]` extra
(transformers and huggingface_hub; only tokenizer files are downloaded, no model code runs):

```bash
pip install -e 'testkit[corpus]'
python -m testkit data import official-c256-sharegpt-glm53 --allow-network
# prints: official-c256-sharegpt-glm53: ok (<sha256>); the sha256 is the manifest's
```

`--tokenizer DIR` uses a local tokenizer directory instead of fetching the pinned revision. The
DeepSeek-V4 entry's recorded file wraps the same prompts in an object, so the manifest lists the
generated file's sha256 under `generate.sha256` too; either file passes.
