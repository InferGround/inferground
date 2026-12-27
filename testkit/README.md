# InferGround testkit

<!-- non-english:begin -->
**English** | [简体中文](README.zh-CN.md)
<!-- non-english:end -->

testkit tests an LLM inference server from the outside, over its OpenAI and Anthropic HTTP APIs. It
answers three questions about the server: is its output **correct**, does it stay **stable**, and how
**fast** is it.

- [Purpose](#purpose)
- [How a test runs](#how-a-test-runs)
- [Usage](#usage)
- [How results are judged](#how-results-are-judged)
- [Reference](REFERENCE.md): every suite, gate, profile key and data set in detail

## Purpose

testkit has two purposes.

**1. Qualify InferGround: every model, on every hardware it supports.** InferGround is built for one
model on one hardware target at a time, so testkit qualifies it the same way. Each model x hardware
pair is tested on its own, with its own expectations and reference data, and a release ships only with
the pairs that pass. A pass on one pair says nothing about another.

**2. Test any other inference engine.** The suites only use the public HTTP APIs, so the same cases,
the same load and the same statistics run against SGLang, vLLM or any other compatible server. That
gives a check of an engine on its own, and a like-for-like comparison between engines.

Both purposes ask the same three questions:

| Question | What would go wrong | Suites that look for it |
|---|---|---|
| **Correct** | Wrong or malformed answers; quality lost to quantization, caching or speculative decoding; API replies a client cannot parse | `smoke`, `api`, `correctness`, `accuracy`, `cache`, `video` |
| **Stable** | Crashes, hangs, leaks, requests lost under overload, faults that only show after hours | `stability`, `robust`, `video` |
| **Fast** | A release slower than the last one, or slower than another engine on the same machine | `perf` |

`video` is for models that generate video; the other suites are for language models.

Three design rules make one tool serve both purposes:

- **Black box.** testkit looks at HTTP replies, `/metrics`, the server log and the processes; it never
  links against an engine.
- **Nothing model- or hardware-specific in the code.** Those facts live in two TOML profiles, one for
  the model and one for the hardware. A new model or machine is a new profile, not new test code.
- **Every reference number has provenance.** A baseline records the engine, version, launch recipe,
  weights and date it was measured with, so a comparison can be checked and repeated.

## How a test runs

A test of one model on one hardware target goes through six steps. Steps 1 and 2 are done once per
model x hardware pair; steps 3 to 6 for every build tested.

```text
 1 describe          2 record            3 check          4 run             5 judge            6 conclude
 model profile  -->  baselines from -->  preflight   -->  suites, one  -->  each case     -->  round-summary
 hardware profile    a reference         (CPU only)       run each          against gates      (release verdict)
                     engine                               + guard           --> result.json    or compare
```

1. **Describe the target.** The [model profile](profiles/models/) states what the model and server
   promise: context length, tool and reasoning formats, features, pass thresholds. The
   [hardware profile](profiles/hw/) states the machine: GPUs, memory, cache sizes, time budgets.
2. **Record the reference.** The same cases run on a trusted engine with the same weights
   (`testkit baseline`), and the outputs, scores and rates are stored under
   [`baselines/<model>/<hardware>/`](baselines/). The baselines for the released language models are
   already here.
3. **Check before using a GPU.** `testkit preflight` verifies on the CPU, in seconds, that the data,
   the baselines, the weights and the right binary are in place.
4. **Run the suites.** testkit starts the server, or connects to a running one, waits until it is
   ready, sends the load and shuts the server down. Meanwhile a guard records client CPU, system CPU
   and GPU load, to prove that the machine and not the client was measured.
5. **Judge each case.** Every case compares its measurements with a threshold (a *gate*) and the suite
   writes `result.json`.
6. **Conclude.** For a release, `testkit round-summary` joins all suites into one verdict. For a
   comparison, `testkit compare` lists two runs case by case.

### The suites, in running order

Cheap suites come first, so a broken build is found in minutes rather than hours. The last column is
the wall-clock budget on 8x B200, an upper limit. (The one of `stability` leaves room for a longer soak.)

| Order | Suite | What it does | Budget |
|---|---|---|---|
| 1 | `smoke` | Starts the server, checks health, one chat, one streamed chat, shuts down cleanly | 15 min |
| 2 | `api` | Every field, error code and streaming rule of the OpenAI and Anthropic APIs; tool calls; structured output; reasoning; official SDKs | 45 min |
| 3 | `correctness` | Same prompts as the reference: greedy text, log probabilities and sampling distribution; speculative decoding on vs off; cache hit vs miss | 90 min |
| 4 | `accuracy` | GSM8K, MMLU-Pro, GPQA-Diamond, LongBench-v2; MMMU for vision models | 4 h |
| 5 | `cache` | Prefix reuse across requests, eviction under pressure, recovery from disk after a restart | 2 h |
| 6 | `perf` | Official throughput (256 concurrent, 8K in / 1K out), latency at 1 / 16 / 64, mixed load, agent load | 4 h |
| 7 | `stability` | 2-hour mixed-load soak, ramp to twice capacity, disconnect storm, fuzzing, maximum context, drain and worker kill | 13 h |
| 8 | `robust` | Requests cancelled at every stage under overload, memory pressure, six hours of agent load with injected cancellations | see below |
| - | `video` | Video models: byte-identical output, API, cancellation, restart, soak | 8 h |

`robust` is several runs: about 30 minutes for each lifecycle run, and six hours plus the warm-up of the
load (minutes to hours, depending on the model) for the soak. Its budget grows with the soak length asked for.

## Usage

### Install and try it without a GPU

Python 3.10 or later.

```bash
pip install -e 'testkit[fetch,corpus]'     # from the repository root
testkit data import --allow-network        # once: download the test data

# dry run against a fake CPU server; ends with "suite smoke verdict PASS"
testkit run --model fake --hw cpu --suite smoke --launch fake --out /tmp/testkit-demo
```

Use the `testkit` command. `python -m testkit` works too, but not from the repository root, where
Python finds the `testkit/` directory before the installed package.

### Purpose 1: qualify an InferGround build

The example is GLM-5.3 on 8x B200; for another pair change `--model` and `--hw` (the names are the files
in `profiles/models/` and `profiles/hw/`).

```bash
BIN=./target/release/inferground
WEIGHTS=/path/to/GLM-5.3
ROUND=runs/glm53-round1              # one directory per build under test
AGENTX=/path/to/agentx               # the agent load's harness, installed once by:
bash testkit/jobs/agentx-setup.sh "$AGENTX"

tk() { testkit run --model glm53 --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" "$@"; }
AGENT=(--set perf.agent_home="$AGENTX" --set perf.agent_tokenizer="$WEIGHTS")

# check everything first, on the CPU
testkit preflight --model glm53 --hw b200x8 --launch "$BIN" --model-path "$WEIGHTS" \
    --suite smoke,api,correctness,accuracy,cache,perf

# correctness
tk --suite smoke,api   --out $ROUND/smoke-api
tk --suite correctness --out $ROUND/correctness
tk --suite accuracy    --out $ROUND/accuracy
tk --suite cache       --out $ROUND/cache

# performance
tk --suite perf --only perf.official --only perf.latency --only perf.cache_hit --out $ROUND/perf
tk --suite perf --only perf.mix           --out $ROUND/perf-mix
tk --suite perf --only perf.agent "${AGENT[@]}" --out $ROUND/perf-agent

# stability
tk --suite stability                                               --out $ROUND/stability
tk --suite robust --only robust.lifecycle                          --out $ROUND/lifecycle
tk --suite robust --only robust.lifecycle --set robust.launch=agent --out $ROUND/lifecycle-agent
tk --suite robust --only robust.soak "${AGENT[@]}"            --out $ROUND/soak
# only for a model whose profile has [lifecycle.pressure]:
#   tk --suite robust --only robust.pressure --set robust.launch=pressure --out $ROUND/pressure

# the verdict on the build
testkit round-summary $ROUND
```

Each command starts its own server with the configuration its cases need, so keep `perf`, `stability` and
`robust` apart from the other suites as above; testkit refuses a mix that would measure the wrong
configuration.

After a small change you need not run everything: pick suites or single cases
(`--suite api --only api.tools`). `testkit round-summary --partial` then lists what ran and what is missing
without giving a release verdict.

### Purpose 2: test another engine

**A running server.** Start the engine yourself and give testkit its address:

```bash
testkit run --model glm53 --hw b200x8 --base-url http://127.0.0.1:30000 --dialect vllm \
    --suite smoke,api,correctness,accuracy --out runs/vllm
```

`--dialect` (`sglang`, `vllm`, `deepinfer` or `inferground`) says how the engine takes options outside the
OpenAI API; for another engine choose the closest one.

**A server testkit manages.** Cases that restart or stop the server need this. testkit fills in `{port}`:

```bash
testkit run --model glm53 --hw b200x8 --dialect sglang --suite smoke,stability --out runs/sglang \
    --launch-cmd "python -m sglang.launch_server --model-path /path/to/GLM-5.3 --port {port}"
```

**Compare its speed with InferGround.** `testkit baseline` measures without applying InferGround's own
regression gate, so use it for the performance of the other engine:

```bash
testkit baseline --engine vllm --engine-version 0.33.0 --engine-config "<the full launch command>" \
    --model glm53 --hw b200x8 --base-url http://127.0.0.1:30000 --dialect vllm \
    --suite perf --only perf.official --out runs/vllm-perf
testkit compare runs/glm53-round1/perf runs/vllm-perf
```

To make the engine a reference for later InferGround runs, review and store what was recorded:
`testkit baseline-merge runs/vllm-perf/baselines` lists the changes and `--apply` writes them.

What to know when testing another engine:

- Cases for features the engine lacks, or for InferGround's own endpoints (for example
  `/health_generate`), fail or are skipped. That is an API difference, not necessarily a defect; read
  the reason of each case.
- The `robust` suite and path coverage read InferGround's metrics and log. They qualify InferGround
  only; for other engines use `stability`.
- Do not judge an engine against a reference recorded from that same engine.

### Add a model or a hardware target

1. Add `profiles/models/<model>.toml` or `profiles/hw/<hw>.toml`, copying the closest existing one
   ([the sections](REFERENCE.md#profiles)).
2. Set `weights_sha256` from `testkit weights-id /path/to/weights`.
   A run judges only against references recorded on the weights it serves (the id of `--model-path`):
   other weights of the same model, such as a later checkpoint, get their own references and never
   replace the existing ones. List other ids of the same weights in `weights_aliases`.
3. Record the baselines of at least one reference engine with `testkit baseline`, and for `perf.official`
   one of InferGround itself.
4. Run `testkit preflight` until it passes, then a full round as above.

### Command summary

| Command | Use |
|---|---|
| `testkit run` | Run suites against a server |
| `testkit preflight` | Check data, baselines, weights and binary before using a GPU |
| `testkit baseline` / `baseline-merge` | Record a reference / review it and store it in the tree |
| `testkit round-summary` | Join the results of one build into one verdict |
| `testkit path-coverage` | Check that the tests reached every required code path |
| `testkit compare` | Compare two runs case by case |
| `testkit data` | List, verify or download the test data |
| `testkit weights-id` | Identify a weights directory |

| Option of `run` | Meaning |
|---|---|
| `--model`, `--hw` | Profiles to use |
| `--suite`, `--only` | Suites, and optionally single cases or groups of cases |
| `--launch` / `--launch-cmd` / `--base-url` | InferGround binary / any launch command / running server |
| `--model-path`, `--serve-args` | Weights, and extra arguments of `inferground serve` |
| `--set KEY=VALUE` | Change one setting for this run, e.g. `stability.soak_hours=4` |
| `--quick` | Small samples, to try a command; never a verdict |

## How results are judged

### Four levels

| Level | Passes when | Where to look |
|---|---|---|
| **Gate** | One measurement is within its threshold | `cases[].gates` in `result.json` |
| **Case** | All its gates hold | `cases[]` in `result.json` |
| **Suite** | All its cases pass, or are skipped with a reason, and the guard is `ok` | `verdict` in `result.json` |
| **Round** | All suites ran and passed, and every required code path was reached | `round.json` |

| Verdict | Meaning | What to do |
|---|---|---|
| `PASS` | Everything judged is within its gates | - |
| `FAIL` | The server missed a gate | A defect: read the case's `reason` and `gates` |
| `ERROR` | The test could not be judged: missing data or baseline, a crash, or a client or host that was itself the bottleneck | Find the cause and rerun; never count it as a pass |
| `TEST_BOUND` | Out of time budget | Rerun with more time |
| `SKIP` (case) | The profile does not claim the feature, or the case cannot run in this setup | Check that the reason is expected |

`testkit run` exits with 0 only when every suite passed, so a script can rely on it.

### Correctness

Absolute checks where there is one right answer, statistics where there is not.

| Checked | Passes when |
|---|---|
| API behaviour | Every protocol rule holds, one by one |
| Structured output and forced tool calls | At least 98 % valid, no output that breaks its grammar, and not significantly below the reference (Fisher, p >= 0.01) |
| Greedy text, whole outputs | At least 96 % agree with the reference and 90 % between two runs of the same build; a profile may set its own values ([why](#where-the-thresholds-come-from)) |
| Log probabilities | Mean absolute error against the reference <= 0.05, top-1 token equal >= 98 % |
| Sampling | Tokens follow the model's distribution (chi-square, p >= 0.001) |
| Speculative decoding, cache tiers | On or off, hit or miss, the output agrees as well as the same build does with itself |
| Accuracy | Score within 2 combined standard errors of the reference |
| Cache | Hit ratio >= 80 %, no errors |

Most engines on GPUs do not produce the same bits twice, so a difference is never a failure by itself:
the build is first measured against itself, and that spread is the yardstick.

### Stability

| Checked | Passes when |
|---|---|
| Mixed-load soak (`stability`, 2 h) | No crash, no unexpected error; memory, GPU memory and open files do not grow (<= 64 MiB/h, 16 MiB/h, 10/h) |
| Overload, disconnects, fuzzing, maximum context | The server stays healthy; errors appear only where expected |
| Drain and kill | The server stops within 60 s; a dead worker is detected |
| Cancellation at every stage (`robust`) | Always healthy, no restart, other requests' output unchanged, all gauges back to zero |
| Agent soak, the longest test (`robust`, 6 h, 2 % of requests cancelled) | At most 0.1 % of the requests fail; the last hour reaches at least 95 % of the first hour's throughput; no leak |
| Path coverage | Every code path the profile lists was actually reached during the round |

Path coverage guards against the quiet failure of a test suite: passing because the risky code never ran.

### Performance

| Checked | Compared with | Passes when |
|---|---|---|
| `perf.official` | InferGround's own baseline | At most 2 % slower; other engines are reported, not judged |
| `perf.mix`: sampled, structured, disconnecting and long-input requests together | Every competitor with a baseline | Not significantly slower in any phase, in throughput or time to first token (one-sided Welch test, p >= 0.001 after Bonferroni correction) |
| `perf.agent`: replayed coding-agent sessions | Every competitor with a baseline | The same test, and at most 10 % failed requests |
| `perf.latency`, `perf.cache_hit` | - | Reported, not judged |

A speed comparison is fair only when both sides use the same machine, weights, parallel layout and load,
each engine with the best settings known for it. testkit checks what it can: `perf.mix` runs with the prefix cache
off on both sides and `perf.agent` with it on. Two starts of the same build differ by about 1 to 1.5 %;
read a smaller gap as noise.

### Where the thresholds come from

The numbers above are the general ones (`GENERIC_GATES` in [`testkit/core.py`](testkit/core.py)). A model
profile can set its own under `[gates]`, with the evidence beside it. Greedy agreement is the main case:
on some models two established engines, or two runs of one engine, agree far less than 96 % of the time,
so the threshold follows what the reference engines themselves reach. `result.json` records the
threshold each gate used.

### Reading a result

```bash
python3 - runs/glm53-round1/correctness/result.json <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(r["suite"], r["verdict"], r["counts"], "guard:", r["guard"]["guard"])
for c in r["cases"]:
    if c["verdict"] != "PASS":
        print(c["verdict"], c["id"], c.get("reason", ""))
EOF
```

**Purpose 1 is met** for a model on a hardware target when `round-summary` says `PASS` for the release build
with no setting of a release promise overridden. **Purpose 2** gives no single verdict: report each suite's
result, the cases that failed and why, and the measured speeds with both launch recipes.

A pass means that nothing in the suites found a problem. It cannot prove that none exists; when a
defect escapes, add the case that would have caught it.

## More

- [REFERENCE.md](REFERENCE.md): suites, gates, profiles, `result.json`, the data sets
- [docs/en/performance.md](../docs/en/performance.md): how the published performance numbers are measured
- Self-test of testkit: `pip install -e 'testkit[dev]' && pytest -q testkit/tests` (CPU only, about 20 minutes)

## Licenses

`testkit/evals/simple_evals.py` and the load generator's measurement follow
SGLang (Apache-2.0, ported from commit `20a491d1d311553bbab3f22e19bbafb86ef3c0cc`),
which in turn adapts openai/simple-evals (MIT). `testkit/evals/mmmu.py` ports
SGLang's `benchmark/mmmu` (Apache-2.0, the same commit), itself adapted from the
MMMU eval. Eval data sets keep their own
licenses (see `data/MANIFEST`) and are not redistributed.
