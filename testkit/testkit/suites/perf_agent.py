"""perf.agent: agent (coding-agent trace replay) load against a same-machine competitor, in the
InferenceX AgentX convention so the numbers line up with its public dashboard.

The load is AgentX's own: the pinned harness (PyPI agentx-harness, its `agentx` scenario) replays
the AgentX corpus (Claude Code sessions as 64-token hash blocks with their recorded timing and
sub-agent fan-out; data/MANIFEST id agentx-cc-traces-weka-062126). Every request is a streamed
/v1/chat/completions with the session's whole history (prefixes reused turn after turn), its
recorded output length as max_completion_tokens and ignore_eos; tool execution time between turns
is replayed as recorded (idle gaps capped by the harness at 300 s per session, 10 s system wide).
Concurrency is the number of sessions in flight; a finished session is replaced by the next one.
testkit only starts the harness, reads its per-request export and gates.

Points (profile perf.agent_points, {name = concurrency}, typically an interactive and a throughput
point): each runs perf.agent_duration_s (900, the shortest AgentX allows without its unsafe
override) after the harness warm-up, on a freshly started server (AgentX measures one concurrency
per server: a previous point's cache would carry over). A server testkit launched is restarted
between points; against an external server pass --set perf.agent_point=NAME, one point per launch.

Prefix cache: on, on both sides (unlike perf.mix, which runs both sides with it off). Reuse is
what an agent load is: the corpus' prefixes are 98 % reusable (median prompt 142K tokens), so with
the cache off every turn re-prefills its whole history and the case would measure long prefill, a
number no deployment and no AgentX dashboard shows. perf.mix keeps it off because its requests
share nothing and there the cache only adds implementation noise. The host tier gets the same byte
budget on both sides (perf.agent_host_tier_bytes, default 0, recorded with every entry and matched
like the concurrency) so the comparison is between engines, not memory quotas; the disk tier is off.

Measured per point (profiling-phase requests only, warm-up excluded as by the harness):
- total_tok_per_s: (prompt + output tokens) per second, AgentX's throughput;
- output_tok_per_s;
- ttft_p50_s, ttft_p90_s;
- intvty_p50: 1 / inter-token latency p50 (AgentX's interactivity, tokens/s per user).
The window is split into perf.agent_batches (12) batches by request end (start, for TTFT); each
gives one value per metric. Gate as perf.mix: per point, metric and competitor a one-sided Welch
test on the batches (H0 "not behind the competitor"), Bonferroni across every comparison made,
corrected p >= gates.agent_pvalue_min (0.001). Also gated: failed requests <= 10 % (AgentX's
threshold) of the profiling records.

A point is invalid (InfraError, not a verdict) when the client may be the bottleneck: the
harness's dispatch lag (credit issued -> request sent) p99 above perf.agent_client_lag_p99_max_s
(1.0 s). The harness process tree's CPU use is sampled and reported (mean / max cores, and its
busiest process' share of one core).

Reported with the verdict: the prefix-cache hit rate from the requests' usage
(prompt_tokens_details.cached_tokens) on both sides, the corpus' theoretical hit rate, and the
speculative acceptance length (1 + accepted draft tokens / verifications) from each server's
Prometheus counters. SGLang: spec_verify_calls, generation_tokens, num_requests (AgentX's reading);
InferGround: spec_verifications / spec_accepted_draft_tokens. AgentX runs speculation with a
simulated acceptance at a golden AL; perf.agent verifies for real on both sides and lists both
measured ALs next to the golden one (perf.agent_golden_al): "convention gap" when the two sides
differ by more than 10 %, and "off golden" when ours is more than 0.5 from the golden AL (synthetic
text with ignore_eos can repeat itself and inflate acceptance).

Point forms: `name = C`, or a table `{concurrency = C, side = "both" | "ours" | "reference",
compare_with = POINT, report_only = REASON, config = {...}, reference_host_tier = BYTES}`. side: which runs record it (a
reference-only point such as the competitor's own deployment variant, an ours-only point such as a
routing A/B); compare_with: the competitor point an ours-only point is compared against;
report_only: its comparisons are made and reported, never gated; config: merged into the server
config testkit launches for that point (profile [perf.agent_launch] config and env apply to every
point), so such a point needs its own launch (--set perf.agent_point=NAME); reference_host_tier: the
host tier the competitor ran this point with when it differs from ours on purpose (its own deployment,
e.g. HiCache at a concurrency where the device cannot hold the sessions): the reference is looked up
with that budget instead of ours, and both budgets are reported with the comparison.

Acceptance length also comes from the server log of a launch testkit manages: verify lines of the
step log (`... verify rows=R ... emitted=E drafted=D emitted_hist=...`, switched on by the profile's
[perf.agent_launch] env) give sum(E) / sum(R) over the harness run, warm-up included. The same lines'
`waiting=` field (requests queued on a rank) and the start-up KV arena line are recorded, for long
requests queued on KV space. An SGLang server's own 'Decode batch ... accept len' lines give its
acceptance length too (worker_log: mean over lines and weighted by #running-req), next to its counters.

Reported with every point, never gated: memory.used of every GPU every 200 ms over the point
(nvidia-smi; vram), and per-request normalised numbers (per_request: mean input / output / cached
tokens, sessions, requests per session, think time, session ids). The harness runs with a fixed
--random-seed (perf.agent_random_seed) so both sides start the same sessions in the same order.

Known gaps (perf.agent_known_gaps, {"point@engine" | "point.metric@engine" | "all@engine": reason}):
made and reported, left out of the gate, as perf.mix's.
"""

from __future__ import annotations

import json
import math
import random
import os
import re
import shlex
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

from testkit.core import GENERIC_GATES, InfraError, Skip, case, check, nvidia_smi
from testkit.suites.perf_mix import _opt, _r, one_sided_p, prefix_cache_state, router_worker_urls

METHOD = "agentx-batch-means-2026-12-07"
HARNESS = "agentx-harness==1.0.14"
CORPUS = "agentx-cc-traces-weka-062126"
CORPUS_LOADER = "semianalysis_cc_traces_weka_062126"
CORPUS_REPO = "semianalysisai/cc-traces-weka-062126"
REFERENCE_ENGINES = ("sglang", "vllm", "deepinfer")
METRICS = ("total_tok_per_s", "output_tok_per_s", "ttft_p50_s", "ttft_p90_s", "intvty_p50")
HIGHER_BETTER = {"total_tok_per_s", "output_tok_per_s", "intvty_p50"}
FAILED_MAX = 0.10            # AgentX's failed-request threshold
# Session stickiness (both sides alike): a session's next turn that starts within FOLLOWUP_GAP_S of its
# previous turn's end should find at least half of that turn's prompt cached. A miss means the turn went to
# another DP rank (a router whose rank choice the server ignores falls back to round-robin) or its prefix was
# evicted within seconds; either way the run does not show the configuration's long-dialogue behaviour. With
# at least FOLLOWUP_MIN_N such turns, a hit share below perf.agent_followup_hit_min makes the point invalid
# (no baseline, no comparison); a reference recorded with a share below it is not compared against.
FOLLOWUP_GAP_S = 5.0
FOLLOWUP_MIN_N = 50
FOLLOWUP_HIT_MIN = 0.90
AL_SIDES_GAP = 0.10          # measured ALs of the two sides further apart than this: convention gap
AL_GOLDEN_GAP = 0.5          # ours further than this from the golden AL: off golden


# ---------------------------------------------------------------------------- harness


def harness_home(ctx) -> Path:
    """The harness install: <home>/venv-1.0.14 (bin/agentx) and <home>/hf-home (the corpus cache)."""
    raw = ctx.options.get("perf.agent_home") or os.environ.get("TESTKIT_AGENTX_HOME")
    if not raw:
        raise InfraError("perf.agent needs the AgentX harness: TESTKIT_AGENTX_HOME or --set perf.agent_home=DIR "
                         "(built by jobs/agentx-setup.sh)")
    home = Path(raw)
    if not (home / "venv-1.0.14" / "bin" / "agentx").is_file():
        raise InfraError(f"{home}: no venv-1.0.14/bin/agentx (build it with jobs/agentx-setup.sh)")
    return home


def corpus_file(ctx, home: Path) -> Path:
    """The corpus in the harness' Hugging Face cache, checked against data/MANIFEST's sha256."""
    snaps = sorted((home / "hf-home" / "hub" / f"datasets--{CORPUS_REPO.replace('/', '--')}" / "snapshots")
                   .glob("*/traces.jsonl"))
    if len(snaps) != 1:
        raise InfraError(f"{home}/hf-home: expected one cached snapshot of {CORPUS_REPO}, found {len(snaps)}")
    entry = ctx.data.entry(CORPUS) if ctx.data is not None else None
    if entry is None:
        raise InfraError(f"data/MANIFEST has no {CORPUS}")
    from testkit.data import sha256_file

    stamp = snaps[0].resolve().with_name(".traces.jsonl.sha256ok")
    st = snaps[0].stat()
    key = f"{entry['sha256']} {st.st_size} {int(st.st_mtime)}"
    if not (stamp.is_file() and stamp.read_text() == key):
        got = sha256_file(snaps[0])
        if got != entry["sha256"]:
            raise InfraError(f"{snaps[0]}: sha256 {got} != data/MANIFEST {entry['sha256']}")
        try:
            stamp.write_text(key)
        except OSError:
            pass
    return snaps[0]


ABORTED = "Run aborted ("


RACE = "has no attribute '_conversation_cache'"


def harness_start_race(log: Path) -> bool:
    """The harness aborted its warm-up on its own start-up race: a worker took a credit before the
    dataset reached it (AttributeError on _conversation_cache), at the start of the warm-up: at most a few
    warm-up requests reached the server, nothing was measured."""
    try:
        text = log.read_text(errors="replace")
    except OSError:
        return False
    return RACE in text and ABORTED in text


def wait_harness(proc, log: Path, timeout: float, grace: float = 120.0, every: float = 5.0):
    """The harness's exit code; None if it outlived `timeout`. The harness can stay up after it has
    aborted its run (a failed warm-up request: "Run aborted (warmup_failure)", seen with its services
    left waiting); `grace` seconds after that line it is stopped and the code is -9."""
    t0 = time.monotonic()
    aborted_at = None
    while True:
        try:
            return proc.wait(timeout=every)
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if aborted_at is None:
            try:
                if ABORTED in log.read_text(errors="replace"):
                    aborted_at = now
            except OSError:
                pass
        if now - t0 > timeout or (aborted_at is not None and now - aborted_at > grace):
            proc.kill()
            proc.wait()
            return -9 if aborted_at is not None else None


SEED = 20261209


# The load harness puts its IPC sockets at <TMPDIR>/tmpXXXXXXXX/aiperf/<name>.ipc (a mkdtemp directory,
# then the endpoint file); the longest endpoint name of the pinned harness is the one below. A Unix
# socket path over 107 characters fails the harness's start, so its TMPDIR may be at most 53 long.
HARNESS_SOCKET_PATH_MAX = 107
HARNESS_SOCKET_SUFFIX = "/tmpXXXXXXXX" + "/aiperf/" + "dataset_manager_proxy_frontend.ipc"
HARNESS_TMPDIR_MAX = HARNESS_SOCKET_PATH_MAX - len(HARNESS_SOCKET_SUFFIX)


def harness_tmpdir(ctx) -> str:
    """A temporary directory short enough for the harness's sockets: TMPDIR, else the case's artifact
    directory, else a new directory under /tmp."""
    import tempfile

    for base in (os.environ.get("TMPDIR"), str(ctx.art_dir)):
        if base and len(base) <= HARNESS_TMPDIR_MAX:
            return base
    return tempfile.mkdtemp(prefix="tk-agent-", dir="/tmp")


def harness_argv(ctx, home: Path, conc: int, duration: float, art: Path) -> list[str]:
    tok = ctx.options.get("perf.agent_tokenizer") or os.environ.get("TESTKIT_AGENT_TOKENIZER")
    if not tok:
        raise InfraError("perf.agent needs the model's tokenizer directory: --set perf.agent_tokenizer=DIR")
    argv = [str(home / "venv-1.0.14" / "bin" / "agentx"), "profile", "--url", ctx.client.base_url,
            "--model", ctx.served_name, "--tokenizer", str(tok), "--tokenizer-trust-remote-code",
            "--concurrency", str(conc), "--benchmark-duration", str(int(duration)),
            "--public-dataset", CORPUS_LOADER, "--output-artifact-dir", str(art)]
    if duration < 900:
        argv.append("--unsafe-override")   # below AgentX's minimum: rehearsals only (never a reference)
    # a fixed seed, so both sides start the same sessions in the same order (which of them a 900 s
    # window reaches still depends on the server's speed: per_request reports the overlap's inputs)
    # (not AgentX's default 42: the dashboard's session draw differs; kept for continuity with earlier runs)
    argv += ["--random-seed", str(int(_opt(ctx, "perf.agent_random_seed", SEED)))]
    max_ctx = _opt(ctx, "perf.agent_max_context", None)
    if max_ctx:
        argv += ["--max-context-length", str(int(max_ctx))]
    kwargs = _opt(ctx, "perf.agent_chat_template_kwargs", None)
    if kwargs:
        argv += ["--extra-inputs", json.dumps({"chat_template_kwargs": dict(kwargs)}, sort_keys=True)]
    grace = _opt(ctx, "perf.agent_warmup_grace_s", None)
    if grace:
        argv += ["--warmup-grace-period", str(int(grace))]
    if ctx.client.api_key:
        argv += ["--api-key", ctx.client.api_key]
    return argv


class CpuSampler:
    """CPU use of a process tree, sampled from /proc every `every` seconds."""

    def __init__(self, pid: int, every: float = 2.0):
        self.pid, self.every = pid, every
        self.samples: list[tuple[float, float, float]] = []   # (t, cores used, busiest process' cores)
        self._stop = threading.Event()
        self._tick = os.sysconf("SC_CLK_TCK")
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _tree(self) -> list[int]:
        kids: dict[int, list[int]] = {}
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
                kids.setdefault(ppid, []).append(int(d.name))
        out, todo = [], [self.pid]
        while todo:
            p = todo.pop()
            out.append(p)
            todo += kids.get(p, [])
        return out

    def _cpu(self) -> dict[int, float]:
        out = {}
        for p in self._tree():
            try:
                f = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
                out[p] = (int(f[11]) + int(f[12])) / self._tick
            except (OSError, IndexError, ValueError):
                pass
        return out

    def _run(self):
        prev, t_prev = self._cpu(), time.monotonic()
        while not self._stop.wait(self.every):
            cur, t = self._cpu(), time.monotonic()
            dt = t - t_prev
            per = [cur[p] - prev.get(p, cur[p]) for p in cur]
            if dt > 0:
                self.samples.append((t, sum(per) / dt, max(per, default=0.0) / dt))
            prev, t_prev = cur, t

    def start(self):
        self.thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self.thread.join(timeout=10)
        cores = [s[1] for s in self.samples]
        busiest = [s[2] for s in self.samples]
        return {"samples": len(cores), "cores_mean": _r(statistics.mean(cores), 2) if cores else None,
                "cores_max": _r(max(cores), 2) if cores else None,
                "busiest_process_cores_max": _r(max(busiest), 3) if busiest else None,
                "affinity": sorted(os.sched_getaffinity(0))}


# ---------------------------------------------------------------------------- metrics


def _q(vals: list[float], q: float):
    if not vals:
        return None
    vals = sorted(vals)
    pos = q * (len(vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def _val(rec: dict, key: str):
    v = (rec.get("metrics") or {}).get(key)
    return v.get("value") if isinstance(v, dict) else v


def read_records(path: Path) -> list[dict]:
    """Profiling-phase records of the harness' per-request export (warm-up dropped)."""
    out = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if (r.get("metadata") or {}).get("benchmark_phase") == "profiling":
                out.append(r)
    return out


def failed(rec: dict) -> bool:
    return bool(rec.get("error")) or bool((rec.get("metadata") or {}).get("was_cancelled"))


def per_request(ok: list[dict]) -> dict:
    """Per-request normalised numbers (report only), for comparing two sides that reached different
    sessions: mean input / output / cached tokens per request, sessions and requests per session, the
    mean think time (a session's gap from one request's end to its next request's start), and the
    sorted session ids (the two sides' overlap is computed from them)."""
    by: dict[str, list[tuple[int, int]]] = {}
    for r in ok:
        md = r["metadata"]
        by.setdefault(md.get("conversation_id") or "", []).append((md["request_start_ns"], md["request_end_ns"]))
    gaps = []
    for spans in by.values():
        spans.sort()
        gaps += [max(0, (b[0] - a[1]) / 1e9) for a, b in zip(spans, spans[1:])]
    n = len(ok) or 1
    return {"mean_isl": _r(sum(_val(r, "input_sequence_length") or 0 for r in ok) / n, 1),
            "mean_osl": _r(sum(_val(r, "output_sequence_length") or 0 for r in ok) / n, 1),
            "mean_cached": _r(sum(_val(r, "usage_prompt_cache_read_tokens") or 0 for r in ok) / n, 1),
            "sessions": len(by), "requests_per_session": _r(len(ok) / max(1, len(by)), 2),
            "think_s": {"mean": _r(statistics.fmean(gaps), 3) if gaps else None, "p50": _r(_q(gaps, 0.5), 3),
                        "n": len(gaps)},
            "session_ids": sorted(by)}


def summarise(records: list[dict], batches: int) -> dict:
    """Window totals, batch series and the request accounting of one point."""
    ok = [r for r in records if not failed(r) and (r["metadata"].get("request_end_ns"))]
    bad = [r for r in records if failed(r)]
    if not ok:
        return {"requests": len(records), "failed": len(bad), "batches": {m: [] for m in METRICS}}
    t0 = min(r["metadata"]["request_start_ns"] for r in ok)
    t1 = max(r["metadata"]["request_end_ns"] for r in ok)
    span = (t1 - t0) / 1e9
    width = span / batches
    agg = [{"in": 0, "out": 0, "ttft": [], "itl": []} for _ in range(batches)]

    def slot(ns: int) -> int:
        return min(batches - 1, max(0, int((ns - t0) / 1e9 / width))) if width > 0 else 0

    n_in = n_out = 0
    ttft_all, itl_all, cached, prompt = [], [], 0, 0
    for r in ok:
        i_n, o_n = _val(r, "input_sequence_length") or 0, _val(r, "output_sequence_length") or 0
        n_in += i_n
        n_out += o_n
        e = agg[slot(r["metadata"]["request_end_ns"])]
        e["in"] += i_n
        e["out"] += o_n
        ttft = _val(r, "time_to_first_token")
        if ttft is not None:
            agg[slot(r["metadata"]["request_start_ns"])]["ttft"].append(ttft / 1000.0)
            ttft_all.append(ttft / 1000.0)
        itl = _val(r, "inter_token_latency")
        if itl:
            e["itl"].append(itl / 1000.0)
            itl_all.append(itl / 1000.0)
        cached += _val(r, "usage_prompt_cache_read_tokens") or 0
        prompt += _val(r, "usage_prompt_tokens") or 0
    series = {
        "total_tok_per_s": [round((e["in"] + e["out"]) / width, 3) for e in agg],
        "output_tok_per_s": [round(e["out"] / width, 3) for e in agg],
        "ttft_p50_s": [_r(_q(e["ttft"], 0.5), 5) for e in agg],
        "ttft_p90_s": [_r(_q(e["ttft"], 0.9), 5) for e in agg],
        "intvty_p50": [_r(1 / x, 3) if (x := _q(e["itl"], 0.5)) else None for e in agg],
    }
    itl50 = _q(itl_all, 0.5)
    lag = sorted((r["metadata"]["request_start_ns"] - r["metadata"]["credit_issued_ns"]) / 1e9
                 for r in records if r["metadata"].get("credit_issued_ns") and r["metadata"].get("request_start_ns"))
    return {"requests": len(records), "ok": len(ok), "failed": len(bad),
            "failed_share": round(len(bad) / len(records), 4) if records else None, "span_s": round(span, 1),
            "total_tok_per_s": round((n_in + n_out) / span, 1), "output_tok_per_s": round(n_out / span, 1),
            "ttft_p50_s": _r(_q(ttft_all, 0.5), 4), "ttft_p90_s": _r(_q(ttft_all, 0.9), 4),
            "intvty_p50": _r(1 / itl50, 2) if itl50 else None,
            "isl": {"p50": _q([_val(r, "input_sequence_length") or 0 for r in ok], 0.5),
                    "p90": _q([_val(r, "input_sequence_length") or 0 for r in ok], 0.9)},
            "osl_p50": _q([_val(r, "output_sequence_length") or 0 for r in ok], 0.5),
            "cache_hit_usage": round(cached / prompt, 4) if prompt else None,
            "cache_hit_by_session": session_hits(ok),
            "followup_hit": followup_hits(ok),
            "per_request": per_request(ok),
            "client_lag_s": {"p50": _r(_q(lag, 0.5), 4), "p99": _r(_q(lag, 0.99), 4), "max": _r(lag[-1], 4) if lag else None},
            "batches": series,
            "first_errors": [r.get("error") for r in bad[:3]],
            "failed_traces": failed_traces(bad)}


def followup_hits(ok: list[dict], gap_s: float = FOLLOWUP_GAP_S) -> dict:
    """Session stickiness: of the turns that start within gap_s of the same session's previous turn's end
    (consecutive turn_index), how many report at least half of that previous prompt cached."""
    by: dict[str, list[tuple]] = {}
    for r in ok:
        md = r["metadata"]
        p, c = _val(r, "usage_prompt_tokens"), _val(r, "usage_prompt_cache_read_tokens")
        if p is None or c is None or md.get("turn_index") is None:
            continue
        by.setdefault(md.get("conversation_id") or "", []).append(
            (md["turn_index"], md["request_start_ns"], md["request_end_ns"], p, c))
    n = hit = 0
    for turns in by.values():
        turns.sort()
        for a, b in zip(turns, turns[1:]):
            if b[0] != a[0] + 1 or (b[1] - a[2]) / 1e9 > gap_s:
                continue
            n += 1
            hit += b[4] * 2 >= a[3]
    return {"gap_s": gap_s, "n": n, "hit": hit, "share": round(hit / n, 4) if n else None}


def followup_unhealthy(fh: dict | None, hit_min: float) -> str | None:
    """Why a point's session stickiness makes it invalid, or None (unmeasured or too few turns: not judged)."""
    if not fh or fh.get("share") is None or fh["n"] < FOLLOWUP_MIN_N or fh["share"] >= hit_min:
        return None
    return (f"{fh['hit']} of {fh['n']} follow-up turns (within {fh['gap_s']:g} s of the previous turn) found the "
            f"previous prompt cached ({fh['share']:.3f} < {hit_min}): turns of one session land on other DP ranks "
            "or the prefix is evicted at once; no conclusion from this point")


def start_check(ctx, n: int, words: int = 3000) -> dict:
    """The routing path, checked while the pool is empty (both sides alike, before any warm-up): one fresh
    prompt of `words` words sent `n` times, one after another, to the endpoint the load uses (a router, or
    the server itself) with one session key; from the second on, each must report at least half of its
    prompt cached. Unlike followup_hit this cannot be eviction: the pool holds nothing else yet."""
    rng = random.Random(time.time_ns())
    vocab = ["river", "stone", "lamp", "orbit", "maple", "cable", "harbor", "violet", "signal", "copper", "meadow",
             "engine", "ladder", "pocket", "summit", "thread", "window", "garden", "anchor", "pillow"]
    text = f"[{rng.getrandbits(64):016x}] " + " ".join(rng.choice(vocab) for _ in range(words))
    body = {"model": ctx.served_name, "messages": [{"role": "user", "content": text + "\nRepeat the first word."}],
            "max_tokens": 1, "temperature": 0}
    key = f"start-check-{rng.getrandbits(32):08x}"
    prompt, cached = [], []
    for i in range(n):
        r = ctx.client.post("/v1/chat/completions", body, headers={"X-SMG-Routing-Key": key}, timeout=600)
        if r.status_code != 200:
            raise InfraError(f"perf.agent start check: request {i + 1} of {n} returned {r.status_code}")
        u = r.json().get("usage") or {}
        prompt.append(int(u.get("prompt_tokens") or 0))
        cached.append(int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0))
    ok = prompt[0] > 0 and all(c * 2 >= p for c, p in zip(cached[1:], prompt[1:]))
    return {"n": n, "prompt_tokens": prompt[0], "cached": cached, "ok": ok}


def failed_traces(bad: list[dict], cap: int = 500) -> dict:
    """The failed profiling requests by source trace (the corpus's trace id, the same on both sides) and
    error kind: every failure counts, none is filtered afterwards, so the two sides' lists can be set
    side by side. At most `cap` traces are listed (the counts stay complete)."""
    by_trace, kinds = {}, {}
    for r in bad:
        md = r.get("metadata") or {}
        e = r.get("error")
        kind = "cancelled" if md.get("was_cancelled") and not e else (
            str((e or {}).get("type") or (e or {}).get("code") or "error") if isinstance(e, dict) else "error")
        kinds[kind] = kinds.get(kind, 0) + 1
        t = str(md.get("source_trace_id") or md.get("conversation_id") or "?")
        by_trace.setdefault(t, {})
        by_trace[t][kind] = by_trace[t].get(kind, 0) + 1
    names = sorted(by_trace)
    return {"traces": len(names), "kinds": kinds, "by_trace": {t: by_trace[t] for t in names[:cap]},
            "truncated": len(names) > cap}


def session_hits(ok: list[dict]) -> dict:
    """The usage cache hit per session (conversation_id: a main agent or a sub-agent conversation):
    each session's cached / prompt tokens, its quantiles over sessions, and the same without each
    session's first request in the window (that one may land on a rank that never saw the session).
    A DP engine that routes by load rather than by prefix spreads a session over its ranks; this is
    where that shows."""
    per: dict[str, list[dict]] = {}
    for r in ok:
        cid = r["metadata"].get("conversation_id")
        if cid:
            per.setdefault(cid, []).append(r)

    def hit(rs):
        c = sum(_val(r, "usage_prompt_cache_read_tokens") or 0 for r in rs)
        p = sum(_val(r, "usage_prompt_tokens") or 0 for r in rs)
        return c / p if p else None

    def stats(vals):
        vals = [v for v in vals if v is not None]
        return {"sessions": len(vals), "p10": _r(_q(vals, 0.1), 4), "p50": _r(_q(vals, 0.5), 4),
                "p90": _r(_q(vals, 0.9), 4)}

    later = {k: sorted(v, key=lambda r: r["metadata"]["request_start_ns"])[1:] for k, v in per.items()}
    return {"all_requests": stats([hit(v) for v in per.values()]),
            "after_first": stats([hit(v) for v in later.values() if v])}


_ROUTING_KEYS = re.compile(r"^(router_.*|load_balance_method|dp_size|data_parallel_size|enable_dp_attention|"
                           r"dp_ranks|prefix_cache.*|disable_radix_cache|enable_hierarchical_cache|hicache_.*)$")


def dp_routing(ctx) -> dict:
    """How the server spreads requests over its DP ranks, from /get_server_info (every key that names
    the routing or the prefix cache, at any depth), plus perf.agent_dp_routing (free text, for a router
    in front of the server that /get_server_info does not describe, e.g. sglang-router's policy)."""
    found: dict = {}

    def walk(v, path=""):
        if isinstance(v, dict):
            for k, x in v.items():
                if _ROUTING_KEYS.match(str(k)) and not isinstance(x, (dict, list)):
                    found[f"{path}{k}"] = x
                else:
                    walk(x, f"{path}{k}.")
    try:
        r = ctx.client.get("/get_server_info")
        if r.status_code == 200:
            walk(r.json())
    except Exception as e:  # noqa: BLE001 - reported, not fatal: the declared text may cover it
        found["error"] = f"/get_server_info: {e}"[:200]
    declared = ctx.options.get("perf.agent_dp_routing")
    if declared:
        found["declared"] = declared
    return found


_SAMPLE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(\S+)')


def _behind_router(ctx) -> list[str] | None:
    """The workers' base URLs when the server is an sglang-router front, else None."""
    try:
        info = ctx.client.get("/get_server_info").json()
    except Exception:  # noqa: BLE001 - no server info: not known to be a router
        return None
    if not (isinstance(info, dict) and info.get("router_manager") is not None):
        return None
    return router_worker_urls(ctx) or None


def scrape(ctx) -> dict[str, float]:
    """{family (without _total): summed value} of the server's /metrics; {} without one. Behind
    sglang-router the router's /metrics holds its own counters only: the workers' are read from each
    worker's /metrics and summed (the engine's acceptance counters live there)."""
    urls = _behind_router(ctx)
    texts = []
    for url in ([u + "/metrics" for u in urls] if urls else ["/metrics"]):
        try:
            r = ctx.client.get(url)
            texts.append(r.text if r.status_code == 200 else "")
        except Exception:  # noqa: BLE001 - a server without /metrics reports no AL
            if not urls:
                return {}
            texts.append("")
    out: dict[str, float] = {}
    for line in "\n".join(texts).splitlines():
        m = _SAMPLE.match(line.strip())
        if m and not line.startswith("#"):
            try:
                out[m.group(1).removesuffix("_total")] = out.get(m.group(1).removesuffix("_total"), 0.0) + float(m.group(2))
            except ValueError:
                pass
    return out


def write_scrapes(path: Path, before: dict, after: dict) -> None:
    """agent.<point>.metrics.json: the server's /metrics summed by family just before and just after the
    point, and their difference for each family in both (counters, histogram sums and counts; a gauge's
    difference means little). Front-end counters such as the tokenize cache's are read from here."""
    delta = {k: after[k] - before[k] for k in after if k in before}
    path.write_text(json.dumps({"before": before, "after": after, "delta": delta}, sort_keys=True) + "\n")


def acceptance_length(before: dict, after: dict) -> tuple[float | None, str]:
    """(1 + accepted draft tokens / verifications, source) from two scrapes."""
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
    for prefix in ("sglang:", "sglang_"):
        v, g, n = (d.get(prefix + k) for k in ("spec_verify_calls", "generation_tokens", "num_requests"))
        if v and g is not None and n is not None:
            return round(1 + (g - n - v) / v, 3), "sglang spec_verify_calls / generation_tokens / num_requests"
    v, a = d.get("vllm:spec_decode_num_drafts"), d.get("vllm:spec_decode_num_accepted_tokens")
    if v:
        return round(1 + (a or 0) / v, 3), "vllm spec_decode_num_drafts / num_accepted_tokens"
    v, a = d.get("inferground:spec_verifications"), d.get("inferground:spec_accepted_draft_tokens")
    if v:
        return round(1 + (a or 0) / v, 3), "inferground spec_verifications / spec_accepted_draft_tokens"
    return None, "no speculative acceptance counters on /metrics"


_VERIFY = re.compile(r"\bverify rows=(\d+)\b.*?\bemitted=(\d+) drafted=(\d+) emitted_hist=([\d,]+)")
_WAITING = re.compile(r"^\S*SERVE-STEP rank=(\d+)\b.*?\bwaiting=(\d+)")
_ARENA = re.compile(r"KV-ARENA\b[^\n]*")


def log_acceptance(text: str) -> dict | None:
    """Acceptance length from step-log verify lines (sum emitted / sum rows), None without any."""
    rows = emitted = drafted = lines = 0
    hist: list[int] = []
    for m in _VERIFY.finditer(text):
        r, e, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        rows += r
        emitted += e
        drafted += d
        lines += 1
        for i, c in enumerate(int(x) for x in m.group(4).split(",") if x):
            if i >= len(hist):
                hist.append(0)
            hist[i] += c
    if not rows:
        return None
    return {"al": round(emitted / rows, 3), "verify_lines": lines, "rows": rows, "emitted": emitted,
            "drafted": drafted, "draft_accept_rate": _r((emitted - rows) / drafted, 4) if drafted else None,
            "emitted_hist": hist}


_DECODE = re.compile(r"Decode batch, #running-req: (\d+),[^\n]*?accept len: ([\d.]+)")


def worker_log_acceptance(text: str) -> dict | None:
    """SGLang's acceptance length from its workers' 'Decode batch ... accept len' lines: the plain mean
    over lines and the mean weighted by #running-req; None without any such line."""
    n = w = s = sw = 0.0
    for m in _DECODE.finditer(text):
        run, al = int(m.group(1)), float(m.group(2))
        n += 1
        s += al
        w += run
        sw += al * run
    if not n:
        return None
    return {"al_mean": round(s / n, 3), "al_by_running": round(sw / w, 3) if w else None, "lines": int(n)}


class VramSampler:
    """nvidia-smi memory.used of every GPU every 200 ms into a CSV during one point; nothing without
    nvidia-smi or for a GPU-less target."""

    def __init__(self, out: Path, enabled: bool, period_ms: int = 200):
        self.out, self.proc, self.fh = out, None, None
        if enabled and nvidia_smi():
            self.fh = open(out, "w")
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used",
                                          "--format=csv,noheader,nounits", "-lms", str(period_ms)],
                                         stdout=self.fh, stderr=subprocess.DEVNULL)

    def stop(self) -> dict | None:
        if self.proc is None:
            return None
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.fh.close()
        return vram_summary(self.out.read_text())


def vram_summary(text: str) -> dict | None:
    """Per GPU max and p50 of memory.used (MiB) from the sampler's CSV, with the sample count."""
    per: dict[str, list[float]] = {}
    for line in text.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                per.setdefault(parts[1], []).append(float(parts[2]))
            except ValueError:
                continue
    if not per:
        return None
    return {"period_ms": 200, "samples": max(len(v) for v in per.values()),
            "max_mib": max(max(v) for v in per.values()),
            "per_gpu": {g: {"max_mib": max(v), "p50_mib": _q(v, 0.5)} for g, v in sorted(per.items())}}


def log_queueing(text: str) -> dict | None:
    """Requests waiting per rank from step-log lines: quantiles over lines, max per rank."""
    vals, per = [], {}
    for line in text.splitlines():
        m = _WAITING.match(line)
        if m:
            w = int(m.group(2))
            vals.append(w)
            per[m.group(1)] = max(per.get(m.group(1), 0), w)
    if not vals:
        return None
    vals.sort()
    return {"lines": len(vals), "p50": _q(vals, 0.5), "p90": _q(vals, 0.9), "max": vals[-1],
            "share_waiting": round(sum(1 for v in vals if v) / len(vals), 4), "max_per_rank": per}


def server_log(ctx) -> Path | None:
    srv = getattr(ctx, "server", None)
    if srv is None or not ctx.managed:
        return None
    p = Path(srv.log_dir) / f"server.{srv.generation}.log"
    return p if p.is_file() else None


def read_from(path: Path | None, offset: int) -> str:
    if path is None:
        return ""
    with open(path, "rb") as fh:
        fh.seek(offset)
        return fh.read().decode("utf-8", "replace")


def theoretical_hit(art: Path) -> float | None:
    try:
        j = json.loads((art / "profile_export_aiperf.json").read_text())
        return _r((j.get("theoretical_prefix_cache_hit") or {}).get("avg") / 100.0, 4)
    except (OSError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------- gate


def compare(ours: dict, ref: dict) -> dict:
    """One-sided p per metric of one point (batch series), H1 "ours is behind"."""
    out = {}
    for m in METRICS:
        x = [v for v in ours[m] if v]
        y = [v for v in ref[m] if v]
        if m in HIGHER_BETTER:
            out[m] = {"p": one_sided_p(x, y, "less")}
        else:   # latencies on logs: H1 "ours later"
            p = one_sided_p([math.log(v) for v in x], [math.log(v) for v in y], "greater")
            out[m] = {"p": 0.0 if p is None and not x and y else p}
    return out


def known_gaps(ctx, points) -> dict[str, str]:
    raw = _opt(ctx, "perf.agent_known_gaps", {})
    if isinstance(raw, str):
        raw = {k.strip(): "set on the command line" for k in raw.split(",") if k.strip()}
    if not isinstance(raw, dict):
        raise InfraError(f"perf.agent_known_gaps {raw!r}: a table of \"point@engine\" = reason")
    for key in raw:
        what, _, eng = key.partition("@")
        point, _, rest = what.partition(".")
        if eng not in REFERENCE_ENGINES or (point != "all" and point not in points) or (rest and rest not in METRICS):
            raise InfraError(f"perf.agent_known_gaps key {key!r}: point@engine, point.metric@engine or all@engine "
                             f"(points {', '.join(points)}; engines {', '.join(REFERENCE_ENGINES)})")
    return {k: str(v) for k, v in raw.items()}


def known_key(name: str, known: dict) -> str | None:
    what, _, eng = name.partition("@")
    point, _, _ = what.partition(".")
    for key in (f"{point}@*", f"{what}@{eng}", f"{point}@{eng}", f"all@{eng}"):   # point@*: a report-only point
        if key in known:
            return key
    return None


def _references(ctx, point: str, want: dict) -> tuple[list[tuple[str, dict]], str | None]:
    refs, reasons = [], []
    for eng in REFERENCE_ENGINES:
        entries = {m: ctx.baselines.find("perf.agent", f"{point}.{m}", engine=eng) for m in METRICS}
        if not all(entries.values()):
            continue
        e = entries["total_tok_per_s"]
        diff = {k: (e.get(k), v) for k, v in want.items() if e.get(k) != v}
        if diff:
            reasons.append(f"{eng}: {diff}")
            continue
        refs.append((eng, entries))
    return refs, (None if refs else "; ".join(reasons) or "none recorded")


# ---------------------------------------------------------------------------- case


POINT_KEYS = {"concurrency", "side", "compare_with", "report_only", "config", "reference_host_tier"}


def point_specs(pts) -> dict[str, dict]:
    """perf.agent_points as {name: {concurrency, side, compare_with, report_only, config}}."""
    if isinstance(pts, str):   # --set perf.agent_points=name:C,name:C
        pts = {k: int(v) for k, _, v in (p.partition(":") for p in pts.split(",") if p)}
    if not pts:
        raise InfraError("profile has no perf.agent_points ({name = concurrency})")
    out = {}
    for k, v in dict(pts).items():
        spec = dict(v) if isinstance(v, dict) else {"concurrency": v}
        bad = set(spec) - POINT_KEYS
        if bad or "concurrency" not in spec:
            raise InfraError(f"perf.agent_points.{k}: keys {sorted(spec)} (needs concurrency; known {sorted(POINT_KEYS)})")
        spec = {"side": "both", "compare_with": str(k), "report_only": None, "config": None,
                "reference_host_tier": None, **spec}
        spec["concurrency"] = int(spec["concurrency"])
        if spec["side"] not in ("both", "ours", "reference"):
            raise InfraError(f"perf.agent_points.{k}.side {spec['side']!r}: both, ours or reference")
        out[str(k)] = spec
    for k, spec in out.items():
        if spec["compare_with"] != k and spec["compare_with"] not in out:
            raise InfraError(f"perf.agent_points.{k}.compare_with {spec['compare_with']!r} names no point")
    return out


def _specs(ctx) -> dict[str, dict]:
    return point_specs(_opt(ctx, "perf.agent_points", None))


def _points(ctx) -> dict[str, int]:
    return {k: v["concurrency"] for k, v in _specs(ctx).items()}


def point_seconds(ctx) -> tuple[float, float]:
    """(measured window, time limit of the harness for one point). Beyond the window: start-up and the
    AgentX warm-up (10 requests per lane, all prefill; about 110 min for one 8-GPU reference at C256),
    so 3 h by default."""
    duration = float(_opt(ctx, "perf.agent_duration_s", 60.0 if ctx.quick else 900.0))
    return duration, duration + float(_opt(ctx, "perf.agent_timeout_extra_s", 10800))


def agent_budget(ctx) -> float:
    """perf.agent's share of the suite's wall clock: each point's time limit. 0 in a perf run of every case,
    where it skips."""
    if not ctx.shared.get("agent_only"):
        return 0.0
    return point_seconds(ctx)[1] * (1 if ctx.options.get("perf.agent_point") else len(_specs(ctx)))


# ---------------------------------------------------------------------------- kernel caches in the window

# A health condition of every measured point (both sides alike): no kernel is compiled inside the timed
# window. Some engines print nothing when they compile after start-up (a JIT that fills its cache on a
# first use), so the check reads the kernel caches themselves: any file written into one of them between
# the window's first request start and its last request end is a compile inside the window. A kernel
# loaded from an existing cache entry for the first time writes nothing and is not seen here; DeepGEMM's
# loader does touch the entry's empty `.committed` marker then, so an empty marker counts only when a file
# beside it was written inside the window too (a compile writes the kernel, then the marker).
# The caches: the directories these variables name in the server's environment (its process and every
# descendant), the defaults under each process's HOME, and perf.agent_kernel_cache_dirs.
KERNEL_CACHE_VARS = {"TRITON_CACHE_DIR": "", "TORCHINDUCTOR_CACHE_DIR": "", "TVM_FFI_CACHE_DIR": "",
                     "DG_JIT_CACHE_DIR": "", "EP_JIT_CACHE_DIR": "", "SGL_DG_CACHE_DIR": "",
                     "SGLANG_DG_CACHE_DIR": "", "CUDA_CACHE_PATH": "", "CUTE_DSL_CACHE_DIR": "",
                     "TILELANG_CACHE_DIR": "", "FLASHINFER_WORKSPACE_BASE": ".cache/flashinfer",
                     "XDG_CACHE_HOME": ("flashinfer", "tvm-ffi", "torch/kernels", "sglang", "tilelang", "vllm")}
KERNEL_CACHE_HOME = (".triton/cache", ".cache/flashinfer", ".cache/tvm-ffi", ".cache/torch/kernels",
                     ".cache/sglang", ".cache/tilelang", ".cache/vllm", ".deep_gemm", ".nv/ComputeCache")
KERNEL_SCAN_MAX = 500_000    # entries walked at most (the result says when it stopped short)


def _environ(pid: int) -> dict[str, str]:
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            raw = fh.read()
    except OSError:
        return {}
    return dict(kv.split("=", 1) for kv in raw.decode("utf-8", "replace").split("\0") if "=" in kv)


def _uid_name(pid: int) -> str | None:
    try:
        import pwd
        return pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
    except (OSError, KeyError, ImportError):
        return None


def kernel_cache_dirs(envs: list[dict[str, str]], users: list[str], extra=()) -> list[str]:
    """The kernel cache directories of a server whose processes have these environments (existing
    directories only, nested ones folded into their parent)."""
    out = set()
    for env in envs:
        home = env.get("HOME")
        for var, sub in KERNEL_CACHE_VARS.items():
            v = env.get(var)
            if not v:
                continue
            subs = sub if isinstance(sub, tuple) else (sub,)
            out.update(os.path.join(v, x) if x else v for x in subs)
        if home:
            out.update(os.path.join(home, x) for x in KERNEL_CACHE_HOME)
    out.update(f"/tmp/torchinductor_{u}" for u in users if u)
    out.update(str(x) for x in extra if x)
    dirs = sorted(os.path.realpath(d) for d in out if os.path.isdir(d))
    return [d for d in dirs if not any(d != p and d.startswith(p.rstrip("/") + "/") for p in dirs)]


def server_kernel_dirs(ctx) -> tuple[list[str], str]:
    """(directories, how) for the server under test: its process tree's environments when testkit
    launched it, otherwise only perf.agent_kernel_cache_dirs."""
    extra = _opt(ctx, "perf.agent_kernel_cache_dirs", "") or ""
    extra = [x.strip() for x in (extra.split(",") if isinstance(extra, str) else extra) if str(x).strip()]
    srv = getattr(ctx, "server", None)
    pid = getattr(srv, "pid", None) if srv is not None and ctx.managed else None
    pid = pid() if callable(pid) else pid
    if not pid:
        return kernel_cache_dirs([], [], extra), "not a testkit-launched server: perf.agent_kernel_cache_dirs only"
    from testkit.launch import descendants
    pids = [pid] + list(descendants(pid))
    envs = [e for e in (_environ(p) for p in pids) if e]
    users = sorted({u for u in (_uid_name(p) for p in pids) if u})
    return kernel_cache_dirs(envs, users, extra), f"environments of {len(envs)} server processes"


def files_written_between(dirs: list[str], t0_ns: int, t1_ns: int, cap: int = KERNEL_SCAN_MAX) -> dict:
    """Files under ``dirs`` whose modification time falls in [t0_ns, t1_ns] (lock files left out, and
    markers of entries that were only loaded; `loaded` counts those)."""
    hits, seen, stack, short, markers = [], 0, list(dirs), False, []
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > cap:
                    short, stack = True, []
                    break
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False) and not e.name.endswith(".lock"):
                        st = e.stat(follow_symlinks=False)
                        if t0_ns <= st.st_mtime_ns <= t1_ns:
                            (markers if e.name == ".committed" and st.st_size == 0 else hits).append(e.path)
                except OSError:
                    continue
    written = {os.path.dirname(h) for h in hits}
    loaded = [m for m in markers if os.path.dirname(m) not in written]
    hits = sorted(hits + [m for m in markers if os.path.dirname(m) in written])
    return {"n": len(hits), "examples": hits[:10], "loaded": len(loaded), "entries_walked": seen, "stopped_short": short}


def kernel_cache_check(ctx, dirs: list[str], how: str, records: list[dict]) -> dict:
    """The window's kernel cache writes of one point."""
    ok = [r for r in records if (r.get("metadata") or {}).get("request_start_ns") and r["metadata"].get("request_end_ns")]
    if not ok:
        return {"checked": False, "why": "no request with start and end in the window", "dirs": dirs, "how": how}
    t0 = min(r["metadata"]["request_start_ns"] for r in ok)
    t1 = max(r["metadata"]["request_end_ns"] for r in ok)
    if not dirs:
        return {"checked": False, "why": "no kernel cache directory found", "dirs": [], "how": how}
    return {"checked": True, "dirs": dirs, "how": how, "window_ns": [t0, t1], **files_written_between(dirs, t0, t1)}


def kernel_cache_unhealthy(kc: dict | None, max_files: int) -> str | None:
    """Why a point is unhealthy for compiles in its window, or None (also when the check could not run,
    which the result records as unchecked; max_files < 0 makes it report-only)."""
    if not kc or not kc.get("checked") or max_files < 0 or kc["n"] <= max_files:
        return None
    return (f"{kc['n']} kernel cache file(s) written inside the timed window (a compile after warm-up), "
            f"e.g. {kc['examples'][:3]}: the warm-up must cover every kernel the window uses")


@case("perf.agent", requires=("perf.agent_points",), order=6, budget=agent_budget)
def agent(ctx):
    """AgentX trace replay per concurrency point: throughput, TTFT p50 / p90 and interactivity not
    significantly behind any same-machine competitor, prefix cache on on both sides."""
    specs = _specs(ctx)
    all_specs = dict(specs)   # compare_with may name a point this run does not measure
    side = "reference" if ctx.mode in ("baseline", "prewarm") else "ours"
    only = ctx.options.get("perf.agent_point")
    if only:
        if only not in specs:
            raise InfraError(f"perf.agent_point {only!r}: not one of {', '.join(specs)}")
        if specs[only]["side"] not in ("both", side):
            raise InfraError(f"perf.agent_point {only!r} is a {specs[only]['side']}-side point; this run records {side}")
        specs = {only: specs[only]}
    else:
        # a point with its own config or one side's own deployment needs its own launch
        own = [k for k, v in specs.items() if v["config"] or v["side"] != "both"]
        if own:
            ctx.rec.note(f"points {own} need their own launch (--set perf.agent_point=NAME): not run here")
        specs = {k: v for k, v in specs.items() if k not in own}
        if len(specs) > 1 and not ctx.managed:
            raise InfraError("perf.agent runs one point per server launch against an external server: "
                             "--set perf.agent_point=NAME")
    points = {k: v["concurrency"] for k, v in specs.items()}
    pc, pc_how = prefix_cache_state(ctx)
    ctx.rec.metric("prefix_cache", {"state": pc, "evidence": pc_how})
    if pc != "on" and pc_how.startswith("mock build"):
        # a CPU rehearsal (round.sh MOCK=1): the mock build has no prefix cache; the case runs through
        # so the harness, log and comparison paths are exercised, and the result says it was a mock
        ctx.rec.note(f"prefix cache {pc} ({pc_how}): a rehearsal, not a measurement")
    elif pc != "on":
        if ctx.managed and not only:
            # a perf run of every case: the default launch (cache off) is perf.official's
            raise Skip("perf.agent runs on its own launch with the prefix cache on: --suite perf --only perf.agent")
        raise InfraError(f"prefix cache is {pc} ({pc_how}): perf.agent runs with it on on both sides")
    home = harness_home(ctx)
    corpus = corpus_file(ctx, home)
    duration, limit = point_seconds(ctx)
    nb = int(_opt(ctx, "perf.agent_batches", 12))
    lag_max = float(_opt(ctx, "perf.agent_client_lag_p99_max_s", 1.0))
    fh_min = float(_opt(ctx, "perf.agent_followup_hit_min", FOLLOWUP_HIT_MIN))
    # host tier off (0) unless set; a string, as --set gives it, so the two sides' entries match
    host_bytes = str(_opt(ctx, "perf.agent_host_tier_bytes", 0))
    golden = _opt(ctx, "perf.agent_golden_al", None)
    routing = dp_routing(ctx)
    # files allowed in the window's kernel caches (default none; < 0 report only). A CPU rehearsal's mock
    # build compiles nothing, and other processes on a shared host may write those caches: report only.
    kjit_max = int(_opt(ctx, "perf.agent_kernel_cache_files_max", -1 if pc_how.startswith("mock build") else 0))
    n_check = int(_opt(ctx, "perf.agent_start_check", 0))
    if n_check:
        if n_check < 3:
            raise InfraError("perf.agent_start_check: 0 (off) or at least 3 requests")
        sc = start_check(ctx, n_check)
        ctx.rec.metric("start_check", sc)
        if not sc["ok"]:
            raise InfraError(f"perf.agent start check failed: one prompt sent {n_check} times to the load's endpoint, "
                             f"cached {sc['cached']} of {sc['prompt_tokens']}: requests of one session do not stay on "
                             "one DP rank (no load run)")
    ctx.rec.metric("method", METHOD)
    ctx.rec.metric("dp_routing", routing)
    ctx.rec.metric("setup", {"harness": HARNESS, "corpus": CORPUS, "corpus_file": str(corpus),
                             "duration_s": duration, "batches": nb, "host_tier_bytes": host_bytes,
                             "max_context": _opt(ctx, "perf.agent_max_context", None),
                             "client_lag_p99_max_s": lag_max, "golden_al": golden})
    # AgentX's benchmark env on both sides: a 900 s TCP user timeout (long warm-up prefills), and the
    # session's correlation id as the router's routing key (X-SMG-Routing-Key; sglang-router keys its
    # session affinity on it, a server without a router ignores the header)
    env = dict(os.environ, HF_HOME=str(home / "hf-home"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", TMPDIR=harness_tmpdir(ctx),
               AIPERF_HTTP_TCP_USER_TIMEOUT="900000", AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID="true")
    results, tests, missing = {}, {}, {}
    for i, (name, conc) in enumerate(points.items()):
        if i and ctx.managed:
            ctx.restart(list(ctx.server.extra_args), list(ctx.server.drop_args))
        art = ctx.art_dir / f"agent.{name}"
        argv = harness_argv(ctx, home, conc, duration, art)
        kdirs, kdirs_how = server_kernel_dirs(ctx)
        before = scrape(ctx)
        slog = server_log(ctx)
        slog_at = slog.stat().st_size if slog else 0
        retries = []
        vram = VramSampler(ctx.art_dir / f"agent.{name}.vram.csv", getattr(ctx.guard, "gpu_mode", "auto") != "none")
        for attempt in range(2):
            hlog = ctx.art_dir / (f"agent.{name}.harness.log" if not attempt else f"agent.{name}.harness.{attempt}.log")
            log = open(hlog, "w")
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ctx.art_dir))
            cpu = CpuSampler(proc.pid).start()
            try:
                rc = wait_harness(proc, hlog, limit)
            finally:
                usage = cpu.stop()
                log.close()
            if rc == 0 or attempt or not harness_start_race(hlog):
                break
            # the harness's own start-up race at the start of the warm-up (nothing measured): once more, same argv
            retries.append({"log": hlog.name, "reason": "harness start-up race (worker without its dataset)"})
            shutil.rmtree(art, ignore_errors=True)
        after = scrape(ctx)
        write_scrapes(ctx.art_dir / f"agent.{name}.metrics.json", before, after)
        vram_used = vram.stop()
        (ctx.art_dir / f"agent.{name}.command.txt").write_text(shlex.join(argv).replace(
            ctx.client.api_key or "\0", "<api-key>") + "\n")
        export = art / "profile_export.jsonl"
        if rc != 0 or not export.is_file():
            raise InfraError(f"point {name}: harness exited {rc} (log artifacts/agent.{name}.harness.log)")
        recs = read_records(export)
        s = summarise(recs, nb)
        s["kernel_cache_in_window"] = kernel_cache_check(ctx, kdirs, kdirs_how, recs)
        al, al_how = acceptance_length(before, after)
        run_log = read_from(slog, slog_at)
        al_log = log_acceptance(run_log)
        if al is None and al_log:
            al, al_how = al_log["al"], "server step log verify lines: sum emitted / sum rows (warm-up included)"
        elif al is None:
            al_how = f"not measured ({al_how}; no step-log verify lines with emitted=)"
        al_worker = worker_log_acceptance(run_log)
        arena = _ARENA.findall(read_from(slog, 0)[:4 << 20]) if slog else []
        s.update(concurrency=conc, harness_cpu=usage, harness_retries=retries, theoretical_cache_hit=theoretical_hit(art),
                 acceptance_length={"measured": al, "source": al_how, "golden": golden, "step_log": al_log,
                                    "worker_log": al_worker},
                 vram=vram_used, random_seed=int(_opt(ctx, "perf.agent_random_seed", SEED)),
                 queueing={"waiting": log_queueing(run_log), "kv_arena": arena[:16]},
                 point=specs[name])
        results[name] = s
        ctx.rec.metric("points", results)
        lag99 = s.get("client_lag_s", {}).get("p99")
        if lag99 is None or lag99 > lag_max:
            raise InfraError(f"point {name} invalid: client dispatch lag p99 {lag99} s > {lag_max} s "
                             f"(the client may be the bottleneck; harness CPU {usage})")
        check(s.get("ok"), f"point {name}: no successful profiling request")
        why_bad = followup_unhealthy(s.get("followup_hit"), fh_min) or \
            kernel_cache_unhealthy(s.get("kernel_cache_in_window"), kjit_max)
        if why_bad:
            raise InfraError(f"point {name} unhealthy: {why_bad}")
        extra = {"method": METHOD, "concurrency": conc, "duration_s": duration, "batch_count": nb,
                 "prefix_cache": pc, "host_tier_bytes": host_bytes, "harness": HARNESS, "corpus": CORPUS,
                 "max_context": _opt(ctx, "perf.agent_max_context", None)}
        for m in METRICS:
            series = [v for v in s["batches"][m] if v is not None]
            sd = statistics.stdev(series) / math.sqrt(len(series)) if len(series) > 1 else None
            ctx.emit_baseline(f"{name}.{m}", s[m], stderr=sd, n=len(series),
                              extra={**extra, "batches": s["batches"][m], "acceptance_length": al,
                                     "cache_hit_usage": s["cache_hit_usage"], "failed_share": s["failed_share"],
                                     "cache_hit_by_session": s["cache_hit_by_session"], "dp_routing": routing,
                                     "followup_hit": s["followup_hit"],
                                     "kernel_cache_in_window": s["kernel_cache_in_window"]})
        if ctx.mode not in ("baseline", "prewarm"):
            ref_host = all_specs[specs[name]["compare_with"]]["reference_host_tier"] or host_bytes
            refs, why = _references(ctx, specs[name]["compare_with"], {**extra, "host_tier_bytes": str(ref_host)})
            if not refs:
                missing[name] = why
            for eng, ref in refs:
                why_ref = followup_unhealthy(ref["total_tok_per_s"].get("followup_hit"), fh_min) or \
                    kernel_cache_unhealthy(ref["total_tok_per_s"].get("kernel_cache_in_window"), kjit_max)
                if why_ref:
                    missing[name] = f"reference {eng} unhealthy: {why_ref}"
                    continue
                t = compare(s["batches"], {m: ref[m]["batches"] for m in METRICS})
                for m in METRICS:
                    t[m]["ratio"] = _r(s[m] / ref[m]["mean"], 4) if s[m] is not None and ref[m]["mean"] else None
                    t[m]["reference"] = ref[m]["mean"]
                ref_al = ref["total_tok_per_s"].get("acceptance_length")
                notes = [] if al is not None else ["ours not measured (no acceptance counters on /metrics)"]
                if ref_al is None:
                    notes.append("reference not measured")
                if al is not None and ref_al and abs(al - ref_al) / ref_al > AL_SIDES_GAP:
                    notes.append("convention gap")
                if al is not None and golden and abs(al - float(golden)) > AL_GOLDEN_GAP:
                    notes.append("off golden")
                t["acceptance_length"] = {"ours": al, "reference": ref_al, "golden": golden, "notes": notes}
                t["cache_hit_usage"] = {"ours": s["cache_hit_usage"],
                                        "reference": ref["total_tok_per_s"].get("cache_hit_usage")}
                t["cache_hit_by_session"] = {"ours": s["cache_hit_by_session"],
                                             "reference": ref["total_tok_per_s"].get("cache_hit_by_session")}
                t["dp_routing"] = {"ours": routing, "reference": ref["total_tok_per_s"].get("dp_routing")}
                t["followup_hit"] = {"ours": s["followup_hit"], "reference": ref["total_tok_per_s"].get("followup_hit")}
                t["host_tier_bytes"] = {"ours": host_bytes, "reference": str(ref_host)}
                t["engine"] = eng
                tests.setdefault(name, {})[eng] = t
        ctx.check_budget()
    for name, s in results.items():
        check(s["failed_share"] is not None and s["failed_share"] <= FAILED_MAX,
              f"point {name}: {s['failed']} of {s['requests']} requests failed (> {FAILED_MAX:.0%}), "
              f"first {s['first_errors']}")
    if ctx.mode in ("baseline", "prewarm"):
        return
    ctx.rec.metric("vs_reference_all", tests)
    if missing:
        raise InfraError(f"no competitor perf.agent baseline for {missing} (method {METHOD}, same concurrency, "
                         "duration, batches, cache budget, harness and corpus): record one with `testkit baseline`")
    known = known_gaps(ctx, list(_points(ctx)))
    for pt in tests:
        if specs[pt]["report_only"]:
            known[f"{pt}@*"] = f"report-only point: {specs[pt]['report_only']}"
    ps = [(t[m]["p"], f"{pt}.{m}@{eng}") for pt, per in tests.items() for eng, t in per.items() for m in METRICS]
    none = [n for p, n in ps if p is None]
    check(not none, f"too few batches with requests to compare: {none}")
    n_cmp = len(ps)
    alpha = ctx.model.get("gates.agent_pvalue_min")
    alpha = GENERIC_GATES["agent_pvalue_min"][1] if alpha is None else alpha
    behind, gap_report = [], {}
    for pt, per in tests.items():
        for eng, t in per.items():
            for m in METRICS:
                r = t[m]["ratio"]
                lag = None if r is None else (1 - r) if m in HIGHER_BETTER else (r - 1)
                if lag is not None:
                    t[m]["mean_behind_pct"] = round(100 * lag, 2) if lag > 0 else 0.0
                pb = min(1.0, t[m]["p"] * n_cmp)
                name = f"{pt}.{m}@{eng}"
                key = known_key(name, known)
                if key:
                    gap_report[name] = {"known_gap": key, "reason": known[key], "p_bonferroni": pb,
                                        "significant": pb < alpha, "mean_behind_pct": t[m].get("mean_behind_pct")}
                elif lag is not None and lag > 0 and pb >= alpha:
                    behind.append(f"{name}: mean behind by {100 * lag:.1f} %, not significant (p_bonferroni {pb:.3g})")
    gated = [(p, n) for p, n in ps if not known_key(n, known)]
    p_min, worst = min(gated) if gated else (1.0, None)
    ctx.rec.metric("comparisons", n_cmp)
    ctx.rec.metric("behind_not_significant", behind)
    ctx.rec.metric("worst", worst)
    if known:
        ctx.rec.metric("known_gap", gap_report)
        for key in sorted(set(known) - {v["known_gap"] for v in gap_report.values()}):
            ctx.rec.note(f"known gap {key} names no comparison made in this run")
    ctx.rec.baseline_ref = ",".join(sorted({eng for per in tests.values() for eng in per}))
    ctx.rec.gate("agent_pvalue_min", min(1.0, p_min * n_cmp), metric="p_bonferroni")
