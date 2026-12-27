"""robust: the release robustness gates.

- robust.lifecycle: the server is pushed past its running limit and requests are ended by the client at
  each stage of their life (still queued, admitted but not yet prefilled, mid prefill, mid decode, at the
  response headers, by a client timeout, cancelled then sent again, and mid speculative verify on a model
  that drafts). Pass: the server stays healthy with no restart, the requests nobody ended finish with the
  same greedy output as without the injection, the in-flight / lock / pin gauges return to zero, and the
  server log holds no panic, identity-check failure or device error.
- robust.thresholds: prompts on both sides of each length or batch threshold the profile lists; every
  hidden code word must come back.
- robust.pairs: request features (streaming, logprobs, n, stop strings, json_schema, tools, images, long
  prompts, prefix hits, thinking) combined by a pairwise cover; every reply keeps its features' contract.
- robust.soak: the C256 agent load of perf.agent for hours with a small share of the same injections
  mixed in. Pass: no crash, failure share within the gate, no leak (host RSS, VRAM, fds, the gauges),
  and the last hour's output rate not below the first hour's by more than the gate.

Path coverage (`testkit path-coverage`, and round-summary) reads the /metrics snapshot every run leaves
(metrics.final.json) and fails when a path the model profile lists as required was never reached.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import random
import re
import shlex
import ssl
import statistics
import subprocess
import threading
import time
from pathlib import Path

import httpx

from testkit.core import InfraError, Skip, case, check

# ---------------------------------------------------------------------------
# /metrics parsing and path coverage

_LINE = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)')
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
GENERIC_ZERO_GAUGES = ("inferground:num_running_reqs", "inferground:num_queue_reqs", "inferground:router_in_flight")
GENERIC_FATAL_LOG = ("panicked at", "inferground: backend failed:")


def parse_prom(text: str) -> dict[str, float]:
    """{series (name plus its labels, as printed): value}; histogram buckets and comments dropped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line.strip())
        if not m or m.group(1).endswith("_bucket"):
            continue
        try:
            out[m.group(1) + (m.group(2) or "")] = out.get(m.group(1) + (m.group(2) or ""), 0.0) + float(m.group(3))
        except ValueError:
            pass
    return out


def _split(series: str) -> tuple[str, dict[str, str]]:
    name, _, rest = series.partition("{")
    return name, dict(_LABEL.findall(rest))


def metric_value(series: dict[str, float], spec: str) -> float | None:
    """Sum of the series a spec names: `name` (every label set) or `name{k="v",...}` (the series that
    carry those labels). None when no series matches: an exporter that prints a counter only once it
    moved (a scheduler table filtered to the keys reported so far) reads as 0 to path coverage, not as an
    error."""
    want_name, want = _split(spec)
    tot, seen = 0.0, False
    for s, v in series.items():
        name, labels = _split(s)
        if name == want_name and all(labels.get(k) == x for k, x in want.items()):
            tot += v
            seen = True
    return tot if seen else None


def scrape(client) -> dict[str, float] | None:
    try:
        r = client.get("/metrics")
    except Exception:  # noqa: BLE001 - no /metrics: nothing to read
        return None
    return parse_prom(r.text) if r.status_code == 200 else None


def path_entries(model) -> dict[str, list[dict]]:
    p = model.get("paths") or {}
    return {k: list(p.get(k) or []) for k in ("required", "gaps", "not_applicable")}


def log_patterns(model) -> dict[str, re.Pattern]:
    """{name: compiled regular expression} of the log-evidenced required paths (entries with `log`)."""
    return {e["name"]: re.compile(e["log"]) for e in path_entries(model)["required"] if e.get("log")}


def snapshot_entry(series: dict[str, float] | None) -> dict:
    keep = {k: v for k, v in (series or {}).items() if k.startswith("inferground:") or not k.startswith(("process_", "python_"))}
    return {"t": round(time.time(), 1), "series": keep}


def coverage(model, runs: list[dict]) -> dict:
    """Path coverage over runs of one build: runs = [{"dir", "git_sha", "snapshots": [...], "log_hits": {...}}].
    Every snapshot is one server generation (taken before a restart and at the end of a run), so the
    counters add across them."""
    ent = path_entries(model)
    shas = sorted({r.get("git_sha") or "unknown" for r in runs})
    rows, missing = [], []

    def counted(metric: str) -> float:
        return sum(metric_value(s.get("series") or {}, metric) or 0.0 for r in runs for s in r.get("snapshots") or [])

    for e in ent["required"]:
        if e.get("log"):
            total = sum(int((r.get("log_hits") or {}).get(e["name"], 0)) for r in runs)
            src = f"log /{e['log']}/"
        else:
            total = float(counted(e["metric"]))
            src = e["metric"]
        rows.append({"name": e["name"], "evidence": src, "stage": e.get("stage"), "count": total})
        if not total:
            missing.append(e["name"])
    verdict = "ERROR" if len(shas) > 1 or not runs else ("FAIL" if missing else "PASS")
    return {"verdict": verdict, "builds": shas, "runs": [r.get("dir") for r in runs], "required": rows,
            "not_reached": missing,
            "reasons": ([f"runs of more than one build: {shas}"] if len(shas) > 1 else [])
            + (["no run left a metrics.final.json"] if not runs else [])
            + [f"path not reached: {n}" for n in missing],
            "gaps": [{**g, "count": counted(g["metric"])} if g.get("metric") else g for g in ent["gaps"]],
            "not_applicable": ent["not_applicable"]}


def missing_parts(model, results: list[dict]) -> list[str]:
    """The robustness runs a release round needs and these result.json contents lack, each `case@launch`:
    robust.lifecycle on the default and the agent launch, robust.soak, and robust.pressure when the
    profile has it. A skipped case was not run."""
    done = {(c["id"], ((r.get("env") or {}).get("robust_launch") or {}).get("name"))
            for r in results for c in r.get("cases", []) if c.get("verdict") != "SKIP"}
    want = [("robust.lifecycle", "default")]
    if model.get("perf.agent_points"):
        want += [("robust.lifecycle", "agent"), ("robust.soak", "agent")]
    if model.get("lifecycle.pressure"):
        want.append(("robust.pressure", model.get("lifecycle.pressure.launch")))
    return [f"{c}@{launch}" for c, launch in want if (c, launch) not in done]


def collect_runs(dirs) -> list[dict]:
    """metrics.final.json under each directory, with the build of the result.json beside it."""
    runs, seen = [], set()
    for d in dirs:
        for f in sorted(Path(d).rglob("metrics.final.json")):
            if f.resolve() in seen:
                continue
            seen.add(f.resolve())
            doc = json.loads(f.read_text())
            sha = None
            res = f.with_name("result.json")
            if res.is_file():
                env = json.loads(res.read_text()).get("env") or {}
                sha = (env.get("binary_info") or {}).get("git_sha") or env.get("binary_sha256")
            runs.append({"dir": str(f.parent), "git_sha": sha, "snapshots": doc.get("snapshots") or [],
                         "log_hits": doc.get("log_hits") or {}})
    return runs


# ---------------------------------------------------------------------------
# helpers shared by both cases


def _opt(ctx, key, default):
    v = ctx.options.get(key)
    if v is None:
        v = ctx.model.get(key)
    return default if v is None else v


class Watch:
    """/health every `every` s and the /metrics gauges every `every` s in a thread: unhealthy samples,
    the worker count over time, the latest value of each gauge (the queue gauge tells a queued cancel)."""

    def __init__(self, ctx, every: float, gauges: list[str]):
        self.ctx, self.every, self.gauges = ctx, every, gauges
        self.unhealthy: list[dict] = []
        self.workers: set = set()
        self.latest: dict[str, float | None] = {}
        self.rows: list[dict] = []
        self.samples = 0
        self.waiting_max: float | None = None      # num_requests_waiting, summed over the ranks
        self.usage: tuple[float, float] | None = None   # kv_cache_usage_perc, lowest and highest of any rank
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=self.every * 2 + 60)
        return self

    def _loop(self):
        c = self.ctx.new_client(timeout=30)
        try:
            while not self._stop.is_set():
                t = time.time()
                try:
                    h = c.get("/health").status_code
                except Exception as exc:  # noqa: BLE001
                    h = f"unreachable: {type(exc).__name__}"
                if h != 200:
                    self.unhealthy.append({"t": round(t, 1), "health": h})
                s = scrape(c) or {}
                w = metric_value(s, "inferground:worker_processes")
                if w is not None:
                    self.workers.add(w)
                row = {"t": round(t, 1)}
                for g in self.gauges:
                    row[g] = self.latest[g] = metric_value(s, g)
                q = metric_value(s, "vllm:num_requests_waiting")
                if q is not None:
                    row["vllm:num_requests_waiting"] = q
                    self.waiting_max = max(q, self.waiting_max or 0.0)
                use = [v for k, v in s.items() if _split(k)[0] == "vllm:kv_cache_usage_perc"]
                if use:
                    row["vllm:kv_cache_usage_perc"] = max(use)
                    lo, hi = self.usage or (use[0], use[0])
                    self.usage = (min(lo, *use), max(hi, *use))
                self.rows.append(row)
                self.samples += 1
                self._stop.wait(self.every)
        finally:
            c.close()


def _log_source(ctx) -> tuple[Path | None, int]:
    """The server log this run writes and its current size: the managed server's, or --set
    robust.server_log=PATH for an external one."""
    raw = ctx.options.get("robust.server_log")
    if raw:
        p = Path(raw)
    else:
        srv = getattr(ctx, "server", None)
        p = Path(srv.log_dir) / f"server.{srv.generation}.log" if srv is not None and ctx.managed else None
    if p is None or not p.is_file():
        return None, 0
    return p, p.stat().st_size


def fatal_lines(ctx, path: Path | None, offset: int, cap: int = 50) -> list[str]:
    """Server log lines from `offset` holding a fatal marker (generic, plus the profile's
    lifecycle.fatal_log), read line by line; at most `cap`."""
    if path is None:
        return []
    pats = list(GENERIC_FATAL_LOG) + [str(x) for x in (ctx.model.get("lifecycle.fatal_log") or [])]
    out = []
    with open(path, "rb") as fh:
        fh.seek(offset)
        for raw in fh:
            ln = raw.decode("utf-8", "replace")
            if any(p in ln for p in pats):
                out.append(ln.rstrip()[:300])
                if len(out) >= cap:
                    break
    return out


def startup_lines(path: Path | None, offset: int, marks: list[str], cap: int = 20) -> list[str]:
    """Server log lines before `offset` (the start of the case) holding one of the profile's
    lifecycle.startup_log substrings: something the server fell back from. Reported, not judged."""
    if path is None or not marks:
        return []
    with open(path, "rb") as fh:
        head = fh.read(offset).decode("utf-8", "replace")
    return [ln.rstrip()[:300] for ln in head.splitlines() if any(m in ln for m in marks)][:cap]


def zero_gauges(ctx) -> list[str]:
    return list(GENERIC_ZERO_GAUGES) + [str(g) for g in (ctx.model.get("lifecycle.zero_gauges") or [])]


def drain(ctx, gauges: list[str], baseline: dict, wait_s: float) -> dict:
    """Wait up to wait_s for every gauge to be back at 0 (zero gauges) or at its pre-load value
    (kv_used_pages); {gauge: last value} of those still above."""
    c = ctx.new_client(timeout=30)
    try:
        t_end = time.monotonic() + wait_s
        while True:
            s = scrape(c) or {}
            high = {}
            for g in gauges:
                v = metric_value(s, g)
                if v is not None and v > 0:
                    high[g] = v
            kv = metric_value(s, "inferground:kv_used_pages")
            if kv is not None and baseline.get("inferground:kv_used_pages") is not None \
                    and kv > baseline["inferground:kv_used_pages"]:
                high["inferground:kv_used_pages"] = kv
            if not high or time.monotonic() > t_end:
                return high
            time.sleep(1.0)
    finally:
        c.close()


def words(n: int, seed: int) -> str:
    """About n tokens of filler text, unique per seed (no prefix shared with another prompt)."""
    rng = random.Random(seed)
    vocab = ("river stone maple copper lantern orbit velvet harbor quartz meadow falcon ember tundra cobalt "
             "saffron glacier thimble walnut prism canyon").split()
    return f"[{seed}] " + " ".join(rng.choice(vocab) for _ in range(max(1, int(n / 1.3))))


def control_prompt(i: int) -> str:
    """A run of numbers to continue, different per `i`. Random words do not do for a control: many next words
    are about as likely, and the load alone (another batch) changes the greedy output of an engine that does
    not decode bit for bit. A continuation with one obvious answer changes only when something is wrong."""
    start, step = 1000 + 137 * i, 1 + i % 3
    return ", ".join(str(start + step * k) for k in range(40)) + ","


@functools.lru_cache(maxsize=1)
def _tls():
    """One TLS context for every connection: making one takes milliseconds of the event loop each time."""
    return ssl.create_default_context()


# ---------------------------------------------------------------------------
# one client request, ended by the client at a chosen point


# Requests of robust.lifecycle's own (one / abort_one) sent and not yet answered or ended: what a point stuck
# past its deadline still waits for (the overload's closed loops are not counted).
IN_FLIGHT = {"n": 0}


async def one(base: str, headers: dict, path: str, body: dict, *, stream: bool, timeout_s: float | None = None,
              after_chunks: int | None = None, at_headers: bool = False, after_headers_s: float | None = None,
              read_timeout: float = 600.0) -> dict:
    """Send one request on its own connection and end it at the chosen point: `timeout_s` (the client
    gives up then: the connection closes), `after_chunks` (a stream closed after that many data events),
    `at_headers` (a stream closed as soon as the response headers arrive), `after_headers_s` (a stream closed
    that long after them: the server has the request by then). Returns what the client saw."""
    rec = {"status": None, "first_s": None, "chunks": 0, "ended_by_client": False, "done": False, "text": "",
           "finish": None, "error": None, "usage": None}
    t0 = time.monotonic()

    async def events(r):
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if rec["first_s"] is None:
                rec["first_s"] = time.monotonic() - t0
            rec["chunks"] += 1
            try:
                ch = (json.loads(data).get("choices") or [{}])[0]
                rec["text"] += ch.get("text") or (ch.get("delta") or {}).get("content") or ""
                rec["finish"] = ch.get("finish_reason") or rec["finish"]
            except ValueError:
                pass
            if after_chunks and rec["chunks"] >= after_chunks:
                rec["ended_by_client"] = True
                return

    async def run():
        async with httpx.AsyncClient(base_url=base, headers=headers, verify=_tls(),
                                     timeout=httpx.Timeout(read_timeout, connect=60.0)) as c:
            if not stream:
                r = await c.post(path, json=body)
                rec["status"] = r.status_code
                if r.status_code == 200:
                    j = r.json()
                    ch = (j.get("choices") or [{}])[0]
                    rec["text"] = ch.get("text") if "text" in ch else (ch.get("message") or {}).get("content") or ""
                    rec["finish"] = ch.get("finish_reason")
                    rec["usage"] = j.get("usage")
                    rec["first_s"] = time.monotonic() - t0
                    rec["done"] = True
                return
            async with c.stream("POST", path, json={**body, "stream": True}) as r:
                rec["status"] = r.status_code
                if at_headers:
                    rec["ended_by_client"] = True
                    return
                await asyncio.wait_for(events(r), after_headers_s)
                if rec["ended_by_client"]:
                    return
                rec["done"] = r.status_code == 200

    IN_FLIGHT["n"] += 1
    try:
        if timeout_s is not None:
            await asyncio.wait_for(run(), timeout_s)
        else:
            await run()
    except asyncio.TimeoutError:
        rec["ended_by_client"] = True
    except (httpx.HTTPError, OSError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        IN_FLIGHT["n"] -= 1
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


async def abort_one(base: str, headers: dict, path: str, body: dict, *, after_chunks: int,
                    wait_s: float = 0.0, read_timeout: float = 600.0) -> dict:
    """Send a streamed request and end it with /abort_request (its response id) `wait_s` after that many data
    events; the stream stays open to its end. Returns what the client saw, with "aborted" as the server answered it."""
    rec = {"status": None, "first_s": None, "chunks": 0, "ended_by_client": False, "done": False, "text": "",
           "finish": None, "error": None, "usage": None, "aborted": None}
    t0 = time.monotonic()
    IN_FLIGHT["n"] += 1
    try:
        async with httpx.AsyncClient(base_url=base, headers=headers, verify=_tls(),
                                     timeout=httpx.Timeout(read_timeout, connect=60.0)) as c:
            async with c.stream("POST", path, json={**body, "stream": True}) as r:
                rec["status"] = r.status_code
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        rec["done"] = True
                        break
                    ev = json.loads(data)
                    rec["finish"] = (ev.get("choices") or [{}])[0].get("finish_reason") or rec["finish"]
                    rec["chunks"] += 1
                    if rec["chunks"] == after_chunks:
                        rec["ended_by_client"] = True
                        await asyncio.sleep(wait_s)
                        a = await c.post("/abort_request", json={"rid": ev.get("id")})
                        rec["aborted"] = a.json().get("aborted") if a.status_code == 200 else f"HTTP {a.status_code}"
    except (httpx.HTTPError, OSError, ValueError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        IN_FLIGHT["n"] -= 1
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


class Overload:
    """`conc` closed loops of greedy requests (ignore_eos): the running slots full and a
    queue behind them. Status counts; anything but 200 / 429 / 503 is unexpected."""

    def __init__(self, base, headers, path, body, conc):
        self.base, self.headers, self.path, self.body, self.conc = base, headers, path, body, conc
        self.rng = random.Random(conc)
        self.status: dict[str, int] = {}
        self.errors: list[str] = []
        self.stop = asyncio.Event()
        self.limit = conc           # loops with an index past it idle

    async def _loop(self, c, index):
        while not self.stop.is_set():
            if index >= self.limit:
                await asyncio.sleep(0.2)
                continue
            try:
                # lengths differ, or the loops end in step and the load comes in waves
                n = max(1, int(self.body["max_tokens"] * self.rng.uniform(0.5, 1.5)))
                r = await c.post(self.path, json={**self.body, "max_tokens": n})
                k = str(r.status_code)
                if r.status_code in (429, 503):
                    await asyncio.sleep(0.2)
            except (httpx.HTTPError, OSError) as exc:
                k = type(exc).__name__
                if len(self.errors) < 5:
                    self.errors.append(f"{k}: {exc}"[:200])
                await asyncio.sleep(0.2)
            self.status[k] = self.status.get(k, 0) + 1

    async def run(self):
        # A client per few loops: a pool looks through all its connections on every request, and one pool
        # of some hundreds keeps a core busy on its own.
        async def group(first):
            async with httpx.AsyncClient(base_url=self.base, headers=self.headers,
                                         verify=_tls(), timeout=httpx.Timeout(1800.0, connect=60.0)) as c:
                await asyncio.gather(*(self._loop(c, i) for i in range(first, min(first + 16, self.conc))))

        await asyncio.gather(*(group(i) for i in range(0, self.conc, 16)))

    def unexpected(self) -> dict:
        return {k: v for k, v in self.status.items() if k not in ("200", "429", "503")}


# ---------------------------------------------------------------------------
# robust.lifecycle

POINTS = ("queued", "unstarted", "prefill", "decode", "headers", "timeout", "abort", "resend", "verify")


def _lifecycle_conf(ctx) -> dict:
    spec = str(ctx.model.get("model.spec_decode") or "none")
    return {
        "per_point": int(_opt(ctx, "lifecycle.per_point", 3 if ctx.quick else 20)),
        "unstarted_attempts_max": int(_opt(ctx, "lifecycle.unstarted_attempts_max", 12 if ctx.quick else 400)),
        "long_prompt_tokens": int(_opt(ctx, "lifecycle.long_prompt_tokens", 600 if ctx.quick else 8192)),
        "controls": int(_opt(ctx, "lifecycle.controls", 4 if ctx.quick else 16)),
        "control_tokens": int(_opt(ctx, "lifecycle.control_tokens", 32)),
        "load_control_rounds": int(_opt(ctx, "lifecycle.load_control_rounds", 1 if ctx.quick else 4)),
        # {loaders, at_once, prompt_tokens, within_s}: the load of the unstarted point where it needs its own.
        # A request holds a slot without having started only when several are admitted at once: the overload
        # stops, `loaders` requests of `loader_tokens` decode (free slots, and few prefills of their own),
        # `at_once` prompts short enough to be admitted together arrive, and each ends within `within_s` of
        # its sending (`after_headers`: of its response headers, which a server may send before any token)
        "unstarted": dict(ctx.model.get("lifecycle.unstarted") or {}),
        # with the prefix cache on, instead of it where a server admits only in a prefill pass (a request then
        # usually starts in the step that admits it): {loaders, loader_tokens, ranks, shared_tokens, at_once,
        # prompt_tokens, within_s}. One request writes a new system text of `shared_tokens` into one rank's cache,
        # then `at_once` chats on that text with `prompt_tokens` of their own go to the same rank: admitted
        # together, more than one prefill pass holds. The first runs to its end, the others end through
        # /abort_request within `within_s` of their first event. Rounds take the ranks in turn; `loaders` may be 0.
        "unstarted_cached": dict(_opt(ctx, "lifecycle.unstarted_cached", None) or {}),
        "drain_s": float(_opt(ctx, "lifecycle.drain_s", 120.0)),
        # a phase (the idle and load controls, the probes, each point with its controls) longer than this ends the
        # case as stuck: the phase, how long, and how many of its own requests were still unanswered
        "phase_deadline_s": float(_opt(ctx, "lifecycle.phase_deadline_s", 120.0 if ctx.quick else 900.0)),
        "point_counters": {"abort": "inferground:aborted_requests_total",
                           **(ctx.model.get("lifecycle.point_counters") or {})},
        "queue_gauge": bool(_opt(ctx, "lifecycle.queue_gauge", True)),
        "spec": spec not in ("", "none"),
        "resend": bool(ctx.shared.get("robust_cache_on")),
    }


def _completion(ctx, prompt: str, max_tokens: int) -> dict:
    return {"model": ctx.served_name, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True}


def _progress(msg: str) -> None:
    """One progress line of robust.lifecycle on stderr (the run's log): a long case shows where it is."""
    import sys

    print(f"testkit: robust.lifecycle {msg}", file=sys.stderr, flush=True)


async def _lifecycle(ctx, conf: dict, conc: int, counters_before: dict, watch: Watch) -> dict:
    """_lifecycle_body under a watchdog: a phase past conf["phase_deadline_s"] is cancelled and the case
    returns what it has, with "stuck" naming the phase (no later point runs)."""
    state = {"phase": "start", "since": time.monotonic(), "out": {"points": {}, "controls": []},
             "over": None, "bg": None, "recs": None}
    body = asyncio.create_task(_lifecycle_body(ctx, conf, conc, counters_before, watch, state))
    limit = conf["phase_deadline_s"]
    while not body.done():
        await asyncio.wait([body], timeout=1.0)
        took = time.monotonic() - state["since"]
        if not body.done() and took > limit:
            stuck = {"phase": state["phase"], "seconds": round(took, 1), "deadline_s": limit,
                     "unanswered_own_requests": IN_FLIGHT["n"],
                     "attempts_in_phase": len(state["recs"]) if state["recs"] is not None else None}
            _progress(f"STUCK {json.dumps(stuck)}")
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)
            out = state["out"]
            out["stuck"] = stuck
            out.setdefault("skipped_points", {})
            out.setdefault("load_running", None)
            out.setdefault("estimates", None)
            over, bg = state["over"], state["bg"]
            if over is not None:
                over.stop.set()
                try:
                    await asyncio.wait_for(bg, 60.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
                out["overload"] = {"concurrency": conc, "status": over.status, "unexpected": over.unexpected(),
                                   "errors": over.errors}
            else:
                out["overload"] = {"concurrency": conc, "status": {}, "unexpected": {}, "errors": []}
            return out
    return body.result()


async def _lifecycle_body(ctx, conf: dict, conc: int, counters_before: dict, watch: Watch, state: dict) -> dict:
    def phase(name: str) -> None:
        state["phase"], state["since"], state["recs"] = name, time.monotonic(), None
        _progress(f"{name} begin")

    base = ctx.client.base_url
    headers = {"Authorization": f"Bearer {ctx.client.api_key}"} if ctx.client.api_key else {}
    P = "/v1/completions"
    rng = random.Random(20261210)
    out: dict = state["out"]
    phase("controls at idle")
    # controls at idle: the reference greedy outputs (raw completion path, as gates.self_agreement_floor)
    ctl_prompts = [control_prompt(i) for i in range(conf["controls"])]
    refs = await asyncio.gather(*(one(base, headers, P, _completion(ctx, p, conf["control_tokens"]), stream=False)
                                  for p in ctl_prompts))
    bad = [r for r in refs if r["status"] != 200]
    if bad:
        raise InfraError(f"control requests at idle failed: {bad[0]}")
    ref_text = [r["text"] for r in refs]

    over = Overload(base, headers, P, _completion(ctx, "Overload: " + words(64, 7), 128), conc)
    bg = asyncio.create_task(over.run())
    state["over"], state["bg"] = over, bg
    phase(f"overload {conc} and controls under it")
    await asyncio.sleep(3.0 if ctx.quick else 20.0)   # the slots fill and a queue forms
    held_from = time.time()

    async def controls(tag):
        got = await asyncio.gather(*(one(base, headers, P, _completion(ctx, p, conf["control_tokens"]), stream=False)
                                     for p in ctl_prompts))
        for i, g in enumerate(got):
            out["controls"].append({"after": tag, "i": i, "status": g["status"], "same": g["text"] == ref_text[i],
                                    "finish": g["finish"], "text": g["text"]})

    # the same controls under the load, before any injection: what the load alone changes
    for _ in range(conf["load_control_rounds"]):
        await controls("load")

    # TTFT of a long prompt and the latency of a short one under this load (the cancel times scale with them)
    # with the prefix cache on, every other long prompt starts with a long cached preamble (a cancel then
    # releases a prefix match, a path of its own), the rest are unique
    pre = words(conf["long_prompt_tokens"], 777)
    if conf["resend"]:
        await one(base, headers, P, _completion(ctx, pre, 1), stream=False)

    def longp(s):
        if conf["resend"] and s % 2:
            return _completion(ctx, pre + " " + words(64, s), 64)
        return _completion(ctx, words(conf["long_prompt_tokens"], s), 64)
    burst = conf["unstarted_cached"] if conf["resend"] else {}
    own = burst or conf["unstarted"]
    own_pre = words(int(own["prompt_tokens"] * 0.6), 778) if own else ""
    if own and conf["resend"] and not burst:
        await one(base, headers, P, _completion(ctx, own_pre, 1), stream=False)

    def unstartedp(s):
        n = int(own["prompt_tokens"])
        if conf["resend"] and s % 2:
            return _completion(ctx, own_pre + " " + words(int(n * 0.4), s), 8)
        return _completion(ctx, words(n, s), 8)
    phase("latency probes")
    probe = await asyncio.gather(*(one(base, headers, P, longp(100 + 2 * i), stream=True) for i in range(3)))
    ttft = sorted(r["first_s"] for r in probe if r["first_s"]) or [2.0]
    ttft_est = ttft[len(ttft) // 2]
    short = await asyncio.gather(*(one(base, headers, P, _completion(ctx, words(32, 200 + i), 128), stream=False)
                                   for i in range(3)))
    lat = sorted(r["elapsed_s"] for r in short if r["status"] == 200) or [2.0]
    lat_est = lat[len(lat) // 2]
    out["estimates"] = {"long_ttft_s": round(ttft_est, 3), "short_latency_s": round(lat_est, 3),
                        "long_prompt_tokens": conf["long_prompt_tokens"]}
    seed = [10_000]

    def nxt():
        seed[0] += 1
        return seed[0]

    scale = [1.0]       # of a timed point's cancel times: shorter while most requests end before them

    async def inject(point) -> dict:
        if point == "queued":
            q = watch.latest.get("inferground:num_queue_reqs")
            r = await one(base, headers, P, _completion(ctx, words(48, nxt()), 128), stream=False,
                          timeout_s=min(2.0, rng.uniform(0.1, 0.5) * lat_est * scale[0]))
            # a server whose queue gauge is not wired: the load above its running limit is the evidence
            r["landed"] = r["ended_by_client"] and not r["done"] and (not conf["queue_gauge"] or q is None or q > 0)
            r["queue_gauge"] = q
        elif point == "unstarted":
            if own:
                when = "after_headers_s" if own.get("after_headers") else "timeout_s"
                r = await one(base, headers, P, unstartedp(nxt()), stream=True,
                              **{when: rng.uniform(0.0, float(own["within_s"])) * scale[0]})
            else:
                r = await one(base, headers, P, longp(nxt()), stream=True,
                              timeout_s=rng.uniform(0.0, ttft_est) * scale[0])
            r["landed"] = r["ended_by_client"] and r["first_s"] is None
        elif point == "prefill":
            r = await one(base, headers, P, longp(nxt()), stream=True,
                          timeout_s=rng.uniform(0.3, 0.7) * ttft_est * scale[0])
            r["landed"] = r["ended_by_client"] and r["first_s"] is None
        elif point == "decode":
            r = await one(base, headers, P, _completion(ctx, words(48, nxt()), 256), stream=True,
                          after_chunks=rng.randint(1, 50))
            r["landed"] = r["ended_by_client"] and r["chunks"] >= 1
        elif point == "headers":
            r = await one(base, headers, P, _completion(ctx, words(48, nxt()), 256), stream=True, at_headers=True)
            r["landed"] = r["ended_by_client"] and r["status"] == 200
        elif point == "timeout":
            r = await one(base, headers, P, _completion(ctx, words(48, nxt()), 128), stream=False,
                          timeout_s=rng.uniform(0.3, 0.9) * lat_est * scale[0])
            r["landed"] = r["ended_by_client"] and not r["done"]
        elif point == "abort":
            # about half at the first event of a chat stream (the role, before any token), half mid decode; long
            # requests, so none is over when its abort arrives
            if rng.random() < 0.5:
                body = {"model": ctx.served_name, "max_tokens": 1024, "temperature": 0, "ignore_eos": True,
                        "messages": [{"role": "user", "content": words(48, nxt())}]}
                r = await abort_one(base, headers, "/v1/chat/completions", body, after_chunks=1)
            else:
                r = await abort_one(base, headers, P, _completion(ctx, words(48, nxt()), 1024),
                                    after_chunks=rng.randint(1, 50))
            r["landed"] = r["aborted"] == 1 and r["finish"] == "abort" and r["done"]
        elif point == "resend":
            i = rng.randrange(len(ctl_prompts))
            body = _completion(ctx, ctl_prompts[i], conf["control_tokens"])
            r = await one(base, headers, P, body, stream=True, after_chunks=rng.randint(1, 8))
            again = await one(base, headers, P, body, stream=False)
            r["landed"] = r["ended_by_client"]
            out["controls"].append({"after": "resend", "i": i, "status": again["status"],
                                    "same": again["text"] == ref_text[i], "finish": again["finish"]})
        else:   # verify: a stream ended a few events in, while the draft is being verified
            r = await one(base, headers, P, _completion(ctx, words(48, nxt()), 256), stream=True,
                          after_chunks=rng.randint(1, 4))
            r["landed"] = r["ended_by_client"] and r["chunks"] >= 1
        return r

    async def cached_burst(k: int) -> list[dict]:
        """One round of unstarted_cached (see _lifecycle_conf)."""
        system = words(int(burst["shared_tokens"]), nxt())

        def body(user, n):
            return {"model": ctx.served_name, "max_tokens": n, "temperature": 0, "ignore_eos": True,
                    "routed_dp_rank": k % int(burst["ranks"]),
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

        await one(base, headers, "/v1/chat/completions", body("begin", 4), stream=False)
        spared, *recs = await asyncio.gather(
            one(base, headers, "/v1/chat/completions", body(words(int(burst["prompt_tokens"]), nxt()), 16), stream=True),
            *(abort_one(base, headers, "/v1/chat/completions", body(words(int(burst["prompt_tokens"]), nxt()), 16),
                        after_chunks=1, wait_s=rng.uniform(0.0, float(burst["within_s"])))
              for _ in range(int(burst["at_once"]) - 1)))
        if not spared["done"]:
            out["burst_spared_failed"] = out.get("burst_spared_failed", 0) + 1
        for r in recs:
            r["landed"] = r["aborted"] == 1 and r["done"]
        return recs

    points = [p for p in POINTS if (p != "resend" or conf["resend"]) and (p != "verify" or conf["spec"])]
    skipped = [p for p in POINTS if p not in points]
    for p in points:
        phase(f"point {p}")
        counter = conf["point_counters"].get(p)
        c0 = metric_value(scrape(ctx.client) or {}, counter) or 0.0 if counter else None
        recs, landed, by_counter, rounds = [], 0, None, 0
        state["recs"] = recs
        scale[0] = 1.0
        loaders = None
        if p == "unstarted" and "loaders" in own:       # without the key the overload stays on
            over.limit = 0
            await asyncio.sleep(2.0 if ctx.quick else 15.0)
            load = Overload(base, headers, P, _completion(ctx, "Loader: " + words(64, 8),
                                                          int(own["loader_tokens"])), int(own["loaders"]))
            loaders = asyncio.create_task(load.run())
            await asyncio.sleep(1.0 if ctx.quick else 10.0)
        limit = conf["unstarted_attempts_max"] if (p == "unstarted" or counter) else conf["per_point"] * 4
        while len(recs) < limit:
            at_once = int(own["at_once"]) if p == "unstarted" and own else 8
            if p == "unstarted" and burst:
                batch = await cached_burst(rounds)
                rounds += 1
            else:
                batch = await asyncio.gather(*(inject(p) for _ in range(min(at_once, limit - len(recs)))))
            recs += batch
            if 2 * sum(1 for r in batch if r["ended_by_client"]) < len(batch):
                scale[0] *= 0.6
            landed = sum(1 for r in recs if r.get("landed"))
            if counter:
                by_counter = (metric_value(scrape(ctx.client) or {}, counter) or 0.0) - c0
                if by_counter >= conf["per_point"]:
                    break
            elif landed >= conf["per_point"]:
                break
        if loaders is not None:
            loaders.cancel()
            await asyncio.gather(loaders, return_exceptions=True)
            over.limit = conc
            await asyncio.sleep(2.0 if ctx.quick else 10.0)
        out["points"][p] = {"attempts": len(recs), "landed_client_side": landed, "counter": counter,
                            "counter_delta": by_counter,
                            "statuses": _count(str(r["status"]) for r in recs),
                            "errors": [r["error"] for r in recs if r["error"]][:3]}
        _progress(f"point {p} end: {len(recs)} attempts, {landed} landed client-side")
        await controls(p)
    out["skipped_points"] = {p: ("no prefix cache in this launch" if p == "resend" else "no speculative decoding")
                             for p in skipped}
    held = sorted(r["inferground:num_running_reqs"] for r in watch.rows
                  if r["t"] >= held_from and r.get("inferground:num_running_reqs") is not None)
    # how steady the load was (running requests, sampled every second; low during the unstarted point)
    out["load_running"] = {k: held[int(len(held) * q)] for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))} \
        if held else None
    phase("overload stop")
    over.stop.set()
    await bg
    out["overload"] = {"concurrency": conc, "status": over.status, "unexpected": over.unexpected(),
                       "errors": over.errors}
    return out


def _count(it) -> dict:
    d: dict = {}
    for k in it:
        d[k] = d.get(k, 0) + 1
    return d


def overload_concurrency(ctx) -> tuple[int, str]:
    """Above the running limit (a queue forms) and within the server's in-flight limit when it says one."""
    from testkit.suites.common import server_capacity

    running = None
    try:
        info = ctx.client.get("/get_server_info").json()
        running = info.get("max_running_requests")
        caps = info.get("capabilities") or {}
        if running is None and isinstance(caps.get("max_running_per_rank"), int):
            running = caps["max_running_per_rank"] * int(caps.get("dp_ranks") or 1)
    except Exception:  # noqa: BLE001
        pass
    cap = server_capacity(ctx)
    if isinstance(running, int) and running > 0:
        conc = max(running + 8, int(running * 1.5))
        if cap:
            conc = min(conc, max(running + 1, cap - 8))
        return conc, f"max_running {running}, capacity {cap}"
    if cap:
        return max(2, int(cap * 0.75)), f"capacity {cap} (no max_running reported)"
    return int(_opt(ctx, "lifecycle.concurrency", 64)), "lifecycle.concurrency (no limits reported)"


@case("robust.lifecycle", order=0)
def lifecycle(ctx):
    """Requests ended by the client at every stage under overload: healthy, no restart, untouched requests
    unchanged, gauges back to zero, no fatal log line."""
    conf = _lifecycle_conf(ctx)
    gauges = zero_gauges(ctx)
    log, log_at = _log_source(ctx)
    if log is None:
        raise InfraError("robust.lifecycle reads the server log: a managed server, or --set robust.server_log=PATH")
    before = scrape(ctx.client) or {}
    base_gauges = {"inferground:kv_used_pages": metric_value(before, "inferground:kv_used_pages")}
    gen0 = getattr(ctx.server, "generation", None)
    conc, how = overload_concurrency(ctx)
    ctx.rec.metric("config", {**conf, "overload_concurrency": conc, "overload_from": how})
    watch = Watch(ctx, 1.0, gauges + ["inferground:num_queue_reqs"]).start()
    try:
        res = asyncio.run(_lifecycle(ctx, conf, conc, before, watch))
    finally:
        watch.stop()
    high = drain(ctx, gauges, base_gauges, conf["drain_s"])
    after = scrape(ctx.client) or {}
    fatal = fatal_lines(ctx, log, log_at)
    deltas = {}
    for k in ("inferground:client_disconnects_total", "inferground:aborted_requests_total",
              *[v for v in conf["point_counters"].values()]):
        a, b = metric_value(after, k), metric_value(before, k)
        deltas[k] = None if a is None else a - (b or 0.0)
    ctx.rec.metric("points", res["points"])
    ctx.rec.metric("stuck", res.get("stuck"))
    ctx.rec.metric("skipped_points", res["skipped_points"])
    ctx.rec.metric("estimates", res["estimates"])
    ctx.rec.metric("overload", res["overload"])
    ctx.rec.metric("load_running", res["load_running"])
    ctx.rec.metric("vllm_gauges", {"waiting_max": watch.waiting_max,
                                   "kv_usage_min_max": list(watch.usage) if watch.usage else None,
                                   "after_drain": {n: metric_value(after, n) for n in (
                                       "vllm:num_requests_waiting", "vllm:num_requests_running",
                                       "vllm:kv_cache_usage_perc")}})
    ctx.rec.metric("counter_deltas", deltas)
    ctx.rec.metric("unhealthy_samples", watch.unhealthy[:10])
    ctx.rec.metric("worker_processes_seen", sorted(watch.workers))
    ctx.rec.metric("gauges_after_drain", high)
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    ctx.rec.metric("startup_log_lines", startup_lines(log, log_at, ctx.model.get("lifecycle.startup_log") or []))
    ctx.artifact("lifecycle.controls.jsonl", res["controls"])
    ctx.artifact("lifecycle.gauges.jsonl", watch.rows)
    load = [c for c in res["controls"] if c["after"] == "load"]
    ctl = [c for c in res["controls"] if c["after"] != "load"]
    if load:
        n_same = sum(1 for c in load if c["same"])
        ctx.rec.metric("control_agreement_load_only", {"same": n_same, "total": len(load),
                                                       "share": round(n_same / len(load), 4)})
    ctx.rec.metric("control_agreement_by_point", {p: [sum(1 for c in ctl if c["after"] == p and c["same"]),
                                                      sum(1 for c in ctl if c["after"] == p)]
                                                  for p in dict.fromkeys(c["after"] for c in ctl)})
    same = sum(1 for c in ctl if c["same"])
    ok200 = [c for c in ctl if c["status"] == 200]
    agreement = round(same / len(ctl), 4) if ctl else None
    ctx.rec.metric("control_agreement", {"same": same, "total": len(ctl), "share": agreement})
    # every point reached at least per_point times: by its counter when the profile names one, else as the
    # client saw it
    short = {p: v for p, v in res["points"].items()
             if (v["counter_delta"] if v["counter"] else v["landed_client_side"]) < conf["per_point"]}
    st = res.get("stuck")
    check(not st, f"stuck in {st['phase']}: {st['seconds']} s (deadline {st['deadline_s']:.0f} s), "
                  f"{st['unanswered_own_requests']} of its own requests unanswered; no later point ran" if st else "")
    check(not short, "; ".join(f"point not reached: {p} ({v['counter'] + ' +' + str(v['counter_delta']) if v['counter'] else str(v['landed_client_side']) + ' client-side'} of {conf['per_point']}, {v['attempts']} attempts)"
                               for p, v in short.items()))
    check(not watch.unhealthy, f"/health not 200 in {len(watch.unhealthy)} samples, first {watch.unhealthy[:1]}")
    check(len(watch.workers) <= 1, f"worker process count changed: {sorted(watch.workers)}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    check(not res.get("burst_spared_failed"), f"{res.get('burst_spared_failed')} request(s) beside cancelled ones did not finish")
    check(not res["overload"]["unexpected"], f"unexpected statuses under overload: {res['overload']['unexpected']}")
    check(len(ok200) == len(ctl), f"control requests failed: {[c for c in ctl if c['status'] != 200][:3]}")
    check(not high, f"gauges not back after {conf['drain_s']:.0f} s: {high}")
    # the names vLLM's dashboards read, where the server has them
    check(not conf["queue_gauge"] or watch.waiting_max is None or watch.waiting_max > 0,
          "vllm:num_requests_waiting stayed 0 above the running limit")
    check(watch.usage is None or (watch.usage[0] >= 0 and watch.usage[1] <= 1),
          f"vllm:kv_cache_usage_perc outside 0 to 1: {watch.usage}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    if ctx.model.get("model.bitwise_deterministic"):
        ctx.rec.gate("self_agreement_floor", agreement, op=">=", threshold=1.0, metric="control_agreement",
                     source="bitwise-deterministic model: identical")
    else:
        ctx.rec.gate("self_agreement_floor", agreement, metric="control_agreement")


# ---------------------------------------------------------------------------
# robust.pressure


def pressure_prompts(phase: dict, seed: int) -> tuple[list[list[str]], list[str]]:
    """(warm-up turns, the batch) of one phase of [lifecycle.pressure]. "distinct": `requests` prompts with
    nothing in common. "branch": `families` conversations, the first quarter of each as a first turn and
    all of it as a second; then `requests` prompts that follow one of them past its first turn, leave it
    part way and end differently."""
    n, tokens = int(phase["requests"]), int(phase["prompt_tokens"])
    kind = phase.get("kind", "distinct")
    if kind == "distinct":
        return [], [words(tokens, seed + i) for i in range(n)]
    if kind != "branch":
        raise ValueError(f"lifecycle.pressure phase kind {kind!r}: distinct or branch")
    whole = [words(tokens, seed + i).split(" ") for i in range(int(phase["families"]))]
    batch = []
    for i in range(n):
        w = whole[i % len(whole)]
        cut = int(len(w) * (0.45 + 0.05 * (i % 8)))
        batch.append(" ".join(w[:cut]) + " " + words(300, seed + 5000 + i))
    return [[" ".join(w[:len(w) // 4]) for w in whole], [" ".join(w) for w in whole]], batch


@case("robust.pressure", requires=("lifecycle.pressure",), order=2)
def pressure(ctx):
    """Memory pressure on a launch small enough for it to be certain (the profile's phases, one after another):
    every counter of the profile moves by its count, and every request still returns all its tokens."""
    conf = dict(ctx.model.get("lifecycle.pressure"))
    # another launch of the profile may run the same phases with counters of its own (e.g. the cache off)
    own = (ctx.model.get("robust.launches") or {}).get(ctx.shared.get("robust_launch")) or {}
    if own.get("pressure_counters"):
        conf["counters"] = own["pressure_counters"]
    elif ctx.shared.get("robust_launch") != conf["launch"]:
        raise Skip(f"runs on its own launch: --only robust.pressure --set robust.launch={conf['launch']}")
    phases = conf["phases"]
    need = {k: float(v) for k, v in conf["counters"].items()}
    gauges = zero_gauges(ctx)
    log, log_at = _log_source(ctx)
    if log is None:
        raise InfraError("robust.pressure reads the server log: a managed server, or --set robust.server_log=PATH")
    before = scrape(ctx.client) or {}
    base_gauges = {"inferground:kv_used_pages": metric_value(before, "inferground:kv_used_pages")}
    gen0 = getattr(ctx.server, "generation", None)
    base = ctx.client.base_url
    headers = {"Authorization": f"Bearer {ctx.client.api_key}"} if ctx.client.api_key else {}
    timeout = float(conf.get("timeout_s", 1200))

    async def send(prompts, out_tokens, at_once=None):
        gate = asyncio.Semaphore(at_once or len(prompts))

        async def req(p):
            async with gate:
                return await one(base, headers, "/v1/completions", _completion(ctx, p, out_tokens),
                                 stream=False, read_timeout=timeout)
        return await asyncio.gather(*(req(p) for p in prompts))

    res, rows = [], []          # res: (max_tokens, what the client saw)
    seen = before

    async def go():
        nonlocal seen
        for i, phase in enumerate(phases):
            out_tokens = int(phase["max_tokens"])
            warm, batch = pressure_prompts(phase, 70_000 + 10_000 * i)
            t0 = time.monotonic()
            for turn in warm:
                res.extend((16, r) for r in await send(turn, 16, int(phase.get("warm_at_once", 32))))
            got = await send(batch, out_tokens)
            res.extend((out_tokens, r) for r in got)
            now = scrape(ctx.client) or {}
            lens = sorted((r["usage"] or {}).get("prompt_tokens") or 0 for r in got)
            rows.append({**phase, "seconds": round(time.monotonic() - t0, 1),
                         "prompt_tokens_seen": {"min": lens[0], "max": lens[-1]},
                         "counters": {k: (metric_value(now, k) or 0.0) - (metric_value(seen, k) or 0.0) for k in need}})
            seen = now
    watch = Watch(ctx, 1.0, gauges).start()
    try:
        asyncio.run(go())
    finally:
        watch.stop()
    high = drain(ctx, gauges, base_gauges, float(_opt(ctx, "lifecycle.drain_s", 120.0)))
    after = scrape(ctx.client) or {}
    fatal = fatal_lines(ctx, log, log_at)
    moved = {k: (metric_value(after, k) or 0.0) - (metric_value(before, k) or 0.0) for k in need}
    bad = [{"status": r["status"], "error": r["error"], "usage": r["usage"]} for want, r in res
           if r["status"] != 200 or (r["usage"] or {}).get("completion_tokens") != want]
    ctx.rec.metric("config", conf)
    ctx.rec.metric("counters", moved)
    ctx.rec.metric("phases", rows)
    ctx.rec.metric("elapsed_s_max", max(r["elapsed_s"] for _, r in res))
    ctx.rec.metric("incomplete", bad[:5])
    ctx.rec.metric("gauges_after_drain", high)
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    ctx.rec.metric("startup_log_lines", startup_lines(log, log_at, ctx.model.get("lifecycle.startup_log") or []))
    short = [f"{k} +{moved[k]:g} of {need[k]:g}" for k in need if moved[k] < need[k]]
    check(not short, f"path not reached: {'; '.join(short)}")
    check(not bad, f"{len(bad)} of {len(res)} requests failed or came back short: {bad[:2]}")
    check(not watch.unhealthy, f"/health not 200 in {len(watch.unhealthy)} samples, first {watch.unhealthy[:1]}")
    check(len(watch.workers) <= 1, f"worker process count changed: {sorted(watch.workers)}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    check(not high, f"gauges not back: {high}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")


# ---------------------------------------------------------------------------
# robust.soak


def hourly_output(records: list[dict]) -> list[float]:
    """Output tokens per full hour of the measured window (by request end), first hour first."""
    from testkit.suites.perf_agent import _val, failed

    ok = [r for r in records if not failed(r) and r["metadata"].get("request_end_ns")]
    if not ok:
        return []
    t0 = min(r["metadata"]["request_start_ns"] for r in ok)
    t1 = max(r["metadata"]["request_end_ns"] for r in ok)
    hours = int((t1 - t0) // 3_600_000_000_000)
    out = [0.0] * hours
    for r in ok:
        h = int((r["metadata"]["request_end_ns"] - t0) // 3_600_000_000_000)
        if h < hours:
            out[h] += _val(r, "output_sequence_length") or 0
    return [round(x / 3600.0, 2) for x in out]


def gauge_growth(rows: list[dict], gauge: str, start_t: float) -> dict | None:
    """Hourly minima of a gauge under load (from start_t): the last hour's against the first's."""
    pts = [(r["t"], r.get(gauge)) for r in rows if r.get(gauge) is not None and r["t"] >= start_t]
    if not pts:
        return None
    t0 = pts[0][0]
    by: dict[int, float] = {}
    for t, v in pts:
        h = int((t - t0) // 3600)
        by[h] = min(by.get(h, v), v)
    hs = sorted(by)
    if len(hs) < 2:
        return {"hours": len(hs), "first_min": by[hs[0]], "last_min": by[hs[-1]], "excess": 0.0}
    first, last = by[hs[0]], by[hs[-1]]
    return {"hours": len(hs), "first_min": first, "last_min": last, "excess": round(last - (first * 1.05 + 2), 3)}


class Injector:
    """A share of the agent load's request rate (counted on inferground:requests_total) as client-ended
    requests of the lifecycle kinds, in a thread."""

    KINDS = ("decode", "headers", "timeout", "prefill")

    def __init__(self, ctx, share: float, every: float, long_tokens: int):
        self.ctx, self.share, self.every, self.long_tokens = ctx, share, every, long_tokens
        self.sent: dict[str, int] = {}
        self.status: dict[str, int] = {}
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=600)
        return {"share": self.share, "sent": self.sent, "status": self.status}

    def _loop(self):
        ctx = self.ctx
        base = ctx.client.base_url
        headers = {"Authorization": f"Bearer {ctx.client.api_key}"} if ctx.client.api_key else {}
        rng = random.Random(20261212)
        c = ctx.new_client(timeout=30)
        last = metric_value(scrape(c) or {}, "inferground:requests_total") or 0.0
        own = 0
        want = 0.0
        n = 0
        while not self._stop.wait(self.every):
            now = metric_value(scrape(c) or {}, "inferground:requests_total")
            if now is None:
                continue
            want += max(0.0, (now - last) - own) * self.share
            last, own = now, 0
            jobs = []
            while want >= 1.0:
                want -= 1.0
                n += 1
                kind = self.KINDS[rng.randrange(len(self.KINDS))]
                self.sent[kind] = self.sent.get(kind, 0) + 1
                p = words(self.long_tokens if kind == "prefill" else 48, 50_000 + n)
                body = _completion(ctx, p, 256)
                if kind == "decode":
                    jobs.append(one(base, headers, "/v1/completions", body, stream=True, after_chunks=rng.randint(1, 50)))
                elif kind == "headers":
                    jobs.append(one(base, headers, "/v1/completions", body, stream=True, at_headers=True))
                elif kind == "timeout":
                    jobs.append(one(base, headers, "/v1/completions", body, stream=False, timeout_s=rng.uniform(0.5, 5.0)))
                else:
                    jobs.append(one(base, headers, "/v1/completions", body, stream=True, timeout_s=rng.uniform(0.2, 3.0)))
            if jobs:
                own += len(jobs)

                async def go(js=jobs):
                    return await asyncio.gather(*js)
                for r in asyncio.run(go()):
                    k = str(r["status"])
                    self.status[k] = self.status.get(k, 0) + 1
        c.close()


PROBE_METHOD = "soak-probe-2026-12-13"   # closed loop, unique prompts, decode tokens integrated over a fixed window


def probe_settings(ctx) -> dict:
    """The soak's fixed probe: concurrency, prompt and output length, run time and the leading part of the run
    left out of the measured window."""
    if ctx.quick:
        d = {"concurrency": 4, "isl": 64, "osl": 16, "seconds": 20.0, "warm_s": 5.0}
    else:
        d = {"concurrency": 128, "isl": 2048, "osl": 512, "seconds": 600.0, "warm_s": 120.0}
    for k in d:
        d[k] = type(d[k])(_opt(ctx, f"robust.soak_probe_{k}", d[k]))
    if not 0 <= d["warm_s"] < d["seconds"]:
        raise InfraError(f"robust.soak_probe_warm_s {d['warm_s']} not within the probe's {d['seconds']} s")
    return d


def window_tokens(recs: list[dict], a: float, b: float) -> float:
    """Output tokens produced within [a, b]: each finished request's tokens spread evenly over its decode
    time (first token to end), so the window's edges do not count whole waves of a closed loop."""
    tot = 0.0
    for r in recs:
        if not r.get("ok") or not r.get("n_out") or r.get("ttft") is None or r.get("latency") is None:
            continue
        s, e = r["t0"] + r["ttft"], r["t0"] + r["latency"]
        if e <= s:
            tot += r["n_out"] if a <= e <= b else 0
            continue
        tot += r["n_out"] * max(0.0, min(b, e) - max(a, s)) / (e - s)
    return tot


def run_probe(ctx, name: str) -> dict:
    """One fixed probe on the server as it is: the prefix cache flushed, then `concurrency` slots of
    identical-length requests (each prompt unique) for `seconds`; output tokens per second over the window
    after `warm_s`, and over four equal parts of it (their spread is the probe's own noise)."""
    from testkit.bench import loadgen

    p = probe_settings(ctx)
    path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"
    fr = ctx.client.post(path, {})
    body = ctx.client.completion_body(words(p["isl"], 1213), max_tokens=p["osl"], temperature=0, ignore_eos=True,
                                      stream=True, stream_options={"include_usage": True})
    # one request first: a server that refuses the probe's request fails it at once, not after its whole run
    one_body = {k: v for k, v in body.items() if k != "stream_options"}
    one = ctx.client.post("/v1/completions", {**one_body, "prompt": f"probe-{name} check " + body["prompt"], "stream": False,
                                              "max_tokens": 1})
    check(one.status_code == 200, f"probe {name}: the server refused the probe's request ({one.status_code}: {one.text[:160]})")
    res = loadgen.run(loadgen.LoadSpec(ctx.client.base_url, [{"path": "/v1/completions", "body": body, "stream": True}],
                                       concurrency=p["concurrency"], procs=int(ctx.hw.get("load.client_procs", 8)),
                                       out_dir=str(ctx.art_dir / f"probe.{name}"), api_key=ctx.client.api_key,
                                       deadline_s=p["seconds"], timeout=3600, sync_start=True, unique_tag=f"probe-{name}"))
    recs = res["records"]
    ok = [r for r in recs if r["ok"]]
    t0 = res["released"] or min(r["t0"] for r in recs)
    a, b = t0 + p["warm_s"], t0 + p["seconds"]
    tput = window_tokens(recs, a, b) / (b - a)
    q = (b - a) / 4
    parts = [round(window_tokens(recs, a + k * q, a + (k + 1) * q) / q, 1) for k in range(4)]
    n_in = sum(r["n_in"] or 0 for r in ok)
    out = {"method": PROBE_METHOD, "settings": p, "flush": f"{path} {fr.status_code}", "requests": len(recs),
           "ok": len(ok), "short_outputs": sum(1 for r in ok if (r["n_out"] or 0) != p["osl"]),
           "mean_prompt_tokens": round(n_in / len(ok), 1) if ok else None,
           "cached_share": round(sum(r["cached"] or 0 for r in ok) / n_in, 4) if n_in else None,
           "output_tok_per_s": round(tput, 1), "parts_tok_per_s": parts,
           "parts_spread": round((max(parts) - min(parts)) / statistics.mean(parts), 4) if min(parts) > 0 else None,
           "ttft_s": loadgen.percentiles([r["ttft"] for r in ok if r["ttft"] is not None]),
           **loadgen.stream_stats(ok)}
    check(out["ok"] == len(recs), f"probe {name}: {len(recs) - out['ok']} of {len(recs)} requests failed")
    check(out["short_outputs"] == 0, f"probe {name}: {out['short_outputs']} requests did not produce {p['osl']} tokens")
    check(tput > 0, f"probe {name}: no output in the measured window")
    check((out["cached_share"] or 0) <= 0.05, f"probe {name}: {out['cached_share']} of the prompt tokens came from the "
          "prefix cache (the probe's prompts must not share a prefix)")
    return out


def server_hourly(export: Path) -> dict | None:
    """Per full hour of the profiling phase, from the server's own counters as the load harness scraped them
    (its server metrics export): output, prompt and cached prompt tokens per second. Requests still running
    at the end count, unlike an hourly sum of finished requests' outputs."""
    if not export.is_file():
        return None
    d = json.loads(export.read_text())
    m = d.get("metrics") or {}
    rng = ((d.get("summary") or {}).get("phase_time_ranges") or {}).get("profiling") or {}
    if not rng:
        return None
    s0, s1 = rng["start_ns"], rng["end_ns"]
    hours = int((s1 - s0) // 3_600_000_000_000)

    def per_h(suffix: str) -> list[float] | None:
        key = next((k for k in m if k.endswith(":" + suffix)), None)
        if key is None or not (m[key].get("series") or []):
            return None
        tot = [0.0] * hours
        for x in m[key]["series"][0].get("timeslices") or []:
            h = int((x["start_ns"] - s0) // 3_600_000_000_000)
            if 0 <= h < hours:
                tot[h] += x.get("total") or 0.0
        return [round(v / 3600.0, 1) for v in tot]

    out = {k: per_h(k) for k in ("generation_tokens", "prompt_tokens", "prompt_tokens_cached")}
    return out if out["generation_tokens"] else None


def load_breakdown(records: list[dict]) -> dict:
    """The agent load's make-up by hour of request start (it drifts: sessions deepen, replacement sessions start
    cold) and a load-normalised prefill view: a two-term cost (uncached tokens, attention work) fitted on
    10-minute bins, without a time term, and its predicted busy share per hour (1.0 = the fit's speed). Report
    only: context and time grow together, so the fit shows how much the load explains, not that the server
    kept its speed."""
    import numpy as np
    from testkit.suites.perf_agent import _val, failed

    R = []
    for r in records:
        md = r.get("metadata") or {}
        if failed(r) or not md.get("request_start_ns") or not md.get("request_end_ns"):
            continue
        R.append({"s": md["request_start_ns"] / 1e9, "conv": md.get("conversation_id"), "turn": md.get("turn_index") or 0,
                  "depth": md.get("agent_depth") or 0, "inp": _val(r, "input_sequence_length") or 0,
                  "cr": _val(r, "usage_prompt_cache_read_tokens") or 0, "osl": _val(r, "output_sequence_length") or 0,
                  "ttft": _val(r, "time_to_first_token"), "dec": _val(r, "decode_duration")})
    if not R:
        return {}
    R.sort(key=lambda x: x["s"])
    t0 = R[0]["s"]
    hours = int((max(x["s"] for x in R) - t0) // 3600) + 1
    first: dict = {}
    for x in R:
        first.setdefault(x["conv"], x)
    fresh = {c for c, x in first.items() if x["turn"] == 0 and x["s"] - t0 > 120}
    comp = []
    for h in range(hours):
        rs = [x for x in R if int((x["s"] - t0) // 3600) == h]
        if not rs:
            continue
        itl = sorted(x["dec"] / (x["osl"] - 1) for x in rs if x["dec"] and x["osl"] > 20)
        comp.append({"hour": h, "requests": len(rs), "mean_input": round(statistics.mean(x["inp"] for x in rs)),
                     "mean_turn": round(statistics.mean(x["turn"] for x in rs), 1),
                     "replacement_share": round(sum(x["conv"] in fresh for x in rs) / len(rs), 3),
                     "subagent_share": round(sum(x["depth"] > 0 for x in rs) / len(rs), 3),
                     "cache_read_share": round(sum(x["cr"] for x in rs) / max(1, sum(x["inp"] for x in rs)), 3),
                     "mean_output": round(statistics.mean(x["osl"] for x in rs)),
                     "itl_p50_ms": round(itl[len(itl) // 2], 1) if itl else None})
    nb = hours * 6
    U, A = np.zeros(nb), np.zeros(nb)
    for x in R:
        if not x["ttft"]:
            continue
        b = int((x["s"] + x["ttft"] / 1e3 - t0) // 600)
        if 0 <= b < nb:
            n, c = x["inp"], min(x["cr"], x["inp"])
            U[b] += n - c
            A[b] += (n * n - c * c) / 2
    norm = None
    sel = np.arange(3, max(3, nb - 6))
    if len(sel) >= 4:
        X = np.stack([U / 600, A / 600], 1)
        coef = np.linalg.lstsq(X[sel], np.ones(len(sel)), rcond=None)[0]
        pred = X @ coef
        norm = {"a_s_per_token": float(coef[0]), "b_s_per_token_ctx": float(coef[1]),
                "predicted_busy_by_hour": [round(float(pred[h * 6:h * 6 + 6].mean()), 3) for h in range(hours)],
                "note": "fit on the 10-minute bins after the first 30 min and before the last hour; the last bin "
                        "misses the requests still running at the end"}
    return {"by_hour": comp, "prefill_normalised": norm}


def soak_seconds(ctx) -> tuple[float, float]:
    """(measured load, time limit of the load harness: its start-up and warm-up, then the load)."""
    duration = 60.0 if ctx.quick else float(_opt(ctx, "robust.soak_hours", 6.0)) * 3600.0
    return duration, duration + float(_opt(ctx, "perf.agent_timeout_extra_s", 14400))


def soak_budget(ctx) -> float:
    """The soak's share of the suite's wall clock: its harness's own time limit and the drain after it. Off
    the agent launch the case skips."""
    if ctx.shared.get("robust_launch") != "agent":
        return 0.0
    fill = 1800.0 if ctx.model.get("stability.soak_fill") else 0.0   # the fill's own request time limit
    return (soak_seconds(ctx)[1] + float(_opt(ctx, "lifecycle.drain_s", 120.0)) + 2 * (probe_settings(ctx)["seconds"] + 300.0)
            + fill)


@case("robust.soak", requires=("perf.agent_points",), order=1, budget=soak_budget)
def soak(ctx):
    """The C256 agent load for hours with client-ended requests mixed in: no crash, failure share within the
    gate, no leak; an identical fixed probe on the same server before the load and after its drain, the
    second's output rate within the gate of the first's. The agent load's own hourly output is reported, not
    judged: the replayed sessions deepen as the hours go, so its hours are not the same load."""
    from testkit.suites import perf_agent as pa
    from testkit.suites import stability as st

    if ctx.shared.get("robust_launch") != "agent":
        raise Skip("the soak runs on the agent load's launch: --suite robust --only robust.soak")
    point = str(_opt(ctx, "robust.soak_point", "c256"))
    specs = pa.point_specs(ctx.model.get("perf.agent_points"))
    if point not in specs:
        raise InfraError(f"robust.soak_point {point!r}: not a perf.agent point of this profile")
    conc = specs[point]["concurrency"]
    hours = float(_opt(ctx, "robust.soak_hours", 6.0))
    duration, limit = soak_seconds(ctx)
    pc, pc_how = pa.prefix_cache_state(ctx)
    ctx.rec.metric("prefix_cache", {"state": pc, "evidence": pc_how})
    if pc != "on" and not pc_how.startswith("mock build"):
        raise InfraError(f"prefix cache is {pc} ({pc_how}): the soak runs the agent load's launch (cache on)")
    home = pa.harness_home(ctx)
    pa.corpus_file(ctx, home)
    gauges = zero_gauges(ctx) + [str(g) for g in (ctx.model.get("soak.watch_gauges") or [])]
    log, log_at = _log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    # stability.soak_fill, as in stability.soak: large prefills at the start of the monitored window fill the
    # allocator's free list before the per-GPU VRAM base is taken, so the per-GPU bound is the margin alone
    # (the margin was set on a soak with this fill; an engine without a capped pool reports no pool size)
    fill_items = st._fill_items(ctx)
    if fill_items:
        st._check_soak_lengths(ctx, {"soak_fill": fill_items})
    probe_before = run_probe(ctx, "before")
    ctx.rec.metric("probe_before", probe_before)
    scope = st.vram_scope(ctx)
    ctx.rec.metric("vram_scope", scope)
    every = 5.0 if ctx.quick else 60.0
    mon = st.Monitor(ctx, every, scope).start()
    watch = Watch(ctx, every, gauges).start()
    try:
        fill = st._soak_fill(ctx, conc, fill_items) if fill_items else None
    except BaseException:
        mon.stop()
        watch.stop()
        raise
    fill_s = fill["elapsed_s"] if fill else None
    inj = Injector(ctx, float(_opt(ctx, "robust.soak_inject_share", 0.02)), 2.0 if ctx.quick else 10.0,
                   int(_opt(ctx, "lifecycle.long_prompt_tokens", 600 if ctx.quick else 8192))).start()
    art = ctx.art_dir / "soak.agent"
    argv = pa.harness_argv(ctx, home, conc, duration, art)
    env = dict(os.environ, HF_HOME=str(home / "hf-home"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", TMPDIR=pa.harness_tmpdir(ctx),
               AIPERF_HTTP_TCP_USER_TIMEOUT="900000", AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID="true")
    hlog = ctx.art_dir / "soak.harness.log"
    t_start = time.time()
    try:
        with open(hlog, "w") as fh:
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(ctx.art_dir))
            rc = pa.wait_harness(proc, hlog, limit)
    finally:
        injected = inj.stop()
        rows = mon.stop()
        watch.stop()
    (ctx.art_dir / "soak.command.txt").write_text(shlex.join(argv).replace(ctx.client.api_key or "\0", "<api-key>") + "\n")
    export = art / "profile_export.jsonl"
    if rc != 0 or not export.is_file():
        raise InfraError(f"harness exited {rc} (artifacts/soak.harness.log)")
    high = drain(ctx, zero_gauges(ctx), {}, float(_opt(ctx, "lifecycle.drain_s", 120.0)))
    probe_after = run_probe(ctx, "after")
    ctx.rec.metric("probe_after", probe_after)
    probe_ratio = round(probe_after["output_tok_per_s"] / probe_before["output_tok_per_s"], 4)
    records = pa.read_records(export)
    bad = [r for r in records if pa.failed(r)]
    share = round(len(bad) / len(records), 6) if records else None
    per_h = hourly_output(records)
    ratio = round(per_h[-1] / per_h[0], 4) if len(per_h) >= 2 and per_h[0] else None
    prof = [r for r in records if r["metadata"].get("request_start_ns")]
    t_prof = min(r["metadata"]["request_start_ns"] for r in prof) / 1e9 if prof else t_start
    growth = {g: gauge_growth(watch.rows, g, t_prof) for g in gauges}
    fatal = fatal_lines(ctx, log, log_at)
    ctx.artifact("soak.monitor.jsonl", rows)
    ctx.artifact("soak.gauges.jsonl", watch.rows)
    ctx.rec.metric("point", {"name": point, "concurrency": conc, "hours": hours})
    ctx.rec.metric("requests", len(records))
    ctx.rec.metric("failed", len(bad))
    ctx.rec.metric("failed_share", share)
    ctx.rec.metric("first_errors", [r.get("error") for r in bad[:3]])
    ctx.rec.metric("output_tok_per_s_by_hour", per_h)
    ctx.rec.metric("last_over_first_hour", ratio)
    ctx.rec.metric("server_by_hour", server_hourly(art / "server_metrics_export.json"))
    ctx.rec.metric("load_breakdown", load_breakdown(records))
    ctx.rec.metric("probe_after_over_before", probe_ratio)
    ctx.rec.metric("injected", injected)
    ctx.rec.metric("gauge_growth", growth)
    ctx.rec.metric("gauges_after_drain", high)
    ctx.rec.metric("unhealthy_samples", watch.unhealthy[:10])
    ctx.rec.metric("worker_processes_seen", sorted(watch.workers))
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    ctx.rec.metric("startup_log_lines", startup_lines(log, log_at, ctx.model.get("lifecycle.startup_log") or []))
    check(records, "the harness measured no request")
    check(not watch.unhealthy, f"/health not 200 in {len(watch.unhealthy)} samples, first {watch.unhealthy[:1]}")
    check(len(watch.workers) <= 1, f"worker process count changed: {sorted(watch.workers)}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    check(not high, f"gauges not back after the load: {high}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    ctx.rec.gate("robust_fail_share_max", share, metric="failed_share")
    if not ctx.quick:   # a load that ended early must not pass unjudged
        check(len(per_h) >= int(hours) - 1 and (ratio is not None or hours < 2),
              f"{len(per_h)} full hour(s) of load measured of {hours:g}: the load ended early")
    ctx.rec.gate("robust_probe_after_before_min", probe_ratio, metric="probe_after_over_before")
    for g, v in growth.items():
        if v and v["hours"] >= 2:
            ctx.rec.gate("robust_gauge_excess_max", v["excess"], metric=f"{g} hourly minimum growth")
    st._gate_trend(ctx, rows, "rss_mib", "rss_slope_mib_per_h_max", "MiB", 256.0)
    if scope["mode"] == "not_applicable":
        ctx.rec.metric("vram_gate", "not_applicable")
    elif ctx.model.get("stability.vram_gate") == "per_gpu_bound":
        st._gate_vram_per_gpu(ctx, rows, fill_s)
    else:
        st._gate_trend(ctx, rows, "vram_mib", "vram_slope_mib_per_h_max", "MiB", 256.0)
    st._gate_trend(ctx, rows, "fds", "fd_slope_per_h_max", "fds", 64.0)


# ---------------------------------------------------------------------------
# robust.thresholds

# Words the code-word prompts hide; none is in the filler vocabulary of words(), each is one plain word.
CODE_WORDS = ("anchor bishop candle dolphin eagle feather garnet hammock igloo jasmine kettle lemon mosaic nutmeg "
              "otter pepper quill raven saddle tulip umbrella violin willow yarrow zebra almond basalt cactus "
              "domino easel fjord gondola").split()
THRESHOLD_KINDS = ("tokens", "batch", "limit")
THRESHOLD_HEAD = "Remember the code word: {w}.\n"
THRESHOLD_TAIL = "\nWhat was the code word? The code word is"


def threshold_items(ctx) -> list[dict]:
    """[[robust.thresholds]] of the model profile, checked: name, kind (tokens: prompt lengths T-1, T, T+1;
    batch: B-1, B, B+1 requests of 512 tokens at once; limit: T is the longest prompt the server accepts,
    T-1 and T accepted and T+1 refused with a 4xx), at (T or B), where (the code that switches there), n
    (prompts per length, default 8; limit 1). Every reply of tokens and batch must read back its code word;
    a limit reply is only required to be accepted, since the context may leave it no room."""
    raw = ctx.model.get("robust.thresholds") or []
    out = []
    for it in raw:
        kind, at = it.get("kind"), it.get("at")
        if kind not in THRESHOLD_KINDS or not isinstance(at, int) or at < 2 or not it.get("name"):
            raise InfraError(f"robust.thresholds entry {it!r}: name, kind ({' | '.join(THRESHOLD_KINDS)}) and at >= 2")
        n = int(it.get("n", 1 if kind == "limit" else 8))
        out.append({"name": str(it["name"]), "kind": kind, "at": at, "where": str(it.get("where", "")),
                    "n": ctx.n(n, min(n, 2))})
    return out


def code_word_prompt(head: list[int], filler: list[int], tail: list[int], length: int) -> list[int]:
    """Token ids of exactly `length`: the head (which holds the word), filler, the tail (the question)."""
    k = length - len(head) - len(tail)
    if k < 0 or k > len(filler):
        raise InfraError(f"robust.thresholds: cannot build a {length}-token prompt ({len(head)} + {len(filler)} + "
                         f"{len(tail)} available)")
    return head + filler[:k] + tail


def answered(text: str | None, word: str) -> bool:
    """The reply starts with the code word (case, spaces and punctuation aside)."""
    if not text:
        return False
    first = re.findall(r"[A-Za-z]+", text)
    return bool(first) and first[0].lower() == word


def _threshold_filler(ctx, need: int, seed: int) -> list[int]:
    ids: list[int] = []
    part = 0
    while len(ids) < need:
        ids += ctx.client.tokenize(" " + words(min(need - len(ids) + 64, 262144), seed * 1000 + part))
        part += 1
    return ids[:need]


def _threshold_send(ctx, prompt: list[int]) -> dict:
    from testkit.client import HTTPStatus

    c = ctx.new_client(timeout=max(ctx.client.timeout or 600, 1800))
    t0 = time.monotonic()
    try:
        d = c.completion(prompt, max_tokens=16, temperature=0)
        return {"status": 200, "text": (d.get("choices") or [{}])[0].get("text"), "s": round(time.monotonic() - t0, 2)}
    except HTTPStatus as e:
        return {"status": e.status, "text": None, "error": e.body[:200], "s": round(time.monotonic() - t0, 2)}
    except Exception as e:  # noqa: BLE001 - a dropped connection is a result too
        return {"status": 0, "text": None, "error": f"{type(e).__name__}: {e}"[:200], "s": round(time.monotonic() - t0, 2)}
    finally:
        c.close()


@case("robust.thresholds", requires=("robust.thresholds",), order=3)
def thresholds(ctx):
    """Inputs on both sides of each length or batch threshold the profile lists (the code switches path there):
    a code word hidden at the start of an exact-length prompt must come back, every time; the context limit is
    refused cleanly one token past it; the server stays up with no fatal log line. A miss is checked against the
    reference's answer to the same prompt (recorded by its own run): 'reference also wrong' is reported, the
    case still fails."""
    from concurrent.futures import ThreadPoolExecutor

    items = threshold_items(ctx)
    log, log_at = _log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    seed = int(ctx.options.get("robust.seed", 20261215))
    rows: list[dict] = []
    k = 0
    for it in items:
        sizes = [it["at"] - 1, it["at"], it["at"] + 1]
        length = 512 if it["kind"] == "batch" else None
        filler = _threshold_filler(ctx, (max(sizes) if length is None else length) + 64, seed + k)
        tail = ctx.client.tokenize(THRESHOLD_TAIL)
        for size in sizes:
            n = it["n"] if it["kind"] != "batch" else size
            prompts = []
            for i in range(n):
                w = CODE_WORDS[(k + i) % len(CODE_WORDS)]
                head = ctx.client.tokenize(THRESHOLD_HEAD.format(w=w))
                prompts.append((w, code_word_prompt(head, filler, tail, size if length is None else length)))
            if it["kind"] == "batch":
                with ThreadPoolExecutor(max_workers=size) as ex:
                    res = list(ex.map(lambda p: _threshold_send(ctx, p[1]), prompts))
            else:
                res = [_threshold_send(ctx, p) for _, p in prompts]
            for i, ((w, p), r) in enumerate(zip(prompts, res)):
                # limit: T-1 and T are accepted (the reply may be cut short by the context), T+1 is refused
                expect = ("answer" if it["kind"] != "limit" else "refused" if size == it["at"] + 1 else "accepted")
                ok = {"refused": 400 <= r["status"] < 500, "accepted": r["status"] == 200,
                      "answer": r["status"] == 200 and answered(r["text"], w)}[expect]
                rows.append({"item": it["name"], "kind": it["kind"], "size": size, "i": i, "word": w,
                             "tokens": len(p), "status": r["status"], "text": r["text"], "s": r["s"],
                             "error": r.get("error"), "expect": expect, "ok": ok})
            ctx.check_budget()
        k += 1
    key = lambda r: f"{r['item']}:{r['size']}:{r['i']}"  # noqa: E731
    miss = [r for r in rows if not r["ok"]]
    answers = {key(r): r["ok"] for r in rows if r["expect"] == "answer"}
    # the reference's answers to the same prompts (its own baseline run of this case)
    ref = None
    if ctx.mode not in ("baseline", "prewarm"):
        refs = ctx.baselines.all("robust.thresholds", "answers")
        if refs:
            ref = {"engine": refs[0]["provenance"]["engine"], "answers": ctx.baselines.artifact(refs[0])}
    for r in miss:
        if ref is not None and r["expect"] == "answer":
            seen = ref["answers"].get(key(r))
            r["reference"] = ("reference also wrong" if seen is False else "reference right" if seen
                              else "not in the reference")
    # the same prompts at B-1, B, B+1 at once: identical greedy output is required of a bitwise-deterministic
    # model; for the others the prompts whose output changed are only reported
    batch_same, batch_changed = {}, {}
    for it in (x for x in items if x["kind"] == "batch"):
        by_i: dict = {}
        for r in rows:
            if r["item"] == it["name"] and r["i"] < it["at"] - 1:
                by_i.setdefault(r["i"], set()).add(r["text"])
        batch_changed[it["name"]] = sorted(i for i, t in by_i.items() if len(t) > 1)
        if ctx.model.get("model.bitwise_deterministic"):
            batch_same[it["name"]] = not batch_changed[it["name"]]
    fatal = fatal_lines(ctx, log, log_at)
    ctx.rec.metric("items", items)
    ctx.rec.metric("by_size", {f"{it['name']}@{s}": [sum(1 for r in rows if r["item"] == it["name"] and r["size"] == s and r["ok"]),
                                                     sum(1 for r in rows if r["item"] == it["name"] and r["size"] == s)]
                               for it in items for s in dict.fromkeys(r["size"] for r in rows if r["item"] == it["name"])})
    ctx.rec.metric("misses", [{x: r.get(x) for x in ("item", "size", "i", "word", "status", "text", "error", "reference")}
                              for r in miss[:20]])
    ctx.rec.metric("batch_identical", batch_same)
    ctx.rec.metric("batch_changed_prompts", batch_changed)
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    ctx.artifact("thresholds.jsonl", rows)
    acc = sum(answers.values()) / len(answers) if answers else None
    ctx.emit_baseline("answers", acc if acc is not None else 0.0, n=len(answers), artifact_obj=answers, keep_on_fail=True)
    check(not miss, "; ".join(f"{r['item']} at {r['size']}: {dict(refused='not refused', accepted='not accepted').get(r['expect'], 'wrong')} "
                              f"(status {r['status']}, {str(r['text'] or r.get('error'))[:40]!r})"
                              + (f", {r['reference']}" if r.get("reference") else "") for r in miss[:5]))
    check(all(batch_same.values()), f"greedy output changed with the batch size: {[k for k, v in batch_same.items() if not v]}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    ctx.rec.gate("answer_rate", acc, op=">=", threshold=1.0, source="every answer, no tolerance")


# ---------------------------------------------------------------------------
# robust.pairs

# Request-level features, each on or off in a request. Pairs never put together (one excludes the other).
PAIR_FEATURES = ("stream", "logprobs", "n2", "stop", "json_schema", "tools", "image", "long", "prefix", "thinking")
PAIR_EXCLUDED = {frozenset(("json_schema", "tools")), frozenset(("stop", "json_schema")), frozenset(("stop", "tools"))}
PAIRS_MAX_LAUNCHES = 4


def _allowed(row: dict) -> bool:
    on = {f for f, v in row.items() if v}
    return not any(p <= on for p in PAIR_EXCLUDED)


def pairwise(factors: list[str], excluded=PAIR_EXCLUDED, cap: int = 64) -> list[dict]:
    """Rows of on / off values over `factors` such that every pair of factors takes every pair of values at least
    once (pairs a row may not hold, by `excluded`, are not required). Deterministic greedy construction."""
    def allowed(row):
        on = {f for f, v in row.items() if v}
        return not any(p <= on for p in excluded)

    need = set()
    for i, a in enumerate(factors):
        for b in factors[i + 1:]:
            for va in (False, True):
                for vb in (False, True):
                    if va and vb and frozenset((a, b)) in excluded:
                        continue
                    need.add((a, va, b, vb))
    rows: list[dict] = []
    while need and len(rows) < cap:
        # start from the first uncovered pair, then set each other factor to the value covering the most
        a, va, b, vb = min(need, key=lambda t: (factors.index(t[0]), factors.index(t[2]), t[1], t[3]))
        row = {a: va, b: vb}
        for f in factors:
            if f in row:
                continue
            best = None
            for v in (True, False):
                trial = {**row, f: v}
                if not allowed(trial):
                    continue
                gain = sum(1 for (x, vx, y, vy) in need
                           if (x == f and vx == v and trial.get(y) == vy) or (y == f and vy == v and trial.get(x) == vx))
                if best is None or gain > best[0]:
                    best = (gain, v)
            row[f] = best[1] if best else False
        covered = {(x, vx, y, vy) for (x, vx, y, vy) in need if row[x] == vx and row[y] == vy}
        if not covered:
            raise InfraError(f"pairwise: no row covers {a}={va}, {b}={vb}")
        need -= covered
        rows.append({f: row[f] for f in factors})
    if need:
        raise InfraError(f"pairwise: {len(need)} pairs not covered in {cap} rows")
    return rows


def pair_factors(ctx) -> list[str]:
    """The request-level features this model's profile claims, minus robust.pairs.skip."""
    skip = set(ctx.model.get("robust.pairs.skip") or [])
    have = {"stream": True, "logprobs": True, "n2": True, "stop": True, "long": True, "prefix": True,
            "json_schema": ctx.has("structured:json_schema"), "tools": ctx.has("tools"),
            "image": bool(ctx.model.get("model.vision")),
            "thinking": bool(ctx.model.get("model.reasoning.toggle"))}
    unknown = skip - set(PAIR_FEATURES)
    if unknown:
        raise InfraError(f"robust.pairs.skip: unknown features {sorted(unknown)} (known: {', '.join(PAIR_FEATURES)})")
    return [f for f in PAIR_FEATURES if have[f] and f not in skip]


def pair_launches(ctx) -> list[str]:
    """[robust.pairs] launches: the launches (of [robust.launches], or "agent" / "default") the case runs on, one
    run each, at most four."""
    names = [str(x) for x in (ctx.model.get("robust.pairs.launches") or [])]
    bad = [x for x in names if x not in ("default", "agent") and not ctx.model.get(f"robust.launches.{x}")]
    if bad:
        raise InfraError(f"robust.pairs.launches: {bad} is neither default, agent nor a [robust.launches.NAME]")
    if len(names) > PAIRS_MAX_LAUNCHES:
        raise InfraError(f"robust.pairs.launches: {len(names)} launches, at most {PAIRS_MAX_LAUNCHES} (pick the "
                         "combinations of launch switches by pairwise cover)")
    return names


def _pair_body(ctx, row: dict, i: int, image: dict | None) -> tuple[dict, dict]:
    """The chat body of one prompt of a combination, and what its reply must satisfy."""
    from testkit.suites import api
    from testkit.suites.common import image_content, thinking_kwargs

    start = 100 + 37 * i
    expect: dict = {"n": 2 if row.get("n2") else 1}
    kw: dict = {"temperature": 0}
    if row.get("tools"):
        task = f"What is the weather like in {('Paris', 'Oslo', 'Lima', 'Hanoi')[i % 4]} today? Use celsius."
        kw.update(tools=[api.WEATHER_TOOL], tool_choice="required")
        expect["tools"] = True
    elif row.get("json_schema"):
        task = f"Invent a fictional person #{i}. Give name, age and city as JSON."
        kw["response_format"] = {"type": "json_schema",
                                 "json_schema": {"name": "person", "schema": api.PERSON_SCHEMA, "strict": True}}
        expect["json"] = True
    else:
        task = f"Count from {start} to {start + 30}, separated by commas, and nothing else."
    if row.get("stop"):
        kw["stop"] = [str(start + 12)]
        expect["stop"] = str(start + 12)
    if row.get("long"):
        n = int(ctx.model.get("robust.pairs.long_tokens") or ctx.model.get("lifecycle.long_prompt_tokens") or 6000)
        task = "Background notes (not needed for the task):\n" + words(n, 7700 + i) + "\n\nTask: " + task
    content = image_content(task, image) if row.get("image") and image else task
    if row.get("logprobs"):
        kw.update(logprobs=True, top_logprobs=min(3, int(ctx.model.get("features.max_top_logprobs") or 3)))
        expect["logprobs"] = True
    if row.get("n2"):
        kw["n"] = 2
    think = thinking_kwargs(ctx, bool(row.get("thinking")))
    kw.update(think)
    kw["max_tokens"] = int(ctx.model.get("robust.pairs.think_max_tokens") or 2048) if row.get("thinking") else \
        max(160, int(ctx.model.get("api.content_max_tokens", 0) or 0) if expect.get("json") or expect.get("tools") else 160)
    if row.get("stream"):
        kw["stream_options"] = {"include_usage": True}
    body = ctx.client.chat_body([{"role": "user", "content": content}], stream=True if row.get("stream") else None, **kw)
    return body, expect


def assemble_stream(chunks: list[dict]) -> dict:
    """A streamed chat reply put back together as the non-streamed shape (choices by index, usage)."""
    by: dict = {}
    usage = None
    for c in chunks:
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices") or []:
            slot = by.setdefault(ch.get("index", 0), {"message": {"content": "", "reasoning_content": ""},
                                                      "finish_reason": None, "tool_calls": {}, "lp": []})
            d = ch.get("delta") or {}
            slot["message"]["content"] += d.get("content") or ""
            slot["message"]["reasoning_content"] += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                t = slot["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
                t["id"] = tc.get("id") or t["id"]
                fn = tc.get("function") or {}
                t["function"]["name"] += fn.get("name") or ""
                t["function"]["arguments"] += fn.get("arguments") or ""
            if ch.get("logprobs") and (ch["logprobs"].get("content") is not None):
                slot["lp"] += ch["logprobs"]["content"]
                slot["has_lp"] = True
            slot["finish_reason"] = ch.get("finish_reason") or slot["finish_reason"]
    choices = []
    for k in sorted(by):
        s = by[k]
        msg = dict(s["message"])
        if s["tool_calls"]:
            msg["tool_calls"] = [s["tool_calls"][j] for j in sorted(s["tool_calls"])]
        ch = {"index": k, "message": msg, "finish_reason": s["finish_reason"]}
        if s.get("has_lp"):
            ch["logprobs"] = {"content": s["lp"]}
        choices.append(ch)
    return {"choices": choices, "usage": usage}


def pair_contract(d: dict, expect: dict) -> list[str]:
    """What one reply breaks of its own features' contract (empty: none). A reply cut by max_tokens is not
    judged on its JSON or tool call."""
    from testkit.suites import api

    errs = []
    ch = d.get("choices") or []
    if len(ch) != expect["n"]:
        errs.append(f"{len(ch)} choices, asked {expect['n']}")
    n_lp = 0
    for c in ch:
        msg = c.get("message") or {}
        fin = c.get("finish_reason")
        text = msg.get("content") or ""
        if fin not in ("stop", "length", "tool_calls"):
            errs.append(f"choice {c.get('index')}: finish_reason {fin!r}")
        if expect.get("stop") and expect["stop"] in text:
            errs.append(f"choice {c.get('index')}: stop string {expect['stop']!r} in the text")
        if expect.get("json") and fin != "length":
            e = api._check_person(text)
            if e:
                errs.append(f"choice {c.get('index')}: {e}")
        if expect.get("tools") and fin != "length":
            calls = msg.get("tool_calls") or []
            if not calls:
                errs.append(f"choice {c.get('index')}: no tool call with tool_choice required")
            for t in calls:
                e = api._valid_call(t, [api.WEATHER_TOOL])
                if e:
                    errs.append(f"choice {c.get('index')}: {e}")
        if expect.get("logprobs"):
            lp = (c.get("logprobs") or {}).get("content")
            if not isinstance(lp, list):
                errs.append(f"choice {c.get('index')}: no logprobs")
            else:
                n_lp += len(lp)
                if any((e.get("logprob") or 0) > 1e-6 for e in lp):
                    errs.append(f"choice {c.get('index')}: a logprob above 0")
    usage = d.get("usage") or {}
    if expect.get("logprobs") and not any("logprobs" in e for e in errs) and usage.get("completion_tokens") is not None \
            and not expect.get("tools") and n_lp != usage["completion_tokens"]:
        errs.append(f"{n_lp} logprob entries for {usage['completion_tokens']} completion tokens")
    return errs


def _pair_send(ctx, body: dict) -> dict:
    from testkit.client import HTTPStatus

    try:
        if body.get("stream"):
            s = ctx.client.stream("/v1/chat/completions", body)
            if s.status != 200 or not s.done or s.error is not None:
                return {"error": f"HTTP {s.status} done={s.done} err={s.error} {(s.body or b'')[:120]!r}"}
            return {"reply": assemble_stream(s.data_json())}
        return {"reply": ctx.client.post_json("/v1/chat/completions", body)}
    except HTTPStatus as e:
        return {"error": f"HTTP {e.status}: {e.body[:160]}"}
    except Exception as e:  # noqa: BLE001 - a dropped connection is a result too
        return {"error": f"{type(e).__name__}: {e}"[:200]}


@case("robust.pairs", order=4)
def pairs(ctx):
    """Request features in pairs: every pair of on / off values of the features the profile claims (streaming,
    logprobs, n=2, stop strings, json_schema, tool calls, images, long prompts, a prefix hit, thinking) appears in
    at least one combination of a pairwise cover; each combination sends `robust.pairs.prompts` (4) prompts.
    Every reply must keep its own features' contract (choices, finish, stop string absent, JSON and tool calls
    that parse, one logprob per completion token), the server stays up and logs no fatal line."""
    from testkit.suites.common import vision_images

    factors = pair_factors(ctx)
    pair_launches(ctx)   # checked here so a profile with too many launches fails in the mock gate
    rows = pairwise(factors)
    per = ctx.n(int(ctx.options.get("robust.pairs.prompts", ctx.model.get("robust.pairs.prompts") or 4)), 2)
    images = vision_images(ctx, per) if "image" in factors else []
    log, log_at = _log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    out, bad = [], []
    for r_i, row in enumerate(rows):
        for i in range(per):
            body, expect = _pair_body(ctx, row, r_i * per + i, images[i % len(images)] if images else None)
            if row.get("prefix"):
                _pair_send(ctx, dict(body))   # the first send fills the cache; the judged one hits it
            res = _pair_send(ctx, body)
            errs = [res["error"]] if "error" in res else pair_contract(res["reply"], expect)
            usage = (res.get("reply") or {}).get("usage") or {}
            rec = {"combo": r_i, "on": sorted(f for f, v in row.items() if v), "i": i, "errors": errs,
                   "finish": [c.get("finish_reason") for c in (res.get("reply") or {}).get("choices") or []],
                   "cached_tokens": ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))}
            out.append(rec)
            if errs:
                bad.append(rec)
        ctx.check_budget()
    fatal = fatal_lines(ctx, log, log_at)
    truncated = sum(1 for r in out if "length" in r["finish"])
    ctx.rec.metric("factors", factors)
    ctx.rec.metric("combinations", [sorted(f for f, v in row.items() if v) for row in rows])
    ctx.rec.metric("requests", len(out))
    ctx.rec.metric("cut_by_max_tokens", truncated)
    ctx.rec.metric("failed", [{k: r[k] for k in ("combo", "on", "i", "errors")} for r in bad[:20]])
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    ctx.artifact("pairs.jsonl", out)
    check(not bad, "; ".join(f"[{'+'.join(r['on']) or 'plain'}] {r['errors'][0][:100]}" for r in bad[:5])
          + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""))
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
