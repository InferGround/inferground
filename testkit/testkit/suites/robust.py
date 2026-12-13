"""robust: the release robustness gates.

- robust.lifecycle: the server is pushed past its running limit and requests are ended by the client at
  each stage of their life (still queued, admitted but not yet prefilled, mid prefill, mid decode, at the
  response headers, by a client timeout, cancelled then sent again, and mid speculative verify on a model
  that drafts). Pass: the server stays healthy with no restart, the requests nobody ended finish with the
  same greedy output as without the injection, the in-flight / lock / pin gauges return to zero, and the
  server log holds no panic, identity-check failure or device error.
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

    try:
        if timeout_s is not None:
            await asyncio.wait_for(run(), timeout_s)
        else:
            await run()
    except asyncio.TimeoutError:
        rec["ended_by_client"] = True
    except (httpx.HTTPError, OSError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
    rec["elapsed_s"] = round(time.monotonic() - t0, 3)
    return rec


async def abort_one(base: str, headers: dict, path: str, body: dict, *, after_chunks: int,
                    wait_s: float = 0.0, read_timeout: float = 600.0) -> dict:
    """Send a streamed request and end it with /abort_request (its response id) `wait_s` after that many data
    events; the stream stays open to its end. Returns what the client saw, with "aborted" as the server answered it."""
    rec = {"status": None, "first_s": None, "chunks": 0, "ended_by_client": False, "done": False, "text": "",
           "finish": None, "error": None, "usage": None, "aborted": None}
    t0 = time.monotonic()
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
        "point_counters": {"abort": "inferground:aborted_requests_total",
                           **(ctx.model.get("lifecycle.point_counters") or {})},
        "queue_gauge": bool(_opt(ctx, "lifecycle.queue_gauge", True)),
        "spec": spec not in ("", "none"),
        "resend": bool(ctx.shared.get("robust_cache_on")),
    }


def _completion(ctx, prompt: str, max_tokens: int) -> dict:
    return {"model": ctx.served_name, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True}


async def _lifecycle(ctx, conf: dict, conc: int, counters_before: dict, watch: Watch) -> dict:
    base = ctx.client.base_url
    headers = {"Authorization": f"Bearer {ctx.client.api_key}"} if ctx.client.api_key else {}
    P = "/v1/completions"
    rng = random.Random(20261210)
    out: dict = {"points": {}, "controls": []}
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
        counter = conf["point_counters"].get(p)
        c0 = metric_value(scrape(ctx.client) or {}, counter) or 0.0 if counter else None
        recs, landed, by_counter, rounds = [], 0, None, 0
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
        await controls(p)
    out["skipped_points"] = {p: ("no prefix cache in this launch" if p == "resend" else "no speculative decoding")
                             for p in skipped}
    held = sorted(r["inferground:num_running_reqs"] for r in watch.rows
                  if r["t"] >= held_from and r.get("inferground:num_running_reqs") is not None)
    # how steady the load was (running requests, sampled every second; low during the unstarted point)
    out["load_running"] = {k: held[int(len(held) * q)] for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))} \
        if held else None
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
    ctx.rec.metric("skipped_points", res["skipped_points"])
    ctx.rec.metric("estimates", res["estimates"])
    ctx.rec.metric("overload", res["overload"])
    ctx.rec.metric("load_running", res["load_running"])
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


@case("robust.soak", requires=("perf.agent_points",), order=1)
def soak(ctx):
    """The C256 agent load for hours with client-ended requests mixed in: no crash, failure share within the
    gate, no leak, the last hour's output rate within the gate of the first hour's."""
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
    duration = 60.0 if ctx.quick else hours * 3600.0
    pc, pc_how = pa.prefix_cache_state(ctx)
    ctx.rec.metric("prefix_cache", {"state": pc, "evidence": pc_how})
    if pc != "on" and not pc_how.startswith("mock build"):
        raise InfraError(f"prefix cache is {pc} ({pc_how}): the soak runs the agent load's launch (cache on)")
    home = pa.harness_home(ctx)
    pa.corpus_file(ctx, home)
    gauges = zero_gauges(ctx) + [str(g) for g in (ctx.model.get("soak.watch_gauges") or [])]
    log, log_at = _log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    scope = st.vram_scope(ctx)
    ctx.rec.metric("vram_scope", scope)
    every = 5.0 if ctx.quick else 60.0
    mon = st.Monitor(ctx, every, scope).start()
    watch = Watch(ctx, every, gauges).start()
    inj = Injector(ctx, float(_opt(ctx, "robust.soak_inject_share", 0.02)), 2.0 if ctx.quick else 10.0,
                   int(_opt(ctx, "lifecycle.long_prompt_tokens", 600 if ctx.quick else 8192))).start()
    art = ctx.art_dir / "soak.agent"
    argv = pa.harness_argv(ctx, home, conc, duration, art)
    env = dict(os.environ, HF_HOME=str(home / "hf-home"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", TMPDIR=os.environ.get("TMPDIR", str(ctx.art_dir)),
               AIPERF_HTTP_TCP_USER_TIMEOUT="900000", AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID="true")
    hlog = ctx.art_dir / "soak.harness.log"
    t_start = time.time()
    try:
        with open(hlog, "w") as fh:
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(ctx.art_dir))
            rc = pa.wait_harness(proc, hlog, duration + float(_opt(ctx, "perf.agent_timeout_extra_s", 14400)))
    finally:
        injected = inj.stop()
        rows = mon.stop()
        watch.stop()
    (ctx.art_dir / "soak.command.txt").write_text(shlex.join(argv).replace(ctx.client.api_key or "\0", "<api-key>") + "\n")
    export = art / "profile_export.jsonl"
    if rc != 0 or not export.is_file():
        raise InfraError(f"harness exited {rc} (artifacts/soak.harness.log)")
    high = drain(ctx, zero_gauges(ctx), {}, float(_opt(ctx, "lifecycle.drain_s", 120.0)))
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
    if ratio is None:
        ctx.rec.note(f"throughput by hour not judged: {len(per_h)} full hour(s) measured")
    else:
        ctx.rec.gate("robust_tput_last_first_min", ratio, metric="last_over_first_hour")
    for g, v in growth.items():
        if v and v["hours"] >= 2:
            ctx.rec.gate("robust_gauge_excess_max", v["excess"], metric=f"{g} hourly minimum growth")
    st._gate_trend(ctx, rows, "rss_mib", "rss_slope_mib_per_h_max", "MiB", 256.0)
    if scope["mode"] == "not_applicable":
        ctx.rec.metric("vram_gate", "not_applicable")
    elif ctx.model.get("stability.vram_gate") == "per_gpu_bound":
        st._gate_vram_per_gpu(ctx, rows, None)
    else:
        st._gate_trend(ctx, rows, "vram_mib", "vram_slope_mib_per_h_max", "MiB", 256.0)
    st._gate_trend(ctx, rows, "fds", "fd_slope_per_h_max", "fds", 64.0)
