"""Multi-process closed-loop load generator.

``P`` worker processes each run ``C / P`` asyncio request slots. Slots pull the
next work item from a shared counter, so the load is one closed loop of ``C``
concurrent requests regardless of ``P``. Each worker appends one JSON record
per request to its own JSONL file; the parent merges them.

The per-request measurement (TTFT, ITL, output tokens from usage) follows
SGLang ``bench_serving`` (python/sglang/benchmark, Apache-2.0); the
multi-process fan-out keeps the client from ever being the bottleneck.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from testkit.client import split_headers


@dataclass
class LoadSpec:
    base_url: str
    items: list            # [{"path", "body", "stream", "disconnect_after"?, "kind"?}]
    concurrency: int
    procs: int
    out_dir: str
    api_key: str | None = None
    total: int | None = None        # number of requests; None = len(items)
    deadline_s: float | None = None # time-bounded mode: cycle items until deadline
    timeout: float = 3600.0
    rate: float | None = None       # optional open-loop request rate (req/s) across all procs
    aggregate: bool = False         # long soaks: keep per-kind counters instead of per-request records
    # Synchronised start (perf.official, aligned with SGLang bench_serving on 2026-11-19): every worker
    # is up with its HTTP client before any request goes out; elapsed_s then runs from that release
    # to the last request's end instead of from process spawn to process join.
    sync_start: bool = False
    # Soak: after a 503 / 429 the slot waits before its next request (the server's Retry-After,
    # else exponential in the slot's consecutive rejections with full jitter) instead of
    # resubmitting at once; each record carries the wait as backoff_s.
    backoff_503: bool = False
    # perf.mix: with deadline_s, the requests still in flight at the deadline get drain_s more
    # seconds; then they are cut (record "cut": True, not ok, no output count).
    drain_s: float | None = None
    # robust.soak probe: every request's text prompt starts with a hash of "<tag> <request index>", so no two
    # requests share a prefix (none is served from the prefix cache) while the items stay one body
    unique_tag: str | None = None


BACKOFF_BASE_S = 0.25
BACKOFF_CAP_S = 30.0
RETRY_AFTER_CAP_S = 60.0


def backoff_delay(retry_after, attempt: int, rng: random.Random) -> float:
    """Seconds a slot waits after its attempt-th consecutive 503 / 429 (attempt >= 0)."""
    if retry_after:
        try:
            ra = min(RETRY_AFTER_CAP_S, max(0.0, float(retry_after)))
            return ra * rng.uniform(1.0, 1.2)  # spread the slots a server sent the same value to
        except ValueError:
            pass  # an HTTP-date: fall back to the exponential wait
    return rng.uniform(0.0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** attempt))


def _unique_head(tag: str, i: int) -> str:
    """A prompt head no other request of the run shares from its first character on."""
    return hashlib.sha256(f"{tag} {i}".encode()).hexdigest()[:24] + f" [{tag} {i}] "


def _headers(api_key):
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def _blank(item: dict, idx: int) -> dict:
    return {"i": idx, "kind": item.get("kind", ""), "status": 0, "ok": False, "err": None,
            "t0": time.time(), "ttft": None, "latency": None, "n_out": None, "n_in": None,
            "finish": None, "itl": [], "events": 0, "cached": None, "disconnected": False, "text_len": 0,
            "retry_after": None, "n_out_source": None}


async def _one(client: httpx.AsyncClient, item: dict, idx: int, api_key) -> dict:
    rec = _blank(item, idx)
    t0 = time.monotonic()
    stream = item.get("stream", False)
    stop_after = item.get("disconnect_after")
    body, routed = split_headers(item["body"])
    try:
        if not stream:
            r = await client.post(item["path"], content=json.dumps(body).encode(), headers={**_headers(api_key), **routed})
            rec["status"] = r.status_code
            if r.status_code == 200:
                d = r.json()
                u = d.get("usage") or {}
                rec["n_out"] = u.get("completion_tokens")
                rec["n_in"] = u.get("prompt_tokens")
                rec["cached"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                ch = (d.get("choices") or [{}])[0]
                rec["finish"] = ch.get("finish_reason")
                msg = ch.get("message") or {}
                rec["text_len"] = len((msg.get("content") or "") + (msg.get("reasoning_content") or msg.get("reasoning") or "") + (ch.get("text") or ""))
                if item.get("keep_text"):
                    # vLLM names the reasoning field "reasoning", SGLang / InferGround "reasoning_content".
                    rec["text"] = (msg.get("reasoning_content") or msg.get("reasoning") or "") + "\x00" + (msg.get("content") or ch.get("text") or "")
                    if item.get("keep_logprobs"):
                        rec["logprobs"] = ch.get("logprobs")
                    if msg.get("tool_calls"):
                        rec["tool_calls"] = msg["tool_calls"]
                rec["ok"] = True
            else:
                rec["err"] = r.text[:300]
                rec["retry_after"] = r.headers.get("retry-after")
        else:
            async with client.stream("POST", item["path"], content=json.dumps(body).encode(),
                                     headers={**_headers(api_key), **routed}) as r:
                rec["status"] = r.status_code
                if r.status_code != 200:
                    rec["err"] = (await r.aread())[:300].decode("utf-8", "replace")
                    rec["retry_after"] = r.headers.get("retry-after")
                else:
                    buf = b""
                    last = None
                    events = 0
                    pieces = 0  # content-bearing chunks: the output count when the stream has no usage
                    done = False
                    async for chunk in r.aiter_raw():
                        buf += chunk
                        while b"\n\n" in buf:
                            raw, buf = buf.split(b"\n\n", 1)
                            data = b"".join(line[5:].lstrip() for line in raw.split(b"\n") if line.startswith(b"data:"))
                            if not data:
                                continue
                            if data.strip() == b"[DONE]":
                                done = True
                                continue
                            d = json.loads(data)
                            now = time.monotonic()
                            if d.get("usage"):
                                u = d["usage"]
                                rec["n_out"] = u.get("completion_tokens")
                                rec["n_in"] = u.get("prompt_tokens")
                                rec["cached"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                            for ch in d.get("choices") or []:
                                delta = ch.get("delta") or {}
                                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "") + (ch.get("text") or "")
                                if piece or delta.get("tool_calls"):
                                    if rec["ttft"] is None:
                                        rec["ttft"] = now - t0
                                    elif last is not None:
                                        rec["itl"].append(now - last)
                                    last = now
                                    pieces += 1
                                    rec["events"] = pieces
                                    rec["text_len"] += len(piece)
                                if ch.get("finish_reason"):
                                    rec["finish"] = ch["finish_reason"]
                            events += 1
                            if stop_after is not None and events >= stop_after:
                                rec["disconnected"] = True
                                break
                        if rec["disconnected"]:
                            break
                    rec["ok"] = done or rec["disconnected"]
                    if not rec["ok"]:
                        rec["err"] = "stream ended without [DONE]"
                    elif rec["n_out"] is None and (pieces or rec["finish"] is not None):
                        # no usage chunk (not requested, not sent, or disconnected first): count the
                        # content chunks of a stream that finished or was cut (a finished stream
                        # without content is 0); a chunk may carry several tokens: a lower bound
                        rec["n_out"], rec["n_out_source"] = pieces, "chunks"
    except (httpx.HTTPError, ValueError) as exc:
        rec["err"] = f"{type(exc).__name__}: {exc}"[:300]
    if rec["n_out"] is not None and rec["n_out_source"] is None:
        rec["n_out_source"] = "usage"
    rec["latency"] = time.monotonic() - t0
    return rec


LAT_BUCKET = math.log(1.05)  # aggregate latency histogram: 5 % wide buckets, mergeable across workers


def lat_bucket(seconds: float) -> str:
    return str(math.floor(math.log(max(seconds, 1e-3)) / LAT_BUCKET))


def hist_percentiles(hist: dict, ps=(50, 90, 99)) -> dict:
    """Percentiles (bucket upper edge, seconds) of a lat_bucket histogram {bucket: count}."""
    n = sum(hist.values())
    if not n:
        return {f"p{p}": None for p in ps}
    keys = sorted(hist, key=int)
    out = {}
    for p in ps:
        need, seen = p / 100.0 * n, 0
        for k in keys:
            seen += hist[k]
            if seen >= need:
                out[f"p{p}"] = round(math.exp((int(k) + 1) * LAT_BUCKET), 3)
                break
    return out


async def _worker_main(spec: LoadSpec, wid: int, counter, lock, slots: int, t_start: float, gate=None) -> None:
    out = open(Path(spec.out_dir) / f"loadgen.{wid}.jsonl", "a", buffering=1)
    limits = httpx.Limits(max_connections=slots + 4, max_keepalive_connections=slots + 4)
    timeout = httpx.Timeout(spec.timeout, connect=60.0)
    total = spec.total if spec.total is not None else len(spec.items)
    deadline = (t_start + spec.deadline_s) if spec.deadline_s else None
    interval = (spec.procs * slots / spec.rate) if spec.rate else 0.0

    abort_file = os.environ.get("TESTKIT_ABORT_FILE")

    def take():
        # The runner's crash watchdog creates this file when the server under test died:
        # stop issuing requests instead of letting hundreds of them fail one by one.
        if abort_file and os.path.exists(abort_file):
            return None
        with lock:
            i = counter.value
            if deadline is None and i >= total:
                return None
            if deadline is not None and time.time() >= deadline:
                return None
            counter.value = i + 1
            return i

    agg: dict = {}
    agg_path = Path(spec.out_dir) / f"loadgen.{wid}.agg.json"
    last_dump = [time.monotonic()]

    def add(rec):
        a = agg.setdefault(rec["kind"] or "default", {"n": 0, "ok": 0, "status": {}, "disconnected": 0, "n_out": 0,
                                                       "errors": [], "latency_sum": 0.0, "latency_max": 0.0,
                                                       "per_minute": {}, "backoff_s": 0.0, "n_out_missing": 0,
                                                       "n_out_chunks": 0, "ended": 0, "lat_hist": {}, "ttft_hist": {}})
        a["backoff_s"] += rec.get("backoff_s") or 0.0
        if rec["ok"]:
            a["n_out_missing"] += 1 if rec["n_out"] is None else 0
            a["n_out_chunks"] += 1 if rec.get("n_out_source") == "chunks" else 0
            b = lat_bucket(rec["latency"] or 0.0)
            a["lat_hist"][b] = a["lat_hist"].get(b, 0) + 1
            if rec.get("ttft") is not None:
                t = lat_bucket(rec["ttft"])
                a.setdefault("ttft_hist", {})[t] = a.setdefault("ttft_hist", {}).get(t, 0) + 1
        a["n"] += 1
        a["ok"] += 1 if rec["ok"] else 0
        st = str(rec["status"] or "exc")
        a["status"][st] = a["status"].get(st, 0) + 1
        a["disconnected"] += 1 if rec["disconnected"] else 0
        a["n_out"] += rec["n_out"] or 0
        # replies that ended by themselves: their n_out may hold the token that ended them
        a["ended"] += 1 if rec["n_out"] and rec["finish"] in ("stop", "tool_calls") else 0
        a["latency_sum"] += rec["latency"] or 0.0
        a["latency_max"] = max(a["latency_max"], rec["latency"] or 0.0)
        if not rec["ok"] and len(a["errors"]) < 20:
            a["errors"].append({"t": rec["t0"], "status": rec["status"], "err": rec["err"]})
        minute = str(int((rec["t0"] - t_start) // 60))
        pm = a["per_minute"].setdefault(minute, [0, 0])
        pm[0] += 1
        pm[1] += 0 if rec["ok"] else 1
        if time.monotonic() - last_dump[0] > 30:
            agg_path.write_text(json.dumps(agg))
            last_dump[0] = time.monotonic()

    async with httpx.AsyncClient(base_url=spec.base_url, limits=limits, timeout=timeout) as client:
        if gate is not None:
            gate.wait(timeout=600)  # all workers ready: the parent releases them together
            if spec.deadline_s:
                deadline = time.time() + spec.deadline_s  # a time-bounded run counts from the release

        async def slot(k):
            rng = random.Random(wid * 100003 + k)
            rejected = 0  # consecutive 503 / 429 of this slot
            while True:
                i = take()
                if i is None:
                    return
                item = spec.items[i % len(spec.items)]
                if spec.unique_tag is not None:
                    item = {**item, "body": {**item["body"], "prompt": _unique_head(spec.unique_tag, i) + item["body"]["prompt"]}}
                t_req = time.monotonic()
                if deadline is not None and spec.drain_s is not None:
                    t_req_wall = time.time()
                    try:
                        rec = await asyncio.wait_for(_one(client, item, i, spec.api_key),
                                                     max(0.0, deadline + spec.drain_s - t_req_wall))
                    except asyncio.TimeoutError:
                        rec = _blank(item, i)
                        rec.update(t0=t_req_wall, latency=time.time() - t_req_wall, cut=True,
                                   err=f"cut {spec.drain_s:g} s after the deadline")
                else:
                    rec = await _one(client, item, i, spec.api_key)
                rec["worker"] = wid
                wait = 0.0
                if spec.backoff_503 and rec["status"] in (503, 429):
                    wait = backoff_delay(rec["retry_after"], rejected, rng)
                    if deadline is not None:
                        wait = min(wait, max(0.0, deadline - time.time()))
                    rec["backoff_s"] = wait
                    rejected += 1
                else:
                    rejected = 0
                if spec.aggregate:
                    add(rec)
                else:
                    out.write(json.dumps(rec) + "\n")
                if wait:
                    await asyncio.sleep(wait)
                if interval:
                    await asyncio.sleep(max(0.0, interval - (time.monotonic() - t_req)))

        await asyncio.gather(*(slot(k) for k in range(slots)))
    out.close()
    if spec.aggregate:
        agg_path.write_text(json.dumps(agg))


def _proc_entry(spec, wid, counter, lock, slots, t_start, gate=None):
    os.environ.setdefault("PYTHONHASHSEED", "0")
    asyncio.run(_worker_main(spec, wid, counter, lock, slots, t_start, gate))


def run(spec: LoadSpec) -> dict:
    """Run the load; return {'records': [...], 'elapsed_s': float}."""
    Path(spec.out_dir).mkdir(parents=True, exist_ok=True)
    for f in list(Path(spec.out_dir).glob("loadgen.*.jsonl")) + list(Path(spec.out_dir).glob("loadgen.*.agg.json")):
        f.unlink()
    procs = max(1, min(spec.procs, spec.concurrency))
    base, extra = divmod(spec.concurrency, procs)
    ctx = mp.get_context("spawn")
    counter = ctx.Value("q", 0, lock=False)
    lock = ctx.Lock()
    t_start = time.time()
    t0 = time.monotonic()
    ps = []
    plan = [(w, base + (1 if w < extra else 0)) for w in range(procs)]
    plan = [(w, n) for w, n in plan if n > 0]
    gate = ctx.Barrier(len(plan) + 1) if spec.sync_start else None
    for w, slots in plan:
        p = ctx.Process(target=_proc_entry, args=(spec, w, counter, lock, slots, t_start, gate), daemon=True)
        p.start()
        ps.append(p)
    released = None
    if gate is not None:
        gate.wait(timeout=600)
        released = time.time()
    for p in ps:
        p.join()
    elapsed = time.monotonic() - t0
    recs = []
    for f in sorted(Path(spec.out_dir).glob("loadgen.*.jsonl")):
        with open(f) as fh:
            recs.extend(json.loads(line) for line in fh if line.strip())
    recs.sort(key=lambda r: r["i"])
    bad_exit = [p.exitcode for p in ps if p.exitcode not in (0, None)]
    out = {"records": recs, "elapsed_s": elapsed, "worker_exitcodes_bad": bad_exit, "released": released}
    if released is not None:
        ends = [r["t0"] + (r["latency"] or 0.0) for r in recs if r.get("t0") is not None]
        out["elapsed_spawn_to_join_s"] = elapsed
        out["elapsed_s"] = (max(ends) - released) if ends else elapsed
        first = sorted(r["t0"] for r in recs if r.get("t0") is not None)[: spec.concurrency]
        out["start_spread_s"] = (first[-1] - first[0]) if first else None   # how far apart the first wave left
    if spec.aggregate:
        merged: dict = {}
        for f in sorted(Path(spec.out_dir).glob("loadgen.*.agg.json")):
            for kind, a in json.loads(f.read_text()).items():
                m = merged.setdefault(kind, {"n": 0, "ok": 0, "status": {}, "disconnected": 0, "n_out": 0,
                                             "errors": [], "latency_sum": 0.0, "latency_max": 0.0, "per_minute": {},
                                             "backoff_s": 0.0, "n_out_missing": 0, "n_out_chunks": 0, "ended": 0, "lat_hist": {},
                                             "ttft_hist": {}})
                for k in ("n", "ok", "disconnected", "n_out", "latency_sum"):
                    m[k] += a[k]
                m["backoff_s"] += a.get("backoff_s", 0.0)
                m["n_out_missing"] += a.get("n_out_missing", 0)
                m["n_out_chunks"] += a.get("n_out_chunks", 0)
                m["ended"] += a.get("ended", 0)
                for b, c in a.get("lat_hist", {}).items():
                    m["lat_hist"][b] = m["lat_hist"].get(b, 0) + c
                for b, c in a.get("ttft_hist", {}).items():
                    m["ttft_hist"][b] = m["ttft_hist"].get(b, 0) + c
                m["latency_max"] = max(m["latency_max"], a["latency_max"])
                for st, c in a["status"].items():
                    m["status"][st] = m["status"].get(st, 0) + c
                m["errors"].extend(a["errors"][: max(0, 20 - len(m["errors"]))])
                for minute, (c, e) in a["per_minute"].items():
                    pm = m["per_minute"].setdefault(minute, [0, 0])
                    pm[0] += c
                    pm[1] += e
        out["aggregate"] = merged
    return out


# Streamed events closer together than this are one decode step: an engine that sends each token of
# a speculative step as its own event sends them back to back (tens of microseconds apart), one that
# sends the step as one event does not split it, and no decode step is this short.
STEP_GAP_S = 0.001


def step_gaps(itl: list, gap_s: float = STEP_GAP_S) -> list:
    """Inter-event gaps of one stream merged into decode steps: the time from the first event of a
    step (events less than ``gap_s`` apart) to the first event of the next."""
    out, pending = [], 0.0
    for g in itl:
        if g < gap_s:
            pending += g
        else:
            out.append(pending + g)
            pending = 0.0
    return out


def stream_stats(ok: list) -> dict:
    """ITL of streamed records three ways. itl_s: between events, as sent; itl_step_s: between decode
    steps (step_gaps); tokens_per_event: output tokens per content event. Engines that put a
    different number of tokens in an event (one per token, or one per speculative step) have ITLs
    that cannot be compared with each other; TPOT and itl_step_s can, and itl_note says so."""
    itl = [x for r in ok for x in r["itl"]]
    step = [x for r in ok for x in step_gaps(r["itl"])]
    events = sum(r.get("events") or 0 for r in ok if r.get("n_out"))
    tokens = sum(r["n_out"] for r in ok if r.get("n_out") and r.get("events"))
    out = {"itl_s": percentiles(itl), "itl_step_s": percentiles(step),
           "tokens_per_event": round(tokens / events, 3) if events else None}
    tpe, i50, s50 = out["tokens_per_event"], out["itl_s"]["p50"], out["itl_step_s"]["p50"]
    if (tpe and tpe > 1.2) or (i50 and s50 and s50 > 1.5 * i50):
        out["itl_note"] = ("events are not one per decode step (several tokens per event, or several "
                           "events per step): itl_s is per event and cannot be compared across engines; "
                           "compare TPOT or itl_step_s")
    return out


def percentiles(vals, ps=(50, 90, 99)) -> dict:
    import numpy as np

    if not vals:
        return {f"p{p}": None for p in ps}
    arr = np.asarray(vals, dtype=float)
    return {f"p{p}": float(np.percentile(arr, p)) for p in ps}
