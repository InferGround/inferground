"""stability: soak, overload ramp, disconnect storm, fuzzing, context boundary, lifecycle.

Pass rule: no crash; RSS / VRAM / fd trends within gates; errors only where a
case expects them, with the right status codes. Lifecycle cases (SIGTERM
drain, worker kill) need a managed server and run last.
"""

from __future__ import annotations

import os
import random
import re
import signal
import subprocess
import threading
import time

import numpy as np

from testkit.bench import loadgen
from testkit.core import InfraError, Skip, case, check, nvidia_smi
from testkit.launch import StopResult, tree_rss_fd
from testkit.suites.api import PERSON_SCHEMA, WEATHER_TOOL
from testkit.suites.common import IMAGE_QUESTIONS, image_content, no_think, server_capacity, vision_images

Q = [{"role": "user", "content": "Write a short paragraph about mountains."}]


# ---------------------------------------------------------------------------
# resource monitor


def _metrics_value(text: str, name: str) -> float | None:
    tot, seen = 0.0, False
    for line in text.splitlines():
        if line.startswith(name) and (len(line) == len(name) or line[len(name)] in " {"):
            try:
                tot += float(line.rsplit(" ", 1)[1])
                seen = True
            except ValueError:
                pass
    return tot if seen else None


def vram_scope(ctx) -> dict:
    """Which GPUs' VRAM samples belong to the engine under test (the guard samples every GPU of the
    machine with nvidia-smi, in nvidia-smi index order):
    - "not_applicable": the GPU guard is off (a GPU-less target) or CUDA_VISIBLE_DEVICES is set and
      empty: the VRAM gates are not judged (other jobs' memory on the machine is not the engine's);
    - "subset": CUDA_VISIBLE_DEVICES names GPU UUIDs (matched with nvidia-smi's uuid), or numbers
      with CUDA_DEVICE_ORDER=PCI_BUS_ID (then they are nvidia-smi indices);
    - "all": no CUDA_VISIBLE_DEVICES, or numbers in CUDA's default device order (not mappable to
      nvidia-smi indices), or anything that does not map: the whole machine, with the reason
      (better the whole machine, noted, than the wrong GPUs)."""
    guard = getattr(ctx, "guard", None)
    if guard is None or getattr(guard, "gpu_mode", "auto") == "none":
        return {"mode": "not_applicable", "reason": "GPU guard off (a GPU-less target)"}
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return {"mode": "all", "reason": "CUDA_VISIBLE_DEVICES not set"}
    entries = [x.strip() for x in cvd.split(",") if x.strip()]
    if not entries:
        return {"mode": "not_applicable", "reason": "CUDA_VISIBLE_DEVICES is empty (no GPU in use)"}
    rows = _gpu_ids()
    if rows is None:
        return {"mode": "all", "reason": f"CUDA_VISIBLE_DEVICES={cvd}: nvidia-smi index/uuid query failed"}
    if all(e.startswith(("GPU-", "MIG-")) for e in entries):
        by_uuid = {u: i for i, u in rows}
        idx = [by_uuid.get(e) for e in entries]
        if None in idx:
            return {"mode": "all", "reason": f"CUDA_VISIBLE_DEVICES={cvd}: a UUID nvidia-smi does not list"}
        return {"mode": "subset", "indices": sorted(idx), "reason": f"CUDA_VISIBLE_DEVICES UUIDs {cvd}"}
    if all(e.isdigit() for e in entries):
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            return {"mode": "all", "reason": f"CUDA_VISIBLE_DEVICES={cvd} in CUDA's default device order, "
                                             "not mappable to nvidia-smi indices (set CUDA_DEVICE_ORDER=PCI_BUS_ID)"}
        known = {i for i, _ in rows}
        idx = [int(e) for e in entries]
        if not set(idx) <= known:
            return {"mode": "all", "reason": f"CUDA_VISIBLE_DEVICES={cvd}: an index nvidia-smi does not list"}
        return {"mode": "subset", "indices": sorted(idx), "reason": f"CUDA_VISIBLE_DEVICES={cvd}, PCI_BUS_ID order"}
    return {"mode": "all", "reason": f"CUDA_VISIBLE_DEVICES={cvd} not understood"}


def _gpu_ids() -> list[tuple[int, str]] | None:
    """[(nvidia-smi index, uuid)] or None."""
    if not nvidia_smi():
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        i, _, u = line.partition(",")
        if i.strip().isdigit():
            rows.append((int(i.strip()), u.strip()))
    return rows or None


class Monitor:
    """Samples server RSS / fds (process tree when managed, /metrics otherwise), VRAM and health."""

    def __init__(self, ctx, interval: float, scope: dict | None = None):
        self.ctx, self.interval = ctx, interval
        self.scope = scope if scope is not None else {"mode": "all"}
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=self.interval * 2 + 30)
        return self.rows

    def sample(self) -> dict:
        ctx = self.ctx
        row = {"t": time.time(), "rss_mib": None, "fds": None, "vram_mib": None, "health": None}
        if ctx.server is not None:
            rss, fds = tree_rss_fd(ctx.server.tree())
            row["rss_mib"], row["fds"] = rss, fds
        try:
            c = ctx.new_client(timeout=60)
            try:
                if ctx.server is None:
                    # External server: front end + summed workers as exported on /metrics.
                    txt = c.get("/metrics").text
                    rss = _metrics_value(txt, "process_resident_memory_bytes")
                    wrss = _metrics_value(txt, "inferground:worker_resident_memory_bytes")
                    fds = _metrics_value(txt, "process_open_fds")
                    wfds = _metrics_value(txt, "inferground:worker_open_fds")
                    row["rss_mib"] = (rss + (wrss or 0.0)) / (1 << 20) if rss is not None else None
                    row["fds"] = fds + (wfds or 0.0) if fds is not None else None
                    row["workers"] = _metrics_value(txt, "inferground:worker_processes")
                row["health"] = c.get("/health").status_code
            finally:
                c.close()
        except Exception:  # noqa: BLE001
            row["health"] = "unreachable"
        mode = self.scope.get("mode")
        if mode != "not_applicable" and ctx.guard is not None and ctx.guard.samples \
                and ctx.guard.samples[-1].get("vram_per_gpu"):
            per_gpu = [float(v) for v in ctx.guard.samples[-1]["vram_per_gpu"]]
            if mode == "subset":   # nvidia-smi lists the GPUs in index order
                per_gpu = [per_gpu[i] for i in self.scope["indices"] if i < len(per_gpu)]
            row["vram_mib"] = float(sum(per_gpu))
            # per GPU as well (report only): growth of the worst GPU, not just the sum, for a per-GPU judgement
            row["vram_per_gpu_mib"] = per_gpu
        return row

    def _loop(self):
        while not self._stop.is_set():
            self.rows.append(self.sample())
            self._stop.wait(self.interval)


def _trend(rows, key):
    """(slope per hour, 95% CI half-width, growth over the window) on the second half."""
    pts = [(r["t"], r[key]) for r in rows if r.get(key) is not None]
    pts = pts[len(pts) // 2:]
    if len(pts) < 4:
        return None, None, None
    t = np.array([p[0] for p in pts]) / 3600.0
    y = np.array([p[1] for p in pts], dtype=float)
    t = t - t[0]
    res = np.polyfit(t, y, 1, full=False, cov=True) if len(pts) > 4 else (np.polyfit(t, y, 1), None)
    if isinstance(res, tuple) and res[1] is not None:
        coef, cov = res
        half = 1.96 * float(np.sqrt(max(cov[0][0], 0.0)))
    else:
        coef, half = res[0], float("inf")
    slope = float(coef[0])
    return slope, half, slope * float(t[-1] - t[0])


def _gate_trend(ctx, rows, key, gate, unit, floor):
    slope, half, growth = _trend(rows, key)
    ctx.rec.metric(f"{key}_slope_per_h", None if slope is None else round(slope, 2))
    if slope is None:
        ctx.rec.note(f"{key}: not enough samples for a trend")
        return
    ctx.rec.metric(f"{key}_growth", round(growth, 2))
    significant = slope - half > 0
    # A short window cannot resolve a per-hour slope; then only growth above an absolute
    # floor that is also statistically significant counts as a leak.
    span_h = (rows[-1]["t"] - rows[len(rows) // 2]["t"]) / 3600.0 if rows else 0.0
    if span_h >= 1.0:
        ctx.rec.gate(gate, slope if significant else 0.0, metric=f"{key}_slope_per_h")
    else:
        leak = significant and growth > floor
        ctx.rec.gate(gate + ".short_window", growth if leak else 0.0, op="<=", threshold=floor,
                     source=f"short window ({span_h * 60:.0f} min): absolute growth floor {floor} {unit}",
                     metric=f"{key}_growth")


def vram_per_gpu_growth(rows, warmup_s: float) -> dict | None:
    """Each GPU's VRAM growth from the end of the warm-up to the end of the soak (MiB).

    The base is the first sample at or after warmup_s past the first sample (half the window when the
    run is shorter than two warm-ups); the end is the median of the last three samples, so one sample
    caught inside a transient prefill peak does not count as growth. None without per-GPU samples.
    """
    pts = [(r["t"], [float(v) for v in r["vram_per_gpu_mib"]]) for r in rows if r.get("vram_per_gpu_mib")]
    if len(pts) < 4:
        return None
    n = len(pts[0][1])
    pts = [p for p in pts if len(p[1]) == n]
    span = pts[-1][0] - pts[0][0]
    short = span < 2 * warmup_s
    t_base = pts[0][0] + (span / 2 if short else warmup_s)
    after = [p for p in pts if p[0] >= t_base]
    if len(after) < 4:
        return None
    base = after[0][1]
    tail = [p[1] for p in after[-3:]]
    end = [float(np.median([v[i] for v in tail])) for i in range(n)]
    peak = [max(p[1][i] for p in after) for i in range(n)]
    return {"gpus": n, "warmup_s": round(t_base - pts[0][0], 1), "short_window": short,
            "window_s": round(after[-1][0] - after[0][0], 1), "base_mib": base, "end_mib": end,
            "growth_mib": [round(e - b, 1) for e, b in zip(end, base)],
            "peak_growth_mib": [round(m - b, 1) for m, b in zip(peak, base)]}


def alloc_pool_mib(ctx) -> tuple[float | None, str]:
    """The allocation pool in effect: /get_server_info derived.alloc_pool_mb, else the start-up log line."""
    try:
        info = ctx.client.get("/get_server_info").json()
        v = (info.get("derived") or {}).get("alloc_pool_mb")
        if v is not None:
            return float(v), "get_server_info derived.alloc_pool_mb"
    except Exception:  # noqa: BLE001
        pass
    if ctx.server is not None:
        m = re.search(r"alloc_pool_mb = (\d+)", ctx.server.log_since(0, 1 << 20))
        if m:
            return float(m.group(1)), "server log alloc_pool_mb"
    return None, "none"


def _vram_warmup_end(ctx, fill_s: float | None) -> float:
    """End of the VRAM warm-up: stability.vram_warmup_s (default 900), or 60 s after the fill when later."""
    warmup = float(ctx.model.get("stability.vram_warmup_s") or 900)
    return warmup if fill_s is None else max(warmup, fill_s + 60.0)


def _report_vram_per_gpu(ctx, rows, fill_s: float | None = None):
    """With the summed-slope gate: each GPU's growth after the warm-up, reported only (the curve's
    shape decides whether a model needs the per-GPU bound)."""
    g = vram_per_gpu_growth(rows, _vram_warmup_end(ctx, fill_s))
    ctx.rec.metric("vram_per_gpu", g)
    ctx.rec.metric("vram_per_gpu_gated", False)
    if g is not None:
        ctx.rec.metric("vram_per_gpu_growth_max_mib", max(g["growth_mib"]))


def _gate_vram_per_gpu(ctx, rows, fill_s: float | None = None):
    """stability.vram_gate = "per_gpu_bound": every GPU's growth after the warm-up <= a bound.

    The bound is stability.vram_per_gpu_margin_mib, plus the allocation pool in effect unless the
    warm-up filled the pool's free list (stability.soak_fill ran: fill_s is its duration). The warm-up
    ends at stability.vram_warmup_s, or 60 s after the fill when that is later. ERROR without per-GPU
    samples, without the margin, or without the pool size when the bound needs it; the summed slope is
    reported, not gated."""
    slope, half, growth = _trend(rows, "vram_mib")
    ctx.rec.metric("vram_mib_slope_per_h", None if slope is None else round(slope, 2))
    ctx.rec.metric("vram_mib_growth", None if growth is None else round(growth, 2))
    ctx.rec.metric("vram_mib_slope_gated", False)
    g = vram_per_gpu_growth(rows, _vram_warmup_end(ctx, fill_s))
    ctx.rec.metric("vram_per_gpu", g)
    if g is None:
        raise InfraError("stability.vram_gate per_gpu_bound: no per-GPU VRAM samples (vram_per_gpu_mib)")
    pool, src = alloc_pool_mib(ctx)
    ctx.rec.metric("alloc_pool_mib", pool)
    ctx.rec.metric("alloc_pool_source", src)
    margin = ctx.model.get("stability.vram_per_gpu_margin_mib")
    if margin is None:
        raise InfraError("stability.vram_gate per_gpu_bound needs stability.vram_per_gpu_margin_mib")
    margin = float(margin)
    if fill_s is not None:
        bound, why = margin, f"margin {margin:.0f} MiB (model profile; the warm-up filled the pool's free list)"
    else:
        if pool is None:
            raise InfraError("stability.vram_gate per_gpu_bound: allocation pool size unknown (server_info, log)")
        bound, why = pool + margin, f"alloc_pool {pool:.0f} MiB ({src}) + margin {margin:.0f} MiB (model profile)"
    worst = max(g["growth_mib"])
    ctx.rec.metric("vram_per_gpu_growth_max_mib", worst)
    ctx.rec.gate("vram_per_gpu_growth_mib_max", worst, op="<=", threshold=bound, source=f"per GPU: {why}",
                 metric="vram_per_gpu_growth_max_mib")


def _served_max_model_len(ctx) -> int | None:
    """The server's own context limit (/v1/models max_model_len), None when it does not report one."""
    try:
        data = (ctx.client.get("/v1/models").json() or {}).get("data") or []
        return int(data[0]["max_model_len"]) if data and data[0].get("max_model_len") else None
    except (ValueError, KeyError, TypeError):
        return None


PROMPT_OVERHEAD_TOKENS = 64   # chat template around one user message, with room to spare


def _check_soak_lengths(ctx, groups: dict) -> dict:
    """Before any soak load: the longest prompt of each request group (the fill, the mixed load's long
    requests), counted by the server's own /tokenize plus PROMPT_OVERHEAD_TOKENS and its max_tokens,
    must fit the context the server serves (a release default can serve far less than the model's
    limit; profile max_model_len when the server reports none). Too long is an ERROR naming the group,
    so a 4 h soak does not start with prompts the server rejects (a fill sized for a 32K context on a
    9,472-token release default, 2026-11-28)."""
    served = _served_max_model_len(ctx)
    limit = served or int(ctx.model.get("model.max_model_len"))
    out, bad = {"max_model_len": limit, "source": "server" if served else "profile"}, []
    for name, items in groups.items():
        seen, worst = {}, (0, 0)
        for it in items:
            msgs = it["body"].get("messages") or []
            text = msgs[-1].get("content") if msgs else None
            if not isinstance(text, str) or text in seen:
                continue
            seen[text] = n = len(ctx.client.tokenize(text)) + PROMPT_OVERHEAD_TOKENS + int(it["body"].get("max_tokens") or 0)
            worst = max(worst, (n, len(text)))
        out[name] = {"worst_tokens": worst[0], "chars": worst[1], "distinct": len(seen)}
        if worst[0] > limit:
            bad.append(f"{name}: {worst[0]} tokens ({worst[1]} characters, with {PROMPT_OVERHEAD_TOKENS} for the template "
                       f"and max_tokens) > max_model_len {limit} ({out['source']})")
    ctx.rec.metric("soak_prompt_lengths", out)
    if bad:
        raise InfraError("soak prompts longer than the served context: " + "; ".join(bad)
                         + " (shorten stability.soak_fill chars / stability.long_chars)")
    return out


def _fill_items(ctx) -> list:
    """The stability.soak_fill requests (see _soak_fill); [] without the setting."""
    conf = ctx.model.get("stability.soak_fill")
    if not conf:
        return []
    chars = [int(c) for c in conf["chars"]]
    total = ctx.n(int(conf["requests"]), 2 * len(chars))
    convs = ctx.data.jsonl("conversations-256")
    rng = random.Random(20261127)
    nt = no_think(ctx)
    items = []
    for i in range(total):
        doc = "\n\n".join(rng.choice(convs)["turns"] * 16)[: chars[i % len(chars)]]
        body = ctx.client.chat_body([{"role": "user", "content": f"[{i}] " + doc + "\n\nSummarise briefly."}],
                                    max_tokens=1, temperature=0, **nt)
        items.append({"path": "/v1/chat/completions", "body": body, "kind": "fill"})
    return items


def _soak_fill(ctx, conc_cap: int, items: list | None = None) -> dict | None:
    """stability.soak_fill: large prefills at the start of the soak's warm-up so the allocator's free
    list is full before the VRAM baseline is taken. Documents of each length in `chars` (cycled),
    max_tokens 1, `requests` of them at `concurrency`. Every request must succeed."""
    conf = ctx.model.get("stability.soak_fill")
    if not conf:
        return None
    chars = [int(c) for c in conf["chars"]]
    items = _fill_items(ctx) if items is None else items
    total = len(items)
    conc = min(ctx.n(int(conf["concurrency"]), 8), conc_cap)
    spec = loadgen.LoadSpec(ctx.client.base_url, items, concurrency=conc, procs=int(ctx.hw.get("load.client_procs", 8)),
                            out_dir=str(ctx.art_dir / "soak_fill"), api_key=ctx.client.api_key, total=total,
                            timeout=1800)
    t0 = time.monotonic()
    res = loadgen.run(spec)
    codes: dict[str, int] = {}
    for r in res["records"]:
        codes[str(r["status"])] = codes.get(str(r["status"]), 0) + 1
    out = {"requests": total, "concurrency": conc, "chars": chars, "statuses": codes,
           "elapsed_s": round(time.monotonic() - t0, 1)}
    ctx.rec.metric("soak_fill", out)
    check(codes.get("200", 0) == total, f"soak warm-up fill: not every request succeeded: {codes}")
    return out


# ---------------------------------------------------------------------------
# soak


def _image_body(ctx, rng, images, *, stream=True):
    usage = {"include_usage": True}
    content = image_content(rng.choice(IMAGE_QUESTIONS), rng.choice(images))
    return ctx.client.chat_body([{"role": "user", "content": content}], max_tokens=rng.choice([128, 256]),
                                temperature=0, stream=stream or None, stream_options=usage if stream else None,
                                **no_think(ctx))


def _mixed_items(ctx, n=400, seed=20261119, long_chars=None, images=False):
    """The soak / perf.mix mix. images=True (stability only, a model with vision) turns the band
    0.35 <= u < 0.35 + stability.image_share (default 0.10) into image requests: one image and a
    short question, streamed; a quarter of them dropped after 3 chunks (kind image_disconnect).
    Without it the items are exactly the ones before (perf.mix's comparisons stay valid)."""
    rng = random.Random(seed)
    share = float(ctx.options.get("stability.image_share", ctx.model.get("stability.image_share", 0.10)))
    pics = vision_images(ctx) if images else []
    prompts = [r["prompt"] for r in ctx.data.jsonl("prompts-512")]
    convs = ctx.data.jsonl("conversations-256")
    nt = no_think(ctx)
    usage = {"include_usage": True}  # streamed outputs are counted from the usage chunk
    items = []
    for i in range(n):
        u = rng.random()
        if u < 0.05:
            body = ctx.client.chat_body([{"role": "user", "content": rng.choice(prompts)}], max_tokens=256,
                                        temperature=0.7, stream=True, stream_options=usage, **nt)
            items.append({"path": "/v1/chat/completions", "body": body, "stream": True, "disconnect_after": 3,
                          "kind": "disconnect"})
        elif u < 0.15:
            limit = long_chars if long_chars is not None else ctx.model.get("stability.long_chars", 60000)
            doc = "\n\n".join(rng.choice(convs)["turns"] * 8)[: int(limit)]
            body = ctx.client.chat_body([{"role": "user", "content": doc + "\n\nSummarise briefly."}], max_tokens=64,
                                        temperature=0, **nt)
            items.append({"path": "/v1/chat/completions", "body": body, "kind": "long"})
        elif u < 0.25 and ctx.has("tools"):
            body = ctx.client.chat_body([{"role": "user", "content": f"What is the weather in city number {i}? Use celsius."}],
                                        tools=[WEATHER_TOOL], max_tokens=256, temperature=0.7, **nt)
            items.append({"path": "/v1/chat/completions", "body": body, "kind": "tools"})
        elif u < 0.35 and ctx.has("structured:json_schema"):
            rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA}}
            body = ctx.client.chat_body([{"role": "user", "content": f"Invent person #{i} as JSON."}], response_format=rf,
                                        max_tokens=256, temperature=0.7, **nt)
            items.append({"path": "/v1/chat/completions", "body": body, "kind": "structured"})
        elif images and 0.35 <= u < 0.35 + share:
            body = _image_body(ctx, rng, pics)
            if rng.random() < 0.25:
                items.append({"path": "/v1/chat/completions", "body": body, "stream": True, "disconnect_after": 3,
                              "kind": "image_disconnect"})
            else:
                items.append({"path": "/v1/chat/completions", "body": body, "stream": True, "kind": "image"})
        else:
            body = ctx.client.chat_body([{"role": "user", "content": rng.choice(prompts)}],
                                        max_tokens=rng.choice([64, 256, 1024]), temperature=rng.choice([0, 0.7, 1.0]),
                                        stream=True, stream_options=usage, **nt)
            items.append({"path": "/v1/chat/completions", "body": body, "stream": True, "kind": "sharegpt"})
    return items


def _soak_concurrency(ctx) -> int:
    """stability.concurrency if set, else 0.75 x the server's in-flight limit (server_capacity)."""
    conf = ctx.model.get("stability.concurrency") or ctx.options.get("stability.concurrency")
    if conf:
        return int(conf)
    cap = server_capacity(ctx)
    return max(1, int(0.75 * cap)) if cap else 128


@case("stability.soak", order=0)
def soak(ctx):
    """Mixed-load soak (ShareGPT, long input, tools, structured, 5% disconnects); no unexpected errors, no leaks."""
    hours = float(ctx.options.get("stability.soak_hours", ctx.hw.get("load.soak_hours", 2)))
    dur = 60.0 if ctx.quick else hours * 3600.0
    dur = min(dur, max(60.0, ctx.budget_left() - 3 * 3600.0 if not ctx.quick else ctx.budget_left() - 120))
    conc = _soak_concurrency(ctx)
    items = _mixed_items(ctx, images=ctx.has("model.vision"))
    fill_items = _fill_items(ctx)
    _check_soak_lengths(ctx, {"soak_fill": fill_items, "long": [i for i in items if i.get("kind") == "long"]})
    scope = vram_scope(ctx)
    ctx.rec.metric("vram_scope", scope)
    mon = Monitor(ctx, 5.0 if ctx.quick else 60.0, scope).start()
    try:
        fill = _soak_fill(ctx, conc, fill_items)   # inside the warm-up and the soak's duration
    except BaseException:
        mon.stop()
        raise
    if fill is not None:
        dur = max(30.0, dur - fill["elapsed_s"])
    spec = loadgen.LoadSpec(ctx.client.base_url, items, concurrency=conc, procs=int(ctx.hw.get("load.client_procs", 8)),
                            out_dir=str(ctx.art_dir / "soak"), api_key=ctx.client.api_key, deadline_s=dur,
                            timeout=1800, aggregate=True, backoff_503=True)
    res = loadgen.run(spec)
    rows = mon.stop()
    agg = res["aggregate"]
    ctx.artifact("soak.monitor.jsonl", rows)
    ctx.artifact("soak.aggregate.json", agg)
    total = sum(a["n"] for a in agg.values())
    unexpected = sum(a["n"] - a["ok"] for a in agg.values())
    statuses = {k: a["status"] for k, a in agg.items()}
    ctx.rec.metric("duration_s", round(res["elapsed_s"], 1))
    ctx.rec.metric("concurrency", conc)
    ctx.rec.metric("capacity", server_capacity(ctx))
    ctx.rec.metric("capacity_source", ctx.shared.get("capacity_source"))
    ctx.rec.metric("requests", total)
    # Rejections stay unexpected errors (the soak runs below capacity); counted on their own with
    # the time the slots spent backing off, so a capacity mismatch is told apart from a fault.
    ctx.rec.metric("rejected_503", sum(a["status"].get("503", 0) for a in agg.values()))
    ctx.rec.metric("rejected_429", sum(a["status"].get("429", 0) for a in agg.values()))
    ctx.rec.metric("backoff_s_total", round(sum(a.get("backoff_s", 0.0) for a in agg.values()), 1))
    ctx.rec.metric("statuses", statuses)
    ctx.rec.metric("disconnects", sum(a["disconnected"] for a in agg.values()))
    ctx.rec.metric("first_errors", [e for a in agg.values() for e in a["errors"]][:5])
    elapsed = max(res["elapsed_s"], 1e-9)
    ctx.rec.metric("output_tok_per_s", round(sum(a["n_out"] for a in agg.values()) / elapsed, 1))
    # less one token per reply that ended by itself: comparable with a run of an engine that does not count
    # the token that ends a reply (InferGround before 2026.12.14)
    ctx.rec.metric("output_tok_per_s_less_stop_token",
                   round(sum(a["n_out"] - a.get("ended", 0) for a in agg.values()) / elapsed, 1))
    # per request kind: its share of the output rate and its end-to-end latency (successful requests;
    # disconnects end after a few chunks by design, their output is counted from the chunks)
    ctx.rec.metric("by_kind", {k: {"requests": a["n"], "ok": a["ok"], "output_tokens": a["n_out"],
                                   "output_tok_per_s": round(a["n_out"] / elapsed, 1),
                                   "success_rate": round(a["ok"] / a["n"], 4) if a["n"] else None,
                                   "ttft_s": loadgen.hist_percentiles(a.get("ttft_hist", {})),
                                   "latency_s": loadgen.hist_percentiles(a.get("lat_hist", {})),
                                   "latency_max_s": round(a["latency_max"], 3),
                                   "n_out_from_chunks": a.get("n_out_chunks", 0)}
                               for k, a in sorted(agg.items())})
    missing = {k: a.get("n_out_missing", 0) for k, a in agg.items() if a.get("n_out_missing")}
    unhealthy = [r for r in rows if r["health"] != 200]
    ctx.rec.metric("unhealthy_samples", len(unhealthy))
    check(total > 0, "soak sent no requests")
    check(not missing, f"successful requests with no output count (no usage, no content chunks): {missing}")
    check(not res["worker_exitcodes_bad"], f"load workers crashed: {res['worker_exitcodes_bad']}")
    check(not unhealthy, f"/health not 200 in {len(unhealthy)} samples, first {unhealthy[0]}" if unhealthy else "")
    ctx.rec.gate("unexpected_errors_max", unexpected, metric="unexpected_errors")
    _gate_trend(ctx, rows, "rss_mib", "rss_slope_mib_per_h_max", "MiB", 256.0)
    vram_per_gpu = ctx.model.get("stability.vram_gate") == "per_gpu_bound"
    vram_na = scope["mode"] == "not_applicable"
    if vram_na:   # no GPU in use: the machine's VRAM is other jobs'
        ctx.rec.metric("vram_gate", "not_applicable")
        ctx.rec.note(f"VRAM gates not judged: {scope['reason']}")
    elif not vram_per_gpu:
        _gate_trend(ctx, rows, "vram_mib", "vram_slope_mib_per_h_max", "MiB", 256.0)
        _report_vram_per_gpu(ctx, rows, None if fill is None else fill["elapsed_s"])
    _gate_trend(ctx, rows, "fds", "fd_slope_per_h_max", "fds", 64.0)
    if vram_per_gpu and not vram_na:   # last: it raises ERROR without data, after every other gate is recorded
        _gate_vram_per_gpu(ctx, rows, None if fill is None else fill["elapsed_s"])


# ---------------------------------------------------------------------------
# overload ramp


@case("stability.ramp", order=1)
def ramp(ctx):
    """Concurrency ramp to 2x capacity: only 200 / 503 / 429; no 503 up to 1x; healthy after."""
    cap = server_capacity(ctx) or int(ctx.hw.get("load.overload_concurrency", 4096)) // 2
    step_s = 5.0 if ctx.quick else float(ctx.options.get("stability.ramp_step_s", 120))
    body = ctx.client.chat_body(Q, max_tokens=128, temperature=0, ignore_eos=True, **no_think(ctx))
    steps = []
    for f in (0.25, 0.5, 1.0, 1.5, 2.0):
        conc = max(1, int(cap * f))
        spec = loadgen.LoadSpec(ctx.client.base_url, [{"path": "/v1/chat/completions", "body": body}], concurrency=conc,
                                procs=int(ctx.hw.get("load.client_procs", 8)), out_dir=str(ctx.art_dir / f"ramp.{f}"),
                                api_key=ctx.client.api_key, deadline_s=step_s, timeout=900, aggregate=True)
        agg = loadgen.run(spec)["aggregate"].get("default", {"status": {}, "n": 0})
        steps.append({"factor": f, "concurrency": conc, "status": agg["status"], "n": agg["n"]})
    ctx.rec.metric("steps", steps)
    bad = [(s["factor"], k) for s in steps for k in s["status"] if k not in ("200", "503", "429")]
    check(not bad, f"unexpected statuses during ramp: {bad}")
    early = [s for s in steps if s["factor"] <= 1.0 and (s["status"].get("503", 0) + s["status"].get("429", 0))]
    if server_capacity(ctx):
        check(not early, f"rejections at or below the advertised capacity: {early}")
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after ramp")


# ---------------------------------------------------------------------------
# disconnect storm


def _running(ctx) -> float | None:
    try:
        txt = ctx.client.get("/metrics").text
    except Exception:  # noqa: BLE001
        return None
    for name in ("inferground:num_running_reqs", "sglang:num_running_reqs", "vllm:num_requests_running"):
        v = _metrics_value(txt, name)
        if v is not None:
            return v
    return None


@case("stability.disconnect_storm", order=2)
def disconnect_storm(ctx):
    """Many streams dropped after their first event: server drains them, stays healthy, no RSS jump."""
    n = ctx.n(int(ctx.options.get("stability.storm_requests", 1024)), 64)
    before = Monitor(ctx, 1).sample()
    body = ctx.client.chat_body(Q, max_tokens=1024, temperature=0, ignore_eos=True, stream=True, **no_think(ctx))
    items = [{"path": "/v1/chat/completions", "body": body, "stream": True, "disconnect_after": 1}]
    if ctx.has("model.vision"):   # one in ten dropped streams carries an image (the vision path's abort)
        rng = random.Random(20261125)
        pics = vision_images(ctx)
        items = items * 9 + [{"path": "/v1/chat/completions", "body": _image_body(ctx, rng, pics), "stream": True,
                              "disconnect_after": 1, "kind": "image_disconnect"}]
        ctx.rec.metric("image_share", 0.1)
    spec = loadgen.LoadSpec(ctx.client.base_url, items, concurrency=min(n, server_capacity(ctx) or n),
                            procs=int(ctx.hw.get("load.client_procs", 8)), out_dir=str(ctx.art_dir / "storm"),
                            api_key=ctx.client.api_key, total=n, timeout=600)
    res = loadgen.run(spec)
    codes = {}
    for r in res["records"]:
        codes[str(r["status"])] = codes.get(str(r["status"]), 0) + 1
    ctx.rec.metric("codes", codes)
    t_end = time.monotonic() + 120
    run = _running(ctx)
    while run and run > 0 and time.monotonic() < t_end:
        time.sleep(1.0)
        run = _running(ctx)
    ctx.rec.metric("running_after", run)
    check(run in (None, 0, 0.0), f"{run} requests still running 120 s after every client disconnected")
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after storm")
    after = Monitor(ctx, 1).sample()
    if before["rss_mib"] and after["rss_mib"]:
        ctx.rec.metric("rss_delta_mib", round(after["rss_mib"] - before["rss_mib"], 1))


# ---------------------------------------------------------------------------
# fuzzing


def _fuzz_cases(ctx):
    m = ctx.served_name
    deep = '{"a":' * 20000 + "1" + "}" * 20000
    ok = (200,)
    client_err = (400, 404, 405, 413, 415, 422)
    return [
        ("empty_body", "/v1/chat/completions", b"", client_err),
        ("not_json", "/v1/chat/completions", b"\x00\x01garbage", client_err),
        ("invalid_utf8", "/v1/chat/completions", b'{"model":"' + m.encode() + b'","messages":[{"role":"user","content":"\xff\xfe"}]}', client_err),
        ("json_array", "/v1/chat/completions", b"[1,2,3]", client_err),
        ("deep_nesting", "/v1/chat/completions", deep.encode(), client_err),
        ("huge_max_tokens", "/v1/chat/completions", {"model": m, "messages": Q, "max_tokens": 10 ** 30}, client_err),
        ("float_max_tokens", "/v1/chat/completions", {"model": m, "messages": Q, "max_tokens": 3.5}, client_err),
        ("string_temperature", "/v1/chat/completions", {"model": m, "messages": Q, "temperature": "hot"}, client_err),
        ("content_number", "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": 42}]}, client_err),
        ("messages_object", "/v1/chat/completions", {"model": m, "messages": {"role": "user"}}, client_err),
        ("null_messages", "/v1/chat/completions", {"model": m, "messages": None}, client_err),
        ("bad_tool_schema", "/v1/chat/completions", {"model": m, "messages": Q, "tools": [{"type": "function"}]}, client_err),
        ("bad_response_format", "/v1/chat/completions", {"model": m, "messages": Q, "response_format": {"type": "nope"}}, client_err),
        ("bad_regex", "/v1/chat/completions", {"model": m, "messages": Q, "regex": "([a-z"}, client_err),
        ("token_id_out_of_range", "/v1/completions", {"model": m, "prompt": [2 ** 31 - 1], "max_tokens": 1}, client_err),
        ("negative_token_id", "/v1/completions", {"model": m, "prompt": [-5], "max_tokens": 1}, client_err),
        ("unknown_fields_ignored", "/v1/chat/completions", {"model": m, "messages": Q, "max_tokens": 4, "x_unknown": {"a": 1}}, ok),
        ("many_stops", "/v1/chat/completions", {"model": m, "messages": Q, "max_tokens": 8, "stop": [f"s{i}" for i in range(64)]}, ok + client_err),
        ("unicode_content", "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": "".join(chr(c) for c in range(0x2600, 0x2700))}], "max_tokens": 4}, ok),
        ("anthropic_no_max_tokens", "/v1/messages", {"model": m, "messages": Q}, client_err),
        ("tokenize_bad", "/tokenize", {"model": m, "prompt": 7}, client_err),
        ("detokenize_bad", "/detokenize", {"model": m, "tokens": "abc"}, client_err),
    ]


@case("stability.fuzz", order=3)
def fuzz(ctx):
    """Malformed and edge-case requests get 4xx (never 5xx or a hang); the server stays healthy."""
    results, bad = {}, {}
    for name, path, body, want in _fuzz_cases(ctx):
        if name.startswith("anthropic") and not ctx.has("anthropic"):
            continue
        try:
            if isinstance(body, (bytes, bytearray)):
                r = ctx.client.post(path, raw=bytes(body), timeout=120)
            else:
                r = ctx.client.post(path, body, timeout=120)
            code = r.status_code
        except Exception as exc:  # noqa: BLE001
            code = f"exc:{type(exc).__name__}"
        results[name] = code
        if code not in want:
            bad[name] = code
    ctx.rec.metric("statuses", results)
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after fuzzing")
    check(not bad, f"unexpected statuses: {bad}")


# ---------------------------------------------------------------------------
# max context boundary


@case("stability.max_context", order=4)
def max_context(ctx):
    """Prompt of max_model_len-16 tokens is served; max_model_len+1 is a 400; nothing crashes.
    max_model_len is the server's own (/v1/models), so a launch at a shorter context tier than the
    model's limit (a release default) is judged at the tier it serves; the profile's value is the
    fallback for a server that does not report it, and stability.max_context_len overrides both."""
    served = _served_max_model_len(ctx)
    prof = ctx.model.get("model.max_model_len")
    opt = ctx.options.get("stability.max_context_len")
    n = int(opt or served or prof)
    ctx.rec.metric("max_model_len", n)
    ctx.rec.metric("max_model_len_source", "option" if opt else ("server" if served else "profile"))
    ctx.rec.metric("profile_max_model_len", prof)
    tok = (ctx.client.tokenize("hello") or [1])[0]
    m = ctx.served_name
    r = ctx.client.post("/v1/completions", {"model": m, "prompt": [tok] * (n - 16), "max_tokens": 8, "temperature": 0},
                        timeout=7200)
    ctx.rec.metric("at_limit_status", r.status_code)
    check(r.status_code == 200, f"prompt of {n - 16} tokens -> {r.status_code}: {r.text[:200]}")
    r2 = ctx.client.post("/v1/completions", {"model": m, "prompt": [tok] * (n + 1), "max_tokens": 1}, timeout=600)
    ctx.rec.metric("over_limit_status", r2.status_code)
    check(r2.status_code == 400, f"prompt of {n + 1} tokens -> {r2.status_code}")
    r3 = ctx.client.post("/v1/completions", {"model": m, "prompt": [tok] * (n - 4), "max_tokens": 64}, timeout=7200)
    ctx.rec.metric("edge_status", r3.status_code)
    check(r3.status_code in (200, 400), f"prompt n-4 with max_tokens 64 -> {r3.status_code}")
    if r3.status_code == 200:
        used = r3.json()["usage"]
        check(used["prompt_tokens"] + used["completion_tokens"] <= n, f"generated past max_model_len: {used}")
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after boundary requests")


# ---------------------------------------------------------------------------
# lifecycle (managed only, last)


def _stream_in_background(ctx, n, max_tokens):
    out: list = [None] * n

    def run(i):
        c = ctx.new_client(timeout=900)
        try:
            body = c.chat_body(Q, max_tokens=max_tokens, temperature=0, ignore_eos=True, stream=True, **no_think(ctx))
            out[i] = c.stream("/v1/chat/completions", body)
        except Exception as exc:  # noqa: BLE001
            out[i] = exc
        finally:
            c.close()

    ts = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(n)]
    for t in ts:
        t.start()
    return out, ts


def _finish(s) -> str | None:
    if not hasattr(s, "data_json"):
        return None
    fr = None
    try:
        for c in s.data_json():
            for ch in c.get("choices") or []:
                fr = ch.get("finish_reason") or fr
    except ValueError:
        return "malformed"
    return fr


@case("stability.sigterm_drain", managed_only=True, destructive=True, order=90)
def sigterm_drain(ctx):
    """SIGTERM with requests in flight: they complete, new ones are refused, exit code 0."""
    n = ctx.n(16, 4)
    out, ts = _stream_in_background(ctx, n, 256)
    time.sleep(1.0 if ctx.quick else 3.0)
    ctx.server.proc.send_signal(signal.SIGTERM)
    time.sleep(0.3)
    try:
        r = ctx.new_client(timeout=30).post("/v1/chat/completions", {"model": ctx.served_name, "messages": Q, "max_tokens": 4})
        late = r.status_code
    except Exception as exc:  # noqa: BLE001
        late = f"refused:{type(exc).__name__}"
    for t in ts:
        t.join(timeout=ctx.server.shutdown_timeout + 60)
    # The one SIGTERM above must be enough: wait for the server to exit on its own. ManagedServer.stop
    # sends another signal, which a draining server takes as "exit now" (r1 2026-11-21: exit 130 after
    # "second signal; exiting now", every in-flight request already complete), so it is only the
    # fallback when the drain overruns its own timeout.
    t_wait = time.monotonic()
    try:
        ctx.server.proc.wait(timeout=ctx.server.shutdown_timeout + 30)
        res = StopResult(ctx.server.proc.returncode, time.monotonic() - t_wait, False)
    except subprocess.TimeoutExpired:
        ctx.rec.note("server still running after its shutdown timeout; second signal sent")
        res = ctx.server.stop(signal.SIGTERM)
    finishes = [_finish(s) for s in out]
    complete = [s for s in out if hasattr(s, "done") and s.done and s.status == 200]
    ctx.rec.metric("late_request", late)
    ctx.rec.metric("finishes", finishes)
    ctx.rec.metric("exit_code", res.exit_code)
    ctx.rec.metric("drain_s", round(res.seconds, 2))
    # Restart before judging: a failed check must not leave the later destructive cases without a
    # server (r1 2026-11-21: worker_kill then found no process tree and skipped).
    ctx.server.start()
    check(len(complete) == n and all(f in ("length", "stop") for f in finishes),
          f"in-flight requests not completed: {len(complete)}/{n} finishes={finishes}")
    check(late == 503 or str(late).startswith("refused"), f"request after SIGTERM was not refused: {late}")
    check(not res.killed and res.exit_code == 0, f"exit {res.exit_code} killed={res.killed}")
    ctx.client.close()
    ctx.client = ctx.new_client()


@case("stability.worker_kill", managed_only=True, destructive=True, order=99)
def worker_kill(ctx):
    """kill -9 one worker: in-flight requests end with an error, /health -> 503, the server exits non-zero."""
    if not ctx.server.alive():  # an earlier destructive case left it down
        ctx.rec.note("server was not running; restarted before the kill")
        ctx.server.start()
    workers = [p for p in ctx.server.tree() if p != ctx.server.pid]
    if not workers:
        raise Skip("server has no worker processes (none among the descendants of the server process)")
    ctx.rec.metric("workers", len(workers))
    n = ctx.n(8, 4)
    out, ts = _stream_in_background(ctx, n, 2048)
    time.sleep(1.0 if ctx.quick else 3.0)
    os.kill(workers[0], signal.SIGKILL)
    t0 = time.monotonic()
    health = None
    while time.monotonic() - t0 < 60:
        try:
            health = ctx.new_client(timeout=5).get("/health").status_code
        except Exception:  # noqa: BLE001
            health = "unreachable"
        if health != 200:
            break
        time.sleep(0.2)
    for t in ts:
        t.join(timeout=120)
    try:
        code = ctx.server.proc.wait(timeout=120)
    except Exception:  # noqa: BLE001
        code = None
    finishes = [_finish(s) for s in out]
    errored = [f for f, s in zip(finishes, out) if f in ("error", "abort", None, "malformed") or
               (hasattr(s, "error") and s.error) or (hasattr(s, "done") and not s.done)]
    ctx.rec.metric("health_after_kill", health)
    ctx.rec.metric("finishes", finishes)
    ctx.rec.metric("exit_code", code)
    check(health in (503, "unreachable"), f"/health stayed {health} after a worker died")
    check(len(errored) == n, f"only {len(errored)}/{n} in-flight requests ended in error: {finishes}")
    check(code not in (None, 0), f"server exit code {code} (want non-zero)")
    left = ctx.server.orphans()
    check(not left, f"processes left after the server exited: {left[:8]}")



