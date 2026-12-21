"""perf: official C256 method (gated against the InferGround baseline) and latency profiles (report only).

Official method: the frozen ShareGPT corpus at exactly 8192
input tokens, 1024 output tokens with ignore_eos, 512 requests, closed loop at
C256, streamed /v1/completions with token-id prompts. Throughput is total output
tokens / wall clock (524288 / elapsed), as in SGLang bench_serving. Since 2026-11-19 the
measurement follows bench_serving's procedure too (METHOD): perf.official_warmup requests (64) of
the first prompt, /flush_cache (verified: the same prompt then reports no cached tokens), a 1 s
pause, and a synchronised start of all client workers with the window from that release to the
last request's end. Readings before that ("spawn-join") counted client process start-up and had
no warmup; a baseline of another method is never gated against. The A/B
4-vs-4 alternation between two binaries is a job-level procedure
(jobs/perf-ab.md); this suite measures one server.
"""

from __future__ import annotations

import statistics

from testkit.bench import loadgen
from testkit.core import InfraError, Skip, case, check, nvidia_smi
from testkit.suites.common import chat_item, no_think


METHOD = "bench_serving-aligned-2026-11-19"   # warmup + flush + synchronised start, release-to-last-end window


def _warmup_and_flush(ctx, prompt: list[int], out_len: int) -> dict:
    """bench_serving's warmup (N concurrent requests of the first prompt), then /flush_cache, a
    check that the flush emptied the cache (the warmed prompt reports no cached tokens; flushed
    again afterwards, since the check itself caches it), and a 1 s pause."""
    import concurrent.futures as cf
    import time as _time

    from testkit.client import cached_tokens

    n = int(ctx.model.get("perf.official_warmup", 64))
    info = {"warmup_requests": n}
    if n > 0:
        body = ctx.client.completion_body(prompt, max_tokens=out_len, temperature=0, ignore_eos=True)
        with cf.ThreadPoolExecutor(max_workers=min(n, 64)) as ex:
            codes = list(ex.map(lambda _: ctx.client.post("/v1/completions", body).status_code, range(n)))
        info["warmup_ok"] = sum(c == 200 for c in codes)
        check(info["warmup_ok"] == n, f"warmup: {n - info['warmup_ok']} of {n} requests failed")

    # SGLang / InferGround: /flush_cache (what bench_serving --flush-cache calls); vLLM: /reset_prefix_cache
    # (served with VLLM_SERVER_DEV_MODE=1). A vLLM without it keeps the warmed prompt cached: noted,
    # since it touches only the corpus's first prompt.
    path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"

    def flush() -> int:
        r = ctx.client.post(path, {})
        if r.status_code in (404, 405) and ctx.client.dialect == "vllm":
            info["flush"] = f"{path} unavailable ({r.status_code}); warmed prompt stays cached"
            return r.status_code
        if r.status_code == 400 and "no prefix cache" in r.text:
            # A backend without a prefix cache (a model whose cache is not wired yet; coordinator
            # 2026-11-22) has nothing to flush: noted, the measurement goes on.
            info["flush"] = f"{path}: no prefix cache to flush (400); nothing to clear"
            return r.status_code
        check(r.status_code == 200, f"{path} returned {r.status_code}: {r.text[:120]}")
        info["flush"] = path
        return r.status_code

    flushed = flush() == 200
    probe = ctx.client.post("/v1/completions", ctx.client.completion_body(prompt, max_tokens=1, temperature=0))
    check(probe.status_code == 200, f"flush check request returned {probe.status_code}")
    info["cached_tokens_after_flush"] = cached_tokens(probe.json())
    # bench_serving's flush evicts the device tier; with lower tiers configured the warmed prompt may
    # still be served from them, so the check is strict only for a device-only profile.
    if flushed and list(ctx.model.get("features.cache_tiers") or ["device"]) == ["device"]:
        check(not info["cached_tokens_after_flush"],
              f"/flush_cache left {info['cached_tokens_after_flush']} cached tokens of the warmed prompt")
    flush()
    _time.sleep(1.0)
    return info


def _corpus(ctx) -> list[list[int]]:
    ds = ctx.model.get("perf.official_corpus")
    if not ds:
        raise Skip("profile has no perf.official_corpus")
    d = ctx.data.json(ds)
    prompts = d["prompts"] if isinstance(d, dict) else d
    check(prompts and isinstance(prompts[0], list), "official corpus is not a list of token-id lists")
    return prompts


def _summary(res, n_expect_out=None) -> dict:
    recs = res["records"]
    ok = [r for r in recs if r["ok"]]
    out_tok = sum(r["n_out"] or 0 for r in ok)
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    tpot = [(r["latency"] - r["ttft"]) / (r["n_out"] - 1) for r in ok
            if r["ttft"] is not None and r["n_out"] and r["n_out"] > 1]
    s = {"requests": len(recs), "ok": len(ok), "elapsed_s": round(res["elapsed_s"], 3),
         "output_tokens": out_tok, "output_tok_per_s": round(out_tok / res["elapsed_s"], 1) if res["elapsed_s"] else None,
         "ttft_s": loadgen.percentiles(ttft), "tpot_s": loadgen.percentiles(tpot), **loadgen.stream_stats(ok)}
    if n_expect_out is not None:
        s["short_outputs"] = sum(1 for r in ok if (r["n_out"] or 0) != n_expect_out)
    return s


def hw_snapshot() -> dict:
    """GPU SM clock / power / temperature per GPU and the mean host CPU MHz, for telling clock or
    thermal effects from run-to-run noise (report only; None where a source is unavailable)."""
    import subprocess

    out: dict = {"gpus": None, "host_cpu_mhz": None}
    if nvidia_smi():
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
            rows = []
            for line in q.strip().splitlines():
                vals = [v.strip() for v in line.split(",")]
                num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None  # noqa: E731
                rows.append({"sm_mhz": num(vals[0]), "sm_max_mhz": num(vals[1]), "power_w": num(vals[2]),
                             "temp_c": num(vals[3])})
            out["gpus"] = rows or None
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            pass
    try:
        mhz = [float(line.split(":", 1)[1]) for line in open("/proc/cpuinfo") if line.startswith("cpu MHz")]
        out["host_cpu_mhz"] = round(sum(mhz) / len(mhz), 1) if mhz else None
    except (OSError, ValueError):
        pass
    return out


@case("perf.official", order=0)
def official(ctx):
    """Official C256 8K/1K closed loop; regression vs the InferGround baseline <= gate."""
    prompts = _corpus(ctx)
    prompts = prompts[: ctx.n(len(prompts), 32)]
    out_len = int(ctx.model.get("perf.official_output_len", 1024))
    conc = ctx.n(int(ctx.model.get("perf.official_concurrency", 256)), 16)
    repeats = int(ctx.options.get("perf.repeats", ctx.model.get("perf.official_repeats", 1)))
    items = []
    for p in prompts:
        body = ctx.client.completion_body(p, max_tokens=out_len if not ctx.quick else 32, temperature=0,
                                          ignore_eos=True, stream=True, stream_options={"include_usage": True})
        items.append({"path": "/v1/completions", "body": body, "stream": True})
    runs = []
    ctx.rec.metric("method", METHOD)
    for k in range(repeats):
        warm = _warmup_and_flush(ctx, prompts[0], out_len if not ctx.quick else 32)
        hw_before = hw_snapshot()
        res = loadgen.run(loadgen.LoadSpec(ctx.client.base_url, items, concurrency=conc,
                                           procs=int(ctx.hw.get("load.client_procs", 8)),
                                           out_dir=str(ctx.art_dir / f"official.{k}"), api_key=ctx.client.api_key,
                                           timeout=7200, sync_start=True))
        s = _summary(res, out_len if not ctx.quick else 32)
        s.update(warm, start_spread_s=res.get("start_spread_s"), elapsed_spawn_to_join_s=res.get("elapsed_spawn_to_join_s"))
        s["hw_before"], s["hw_after"] = hw_before, hw_snapshot()   # report only (clocks / power / host MHz)
        check(s["ok"] == len(items), f"run {k}: {len(items) - s['ok']} requests failed")
        check(s["short_outputs"] == 0, f"run {k}: {s['short_outputs']} requests did not produce exactly {out_len} tokens")
        runs.append(s)
        ctx.check_budget()
    tput = statistics.median(r["output_tok_per_s"] for r in runs)
    ctx.rec.metric("runs", runs)
    ctx.rec.metric("output_tok_per_s", tput)
    ctx.median("official.output_tok_per_s", tput)
    ctx.emit_baseline("output_tok_per_s", tput, n=len(runs), extra={"method": METHOD})
    if ctx.mode in ("baseline", "prewarm"):
        return
    for eng in ("sglang", "vllm", "deepinfer"):
        ref = ctx.baselines.find("perf.official", "output_tok_per_s", engine=eng)
        if ref:
            # Report only; an external-harness reference (ref["external"]) is never a gate here.
            ctx.rec.metric(f"vs_{eng}", round(tput / ref["mean"], 3))
            if ref.get("method") != METHOD:
                ctx.rec.metric(f"vs_{eng}_method", ref.get("method") or "spawn-join (before 2026-11-19)")
    base = ctx.baselines.find("perf.official", "output_tok_per_s", engine="inferground")
    if base is None:
        raise InfraError("no InferGround baseline perf.official/output_tok_per_s (the regression gate needs one)")
    if base.get("method") != METHOD:
        raise InfraError(f"InferGround perf baseline measured with method {base.get('method') or 'spawn-join'}, "
                         f"this run with {METHOD}: re-record the baseline")
    reg = (base["mean"] - tput) / base["mean"]
    ctx.rec.baseline_ref = f"inferground:{base['mean']}"
    ctx.rec.metric("regression", round(reg, 4))
    ctx.rec.gate("perf_regression_max", reg, metric="regression")


LATENCY_METHOD = "warmup+flush-2026-11-25"   # before: no warmup (reports mark those numbers "not warmed up")


def _latency_warmup(ctx, item: dict, conc: int) -> dict:
    """Untimed warmup of one latency level: `conc` concurrent copies of the
    level's first request (same path, body and max_tokens), so kernels built per decode batch size
    are built before the clock starts; then the engine's prefix-cache flush and a 1 s pause. The
    same for every engine; one that cannot flush is recorded as flush = unsupported, never skipped."""
    import concurrent.futures as cf
    import time as _time

    with cf.ThreadPoolExecutor(max_workers=min(conc, 64)) as ex:
        codes = list(ex.map(lambda _: ctx.client.post(item["path"], item["body"]).status_code, range(conc)))
    info = {"warmup_requests": conc, "warmup_ok": sum(c == 200 for c in codes)}
    check(info["warmup_ok"] == conc, f"warmup: {conc - info['warmup_ok']} of {conc} requests failed")
    path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"
    r = ctx.client.post(path, {})
    info["flush"] = path if r.status_code == 200 else f"unsupported ({path} {r.status_code})"
    _time.sleep(1.0)
    return info


def _latency(ctx, conc: int, n: int):
    rows = ctx.data.jsonl("prompts-512")
    items = [chat_item(ctx, [{"role": "user", "content": r["prompt"]}], keep_text=False, stream=True,
                       max_tokens=int(ctx.model.get("perf.latency_max_tokens", 256)), temperature=0, ignore_eos=True,
                       stream_options={"include_usage": True}, **no_think(ctx)) for r in rows]
    warm = _latency_warmup(ctx, items[0], conc)
    ctx.rec.metric("latency_method", LATENCY_METHOD)
    for k, v in warm.items():
        ctx.rec.metric(k, v)
    res = loadgen.run(loadgen.LoadSpec(ctx.client.base_url, items, concurrency=conc,
                                       procs=int(ctx.hw.get("load.client_procs", 8)), out_dir=str(ctx.art_dir / f"lat.c{conc}"),
                                       api_key=ctx.client.api_key, total=n, timeout=3600))
    s = _summary(res)
    check(s["ok"] == n, f"{n - s['ok']} requests failed")
    for k, v in s.items():
        ctx.rec.metric(k, v)
    ctx.median(f"c{conc}.ttft_p50_s", s["ttft_s"]["p50"])
    ctx.median(f"c{conc}.tpot_p50_s", s["tpot_s"]["p50"])


@case("perf.latency.c1", order=1)
def latency_c1(ctx):
    """C1 TTFT / TPOT / ITL (per event and per decode step) percentiles (report only)."""
    _latency(ctx, 1, ctx.n(32, 4))


@case("perf.latency.c16", order=2)
def latency_c16(ctx):
    """C16 TTFT / TPOT / ITL (per event and per decode step) percentiles (report only)."""
    _latency(ctx, 16, ctx.n(256, 16))


@case("perf.latency.c64", order=3)
def latency_c64(ctx):
    """C64 TTFT / TPOT / ITL (per event and per decode step) percentiles (report only)."""
    _latency(ctx, 64, ctx.n(512, 32))


@case("perf.cache_hit", order=4)
def cache_hit(ctx):
    """Shared-system-prompt load with prefix hits vs forced misses (report only).

    The shared prefix is warmed by one request before the hit run (r1 2026-11-21: without it the
    first 64 concurrent requests all prefilled the prefix cold, TTFT p50 2.0 s, max 7.5 s). Every
    miss request has its own cache_salt and must report no cached tokens; if misses hit, the
    comparison means nothing and the case fails (r1, on a build whose salt was not honoured:
    512/512 'misses' hit 3584 tokens). ttft_p50_speedup = miss TTFT p50 / hit TTFT p50: > 1 means
    hits are faster."""
    import uuid

    from testkit.suites.cache import _doc

    sys_prompt = _doc(ctx, 5, int(ctx.model.get("cache.system_chars", 16000)), uuid.uuid4().hex[:8])
    qs = [r["prompt"][:400] for r in ctx.data.jsonl("prompts-512")[: ctx.n(512, 32)]]

    def item(q, extra):
        return chat_item(ctx, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                         keep_text=False, stream=True, max_tokens=128, temperature=0, ignore_eos=True,
                         stream_options={"include_usage": True}, **no_think(ctx), **extra)

    def load(items, name, conc):
        return loadgen.run(loadgen.LoadSpec(ctx.client.base_url, items, concurrency=conc,
                                            procs=int(ctx.hw.get("load.client_procs", 8)),
                                            out_dir=str(ctx.art_dir / name), api_key=ctx.client.api_key, timeout=3600))
    warm = load([item("Say ok.", {})], "cachehit.warm", 1)
    check(all(r["ok"] for r in warm["records"]), "warm-up request for the shared prefix failed")
    out, cached = {}, {}
    for mode in ("hit", "miss"):
        items = [item(q, {"cache_salt": uuid.uuid4().hex} if mode == "miss" else {}) for q in qs]
        res = load(items, f"cachehit.{mode}", ctx.n(64, 8))
        out[mode] = _summary(res)
        cached[mode] = [int(r.get("cached") or 0) for r in res["records"] if r["ok"]]
    ctx.rec.metric("hit", out["hit"])
    ctx.rec.metric("miss", out["miss"])
    page = int(ctx.model.get("cache.page_tokens", 128))
    ctx.rec.metric("hit_requests_cached", f"{sum(1 for c in cached['hit'] if c >= page)}/{len(cached['hit'])}")
    ctx.rec.metric("miss_requests_cached", f"{sum(1 for c in cached['miss'] if c >= page)}/{len(cached['miss'])}")
    if out["miss"]["ttft_s"]["p50"] and out["hit"]["ttft_s"]["p50"]:
        ctx.rec.metric("ttft_p50_speedup", round(out["miss"]["ttft_s"]["p50"] / out["hit"]["ttft_s"]["p50"], 2))
    check(not any(c >= page for c in cached["miss"]),
          f"{sum(1 for c in cached['miss'] if c >= page)} 'miss' requests (fresh cache_salt) hit the cache: "
          "salt isolation broken, hit vs miss not comparable")


from testkit.suites import perf_mix  # noqa: E402,F401  (registers perf.mix)
from testkit.suites import perf_agent  # noqa: E402,F401  (registers perf.agent)
