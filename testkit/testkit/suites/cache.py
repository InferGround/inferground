"""cache: cross-request cache hit ratio and throughput under realistic loads.

Hit ratio = sum(cached_tokens) / sum(cacheable prompt tokens), where the
cacheable part of a request is the prefix it shares with earlier requests of
the same workload (page-rounded down). Output equivalence of hits is judged in
correctness.cache_equiv.*; this suite judges that hits happen, that eviction
under a working set twice the host tier is error free, and that the disk tier
survives a restart.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import time
import uuid
from pathlib import Path

from testkit.client import Client, cached_tokens
from testkit.core import InfraError, Skip, case, check
from testkit.suites.common import (IMAGE_QUESTIONS, chat_item, failed, host_tier_bytes, host_tier_restart, image_content, no_think,
                                   run_items, vision_images)


def _page(ctx) -> int:
    return int(ctx.model.get("cache.page_tokens", 128))


def _floor_page(n: int, page: int) -> int:
    return (n // page) * page


def _hit_ratio(cached: list, cacheable: list) -> float | None:
    tot = sum(cacheable)
    if tot <= 0:
        return None
    return min(1.0, sum(c or 0 for c in cached) / tot)


def _doc(ctx, k: int, chars: int, tag: str) -> str:
    convs = ctx.data.jsonl("conversations-256")
    parts, i = [f"Document {tag}-{k}."], k
    while sum(len(p) for p in parts) < chars:
        parts.extend(convs[i % len(convs)]["turns"])
        i += 7
    return "\n\n".join(parts)[:chars]


# ---------------------------------------------------------------------------
# multi-turn conversations: each turn re-sends the whole history


def _converse(base_url, api_key, served, convs, extra, max_tokens, timeout):
    c = Client(base_url, api_key=api_key, timeout=timeout, served_name=served)
    out = []
    try:
        for conv in convs:
            msgs = []
            prev_prompt = 0
            for t, turn in enumerate(conv["turns"]):
                msgs.append({"role": "user", "content": turn})
                t0 = time.monotonic()
                try:
                    d = c.chat(msgs, max_tokens=max_tokens, temperature=0, **extra)
                except Exception as exc:  # noqa: BLE001
                    out.append({"ok": False, "err": str(exc)[:200]})
                    break
                u = d["usage"]
                out.append({"ok": True, "turn": t, "prompt": u["prompt_tokens"], "out": u["completion_tokens"],
                            "cached": cached_tokens(d), "prev_prompt": prev_prompt, "lat": time.monotonic() - t0})
                msgs.append({"role": "assistant", "content": d["choices"][0]["message"].get("content") or ""})
                prev_prompt = u["prompt_tokens"]
    finally:
        c.close()
    return out


@case("cache.multi_turn")
def multi_turn(ctx):
    """Multi-turn chat: turn t re-uses turn t-1's prompt + reply; hit ratio >= gate."""
    convs = ctx.data.jsonl("conversations-256")[: ctx.n(256, 8)]
    procs = int(ctx.hw.get("load.client_procs", 8))
    groups = [convs[i::procs * 4] for i in range(procs * 4)]
    groups = [g for g in groups if g]
    t0 = time.monotonic()
    recs = []
    with cf.ProcessPoolExecutor(max_workers=min(procs, len(groups)), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_converse, ctx.client.base_url, ctx.client.api_key, ctx.served_name, g, no_think(ctx),
                          int(ctx.model.get("cache.reply_tokens", 128)), ctx.client.timeout) for g in groups]
        for f in futs:
            recs.extend(f.result())
    wall = time.monotonic() - t0
    bad = [r for r in recs if not r["ok"]]
    check(not bad, f"{len(bad)} turns failed: {bad[0]['err'] if bad else ''}")
    later = [r for r in recs if r["turn"] > 0]
    page = _page(ctx)
    # The reply of turn t-1 may re-tokenize differently once inside the template, so only
    # the previous prompt is counted as cacheable (a conservative lower bound).
    cacheable = [_floor_page(min(r["prev_prompt"], r["prompt"]), page) for r in later]
    ratio = _hit_ratio([r["cached"] for r in later], cacheable)
    ctx.rec.metric("turns", len(recs))
    ctx.rec.metric("hit_ratio", round(ratio, 4) if ratio is not None else None)
    ctx.rec.metric("prompt_tok_per_s", round(sum(r["prompt"] for r in recs) / wall, 1))
    ctx.rec.metric("wall_s", round(wall, 1))
    check(all(r["cached"] is not None for r in later), "usage.prompt_tokens_details.cached_tokens missing")
    ctx.rec.gate("cache_hit_ratio_min", ratio, metric="hit_ratio")
    ctx.median("multi_turn.hit_ratio", ratio)


CONC_LEVELS = (1, 16, 64)


def _converse_sys(base_url, api_key, served, system, convs, extra, max_tokens, timeout):
    """_converse with a shared system prompt in front of every conversation."""
    c = Client(base_url, api_key=api_key, timeout=timeout, served_name=served)
    out = []
    try:
        for conv in convs:
            msgs = [{"role": "system", "content": system}]
            for t, turn in enumerate(conv["turns"]):
                msgs.append({"role": "user", "content": turn})
                try:
                    d = c.chat(msgs, max_tokens=max_tokens, temperature=0, **extra)
                except Exception as exc:  # noqa: BLE001
                    out.append({"ok": False, "err": str(exc)[:200]})
                    break
                u = d["usage"]
                out.append({"ok": True, "turn": t, "prompt": u["prompt_tokens"], "cached": cached_tokens(d)})
                msgs.append({"role": "assistant", "content": d["choices"][0]["message"].get("content") or ""})
    finally:
        c.close()
    return out


def _converse_sys_groups(base_url, api_key, served, system, groups, extra, max_tokens, timeout):
    """One client process: its share of the in-flight conversations, one thread each."""
    out = []
    with cf.ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        futs = [ex.submit(_converse_sys, base_url, api_key, served, system, g, extra, max_tokens, timeout)
                for g in groups]
        for f in futs:
            out.extend(f.result())
    return out


def _pcts(xs: list) -> dict:
    xs = sorted(xs)
    if not xs:
        return {}
    at = lambda q: xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]  # noqa: E731
    return {"p10": at(0.1), "p50": at(0.5), "p90": at(0.9), "n": len(xs)}


@case("cache.concurrent_hit")
def concurrent_hit(ctx):
    """Hit ratio under load (report only): multi-turn conversations that
    re-send the whole history behind a shared system prompt, at concurrency 1, 16 and 64 (that many
    conversations in flight). Each level has its own conversations and its own system prompt, so
    no level warms another. Reported per level: sum(cached_tokens) / sum(prompt_tokens), the
    per-request cached-token and hit-fraction distributions, and the reference's ratio beside it."""
    convs = ctx.data.jsonl("conversations-256")
    per_level = {1: ctx.n(16, 2), 16: ctx.n(64, 4), 64: ctx.n(128, 8)}
    start, report = 0, {}
    for conc in CONC_LEVELS:
        mine = convs[start: start + per_level[conc]]
        start += per_level[conc]
        system = _doc(ctx, 11 + conc, int(ctx.model.get("cache.concurrent_system_chars", 6000)),
                      f"c{conc}-{uuid.uuid4().hex[:8]}")
        workers = min(conc, len(mine))
        groups = [mine[i::workers] for i in range(workers)]
        # Spread over the client processes (one Python process with 64 threads saturates a core on
        # the request bodies and trips the host guard): process k runs groups k, k + procs, ...
        procs = max(1, min(int(ctx.hw.get("load.client_procs", 8)), len(groups)))
        t0 = time.monotonic()
        recs = []
        with cf.ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_converse_sys_groups, ctx.client.base_url, ctx.client.api_key, ctx.served_name, system,
                              groups[k::procs], no_think(ctx), int(ctx.model.get("cache.reply_tokens", 128)),
                              ctx.client.timeout) for k in range(procs)]
            for f in futs:
                recs.extend(f.result())
        bad = [r for r in recs if not r["ok"]]
        check(not bad, f"c{conc}: {len(bad)} turns failed: {bad[0]['err'] if bad else ''}")
        missing = sum(1 for r in recs if r["cached"] is None)
        if missing == len(recs):
            if ctx.mode in ("baseline", "prewarm"):
                # A reference that reports no cached_tokens at all records nothing here
                # (reference non-compliant), rather than failing the row.
                raise Skip("reference returns no usage.prompt_tokens_details.cached_tokens (non-compliant)")
            check(False, "usage.prompt_tokens_details.cached_tokens missing on every request")
        # An engine may leave the field out when nothing was cached: counted as 0, reported.
        prompt, cached = sum(r["prompt"] for r in recs), sum(r["cached"] or 0 for r in recs)
        ratio = cached / prompt if prompt else None
        later = [r for r in recs if r["turn"] > 0]
        level = {"requests": len(recs), "wall_s": round(time.monotonic() - t0, 1), "client_procs": procs,
                 "cached_field_missing": missing,
                 "hit_ratio": round(ratio, 4) if ratio is not None else None,
                 "hit_ratio_later_turns": round(sum(r["cached"] or 0 for r in later) / max(1, sum(r["prompt"] for r in later)), 4),
                 "cached_tokens": _pcts([r["cached"] or 0 for r in recs]),
                 "hit_fraction": _pcts([round((r["cached"] or 0) / r["prompt"], 3) for r in recs if r["prompt"]]),
                 "zero_hit_requests": sum(1 for r in recs if not r["cached"])}
        ctx.emit_baseline(f"hit_ratio@c{conc}", ratio or 0.0, n=len(recs))
        if ctx.mode not in ("baseline", "prewarm"):
            ref = ctx.baselines.find(ctx.rec.case_id, f"hit_ratio@c{conc}")
            level["reference"] = ({"engine": ref["provenance"]["engine"], "hit_ratio": round(ref["mean"], 4)}
                                  if ref else None)
        report[f"c{conc}"] = level
        ctx.median(f"concurrent_hit.c{conc}", ratio)
    ctx.rec.metric("levels", report)
    ctx.rec.note("report only: no gate")


@case("cache.shared_system")
def shared_system(ctx):
    """Long shared system prompt + distinct questions: hit ratio on the system prefix >= gate."""
    sys_prompt = _doc(ctx, 0, int(ctx.model.get("cache.system_chars", 16000)), uuid.uuid4().hex[:8])
    qs = [r["prompt"][:400] for r in ctx.data.jsonl("prompts-512")[: ctx.n(512, 32)]]
    warm = chat_item(ctx, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Say ok."}],
                     max_tokens=4, temperature=0, **no_think(ctx))
    w = run_items(ctx, [warm], name="shared.warm", concurrency=1)
    check(not failed(w), "warm-up request failed")
    sys_tokens = w["records"][0]["n_in"] or 0
    items = [chat_item(ctx, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                       max_tokens=int(ctx.model.get("cache.reply_tokens", 128)), temperature=0, **no_think(ctx))
             for q in qs]
    res = run_items(ctx, items, name="shared")
    bad = failed(res)
    check(not bad, f"{len(bad)} requests failed")
    page = _page(ctx)
    # Cacheable: the system prompt part of the warm-up request minus the short user turn.
    cacheable = [_floor_page(max(0, sys_tokens - 32), page)] * len(res["records"])
    ratio = _hit_ratio([r["cached"] for r in res["records"]], cacheable)
    out_tok = sum(r["n_out"] or 0 for r in res["records"])
    ctx.rec.metric("system_tokens", sys_tokens)
    ctx.rec.metric("hit_ratio", round(ratio, 4) if ratio is not None else None)
    ctx.rec.metric("output_tok_per_s", round(out_tok / res["elapsed_s"], 1))
    ctx.rec.gate("cache_hit_ratio_min", ratio, metric="hit_ratio")
    ctx.median("shared_system.hit_ratio", ratio)


@case("cache.long_doc")
def long_doc(ctx):
    """One long document, many questions about it: hit ratio on the document >= gate."""
    chars = int(ctx.model.get("cache.long_doc_chars", 120000))
    doc = _doc(ctx, 1, chars if not ctx.quick else 8000, uuid.uuid4().hex[:8])
    qs = ["What is the main topic of the document?", "List three named entities in the document.",
          "Summarise the second paragraph.", "What questions does the document raise?",
          "Give a title for the document.", "What tone is the document written in?",
          "Which part of the document is the most technical?", "Translate the first sentence into French."]
    qs = (qs * 4)[: ctx.n(32, 8)]
    warm_item = chat_item(ctx, [{"role": "user", "content": doc + "\n\nSay ok."}], max_tokens=4, temperature=0,
                          **no_think(ctx))
    warm = run_items(ctx, [warm_item], name="doc.warm", concurrency=1)
    check(not failed(warm), "warm-up request failed")
    doc_tokens = warm["records"][0]["n_in"] or 0
    items = [chat_item(ctx, [{"role": "user", "content": doc + "\n\n" + q}],
                       max_tokens=int(ctx.model.get("cache.reply_tokens", 128)), temperature=0, **no_think(ctx))
             for q in qs]
    res = run_items(ctx, items, name="doc", concurrency=8)
    check(not failed(res), "requests failed")
    cacheable = [_floor_page(max(0, doc_tokens - 32), _page(ctx))] * len(res["records"])
    ratio = _hit_ratio([r["cached"] for r in res["records"]], cacheable)
    # Like-for-like latency: the cold request (whole document prefilled, 4 tokens, alone) is sent
    # again once the document is cached. The questions' latency (128-token replies, 8 at a time) is
    # mostly decode and is not comparable with the cold request (r1 2026-11-21 read 1.53 vs 1.79 s).
    again = run_items(ctx, [warm_item], name="doc.hit1", concurrency=1)
    check(not failed(again), "cached repeat of the cold request failed")
    lat = sorted(r["latency"] for r in res["records"])
    ctx.rec.metric("doc_tokens", doc_tokens)
    ctx.rec.metric("hit_ratio", round(ratio, 4) if ratio is not None else None)
    ctx.rec.metric("cold_latency_s", round(warm["records"][0]["latency"], 3))
    ctx.rec.metric("hit_latency_s", round(again["records"][0]["latency"], 3))
    ctx.rec.metric("hit_cached_tokens", again["records"][0]["cached"])
    ctx.rec.metric("questions_latency_p50_s", round(lat[len(lat) // 2], 3))
    ctx.rec.gate("cache_hit_ratio_min", ratio, metric="hit_ratio")


@case("cache.eviction_pressure")
def eviction_pressure(ctx):
    """Working set 2x the host tier: no errors while evicting; the server stays healthy. The host tier
    is off by default: a server testkit launched is relaunched with it on, and restored after. A model
    with no host tier (features.cache_tiers without "host") that gives cache.device_pool_tokens is not
    relaunched; its working set is 2x the device pool instead."""
    restore = None if _device_pool_only(ctx) else host_tier_restart(ctx)
    try:
        _eviction_pressure(ctx)
    finally:
        if restore is not None:
            ctx.restart(*restore)


def _device_pool_only(ctx) -> bool:
    """No host tier in the profile and a device pool size to evict against."""
    tiers = list(ctx.model.get("features.cache_tiers") or [])
    return "host" not in tiers and bool(ctx.model.get("cache.device_pool_tokens"))


def _eviction_pressure(ctx):
    doc_chars = int(ctx.model.get("cache.eviction_doc_chars", 32000))
    if _device_pool_only(ctx):
        pool = int(ctx.model.get("cache.device_pool_tokens"))
        ctx.rec.metric("host_tier", "none (device pool only)")
        ctx.rec.metric("device_pool_tokens", pool)
        tokens = 2 * pool
    else:
        bpt = int(ctx.model.get("cache.kv_bytes_per_token", 0) or 0)
        host = host_tier_bytes(ctx)
        tokens = 2 * host // bpt if bpt and host else 0
    if ctx.quick or not tokens:
        n_docs = ctx.n(64, 16)
        ctx.rec.note("quick mode or no kv_bytes_per_token / kv_host_cache / device_pool_tokens: "
                     "fixed small working set")
    else:
        ctx.rec.metric("working_set_tokens", tokens)
        n_docs = int(tokens // max(1, doc_chars // 4)) + 1
        # A small per-token footprint makes "2x the host tier" more documents than two passes can
        # send in the suite budget (134218 for 1 KB/token); capped, and the uncapped size reported.
        cap = int(ctx.options.get("cache.eviction_max_docs") or ctx.model.get("cache.eviction_max_docs", 4096))
        ctx.rec.metric("docs_uncapped", n_docs)
        n_docs = min(n_docs, cap)
    tag = uuid.uuid4().hex[:8]
    items = [chat_item(ctx, [{"role": "user", "content": _doc(ctx, k, doc_chars if not ctx.quick else 4000, tag) +
                              "\n\nSay ok."}], max_tokens=2, temperature=0, keep_text=False, **no_think(ctx))
             for k in range(n_docs)]
    ctx.rec.metric("docs", n_docs)
    errors = 0
    passes = []
    for p in range(2):  # two passes over the working set: the second evicts what the first wrote
        res = run_items(ctx, items, name=f"evict.{p}")
        errors += len(failed(res))
        passes.append(round(res["elapsed_s"], 1))
        ctx.check_budget()
    ctx.rec.metric("pass_wall_s", passes)
    ctx.rec.metric("errors", errors)
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after eviction pressure")
    ctx.rec.gate("cache_unexpected_errors_max", errors, metric="errors")


@case("cache.disk_restart", managed_only=True, requires=("cache_tiers:disk",))
def disk_restart(ctx):
    """After a restart the disk tier still serves hits (host tier is volatile)."""
    from testkit.suites.correctness import DEFAULT_DISK_ARGS

    disk_args = [a.replace("{out}", str(Path(ctx.out_dir).resolve())) for a in (ctx.model.get("cache.disk_args") or DEFAULT_DISK_ARGS)]
    # the disk tier sits behind the host tier, which is off by default: relaunched with both on
    restore = host_tier_restart(ctx, disk_args)
    try:
        sys_prompt = _doc(ctx, 3, int(ctx.model.get("cache.system_chars", 16000)), uuid.uuid4().hex[:8])
        item = chat_item(ctx, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Say ok."}],
                         max_tokens=4, temperature=0, **no_think(ctx))
        first = run_items(ctx, [item], name="disk.first", concurrency=1)
        check(not failed(first), "first request failed")
        time.sleep(2.0)
        ctx.restart(list(ctx.server.extra_args))
        again = run_items(ctx, [item], name="disk.after_restart", concurrency=1)
        check(not failed(again), "request after restart failed")
        c = again["records"][0]["cached"] or 0
        ctx.rec.metric("cached_after_restart", c)
        ctx.rec.metric("prompt_tokens", again["records"][0]["n_in"])
        check(c >= _page(ctx), f"no disk-tier hit after restart (cached_tokens={c})")
    finally:
        if restore is not None:
            ctx.restart(*restore)


# ---------------------------------------------------------------------------
# requests with images and the prefix cache


def _image_timeout(ctx) -> float:
    """Per-request limit of cache.image_prefix: above the slowest legitimate image request, so a slow
    one is not taken for a hang. cache.image_timeout_s, else 3 x vision.dispatch_budget_s (the
    engine's per-dispatch vision budget, default 20 s) + 60 s of queueing."""
    t = ctx.options.get("cache.image_timeout_s") or ctx.model.get("cache.image_timeout_s")
    if t:
        return float(t)
    return 3.0 * float(ctx.model.get("vision.dispatch_budget_s", 20)) + 60.0


@case("cache.image_prefix", requires=("model.vision",))
def image_prefix(ctx):
    """Requests with images and the prefix cache (profile cache.image_requests:
    "bypass" = an image request never reads or writes the cache, "cached" = it may hit). Steps, each
    followed by /health 200 and each request bounded by _image_timeout (a hang fails, a slow request
    does not):
      1 the same image request twice, greedy: identical replies; cached_tokens 0 both times (bypass)
        or > 0 the second time (cached);
      2 a ~4k-token text prefix P warmed on every DP rank (cache.dp_ranks copies at once: a router without
        prefix affinity spreads them one per rank, each rank caches only what it served), 8 image
        requests, then P + a new question: P still hits;
      3 one image with question A and with question B, then a flush and both again cold: each reply
        equals its cold reply (no answer borrowed from another request's cache);
      4 32 at once, half image requests, half P + a question: all finish, the text half still hits;
      5 (cached only) another image, the bare text and a new salt do not hit the image request's cache
        (_image_isolation). With features.routed_dp_rank, steps 1 and 5 are pinned to rank 0.
    Functional checks only; references report the same readings."""
    mode = ctx.model.get("cache.image_requests")
    if mode not in ("bypass", "cached", "text_prefix"):
        raise InfraError(f"profile [cache].image_requests {mode!r}: 'bypass', 'cached' or 'text_prefix' (how the "
                         "engine caches requests with images)")
    tmo = _image_timeout(ctx)
    ctx.rec.metric("image_requests", mode)
    ctx.rec.metric("request_timeout_s", tmo)
    pics = vision_images(ctx)
    big = pics[-1]
    nt = no_think(ctx)
    page = _page(ctx)

    # With features.routed_dp_rank the steps that need a hit on one rank's cache (1 and 5) pin every
    # request to rank 0, so they judge the engine's cache and not the router's placement.
    pin = {"routed_dp_rank": 0} if ctx.has("features.routed_dp_rank") else {}
    ctx.rec.metric("pinned_rank", pin.get("routed_dp_rank"))

    def img_item(q, image, max_tokens=64, **kw):
        return chat_item(ctx, [{"role": "user", "content": image_content(q, image)}], max_tokens=max_tokens,
                         temperature=0, **nt, **kw)

    def healthy(step):
        h = ctx.client.get("/health")
        check(h.status_code == 200, f"step {step}: /health {h.status_code}")

    def ok(res, what):
        bad = failed(res)
        check(not bad, f"{what}: {len(bad)} of {len(res['records'])} requests failed or timed out "
                       f"(limit {tmo:.0f} s): {str(bad[0].get('err'))[:120] if bad else ''}")
        return res["records"]

    def reply(r):
        return (r.get("text") or "").split("\x00")[-1]

    # 1: the same image request twice (the largest image: the vision budget's path)
    recs = [ok(run_items(ctx, [img_item(IMAGE_QUESTIONS[0], big, **pin)], name=f"img.same{i}", concurrency=1,
                         timeout=tmo), "step 1")[0] for i in range(2)]
    cached1 = [r["cached"] for r in recs]
    ctx.rec.metric("step1_cached_tokens", cached1)
    check(reply(recs[0]) == reply(recs[1]), "step 1: the same greedy image request replied differently")
    if mode == "bypass":
        check(all(c == 0 for c in cached1), f"step 1: an image request reported cached tokens {cached1} (bypass)")
    elif mode == "text_prefix":
        # at most the whole pages of the text before the image: the same question as text alone
        # (template included) bounds it from above
        q = ok(run_items(ctx, [chat_item(ctx, [{"role": "user", "content": IMAGE_QUESTIONS[0]}], max_tokens=1,
                                         temperature=0, cache_salt=uuid.uuid4().hex, **nt, **pin)],
                         name="img.same.text", concurrency=1, timeout=tmo), "step 1 text")[0]
        bound = _floor_page(int(q.get("n_in") or 0), page)
        ctx.rec.metric("step1_text_prefix_bound", bound)
        check(all((c or 0) <= bound for c in cached1),
              f"step 1: image requests hit {cached1} cached tokens, more than the text before the image ({bound})")
    else:
        check((cached1[1] or 0) > 0, f"step 1: the repeated image request reported no cached tokens {cached1}")
    healthy(1)

    # 2: a text prefix keeps hitting around image requests
    prefix = _doc(ctx, 3, 16000 if not ctx.quick else 3000, uuid.uuid4().hex[:8])

    def text_item(q):
        return chat_item(ctx, [{"role": "user", "content": prefix + "\n\n" + q}], max_tokens=16, temperature=0, **nt)

    ranks = int(ctx.model.get("cache.dp_ranks", 1))
    warm = ok(run_items(ctx, [text_item("Say ok.")] * ranks, name="img.p.warm", concurrency=ranks, timeout=tmo),
              "step 2 warm")[0]
    ctx.rec.metric("dp_ranks_warmed", ranks)
    p_tokens = int(warm.get("n_in") or 0)
    # the whole pages of P less its template's end, or less the tokens the model always recomputes
    # (cache.uncached_tail_tokens) when that is more
    want = _floor_page(max(0, p_tokens - max(64, int(ctx.model.get("cache.uncached_tail_tokens", 0) or 0))), page)
    ok(run_items(ctx, [img_item(IMAGE_QUESTIONS[i % 3], pics[(i * 5) % len(pics)]) for i in range(8)],
                 name="img.between", concurrency=8, timeout=tmo), "step 2 images")
    after = ok(run_items(ctx, [text_item("Give the document a title.")], name="img.p.after", concurrency=1,
                         timeout=tmo), "step 2 text")[0]
    ctx.rec.metric("step2", {"prefix_tokens": p_tokens, "cached_after_images": after["cached"], "want_at_least": want})
    check(after["cached"] is not None and after["cached"] >= want,
          f"step 2: the text prefix hit {after['cached']} cached tokens after image requests, want >= {want}")
    healthy(2)

    # 3: one image, two questions, warm vs cold
    qa, qb = "What colours dominate this image?", "Is there any text in this image?"
    img = pics[len(pics) // 2]
    warm3 = ok(run_items(ctx, [img_item(qa, img), img_item(qb, img)], name="img.ab", concurrency=1, timeout=tmo),
               "step 3")
    flush = ctx.client.post("/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache", {})
    ctx.rec.metric("step3_flush", flush.status_code)
    cold3 = ok(run_items(ctx, [img_item(qa, img), img_item(qb, img)], name="img.ab.cold", concurrency=1, timeout=tmo),
               "step 3 cold")
    same = [reply(w) == reply(c) for w, c in zip(warm3, cold3)]
    ctx.rec.metric("step3_same_as_cold", same)
    check(all(same), f"step 3: replies differ from their cold runs {same} (an answer taken from another request)")
    healthy(3)

    # 4: image and text requests at once
    ok(run_items(ctx, [text_item("Say ok.")] * ranks, name="img.p.rewarm", concurrency=ranks, timeout=tmo),
       "step 4 warm")
    items = []
    for i in range(16):
        items.append(img_item(IMAGE_QUESTIONS[i % 3], pics[i % len(pics)], max_tokens=128))
        items.append(text_item(f"Question {i}: name one subject the document mentions."))
    t0 = time.monotonic()
    recs4 = ok(run_items(ctx, items, name="img.mixed", concurrency=32, timeout=tmo), "step 4")
    text_cached = [r["cached"] for i, r in enumerate(recs4) if i % 2 == 1]
    img_cached = [r["cached"] for i, r in enumerate(recs4) if i % 2 == 0]
    ctx.rec.metric("step4", {"wall_s": round(time.monotonic() - t0, 1), "text_cached_min": min(c or 0 for c in text_cached),
                             "image_cached_max": max(c or 0 for c in img_cached), "want_at_least": want})
    check(all((c or 0) >= want for c in text_cached),
          f"step 4: text requests beside image requests hit less than {want}: {sorted(c or 0 for c in text_cached)[:4]}")
    if mode == "bypass":
        check(all((c or 0) == 0 for c in img_cached), "step 4: image requests reported cached tokens (bypass)")
    healthy(4)
    if mode in ("cached", "text_prefix"):
        _image_isolation(ctx, pin, nt, tmo, ok, healthy, mode)


def _tail_suffix(ctx, tail: int) -> str:
    """Text appended to a prompt so it runs at least ``tail`` tokens past what it shares with another."""
    filler = "The passage above is complete and nothing has been left out of it. "
    for k in range(1, 4096):
        s = "\n\n" + filler * k
        if len(ctx.client.tokenize(s)) >= tail:
            return s
    raise InfraError(f"no suffix of {tail} tokens")


def _image_isolation(ctx, pin: dict, nt: dict, tmo: float, ok, healthy, mode: str = "cached") -> None:
    """Step 5 (image_requests = "cached"): a cached image request must not lend its cache to another
    request. One long text T, then an image A (warmed, then repeated: it must hit); with the same salt
    T + another image B of the same size (the same token ids on engines that stand an image in for
    pad tokens), T alone, and T + A under a new salt. cache.image_isolation = "request" (the image
    content keys the whole request, as SGLang's extra key) requires 0 cached tokens for all three;
    without it the first two are reported only; a new salt is always 0.
    image_requests = "text_prefix" (only the text before the first image is cached, whole pages): the
    repeat, the other image and the bare text each hit the pages of T (at least those of T less 64
    tokens of template, at most those of T alone) and nothing of the image; a new salt is 0."""
    import base64

    from testkit.suites.common import _synthetic_png

    rule = ctx.model.get("cache.image_isolation")
    text = _doc(ctx, 2, 6000 if not ctx.quick else 1500, uuid.uuid4().hex[:8]) + "\n\nWhat does the picture add to this?"
    a, b = ({"mime": "image/png", "b64": base64.b64encode(_synthetic_png(448, 336, shade)).decode()} for shade in (11, 200))
    salt, other = uuid.uuid4().hex, uuid.uuid4().hex

    def send(name, content, s):
        it = chat_item(ctx, [{"role": "user", "content": content}], max_tokens=16, temperature=0, cache_salt=s, **nt, **pin)
        return ok(run_items(ctx, [it], name=f"img.iso.{name}", concurrency=1, timeout=tmo), f"step 5 {name}")[0]["cached"]

    # A model that recomputes the last cache.uncached_tail_tokens of every prompt (and can resume only at
    # a stored state) cannot hit the shared text from the bare text T: T itself is too short past the
    # image's page. The bare-text request is then T plus a suffix of at least that many tokens, so its
    # own limit lies beyond the pages the image request stored, and it must hit exactly what "same" hit.
    tail = int(ctx.model.get("cache.uncached_tail_tokens", 0) or 0)
    text_only = text + _tail_suffix(ctx, tail) if tail else text
    ctx.rec.metric("step5_text_only_suffix", bool(tail))
    got = {"warm": send("warm", image_content(text, a), salt), "same": send("same", image_content(text, a), salt),
           "other_image": send("other_image", image_content(text, b), salt),
           "text_only": send("text_only", text_only, salt),
           "new_salt": send("new_salt", image_content(text, a), other)}
    ctx.rec.metric("step5_cached_tokens", got)
    if mode == "text_prefix":
        it = chat_item(ctx, [{"role": "user", "content": text}], max_tokens=1, temperature=0,
                       cache_salt=uuid.uuid4().hex, **nt, **pin)
        n_t = int(ok(run_items(ctx, [it], name="img.iso.size", concurrency=1, timeout=tmo), "step 5 size")[0].get("n_in") or 0)
        page = _page(ctx)
        lo, hi = _floor_page(max(0, n_t - 64), page), _floor_page(n_t, page)
        ctx.rec.metric("step5_text_prefix_range", [lo, hi])
        bad = {k: got[k] for k in ("same", "other_image", "text_only") if not lo <= (got[k] or 0) <= hi}
        check(not bad, f"step 5: hits outside the pages of the text before the image [{lo}, {hi}]: {bad} "
                       "(image_requests = text_prefix)")
        if tail:   # the bare text (with its suffix) reaches the same stored pages as the repeat
            check(got["text_only"] == got["same"], f"step 5: the bare text plus a {tail}-token suffix hit "
                  f"{got['text_only']}, the repeated image request {got['same']}: they share the same text pages")
        check((got["new_salt"] or 0) == 0, f"step 5: a new cache_salt hit {got['new_salt']} cached tokens of another salt")
        healthy(5)
        return
    ctx.rec.metric("step5_rule", rule or "report only")
    check((got["same"] or 0) > 0, f"step 5: the repeated image request reported no cached tokens {got}"
          + ("" if pin else " (not pinned to a rank: features.routed_dp_rank is not declared)"))
    check((got["new_salt"] or 0) == 0, f"step 5: a new cache_salt hit {got['new_salt']} cached tokens of another salt")
    if rule == "request":
        leak = {k: got[k] for k in ("other_image", "text_only") if (got[k] or 0) != 0}
        check(not leak, f"step 5: requests that differ from the cached image request hit its cache {leak} "
                        "(cache.image_isolation = request: 0)")
    elif rule is not None:
        raise InfraError(f"profile [cache].image_isolation {rule!r}: 'request' (or unset: reported only)")
    healthy(5)
