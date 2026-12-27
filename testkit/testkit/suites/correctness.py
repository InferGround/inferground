"""correctness: agreement with the reference engine and with itself.

Determinism model: a system that is not bitwise deterministic
is first measured against itself (two runs, same config). Every "equivalence"
case (cache hit vs miss, speculative decoding on vs off) must then reach
agreement >= min(lower bound of the self agreement, profile threshold). A
non-bitwise result is never by itself a PASS or a FAIL.

The reference comparison follows the existing tolerance gate (G-tol) of the first model line:
whole-output identical count over a fixed prompt set, not below the profile
threshold and not below the SGLang <-> vLLM agreement when both baselines exist.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

from testkit.client import cached_tokens
from testkit.core import GENERIC_GATES, InfraError, Skip, case, check
from testkit.suites.common import (_logprob_error, _postsampling_logprobs, agreement, chat_item, failed, host_tier_restart, no_think,
                                   run_items, texts, wilson_lower)

SAMPLING_PROMPTS = [
    "The most important invention of the twentieth century was",
    "My favourite colour is",
    "Once upon a time, in a small village, there lived a",
    "The best way to learn a new language is to",
]


def _max_tokens(ctx) -> int:
    return int(ctx.model.get("correctness.max_tokens", 256))


def _prompts(ctx) -> list[dict]:
    drop = ctx.data.excluded("prompts-512")
    rows = [r for r in ctx.data.jsonl("prompts-512") if r["id"] not in drop]
    return rows[: ctx.n(len(rows), 16)]


def _greedy_items(ctx, rows, *, salt=None):
    extra = {"cache_salt": salt} if salt else {}
    return [chat_item(ctx, [{"role": "user", "content": r["prompt"]}], max_tokens=_max_tokens(ctx), temperature=0,
                      **no_think(ctx), **extra) for r in rows]


def _self_conditions(ctx) -> dict | None:
    """--set correctness.self_concurrency=A,B: run a of the two greedy runs at concurrency A, run b at B
    (a reference recorded under two batch conditions, the null of chat_divergence_null =
    "reference_batch"). None: both at the suite's default concurrency."""
    raw = ctx.options.get("correctness.self_concurrency")
    if not raw:
        return None
    try:
        a, b = (int(x) for x in str(raw).split(","))
    except ValueError:
        raise InfraError(f"correctness.self_concurrency {raw!r}: two concurrencies A,B") from None
    if a < 1 or b < 1:
        raise InfraError(f"correctness.self_concurrency {raw!r}: concurrencies are >= 1")
    return {"a": a, "b": b}


def _greedy_run(ctx, rows, name, salt=None, concurrency=None):
    res = run_items(ctx, _greedy_items(ctx, rows, salt=salt), name=name, concurrency=concurrency)
    bad = failed(res)
    check(not bad, f"{len(bad)} greedy requests failed, first: {bad[0].get('status')} {str(bad[0].get('err'))[:160]}"
          if bad else "")
    return texts(res)


SELF_RUNS_DEFAULT = 3


def _self_run_count(ctx) -> int:
    """--set correctness.self_runs=K (default 3, at least 2): greedy runs of the fixed prompt set behind
    correctness.self_consistency. Runs a and b feed every comparison as before; the extra runs only widen
    the reported agreement into a range (one pair can swing by many points between runs)."""
    raw = ctx.options.get("correctness.self_runs", ctx.model.get("correctness.self_runs", SELF_RUNS_DEFAULT))
    try:
        k = int(raw)
    except (TypeError, ValueError):
        raise InfraError(f"correctness.self_runs {raw!r}: a whole number >= 2") from None
    if k < 2:
        raise InfraError(f"correctness.self_runs {raw!r}: a whole number >= 2")
    return k


def _self_runs(ctx):
    """Two greedy runs over the fixed prompt set (fresh cache_salt each); memoised for the suite."""
    if "self_runs" not in ctx.shared:
        rows = _prompts(ctx)
        cond = _self_conditions(ctx)
        a = _greedy_run(ctx, rows, "self.a", salt=uuid.uuid4().hex, concurrency=cond and cond["a"])
        b = _greedy_run(ctx, rows, "self.b", salt=uuid.uuid4().hex, concurrency=cond and cond["b"])
        ctx.shared["self_runs"] = (rows, a, b)
        ctx.shared["self_conditions"] = cond
    return ctx.shared["self_runs"]


def _self_extra_runs(ctx, rows) -> list[list]:
    """Runs c, d, ... of correctness.self_consistency (correctness.self_runs - 2 of them), at run a's
    concurrency; report only."""
    cond = ctx.shared.get("self_conditions")
    return [_greedy_run(ctx, rows, f"self.{chr(ord('c') + i)}", salt=uuid.uuid4().hex, concurrency=cond and cond["a"])
            for i in range(_self_run_count(ctx) - 2)]


def agreement_range(runs: list[list]) -> dict:
    """Pairwise whole-output agreement over every pair of runs: min / median / max and each pair."""
    pairs = {}
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            pairs[f"{chr(ord('a') + i)}{chr(ord('a') + j)}"] = round(agreement(runs[i], runs[j])[0], 4)
    vals = sorted(pairs.values())
    return {"runs": len(runs), "min": vals[0], "median": vals[len(vals) // 2] if len(vals) % 2 else
            round((vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2, 4), "max": vals[-1], "pairs": pairs}


def _equiv_threshold(ctx, self_agree: float, n: int) -> tuple[float, str]:
    """Equivalence threshold of spec_decode_equiv and cache_equiv.*: min(lower bound of the engine's own
    agreement, profile cap). The cap is [correctness] equiv_agreement_cap when the profile sets one
    (the equivalence gates kept apart from the raw-path greedy_agreement_min), else
    greedy_agreement_min."""
    lb = wilson_lower(self_agree, n)
    prof = ctx.model.get("correctness.equiv_agreement_cap")
    if prof is None:
        prof = ctx.model.get("gates.greedy_agreement_min")
    if prof is None:
        return lb, "self_lower_bound"
    return (lb, "self_lower_bound") if lb < prof else (float(prof), "profile")


def _first_divergence(x: str, y: str) -> int:
    """Index of the first differing character; identical outputs count as their full length."""
    return next((j for j, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def _pct(vals: list) -> dict:
    v = sorted(vals)
    return {"p10": v[len(v) // 10], "p50": v[len(v) // 2], "p90": v[(9 * len(v)) // 10], "n": len(v)} if v else {}


@case("correctness.self_consistency", order=0)
def self_consistency(ctx):
    """Chat path: greedy runs of the fixed prompt set (report only unless bitwise deterministic); agreement
    of runs a and b, and its range over correctness.self_runs runs (default 3).

    Gate scheme: with a chat template a thinking model reasons
    for the whole budget, where near-tied tokens make whole-output identity meaningless across
    runs, so the chat path only reports identity and where outputs diverge; the identity gates
    live on the raw completion path (correctness.greedy_raw)."""
    rows, a, b = _self_runs(ctx)
    agree, n, diff = agreement(a, b)
    ctx.rec.metric("agreement", round(agree, 4))
    # One pair is one draw: the range over all pairs of correctness.self_runs runs is what compares across builds
    rng = agreement_range([a, b] + _self_extra_runs(ctx, rows))
    ctx.rec.metric("agreement_range", rng)
    ctx.rec.note(f"agreement {rng['min']:.3f}-{rng['max']:.3f} over {rng['runs']} runs (median {rng['median']:.3f}); "
                 "compare builds by the range, not by one pair")
    ctx.rec.metric("n", n)
    ctx.rec.metric("lower_bound", round(wilson_lower(agree, n), 4))
    ctx.rec.metric("differs_first", diff[:10])
    ctx.artifact("self_consistency.a.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, a)])
    firsts = [_first_divergence(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    ctx.rec.metric("first_divergence_chars", _pct(firsts))
    if ctx.model.get("model.bitwise_deterministic"):
        ctx.rec.gate("bitwise_self_agreement", agree, op=">=", threshold=1.0, source="profile:bitwise_deterministic")
    # Both runs are kept: run a is the reference output, a vs b its own divergence distribution.
    art = {"a": {r["id"]: t for r, t in zip(rows, a)}, "b": {r["id"]: t for r, t in zip(rows, b)}}
    cond = ctx.shared.get("self_conditions")
    if cond:   # the batch conditions of the two runs (concurrency), for the reference_batch null
        art["conditions"] = {k: {"concurrency": v} for k, v in cond.items()}
        ctx.rec.metric("conditions", art["conditions"])
    ctx.emit_baseline("greedy_outputs", agree, n=n, artifact_obj=art)
    ctx.median("self_agreement", round(agree, 4))


def _ref_runs(art: dict) -> tuple[dict, dict | None]:
    """Baseline artifact -> (run a, run b); older artifacts hold run a only."""
    if isinstance(art, dict) and {"a", "b"} <= set(art) <= {"a", "b", "conditions"} and isinstance(art["a"], dict):
        return art["a"], art["b"]
    return art, None


def _ref_conditions(art: dict) -> dict | None:
    """The batch conditions a reference's two runs were recorded under (None: not recorded)."""
    return art.get("conditions") if isinstance(art, dict) and isinstance(art.get("conditions"), dict) else None


def chat_null(by_engine: dict, ref_engine: str, ids: list, mode: str, pref: tuple = (),
              conditions: dict | None = None) -> tuple[list, str]:
    """First-divergence positions the system under test is compared against (chat wide gate).

    ``reference_self``: the reference's two runs. ``reference_batch``: the reference's two runs
    recorded under different batch conditions (``conditions``: run a and run b at different
    concurrencies, e.g. 1 and 32), i.e. "not earlier than the reference parts from itself when its
    batch changes"; a reference without such conditions is an ERROR. ``cross_reference``: the next
    reference engine's run a against the reference's run a, i.e. "not earlier than another production
    engine parts from the reference". With a single reference engine available (e.g. a reference
    self-check narrowed by TESTKIT_BASELINE_ENGINES) it falls back to the stricter ``reference_self``."""
    from testkit.client import comparable

    ref_a, ref_b = by_engine[ref_engine]
    if mode == "reference_batch":
        cond = conditions or {}
        ca, cb = (cond.get("a") or {}).get("concurrency"), (cond.get("b") or {}).get("concurrency")
        if ref_b is None or ca is None or cb is None or ca == cb:
            raise InfraError(f"chat_divergence_null reference_batch: the {ref_engine} reference was not recorded "
                             f"under two batch conditions (conditions {cond or None}; record it with "
                             "--set correctness.self_concurrency=1,32)")
        return ([_first_divergence(comparable(ref_a[i]), comparable(ref_b[i])) for i in ids if i in ref_b],
                f"{ref_engine}@c{ca}~{ref_engine}@c{cb}")
    if mode == "cross_reference":
        others = [e for e in list(pref) + sorted(by_engine) if e in by_engine and e != ref_engine]
        if others:
            other_a = by_engine[others[0]][0]
            return ([_first_divergence(comparable(other_a[i]), comparable(ref_a[i])) for i in ids if i in other_a],
                    f"{others[0]}~{ref_engine}")
        mode = "reference_self (fallback: one reference engine)"
    elif mode != "reference_self":
        raise InfraError(f"unknown correctness.chat_divergence_null {mode!r}")
    if ref_b is None:
        raise InfraError("reference artifact has a single run; its self-divergence distribution is needed")
    return ([_first_divergence(comparable(ref_a[i]), comparable(ref_b[i])) for i in ids if i in ref_b],
            f"{ref_engine}~{ref_engine}" + (" (fallback: one reference engine)" if "fallback" in mode else ""))


@case("correctness.greedy_agreement", order=1)
def greedy_agreement(ctx):
    """Chat path vs the reference: outputs do not part ways earlier than the reference does with itself.

    Wide gate: one-sided Mann-Whitney U on first-divergence
    positions, system-under-test-vs-reference against a null distribution (profile
    correctness.chat_divergence_null: the reference's own two runs, or the second reference engine
    against the reference); p >= chat_divergence_pvalue_min means 'not significantly earlier'.
    Whole-output identity is reported only."""
    if ctx.mode in ("baseline", "prewarm"):
        raise Skip("baseline mode: this run is the reference")
    from testkit.client import comparable

    rows, a, _ = _self_runs(ctx)
    refs = ctx.baselines.all("correctness.self_consistency", "greedy_outputs")
    if not refs:
        raise InfraError("no reference baseline correctness.self_consistency/greedy_outputs")
    arts = {e["provenance"]["engine"]: ctx.baselines.artifact(e) for e in refs}
    by_engine = {eng: _ref_runs(art) for eng, art in arts.items()}
    ref_engine = next(e for e in ctx.baselines.engine_pref if e in by_engine)
    ref_a, ref_b = by_engine[ref_engine]
    ids = [r["id"] for r in rows]
    missing = [i for i in ids if i not in ref_a]
    if missing:
        raise InfraError(f"reference lacks {len(missing)} prompt ids (prompt set changed?)")
    ra = [comparable(ref_a[i]) for i in ids]
    agree, n, diff = agreement(a, ra)
    ctx.rec.baseline_ref = f"{ref_engine}:{ctx.baselines.sha('correctness')}"
    ctx.rec.metric("identical_rate", round(agree, 4))
    ctx.rec.metric("n", n)
    ctx.rec.metric("reference", ref_engine)
    ours = [_first_divergence(x, y) for x, y in zip(a, ra) if x is not None and y is not None]
    ctx.rec.metric("first_divergence_vs_ref", _pct(ours))
    theirs, null = chat_null(by_engine, ref_engine, ids,
                             ctx.model.get("correctness.chat_divergence_null", "reference_self"),
                             pref=tuple(ctx.baselines.engine_pref), conditions=_ref_conditions(arts[ref_engine]))
    ctx.rec.metric("null_distribution", null)
    ctx.rec.metric("first_divergence_null", _pct(theirs))
    if len(set(ours) | set(theirs)) <= 1:
        p = 1.0  # every output identical on both sides: nothing diverges earlier
    else:
        p = float(stats.mannwhitneyu(ours, theirs, alternative="less").pvalue)
    ctx.rec.metric("mannwhitney_p_earlier", round(p, 6))
    ctx.rec.gate("chat_divergence_pvalue_min", p, metric="mannwhitney_p_earlier")
    ctx.median("chat_identical_rate", round(agree, 4))


# ---------------------------------------------------------------------------
# raw completion path: the identity gates (G-tol)


def _raw_items(ctx, salt=None):
    ds = ctx.model.get("correctness.raw_corpus") or ctx.model.get("perf.official_corpus")
    if not ds:
        raise Skip("profile has no raw completion corpus")
    d = ctx.data.json(ds)
    prompts = d["prompts"] if isinstance(d, dict) else d
    import hashlib

    drop = ctx.data.excluded(ds)
    keyed = [(hashlib.sha256(json.dumps(p, separators=(",", ":")).encode()).hexdigest()[:16], p) for p in prompts]
    keyed = [kp for kp in keyed if kp[0] not in drop]
    keyed = keyed[: ctx.n(len(keyed), 16)]
    # Diagnostic runs (e.g. run-to-run agreement under a fixed batch composition):
    #   --set correctness.raw_limit=N      the first N prompts only (output length unchanged);
    #   --set correctness.raw_routed_dp=N  prompt j pinned to DP rank j % N (as cache_routed_dp).
    # Both are recorded in raw_setup of the cases that use the raw path.
    limit = int(ctx.options.get("correctness.raw_limit", 0) or 0)
    dp = _dp_pin(ctx, "correctness.raw_routed_dp")
    if limit:
        keyed = keyed[:limit]
    ctx.shared["raw_setup"] = {k: v for k, v in (("raw_limit", limit), ("raw_routed_dp", dp)) if v}
    out_len = int(ctx.model.get("correctness.raw_output_len", 1024)) if not ctx.quick else 32
    items, keys = [], []
    for j, (k, p) in enumerate(keyed):
        keys.append(k)
        body = ctx.client.completion_body(p, max_tokens=out_len, temperature=0, ignore_eos=True,
                                          routed_dp_rank=(j % dp) if dp else None, cache_salt=salt)
        items.append({"path": "/v1/completions", "body": body, "keep_text": True})
    return keys, items


def _record_raw_setup(ctx) -> None:
    if ctx.shared.get("raw_setup"):
        ctx.rec.metric("raw_setup", ctx.shared["raw_setup"])
    if ctx.shared.get("raw_cache_state"):
        ctx.rec.metric("raw_cache_state", ctx.shared["raw_cache_state"])


def _cache_state(res: dict) -> dict:
    """Report only: what a raw-path run says about the prefix cache (each run is meant to be cold: a
    fresh cache_salt and a flush before it). cached_tokens where the engine reports it (None
    otherwise), and the median latency, which a hit shortens."""
    recs = [r for r in res["records"] if r.get("ok")]
    cached = [r["cached"] for r in recs if r.get("cached") is not None]
    lat = sorted(r["latency"] for r in recs if r.get("latency") is not None)
    return {"n": len(recs), "cached_reported": len(cached),
            "cached_tokens_total": sum(cached) if cached else None,
            "with_cached_tokens": sum(1 for c in cached if c > 0) if cached else None,
            "latency_p50_s": round(lat[len(lat) // 2], 3) if lat else None}


def _raw_once(ctx, name: str) -> dict:
    """One cold raw-path run of the official corpus (flush, fresh cache_salt): {prompt key: output text}."""
    flush = _bi_flush(ctx)
    keys, items = _raw_items(ctx, salt=uuid.uuid4().hex)
    conc = int(ctx.model.get("correctness.raw_concurrency", ctx.model.get("perf.official_concurrency", 256)))
    res = run_items(ctx, items, name=name, concurrency=ctx.n(conc, 16))
    bad = failed(res)
    check(not bad, f"{name}: {len(bad)} requests failed: {str(bad[0].get('err'))[:120] if bad else ''}")
    ctx.rec.metric(f"{name}.cache_state", {**_cache_state(res), "flush": flush})
    out = {}
    for k, r in zip(keys, res["records"]):
        out.setdefault(k, r["text"].split("\x00", 1)[-1])  # duplicate prompts: first wins
    return out


RAW_METHOD = "cold_salt_flush"   # the raw path's two runs: fresh cache_salt + prefix-cache flush each


def _raw_runs(ctx):
    """The two raw-path runs, both cold: each with its own fresh cache_salt
    and a prefix-cache flush before it, so run-to-run agreement never compares a cold with a warm
    forward (with the same requests and no salt the second run used to hit the reference's cache)."""
    if "raw_runs" not in ctx.shared:
        conc = int(ctx.model.get("correctness.raw_concurrency", ctx.model.get("perf.official_concurrency", 256)))
        runs = []
        for tag in ("a", "b"):
            flush = _bi_flush(ctx)
            keys, items = _raw_items(ctx, salt=uuid.uuid4().hex)
            res = run_items(ctx, items, name=f"raw.{tag}", concurrency=ctx.n(conc, 16))
            bad = failed(res)
            check(not bad, f"raw run {tag}: {len(bad)} requests failed: {str(bad[0].get('err'))[:120] if bad else ''}")
            ctx.shared.setdefault("raw_cache_state", {})[tag] = {**_cache_state(res), "flush": flush}
            runs.append({})
            for k, r in zip(keys, res["records"]):
                runs[-1].setdefault(k, r["text"].split("\x00", 1)[-1])  # duplicate prompts: first wins
        ctx.shared["raw_runs"] = runs
    return ctx.shared["raw_runs"]


def _keyed_agreement(x: dict, y: dict) -> tuple[float, int, int]:
    keys = sorted(set(x) & set(y))
    same = sum(1 for k in keys if x[k] == y[k])
    return (same / len(keys) if keys else 0.0), same, len(keys)


def cross_engine_agreement(ctx, sglang: dict, vllm: dict) -> tuple[float, int, int, dict]:
    """SGLang <-> vLLM raw-path agreement the cross-engine gate starts from. [correctness]
    cross_engine_runs (default ["a"]): the reference runs paired by name (SGLang a with vLLM a, b with
    b, ...), identical and compared counts summed over the pairs, so the bound rests on more items
    than one pair has. Returns (rate, identical, compared, {run: "identical/compared"})."""
    runs = ctx.model.get("correctness.cross_engine_runs", ["a"])
    if not runs or not isinstance(runs, list):
        raise InfraError(f"profile [correctness].cross_engine_runs {runs!r}: a list of run names")
    same = total = 0
    per_run = {}
    for run in runs:
        if run not in sglang or run not in vllm:
            raise InfraError(f"[correctness].cross_engine_runs: run {run!r} is not in both references")
        _, s, n = _keyed_agreement(sglang[run], vllm[run])
        same, total = same + s, total + n
        per_run[run] = f"{s}/{n}"
    return (same / total if total else 0.0), same, total, per_run


def cross_engine_threshold(ctx, cross: float, n: int) -> tuple[float, str]:
    """Threshold of not_below_cross_engine. [correctness] cross_engine_bound: "point" (default) is the
    SGLang <-> vLLM agreement itself; "wilson95" its Wilson 95 % lower bound, for a model whose
    run-to-run agreement is so low that the point value sits above the references' own agreement
    (an engine as good as the references would then fail often)."""
    bound = ctx.model.get("correctness.cross_engine_bound", "point")
    if bound == "wilson95":
        return wilson_lower(cross, n), "baseline:sglang~vllm:wilson95"
    if bound == "point":
        return cross, "baseline:sglang~vllm"
    raise InfraError(f"profile [correctness].cross_engine_bound {bound!r}: 'point' or 'wilson95'")


@case("correctness.greedy_raw", order=2)
def greedy_raw(ctx):
    """Raw completion path (no chat template, so no forced thinking): token-id prompts of the
    official corpus, greedy, ignore_eos, ~1K tokens at the official concurrency. Whole-output
    identity is gated here: run-to-run against self_agreement_floor, against the reference with
    greedy_agreement_min and not below the SGLang <-> vLLM agreement (the G-tol scheme; user
    decision 2026-11-18 evening)."""
    a, b = _raw_runs(ctx)
    _record_raw_setup(ctx)
    self_rate, same, n = _keyed_agreement(a, b)
    ctx.rec.metric("self_agreement", round(self_rate, 4))
    ctx.rec.metric("self_identical", f"{same}/{n}")
    # Thresholds are not preset: a reference records its own
    # run-to-run agreement unconditionally; the gate applies to the engine under test, with the
    # draft threshold until it is backfilled from the references' measured agreement.
    if ctx.mode not in ("baseline", "prewarm"):
        ctx.rec.gate("self_agreement_floor", self_rate, metric="self_agreement")
    # "method": both runs cold (fresh salt + flush, 2026-11-28); older references lack it (their run b
    # may have hit the reference's prefix cache), reported as ref_raw_method below
    ctx.emit_baseline("greedy_raw_outputs", self_rate, n=n, artifact_obj={"a": a, "b": b, "method": RAW_METHOD})
    ctx.median("raw_self_agreement", round(self_rate, 4))
    if ctx.mode in ("baseline", "prewarm"):
        return
    refs = ctx.baselines.all("correctness.greedy_raw", "greedy_raw_outputs")
    if not refs:
        raise InfraError("no reference baseline correctness.greedy_raw/greedy_raw_outputs")
    by_engine = {e["provenance"]["engine"]: ctx.baselines.artifact(e) for e in refs}
    ref_engine = next(e for e in ctx.baselines.engine_pref if e in by_engine)
    rate, same, n = _keyed_agreement(a, by_engine[ref_engine]["a"])
    ctx.rec.baseline_ref = f"{ref_engine}:{ctx.baselines.sha('correctness')}"
    ctx.rec.metric("agreement", round(rate, 4))
    ctx.rec.metric("identical", f"{same}/{n}")
    ctx.rec.metric("reference", ref_engine)
    ctx.rec.gate("greedy_agreement_min", rate, metric="agreement")
    for eng, art in by_engine.items():
        r, s2, n2 = _keyed_agreement(art["a"], art["b"])
        ctx.rec.metric(f"ref_self_agreement.{eng}", f"{s2}/{n2}")
        ctx.rec.metric(f"ref_raw_method.{eng}", art.get("method", "warm_second_run_possible"))
    if "sglang" in by_engine and "vllm" in by_engine:
        cross, s3, n3, per_run = cross_engine_agreement(ctx, by_engine["sglang"], by_engine["vllm"])
        ctx.rec.metric("sglang_vllm_identical", f"{s3}/{n3}")
        if len(per_run) > 1:
            ctx.rec.metric("sglang_vllm_identical_by_run", per_run)
        thr, src = cross_engine_threshold(ctx, cross, n3)
        ctx.rec.gate("not_below_cross_engine", rate, op=">=", threshold=round(thr, 4), source=src)
    ctx.median("raw_agreement", round(rate, 4))


# ---------------------------------------------------------------------------
# logprobs


def _logprob_runs(ctx):
    rows = _prompts(ctx)[: ctx.n(64, 8)]
    k = min(5, int(ctx.model.get("features.max_top_logprobs", 5)))
    items = [chat_item(ctx, [{"role": "user", "content": r["prompt"]}], max_tokens=32, temperature=0, logprobs=True,
                       top_logprobs=k, **no_think(ctx)) for r in rows]
    for it in items:
        it["keep_logprobs"] = True
    res = run_items(ctx, items, name="logprobs")
    out = {}
    for r, rec in zip(rows, res["records"]):
        lp = ((rec.get("logprobs") or {}).get("content")) if rec.get("ok") else None
        out[r["id"]] = [[e["token"], e["logprob"], [[t["token"], t["logprob"]] for t in e["top_logprobs"]]]
                        for e in (lp or [])]
    return out




# correctness.logprobs: a recorded reference whose self MAE exceeds this fraction of the gate is
# reported with a warning.
SELF_MAE_WARN_FRACTION = 0.8


@case("correctness.logprobs", order=2)
def logprobs(ctx):
    """Chosen-token logprobs vs the reference on the common greedy prefix (MAE, top-1 match)."""
    mine = _logprob_runs(ctx)
    check(any(mine.values()), "no logprobs returned")
    bad = _postsampling_logprobs(mine)
    if bad and ctx.mode in ("baseline", "prewarm"):
        raise InfraError(f"this engine's logprobs are not raw: {bad}; it cannot be the logprobs reference")
    check(not bad, f"logprobs are not raw: {bad}")
    again = _logprob_runs(ctx)
    mae_self, max_self, _, n_self = _logprob_error(mine, again)
    ctx.rec.metric("self_mae", mae_self)
    ctx.rec.metric("self_max", max_self)
    extra = None
    if ctx.mode == "baseline":
        # A reference whose own two runs use most of the MAE budget leaves little for the engine
        # under test: reported (and kept in the entry), not gated.
        limit = ctx.model.get("gates.logprob_mae_max")
        limit = float(limit if limit is not None else GENERIC_GATES["logprob_mae_max"][1])
        frac = (mae_self or 0.0) / limit if limit else None
        ctx.rec.metric("self_mae_of_gate", frac)
        if frac is not None and frac > SELF_MAE_WARN_FRACTION:
            note = (f"reference self MAE {mae_self:.4f} is {frac:.0%} of the logprob_mae_max gate {limit}: "
                    "its own run-to-run noise leaves little margin for the engine under test")
            ctx.rec.note("warning: " + note)
            extra = {"self_mae_warning": note}
    ctx.emit_baseline("logprobs", mae_self or 0.0, n=n_self, artifact_obj=mine, extra=extra)
    if ctx.mode in ("baseline", "prewarm"):
        return
    ref_e = ctx.baselines.find("correctness.logprobs", "logprobs")
    if not ref_e:
        raise InfraError("no reference baseline correctness.logprobs/logprobs")
    ref = ctx.baselines.artifact(ref_e)
    bad_ref = _postsampling_logprobs(ref)
    if bad_ref:
        raise InfraError(f"reference {ref_e['provenance']['engine']} logprobs are not raw: {bad_ref}; record the "
                         "logprobs reference with an engine that returns log_softmax")
    mae, mx, top1, n = _logprob_error(mine, ref)
    ctx.rec.baseline_ref = ref_e["provenance"]["engine"]
    ctx.rec.metric("mae", mae)
    ctx.rec.metric("max_abs", mx)
    ctx.rec.metric("top1_match", top1)
    ctx.rec.metric("positions", n)
    check(n > 0, "no common greedy prefix with the reference")
    ctx.rec.gate("logprob_mae_max", mae, metric="mae")
    ctx.rec.gate("logprob_top1_match_min", top1, metric="top1_match")


# ---------------------------------------------------------------------------
# sampling distribution


def _sample_first_tokens(ctx, prompt, n, *, name, with_expected=False, **sp):
    """n one-token samples. With ``with_expected``, every request also returns the top-20 of the
    distribution it sampled from; the expected count of a token is the sum of its per-request
    probabilities. That tests the sampler against the distribution of the very batch it ran in,
    independent of batch-to-batch numerical variance (MoE routing, fp8)."""
    import math

    k = min(20, int(ctx.model.get("features.max_top_logprobs", 20)))
    items = []
    for i in range(n):
        extra = {"logprobs": k} if with_expected else {}
        body = ctx.client.completion_body(prompt, max_tokens=1, seed=i, **extra, **sp)
        items.append({"path": "/v1/completions", "body": body, "keep_text": True, "keep_logprobs": with_expected})
    # --set correctness.sampling_concurrency=1: one request at a time, so no two requests share an
    # engine step (a reference whose concurrent requests share random numbers is re-measured this
    # way for its own distribution; see baseline-ref.sh sampling-c1)
    conc = int(ctx.options.get("correctness.sampling_concurrency", 0) or 0) or None
    res = run_items(ctx, items, name=name, concurrency=conc)
    bad = failed(res)
    check(len(bad) <= n * 0.001, f"{len(bad)} sampling requests failed: {str(bad[0].get('err'))[:120] if bad else ''}")
    # Raw text (not texts(): its normalisation strips the leading space tokens carry).
    hist = Counter(r["text"].split("\x00", 1)[-1] for r in res["records"] if r.get("ok") and r.get("text") is not None)
    if not with_expected:
        return hist, None
    expected: Counter = Counter()
    missing = 0
    core: set | None = None
    per_req = []  # (finish time, sampled text, {token: p}) for the concurrency diagnostic
    for r in res["records"]:
        tops = ((r.get("logprobs") or {}).get("top_logprobs") or [None])[0] if r.get("ok") else None
        if not isinstance(tops, dict):
            missing += 1
            continue
        # Only the top-k proper: an engine that appends the sampled token beyond k would otherwise
        # add expected mass exactly when that token is drawn.
        ranked = sorted(tops.items(), key=lambda kv: -kv[1])[:k]
        for tok, lp in ranked:
            expected[tok] += math.exp(lp)
        names = {tok for tok, _ in ranked}
        core = names if core is None else core & names
        if r.get("text") is not None:
            per_req.append((r.get("t0", 0.0) + (r.get("latency") or 0.0), r["text"].split("\x00", 1)[-1],
                            {tok: math.exp(lp) for tok, lp in ranked}))
    check(missing <= n * 0.001, f"{missing} sampling responses carried no top_logprobs")
    # Tokens inside every request's top-k get their own bin; a token that is in the top-k of only
    # some requests would have its mass from the other requests counted as "other" while its draws
    # from those requests count for it (observed > expected near the top-k boundary).
    core_expected = Counter({t: expected[t] for t in (core or set())})
    return hist, (expected, core_expected, per_req)


def _first_token_hist(ctx, prompt, n, *, name, **sp):
    return _sample_first_tokens(ctx, prompt, n, name=name, **sp)[0]


def concurrent_match(per_req: list, window_s: float = 0.002) -> tuple[int, float, float]:
    """Pairs of requests that finished within ``window_s`` of each other (one engine step):
    (pairs, observed same-token rate, rate expected from their own distributions if independent).
    An engine whose concurrent requests share random numbers shows observed > expected."""
    rows = sorted(per_req, key=lambda x: x[0])
    groups, cur = [], rows[:1]
    for prev, row in zip(rows, rows[1:]):
        if row[0] - prev[0] < window_s:
            cur.append(row)
        else:
            groups.append(cur)
            cur = [row]
    if cur:
        groups.append(cur)
    pairs, same, exp = 0, 0, 0.0
    for g in groups:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                pairs += 1
                same += g[i][1] == g[j][1]
                exp += sum(p * g[j][2].get(t, 0.0) for t, p in g[i][2].items())
    return pairs, (same / pairs if pairs else 0.0), (exp / pairs if pairs else 0.0)


def _raw_dist(ctx, prompt, k=20):
    """Top-k next-token distribution as reported by the server, requested with exactly the
    sampling parameters of the histogram (T=1, no truncation), so engines that report the
    processed distribution and engines that report the raw one give the same numbers."""
    k = min(k, int(ctx.model.get("features.max_top_logprobs", 20)))
    d = ctx.client.completion(prompt, max_tokens=1, logprobs=k, seed=987654321, **UNTRUNCATED)
    tops = (d["choices"][0].get("logprobs") or {}).get("top_logprobs") or []
    check(tops and isinstance(tops[0], dict), "completion top_logprobs missing")
    return {tok: math.exp(lp) for tok, lp in tops[0].items()}


def fit_table(hist: Counter, probs: dict, n: int) -> list:
    """Per-token observed vs expected counts (diagnostics artifact)."""
    rows = [{"token": t, "p": round(p, 6), "expected": round(n * p, 1), "observed": hist.get(t, 0)}
            for t, p in sorted(probs.items(), key=lambda kv: -kv[1])]
    other = n - sum(hist.get(t, 0) for t in probs)
    rows.append({"token": "<other>", "p": round(max(0.0, 1 - sum(probs.values())), 6),
                 "expected": round(n * max(0.0, 1 - sum(probs.values())), 1), "observed": other})
    return rows


def chi2_vs_expected(hist: Counter, expected: Counter, n: int) -> tuple[float, int]:
    """Goodness of fit of observed counts to summed per-request expected counts."""
    return chi2_vs_probs(hist, {t: c / n for t, c in expected.items()}, n)


def chi2_vs_probs(hist: Counter, probs: dict, n: int) -> tuple[float, int]:
    """Goodness of fit of a sampled histogram to reported probabilities; merges bins with E < 5."""
    keys = sorted(probs, key=lambda t: -probs[t])
    obs, exp = [], []
    other_o = n - sum(hist.get(t, 0) for t in keys)
    other_e = n * max(0.0, 1.0 - sum(probs.values()))
    for t in keys:
        e = n * probs[t]
        if e < 5:
            other_o += hist.get(t, 0)
            other_e += e
        else:
            obs.append(hist.get(t, 0))
            exp.append(e)
    if other_e >= 5:
        obs.append(other_o)
        exp.append(other_e)
    elif obs:
        obs[-1] += other_o
        exp[-1] += other_e
    if len(obs) < 2:
        return 1.0, len(obs)
    exp = np.asarray(exp) * (sum(obs) / sum(exp))
    return float(stats.chisquare(obs, exp).pvalue), len(obs)


def two_sample(h1: Counter, h2: Counter) -> tuple[float, float]:
    """(chi-square homogeneity p-value, KL(h2 || h1) with add-0.5 smoothing)."""
    keys = sorted(set(h1) | set(h2))
    n1, n2 = sum(h1.values()), sum(h2.values())
    big = [k for k in keys if (h1.get(k, 0) + h2.get(k, 0)) * min(n1, n2) / (n1 + n2) >= 5]
    rest = [k for k in keys if k not in big]
    table = [[h1.get(k, 0) for k in big], [h2.get(k, 0) for k in big]]
    if rest:
        table[0].append(sum(h1.get(k, 0) for k in rest))
        table[1].append(sum(h2.get(k, 0) for k in rest))
    p = 1.0 if len(table[0]) < 2 else float(stats.chi2_contingency(table)[1])
    # KL on the same merged bins: per-token KL over sparse tails is biased upward at small n.
    a = np.array([x + 0.5 for x in table[0]], dtype=float)
    b = np.array([x + 0.5 for x in table[1]], dtype=float)
    a /= a.sum()
    b /= b.sum()
    return p, float(np.sum(b * np.log(b / a)))


UNTRUNCATED = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}


@case("correctness.sampling.self", order=3)
def sampling_self(ctx):
    """T=1 samples fit the distribution each request reported for itself (chi-square on summed
    per-request probabilities: the sampler is judged, not batch-to-batch numerics)."""
    n = ctx.n(2000, 400)
    pvals, hists, tables = [], {}, {}
    pairs = same = exp = 0.0
    for j, prompt in enumerate(SAMPLING_PROMPTS[: ctx.n(4, 2)]):
        h, (expected, core_expected, per_req) = _sample_first_tokens(ctx, prompt, n, name=f"sampling.{j}",
                                                                     with_expected=True, **UNTRUNCATED)
        p, bins = chi2_vs_expected(h, core_expected, n)
        pvals.append(p)
        # Diagnostic (report only): same-token rate among requests of one engine step vs independence.
        np_, obs, ex = concurrent_match(per_req)
        pairs, same, exp = pairs + np_, same + obs * np_, exp + ex * np_
        hists[prompt] = dict(h)
        tables[prompt] = fit_table(h, {t: c / n for t, c in expected.items()}, n)
        # Single-request distribution vs the batched one: how much batching moves the numbers.
        solo = _raw_dist(ctx, prompt)
        top = max(solo, key=solo.get)
        ctx.rec.metric(f"solo_vs_batched_top_p.{j}", [round(solo[top], 4), round(expected.get(top, 0.0) / n, 4)])
    # Bonferroni across prompts.
    p_min = min(pvals) * len(pvals)
    ctx.rec.metric("pvalues", [round(p, 5) for p in pvals])
    ctx.rec.metric("p_bonferroni", round(min(1.0, p_min), 5))
    if pairs:
        ctx.rec.metric("concurrent_pairs", int(pairs))
        ctx.rec.metric("concurrent_same_token_rate", round(same / pairs, 4))
        ctx.rec.metric("concurrent_same_token_expected", round(exp / pairs, 4))
        ctx.rec.metric("concurrent_match_excess", round(same / exp - 1, 4) if exp else None)
    ctx.artifact("sampling.self.json", hists)
    ctx.artifact("sampling.self.fit.json", tables)
    ctx.shared["sampling_hists"] = hists
    ctx.emit_baseline("first_token_hist", 0.0, n=n, artifact_obj=hists)
    ctx.rec.gate("sampling_chi2_pvalue_min", min(1.0, p_min), metric="p_bonferroni")


@case("correctness.sampling.reference", order=4)
def sampling_reference(ctx):
    """T=1 first-token histogram vs the reference engine.

    With two reference engines: KL per prompt not above the KL between the two references (user
    decision 2026-11-21: SGLang and vLLM differ from each other more than InferGround differs from
    vLLM); chi-square homogeneity is reported only. With one reference engine: chi-square
    homogeneity per prompt, Bonferroni across prompts, against sampling_chi2_pvalue_min; KL is
    reported only (smoothed KL over the merged bins is biased upward by
    about (bins - 1) / 2 * (1/n1 + 1/n2), which alone exceeds a fixed KL threshold when both sides
    sample the same distribution; the homogeneity test holds its size for unequal n). The sampler
    itself is gated by sampling.self and the logprob gates."""
    if ctx.mode in ("baseline", "prewarm"):
        raise Skip("baseline mode: this run is the reference")
    entries = ctx.baselines.all("correctness.sampling.self", "first_token_hist")
    by_engine = {e["provenance"]["engine"]: e for e in entries}
    pref = [e for e in ctx.baselines.engine_pref if e in by_engine]
    main = next((e for e in pref if by_engine[e].get("reference_verdict", "PASS") == "PASS"), None)
    if main is None:
        raise InfraError("no passing reference baseline correctness.sampling.self/first_token_hist")
    ref = ctx.baselines.artifact(by_engine[main])
    others = [e for e in pref if e != main] + sorted(set(by_engine) - set(pref) - {main})
    other = ctx.baselines.artifact(by_engine[others[0]]) if others else None
    mine = ctx.shared.get("sampling_hists")
    if mine is None:
        n = ctx.n(2000, 400)
        mine = {p: dict(_first_token_hist(ctx, p, n, name=f"sampling.ref.{j}", **UNTRUNCATED))
                for j, p in enumerate(SAMPLING_PROMPTS[: ctx.n(4, 2)])}
    ps, kls, pair, over, rows = [], [], [], [], []
    for prompt, h in mine.items():
        if prompt not in ref:
            continue
        p, kl = two_sample(Counter(ref[prompt]), Counter(h))
        ps.append(p)
        kls.append(kl)
        rows.append({"prompt": prompt, "p": float(f"{p:.3g}"), "kl": float(f"{kl:.3g}")})
        if other is not None and prompt in other:
            kp = two_sample(Counter(ref[prompt]), Counter(other[prompt]))[1]
            pair.append(kp)
            over.append(kl - kp)
            rows[-1]["kl_reference_pair"] = float(f"{kp:.3g}")
    check(ps, "no common sampling prompts with the reference")
    ctx.rec.baseline_ref = main
    p_bonf = min(1.0, min(ps) * len(ps))
    ctx.rec.metric("pvalues", [round(p, 5) for p in ps])
    ctx.rec.metric("by_prompt", rows)
    ctx.rec.metric("p_bonferroni", round(p_bonf, 6))
    ctx.rec.metric("kl", [round(k, 5) for k in kls])
    ctx.rec.metric("reference_n", [sum(ref[p].values()) for p in mine if p in ref])
    if over:
        ctx.rec.metric("reference_pair", f"{others[0]}~{main}")
        ctx.rec.metric("kl_reference_pair", [round(k, 5) for k in pair])
        ctx.rec.gate("kl_above_reference_pair", max(over), op="<=", threshold=0.0, source="baseline:reference pair",
                     metric="max_kl_minus_pair")
    else:
        ctx.rec.note("one reference engine: chi-square homogeneity gated, KL reported only")
        ctx.rec.gate("sampling_chi2_pvalue_min", p_bonf, metric="p_bonferroni")


@case("correctness.sampling.truncation", order=5)
def sampling_truncation(ctx):
    """top_k / top_p / min_p never sample outside the truncated support of the raw distribution."""
    n = ctx.n(300, 100)
    prompt = SAMPLING_PROMPTS[0]
    probs = _raw_dist(ctx, prompt)
    ranked = sorted(probs, key=lambda t: -probs[t])
    viol = {}
    # top_k = 3, judged per request against that request's own reported ranking (the batch a
    # request ran in can reorder near-tied ranks 3 / 4 relative to a solo request; coordinator
    # 2026-11-21). Ties at rank 3 are allowed.
    _, (_, _, per_req) = _sample_first_tokens(ctx, prompt, n, name="trunc.top_k", with_expected=True,
                                              temperature=1.0, top_p=1.0, top_k=3, min_p=0.0)
    bad_k = []
    # Allowed set: logprob >= the request's own rank-k logprob, so
    # tokens tied with rank k stay allowed, as FlashInfer / SGLang / vLLM keep ties (a concurrency-1
    # probe found 34 of 1000 "violations", all bitwise tied at rank 3).
    # A sampled token missing from its own request's top-20 is below rank k: a violation. Gate = 0.
    for _, tok, probs_r in per_req:
        ranked_r = sorted(probs_r.values(), reverse=True)
        cut = ranked_r[2] if len(ranked_r) >= 3 else 0.0
        if probs_r.get(tok, -1.0) < cut * (1 - 1e-6):
            bad_k.append({"token": tok, "p": probs_r.get(tok), "rank3_p": cut})
    viol["top_k"] = len(bad_k)
    if bad_k:
        ctx.rec.metric("top_k_violations", bad_k[:5])
    # top_p = 0.5 (allow one extra token for ties at the boundary)
    acc, nucleus = 0.0, []
    for t in ranked:
        nucleus.append(t)
        acc += probs[t]
        if acc >= 0.5:
            break
    allowed = set(nucleus + ranked[len(nucleus): len(nucleus) + 1])
    h = _first_token_hist(ctx, prompt, n, name="trunc.top_p", temperature=1.0, top_p=0.5, top_k=-1, min_p=0.0)
    viol["top_p"] = sum(c for t, c in h.items() if t not in allowed)
    # min_p = 0.5
    pmax = probs[ranked[0]]
    allowed = {t for t in ranked if probs[t] >= 0.5 * pmax * 0.98}
    h = _first_token_hist(ctx, prompt, n, name="trunc.min_p", temperature=1.0, top_p=1.0, top_k=-1, min_p=0.5)
    viol["min_p"] = sum(c for t, c in h.items() if t not in allowed)
    ctx.rec.metric("violations", viol)
    check(not any(viol.values()), f"samples outside the truncated support: {viol}")


MIN_P = 0.5            # correctness.min_p_values of a profile replaces it by a list
MIN_P_TOKENS = 32
MIN_P_LOG_TOL = 0.02   # numerical slack on the logprob ratio (about 2%)


@case("correctness.sampling.min_p_multi", order=6)
def sampling_min_p_multi(ctx):
    """min_p holds at every generated position, not only the first: with speculative decoding the
    tokens after the first come from the verify step, which must apply min_p too. min_p 0.5, T=1,
    32 tokens, top-20 logprobs; at each position the sampled token's probability must be at least
    min_p x that position's top probability (from the reported logprobs, with a small slack).
    A profile with correctness.min_p_values = [...] runs the prompts once per value; every value must hold.

    A profile with correctness.min_p_multi = "known_gap" (an engine whose verify step does not
    apply min_p yet) reports the violations without gating; it is a transition switch."""
    import math

    if ctx.mode in ("baseline", "prewarm"):
        raise Skip("absolute check of the engine under test (no reference recorded)")
    per_prompt = ctx.n(64, 8)
    values = [float(v) for v in ctx.model.get("correctness.min_p_values") or [MIN_P]]
    check(all(0 < v <= 1 for v in values), f"correctness.min_p_values {values}: every value must be in (0, 1]")
    items = []
    for value in values:
        for j, prompt in enumerate(SAMPLING_PROMPTS):
            for i in range(per_prompt):
                body = ctx.client.completion_body(prompt, max_tokens=MIN_P_TOKENS if not ctx.quick else 8,
                                                  seed=1000 * j + i, logprobs=20, temperature=1.0, top_p=1.0,
                                                  top_k=-1, min_p=value, ignore_eos=True)
                items.append({"path": "/v1/completions", "body": body, "keep_text": True, "keep_logprobs": True})
    res = run_items(ctx, items, name="min_p_multi")
    bad = failed(res)
    check(len(bad) <= len(items) * 0.01, f"{len(bad)} requests failed: {str(bad[0].get('err'))[:160] if bad else ''}")
    positions = first = later = 0
    viol_first, viol_later, examples, by_pos = 0, 0, [], {}
    by_value = {v: {"positions": 0, "violations": 0} for v in values}
    per_value = len(items) // len(values)
    for at, r in enumerate(res["records"]):
        value = values[at // per_value]
        floor = math.log(value) - MIN_P_LOG_TOL
        lp = (r.get("logprobs") or {}) if r.get("ok") else {}
        toks, tlps, tops = lp.get("tokens") or [], lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
        for k, (tok, tlp, top) in enumerate(zip(toks, tlps, tops)):
            if not isinstance(top, dict) or not top:
                continue
            positions += 1
            by_value[value]["positions"] += 1
            first, later = first + (k == 0), later + (k > 0)
            top_lp = max(top.values())
            ok = tlp is not None and math.isfinite(tlp) and tlp - top_lp >= floor
            if not ok:
                by_pos[k] = by_pos.get(k, 0) + 1
                by_value[value]["violations"] += 1
                if k == 0:
                    viol_first += 1
                else:
                    viol_later += 1
                if len(examples) < 5:
                    examples.append({"min_p": value, "position": k, "token": tok, "logprob": tlp, "top_logprob": round(top_lp, 4)})
    check(all(v["positions"] for v in by_value.values()), f"a min_p value without a position that carried top logprobs: {by_value}")
    ctx.rec.metric("by_min_p", {str(v): n for v, n in by_value.items()})
    ctx.rec.metric("positions", positions)
    ctx.rec.metric("positions_first", first)
    ctx.rec.metric("positions_later", later)
    ctx.rec.metric("violations_first", viol_first)
    ctx.rec.metric("violations_later", viol_later)
    ctx.rec.metric("violations_by_position", dict(sorted(by_pos.items())[:16]))
    if examples:
        ctx.rec.metric("violation_examples", examples)
    if ctx.model.get("correctness.min_p_multi") == "known_gap":
        ctx.rec.metric("known_gap", "verify step does not apply min_p yet (transition switch "
                                    "correctness.min_p_multi = known_gap)")
        if not viol_first + viol_later:
            ctx.rec.note("known gap did not reproduce: remove the transition switch")
        return
    ctx.rec.gate("min_p_violations_max", viol_first + viol_later, metric="violations")


NOT_GREEDY_T = 0.8
NOT_GREEDY_TOKENS = 32


@case("correctness.sampling.not_greedy", order=7)
def sampling_not_greedy(ctx):
    """Sampling below T=1 does not collapse to greedy decoding: at T=0.8 (top_p 1), 32 tokens from
    each sampling prompt with distinct seeds, the share of outputs identical to that prompt's greedy
    output stays below sampling_greedy_identical_max (an engine ignoring
    temperature passes the T=1 cases yet samples greedily at 0.8). The references record their
    own share; the threshold is backfilled from them."""
    per_prompt = ctx.n(16, 4)
    tokens = NOT_GREEDY_TOKENS if not ctx.quick else 16
    greedy_items, items = [], []
    for j, prompt in enumerate(SAMPLING_PROMPTS):
        greedy_items.append({"path": "/v1/completions", "keep_text": True,
                             "body": ctx.client.completion_body(prompt, max_tokens=tokens, temperature=0,
                                                                ignore_eos=True)})
        for i in range(per_prompt):
            items.append({"path": "/v1/completions", "keep_text": True,
                          "body": ctx.client.completion_body(prompt, max_tokens=tokens, seed=5000 + 100 * j + i,
                                                             temperature=NOT_GREEDY_T, top_p=1.0, top_k=-1,
                                                             min_p=0.0, ignore_eos=True)})
    g = run_items(ctx, greedy_items, name="not_greedy.greedy")
    s = run_items(ctx, items, name="not_greedy.sampled")
    bad = failed(g) + failed(s)
    check(not bad, f"{len(bad)} requests failed: {str(bad[0].get('err'))[:160] if bad else ''}")
    greedy = [r["text"].split("\x00", 1)[-1] for r in g["records"]]
    same, distinct = 0, {}
    for k, r in enumerate(s["records"]):
        j = k // per_prompt
        out = r["text"].split("\x00", 1)[-1]
        same += out == greedy[j]
        distinct.setdefault(j, set()).add(out)
    rate = same / len(items)
    ctx.rec.metric("temperature", NOT_GREEDY_T)
    ctx.rec.metric("identical_to_greedy", f"{same}/{len(items)}")
    ctx.rec.metric("identical_rate", round(rate, 4))
    ctx.rec.metric("distinct_outputs", {str(j): len(v) for j, v in sorted(distinct.items())})
    ctx.emit_baseline("identical_rate", rate, n=len(items), keep_on_fail=True)
    if ctx.mode in ("baseline", "prewarm"):
        return
    ctx.rec.gate("sampling_greedy_identical_max", rate, metric="identical_rate")


# ---------------------------------------------------------------------------
# speculative decoding on / off


def spec_off(ctx) -> tuple[list[str], list[str]]:
    """(options to append, option names to remove) that start the engine under test with speculation
    off. [correctness.spec_off.<dialect>] {add, drop} per engine (vLLM: drop --speculative-config);
    without one, the InferGround dialect appends [correctness].spec_off_args."""
    per = (ctx.model.get("correctness.spec_off") or {}).get(ctx.dialect)
    if per is not None:
        add, drop = list(per.get("add") or []), list(per.get("drop") or [])
    elif ctx.dialect == "inferground":
        add, drop = list(ctx.model.get("correctness.spec_off_args") or []), []
    else:
        raise InfraError(f"profile has no [correctness.spec_off.{ctx.dialect}] (how {ctx.dialect} starts "
                         f"with speculation off)")
    if not add and not drop:
        raise InfraError("profile: how to start with speculation off is not set "
                         "([correctness].spec_off_args or [correctness.spec_off.<dialect>])")
    if drop:
        from testkit.launch import drop_flags

        _, removed = drop_flags(list(ctx.server.argv_template), drop)
        if not removed:
            # Nothing to remove: the restart would run with speculation on and compare it with itself.
            raise InfraError(f"spec_off drop {drop} matches no option of the launch command")
    return add, drop


def _stop_reply(ctx, path: str, body: dict, stream: bool) -> dict:
    """One greedy reply as the stop-token check reads it: finish reason, usage count, the token string of
    every logprob entry, and the text."""
    chat = path.endswith("/chat/completions")
    if stream:
        s = ctx.client.stream(path, {**body, "stream": True, "stream_options": {"include_usage": True}})
        check(s.status == 200 and s.done, f"stream: HTTP {s.status}, error {s.error}")
        chunks = s.data_json()
        choices = [c["choices"][0] for c in chunks if c.get("choices")]
        usage = next((c["usage"] for c in reversed(chunks) if c.get("usage")), None)
    else:
        d = ctx.client.post_json(path, body)
        choices, usage = [d["choices"][0]], d.get("usage")
    entries, text, finish = [], "", None
    for ch in choices:
        lp = ch.get("logprobs") or {}
        entries += [e["token"] for e in (lp.get("content") or [])] if chat else list(lp.get("tokens") or [])
        text += ((ch.get("delta") or ch.get("message") or {}).get("content") if chat else ch.get("text")) or ""
        finish = ch.get("finish_reason") or finish
    return {"finish": finish, "n": (usage or {}).get("completion_tokens"), "entries": entries, "text": text}


def _stop_id_probe(ctx, prompt: str) -> tuple[int, str] | None:
    """(id, token string) of a token the model generates greedily after `prompt`, a few tokens in and not
    before: a stop_token_ids entry that ends the reply there. None when the reply has none to offer."""
    d = ctx.client.completion(prompt, max_tokens=24, temperature=0, ignore_eos=True, logprobs=1)
    ch = d["choices"][0]
    ids, _ = _reply_ids(ctx, ch, ch.get("text") or "", int(d["usage"]["completion_tokens"]))
    pieces = list((ch.get("logprobs") or {}).get("tokens") or [])
    if not ids or len(ids) != len(pieces):
        return None
    for i in range(2, len(ids)):
        if ids[i] not in ids[:i] and pieces[i] not in pieces[:i] and pieces[i].strip() and "\ufffd" not in pieces[i]:
            return ids[i], pieces[i]
    return None


def _stop_row(kind: str, r: dict, piece: str | None) -> dict:
    """What one reply that ended on a stop token says: whether the token is counted (its logprob entry is
    there), and what is wrong with the reply. `piece` is the stop token's string (None: an end of sequence)."""
    last = r["entries"][-1] if r["entries"] else None
    # (A stop_token_ids reply may meet the end of sequence first, so the text decides there too.)
    shown = bool(last) and r["text"].endswith(last)
    joined = "".join(r["entries"])
    leaked = piece is not None and r["text"] == (joined if last == piece else joined + piece)
    counted = last is not None and (last == piece or not (shown or leaked))
    problems = []
    if r["n"] != len(r["entries"]):
        problems.append(f"{len(r['entries'])} logprob entries, completion_tokens {r['n']}")
    if leaked:
        problems.append(f"the stop token {piece!r} is in the text")
    return {"kind": kind, "completion_tokens": r["n"], "logprob_entries": len(r["entries"]), "last_entry": last,
            "counted": counted, "problems": problems}


@case("correctness.stop_token", order=8)
def stop_token(ctx):
    """A reply that ends on the end of sequence or a stop_token_ids token counts that token, as SGLang and vLLM
    do: completion_tokens = logprob entries, the last entry is the stop token's, and the text does not
    show it. Streamed and not.

    correctness.stop_token_counted = true (profile: the release promises it): a build that leaves the token out
    everywhere fails. Without it, or with --set correctness.stop_token_counted=false for a build older than
    the promise, such a build is SKIP (not applicable); one that counts it only in places fails either way."""
    chat_kw = dict(no_think(ctx))
    tmpl = {**(chat_kw.get("chat_template_kwargs") or {}), **(ctx.model.get("api.chat_template_kwargs") or {})}
    if tmpl:
        chat_kw["chat_template_kwargs"] = tmpl
    eos = ctx.client.chat_body([{"role": "user", "content": "Reply with just: ok"}], temperature=0, logprobs=True,
                               top_logprobs=1, max_tokens=max(512, int(ctx.model.get("api.content_max_tokens", 0) or 0)),
                               **chat_kw)
    todo = [("eos", "/v1/chat/completions", eos, None)]
    for prompt in SAMPLING_PROMPTS[: ctx.n(4, 2)]:
        probe = _stop_id_probe(ctx, prompt)
        if probe:
            todo.append(("stop_token_ids", "/v1/completions", ctx.client.completion_body(
                prompt, max_tokens=64, temperature=0, logprobs=1, stop_token_ids=[probe[0]]), probe[1]))
    rows, other = [], []
    for kind, path, body, piece in todo:
        for stream in (False, True):
            r = _stop_reply(ctx, path, body, stream)
            name = kind + (".stream" if stream else "")
            # A reply to the stop_token_ids request may end on the end of sequence first, and one that drifts
            # from the probe's may not meet the token at all: only a reply ended by a stop says anything.
            (rows if r["finish"] == "stop" else other).append(_stop_row(name, r, piece))
    ctx.rec.metric("replies", rows)
    ctx.rec.metric("not_ended_by_stop", len(other))
    if ctx.mode in ("baseline", "prewarm"):
        return
    seen = {r["kind"].split(".")[0] for r in rows}
    if seen != {"eos", "stop_token_ids"}:
        raise InfraError(f"replies ended by a stop token: {sorted(seen)}; both an end of sequence and a "
                         "stop_token_ids end are needed")
    bad = [f"{r['kind']}: {'; '.join(r['problems'])}" for r in rows if r["problems"]]
    check(not bad, "; ".join(bad[:4]))
    counted = [r["counted"] for r in rows]
    if not any(counted):
        want = ctx.model.get("correctness.stop_token_counted")
        if "correctness.stop_token_counted" in ctx.options:
            over = ctx.options["correctness.stop_token_counted"]
            ctx.rec.note(f"correctness.stop_token_counted overridden: {over} (profile {want}); not release evidence")
            want = str(over).lower() in ("1", "true")
        check(not want, "the stop token is in neither completion_tokens nor the logprobs")
        raise Skip("not applicable: this build leaves the stop token out of completion_tokens and the logprobs")
    left = [r["kind"] for r in rows if not r["counted"]]
    check(not left, f"the stop token is counted in some replies and not in {left}")


@case("correctness.spec_decode_equiv", managed_only=True, order=50, requires=("model.spec_decode",))
def spec_decode_equiv(ctx):
    """Speculative decoding off vs on. Whole-output identity on the raw completion path (as
    greedy_raw: identity gates live there), against the lower bound of
    the raw run-to-run agreement; sampling homogeneous; the chat path reports first divergence only."""
    if ctx.model.get("model.spec_decode") in (None, "", "none"):
        raise Skip("profile: no speculative decoding")
    off_args, off_drop = spec_off(ctx)
    a, b = _raw_runs(ctx)
    _record_raw_setup(ctx)
    self_rate, self_same, n = _keyed_agreement(a, b)
    rows, ca, cb = _self_runs(ctx)
    hist_on = ctx.shared.get("sampling_hists")
    default_args, default_drop = list(ctx.server.extra_args), list(ctx.server.drop_args)
    ctx.restart(default_args + off_args, default_drop + off_drop)
    try:
        off = _raw_once(ctx, "raw.spec_off")
        chat_off = _greedy_run(ctx, rows, "spec_off", salt=uuid.uuid4().hex)
        hist_off = {p: dict(_first_token_hist(ctx, p, ctx.n(2000, 400), name=f"spec_off.sampling.{j}", **UNTRUNCATED))
                    for j, p in enumerate(SAMPLING_PROMPTS[: ctx.n(4, 2)])} if hist_on else None
    finally:
        ctx.restart(default_args, default_drop)
    agree, same, n2 = _keyed_agreement(a, off)
    thr, src = _equiv_threshold(ctx, self_rate, n)
    ctx.rec.metric("raw_agreement", round(agree, 4))
    ctx.rec.metric("raw_identical", f"{same}/{n2}")
    ctx.rec.metric("raw_self_identical", f"{self_same}/{n}")
    ctx.rec.gate("equivalence", agree, op=">=", threshold=round(thr, 4), source=src, metric="raw_agreement")
    # Chat path, report only: where spec off parts from spec on, next to where spec on parts from itself.
    ctx.rec.metric("chat_first_divergence_on_vs_off",
                   _pct([_first_divergence(x, y) for x, y in zip(ca, chat_off) if x is not None and y is not None]))
    ctx.rec.metric("chat_first_divergence_self",
                   _pct([_first_divergence(x, y) for x, y in zip(ca, cb) if x is not None and y is not None]))
    if hist_on and hist_off:
        ps = [two_sample(Counter(hist_on[p]), Counter(hist_off[p]))[0] for p in hist_on if p in hist_off]
        ctx.rec.metric("sampling_pvalues", [round(p, 5) for p in ps])
        ctx.rec.gate("sampling_chi2_pvalue_min", min(1.0, min(ps) * len(ps)), metric="sampling_p_bonferroni")


# ---------------------------------------------------------------------------
# cache hit vs miss equivalence, per tier


def _dp_pin(ctx, key: str = "correctness.cache_routed_dp") -> int:
    """DP ranks to pin requests to (prompt j -> rank j % N; 0 = no pinning), from --set or the profile.
    Pinning is honoured by SGLang (routed_dp_rank) and vLLM (X-data-parallel-rank); inferground's shared
    front end honours routed_dp_rank since 2026-12-03 but dropped it before, and a backend may still place
    requests by itself, so a inferground run that asks for pinning is refused unless the profile declares
    features.routed_dp_rank (that model's server honours it)."""
    dp = int(ctx.options.get(key, 0) or ctx.model.get(key, 0) or 0)
    if dp and ctx.client.dialect == "inferground" and not ctx.model.get("features.routed_dp_rank"):
        raise InfraError(f"{key}={dp} asks for DP rank pinning, but the server's front end does not declare "
                         "routed_dp_rank (features.routed_dp_rank): it would route by itself and the pinning "
                         "would be silently dropped")
    return dp


def _cache_prompts(ctx) -> list:
    """Prompts of the cache equivalence cases: prefixes of the raw completion corpus of greedy_raw
    (official token-id prompts, no prefix shared beyond 3 tokens), duplicates dropped so a cold run
    never hits itself; the conversation texts only when the profile has no raw corpus.

    Prompt j keeps cache_prompt_tokens + (37 j mod page) tokens, so the uncached tail of a hit
    covers every length mod the page size, page-aligned (j = 0) included: the official prompts are
    all 8192 tokens (64 whole pages) and hit equivalently (r2c 2026-11-21: 16/16), while
    conversation prompts of arbitrary length diverged at the first token (r2b). The working set
    (64 x ~1.9k tokens with the reply) stays near r2b's, which every prompt hit."""
    ds = ctx.model.get("correctness.raw_corpus") or ctx.model.get("perf.official_corpus")
    if not ds:
        return [r["prompt"] for r in _cache_rows(ctx)]
    d = ctx.data.json(ds)
    base = int(ctx.model.get("correctness.cache_prompt_tokens", 1536))
    page = int(ctx.model.get("cache.page_tokens", 128))
    seen, out = set(), []
    for p in (d["prompts"] if isinstance(d, dict) else d):
        k = json.dumps(p, separators=(",", ":"))
        if k not in seen:
            seen.add(k)
            out.append(p)
    out = out[: ctx.n(64, 8)]
    return [p[: base + (37 * j) % page] if isinstance(p, list) else p for j, p in enumerate(out)]


def _cache_rows(ctx):
    """Distinct multi-page prompts (no prefix shared between prompts)."""
    convs = ctx.data.jsonl("conversations-256")[: ctx.n(64, 8)]
    rows = []
    for c in convs:
        doc = "\n\n".join(c["turns"])
        while len(doc) < int(ctx.model.get("correctness.cache_doc_chars", 6000)):
            doc += "\n\n" + doc
        rows.append({"id": c["id"], "prompt": doc + "\n\nSummarise the text above in three sentences."})
    return rows


def _metrics_snapshot(ctx) -> dict:
    """Per-tier hit counters, read until two reads 0.3 s apart agree (at most 3 s): an engine whose
    ranks report their counters periodically shows the last requests only after a moment."""
    snap = _metrics_once(ctx)
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        time.sleep(0.3)
        nxt = _metrics_once(ctx)
        if nxt == snap:
            break
        snap = nxt
    return snap


# The front end's count of prompt tokens served from any cache tier. An engine with no counter of its own
# for the device tier (no cached_tokens_total{source="device"}, no [cache] tier_hit_metrics device) gets
# the device tier's hits derived from it when it counts the host tier's: total - host - storage
# (_tier_delta).
TOTAL_CACHED_METRICS = ("inferground:prompt_tokens_cached_total", "prompt_tokens_cached_total")


def _tier_delta(before: dict, after: dict) -> tuple[dict, bool]:
    """Hit tokens per tier between two snapshots (None: no tier counter at all, attribution unverified),
    and whether the device tier's was derived: the engine counts no device hits of its own but does count
    the host tier's, so the device tier's is the total less the host and storage tiers', at least 0 (a
    disk read counted by both the host and the storage counters makes it an undercount, never an
    overcount)."""
    def has(k):
        return k in before or k in after

    if not any(has(k) for k in ("device", "host", "storage")):
        return None, False
    d = {k: after.get(k, 0) - before.get(k, 0) for k in ("device", "host", "storage")}
    derived = not has("device") and has("host") and has("total")
    if derived:
        d["device"] = max(0.0, after.get("total", 0) - before.get("total", 0) - d["host"] - d["storage"])
    return d, derived


def _metrics_once(ctx) -> dict:
    try:
        r = ctx.client.get("/metrics")
    except Exception:  # noqa: BLE001
        return {}
    # [cache] tier_hit_metrics: an engine's own counter of hit tokens per tier (summed over its labels),
    # for an engine without cached_tokens_total{source=...}, e.g. { storage = "x_disk_prefetched_tokens_total" }
    own = dict(ctx.model.get("cache.tier_hit_metrics") or {})
    out = {}
    for line in r.text.splitlines():
        if line.startswith("#"):
            continue
        name, _, val = line.rpartition(" ")
        bare = name.split("{", 1)[0].strip()
        srcs = [s for s, m in own.items() if bare == m or bare == "inferground:" + m]   # with the front end's prefix
        if not srcs and "cached_tokens_total" in name:
            srcs = [s for s in ("device", "host", "storage") if f'source="{s}"' in name and s not in own]
        if not srcs and bare in TOTAL_CACHED_METRICS:
            srcs = ["total"]
        for src in srcs:
            try:
                out[src] = out.get(src, 0.0) + float(val)
            except ValueError:
                pass
    return out


def _cached(res) -> list:
    return [r.get("cached") for r in res["records"]]


def _flush_device(ctx) -> str:
    for path in ("/flush_cache?tier=device", "/flush_cache"):
        r = ctx.client.post(path, {})
        if r.status_code == 200:
            return path
    raise InfraError("no working /flush_cache endpoint to evict the device tier")


def _tier_case(ctx, tier: str):
    prompts = _cache_prompts(ctx)
    salt = uuid.uuid4().hex
    # Raw completion path (no chat template, greedy, ignore_eos) on the greedy_raw corpus, so the
    # run-to-run agreement is the raw path's (~0.98) rather than that of free-text continuations
    # (0.22 on conversation texts, r1 2026-11-21).
    out_len = int(ctx.model.get("correctness.cache_output_len", 256)) if not ctx.quick else 32

    # --set correctness.cache_routed_dp=N pins prompt j to DP rank j % N in every run (an engine whose
    # DP front balances round robin, e.g. the SGLang reference, would otherwise send the hit run's
    # prompt to another rank's cache); engines with a cache-aware router need nothing.
    dp = _dp_pin(ctx)

    def items(s):
        return [{"path": "/v1/completions", "keep_text": True,
                 "body": ctx.client.completion_body(p, max_tokens=out_len, temperature=0, ignore_eos=True,
                                                    cache_salt=s, routed_dp_rank=(j % dp) if dp else None)}
                for j, p in enumerate(prompts)]
    # The host tier is off by default: the host case, and the disk case (the disk tier sits behind the
    # host tier), relaunch a server testkit launched with it on and restore the launch after.
    restore = None
    if tier == "disk":
        disk_args = [a.replace("{out}", str(Path(ctx.out_dir).resolve())) for a in ctx.model.get("cache.disk_args", []) or
                     ctx.options.get("cache.disk_args", []) or DEFAULT_DISK_ARGS]
        restore = host_tier_restart(ctx, disk_args)
    elif tier == "host":
        restore = host_tier_restart(ctx)
    try:
        # miss1 fills the cache, the hit run reuses it, miss2 (fresh salt) runs last so its prefixes
        # cannot evict miss1's before the hit run.
        a1 = run_items(ctx, items(salt), name=f"cache.{tier}.miss1")
        bad = failed(a1)
        check(not bad, f"miss1: {len(bad)} requests failed: {str(bad[0].get('err'))[:120] if bad else ''}")
        time.sleep(1.0)  # let write-through / offload settle
        if tier == "host":
            ctx.rec.metric("flush", _flush_device(ctx))
        elif tier == "disk":
            ctx.restart(list(ctx.server.extra_args))  # host tier is volatile; the disk tier must survive
        before = _metrics_snapshot(ctx)
        b = run_items(ctx, items(salt), name=f"cache.{tier}.hit")
        after = _metrics_snapshot(ctx)
        a2 = run_items(ctx, items(uuid.uuid4().hex), name=f"cache.{tier}.miss2")
        bad = failed(a2)
        check(not bad, f"miss2: {len(bad)} requests failed: {str(bad[0].get('err'))[:120] if bad else ''}")
        miss_cached = [c for c in _cached(a1) + _cached(a2) if c]
        page = int(ctx.model.get("cache.page_tokens", 128))
        check(not any(c >= page for c in miss_cached),
              f"cold requests (fresh cache_salt) reported cached tokens {miss_cached[:5]}: salt isolation broken")
    finally:
        if restore is not None:
            ctx.restart(*restore)
    bad = failed(b)
    check(not bad, f"hit run: {len(bad)} requests failed")
    check(any(c is not None for c in _cached(b)),
          "usage.prompt_tokens_details.cached_tokens is absent (not 0) on every hit request: the engine "
              "does not report cached tokens, so hits cannot be counted (vLLM reports them only when served "
              "with --enable-prompt-tokens-details; SGLang with --enable-cache-report)")
    hits = [c or 0 for c in _cached(b)]
    ctx.rec.metric("hit_cached_tokens_mean", float(np.mean(hits)) if hits else 0.0)
    # Which prompts (in miss1 send order) still hit: an LRU-shaped tail means the cache kept only the
    # most recent part of the working set (r2c 2026-11-21: 16/64, 56..63 all hit).
    ctx.rec.metric("hit_prompts", [j for j, h in enumerate(hits) if h > 0])
    ctx.rec.metric("working_set_tokens", sum(int(r.get("n_in") or 0) + int(r.get("n_out") or 0) for r in a1["records"]))
    hit_idx = [j for j, h in enumerate(hits) if h > 0]
    if hit_idx:  # equivalence on the prompts that did hit, recorded even when too few hit to judge
        ta_h, tb_h, t2_h = ([texts(x)[j] for j in hit_idx] for x in (a1, b, a2))
        ctx.rec.metric("agreement_on_hits", f"{agreement(ta_h, tb_h)[0]:.4f} (n={len(hit_idx)})")
        ctx.rec.metric("self_agreement_on_hits", f"{agreement(ta_h, t2_h)[0]:.4f} (n={len(hit_idx)})")
    ctx.rec.metric("hit_ratio_k_of_n", f"{sum(1 for h in hits if h > 0)}/{len(hits)}")   # read beside a FAIL below
    check(sum(1 for h in hits if h > 0) >= 0.9 * len(hits), f"only {sum(1 for h in hits if h > 0)}/{len(hits)} requests hit")
    src = {"device": "device", "host": "host", "disk": "storage"}[tier]
    delta, derived = _tier_delta(before, after)
    if delta is not None:
        ctx.rec.metric("cached_tokens_by_source", delta)
        if derived:
            ctx.rec.metric("device_attribution", "derived: prompt_tokens_cached_total - host - storage")
            ctx.rec.note("the engine has no device-tier hit counter: the device figure is derived "
                         "(prompt_tokens_cached_total less the host and storage tiers' counters)")
        check(delta.get(src, 0) > 0, f"hits did not come from the {tier} tier{' (device derived)' if derived else ''}: {delta}")
    else:
        ctx.rec.note("no cached_tokens_total{source=...} in /metrics; tier attribution unverified")
    ta, tb, t2 = texts(a1), texts(b), texts(a2)
    self_agree, n, _ = agreement(ta, t2)
    agree, _, diff = agreement(ta, tb)
    thr, srcname = _equiv_threshold(ctx, self_agree, n)
    ctx.rec.metric("agreement", round(agree, 4))
    ctx.rec.metric("self_agreement", round(self_agree, 4))
    ctx.rec.metric("differs_first", diff[:10])
    page = int(ctx.model.get("cache.page_tokens", 128))
    if all(isinstance(p, list) for p in prompts):  # prompt length mod page of the hits that differ
        ctx.rec.metric("differs_len_mod_page", sorted(len(prompts[j]) % page for j in diff))
    # Where outputs part (character index; identical = full length): hit vs miss next to miss vs miss.
    ctx.rec.metric("first_divergence_hit", _pct([_first_divergence(x, y) for x, y in zip(ta, tb) if x and y]))
    ctx.rec.metric("first_divergence_self", _pct([_first_divergence(x, y) for x, y in zip(ta, t2) if x and y]))
    ctx.rec.gate("equivalence", agree, op=">=", threshold=round(thr, 4), source=srcname, metric="agreement")


def _first_token_top(ctx, prompt, salt, k: int, dp_rank) -> tuple[dict, int, int]:
    """Top-k logprobs of the first generated token, cached tokens (None: not reported) and prompt tokens
    of one request."""
    d = ctx.client.completion(prompt, max_tokens=1, temperature=0, logprobs=k, cache_salt=salt,
                              routed_dp_rank=dp_rank)
    tops = (d["choices"][0].get("logprobs") or {}).get("top_logprobs") or []
    check(tops and isinstance(tops[0], dict), "completion top_logprobs missing")
    usage = d.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return tops[0], (None if cached is None else int(cached)), int(usage.get("prompt_tokens") or 0)


def _top_err(ref: dict, y: dict, p_min: float = 0.05) -> dict:
    """Errors of top-k logprobs y against ref (the first miss).
    mae: mean |difference| over both lists' tokens (a token one side lacks takes that side's k-th
    logprob as its bound); mae_p05: the same over the tokens whose ref probability exceeds p_min (the
    tail of the top-k, logprob -8..-13, dominates mae; serving team 2026-11-21); top1: |difference| at
    ref's argmax; argmax: whether the argmax agrees."""
    floor_r, floor_y = min(ref.values()), min(y.values())
    def err(keys):
        e = [abs(ref.get(t, floor_r) - y.get(t, floor_y)) for t in keys]
        return sum(e) / len(e) if e else 0.0
    top = max(ref, key=ref.get)
    return {"mae": err(set(ref) | set(y)), "mae_p05": err([t for t, lp in ref.items() if math.exp(lp) > p_min]),
            "top1": abs(ref[top] - y.get(top, floor_y)), "argmax": top == max(y, key=y.get)}


def _flat_prompts(n: int, seed: int = 20261121) -> list[str]:
    """Word soup ('alpha123 kappa907 ...'): flat next-token distributions (the serving team's probe input,
    top-1 probability median ~0.16), where shape-dependent numerics show most. ~1.5-2k tokens each."""
    import random as _random

    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
             "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi"]
    rng = _random.Random(seed)
    return [" ".join(f"{rng.choice(words)}{rng.randrange(1000)}" for _ in range(420 + 13 * j)) for j in range(n)]


LOGPROBS_PIN_KEY = "correctness.cache_logprobs_routed_dp"


def _logprobs_pin(ctx) -> tuple[int, str]:
    """DP pinning of correctness.cache_equiv.device_logprobs alone: correctness.cache_logprobs_routed_dp
    (for a model whose readings depend on the rank, so the case runs on the ranks the reference was
    recorded on), else correctness.cache_routed_dp as for the other cache cases."""
    dp = _dp_pin(ctx, LOGPROBS_PIN_KEY)
    return (dp, LOGPROBS_PIN_KEY) if dp else (_dp_pin(ctx), "correctness.cache_routed_dp")


@case("correctness.cache_equiv.device_logprobs", order=13, requires=("cache_tiers:device",))
def cache_equiv_device_logprobs(ctx):
    """Prefix-cache hit vs miss at the first token's top-k logprobs, one request at a time (no
    batch effects), judged against the reference engine on the same prompts:
    mae_hit <= the reference's mae_hit + gates.cache_logprob_mae_ref_tol, mae_p05_hit
    (tokens whose miss probability > 5%) <= the reference's + gates.cache_logprob_mae_p05_ref_tol,
    and every hit keeps the miss's argmax (hard gate). The full top-5 mae is dominated by tail tokens
    (logprob -8..-13): SGLang reads 0.683 there but 0.0059 above 5% (W5d), so the p05 gate (coordinator,
    within the user's "not worse than the reference") is the one that bounds the likely tokens;
    tol_p05 0.02 is ~3x the reference's reading and far below the flat prompts' 0.094.

    Why relative to the reference: SGLang and InferGround run the same TRT-LLM sparse attention
    kernel, which picks its variant by the rows of each launch (> 74 rows one CTA, else multi-CTA);
    the short uncached tail of a hit takes the other variant and rounds differently. SGLang itself
    reads mae_hit 0.683 with mae_self 0 (W5c, 32/32 argmax), so a gate on mae_self + 0.02 fails the
    reference too. Both engines are deterministic per prompt at concurrency 1 (mae_self 0), so the
    reading carries no sampling noise; the tolerance 0.05 (~7% of the reference's 0.683) only absorbs
    the two engines' different cache granularity (SGLang caches in 64-token steps, InferGround in
    128-token pages, so the tails differ), and an engine adding its own error on top of the kernel
    variant's fails. mae_self and top1 are reported only. Text-level cache_equiv is unchanged. The flat prompts are reported beside the reference's
    (SGLang flips 2/8 argmax there, W5d), not gated.

    Every prompt has its own salt (a cold request shares nothing with another prompt); cold requests
    must report 0 cached tokens; if one does not (salt not honoured), every cold request is preceded
    by /flush_cache. The corpus prompts (cache_equiv prompts, lengths covering every value mod the
    page) are gated and recorded as the baseline; word-soup prompts with flat distributions are
    reported apart, not gated."""
    k = min(5, int(ctx.model.get("features.max_top_logprobs", 20)))
    dp, pin_key = _logprobs_pin(ctx)
    if dp:
        ctx.rec.metric("routed_dp", {"ranks": dp, "key": pin_key})
    sets = {"corpus": _cache_prompts(ctx)[: ctx.n(32, 8)], "flat": _flat_prompts(ctx.n(8, 2))}
    isolation = "cache_salt"
    rows = []
    for kind, prompts in sets.items():
        for j, p in enumerate(prompts):
            rank = (j % dp) if dp else None
            salt = uuid.uuid4().hex
            if isolation == "flush":
                _flush_device(ctx)
            m1, c1, n_in = _first_token_top(ctx, p, salt, k, rank)
            h, ch, _ = _first_token_top(ctx, p, salt, k, rank)
            if isolation == "flush":
                _flush_device(ctx)
            m2, c2, _ = _first_token_top(ctx, p, uuid.uuid4().hex, k, rank)
            if (c1 or c2) and isolation == "cache_salt":
                isolation = "flush"   # salt not honoured: redo this prompt and the rest with flushes
                ctx.rec.note(f"cold request reported cached tokens ({c1}, {c2}) with a fresh cache_salt; "
                             "every cold request is now preceded by /flush_cache")
                _flush_device(ctx)
                m1, c1, n_in = _first_token_top(ctx, p, salt, k, rank)
                h, ch, _ = _first_token_top(ctx, p, salt, k, rank)
                _flush_device(ctx)
                m2, c2, _ = _first_token_top(ctx, p, uuid.uuid4().hex, k, rank)
            check(ch is not None, "usage.prompt_tokens_details.cached_tokens is absent (not 0) on a hit request: the engine "
                  "does not report cached tokens, so hits cannot be counted (vLLM reports them only when served "
                  "with --enable-prompt-tokens-details; SGLang with --enable-cache-report)")
            c1, c2 = c1 or 0, c2 or 0
            rows.append({"kind": kind, "j": j, "n_in": n_in, "cached": ch, "tail": n_in - ch, "miss_cached": [c1, c2],
                         "hit": _top_err(m1, h), "self": _top_err(m1, m2)})
    ctx.rec.metric("isolation", isolation)
    check(not any(c for r in rows for c in r["miss_cached"]),
          f"cold requests reported cached tokens even after /flush_cache: "
          f"{[r['miss_cached'] for r in rows if any(r['miss_cached'])][:5]}")
    page = int(ctx.model.get("cache.page_tokens", 128))

    def summary(rs):
        out = {"hits": f"{sum(1 for r in rs if r['cached'] > 0)}/{len(rs)}"}
        hr = [r for r in rs if r["cached"] > 0]
        if not hr:
            return out
        for side in ("hit", "self"):
            for key in ("mae", "mae_p05", "top1"):
                out[f"{key}_{side}"] = round(sum(r[side][key] for r in hr) / len(hr), 5)
            out[f"argmax_{side}"] = f"{sum(r[side]['argmax'] for r in hr)}/{len(hr)}"
        tails = sorted(r["tail"] for r in hr)
        out["hit_tail_tokens"] = {"min": tails[0], "p50": tails[len(tails) // 2], "max": tails[-1],
                                  "distinct": len(set(tails))}
        aligned = [r["hit"]["mae"] for r in hr if r["n_in"] % page == 0]
        out["mae_hit_page_aligned"] = round(sum(aligned) / len(aligned), 5) if aligned else None
        return out

    corpus = [r for r in rows if r["kind"] == "corpus"]
    corpus_sum, flat_sum = summary(corpus), summary([r for r in rows if r["kind"] == "flat"])
    ctx.rec.metric("corpus", corpus_sum)
    ctx.rec.metric("flat", flat_sum)
    hit_rows = [r for r in corpus if r["cached"] > 0]
    ctx.rec.metric("corpus_hits", f"{len(hit_rows)}/{len(corpus)}")   # read beside a FAIL below
    check(len(hit_rows) >= 0.9 * len(corpus), f"only {len(hit_rows)}/{len(corpus)} corpus requests hit")
    worst = sorted(rows, key=lambda r: -r["hit"]["mae"])[:8]
    ctx.rec.metric("worst", [{"kind": r["kind"], "j": r["j"], "n_in": r["n_in"], "cached": r["cached"],
                              **{f"{key}_hit": round(r["hit"][key], 4) for key in ("mae", "mae_p05", "top1")},
                              "mae_self": round(r["self"]["mae"], 4)} for r in worst])
    mae_hit = sum(r["hit"]["mae"] for r in hit_rows) / len(hit_rows)
    mae_p05 = sum(r["hit"]["mae_p05"] for r in hit_rows) / len(hit_rows)
    argmax_ok = sum(r["hit"]["argmax"] for r in hit_rows)
    import hashlib

    digest = hashlib.sha256(json.dumps(sets["corpus"], separators=(",", ":")).encode()).hexdigest()[:16]
    ctx.emit_baseline("mae_hit", round(mae_hit, 5), n=len(hit_rows), keep_on_fail=True,
                      artifact_obj=[{"j": r["j"], "n_in": r["n_in"], "cached": r["cached"],
                                     **{f"{key}_hit": round(r["hit"][key], 5) for key in ("mae", "mae_p05", "top1")},
                                     "argmax_hit": r["hit"]["argmax"]} for r in hit_rows],
                      extra={"prompts_sha": digest, "argmax_hit": f"{argmax_ok}/{len(hit_rows)}",
                             "mae_p05_hit": round(mae_p05, 5), "flat": flat_sum})
    if ctx.mode in ("baseline", "prewarm"):
        return
    ref = ctx.baselines.find(ctx.rec.case_id, "mae_hit")
    if ctx.model.get("gates.cache_logprob_exact"):
        # Bitwise mode (profile gates.cache_logprob_exact = true, for a model whose first token any
        # rounding change flips): a hit must reproduce the miss exactly, so
        # mae_hit = mae_p05_hit = 0 and every argmax kept; the reference is reported, never a bound.
        if ref is not None:
            ctx.rec.baseline_ref = f"{ref['provenance']['engine']}:{ref['mean']}"
            ctx.rec.metric("ref_mae_hit", ref["mean"])
            ctx.rec.metric("ref_argmax_hit", ref.get("argmax_hit"))
            ctx.rec.metric("ref_same_prompts", ref.get("prompts_sha") == digest)
        ctx.rec.gate("cache_logprob_mae", mae_hit, op="<=", threshold=0.0, source="bitwise", metric="mae_hit")
        ctx.rec.gate("cache_logprob_mae_p05", mae_p05, op="<=", threshold=0.0, source="bitwise",
                     metric="mae_p05_hit")
        ctx.rec.gate("cache_argmax_hit", argmax_ok, op=">=", threshold=len(hit_rows), source="all_hits",
                     metric="argmax_hit")
        return
    if ctx.model.get("gates.cache_logprob_reference") == "none":
        # The reference engine reports no cached tokens, so it has no hit/miss figure to bound this one
        # by: this engine's figures are reported, not judged (the device case still judges hit vs miss).
        ctx.rec.note("reference engine reports no cached tokens: hit-vs-miss logprob figures reported only")
        ctx.rec.metric("mae_hit", round(mae_hit, 5))
        ctx.rec.metric("mae_p05_hit", round(mae_p05, 5))
        ctx.rec.metric("argmax_hit", f"{argmax_ok}/{len(hit_rows)}")
        return
    if ref is None:
        raise InfraError("no reference baseline correctness.cache_equiv.device_logprobs/mae_hit "
                         "(SGLang stage cache-equiv)")
    if ref.get("prompts_sha") != digest:
        raise InfraError(f"reference measured other prompts (prompts_sha {ref.get('prompts_sha')} != {digest})")
    ctx.rec.baseline_ref = f"{ref['provenance']['engine']}:{ref['mean']}"
    ctx.rec.metric("ref_mae_hit", ref["mean"])
    ctx.rec.metric("ref_mae_p05_hit", ref.get("mae_p05_hit"))
    ctx.rec.metric("ref_argmax_hit", ref.get("argmax_hit"))
    # flat (word-soup) prompts: reported beside the reference, not gated
    keys = ("hits", "mae_hit", "mae_p05_hit", "top1_hit", "argmax_hit")
    ctx.rec.metric("flat_vs_reference", {key: {"this": flat_sum.get(key), "reference": (ref.get("flat") or {}).get(key)}
                                         for key in keys})
    if ref["provenance"].get("note"):
        ctx.rec.metric("ref_note", ref["provenance"]["note"])
    tol = float(ctx.model.get("gates.cache_logprob_mae_ref_tol", 0.05))
    ctx.rec.gate("cache_logprob_mae", mae_hit, op="<=", threshold=round(ref["mean"] + tol, 5),
                 source="reference_plus_tolerance", metric="mae_hit")
    if ref.get("mae_p05_hit") is None:
        raise InfraError("reference entry has no mae_p05_hit (recorded before 2026-11-21 evening)")
    tol_p05 = float(ctx.model.get("gates.cache_logprob_mae_p05_ref_tol", 0.02))
    ctx.rec.gate("cache_logprob_mae_p05", mae_p05, op="<=", threshold=round(ref["mae_p05_hit"] + tol_p05, 5),
                 source="reference_plus_tolerance", metric="mae_p05_hit")
    ctx.rec.gate("cache_argmax_hit", argmax_ok, op=">=", threshold=len(hit_rows), source="all_hits",
                 metric="argmax_hit")


def _bi_flush(ctx) -> str:
    """Prefix-cache flush before a batch-invariance variant (the target must miss): the engine's own
    endpoint, or "unsupported (...)" recorded when it has none."""
    path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"
    r = ctx.client.post(path, {})
    return path if r.status_code == 200 else f"unsupported ({path} {r.status_code})"


def _bi_read(choice: dict) -> dict:
    """Generated tokens and, per position, the top-k (token, logprob) pairs in the order served."""
    lp = choice.get("logprobs") or {}
    tops = lp.get("top_logprobs") or []
    check(tops and all(isinstance(t, dict) for t in tops), "completion top_logprobs missing")
    return {"tokens": list(lp.get("tokens") or []),
            "tops": [[(k, float(v)) for k, v in t.items()] for t in tops]}


def _bi_compare(x: dict, y: dict) -> dict:
    """Bitwise comparison of two generations: the first position whose token or top-k list (tokens in
    order, logprobs ==, -inf as -inf) differs, None when all agree, and |top-1 logprob difference| there."""
    n = max(len(x["tops"]), len(y["tops"]), len(x["tokens"]), len(y["tokens"]))
    for i in range(n):
        tx = x["tokens"][i] if i < len(x["tokens"]) else None
        ty = y["tokens"][i] if i < len(y["tokens"]) else None
        px = x["tops"][i] if i < len(x["tops"]) else None
        py = y["tops"][i] if i < len(y["tops"]) else None
        if tx != ty or px != py:
            d = None
            if px and py:
                top = max(px, key=lambda kv: kv[1])
                d = abs(top[1] - dict(py).get(top[0], min(v for _, v in py)))
            return {"first": i, "top1_diff": d}
    return {"first": None, "top1_diff": None}


@case("correctness.batch_invariance", order=14, requires=("correctness.batch_invariance",))
def batch_invariance(ctx):
    """Batch-composition invariance at the API (bitwise by default): the
    same greedy request gives bit-identical top-k logprobs and tokens at every one of its 32 positions
    alone (twice), inside a batch of decoding fillers, and in one prefill forward with another prompt.
    Prompts: the cache_equiv corpus (token ids, raw completion path), prompt j pinned to DP rank
    j % correctness.cache_routed_dp. Variants, each after a prefix-cache flush so the target misses:
      a  alone on an idle server, run twice (a1, a2: the engine reproduces itself);
      b  after correctness.batch_invariance_fillers streamed fillers per DP rank (~500-token text,
         256 tokens, ignore_eos) have each produced 4 tokens, so the target's prefill and decode share
         steps with their decode rows (and the other ranks change the MoE expert loads);
      c  a blocker (2000 tokens, max_tokens 1) holds the target's rank, then the target and a
         256-token filler, both pinned to that rank, are sent at once and queue into one forward
         (SKIP when no DP rank pinning is configured; inferground needs features.routed_dp_rank).
    Pairs (a1, a2), (b, a1), (c, a1): with gates.batch_invariance_exact every prompt must match at
    every position, and a skipped variant c fails its pair; otherwise (and for references) reported
    only. [correctness] batch_invariance_c = "model_line" moves c to the model line's own script (it
    is recorded COVERED_ELSEWHERE, not run here); a and b run unpinned too (b's fillers then form
    cache.dp_ranks groups). Chunking and graph-vs-eager stay in
    the engine's own gates (not reachable from the API)."""
    import concurrent.futures as cf
    import threading

    prompts = _cache_prompts(ctx)[: ctx.n(32, 4)]
    check(prompts and all(isinstance(p, list) for p in prompts),
          "batch_invariance needs a token-id corpus (correctness.raw_corpus / perf.official_corpus)")
    ds = ctx.model.get("correctness.raw_corpus") or ctx.model.get("perf.official_corpus")
    corpus = ctx.data.json(ds)
    corpus = corpus["prompts"] if isinstance(corpus, dict) else corpus
    blocker_ids, pair_ids = list(corpus[-1])[:2000], list(corpus[-2])[:256]
    dp = _dp_pin(ctx)
    k = min(20, int(ctx.model.get("features.max_top_logprobs", 20)))
    n_out = int(ctx.model.get("correctness.batch_invariance_tokens", 32))
    kw = {"max_tokens": n_out, "temperature": 0, "top_p": 1.0, "seed": 0, "logprobs": k}

    def target(p, j):
        d = ctx.client.completion(p, routed_dp_rank=(j % dp) if dp else None, **kw)
        return _bi_read(d["choices"][0])

    flushes = {}
    flushes["a1"] = _bi_flush(ctx)
    a1 = [target(p, j) for j, p in enumerate(prompts)]
    flushes["a2"] = _bi_flush(ctx)
    a2 = [target(p, j) for j, p in enumerate(prompts)]

    # b: streamed fillers per rank, the target sent once every filler is decoding
    rows = ctx.data.jsonl("prompts-512")
    per_rank = int(ctx.model.get("correctness.batch_invariance_fillers", ctx.n(15, 2)))
    # unpinned: as many filler groups as the server has DP ranks (cache.dp_ranks), so a router that
    # balances spreads them over every rank and the target, wherever it lands, decodes beside fillers
    ranks = list(range(dp)) if dp else [None] * max(1, int(ctx.model.get("cache.dp_ranks", 1)))
    flushes["b"] = _bi_flush(ctx)
    b = []
    for j, p in enumerate(prompts):
        stop = threading.Event()
        started = [threading.Event() for _ in range(per_rank * len(ranks))]

        class _Cancel(Exception):
            pass

        def filler(i):
            seen = [0]

            def on_event(ev):
                seen[0] += 1
                if seen[0] >= 4:
                    started[i].set()
                    # decoding: stop reading until the target is done. The rest of this filler's
                    # stream (at most 256 tokens) waits in the socket buffers while the server keeps
                    # decoding it; parsing every event of every filler in this one process is what
                    # held the client at its CPU limit (the guard's HOST_BOUND)
                    stop.wait()
                if stop.is_set():
                    raise _Cancel()
            body = ctx.client.completion_body(rows[(j * 37 + i) % len(rows)]["prompt"], max_tokens=256,
                                              temperature=0, ignore_eos=True, stream=True,
                                              routed_dp_rank=ranks[i % len(ranks)])
            try:
                ctx.client.stream("/v1/completions", body, on_event=on_event)
            except _Cancel:
                pass
            finally:
                started[i].set()

        with cf.ThreadPoolExecutor(max_workers=len(started)) as ex:
            futs = [ex.submit(filler, i) for i in range(len(started))]
            try:
                for e in started:
                    check(e.wait(300), "batch_invariance: a filler did not start decoding within 300 s")
                b.append(target(p, j))
            finally:
                # every exit releases the fillers that wait in on_event
                stop.set()
                for f in futs:
                    f.result()

    # c: one forward with another prompt, behind a blocker on the same rank
    c, c_skip = [], None
    c_where = ctx.model.get("correctness.batch_invariance_c")
    if c_where == "model_line":
        # covered by the model line's own script (pinned through the engine's own entry point, with
        # its internal digest check): recorded, neither run nor a SKIP-means-FAIL here
        ctx.rec.metric("variant_c", "COVERED_ELSEWHERE (correctness.batch_invariance_c = model_line)")
    elif c_where not in (None, "", "testkit"):
        raise InfraError(f"[correctness].batch_invariance_c {c_where!r}: 'testkit' (default) or 'model_line'")
    elif not dp:
        c_skip = "no DP rank pinning configured (correctness.cache_routed_dp)"
    else:
        flushes["c"] = _bi_flush(ctx)
        for j, p in enumerate(prompts):
            rank = j % dp
            # a blocker holds the rank; the target and another prompt, both pinned to it, queue behind
            # it and enter one forward together (no prompt list: inferground's front end refuses those)
            with cf.ThreadPoolExecutor(max_workers=3) as ex:
                blk = ex.submit(ctx.client.post, "/v1/completions",
                                ctx.client.completion_body(blocker_ids, max_tokens=1, temperature=0,
                                                           routed_dp_rank=rank))
                time.sleep(0.05)
                tgt = ex.submit(ctx.client.post, "/v1/completions", ctx.client.completion_body(p, routed_dp_rank=rank, **kw))
                oth = ex.submit(ctx.client.post, "/v1/completions",
                                ctx.client.completion_body(pair_ids, routed_dp_rank=rank, **kw))
                r, r2 = tgt.result(), oth.result()
                blk.result()
            if r.status_code != 200 or r2.status_code != 200:
                c_skip = f"the pinned pair was not served ({r.status_code}/{r2.status_code}: {r.text[:120]})"
                c = []
                break
            c.append(_bi_read(r.json()["choices"][0]))
    ctx.rec.metric("flush", flushes)
    ctx.rec.metric("dp_pinned", dp)
    ctx.rec.metric("fillers_per_rank", per_rank)

    pairs = {"a1_vs_a2": (a1, a2), "b_vs_a1": (b, a1)}
    exact = ctx.mode not in ("baseline", "prewarm") and bool(ctx.model.get("gates.batch_invariance_exact"))
    if c_where == "model_line":
        pass
    elif c_skip:
        ctx.rec.metric("variant_c", f"SKIP: {c_skip}")
        if exact:   # the gate needs all three pairs: a skipped forward variant is a failure, not a pass
            ctx.rec.gate("batch_invariance_c_vs_a1", 0, op=">=", threshold=len(prompts), source="bitwise",
                         metric="c_vs_a1.identical (variant c skipped)")
    else:
        pairs["c_vs_a1"] = (c, a1)
    first_bad = None
    summary = {}
    for name, (xs, ys) in pairs.items():
        cmp = [_bi_compare(x, y) for x, y in zip(xs, ys)]
        diffs = [(j, r) for j, r in enumerate(cmp) if r["first"] is not None]
        tops = [r["top1_diff"] for _, r in diffs if r["top1_diff"] is not None]
        summary[name] = {"identical": f"{len(cmp) - len(diffs)}/{len(cmp)}",
                         "first_diff_positions": dict(sorted(Counter(r["first"] for _, r in diffs).items())),
                         "top1_mae_at_diff": round(sum(tops) / len(tops), 6) if tops else None,
                         "prompts_differing": [j for j, _ in diffs][:16]}
        if diffs and first_bad is None:
            j, r = diffs[0]
            first_bad = {"prompt": j, "pair": name, "position": r["first"]}
        if exact:
            ctx.rec.gate(f"batch_invariance_{name}", len(cmp) - len(diffs), op=">=", threshold=len(cmp),
                         source="bitwise", metric=f"{name}.identical")
    ctx.rec.metric("pairs", summary)
    ctx.rec.metric("first_difference", first_bad)


def _reply_ids(ctx, choice: dict, reply: str, n_gen: int) -> tuple[list[int] | None, str]:
    """(token ids of a completion's reply, where they came from). In order: the response's own ids
    (choice token_ids, as vLLM's return_token_ids); the engine's /tokenize of the whole reply text,
    accepted with one id per generated token that detokenizes back to the reply; the reply's logprobs
    tokens (one decoded string per generated token) each through /tokenize, accepted when every string
    is exactly one id and the ids detokenize back to the reply (a model that generated "." and "\n" as
    two tokens where the whole text tokenizes to one ".\n"). None when none holds: the follow-up could
    not repeat the generated tokens. The follow-up's hit check (cached_tokens) checks the ids again."""
    ids = choice.get("token_ids")
    if isinstance(ids, list) and ids and all(isinstance(t, int) for t in ids):
        return list(ids), "response"
    pieces = list((choice.get("logprobs") or {}).get("tokens") or [])
    if choice.get("finish_reason") == "stop" and pieces and len(pieces) == n_gen and (
            not pieces[-1] or ("".join(pieces) != reply and not reply.endswith(pieces[-1]))):
        # the token that ended the reply is counted and has a logprob entry, but is not in the text
        pieces, n_gen = pieces[:-1], n_gen - 1
    if n_gen <= 0:   # nothing to repeat: a follow-up would only show a hit on the prompt
        return None, "empty: the reply has no token before its end"
    ids = ctx.client.tokenize(reply)
    if len(ids) == n_gen and ctx.client.detokenize(ids) == reply:
        return ids, "tokenize"
    why = (f"tokenize: {len(ids)} ids for {n_gen} generated tokens" if len(ids) != n_gen
           else "tokenize: the ids do not detokenize to the reply")
    if len(pieces) != n_gen or not all(isinstance(t, str) for t in pieces):
        return None, f"{why}; logprobs: {len(pieces)} tokens for {n_gen} generated"
    cut = [k for k, t in enumerate(pieces) if "\ufffd" in t]
    if cut:   # a byte-level token cut inside a UTF-8 character: its string does not give its id back
        return None, f"{why}; logprobs: token {cut[0]} decodes to a partial character (U+FFFD)"
    per = [ctx.client.tokenize(t) for t in pieces]
    bad = [k for k, x in enumerate(per) if len(x) != 1]
    if bad:
        return None, f"{why}; logprobs: token {bad[0]} ({pieces[bad[0]]!r}) is {len(per[bad[0]])} ids"
    ids = [x[0] for x in per]
    if ctx.client.detokenize(ids) != reply:
        return None, f"{why}; logprobs: the ids do not detokenize to the reply"
    return ids, "logprobs"


def _generated_suffix(ctx, tail: int) -> list[int]:
    """Token ids of the follow-up's suffix Q: one short instruction, preceded by as many filler
    sentences as it takes to reach ``tail`` tokens (a model whose last ``tail`` prompt tokens never hit)."""
    ask = "\n\nContinue in one sentence."
    filler = "The passage above is complete and nothing has been left out of it. "
    for k in range(0, 4096):
        ids = ctx.client.tokenize(("\n\n" + filler * k if k else "") + ask)
        if len(ids) >= tail:
            return ids
    raise InfraError(f"no suffix of {tail} tokens")


@case("correctness.cache_equiv.generated", order=15, requires=("correctness.cache_generated", "cache_tiers:device"))
def cache_equiv_generated(ctx):
    """Generated tokens served from the prefix cache (hit and miss bitwise equal, generated tokens
    included). Every request is a token-id prompt, so
    the follow-up repeats the tokens the engine generated, not a re-tokenized text. Per prompt P (cache_equiv
    corpus text through /tokenize, its own cache_salt, DP rank j % correctness.cache_routed_dp): (1) ids(P)
    with max_tokens G, greedy, top-k logprobs -> reply ids R (_reply_ids); (2) ids(P) + R + ids(Q) with the
    same salt, which must hit ids(P) + R (cached_tokens >= the whole pages of len(P) + len(R) - 1; a miss
    is no result, never a pass); (3) after a flush, the same ids cold. (2) vs (3) at every generated
    position: top-k token order and logprobs == and the tokens. With gates.cache_logprob_exact every prompt
    must match; otherwise (and for references) reported only. The ids each request sent are kept in the
    artifact cache_equiv.generated.ids.jsonl.
    A model that always recomputes the last cache.uncached_tail_tokens of a prompt (its cache can hit at
    most the whole pages of len - tail) gets a suffix Q of at least that many tokens, so the pages of
    P + R still lie inside the part that can hit; the expected hit is unchanged."""
    prompts = [r["prompt"] for r in _cache_rows(ctx)][: ctx.n(16, 4)]
    check(prompts, "no prompts for cache_equiv.generated")
    dp = _dp_pin(ctx)
    k = min(20, int(ctx.model.get("features.max_top_logprobs", 20)))
    g = int(ctx.model.get("correctness.cache_generated_tokens", 32))
    page = int(ctx.model.get("cache.page_tokens", 128))
    q_ids = _generated_suffix(ctx, int(ctx.model.get("cache.uncached_tail_tokens", 0) or 0))
    ctx.rec.metric("suffix_tokens", len(q_ids))
    kw = {"max_tokens": g, "temperature": 0, "top_p": 1.0, "seed": 0, "logprobs": k}
    # The follow-ups (hit and cold) are compared position by position over G tokens: ignore_eos, so an
    # early end of sequence cannot leave a reply with nothing to compare. An empty reply then is a defect.
    kw_follow = {**kw, "ignore_eos": True}
    # correctness.cache_generated_ban_tokens (token ids, e.g. the end of sequence): an engine whose
    # ignore_eos only keeps generating after an end of sequence (SGLang's) can still emit it, so a
    # first reply ends at once (nothing generated to hit) or the two follow-ups split at a near tie
    # with it. These ids get logit_bias -100 in all three requests, and the first one ignore_eos too.
    ban = [int(t) for t in (ctx.model.get("correctness.cache_generated_ban_tokens") or [])]
    ctx.rec.metric("banned_tokens", ban)
    if ban:
        bias = {"logit_bias": {str(t): -100 for t in ban}}
        kw = {**kw, **bias, "ignore_eos": True}
        kw_follow = {**kw_follow, **bias}
    rows, no_hit, sent = [], [], []
    try:
        _generated_loop(ctx, prompts, dp, page, q_ids, kw, kw_follow, rows, no_hit, sent)
    finally:   # the ids and responses each request got, also when a check stops the case
        ctx.artifact("cache_equiv.generated.ids.jsonl", sent)
    _generated_verdict(ctx, prompts, rows, no_hit, sent)


def _follow_reply(resp: dict, what: str, j: int) -> dict:
    """The choice of a follow-up sent with ignore_eos: an empty reply is a defect (FAIL), not a reply
    to compare."""
    choice = resp["choices"][0]
    n = int((resp.get("usage") or {}).get("completion_tokens") or 0)
    check(n > 0, f"prompt {j}: the {what} follow-up (ignore_eos) returned {n} tokens, finish_reason "
                 f"{choice.get('finish_reason')!r} (responses: artifact cache_equiv.generated.ids.jsonl)")
    return choice


def _generated_loop(ctx, prompts, dp, page, q_ids, kw, kw_follow, rows, no_hit, sent) -> None:
    for j, p in enumerate(prompts):
        rank = (j % dp) if dp else None
        salt = uuid.uuid4().hex
        p_ids = ctx.client.tokenize(p)
        first = ctx.client.completion(p_ids, cache_salt=salt, routed_dp_rank=rank, **kw)
        choice = first["choices"][0]
        reply = choice.get("text") or ""
        n_gen = int((first.get("usage") or {}).get("completion_tokens") or 0)
        r_ids, source = _reply_ids(ctx, choice, reply, n_gen)
        rec = {"j": j, "dp_rank": rank, "prompt_ids": p_ids, "reply_ids": r_ids, "reply_ids_source": source,
               "reply_text": reply, "suffix_ids": q_ids}
        sent.append(rec)
        if r_ids is None:
            no_hit.append({"j": j, "cached": None, "want": None, "reply_ids": source})
            continue
        want = max(0, (len(p_ids) + len(r_ids) - 1) // page * page)
        follow = p_ids + r_ids + q_ids
        hit = ctx.client.completion(follow, cache_salt=salt, routed_dp_rank=rank, **kw_follow)
        cached = cached_tokens(hit)
        rec.update(cached=cached, want=want, hit_response={"choice": hit["choices"][0], "usage": hit.get("usage")})
        if cached is None or cached < want:
            no_hit.append({"j": j, "cached": cached, "want": want, "reply_ids": source})
            continue
        _flush_device(ctx)
        cold = ctx.client.completion(follow, cache_salt=uuid.uuid4().hex, routed_dp_rank=rank, **kw_follow)
        rec["cold_response"] = {"choice": cold["choices"][0], "usage": cold.get("usage")}
        r = _bi_compare(_bi_read(_follow_reply(hit, "hit", j)), _bi_read(_follow_reply(cold, "cold", j)))
        rows.append({"j": j, "cached": cached, "want": want, "reply_tokens": len(r_ids), **r})


def _generated_verdict(ctx, prompts, rows, no_hit, sent) -> None:
    diffs = [r for r in rows if r["first"] is not None]
    tops = [r["top1_diff"] for r in diffs if r["top1_diff"] is not None]
    ctx.rec.metric("prompts", len(prompts))
    ctx.rec.metric("reply_ids_source", dict(Counter(s["reply_ids_source"].split(":")[0] for s in sent)))
    ctx.rec.metric("hit_generated", f"{len(rows)}/{len(prompts)}")
    ctx.rec.metric("identical", f"{len(rows) - len(diffs)}/{len(rows)}")
    ctx.rec.metric("first_diff_positions", dict(sorted(Counter(r["first"] for r in diffs).items())))
    ctx.rec.metric("top1_mae_at_diff", round(sum(tops) / len(tops), 6) if tops else None)
    ctx.rec.metric("no_hit", no_hit[:16])
    if no_hit:
        raise InfraError(f"NO_RESULT: {len(no_hit)}/{len(prompts)} follow-ups did not hit their prompt and generated "
                         f"tokens (e.g. {no_hit[0]}); the generated-token path was not exercised "
                         f"(ids sent: artifact cache_equiv.generated.ids.jsonl)")
    if ctx.mode not in ("baseline", "prewarm") and ctx.model.get("gates.cache_logprob_exact"):
        ctx.rec.gate("cache_generated_identical", len(rows) - len(diffs), op=">=", threshold=len(rows),
                     source="bitwise", metric="identical")


DEFAULT_DISK_ARGS = ["--kv-disk-cache-dir", "{out}/kv-disk", "--kv-disk-cache-size", "64G"]


@case("correctness.cache_equiv.device", order=10, requires=("cache_tiers:device",))
def cache_equiv_device(ctx):
    """GPU prefix-cache hit produces the same greedy output as a miss."""
    _tier_case(ctx, "device")


@case("correctness.cache_equiv.host", order=11, requires=("cache_tiers:host",))
def cache_equiv_host(ctx):
    """Host-memory tier hit (device flushed) produces the same greedy output as a miss."""
    _tier_case(ctx, "host")


@case("correctness.cache_equiv.disk", order=12, managed_only=True, requires=("cache_tiers:disk",))
def cache_equiv_disk(ctx):
    """Disk tier hit after a restart produces the same greedy output as a miss."""
    _tier_case(ctx, "disk")


def dumps(o) -> str:
    return json.dumps(o, sort_keys=True)
