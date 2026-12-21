"""perf.mix: output rate and TTFT under mixed chat loads, phase by phase, against a same-machine
competitor baseline.

perf.official runs one shape (8K in, 1K out, ignore_eos, greedy) and stability.soak judges
errors and leaks only. Neither catches a server that is fast in the official shape and slow
when sampled, constrained, disconnecting or long-input requests share the batch (2026-11-22: a
server 16 % ahead of its competitor in perf.official was 30-60x behind it in the soak mix). Phases
(each a closed loop of streamed chat requests over prompts-512, thinking off, max_tokens 64 /
256 / 1024 at random, as the soak's ShareGPT items):

- greedy:      C (perf.mix_concurrency, 256), temperature 0;
- t07:         C, temperature 0.7;
- schema10:    C, greedy plus 10 % json_schema requests (temperature 0.7, not streamed);
- disconnect5: C, greedy plus 5 % streams (temperature 0.7) that disconnect after 3 chunks;
- soak_mix:    perf.mix_soak_concurrency (256, the same as the other four phases; it was 384
               before 2026-12-01, with no recorded reason), stability.soak's own mix.

Each phase warms up for perf.mix_warmup_s (45), measures perf.mix_window_s (180), then sends
nothing new and lets the requests in flight finish for up to perf.mix_drain_s (60) before they
are cut. Output tokens come from each request's usage (streams ask for it) and are counted in
the window in proportion to the request's content chunks there (a request that is not
streamed: in proportion to its time there). TTFT is that of the streamed requests whose first
chunk falls in the window.

Gate (the A1 method of correctness.sampling.reference: a hypothesis test per comparison,
Bonferroni across them, the corrected p against a minimum). The window is split into
perf.mix_batches (12) equal batches; each batch gives an output rate and the TTFT p50 / p90 of
its requests (batch means: a closed loop's requests are not independent, consecutive batches of
15 s are close to it). Per phase, one-sided Welch t-tests on the batches:

- output rate: H0 "rate >= (1 - perf.mix_tok_s_tolerance) x the reference's";
- TTFT p50 and p90, on logs: H0 "TTFT <= (1 + perf.mix_ttft_tolerance) x the reference's".

Both tolerances are 0 (the target "every phase's rate above the
competitor, TTFT p50 / p90 no worse"): a phase passes only when no shortfall is significant. A
mean behind the reference without significance is reported in `behind_not_significant`.

The smallest p times the number of comparisons is gated against mix_pvalue_min (0.001, as
sampling_chi2_pvalue_min).

Per request kind (sharegpt, long, disconnect, ...) and per prompt-length band (prompt_tokens
<= 2048, > 2048, unknown when the server sent no usage) each phase reports TTFT p50 / p90 / p99:
a minority kind (long documents, 2 % of soak_mix) cannot move the phase's p90, so a server that
starves it passes the phase gate. The kinds that are not streamed (long, tools, structured in
soak_mix) have no TTFT; for them the end-to-end latency (request sent to the whole response) of
the requests that end in the window stands in, reported per kind as p50 / p90 / p99 too.
Gate mix_kind_pvalue_min (0.001) per kind with data in the reference (TTFT p90 for a streamed
kind, latency p90 otherwise): how many of the kind's values are above the reference kind's p90 x
(1 + perf.mix_ttft_tolerance); one-sided binomial test of that count against 10 % (H0 "the
kind's p90 is no later than the reference's"), Bonferroni across the kinds. A kind whose requests
produced no value in the window at all is worse than any reference (p 0). A reference without
per-kind entries is reported in `kind_not_gated` and not gated.

References: every competitor (SGLang, vLLM, DeepInfer) with a perf.mix baseline of the same method,
concurrency, window and batch count (recorded with `testkit baseline`, as perf.official's). Each
phase and each kind is compared with each of them, and the Bonferroni factor is the number of
comparisons actually made: a phase passes only when it is not significantly behind any competitor.
`vs_reference_all` has every competitor's comparison per phase; `vs_reference` keeps one per phase,
the competitor with the smallest p (the least favourable). Kind comparisons are keyed
`phase.kind.metric@engine`.

Known gaps (profile perf.mix_known_gaps, a table "phase@engine" or "phase.metric@engine" -> reason):
those comparisons are made and reported in `known_gap` (with whether they are significant), and
left out of the gates; the Bonferroni factors still count them. A known gap that is no longer
significant, or names no comparison made, is noted.
"""

from __future__ import annotations

import functools
import json
import math
import os
import random
import statistics
import subprocess
from pathlib import Path

from testkit.bench import loadgen
from testkit.core import GENERIC_GATES, InfraError, case, check
from testkit.suites.api import PERSON_SCHEMA
from testkit.suites.common import no_think

METHOD = "mix-batch-means-2026-11-22"
PHASES = ("greedy", "t07", "schema10", "disconnect5", "soak_mix")
REFERENCE_ENGINES = ("sglang", "vllm", "deepinfer")
METRICS = ("output_tok_per_s", "ttft_p50_s", "ttft_p90_s")
N_ITEMS = 400


def _opt(ctx, key: str, default):
    v = ctx.options.get(key)
    if v is None:
        v = ctx.model.get(key)
    return default if v is None else v


def _sharegpt(ctx, rng, prompts, temperature) -> dict:
    body = ctx.client.chat_body([{"role": "user", "content": rng.choice(prompts)}],
                                max_tokens=rng.choice([64, 256, 1024]), temperature=temperature, stream=True,
                                stream_options={"include_usage": True}, **no_think(ctx))
    return {"path": "/v1/chat/completions", "body": body, "stream": True, "kind": "sharegpt"}


def _structured(ctx, i) -> dict:
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA}}
    body = ctx.client.chat_body([{"role": "user", "content": f"Invent person #{i} as JSON."}], response_format=rf,
                                max_tokens=256, temperature=0.7, **no_think(ctx))
    return {"path": "/v1/chat/completions", "body": body, "kind": "structured"}


def _disconnect(ctx, rng, prompts) -> dict:
    body = ctx.client.chat_body([{"role": "user", "content": rng.choice(prompts)}], max_tokens=256, temperature=0.7,
                                stream=True, stream_options={"include_usage": True}, **no_think(ctx))
    return {"path": "/v1/chat/completions", "body": body, "stream": True, "disconnect_after": 3, "kind": "disconnect"}


def phase_items(ctx, phase: str) -> list[dict]:
    """The phase's request sequence (seeded: every engine gets the same one)."""
    if phase == "soak_mix":
        from testkit.suites.stability import _mixed_items
        # perf.mix_long_chars: a long-document budget that fits the context the gate is run at
        # (unset: stability.long_chars, the soak's own)
        return _mixed_items(ctx, n=N_ITEMS, long_chars=_opt(ctx, "perf.mix_long_chars", None))
    rng = random.Random(f"perf.mix.{phase}")
    prompts = [r["prompt"] for r in ctx.data.jsonl("prompts-512")]
    items = []
    for i in range(N_ITEMS):
        u = rng.random()
        if phase == "schema10" and u < 0.10 and ctx.has("structured:json_schema"):
            items.append(_structured(ctx, i))
        elif phase == "disconnect5" and u < 0.05:
            items.append(_disconnect(ctx, rng, prompts))
        else:
            items.append(_sharegpt(ctx, rng, prompts, 0.7 if phase == "t07" else 0))
    return items


def chunk_times(rec: dict) -> list[float]:
    """Wall-clock times of a streamed request's content chunks (t0 + TTFT + the inter-chunk gaps)."""
    if rec.get("ttft") is None:
        return []
    t = rec["t0"] + rec["ttft"]
    out = [t]
    for gap in rec.get("itl") or []:
        t += gap
        out.append(t)
    return out


def tokens_in(rec: dict, chunks: list[float], begin: float, end: float) -> float:
    """Output tokens of one request counted in [begin, end)."""
    n = rec.get("n_out") or 0
    if not n or not rec.get("ok"):
        return 0.0
    if chunks:
        return n * sum(begin <= t < end for t in chunks) / len(chunks)
    t0, t1 = rec["t0"], rec["t0"] + max(rec.get("latency") or 0.0, 1e-9)
    return n * max(0.0, min(end, t1) - max(begin, t0)) / (t1 - t0)


def ended(rec: dict) -> bool:
    """The reply ended by itself (end of sequence, a stop token or string, a tool call), not at max_tokens or
    cut: an engine that counts the token that ends a reply has one more token in n_out, one that leaves
    it out (InferGround before 2026.12.14) does not."""
    return rec.get("finish") in ("stop", "tool_calls")


def _q(vals: list[float], q: float):
    if not vals:
        return None
    vals = sorted(vals)
    pos = q * (len(vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def summarise(records: list[dict], begin: float, window_s: float, batches: int) -> dict:
    """Window totals, per-batch series and per-kind numbers of one phase's records."""
    end = begin + window_s
    width = window_s / batches
    edges = [begin + k * width for k in range(batches + 1)]
    tok = [0.0] * batches
    ttft_b: list[list[float]] = [[] for _ in range(batches)]
    ttft_all, kinds, bands = [], {}, {}
    total, ends = 0.0, 0.0
    prompt_in, prompt_unknown = 0, 0   # prompt tokens of the requests whose first token came in the window
    for r in records:
        ch = chunk_times(r)
        w = tokens_in(r, ch, begin, end)
        total += w
        if w and ended(r):
            ends += w / r["n_out"]
        if w:
            for k in range(batches):
                tok[k] += tokens_in(r, ch, edges[k], edges[k + 1])
        k_ = kinds.setdefault(r.get("kind") or "default", {"requests": 0, "ok": 0, "cut": 0, "failed": 0,
                                                            "output_tokens": 0.0, "ttft": [], "latency": []})
        k_["requests"] += 1
        k_["ok"] += bool(r.get("ok"))
        k_["cut"] += bool(r.get("cut"))
        k_["failed"] += (not r.get("ok")) and not r.get("cut")
        k_["output_tokens"] += w
        b_ = bands.setdefault(length_band(r), {"requests": 0, "ttft": []})
        b_["requests"] += 1
        if ch and begin <= ch[0] < end:
            if r.get("n_in") is None:
                prompt_unknown += 1
            else:
                prompt_in += r["n_in"]
        if r.get("ok") and ch and begin <= ch[0] < end:
            ttft_all.append(r["ttft"])
            k_["ttft"].append(r["ttft"])
            b_["ttft"].append(r["ttft"])
            ttft_b[min(batches - 1, int((ch[0] - begin) / width))].append(r["ttft"])
        if r.get("ok") and not r.get("disconnected") and begin <= r["t0"] + (r.get("latency") or 0) < end:
            k_["latency"].append(r["latency"])
    for k_ in kinds.values():
        ttft, lat = k_.pop("ttft"), k_.pop("latency")
        k_["output_tok_per_s"] = round(k_.pop("output_tokens") / window_s, 1)
        k_["ttft_s"] = _quantiles(ttft)
        k_["ttft_values"] = sorted(ttft)
        k_["latency_s"] = _quantiles(lat)
        k_["latency_values"] = sorted(lat)
    for b_ in bands.values():
        b_["ttft_s"] = _quantiles(b_.pop("ttft"))
    series = {"output_tok_per_s": [round(t / width, 3) for t in tok],
              "ttft_p50_s": [_r(_q(b, 0.5), 5) for b in ttft_b],
              "ttft_p90_s": [_r(_q(b, 0.9), 5) for b in ttft_b]}
    # input and total rates (report only): a prompt counts in the window its first token came in
    rates = {"input_tok_per_s": round(prompt_in / window_s, 1),
             "total_tok_per_s": round((prompt_in + total) / window_s, 1),
             "input_unknown_requests": prompt_unknown}
    # report only: the output rate less one token per reply that ended by itself, for a comparison with a
    # run of an engine that does not count that token (at most: a stop string adds none)
    rates["output_tok_per_s_less_stop_token"] = round((total - ends) / window_s, 1)
    return {"output_tok_per_s": round(total / window_s, 1), **rates, "ttft_p50_s": _r(_q(ttft_all, 0.5), 4),
            "ttft_p90_s": _r(_q(ttft_all, 0.9), 4), "batches": series, "by_kind": dict(sorted(kinds.items())),
            "by_prompt_len": {b: bands[b] for b in LENGTH_BANDS if b in bands},
            "requests": len(records), "cut": sum(bool(r.get("cut")) for r in records),
            "failed": [r for r in records if not r.get("ok") and not r.get("cut")]}


LENGTH_BANDS = ("le2048", "gt2048", "unknown")


def length_band(rec: dict) -> str:
    """Prompt-length band of a request, by the prompt_tokens its usage reported."""
    n = rec.get("n_in")
    return "unknown" if n is None else ("le2048" if n <= 2048 else "gt2048")


def _quantiles(vals: list[float]) -> dict:
    return {"n": len(vals), "p50": _r(_q(vals, 0.5)), "p90": _r(_q(vals, 0.9)), "p99": _r(_q(vals, 0.99))}


def kind_tail_p(ours: list[float], requests: int, ref_p90: float, tol: float) -> tuple[float | None, int]:
    """(one-sided p of H0 "this kind's p90 <= the reference's x (1 + tol)", count above it), for
    TTFT or end-to-end latency.

    Binomial: under H0 at most 10 % of the kind's values are above the threshold. A kind with
    requests but no value in the window is worse than any reference (p 0)."""
    from scipy import stats

    if not ours:
        return (0.0 if requests else None), 0
    above = sum(v > ref_p90 * (1 + tol) for v in ours)
    return float(stats.binom.sf(above - 1, len(ours), 0.10)), above


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def one_sided_p(x: list[float], y: list[float], alternative: str) -> float | None:
    """Welch t-test p of H1 "mean(x) < mean(y)" ("less") or "mean(x) > mean(y)" ("greater")."""
    from scipy import stats

    x = [v for v in x if v is not None and math.isfinite(v)]
    y = [v for v in y if v is not None and math.isfinite(v)]
    if len(x) < 2 or len(y) < 2:
        return None
    if statistics.pvariance(x) == 0 and statistics.pvariance(y) == 0:
        mx, my = statistics.mean(x), statistics.mean(y)
        worse = mx < my if alternative == "less" else mx > my
        return 0.0 if worse else 1.0
    return float(stats.ttest_ind(x, y, equal_var=False, alternative=alternative).pvalue)


def compare(ours: dict, ref: dict, tok_tol: float, ttft_tol: float) -> dict:
    """Per-metric ratio and one-sided p of one phase (ours / ref: summarise() batch series)."""
    out = {}
    x, y = ours["output_tok_per_s"], ref["output_tok_per_s"]
    out["output_tok_per_s"] = {"p": one_sided_p(x, [v * (1 - tok_tol) for v in y], "less")}
    for m in ("ttft_p50_s", "ttft_p90_s"):
        lx = [math.log(v) for v in ours[m] if v]
        ly = [math.log(v) + math.log(1 + ttft_tol) for v in ref[m] if v]
        p = one_sided_p(lx, ly, "greater")
        if p is None and not lx and ly:
            p = 0.0   # streams never reached a first token in the window: worse than any reference
        out[m] = {"p": p}
    return out


def _dig(d, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


@functools.lru_cache(maxsize=16)
def built_model(binary: str) -> str | None:
    """The model an engine binary was built for (`info --json`), or None (not such a binary)."""
    try:
        out = subprocess.run(["nice", "-n", "19", binary, "info", "--json"], capture_output=True, text=True,
                             timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        return json.loads(out.stdout).get("model")
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return None


def engine_binary_launch(argv: list[str]) -> bool:
    """A launch of the engine's own binary (`<binary> serve ...`), told by what the binary reports
    (`info --json` names a model), not by its file name."""
    return len(argv) > 1 and argv[1] == "serve" and built_model(argv[0]) is not None


def router_worker_urls(ctx) -> list[str] | None:
    """Base URLs of the workers behind an sglang-router front (its /workers list), each once; None
    when the list cannot be read. --dp-aware lists each worker once per DP rank as URL@RANK."""
    try:
        workers = ctx.client.get("/workers").json().get("workers") or []
        return list(dict.fromkeys(w["url"].rsplit("@", 1)[0].rstrip("/") if "@" in w["url"].split("//", 1)[-1]
                                  else w["url"].rstrip("/") for w in workers))
    except Exception:  # noqa: BLE001 - no worker list: no evidence from here
        return None


def _router_workers_prefix_cache(ctx) -> tuple[str, str] | None:
    """Behind sglang-router, /get_server_info is the router's own (router_manager, workers_count): the
    state is each worker's, read from the worker list (/workers) and every worker's /server_info. All
    workers must report it and agree; anything else is None (no evidence)."""
    urls = router_worker_urls(ctx)
    if urls is None:
        return None
    seen = []
    for url in urls:
        flag = None
        for path in ("/server_info", "/get_server_info"):
            try:
                d = ctx.client.get(url + path).json()
            except Exception:  # noqa: BLE001
                continue
            if isinstance(d, dict) and "disable_radix_cache" in d:
                flag = d["disable_radix_cache"]
                break
        if flag is None:
            return None
        seen.append(flag)
    if not seen or len(set(map(str, seen))) != 1:
        return None
    return ("off" if seen[0] is True else "on"), \
        f"router workers ({len(seen)}) server_info disable_radix_cache={seen[0]}"


def prefix_cache_state(ctx) -> tuple[str, str]:
    """("off" | "on", evidence) of the cross-request prefix cache of the engine under test. perf.mix
    compares engines with the prefix cache off on both sides, so a state
    that cannot be established is an InfraError, never a guess. In order:
      a InferGround binary testkit launched: `serve ... --print-config` of the exact launch arguments,
        checked against the profile's [perf.mix_cache_off] check table (keys differ per model);
      /get_server_info: SGLang's disable_radix_cache, or prefix_cache / enable_prefix_caching; behind
        sglang-router (its own info): every worker's, from /workers, all agreeing;
      the launch command: --no-enable-prefix-caching (vLLM);
      --set perf.mix_prefix_cache_evidence=TEXT: an engine with no way to report it, verified by hand."""
    srv = getattr(ctx, "server", None)
    argv = srv.argv() if srv is not None else []
    if engine_binary_launch(argv):
        if built_model(argv[0]) == "mock":
            return "off", "mock build (CPU rehearsal): no prefix cache, its hits are simulated"
        want = ctx.model.get("perf.mix_cache_off.check")
        if not want:
            raise InfraError("profile has no [perf.mix_cache_off] check table (how to tell the prefix cache is off)")
        try:
            out = subprocess.run(["nice", "-n", "19", *argv, "--print-config"], capture_output=True, text=True,
                                 timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            cfg = json.loads(out.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise InfraError(f"prefix cache check: --print-config failed: {exc}") from exc
        got = {k: _dig(cfg, k) for k in want}
        state = "off" if all(got[k] == v for k, v in want.items()) else "on"
        return state, f"print-config {json.dumps(got, sort_keys=True)}"
    try:
        info = ctx.client.get("/get_server_info").json()
    except Exception:  # noqa: BLE001 - engines without it fall through to the next source
        info = {}
    if isinstance(info, dict) and info.get("router_manager") is not None:
        found = _router_workers_prefix_cache(ctx)
        if found is not None:
            return found
    if isinstance(info, dict):
        if "disable_radix_cache" in info:
            return ("off" if info["disable_radix_cache"] is True else "on"), \
                f"get_server_info disable_radix_cache={info['disable_radix_cache']}"
        for key in ("prefix_cache", "enable_prefix_caching"):
            if key in info:
                return ("off" if info[key] is False else "on"), f"get_server_info {key}={info[key]}"
    if "--no-enable-prefix-caching" in argv:
        return "off", "launch command --no-enable-prefix-caching"
    if "--enable-prefix-caching" in argv:
        return "on", "launch command --enable-prefix-caching"
    manual = ctx.options.get("perf.mix_prefix_cache_evidence")
    if manual:
        return "off", f"verified by hand: {manual}"
    raise InfraError("cannot establish that the prefix cache is off (no print-config, server info or launch "
                     "flag reports it); pass --set perf.mix_prefix_cache_evidence=TEXT for an engine verified by hand")


def _references(ctx, phase: str, want: dict) -> tuple[list[tuple[str, dict]], str | None]:
    """([(engine, {metric: entry})] of every competitor with a matching baseline, why-not of the
    others (None when one matched)."""
    refs, reasons = [], []
    for eng in REFERENCE_ENGINES:
        entries = {m: ctx.baselines.find("perf.mix", f"{phase}.{m}", engine=eng) for m in METRICS}
        if not all(entries.values()):
            continue
        e = entries["output_tok_per_s"]
        diff = {k: (e.get(k), v) for k, v in want.items() if e.get(k) != v}
        if diff:
            reasons.append(f"{eng}: {diff}")
            continue
        refs.append((eng, entries))
    return refs, (None if refs else "; ".join(reasons) or "none recorded")


def known_gaps(ctx) -> dict[str, str]:
    """perf.mix_known_gaps: {"phase@engine" | "phase.metric@engine": reason}. On the command line
    (--set) a comma-separated list of keys, the reason "set on the command line"."""
    raw = _opt(ctx, "perf.mix_known_gaps", {})
    if isinstance(raw, str):
        raw = {k.strip(): "set on the command line" for k in raw.split(",") if k.strip()}
    if not isinstance(raw, dict):
        raise InfraError(f"perf.mix_known_gaps {raw!r}: a table of \"phase@engine\" = reason")
    for key in raw:
        what, _, eng = key.partition("@")
        phase, _, rest = what.partition(".")
        if eng not in REFERENCE_ENGINES or phase not in PHASES or "." in rest:
            raise InfraError(f"perf.mix_known_gaps key {key!r}: phase@engine or phase.metric@engine "
                             f"(phases {', '.join(PHASES)}; engines {', '.join(REFERENCE_ENGINES)})")
    return {k: str(v) for k, v in raw.items()}


def known_key(name: str, known: dict) -> str | None:
    """The known-gap key covering comparison `name` ("phase.metric@engine" or
    "phase.kind.metric@engine"), or None."""
    what, _, eng = name.partition("@")
    phase, _, rest = what.partition(".")
    for key in (f"{phase}.{rest}@{eng}", f"{phase}.{rest.split('.')[0]}@{eng}", f"{phase}@{eng}"):
        if key in known:
            return key
    return None


def _cache_off_restart(ctx) -> tuple[list[str], list[str]] | None:
    """(extra args, option names to drop) that restart a server testkit launched with the prefix cache
    off: the CPU fake --no-prefix-cache; a InferGround binary its --config merged with the profile's
    [perf.mix_cache_off] config. None for an engine testkit cannot reconfigure."""
    srv = getattr(ctx, "server", None)
    if srv is None:
        return None
    argv = srv.argv()
    if "testkit.fake_server" in argv:
        return ["--no-prefix-cache"], []
    if engine_binary_launch(argv):
        from testkit.launch import merged_serve_config, split_config_arg

        off = ctx.model.get("perf.mix_cache_off.config")
        if not off:
            return None
        _, existing = split_config_arg(argv)
        path = Path(srv.log_dir) / "serve-config-perf-mix.toml"
        return merged_serve_config(off, ["--config", existing] if existing else [], path), ["--config"]
    return None


@case("perf.mix", order=5)
def mix(ctx):
    """Mixed-load phases (greedy, t07, schema10, disconnect5, soak_mix): output rate and TTFT p50 / p90
    not significantly worse than the same-machine competitor baseline. Runs with the prefix cache off:
    a server testkit launched with it on (perf.mix sharing a run with suites that need the cache) is
    restarted with it off for this case and restored after it. --set perf.mix_prefix_cache=on runs the
    other arm of a cache on / off A/B of one engine: the server as launched, the cache required on,
    no competitor comparison (the baselines are cache-off); the caller compares the two arms."""
    want = str(ctx.options.get("perf.mix_prefix_cache", "off")).lower()
    if want not in ("on", "off"):
        raise InfraError(f"perf.mix_prefix_cache {want!r}: on or off")
    pc, pc_how = prefix_cache_state(ctx)
    if want == "on":
        return _mix(ctx, pc, pc_how, want="on")
    restart = _cache_off_restart(ctx) if pc == "on" else None
    if restart is None:
        return _mix(ctx, pc, pc_how)
    default_args, default_drop = list(ctx.server.extra_args), list(ctx.server.drop_args)
    ctx.restart(default_args + restart[0], default_drop + restart[1])
    try:
        pc, pc_how = prefix_cache_state(ctx)
        ctx.rec.metric("prefix_cache_restart", True)
        return _mix(ctx, pc, pc_how)
    finally:
        ctx.restart(default_args, default_drop)


def _mix(ctx, pc: str, pc_how: str, want: str = "off"):
    from testkit.suites.perf import hw_snapshot

    phases = _opt(ctx, "perf.mix_phases", list(PHASES))
    phases = phases.split(",") if isinstance(phases, str) else list(phases)
    bad = [p for p in phases if p not in PHASES]
    if bad:
        raise InfraError(f"unknown perf.mix phases {bad} (known: {', '.join(PHASES)})")
    warm = float(_opt(ctx, "perf.mix_warmup_s", 2.0 if ctx.quick else 45.0))
    window = float(_opt(ctx, "perf.mix_window_s", 8.0 if ctx.quick else 180.0))
    drain = float(_opt(ctx, "perf.mix_drain_s", 5.0 if ctx.quick else 60.0))
    nb = int(_opt(ctx, "perf.mix_batches", 8 if ctx.quick else 12))
    # --quick shrinks the default concurrencies only; a configured one is used as it is
    conc = int(_opt(ctx, "perf.mix_concurrency", ctx.n(256, 8)))
    soak_conc = int(_opt(ctx, "perf.mix_soak_concurrency", ctx.n(256, 12)))
    tok_tol = float(_opt(ctx, "perf.mix_tok_s_tolerance", 0.0))
    ttft_tol = float(_opt(ctx, "perf.mix_ttft_tolerance", 0.0))
    ctx.rec.metric("method", METHOD)
    ctx.rec.metric("prefix_cache", {"state": pc, "evidence": pc_how, "arm": want})
    if pc != want:
        raise InfraError(f"prefix cache is {pc} ({pc_how}): " + (
            "perf.mix runs with it off on both sides (decided 2026-11-24)" if want == "off"
            else "--set perf.mix_prefix_cache=on needs a server with the prefix cache on"))
    ctx.rec.metric("setup", {"warmup_s": warm, "window_s": window, "drain_s": drain, "batches": nb,
                             "tok_s_tolerance": tok_tol, "ttft_tolerance": ttft_tol})
    results, tests, missing = {}, {}, {}
    kind_tests, kind_missing = {}, []
    for phase in phases:
        c = soak_conc if phase == "soak_mix" else conc
        hw_before = hw_snapshot()
        res = loadgen.run(loadgen.LoadSpec(ctx.client.base_url, phase_items(ctx, phase), concurrency=c,
                                           procs=int(ctx.hw.get("load.client_procs", 8)),
                                           out_dir=str(ctx.art_dir / f"mix.{phase}"), api_key=ctx.client.api_key,
                                           deadline_s=warm + window, drain_s=drain, timeout=1800, sync_start=True))
        # the window starts warm seconds after the release (sync_start: the workers start together)
        begin = res["released"] + warm
        s = summarise(res["records"], begin, window, nb)
        failed = s.pop("failed")
        s.update(concurrency=c, hw_before=hw_before, hw_after=hw_snapshot(),
                 first_errors=[{"kind": r.get("kind"), "status": r.get("status"), "err": r.get("err")}
                               for r in failed[:5]], failed=len(failed))
        ctx.artifact(f"mix.{phase}.requests.jsonl",
                     [{k: r.get(k) for k in ("i", "kind", "status", "ok", "cut", "t0", "ttft", "latency", "n_in",
                                             "n_out", "n_out_source", "finish", "disconnected")} for r in res["records"]])
        for f in Path(ctx.art_dir / f"mix.{phase}").glob("loadgen.*.jsonl"):
            f.unlink()   # per-chunk gaps of every request: summarised above
        results[phase] = s
        check(not res["worker_exitcodes_bad"], f"{phase}: load workers crashed: {res['worker_exitcodes_bad']}")
        check(not failed, f"{phase}: {len(failed)} requests failed, first {s['first_errors'][:2]}")
        missing_out = sum(1 for r in res["records"] if r.get("ok") and r.get("n_out") is None)
        check(not missing_out, f"{phase}: {missing_out} successful requests with no output count")
        # prefix_cache: recorded with every entry, and a reference must match it like the rest
        extra = {"method": METHOD, "concurrency": c, "window_s": window, "batch_count": nb, "prefix_cache": pc}
        for m in METRICS:
            series = [v for v in s["batches"][m] if v is not None]
            sd = statistics.stdev(series) / math.sqrt(len(series)) if len(series) > 1 else None
            ctx.emit_baseline(f"{phase}.{m}", s[m], stderr=sd, n=len(series),
                              extra={**extra, "batches": s["batches"][m], "prefix_cache_evidence": pc_how})
        kind_vals = {}
        for k, v in s["by_kind"].items():
            ttft, lat = v.pop("ttft_values"), v.pop("latency_values")
            # streamed kinds by their TTFT, the others by end-to-end latency
            m, vals = ("ttft", ttft) if ttft else ("latency", lat)
            kind_vals[k] = (m, vals)
            if vals:
                ctx.emit_baseline(f"{phase}.kind.{k}.{m}_p90_s", v[f"{m}_s"]["p90"], n=len(vals),
                                  extra={**extra, f"{m}_s": v[f"{m}_s"], "prefix_cache_evidence": pc_how})
        if ctx.mode not in ("baseline", "prewarm") and want == "off":
            refs, why = _references(ctx, phase, extra)
            if not refs:
                missing[phase] = why
            for eng, ref in refs:
                t = compare(s["batches"], {m: ref[m]["batches"] for m in METRICS}, tok_tol, ttft_tol)
                for m in METRICS:
                    t[m]["ratio"] = _r(s[m] / ref[m]["mean"], 4) if s[m] is not None and ref[m]["mean"] else None
                    t[m]["reference"] = ref[m]["mean"]
                t["engine"] = eng
                tests.setdefault(phase, {})[eng] = t
                for k, v in s["by_kind"].items():
                    m, vals = kind_vals[k]
                    e = ctx.baselines.find("perf.mix", f"{phase}.kind.{k}.{m}_p90_s", engine=eng)
                    if e is None or any(e.get(x) != y for x, y in extra.items()):
                        if vals:   # ours has data for the kind, this reference none
                            kind_missing.append(f"{phase}.{k}.{m}@{eng}")
                        continue
                    p, above = kind_tail_p(vals, v["requests"], e["mean"], ttft_tol)
                    kind_tests[f"{phase}.{k}.{m}@{eng}"] = {"p": p, "n": len(vals), "above": above,
                                                            "p90": v[f"{m}_s"]["p90"], "reference_p90": e["mean"],
                                                            "engine": eng}
        ctx.rec.metric("phases", results)
        ctx.check_budget()
    if ctx.mode in ("baseline", "prewarm"):
        return
    if want == "on":
        ctx.rec.note("perf.mix_prefix_cache=on: measured only (competitor baselines are cache-off); "
                     "compare with this engine's cache-off arm")
        return
    known = known_gaps(ctx)
    ctx.rec.metric("vs_reference_all", tests)
    # per phase, the least favourable competitor (smallest p), the same fields as with one reference
    ctx.rec.metric("vs_reference", {ph: min(per.values(), key=lambda t: min(
        (t[m]["p"] for m in METRICS if t[m]["p"] is not None), default=1.0)) for ph, per in tests.items()})
    if missing:
        raise InfraError(f"no competitor perf.mix baseline for {missing} (method {METHOD}, same concurrency, "
                         "window and batch count): record one with `testkit baseline`")
    ps = [(t[m]["p"], f"{ph}.{m}@{eng}") for ph, per in tests.items() for eng, t in per.items() for m in METRICS]
    none = [name for p, name in ps if p is None]
    check(not none, f"too few batches with requests to compare: {none}")
    n_cmp = len(ps)
    alpha = ctx.model.get("gates.mix_pvalue_min")
    alpha = GENERIC_GATES["mix_pvalue_min"][1] if alpha is None else alpha
    behind, gap_report = [], {}
    for ph, per in tests.items():
        for eng, t in per.items():
            for m in METRICS:
                r = t[m]["ratio"]
                lag = None if r is None else (1 - r) if m == "output_tok_per_s" else (r - 1)   # rate below, or TTFT above
                if lag is not None:
                    t[m]["mean_behind_pct"] = round(100 * lag, 2) if lag > 0 else 0.0
                pb = min(1.0, t[m]["p"] * n_cmp)
                key = known_key(f"{ph}.{m}@{eng}", known)
                if key:
                    gap_report[f"{ph}.{m}@{eng}"] = {"known_gap": key, "reason": known[key], "p_bonferroni": pb,
                                                     "significant": pb < alpha, "mean_behind_pct": t[m].get("mean_behind_pct")}
                elif lag is not None and lag > 0 and pb >= alpha:
                    behind.append(f"{ph}.{m}@{eng}: mean behind by {100 * lag:.1f} %, not significant "
                                  f"(p_bonferroni {pb:.3g})")
    gated = [(p, name) for p, name in ps if not known_key(name, known)]
    p_min, worst = min(gated) if gated else (1.0, None)
    p_bonf = min(1.0, p_min * n_cmp)
    ctx.rec.metric("comparisons", n_cmp)
    ctx.rec.metric("behind_not_significant", behind)
    ctx.rec.metric("worst", worst)
    ctx.rec.baseline_ref = ",".join(sorted({eng for per in tests.values() for eng in per}))
    ctx.rec.gate("mix_pvalue_min", p_bonf, metric="p_bonferroni")
    ctx.rec.metric("vs_reference_kind_p90", kind_tests)
    ctx.rec.metric("kind_not_gated", kind_missing)
    kp = [(t["p"], name) for name, t in kind_tests.items() if t["p"] is not None]
    k_alpha = ctx.model.get("gates.mix_kind_pvalue_min")
    k_alpha = GENERIC_GATES["mix_kind_pvalue_min"][1] if k_alpha is None else k_alpha
    for p, name in kp:
        key = known_key(name, known)
        if key:
            pb = min(1.0, p * len(kp))
            gap_report[name] = {"known_gap": key, "reason": known[key], "p_bonferroni": pb,
                                "significant": pb < k_alpha}
    if known:
        ctx.rec.metric("known_gap", gap_report)
        used = {v["known_gap"] for v in gap_report.values()}
        for key in sorted(set(known) - used):
            ctx.rec.note(f"known gap {key} names no comparison made in this run")
        for key in sorted(used):
            if not any(v["significant"] for v in gap_report.values() if v["known_gap"] == key):
                ctx.rec.note(f"known gap {key} did not reproduce (not significant): consider removing it "
                             "from perf.mix_known_gaps")
    kgated = [(p, name) for p, name in kp if not known_key(name, known)]
    if kgated:
        kp_min, kworst = min(kgated)
        ctx.rec.metric("kind_worst", kworst)
        ctx.rec.gate("mix_kind_pvalue_min", min(1.0, kp_min * len(kp)), metric="p_bonferroni_kind")
