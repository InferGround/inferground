"""Command line: run / baseline / compare / data / weights-id ."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shlex
import signal
import sys
from pathlib import Path

from testkit import core, profiles
from testkit.baselines import Baselines, weights_group, write_entries
from testkit.client import DIALECTS, Client

SUITE_ORDER = list(core.ROUND_SUITES["language"])


def _suites(spec: str) -> list[str]:
    if spec == "full":
        return SUITE_ORDER
    out = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in out if s not in core.SUITES]
    if bad:
        raise SystemExit(f"unknown suite(s): {bad}; choose from {list(core.SUITES)} or full")
    return out


def _add_target_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model", required=True, help="model profile id or path")
    ap.add_argument("--hw", required=True, help="hardware profile id or path")
    ap.add_argument("--suite", required=True, help="suite name, comma list, or 'full'")
    tgt = ap.add_mutually_exclusive_group(required=True)
    tgt.add_argument("--launch", help="server binary to launch with `serve`, or 'fake' for the CPU fake")
    tgt.add_argument("--launch-cmd", help="full launch command; '{port}' is substituted (reference engines)")
    tgt.add_argument("--base-url", help="test an already running server; lifecycle is not managed")
    ap.add_argument("--model-path", help="weights directory for --launch")
    ap.add_argument("--serve-args", default="", help="extra arguments appended to `serve`")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--ready-timeout", type=float, default=3600.0)
    ap.add_argument("--ready-fail-pattern", default=None,
                    help="regex over the server log that aborts start-up at once (lingering dead engines)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--only", action="append", default=[], help="run only these case ids (prefix match)")
    ap.add_argument("--quick", action="store_true", help="small sample sizes (self-test only; never a verdict of record)")
    ap.add_argument("--dialect", choices=DIALECTS, default="inferground")
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--guard-gpu", choices=("auto", "none"), default=None,
                    help="'none' declares a GPU-less target (defaults to none for --launch fake)")
    ap.add_argument("--fake-fault", action="append", default=[], help="fault to inject into --launch fake")
    ap.add_argument("--timeout", type=float, default=900.0, help="per-request timeout seconds")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="case options, e.g. stability.soak_hours=0.5")
    ap.add_argument("--data-dir", default=None, help="eval data cache (default $TESTKIT_DATA or testkit/data/cache)")
    ap.add_argument("--prewarm", action="store_true",
                    help="JIT prewarm run: cases that compare against a baseline do not judge (records nothing)")
    ap.add_argument("--warmup-sweep", type=int, default=0, metavar="MAX_LEN",
                    help="before the suites, sweep prompt lengths up to MAX_LEN and decode concurrency "
                         "(reference JIT prewarm: every kernel shape bucket gets exercised once)")
    ap.add_argument("--grammar-sweep", action="store_true",
                    help="before the suites, structured-output bursts at concurrency 1..256 (reference JIT "
                         "prewarm: grammar mask kernels specialise on the batch row count)")


def _parse_sets(items) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def run_weights(args, model) -> str | None:
    """The id of the weights a run serves: --weights-sha256 when given (reference engines), else the
    weights-id of --model-path when a real engine build is launched on it, else None (taken as the
    profile's weights; a mock build's or the fake's directory is only a stand-in)."""
    w = getattr(args, "weights_sha256", None)
    if w:
        return w
    mp, launch = getattr(args, "model_path", None), getattr(args, "launch", None)
    if not mp or not launch or launch == "fake" or not (Path(mp) / "config.json").is_file():
        return None
    from testkit.suites.perf_mix import built_model

    if built_model(launch) in (None, "mock"):
        return None
    from testkit.data import weights_id

    return weights_id(Path(mp))


def _execute(args, mode: str) -> tuple[int, list[dict], dict]:
    from testkit import data as datamod
    from testkit.launch import build_launcher
    from testkit.runner import Ctx, binary_info, git_sha, new_job_id, nvidia_env, run_suite, serve_config

    model = profiles.load_model(args.model)
    hw = profiles.load_hw(args.hw)
    out = Path(args.out).resolve()   # the load harness runs in the artifact directory: no relative paths
    out.mkdir(parents=True, exist_ok=True)
    suites = _suites(args.suite)
    if args.only:
        # Every --only pattern must select a case of the suites run, before an engine is started.
        from testkit.runner import load_suites

        load_suites(suites)
        ids = [c.id for s in suites for c in core.cases_for(s)]
        dead = [p for p in args.only if not any(core.only_match(i, [p]) for i in ids)]
        if dead:
            raise SystemExit(f"testkit: --only {' '.join(repr(p) for p in dead)} matches no case of "
                             f"suite(s) {','.join(suites)} (a case id or a prefix of whole id parts)")
    job_id = args.job_id or new_job_id()
    # perf.mix compares engines with the prefix cache off on both sides: a
    # InferGround binary testkit launches gets the profile's [perf.mix_cache_off] config, the CPU fake
    # --no-prefix-cache; the case itself checks the state before it measures.
    serve_cfg = model.get("serve.config")
    # Only for a perf-only run: suites that share the server and need the cache (cache, api, correctness)
    # keep it, and perf.mix restarts the server with it off for itself.
    mix_selected = suites == ["perf"] and (not args.only or any(core.only_match("perf.mix", [p]) for p in args.only))
    # perf.agent runs with the prefix cache on ([cache.on], both sides): a perf run of it alone
    # (--only perf.agent) is launched like the suites that need the cache; with the other perf cases
    # (the default launch) it skips.
    agent_only = suites == ["perf"] and bool(args.only) and all(p in ("perf.agent", "perf.agent.") for p in args.only)
    robust_launch, robust_how = robust_launch_of(model, suites, args)
    if agent_only:
        mix_selected = False
    # --set perf.mix_prefix_cache=on: the cache-on arm of an A/B, the server launched as it is
    if str(_parse_sets(args.set).get("perf.mix_prefix_cache", "off")).lower() == "on":
        mix_selected = False
    if suites == ["perf"] and args.launch == "fake":
        # The fake admits max_running + max_queued (64) requests by default, which the overload cases
        # rely on; the perf cases run at the profile's concurrency (C256), so a perf-only run queues that many.
        conc = max(int(model.get("perf.official_concurrency") or 0), int(model.get("perf.mix_soak_concurrency") or 0))
        if conc > 64:
            args.fake_args = list(getattr(args, "fake_args", None) or []) + ["--max-queued", str(conc)]
    if (agent_only or robust_launch == "agent") and args.launch == "fake":
        # agent prompts run to the model's served context (the fake's own default is far shorter)
        args.fake_args = list(getattr(args, "fake_args", None) or []) + [
            "--max-model-len", str(int(model.get("model.max_model_len") or 1048576))]
    if mix_selected and args.launch == "fake":
        args.fake_args = list(getattr(args, "fake_args", None) or []) + ["--no-prefix-cache"]
    elif mix_selected and args.launch:
        from testkit.launch import deep_merge
        from testkit.suites.perf_mix import built_model

        # the mock build has no prefix cache, nor its switches: nothing to pass (perf.mix records it as off)
        if built_model(args.launch) != "mock":
            off = model.get("perf.mix_cache_off.config")
            if not off:
                raise SystemExit(f"testkit: profile {model.id} has no [perf.mix_cache_off] config "
                                 "(how to start the server with the prefix cache off for perf.mix)")
            serve_cfg = deep_merge(dict(serve_cfg or {}), off)
    # The device prefix cache is off by default unless the profile says [cache] default_on = true (the host
    # and disk tiers are off by default on every model). A InferGround
    # binary testkit launches gets the profile's [cache.on] config for every run but a perf-only one and
    # a stability one: perf.official measures the default launch, perf.mix the cache off (above); the
    # cache-on arm of perf.mix (--set perf.mix_prefix_cache=on) gets it too. stability (soak and the rest)
    # runs on the default launch, the release configuration; --set stability.cache=on runs it on
    # [cache.on] (a cache-on soak). perf or a default stability with suites that need the cache in one run
    # would measure on the wrong launch, so it is refused.
    sets = _parse_sets(args.set)
    mix_on_arm = str(sets.get("perf.mix_prefix_cache", "off")).lower() == "on"
    stab_cache = str(sets.get("stability.cache", "default")).lower()
    if stab_cache not in ("default", "on"):
        raise SystemExit(f"testkit: stability.cache {stab_cache!r}: default (the release launch) or on")
    default_suites = {"perf"} | ({"stability"} if stab_cache == "default" else set()) \
        | ({"robust"} if robust_how is not None and (robust_launch == "default" or not robust_how["cache_on"]) else set())
    plain = {"smoke", "video"}   # run on either launch
    cache_on = None
    wants_on = bool(set(suites) - default_suites - plain) or mix_on_arm or agent_only or (
        stab_cache == "on" and "stability" in suites)
    if args.launch and args.launch != "fake" and wants_on:
        from testkit.launch import deep_merge
        from testkit.suites.perf_mix import built_model

        if built_model(args.launch) != "mock":   # the mock build has no prefix cache, nor its switches
            if "perf" in suites and suites != ["perf"]:
                raise SystemExit("testkit: run perf on its own: the other suites launch the server with the prefix "
                                 "cache on ([cache.on]), perf.official measures the default launch")
            if "robust" in suites and suites != ["robust"]:
                raise SystemExit("testkit: run robust on its own: it runs on its own launch (robust.launch)")
            if "stability" in suites and stab_cache == "default":
                raise SystemExit("testkit: run stability on its own: it runs on the default launch, the "
                                 "other suites on [cache.on]; --set stability.cache=on runs it with the cache on")
            cache_on = model.get("cache.on.config")
            if not cache_on:
                raise SystemExit(f"testkit: profile {model.id} has no [cache.on] config (how to start the server "
                                 "with the prefix cache on)")
            serve_cfg = deep_merge(dict(serve_cfg or {}), cache_on)
            if robust_how is not None and robust_how["config"]:
                serve_cfg = deep_merge(serve_cfg, robust_how["config"])
                cache_on = deep_merge(dict(cache_on), robust_how["config"])
            if agent_only:
                agent_cfg = agent_launch_config(model, sets)
                if agent_cfg:
                    serve_cfg = deep_merge(serve_cfg, agent_cfg)
                    cache_on = deep_merge(dict(cache_on), agent_cfg)   # recorded as the launch's cache config
    if robust_how is not None and not robust_how["cache_on"] and robust_how["config"] and args.launch \
            and args.launch != "fake":
        from testkit.launch import deep_merge
        from testkit.suites.perf_mix import built_model

        if built_model(args.launch) != "mock":
            serve_cfg = deep_merge(dict(serve_cfg or {}), robust_how["config"])
    server = build_launcher(args, model.get("model.served_name"), out, serve_config=serve_cfg)
    if server and robust_how is not None and robust_how["env"]:
        server.env.update(robust_how["env"])
    if server and agent_only:
        # perf.agent: the profile's [perf.agent_launch] env (e.g. a step log the case reads) on every launch
        server.env.update({str(k): str(v) for k, v in (model.get("perf.agent_launch.env") or {}).items()})
    guard_gpu = args.guard_gpu or ("none" if args.launch == "fake" else "auto")
    weights = run_weights(args, model)
    env_info = {"git_sha": git_sha(), "launch": "managed" if server else "external",
                "weights_sha256": weights or model.get("model.weights_sha256") or None, **nvidia_env()}
    if args.launch and args.launch != "fake":
        env_info.update(binary_info(args.launch))
        from testkit.launch import launched_serve_args

        # the configuration of the start itself: the merged --config file when the run merges one
        launched = args.serve_args if getattr(args, "launch_cmd", None) else launched_serve_args(server, args.serve_args)
        env_info["serve_config"] = serve_config(args.launch, args.model_path, launched)
        env_info["prefix_cache_launch"] = {"cache.on": cache_on} if cache_on else "default"
    if robust_how is not None:
        env_info["robust_launch"] = {"name": robust_launch, **robust_how}
    else:
        env_info.update({"binary_sha256": None, "binary_info": None})
    if server:
        env_info["run_id"] = server.run_id
        print(f"testkit: launching {' '.join(server.argv())} (TESTKIT_RUN_ID={server.run_id})", flush=True)
        try:
            server.start()
        except (RuntimeError, TimeoutError) as exc:
            server.release_reaper()
            _startup_failure(out, suites, job_id, env_info, server, exc, model, hw)
            return 1, [], {"entries": {}, "artifacts": {}}
        base_url = server.base_url
    else:
        base_url = args.base_url
    if getattr(args, "warmup_sweep", 0):
        warmup_sweep(base_url, args.warmup_sweep, model.get("model.served_name"), args.api_key, out,
                     ranks=int(hw.get("hw.gpus", 1) or 1))
    if getattr(args, "grammar_sweep", False):
        grammar_sweep(base_url, model, args.api_key, out)
    client = Client(base_url, api_key=args.api_key, timeout=args.timeout, dialect=args.dialect,
                    served_name=model.get("model.served_name"))
    store = datamod.DataStore(args.data_dir)
    results = []
    collected: dict = {"entries": {}, "artifacts": {}}
    rc = 0
    crashed = False
    try:
        for suite in suites:
            sdir = out / suite if len(suites) > 1 else out
            print(f"testkit: suite {suite} -> {sdir}", flush=True)
            if server and (not server.alive() or crashed):
                # A crashed server (or one whose engine died behind a live front end) is replaced;
                # nothing of the previous generation may survive the restart.
                if server.alive():
                    server.stop(timeout=60)
                server.cleanup()
                server.start()
                client = Client(server.base_url, api_key=args.api_key, timeout=args.timeout,
                                dialect=args.dialect, served_name=model.get("model.served_name"))
            ctx = Ctx(model=model, hw=hw, client=client, server=server, out_dir=sdir,
                      baselines=Baselines(model.id, hw.id, weights=weights_group(model, weights)), mode="prewarm" if getattr(args, "prewarm", False) else mode,
                      quick=args.quick, dialect=args.dialect,
                      options=_parse_sets(args.set), data=store)
            ctx.shared["agent_only"] = agent_only
            if robust_how is not None:
                ctx.shared["robust_launch"] = robust_launch
                ctx.shared["robust_cache_on"] = robust_how["cache_on"] if args.launch != "fake" else \
                    "--no-prefix-cache" not in (getattr(args, "fake_args", None) or [])
            res = run_suite(suite, ctx, job_id=job_id, env_info=env_info, only=args.only or None,
                            guard_gpu=guard_gpu)
            client = ctx.client
            crashed = ctx.server_crash is not None   # a crash the suite did not recover from
            results.append(res)
            collected["entries"][suite] = ctx.baseline_out
            collected["artifacts"][suite] = ctx.baseline_artifacts
            print(f"testkit: suite {suite} verdict {res['verdict']} counts {res['counts']} guard {res['guard']['guard']}",
                  flush=True)
            if res["verdict"] != core.PASS:
                rc = 1
    finally:
        leftovers: list = []
        first_seen: list = []
        if server and server.alive():
            server.stop()
        if server:
            # Engines fork out of the session (vLLM EngineCore); clean up by run marker, then
            # confirm read-only with nvidia-smi that this run holds no GPU.
            leftovers = server.kill_group()
            seen = {x["pid"] for x in leftovers}
            leftovers += [g for g in server.gpu_leftovers() if g["pid"] not in seen]
            first_seen = leftovers
            if first_seen:
                # logged before the second look, so a real leak is never hidden by it
                print("testkit: LEFTOVER_FIRST_SEEN " + " ".join(str(x["pid"]) for x in first_seen), flush=True)
                leftovers = server.recheck_leftovers(first_seen)
            server.release_reaper()
        client.close()
    if server:
        _record_leftovers(out, results, suites, leftovers, server.run_id, first_seen)
        if leftovers:
            rc = 1
    if len(results) > 1:
        summary = {"job_id": job_id, "verdict": _overall([r["verdict"] for r in results]),
                   "suites": {r["suite"]: r["verdict"] for r in results}}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return rc, results, collected


def grammar_sweep(base_url: str, model, api_key, out: Path) -> dict:
    """Bursts of json_object chat requests at concurrency 1..256. A grammar mask kernel is
    specialised on its integer arguments (== 1, divisible by 16, other), and the row count of a
    batch that carries a grammar changes as each burst drains, so every class is reached."""
    import time as _time

    from testkit.bench import loadgen

    served = model.get("model.served_name")
    kw = dict(model.get("api.chat_template_kwargs") or {})
    body = {"model": served, "messages": [{"role": "user", "content": "Return a JSON object with keys a and b."}],
            "response_format": {"type": "json_object"}, "max_tokens": 256, "temperature": 0}
    if kw:
        body["chat_template_kwargs"] = kw
    t0 = _time.monotonic()
    ok = {}
    for k in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        res = loadgen.run(loadgen.LoadSpec(base_url, [{"path": "/v1/chat/completions", "body": body}], concurrency=k,
                                           procs=min(8, k), out_dir=str(out / "grammar-sweep" / f"c{k}"),
                                           api_key=api_key, total=k, timeout=1800))
        ok[k] = sum(1 for r in res["records"] if r["ok"])
    summary = {"concurrency_ok": ok, "seconds": round(_time.monotonic() - t0, 1)}
    (out / "grammar-sweep.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"testkit: grammar sweep up to C256, ok {sum(ok.values())}/{sum(ok)}, {summary['seconds']} s", flush=True)
    return summary


def warmup_sweep(base_url: str, max_len: int, served: str, api_key, out: Path, ranks: int = 1) -> dict:
    """Prefill lengths on a geometric grid (x1.25) up to max_len, then decode at concurrency
    1..256, so every M-dimension bucket of the GEMM heuristics is exercised once. Then every
    per-rank batch size: bursts of ranks x k requests (k = 1..per-rank capacity) and one drain
    in which each rank's batch shrinks one request at a time (kernels specialised on the
    CUDA-graph batch size compile one variant per size; reference job B2a missed bs 16 and 18)."""
    import time as _time

    from testkit.bench import loadgen

    c = Client(base_url, api_key=api_key, timeout=3600, served_name=served)
    lengths, n = [], 1.0
    while int(n) < max_len - 64:
        if int(n) not in lengths:
            lengths.append(int(n))
        n *= 1.25
    lengths.append(max_len - 64)
    try:
        ids = c.tokenize("The quick brown fox jumps over the lazy dog while the band plays on. ") or [1000]
    except Exception:  # noqa: BLE001 - servers without /tokenize: plain ids from the low vocabulary
        ids = list(range(1000, 1097))
    t0 = _time.monotonic()
    failures = []
    for L in lengths:
        r = c.post("/v1/completions", {"model": served, "prompt": [ids[i % len(ids)] for i in range(L)],
                                       "max_tokens": 4, "temperature": 0})
        if r.status_code != 200:
            failures.append({"len": L, "status": r.status_code, "body": r.text[:200]})
    c.close()
    conc = {}
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        body = {"model": served, "prompt": [ids[i % len(ids)] for i in range(128)], "max_tokens": 32,
                "temperature": 0, "ignore_eos": True}
        res = loadgen.run(loadgen.LoadSpec(base_url, [{"path": "/v1/completions", "body": body}], concurrency=k,
                                           procs=min(8, k), out_dir=str(out / "warmup" / f"c{k}"),
                                           api_key=api_key, total=k, timeout=1800))
        conc[k] = sum(1 for r in res["records"] if r["ok"])
    per_rank = 32
    try:  # SGLang-style server info: running capacity over data-parallel ranks
        info = Client(base_url, api_key=api_key, timeout=60, served_name=served).get("/get_server_info").json()
        ranks = int(info.get("dp_size") or ranks)
        per_rank = max(1, int(info.get("max_running_requests") or per_rank * ranks) // ranks)
    except Exception:  # noqa: BLE001 - servers without it: the profile's GPU count, 32 per rank
        pass
    prompt = [ids[i % len(ids)] for i in range(128)]
    bursts = {}
    for k in range(1, per_rank + 1):
        body = {"model": served, "prompt": prompt, "max_tokens": 8, "temperature": 0, "ignore_eos": True}
        res = loadgen.run(loadgen.LoadSpec(base_url, [{"path": "/v1/completions", "body": body}],
                                           concurrency=ranks * k, procs=min(8, ranks * k),
                                           out_dir=str(out / "warmup" / f"rank-bs{k}"), api_key=api_key,
                                           total=ranks * k, timeout=1800))
        bursts[k] = sum(1 for r in res["records"] if r["ok"])
    # Drain: request i gets 8 + 4 * (i // ranks) tokens, so with requests spread over the ranks
    # each rank holds per_rank requests of distinct lengths that finish one by one.
    items = [{"path": "/v1/completions", "body": {"model": served, "prompt": prompt, "max_tokens": 8 + 4 * (i // ranks),
                                                   "temperature": 0, "ignore_eos": True}}
             for i in range(ranks * per_rank)]
    res = loadgen.run(loadgen.LoadSpec(base_url, items, concurrency=ranks * per_rank, procs=8,
                                       out_dir=str(out / "warmup" / "drain"), api_key=api_key,
                                       total=len(items), timeout=1800))
    drain_ok = sum(1 for r in res["records"] if r["ok"])
    summary = {"prefill_lengths": lengths, "prefill_failures": failures, "decode_concurrency_ok": conc,
               "ranks": ranks, "per_rank": per_rank, "per_rank_bursts_ok": bursts,
               "drain_ok": f"{drain_ok}/{len(items)}", "seconds": round(_time.monotonic() - t0, 1)}
    (out / "warmup.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"testkit: warmup sweep {len(lengths)} prefill lengths up to {max_len}, decode up to C256, "
          f"{len(failures)} failures, {summary['seconds']} s", flush=True)
    return summary


def _record_leftovers(out, results, suites, leftovers, run_id, first_seen=None) -> None:
    """Write leftover_processes into every suite result; any leftover makes the suite ERROR.
    first_seen: what the first look after clean-up found (kept even when the second look found none)."""
    for res in results:
        res["leftover_processes"] = leftovers
        if first_seen:
            res["leftover_first_seen"] = first_seen
        res.setdefault("env", {})["run_id"] = run_id
        if leftovers:
            res["verdict"] = core.ERROR
            res["verdict_reason"] = f"{len(leftovers)} process(es) of this run survived clean-up"
        sdir = out / res["suite"] if len(suites) > 1 else out
        (sdir / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    if leftovers:
        print("testkit: LEFTOVER_PROCESSES " + " ".join(str(x["pid"]) for x in leftovers), flush=True)


def _startup_failure(out, suites, job_id, env_info, server, exc, model, hw) -> None:
    """The server never became ready: every requested suite gets an ERROR result.json carrying
    the reason and the log excerpt around the failure signature."""
    excerpt = server.failure_excerpt()
    leftovers = server.kill_group()
    seen = {x["pid"] for x in leftovers}
    leftovers += [g for g in server.gpu_leftovers() if g["pid"] not in seen]
    if leftovers:
        print("testkit: LEFTOVER_PROCESSES " + " ".join(str(x["pid"]) for x in leftovers), flush=True)
    for suite in suites:
        sdir = out / suite if len(suites) > 1 else out
        sdir.mkdir(parents=True, exist_ok=True)
        res = {"job_id": job_id, "suite": suite, "verdict": core.ERROR,
               "verdict_reason": f"server start-up failed: {exc}",
               "config": {"model": model.id, "hw": hw.id}, "env": env_info,
               "guard": {"guard": "HOST_BOUND_UNKNOWN"}, "cases": [], "n_runs": 0, "medians": {},
               "startup_failure": {"error": str(exc), "log": f"server/server.{server.generation}.log",
                                   "excerpt": excerpt},
               "leftover_processes": leftovers, "artifacts": []}
        res["env"] = dict(env_info, run_id=server.run_id)
        (sdir / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"testkit: server start-up failed: {exc}", flush=True)
    for line in excerpt[-15:]:
        print(f"  | {line}", flush=True)


def _overall(vs: list[str]) -> str:
    for v in (core.ERROR, core.FAIL, core.TEST_BOUND):
        if v in vs:
            return v
    return core.PASS


def cmd_run(args) -> int:
    if args.submit == "broker":
        from testkit.adapters import broker
        return broker.submit(args)
    rc, _, _ = _execute(args, "run")
    return rc


def cmd_baseline(args) -> int:
    rc, results, collected = _execute(args, "baseline")
    model = profiles.load_model(args.model)
    hw = profiles.load_hw(args.hw)
    weights = run_weights(args, model) or model.get("model.weights_sha256")
    if not weights:
        raise SystemExit("baseline needs --weights-sha256 or [model].weights_sha256 in the profile")
    prov = {"engine": args.engine, "version": args.engine_version, "commit": args.engine_commit or "",
            "weights_sha256": weights, "config": args.engine_config, "hw": hw.id,
            "date": args.date or _dt.date.today().isoformat(), "runs": args.runs,
            "job_ids": args.job_ids or sorted({r["job_id"] for r in results}),
            # Settings that change what the reference measured (same on both sides by construction).
            "profile": {"sha256": model.sha256, "accuracy.max_tokens": model.get("accuracy.max_tokens"),
                        "accuracy.thinking": model.get("accuracy.thinking"),
                        "correctness.max_tokens": model.get("correctness.max_tokens"),
                        "correctness.raw_output_len": model.get("correctness.raw_output_len", 1024)}}
    if getattr(args, "set", None):  # case options that change what was measured (e.g. a budget tier)
        prov["options"] = _parse_sets(args.set)
    import os as _os

    extra = _os.environ.get("TESTKIT_PROVENANCE_EXTRA")
    if extra:  # e.g. the JIT prewarm report(s) the guarded reference run relied on
        prov.update(json.loads(Path(extra).read_text()))
    # Recorded baselines go to <out>/baselines by default, never silently over the published ones in
    # the baseline tree; `testkit baseline-merge` brings them in after review. --into-tree (or
    # TESTKIT_BASELINE_TO_OUT=0) writes the tree directly. Reading (comparisons inside the run) always
    # uses the baseline tree.
    into_tree = args.into_tree or _os.environ.get("TESTKIT_BASELINE_TO_OUT") == "0"
    write_root = None if into_tree else Path(args.out) / "baselines"
    for res in results:
        suite = res["suite"]
        verdicts = {c["id"]: c["verdict"] for c in res["cases"]}
        bad = [cid for cid, v in verdicts.items() if v != core.PASS]  # only passing cases become baselines
        entries = []
        for e in collected["entries"].get(suite, []):
            keep = e.pop("keep_on_fail", False)
            if e["case"] in bad:
                if not keep:
                    continue
                # A rate the system under test is compared with: kept, marked non-compliant.
                e = {**e, "reference_verdict": verdicts[e["case"]]}
            scoring = e.pop("scoring", None)   # a scored case's rule belongs with its provenance
            e = {**e, "provenance": dict(prov, **({"scoring": scoring} if scoring else {}))}
            if e.get("artifact"):  # per-engine artifact path: engines never overwrite each other
                e["artifact"] = dict(e["artifact"], path=e["artifact"]["path"].replace(
                    "artifacts/", f"artifacts/{args.engine}/", 1))
            entries.append(e)
        if not entries:
            print(f"testkit baseline: suite {suite}: nothing to record")
            continue
        arts = collected["artifacts"].get(suite, {})
        # Only artifacts of recorded entries are written (a failed case leaves nothing behind).
        wanted = {}
        for e in entries:
            if e.get("artifact"):
                src = e["artifact"]["path"].replace(f"artifacts/{args.engine}/", "artifacts/", 1)
                wanted[e["artifact"]["path"]] = arts[src]
        p = write_entries(model.id, hw.id, suite, entries, wanted, root=write_root)
        print(f"testkit baseline: wrote {len(entries)} entries to {p}")
    return rc


def cmd_baseline_merge(args) -> int:
    """Merge baselines recorded into ``<out>/baselines`` (the default of `testkit baseline`) into the tree.

    Every entry is validated (provenance) and every artifact must hash to the sha256 its entry
    carries. Without --apply only the changes are listed (NEW / REPLACE with the old and new value).
    """
    import hashlib

    from testkit.baselines import entry_key, validate_entry
    from testkit.profiles import BASELINE_DIR

    src = Path(args.src)
    dest = Path(args.dest) if args.dest else BASELINE_DIR
    files = sorted(src.glob("*/*/*.json"))
    if not files:
        raise SystemExit(f"baseline-merge: no <model>/<hw>/<suite>.json under {src}")
    plan = []
    for f in files:
        model_id, hw_id, suite = f.parent.parent.name, f.parent.name, f.stem
        doc = json.loads(f.read_text())
        if (doc.get("model"), doc.get("hw"), doc.get("suite")) != (model_id, hw_id, suite):
            raise SystemExit(f"baseline-merge: {f}: header {doc.get('model')}/{doc.get('hw')}/{doc.get('suite')} "
                             "does not match its path")
        arts = {}
        for e in doc["entries"]:
            try:
                validate_entry(e, f)
            except core.InfraError as exc:
                raise SystemExit(f"baseline-merge: {exc}") from None
            if e.get("artifact"):
                ap_ = f.parent / e["artifact"]["path"]
                data = ap_.read_bytes()
                if hashlib.sha256(data).hexdigest() != e["artifact"].get("sha256"):
                    raise SystemExit(f"baseline-merge: {ap_}: sha256 does not match its entry")
                arts[e["artifact"]["path"]] = data
        old_p = dest / model_id / hw_id / f"{suite}.json"
        old = {entry_key(x): x for x in (json.loads(old_p.read_text())["entries"] if old_p.exists() else [])}
        for e in doc["entries"]:
            key = entry_key(e)
            prev = old.get(key)
            what = "NEW" if prev is None else (
                f"REPLACE mean {prev['mean']!r} -> {e['mean']!r}, jobs {prev['provenance']['job_ids']} -> "
                f"{e['provenance']['job_ids']}")
            print(f"{model_id}/{hw_id}/{suite}: {key[0]} {key[1]} [{key[2]}, weights {key[3][:12]}] {what}")
        plan.append((model_id, hw_id, suite, doc["entries"], arts))
    if not args.apply:
        print("baseline-merge: listed only (pass --apply to write)")
        return 0
    for model_id, hw_id, suite, entries, arts in plan:
        p = write_entries(model_id, hw_id, suite, entries, arts, root=dest)
        print(f"baseline-merge: wrote {len(entries)} entries to {p}")
    return 0


def cmd_baseline_scrub(args) -> int:
    """Rewrite every baseline file through the provenance scrub (machine-local paths and host
    names out of the published provenance). Without --apply only the files that change are listed."""
    from testkit.baselines import scrub, write_entries
    from testkit.profiles import BASELINE_DIR

    dest = Path(args.dest) if args.dest else BASELINE_DIR
    changed = 0
    for f in sorted(dest.glob("*/*/*.json")):
        doc = json.loads(f.read_text())
        if all(scrub(e["provenance"]) == e["provenance"] for e in doc["entries"]):
            continue
        changed += 1
        print(f"baseline-scrub: {f.relative_to(dest)}")
        if args.apply:
            write_entries(f.parent.parent.name, f.parent.name, f.stem, [], {}, root=dest)
    print(f"baseline-scrub: {changed} file(s) {'rewritten' if args.apply else 'would change (pass --apply)'}")
    return 0


def cmd_baseline_import(args) -> int:
    """Record a reference number measured outside testkit (e.g. an engine's own harness), as
    readings of one number or as per-item scores of an eval (--scores).

    The provenance file must carry every required field plus 'harness' (who measured it). Readings
    are marked so that a InferGround number can only be gated against them when measured by the
    same harness; per-item scores are gated like a recorded eval, so the provenance should say how
    the harness's items, prompts and scoring were shown to be testkit's.
    """
    import gzip
    import math
    import statistics

    prov = json.loads(Path(args.provenance).read_text())
    if not prov.get("harness"):
        raise SystemExit("provenance needs 'harness' (the tool that produced the readings)")
    if bool(args.readings) == bool(args.scores):
        raise SystemExit("give either --readings or --scores")
    arts = {}
    if args.scores:
        # Per-item scores of an eval (id -> 0/1 or a fraction): the mean, its binomial standard
        # error and the per-item artifact the accuracy gate pairs with.
        scores = {str(k): float(v) for k, v in json.loads(Path(args.scores).read_text()).items()}
        if not scores or any(not 0.0 <= v <= 1.0 for v in scores.values()):
            raise SystemExit("--scores must map item ids to scores in [0, 1]")
        n = len(scores)
        mean = statistics.fmean(scores.values())
        rel = f"artifacts/{prov['engine']}/{args.case}.{args.metric}.json.gz"
        arts[rel] = gzip.compress(json.dumps(scores, sort_keys=True).encode(), mtime=0)
        entry = {"case": args.case, "metric": args.metric, "mean": mean,
                 "stderr": math.sqrt(max(mean * (1 - mean), 1e-12) / n), "n": n, "external": True,
                 "artifact": {"path": rel, "sha256": ""}, "provenance": prov}
    else:
        vals = [float(v) for v in args.readings]
        n = len(vals)
        entry = {"case": args.case, "metric": args.metric, "mean": statistics.fmean(vals),
                 "stderr": (statistics.stdev(vals) / len(vals) ** 0.5) if len(vals) > 1 else None,
                 "n": n, "readings": vals, "external": True,
                 "gate_rule": "compare only with a InferGround number from the same harness", "provenance": prov}
    p = write_entries(args.model, args.hw, args.case.split(".", 1)[0], [entry], arts)
    print(f"testkit baseline-import: {args.case}/{args.metric} mean {entry['mean']:.4g} n {n} -> {p}")
    return 0


SUITE_DATA = {"correctness": ["prompts-512", "conversations-256"], "accuracy": ["gsm8k-test", "mmlu-pro-1400",
               "gpqa-diamond", "longbench-v2-short"], "cache": ["conversations-256", "prompts-512"],
               "stability": ["prompts-512", "conversations-256"],
               # perf.mix's soak_mix phase reuses stability's mixed items (conversations-256)
               "perf": ["prompts-512", "conversations-256"]}
# Datasets a suite needs only when the model profile sets a flag (the case requires it too).
SUITE_DATA_IF = {"accuracy": [("model.vision", "mmmu-validation")],
                 # the vision load of stability and cache.image_prefix takes its images from it
                 "stability": [("model.vision", "mmmu-validation")], "cache": [("model.vision", "mmmu-validation")]}
SUITE_BASELINES = {"correctness": [("correctness.self_consistency", "greedy_outputs"),
                                   ("correctness.logprobs", "logprobs"),
                                   ("correctness.sampling.self", "first_token_hist"),
                                   # only with a device cache tier (the case requires cache_tiers:device)
                                   ("correctness.cache_equiv.device_logprobs", "mae_hit")],
                   "accuracy": [("accuracy.gsm8k", "acc"), ("accuracy.mmlu_pro", "acc"),
                                ("accuracy.gpqa_diamond", "acc"), ("accuracy.longbench_v2", "acc"),
                                # only where the profile turns it on (accuracy.gsm8k_chat)
                                ("accuracy.gsm8k_chat", "acc")],
                   "perf": [("perf.official", "output_tok_per_s")]}


# Variables that move inferground serve's JIT cache away from the root it prepares under --cache-dir:
# kernels in its preload list would then compile again after ready, inside the timed window.
JIT_ROOT_VARS = ("DG_JIT_CACHE_DIR", "EP_JIT_CACHE_DIR")
_UNSET = re.compile(r"\bunset(([ \t]+-[vf])?([ \t]+[A-Za-z_][A-Za-z0-9_]*)+)|\B-u[ \t]*[A-Za-z_][A-Za-z0-9_]*"
                    r"|--unset[= ][ \t]*[A-Za-z_][A-Za-z0-9_]*"
                    r"|\.pop\(\s*[\"'][A-Z_]+[\"']|\bdel\s+os\.environ\[\s*[\"'][A-Z_]+[\"']\s*\]")


def jit_override_warnings(launch: str | None, environ=None) -> list[str]:
    """Warnings (never problems: a diagnostic job may do this on purpose) for a JIT cache root that
    something outside inferground serve overrides: the environment preflight runs in, or a launcher
    script that would export it (seen only in its text)."""
    environ = os.environ if environ is None else environ
    out = [f"WARN env {k}={environ[k]} overrides inferground serve's prepared JIT cache (--cache-dir); "
           "expect compiles after ready" for k in JIT_ROOT_VARS if environ.get(k)]
    if launch and os.path.isfile(launch):
        try:
            with open(launch, "rb") as fh:
                head = fh.read(1 << 20)
        except OSError:
            head = b""
        if head and not head.startswith(b"\x7fELF"):
            text = head.decode("utf-8", "replace")
            # A launcher that only removes the variables (unset, env -u, pop, del) is what keeps the
            # prepared root in use: those mentions are not a setting.
            setting = _UNSET.sub("", text)
            hits = [k for k in JIT_ROOT_VARS if k in setting] + (["serve-wrapper.py"] if "serve-wrapper.py" in text else [])
            if hits:
                out.append(f"WARN launcher {launch} may set {', '.join(hits)}: a JIT cache root other than "
                           "inferground serve's prepared one (--cache-dir); expect compiles after ready")
    return out


def cmd_preflight(args) -> int:
    """CPU checks before a GPU lease: profiles, data, baselines, binary identity, required switches."""
    import os
    import subprocess

    from testkit import data as datamod

    problems, notes = [], []
    model = profiles.load_model(args.model)
    hw = profiles.load_hw(args.hw)
    suites = _suites(args.suite)
    store = datamod.DataStore(args.data_dir)
    need = sorted({d for s in suites for d in SUITE_DATA.get(s, [])} |
                  {d for s in suites for flag, d in SUITE_DATA_IF.get(s, []) if model.get(flag)} |
                  ({model.get("perf.official_corpus")} if "perf" in suites and model.get("perf.official_corpus") else set()))
    for ds in need:
        try:
            store.require(ds)
        except core.InfraError as exc:
            problems.append(f"data: {exc}")
    if getattr(args, "data_only", False):
        # a plan line's DRY_RUN: only the datasets the suites read (no baseline, binary or profile check)
        for p in problems:
            print(f"  PROBLEM {p}")
        print(f"preflight-data {model.id} {','.join(suites)}: {'PASS' if not problems else 'FAIL'} "
              f"({len(need)} dataset(s), {len(problems)} missing)")
        return 1 if problems else 0
    weights = run_weights(args, model)
    group = weights_group(model, weights)
    bl = Baselines(model.id, hw.id, weights=group)
    if weights and weights not in (model.get("model.weights_sha256"), *(model.get("model.weights_aliases") or [])):
        notes.append(f"WARN weights {weights[:12]} under {args.model_path} are not the profile's: only references "
                     "recorded on these weights count")
    only = set(getattr(args, "only", None) or [])
    for s in suites:
        for case_id, metric in SUITE_BASELINES.get(s, []):
            if only and case_id not in only:
                continue   # a case this stage does not run (--only) needs no baseline
            if (case_id == "correctness.cache_equiv.device_logprobs"
                    and ("device" not in list(model.get("features.cache_tiers") or [])
                         or model.get("gates.cache_logprob_reference") == "none")):   # reported, not compared
                continue
            if case_id == "accuracy.gsm8k_chat" and not model.get("accuracy.gsm8k_chat"):
                continue
            if (s == "accuracy" and case_id not in ("accuracy.gsm8k", "accuracy.gsm8k_chat")
                    and model.get("accuracy.decoding") == "recommended"):
                metric = metric + ".sampled"   # chat evals compare with the sampled reference only
            try:
                if case_id == "perf.official":
                    ok = bl.find(case_id, metric, engine="inferground") is not None
                else:
                    ok = bl.find(case_id, metric) is not None or bool(
                        model.get(f"public_report.{case_id.split('.', 1)[1]}"))
            except core.InfraError as exc:
                problems.append(f"baseline: {exc}")
                continue
            if ok:
                notes.append(f"baseline {case_id}/{metric}: ok")
            elif case_id == "perf.official":
                # The perf stage still measures (and latency is report-only); only the regression gate
                # of perf.official will be ERROR until the InferGround perf baseline exists.
                notes.append(f"WARN baseline {case_id}/{metric} (engine=inferground) missing: regression gate will be ERROR")
            else:
                problems.append(f"baseline {case_id}/{metric}: MISSING")
    if "correctness" in suites and model.get("model.spec_decode") not in (None, "", "none") \
            and not (model.get("correctness.spec_off_args") or model.get("correctness.spec_off")):
        problems.append("profile: correctness.spec_off_args (or [correctness.spec_off.<dialect>]) not set")
    if not model.get("model.weights_sha256"):
        problems.append("profile: model.weights_sha256 empty")
    notes.extend(jit_override_warnings(args.launch))
    if args.launch:
        if not (os.path.isfile(args.launch) and os.access(args.launch, os.X_OK)):
            problems.append(f"binary: {args.launch} is not an executable file")
        else:
            try:
                out = subprocess.run(["nice", "-n", "19", args.launch, "info", "--json"], capture_output=True,
                                     text=True, timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                info = json.loads(out.stdout)
                if info.get("model") != model.id:
                    problems.append(f"binary: built for model {info.get('model')!r}, profile is {model.id!r}")
                if info.get("hw") not in (None, hw.id):
                    problems.append(f"binary: built for hw {info.get('hw')!r}, profile is {hw.id!r}")
                notes.append(f"binary: {info.get('model')} / {info.get('hw')} git {info.get('git_sha')} "
                             f"profile {info.get('profile')} kernels {info.get('kernel_stamp')}")
                want = getattr(args, "expect_git_sha", None)
                if want and not str(info.get("git_sha") or "").startswith(want):
                    problems.append(f"binary: git_sha {info.get('git_sha')!r}, expected {want!r}")
                want = getattr(args, "expect_kernel_stamp", None)
                if want and info.get("kernel_stamp") != want:
                    problems.append(f"binary: kernel_stamp {info.get('kernel_stamp')!r}, expected {want!r}")
                # Kernel groups of the install tree: the profile lists what serve needs; `info --json`
                # does not report the model groups yet (an install tree lacking all but one passed
                # the sha / stamp checks, then failed at start-up).
                groups = model.get("model.kernel_groups") or []
                kdir = ((info.get("kernels") or {}).get("dir")) if isinstance(info.get("kernels"), dict) else None
                if groups and kdir:
                    missing = [g for g in groups if not os.path.isdir(os.path.join(kdir, model.id, g))]
                    if missing:
                        problems.append(f"binary: kernel groups missing under {kdir}/{model.id}: {missing}")
                    else:
                        notes.append(f"binary: {len(groups)} kernel groups present")
                # tok/s, ms and bandwidth are only measured on the canonical release build profile.
                if "perf" in suites and info.get("profile") != "release":
                    problems.append(f"binary: perf needs the canonical 'release' build profile, "
                                    f"info --json says {info.get('profile')!r}")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                problems.append(f"binary: `info --json` failed: {exc}")
    if args.model_path and not (Path(args.model_path) / "config.json").exists():
        problems.append(f"weights: no config.json under {args.model_path}")
    elif args.launch and args.model_path and model.get("model.spec_config_key"):
        from testkit.runner import serve_config, spec_mismatch

        bad = spec_mismatch(model, serve_config(args.launch, args.model_path))
        if bad:
            problems.append(bad)
        else:
            notes.append(f"speculation: {model.get('model.spec_decode')}, as the binary's default")
    for s in suites:
        notes.append(f"budget {s}: {hw.get(f'budgets.{s}')}")
    for n in notes:
        print(f"  ok   {n}")
    for p in problems:
        print(f"  FAIL {p}")
    print(f"preflight {model.id}/{hw.id} {','.join(suites)}: {'PASS' if not problems else 'FAIL'} ({len(problems)} problem(s))")
    return 1 if problems else 0


def _binary_of(res: dict) -> dict:
    """Which build a stage ran: git sha, kernel stamp and binary sha256 from the result env."""
    env = res.get("env") or {}
    info = env.get("binary_info") or {}
    out = {"git_sha": (info.get("git_sha") or env.get("git_sha") or "")[:9] or None,
           "kernel_stamp": info.get("kernel_stamp"), "binary_sha256": (env.get("binary_sha256") or "")[:16] or None}
    if env.get("binary_sha256") and "binary_path" not in env:
        # results before 2026-11-29 hashed the --launch path: a launcher script's sha for a launch
        # through one (V4.1-Flash, v41f-serve-launch.sh); the build is the git sha and kernel stamp
        out["binary_sha256_note"] = ("recorded before 2026-11-29: may be a launcher script's sha; the build's "
                                     "identity is binary_info (git_sha, kernel_stamp) and the job's install record")
    if env.get("launcher_sha256"):
        out["launcher_sha256"] = env["launcher_sha256"][:16]
    if (env.get("kernels") or {}).get("stamp"):
        out["kernels_stamp"] = env["kernels"]["stamp"]
    return out


def cmd_round_summary(args) -> int:
    """Join the per-stage results of one full round (each stage its own job) into round.json.
    --use STAGE=DIR takes that stage from another directory (a re-run that supersedes it); the
    stage's own result under the round is then listed as superseded. Every part names its build."""
    root = Path(args.dir)
    uses = {}
    for spec in getattr(args, "use", None) or []:
        stage, _, d = spec.partition("=")
        if not stage or not d or not (Path(d) / "result.json").exists():
            raise SystemExit(f"--use {spec!r}: expected STAGE=DIR with DIR/result.json")
        uses[stage] = Path(d)
    files = sorted(root.rglob("result.json"))
    if not files and not uses:
        raise SystemExit(f"no result.json under {root}")
    suites: dict = {}
    superseded = []
    for f in [*files, *(d / "result.json" for d in uses.values())]:
        res = json.loads(f.read_text())
        inside = f.is_relative_to(root)
        stage = (f.parent.relative_to(root).parts[0] if f.parent != root else ".") if inside else \
            next(k for k, d in uses.items() if d / "result.json" == f)
        entry = {"stage": stage, "job_id": res.get("job_id"), "verdict": res.get("verdict"), "counts": res.get("counts"),
                 "guard": (res.get("guard") or {}).get("guard"),
                 "path": str(f.relative_to(root)) if inside else str(f.resolve()),
                 "startup_failure": bool(res.get("startup_failure")), "binary": _binary_of(res),
                 "promise_overrides": (res.get("config") or {}).get("promise_overrides") or {}}
        if inside and stage in uses:
            superseded.append({**entry, "superseded_by": str(uses[stage])})
            continue
        if not inside:
            entry["from"] = str(uses[stage])
        suites.setdefault(res["suite"], []).append(entry)
    per_suite = {}
    for suite, entries in suites.items():
        vs = [e["verdict"] for e in entries]
        per_suite[suite] = {"verdict": _overall(vs), "parts": entries}
    # perf: a stage whose perf.official failed its regression gate gets a re-run hint with every
    # perf stage's reading and their mean against the baseline, for reference only: each stage
    # is still judged on its own (averaging stages would loosen the gate).
    if "perf" in per_suite:
        readings, failed_stage, cfg, w = [], [], {}, None
        for e in per_suite["perf"]["parts"]:
            res = json.loads(((root / e["path"]) if "from" not in e else Path(e["path"])).read_text())
            cfg = cfg or res.get("config") or {}
            w = w or (res.get("env") or {}).get("weights_sha256")
            for c in res.get("cases", []):
                if c["id"] != "perf.official" or c["metrics"].get("output_tok_per_s") is None:
                    continue
                g = next((x for x in c.get("gates", []) if x["key"] == "perf_regression_max"), None)
                readings.append({"stage": e["stage"], "output_tok_per_s": c["metrics"]["output_tok_per_s"],
                                 "verdict": c["verdict"], "regression": g["value"] if g else None})
                if c["verdict"] == core.FAIL and g and not g["pass"]:
                    failed_stage.append(e["stage"])
        if failed_stage:
            mean = sum(r["output_tok_per_s"] for r in readings) / len(readings)
            ref = Baselines(cfg["model"], cfg["hw"], weights=weights_group(profiles.load_model(cfg["model"]), w)
                            ).find("perf.official", "output_tok_per_s", engine="inferground") \
                if cfg.get("model") and cfg.get("hw") else None
            per_suite["perf"]["advice"] = {
                "note": f"perf.official failed the regression gate in {', '.join(failed_stage)}: re-run to confirm "
                        "(the gate is per stage and unchanged; the mean below is for reference only)",
                "readings": readings, "mean_output_tok_per_s": round(mean, 1),
                "baseline": ref["mean"] if ref else None,
                "mean_vs_baseline": round(mean / ref["mean"] - 1, 4) if ref else None}
    # --reference SUITE=DIR: annotate a suite with the reference engine's run of the same cases
    # (verdicts stay absolute; a case the reference fails is labelled, not counted against us).
    from testkit.compare import reference_comparison
    for spec in args.reference or []:
        suite, _, ref_dir = spec.partition("=")
        if suite in per_suite:
            cmp = [reference_comparison((root / e["path"]).parent, Path(ref_dir)) for e in per_suite[suite]["parts"]]
            per_suite[suite]["reference"] = cmp[0] if len(cmp) == 1 else cmp
    # path coverage over every stage of the round (the model profile's [paths]): a required path no stage
    # reached fails the round
    paths, robust_missing = None, []
    models = {json.loads(((root / e["path"]) if "from" not in e else Path(e["path"])).read_text()).get("config", {}).get("model")
              for es in suites.values() for e in es}
    models.discard(None)
    kind = profiles.load_model(next(iter(models))).get("model.kind", "language") if len(models) == 1 else "language"
    missing = [s for s in core.ROUND_SUITES[kind] if s not in suites]
    if len(models) == 1:
        from testkit.suites.robust import collect_runs, coverage, missing_parts

        pm = profiles.load_model(next(iter(models)))
        if pm.get("paths") and "robust" in suites:
            # one robust run must not stand for the others (default and agent launch, soak, pressure)
            robust_missing = missing_parts(pm, [json.loads(((root / e["path"]) if "from" not in e else Path(e["path"])).read_text())
                                                for e in suites["robust"]])
        if kind == "video" and "video" in suites:
            from testkit.runner import load_suites

            load_suites(["video"])
            ran_cases = {c["id"] for e in suites["video"]
                         for c in json.loads(((root / e["path"]) if "from" not in e else Path(e["path"])).read_text())["cases"]
                         if c["verdict"] != core.SKIP}
            robust_missing = [c.id for c in core.cases_for("video") if c.id not in ran_cases]
        if pm.get("paths"):
            dirs = {((root / e["path"]) if "from" not in e else Path(e["path"])).parent for es in suites.values() for e in es}
            paths = coverage(pm, collect_runs(sorted(dirs)))
    overall = _overall([v["verdict"] for v in per_suite.values()] + ([paths["verdict"]] if paths else [])) \
        if not missing and not robust_missing else core.ERROR
    # --partial (development): what ran is listed with its own verdicts, the round itself is never judged
    ran = None
    if getattr(args, "partial", False):
        ran = _overall([v["verdict"] for v in per_suite.values()])
        overall = "PARTIAL"
    esc = None
    if getattr(args, "escapes", None):
        from testkit import escapes

        if not args.release:
            raise SystemExit("testkit: round-summary --escapes needs --release VERSION")
        esc = escapes.for_release(escapes.load(Path(args.escapes)), args.release)
        if esc["no_proof"] and overall == core.PASS:
            overall = core.FAIL
    binaries = sorted({json.dumps(e["binary"], sort_keys=True) for es in suites.values() for e in es})
    summary = {"round": root.name, "verdict": overall, "missing_suites": missing,
               "missing_robust_runs": robust_missing, "ran_verdict": ran, "job_ids": sorted({e["job_id"] for es in suites.values() for e in es if e["job_id"]}),
               "binaries": [json.loads(b) for b in binaries], "superseded": superseded,
               "suites": per_suite, "paths": paths}
    # a stage run with a release promise overridden (--set of core.PROMISE_OVERRIDES): listed, and the
    # round is marked as no release evidence for it
    overrides = [{"stage": e["stage"], "suite": s, "job_id": e["job_id"], "overrides": e["promise_overrides"]}
                 for s, es in suites.items() for e in es if e.get("promise_overrides")]
    summary["promise_overrides"] = overrides
    summary["release_evidence"] = not overrides and ran is None
    if esc is not None:
        summary["escapes"] = esc
    (root / "round.json").write_text(json.dumps(summary, indent=1) + "\n")
    for suite in core.ROUND_SUITES[kind]:
        v = per_suite.get(suite)
        print(f"{suite:<12} {v['verdict'] if v else 'MISSING':<10} "
              f"{', '.join(str(e['job_id']) + ' @' + str(e['binary']['git_sha']) for e in v['parts']) if v else ''}")
    for e in superseded:
        print(f"superseded   {e['stage']:<10} {e['job_id']} @{e['binary']['git_sha']} -> {e['superseded_by']}")
    for part in robust_missing:
        print(f"MISSING      {part}")
    if ran is not None:
        print(f"PARTIAL      what ran: {ran}; not run: {', '.join([*missing, *robust_missing]) or 'nothing'}")
    if paths:
        _print_coverage(paths)
    if esc is not None:
        for r in esc["records"]:
            print(f"ESCAPE       {r['id']:<32} {'proof ' + str(r['proof']) if r.get('proof') else 'NO PROOF'}")
    adv = (per_suite.get("perf") or {}).get("advice")
    if adv:
        print(f"perf advice: {adv['note']}; readings "
              f"{', '.join(str(r['output_tok_per_s']) for r in adv['readings'])}, mean {adv['mean_output_tok_per_s']}"
              + (f" ({adv['mean_vs_baseline']:+.2%} vs baseline {adv['baseline']})" if adv["baseline"] else ""))
    for o in overrides:
        print(f"OVERRIDE     {o['stage']:<10} {o['job_id']} " + ", ".join(
            f"{k}={v['run']} (profile {v['profile']})" for k, v in o["overrides"].items())
              + ": not release evidence for this promise")
    print(f"round {root.name}: {overall}  ({len(summary['job_ids'])} jobs) -> {root / 'round.json'}"
          + ("" if not overrides else "  [promise overridden: not release evidence]"))
    return 3 if ran is not None else 0 if overall == core.PASS else 1


def cmd_path_coverage(args) -> int:
    from testkit.suites.robust import collect_runs, coverage

    model = profiles.load_model(args.model)
    rep = coverage(model, collect_runs(args.dirs))
    _print_coverage(rep)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
    return {"PASS": 0, "FAIL": 1}.get(rep["verdict"], 2)


def _print_coverage(rep: dict) -> None:
    for r in rep["required"]:
        print(f"path {'ok' if r['count'] else 'NOT REACHED':<12} {r['name']:<40} {r['count']:>12g}  {r['evidence']}")
    for g in rep["gaps"]:
        if g.get("metric"):
            print(f"path gap          {g['name']:<40} {g.get('count', 0):>12g}  {g['metric']}, reported, not required: "
                  f"{g.get('note', '')}")
        else:
            print(f"path gap          {g['name']:<40} (no counter: {g.get('where', '')})")
    print(f"path coverage {rep['verdict']}  builds {rep['builds']}" + (f": {'; '.join(rep['reasons'])}" if rep["reasons"] else ""))


def cmd_compare(args) -> int:
    from testkit.compare import compare_dirs
    return compare_dirs(Path(args.a), Path(args.b), json_out=args.json, reference=args.reference)


def cmd_data(args) -> int:
    from testkit import data as datamod
    store = datamod.DataStore(args.data_dir, tokenizer_dir=args.tokenizer)
    if args.action == "list":
        for e in store.manifest.values():
            print(f"{e['id']:<40} {'ok' if store.present(e['id']) else 'missing':<8} {e.get('kind', '')}")
        return 0
    if args.action == "verify":
        bad = store.verify_all(ids=args.ids or None)
        for i, msg in bad:
            print(f"BAD {i}: {msg}")
        return 1 if bad else 0
    if args.action == "import":
        for i in args.ids or [e for e in store.manifest]:
            print(store.import_one(i, allow_network=args.allow_network))
        return 0
    raise SystemExit(f"unknown data action {args.action}")


TRANSITION_KEYS = {"api.tools_forced_choice": "interim_400", "api.strict_tools": "known_gap",
                   "correctness.min_p_multi": "known_gap", "cache.prefix_cache": "not_implemented"}


def cmd_profiles_check(args) -> int:
    """List transition-only switches in product profiles; --release fails if any is still on. Known
    perf.mix gaps (perf.mix_known_gaps) are listed too, never a failure."""
    bad = []
    for name in profiles.list_profiles("model"):
        if name in ("fake", "mock"):
            continue
        prof = profiles.load_model(name)
        for key, val in TRANSITION_KEYS.items():
            if prof.get(key) == val:
                bad.append(f"{name}: {key} = {val!r}")
        for key, reason in (prof.get("perf.mix_known_gaps") or {}).items():
            print(f"KNOWN_GAP {name}: perf.mix {key}: {reason}")   # listed, never a failure
    for line in bad:
        print(f"TRANSITION_SWITCH {line}")
    print(f"profiles-check: {len(bad)} transition switch(es) on")
    return 1 if (bad and args.release) else 0


def cmd_weights_id(args) -> int:
    from testkit.data import weights_id
    print(weights_id(Path(args.dir)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="testkit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run suites against a server")
    _add_target_args(run)
    run.add_argument("--submit", choices=("local", "broker"), default="local",
                     help="'broker' is an internal-only job adapter")
    run.set_defaults(fn=cmd_run)

    bl = sub.add_parser("baseline", help="run suites against a reference engine and record baselines")
    _add_target_args(bl)
    bl.add_argument("--engine", required=True, choices=("sglang", "vllm", "deepinfer", "inferground"))
    bl.add_argument("--engine-version", required=True)
    bl.add_argument("--engine-commit", default="")
    bl.add_argument("--engine-config", required=True, help="the launch recipe, verbatim")
    bl.add_argument("--weights-sha256", default=None)
    bl.add_argument("--runs", type=int, default=1)
    bl.add_argument("--job-ids", nargs="*", default=None)
    bl.add_argument("--date", default=None)
    bl.add_argument("--into-tree", action="store_true",
                    help="write the baselines into the baseline tree (replacing the same case, metric, engine and weights) "
                         "instead of <out>/baselines; same as TESTKIT_BASELINE_TO_OUT=0")
    bl.set_defaults(fn=cmd_baseline)

    bi = sub.add_parser("baseline-import", help="record an externally measured reference number with provenance")
    bi.add_argument("--model", required=True)
    bi.add_argument("--hw", required=True)
    bi.add_argument("--case", required=True)
    bi.add_argument("--metric", required=True)
    bi.add_argument("--readings", nargs="+", default=None, help="repeated readings of one number (e.g. tok/s)")
    bi.add_argument("--scores", default=None, help="JSON file {item id: score in [0, 1]} of an eval (per-item artifact)")
    bi.add_argument("--provenance", required=True, help="JSON file with the provenance fields and 'harness'")
    bi.set_defaults(fn=cmd_baseline_import)

    bm = sub.add_parser("baseline-merge", help="merge baselines recorded into <out>/baselines (the default of `testkit baseline`) into the tree")
    bm.add_argument("src", help="the run's baselines directory, <out>/baselines")
    bm.add_argument("--dest", default=None, help="baseline tree (default: $TESTKIT_BASELINES or testkit/baselines)")
    bm.add_argument("--apply", action="store_true", help="write; without it the changes are only listed")
    bm.set_defaults(fn=cmd_baseline_merge)

    bs = sub.add_parser("baseline-scrub", help="remove machine-local paths and host names from baseline provenance")
    bs.add_argument("--dest", default=None, help="baseline tree (default: $TESTKIT_BASELINES or testkit/baselines)")
    bs.add_argument("--apply", action="store_true", help="write; without it the files that change are only listed")
    bs.set_defaults(fn=cmd_baseline_scrub)

    pf = sub.add_parser("preflight", help="CPU checks before a GPU lease (data, baselines, binary, profile)")
    pf.add_argument("--model", required=True)
    pf.add_argument("--hw", required=True)
    pf.add_argument("--suite", required=True)
    pf.add_argument("--launch", default=None)
    pf.add_argument("--model-path", default=None)
    pf.add_argument("--data-dir", default=None)
    pf.add_argument("--expect-git-sha", default=None, help="binary identity: git_sha prefix `info --json` must report")
    pf.add_argument("--expect-kernel-stamp", default=None, help="binary identity: exact kernel_stamp")
    pf.add_argument("--only", action="append", default=[], metavar="CASE",
                    help="check only the baselines of these cases (repeatable; the cases a stage runs)")
    pf.add_argument("--data-only", action="store_true",
                    help="check only the datasets the suites read (a plan line's DRY_RUN)")
    pf.set_defaults(fn=cmd_preflight)

    rs = sub.add_parser("round-summary", help="join per-stage result.json files of one round into round.json")
    rs.add_argument("dir")
    rs.add_argument("--reference", action="append", metavar="SUITE=DIR",
                    help="annotate SUITE with a reference engine run in DIR (repeatable)")
    rs.add_argument("--use", action="append", metavar="STAGE=DIR",
                    help="take STAGE from DIR (a re-run that supersedes the round's own; repeatable)")
    rs.add_argument("--partial", action="store_true",
                    help="development rounds: the verdict is PARTIAL (never PASS; exit 3), with the list of what "
                         "was not run; without it a missing suite or robust run is an ERROR")
    rs.add_argument("--escapes", metavar="FILE", help="the escapes file: list the records caught from --release, "
                    "and fail the round when one has no proof run")
    rs.add_argument("--release", metavar="VERSION", help="the release this round is for (with --escapes)")
    rs.set_defaults(fn=cmd_round_summary)

    pcv = sub.add_parser("path-coverage", help="fail when a required path of the model profile was never reached "
                         "in the runs of one build (their metrics.final.json)")
    pcv.add_argument("--model", required=True)
    pcv.add_argument("dirs", nargs="+", help="result directories (searched recursively)")
    pcv.add_argument("--out", default=None, help="write the report here (JSON)")
    pcv.set_defaults(fn=cmd_path_coverage)

    cmp_ = sub.add_parser("compare", help="compare two result directories case by case")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    cmp_.add_argument("--json", action="store_true")
    cmp_.add_argument("--reference", action="store_true",
                      help="B is a reference engine run: cases the reference fails are labelled, never regressions")
    cmp_.set_defaults(fn=cmd_compare)

    dat = sub.add_parser("data", help="eval data cache: list / verify / import")
    dat.add_argument("action", choices=("list", "verify", "import"))
    dat.add_argument("ids", nargs="*")
    dat.add_argument("--data-dir", default=None)
    dat.add_argument("--allow-network", action="store_true",
                     help="permit downloading a manifest entry whose local copy is absent")
    dat.add_argument("--tokenizer", default=None,
                     help="local tokenizer directory for a generated corpus (instead of fetching its pinned revision)")
    dat.set_defaults(fn=cmd_data)

    pc = sub.add_parser("profiles-check", help="report transition-only profile switches (--release: fail if any)")
    pc.add_argument("--release", action="store_true")
    pc.set_defaults(fn=cmd_profiles_check)

    wid = sub.add_parser("weights-id", help="print the weights_sha256 of a weight directory")
    wid.add_argument("dir")
    wid.set_defaults(fn=cmd_weights_id)

    args = ap.parse_args(argv)
    if os.environ.get("TESTKIT_PARSE_ONLY") == "1":
        # a job script's dry run: the command line parses (and so does its serve argument string); nothing runs
        shlex.split(getattr(args, "serve_args", None) or "")
        if getattr(args, "model", None) and getattr(args, "suite", None):
            # a launch the run would refuse at start (robust.launch NAME the profile does not have)
            robust_launch_of(profiles.load_model(args.model), _suites(args.suite), args)
        print(f"PARSE_OK {args.cmd}")
        return 0
    # SIGTERM / SIGHUP end testkit through the same `finally` as Ctrl-C, which stops the server's
    # process group; by default they would end it on the spot and leave the server running.
    old = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            old[sig] = signal.signal(sig, _exit_on_signal)
        except ValueError:  # not the main thread (testkit called as a library)
            pass
    try:
        return args.fn(args)
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


def _exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    sys.exit(main())


def robust_launch_of(model, suites, args) -> tuple[str | None, dict | None]:
    """The launch of a robust run: (name, {"config", "env", "cache_on"}); (None, None) without robust.
    - "default": the release launch (the device prefix cache as the profile's [cache] default_on says, off
      unless set): robust.lifecycle's first lease;
    - "agent": the C256 agent load's launch, perf.agent's ([cache.on] + [perf.agent_launch] config and env
      + the c256 point's own config): the soak always, and robust.lifecycle's cache-on lease;
    - any other name: the profile's [robust.launches.NAME] (config, env, cache_on), e.g. a switch that is off
      by default and ships (a lease of its own)."""
    if "robust" not in suites:
        return None, None
    sets = _parse_sets(args.set)
    soak_only = suites == ["robust"] and bool(args.only) and all(core.only_match("robust.soak", [p]) or p == "robust.soak"
                                                                 for p in args.only)
    name = str(sets.get("robust.launch") or ("agent" if soak_only else "default"))
    if name == "default":
        return name, {"config": {}, "env": {}, "cache_on": bool(model.get("cache.default_on", False))}
    if name == "agent":
        cfg = agent_launch_config(model, {**sets, "perf.agent_point": sets.get("robust.soak_point", "c256")})
        env = {str(k): str(v) for k, v in (model.get("perf.agent_launch.env") or {}).items()}
        return name, {"config": cfg, "env": env, "cache_on": True}
    spec = model.get(f"robust.launches.{name}")
    if not spec:
        raise SystemExit(f"testkit: robust.launch {name!r}: default, agent, or a [robust.launches.NAME] of the profile")
    return name, {"config": dict(spec.get("config") or {}), "env": {str(k): str(v) for k, v in (spec.get("env") or {}).items()},
                  "cache_on": bool(spec.get("cache_on", model.get("cache.default_on", False)))}


def agent_launch_config(model, sets: dict) -> dict:
    """perf.agent's server config on top of [cache.on]: the profile's [perf.agent_launch] config, then
    the selected point's own config (perf.agent_point; a point with a config runs on its own launch)."""
    from testkit.launch import deep_merge
    from testkit.suites.perf_agent import point_specs

    cfg = dict(model.get("perf.agent_launch.config") or {})
    name = sets.get("perf.agent_point")
    pts = model.get("perf.agent_points")
    if name and pts:
        spec = point_specs(pts).get(str(name))
        if spec and spec["config"]:
            cfg = deep_merge(cfg, dict(spec["config"]))
    return cfg
