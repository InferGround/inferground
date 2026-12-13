"""Criteria of Hy4's pooled prefill communicator sweep (scripts/hy4/cp4s.sh), fixed before any data.

Pooled prefill's exchange communicator, split from the MoE's with NCCL's default configuration, took 3,305,193,468 B
per rank and the startup bound refused the start. The sweep asks which configuration of that communicator
(HY4_DEBUG_POOLED_EXCHANGE_COMM, cp4s_configs.json, in its order) fits, whether pooled prefill is bitwise on it, and
what its exchange costs against the planner's model.

One lease, arms in this order, each its own server start of the candidate's release binary:
  N0      the switch off (as served: no key), the reference;
  C1..Cn  [scheduler] pooled_prefill = true, HY4_DEBUG_POOLED_EXCHANGE_TIMING=1 and the configuration's
          HY4_DEBUG_POOLED_EXCHANGE_COMM. Every configuration runs the same requests as N0 when its server becomes
          ready (cp4_lease.py workload: main, solo, max, pair, busy).
Every arm leaves lines.json (its worker logs' pooled prefill lines and NOT_RESIDENT refusals, ready or not); a
ready arm also leaves record.json (cp4_lease.py record).
A configuration's comm is HY4_DEBUG_POOLED_EXCHANGE_COMM's value, or `fixed`: the knob unset, the binary's own
configuration (its exchange line names max_ctas=4, FIXED_LABEL). A binary that falls back at the startup bound (a
start without room for the communicator serves with pooled steps off) is judged with the fell-back status below; a
configuration may say "expect": "fallback" (a check of that fallback, for example comm `default`: NCCL's defaults).

A configuration's status:
  FIT           ready, record complete under cp4_gate.py's NPT requirements (R1-R5), every rank's exchange line names
                the configuration (comm_config), and the most communicator bytes of a rank <= fit_bytes;
  OVER          as FIT but more communicator bytes than fit_bytes (it started, but takes more than the room);
  FELL_BACK     a rank's HY4_POOLED_PREFILL says fell_back=1: ready, record complete under cp4_gate.py's FB
                requirements (no step pooled; every rank on=0, fell_back=1, its exchange line and its
                HY4_POOLED_PREFILL_FALLBACK line), every exchange line names the configuration; its requests are
                compared with N0's as any configuration's (it does not fit, so it is never the best);
  NOT_RESIDENT  no record, and a rank's worker log holds the startup bound's NOT_RESIDENT refusal (after a fallback:
                some rank still short with the exchange retired on every rank, and every rank refused);
  INCOMPLETE    a record with problems, or an exchange line that names another configuration;
  UNKNOWN       neither a record nor a NOT_RESIDENT refusal (the start failed for another reason, or never ran).
N0 is held to cp4_gate.py's N0 requirements.

Comparisons (requests that meet their requirements; token ids, float32 logprobs and top-20 ids with float32 logprobs,
compared exactly): C1 repeat within every arm, C3 every configuration's requests against N0's. The communicator's
configuration moves no bits, so a difference on any configuration fails the sweep.

Exchange cost per FIT or OVER configuration as cp4_gate.py's (k = sum of per-epoch median exchange_ms / sum of the
planner's exchange terms). The best configuration is the FIT one with the smallest k (ties: fewer communicator bytes).
Verdict:
  FAIL       any comparison differs; or a configuration that expects the fallback is NOT_RESIDENT (the fallback did
             not start the server);
  NO_RESULT  N0 incomplete; or a configuration that expects the fallback is not FELL_BACK (otherwise); or no FIT
             configuration with a cost while some configuration is INCOMPLETE or UNKNOWN;
  PASS       also: every configuration expects the fallback and is FELL_BACK;
  PASS       the best k <= 2;
  REVIEW     the best k in (2, 3];
  STOP       FIT configurations all with k > 3, or none fits and every configuration is NOT_RESIDENT, FELL_BACK
             or OVER.
Under rehearsal (MOCK) the verdicts carry a MOCK_ prefix.
Exit: 0 PASS or REVIEW, 1 FAIL, 3 NO_RESULT, 6 STOP.
English-only code (gate: scripts/check-code-english.sh).
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cp4_gate as base  # noqa: E402  (the 8-GPU pooled prefill job's requirements, comparisons and cost)

SCHEMA = "hy4-cp4s-verdict/1"
# The exchange line's comm_config with the knob unset (hy4-engine cp_runtime.rs FIXED_COMM_CONFIG).
FIXED_LABEL = "max_ctas=4"
CONFIGS_SCHEMA = "hy4-cp4s-configs/1"


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def groups(usable):
    out = {}
    for (kind, prompt, rnd), rq in usable.items():
        out.setdefault((kind, prompt), []).append((rnd, rq))
    return out


def label_of(comm):
    """The comm_config an exchange line names for a configuration's comm."""
    return FIXED_LABEL if comm == "fixed" else comm


def fell_back(lines, rec):
    """Whether a rank's worker log says the start fell back at the startup bound."""
    got = (rec or {}).get("lines") or (lines or {}).get("lines") or {}
    return any((v.get("HY4_POOLED_PREFILL") or {}).get("fell_back") == "1" or v.get("HY4_POOLED_PREFILL_FALLBACK")
               for v in got.values())


def retire_readings(lines):
    """A start that fell back, from its ranks' HY4_POOLED_PREFILL_RETIRE lines: each rank's outcome and readings, and
    whether the account of the earlier fallback starts holds. That account: a rank that read free memory right
    after its own retire could still be short (a peer still held the communicator's memory), while after every rank
    retired (the barrier) every rank has room. It holds when all eight ranks logged their readings, some rank was
    short of the bound before the barrier, and none after it; it is refuted when all eight logged them and either no
    rank was short before the barrier (a re-check at that point would not have refused) or some rank is still short
    after it (the memory does not come back by waiting); otherwise undetermined. None without retire lines."""
    got = {r: v.get("HY4_POOLED_PREFILL_RETIRE") for r, v in ((lines or {}).get("lines") or {}).items()}
    got = {r: v for r, v in got.items() if v}
    if not got:
        return None
    ranks, outcomes = {}, {}
    for r, v in sorted(got.items()):
        outcomes[r] = f"{v.get('outcome')}/{v.get('cause')}"
        num = {k: int(v[k]) for k in base.RETIRE_READINGS + ("cache_upper_bound",) if str(v.get(k, "")).lstrip("-").isdigit()}
        ranks[r] = num
    full = [r for r, n in ranks.items() if all(k in n for k in ("free_before_barrier", "free_after_barrier", "cache_upper_bound"))]
    early = sorted(r for r in full if ranks[r]["free_before_barrier"] < ranks[r]["cache_upper_bound"])
    late = sorted(r for r in full if ranks[r]["free_after_barrier"] < ranks[r]["cache_upper_bound"])
    if len(full) != base.RANKS:
        account = "undetermined"
    elif early and not late:
        account = "holds"
    else:
        account = "refuted"
    returned = [n["returned"] for n in ranks.values() if "returned" in n]
    return {"account": account, "short_before_barrier": early, "short_after_barrier": late, "outcomes": outcomes,
            "returned_min": min(returned, default=None), "returned_max": max(returned, default=None), "ranks": ranks}


def config_status(cfg, lines, rec, fit_bytes):
    """(status, problems, usable requests, communicator bytes per rank) of one configuration."""
    name, comm = cfg["name"], label_of(cfg["comm"])
    per_rank, labels = {}, {}
    for r, got in ((lines or {}).get("lines") or {}).items():
        ex = got.get("HY4_POOLED_PREFILL_EXCHANGE") or {}
        if "communicator_bytes" in ex:
            per_rank[r] = int(ex["communicator_bytes"])
            labels[r] = ex.get("comm_config")
    problems = [f"{name}: rank {r} exchange line names comm_config {v!r}, not {comm!r} (R4)"
                for r, v in sorted(labels.items()) if v != comm]
    if rec is None:
        if problems:
            return "INCOMPLETE", problems, {}, per_rank
        if (lines or {}).get("not_resident"):
            return "NOT_RESIDENT", [], {}, per_rank
        return "UNKNOWN", [f"{name}: no record and no NOT_RESIDENT refusal"], {}, per_rank
    arm = "FB" if fell_back(lines, rec) else "NPT"
    p, usable = base.requirements(arm, dict(rec, arm=arm) if rec.get("arm") == name else rec)
    problems += [x.replace(arm, name, 1) for x in p]
    if arm == "FB":
        return ("INCOMPLETE" if problems else "FELL_BACK"), problems, usable, per_rank
    if len(per_rank) != base.RANKS:
        problems.append(f"{name}: exchange lines on {len(per_rank)} of {base.RANKS} ranks (R4)")
    if problems:
        return "INCOMPLETE", problems, usable, per_rank
    return ("FIT" if max(per_rank.values()) <= fit_bytes else "OVER"), [], usable, per_rank


def judge(records, lines, configs):
    fit_bytes = int(configs["fit_bytes"])
    n0_problems, n0 = base.requirements("N0", records.get("N0"))
    problems = list(n0_problems)
    differences = []
    status, usable_by, comm_by, costs = {}, {"N0": n0}, {}, {}
    for cfg in configs["configs"]:
        name = cfg["name"]
        st, p, usable, per_rank = config_status(cfg, lines.get(name), records.get(name), fit_bytes)
        status[name] = st
        usable_by[name] = usable
        comm_by[name] = per_rank
        problems += p
        if st in ("FIT", "OVER"):
            costs[name] = base.cost(records.get(name))
    for arm, usable in usable_by.items():
        for (kind, prompt), rows in sorted(groups(usable).items()):
            rows.sort(key=lambda x: x[0])
            first = base.output(rows[0][1])
            for rnd, rq in rows[1:]:
                if base.output(rq) != first:
                    differences.append(f"C1 {arm}: {kind} {prompt} round {rnd} differs from round {rows[0][0]}")
    compared = {}
    for cfg in configs["configs"]:
        name, n = cfg["name"], 0
        for key, rq in sorted(usable_by[name].items()):
            if key in n0:
                n += 1
                if base.output(rq) != base.output(n0[key]):
                    differences.append(f"C3 {name}: {key[0]} {key[1]} round {key[2]} differs from N0")
        compared[name] = n
    expect = {c["name"] for c in configs["configs"] if c.get("expect") == "fallback"}
    normal = [c["name"] for c in configs["configs"] if c["name"] not in expect]
    fits = [n for n in normal if status[n] == "FIT"]
    priced = [n for n in fits if costs[n].get("k")]
    best = min(priced, key=lambda n: (costs[n]["k"]["median"], max(comm_by[n].values()))) if priced else None
    undecided = [n for n in normal if status[n] in ("INCOMPLETE", "UNKNOWN")]
    for n in sorted(expect):
        if status[n] != "FELL_BACK":
            problems.append(f"{n}: expects the fallback, {status[n]}")
    if differences or any(status[n] == "NOT_RESIDENT" for n in expect):
        verdict = "FAIL"
    elif n0_problems or any(status[n] != "FELL_BACK" for n in expect):
        verdict = "NO_RESULT"
    elif not normal:
        verdict = "PASS"
    elif best is not None:
        k = costs[best]["k"]["median"]
        verdict = "PASS" if k <= base.COST_OK else ("REVIEW" if k <= base.COST_STOP else "STOP")
    elif fits:
        verdict = "NO_RESULT"
    else:
        verdict = "NO_RESULT" if undecided else "STOP"
    per_config = {}
    for cfg in configs["configs"]:
        name = cfg["name"]
        refused = ((lines.get(name) or {}).get("not_resident") or {})
        back = [int(((v.get("HY4_POOLED_PREFILL_FALLBACK") or {}).get("short_max")) or 0)
                for v in ((lines.get(name) or {}).get("lines") or {}).values()]
        per_config[name] = {
            "comm": cfg["comm"], "status": status[name], "expect": cfg.get("expect"),
            "fallback_short_max": max(back, default=0) or None,
            "communicator_bytes_max": max(comm_by[name].values()) if comm_by[name] else None,
            "short_bytes_max": max((v["bound"] - v["free"] for v in refused.values()), default=None),
            "cost": costs.get(name), "retire": retire_readings(lines.get(name))}
    return {"verdict": verdict, "best": best, "configs": per_config, "differences": differences, "problems": problems,
            "compared": compared, "fit_bytes": fit_bytes, "latency": base.latency(records)}


def exit_code(v):
    return {"PASS": 0, "REVIEW": 0, "FAIL": 1, "NO_RESULT": 3, "STOP": 6}[v["verdict"]]


def selftest():
    configs = {"schema": CONFIGS_SCHEMA, "fit_bytes": 900_000_000,
               "configs": [{"name": "C1", "comm": "max_ctas=8"}, {"name": "C2", "comm": "max_ctas=4"},
                           {"name": "C3", "comm": "split_share=1"}]}

    def request(kind, prompt, rnd, n, pooled, pooled_items):
        ids = [hash((prompt, i)) % 1000 for i in range(n)]
        return {"kind": kind, "prompt": prompt, "round": rnd, "rank": 0, "status": 200, "tied": True, "retired": True,
                "ids": ids, "logprobs": [f"{i:08x}" for i in ids], "top": [[[i, "00000000"]] * base.TOP for i in ids],
                "odd_items": [], "pooled_waits": pooled, "pooled_items": pooled_items, "latency_s": 1.0}

    def record(arm, comm=None, exchange=30.0):
        pooled = arm != "N0"
        reqs = []
        for (kind, prompt), (rounds, n) in base.PLANNED.items():
            for rnd in range(1, rounds + 1):
                shares = pooled and kind == "busy" and prompt != "A2"
                reqs.append(request(kind, prompt, rnd, n, 1 if pooled and kind != "main" else 0, 5 if shares else 0))
        lines, steps = {}, {}
        for r in range(base.RANKS):
            if pooled:
                lines[str(r)] = {"HY4_POOLED_PREFILL": {"on": "1"},
                                 "HY4_POOLED_PREFILL_EXCHANGE": {"communicator_bytes": "400000000", "buffer_bytes": "25000000",
                                                                 "timing": "1", "comm_config": comm}}
            else:
                lines[str(r)] = {"HY4_POOLED_PREFILL": {"on": "0"}}
        if pooled:
            for ep in (10, 20):
                steps[str(ep)] = {"model_ms": [50.0, 80.0, 20.0], "missing": [],
                                  "ranks": {str(r): {"exchange_ms": exchange + r} for r in range(base.RANKS)}}
        return {"schema": base.SCHEMA, "arm": arm, "requests": reqs, "problems": [], "lines": lines, "pooled": steps}

    def lines_of(rec, refused=False):
        out = {"schema": "hy4-cp4-lines/1", "lines": copy.deepcopy(rec["lines"]) if rec else {}, "not_resident": {}}
        if refused:
            out["not_resident"] = {str(r): {"free": 52_967_440_384, "bound": 55_255_911_428} for r in range(base.RANKS)}
        return out

    def clean():
        records = {"N0": record("N0"), "C1": record("C1", "max_ctas=8", 40.0), "C2": record("C2", "max_ctas=4", 30.0)}
        lines = {n: lines_of(records[n]) for n in ("N0", "C1", "C2")}
        c3 = lines_of(None, refused=True)
        for r in range(base.RANKS):
            c3["lines"][str(r)] = {"HY4_POOLED_PREFILL": {"on": "1"}, "HY4_POOLED_PREFILL_EXCHANGE": {
                "communicator_bytes": "3305193468", "comm_config": "split_share=1"}}
        lines["C3"] = c3
        return records, lines

    records, lines = clean()
    v = judge(records, lines, configs)
    assert v["verdict"] == "PASS" and v["best"] == "C2", v
    assert v["configs"]["C3"]["status"] == "NOT_RESIDENT" and v["configs"]["C3"]["short_bytes_max"] == 2_288_471_044, v
    assert v["compared"] == {"C1": 59, "C2": 59, "C3": 0} and exit_code(v) == 0
    # A difference on one configuration fails the sweep.
    r, ln = clean()
    next(q for q in r["C1"]["requests"] if q["prompt"] == "X")["logprobs"][3] = "ffffffff"
    v = judge(r, ln, configs)
    assert v["verdict"] == "FAIL" and any(d.startswith("C1 C1") or d.startswith("C3 C1") for d in v["differences"]), v
    # Nothing fits.
    r, ln = clean()
    for n in ("C1", "C2"):
        del r[n]
        ln[n] = copy.deepcopy(ln["C3"])
        for x in ln[n]["lines"].values():
            x["HY4_POOLED_PREFILL_EXCHANGE"]["comm_config"] = next(c["comm"] for c in configs["configs"] if c["name"] == n)
    v = judge(r, ln, configs)
    assert v["verdict"] == "STOP" and v["best"] is None and exit_code(v) == 6, v
    # Fits, but too dear; or between two and three times.
    for exchange, want in ((70.0, "STOP"), (55.0, "REVIEW")):
        r, ln = clean()
        for n in ("C1", "C2"):
            for s in r[n]["pooled"].values():
                for x in s["ranks"].values():
                    x["exchange_ms"] = exchange
        assert judge(r, ln, configs)["verdict"] == want, want
    # An exchange line naming another configuration: that one is incomplete, the rest still decide.
    r, ln = clean()
    r["C1"]["lines"]["3"]["HY4_POOLED_PREFILL_EXCHANGE"]["comm_config"] = "default"
    ln["C1"] = lines_of(r["C1"])
    v = judge(r, ln, configs)
    assert v["configs"]["C1"]["status"] == "INCOMPLETE" and v["verdict"] == "PASS" and v["best"] == "C2", v
    # Too many bytes, though it started.
    r, ln = clean()
    for x in r["C2"]["lines"].values():
        x["HY4_POOLED_PREFILL_EXCHANGE"]["communicator_bytes"] = "950000000"
    ln["C2"] = lines_of(r["C2"])
    v = judge(r, ln, configs)
    assert v["configs"]["C2"]["status"] == "OVER" and v["best"] == "C1", v
    # No reference; an undecided configuration with nothing fitting.
    r, ln = clean()
    del r["N0"]
    assert judge(r, ln, configs)["verdict"] == "NO_RESULT"
    r, ln = clean()
    del r["C1"], r["C2"]
    ln["C1"], ln["C2"] = lines_of(None), copy.deepcopy(ln["C3"])
    for x in ln["C2"]["lines"].values():
        x["HY4_POOLED_PREFILL_EXCHANGE"]["comm_config"] = "max_ctas=4"
    v = judge(r, ln, configs)
    assert v["configs"]["C1"]["status"] == "UNKNOWN" and v["verdict"] == "NO_RESULT", v
    # A binary that falls back: a configuration without room is FELL_BACK, compared with N0, never the best.
    def fell_back_record(name, comm):
        rec = record("N0")
        rec["arm"] = name
        rec["lines"] = {str(r): {"HY4_POOLED_PREFILL": {"on": "0", "fell_back": "1"},
                                 "HY4_POOLED_PREFILL_EXCHANGE": {"communicator_bytes": "3305193468", "timing": "1",
                                                                 "comm_config": comm},
                                 "HY4_POOLED_PREFILL_FALLBACK": {"short_bytes": "2288471044", "short_max": "2288471044"},
                                 "HY4_POOLED_PREFILL_RETIRE": retire_line(r, "continue", "fits", early=r % 2 == 0)}
                        for r in range(base.RANKS)}
        return rec

    def retire_line(r, outcome, cause, early=False, late=False):
        # Bytes of the second fallback start: free before the retire, the bound, what came back by the barrier.
        before, bound = 52_967_440_384, 55_255_911_428
        first = before + (1_000_000_000 if early else 3_000_000_000 + r)
        after = before + (2_000_000_000 if late else 3_024_093_184 + r)
        return {"outcome": outcome, "cause": cause, "free_before_retire": str(before), "free_before_barrier": str(first),
                "free_after_barrier": str(after), "returned": str(after - before),
                "global_short": str(max(0, bound - min(before + 2_000_000_000, after)) if late else 0),
                "cache_upper_bound": str(bound)}
    r, ln = clean()
    r["C3"] = fell_back_record("C3", "split_share=1")
    ln["C3"] = lines_of(r["C3"])
    v = judge(r, ln, configs)
    assert v["verdict"] == "PASS" and v["best"] == "C2" and v["configs"]["C3"]["status"] == "FELL_BACK", v
    assert v["compared"]["C3"] == 59 and v["configs"]["C3"]["fallback_short_max"] == 2_288_471_044, v
    next(q for q in r["C3"]["requests"] if q["prompt"] == "M")["ids"][0] += 1
    assert judge(r, ln, configs)["verdict"] == "FAIL"
    # The fallback check: the binary's own configuration (fixed) fits, NCCL's defaults (default) fall back.
    fb_configs = {"schema": CONFIGS_SCHEMA, "fit_bytes": 900_000_000,
                  "configs": [{"name": "C0", "comm": "fixed"}, {"name": "F1", "comm": "default", "expect": "fallback"}]}
    only_fb = dict(fb_configs, configs=fb_configs["configs"][1:])

    def fb_clean():
        rec = {"N0": record("N0"), "C0": record("C0", FIXED_LABEL, 30.0), "F1": fell_back_record("F1", "default")}
        return rec, {n: lines_of(rec[n]) for n in rec}
    r, ln = fb_clean()
    v = judge(r, ln, fb_configs)
    assert v["verdict"] == "PASS" and v["best"] == "C0" and v["configs"]["F1"]["status"] == "FELL_BACK", v
    # The account of the earlier fallback starts: even ranks were short before the barrier, none after it.
    ret = v["configs"]["F1"]["retire"]
    assert ret["account"] == "holds" and ret["short_before_barrier"] == ["0", "2", "4", "6"], ret
    assert ret["short_after_barrier"] == [] and ret["returned_min"] == 3_024_093_184, ret
    assert v["configs"]["C0"]["retire"] is None, v
    # No rank short before the barrier: the account is refuted, the check still passes.
    r, ln = fb_clean()
    for k, x in r["F1"]["lines"].items():
        x["HY4_POOLED_PREFILL_RETIRE"] = retire_line(int(k), "continue", "fits")
    ln["F1"] = lines_of(r["F1"])
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "PASS" and v["configs"]["F1"]["retire"]["account"] == "refuted", v
    # Rank 3 still short after the barrier: every rank refused (NOT_RESIDENT), the check fails, the account is refuted.
    r, ln = fb_clean()
    del r["F1"]
    ln["F1"] = lines_of(None, refused=True)
    ln["F1"]["lines"] = {str(k): {"HY4_POOLED_PREFILL_RETIRE": retire_line(k, "refuse", "short", early=True, late=k == 3)}
                         for k in range(base.RANKS)}
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "FAIL" and v["configs"]["F1"]["status"] == "NOT_RESIDENT", v
    assert v["configs"]["F1"]["retire"]["account"] == "refuted" and v["configs"]["F1"]["retire"]["short_after_barrier"] == ["3"], v
    # A rank without its retire line: the start is incomplete, the account undetermined.
    r, ln = fb_clean()
    del r["F1"]["lines"]["6"]["HY4_POOLED_PREFILL_RETIRE"]
    ln["F1"] = lines_of(r["F1"])
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "NO_RESULT" and v["configs"]["F1"]["status"] == "INCOMPLETE", v
    assert v["configs"]["F1"]["retire"]["account"] == "undetermined", v
    # A timeout: no record, no refusal: unknown.
    r, ln = fb_clean()
    del r["F1"]
    ln["F1"] = lines_of(None)
    ln["F1"]["lines"] = {str(k): {"HY4_POOLED_PREFILL_RETIRE": {"outcome": "timeout" if k == 0 else "refuse",
                                                                "cause": "retired_timeout" if k == 0 else "rank0_failed"}}
                         for k in range(base.RANKS)}
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "NO_RESULT" and v["configs"]["F1"]["status"] == "UNKNOWN", v
    assert v["configs"]["F1"]["retire"]["outcomes"]["0"] == "timeout/retired_timeout", v
    r, ln = fb_clean()
    assert judge(r, ln, only_fb)["verdict"] == "PASS"
    # The fallback refused the start; did not happen (it fit); its outputs differ; its line names another comm.
    r, ln = fb_clean()
    del r["F1"]
    ln["F1"] = lines_of(None, refused=True)
    assert judge(r, ln, only_fb)["verdict"] == "FAIL"
    r, ln = fb_clean()
    r["F1"] = record("F1", "default", 30.0)
    ln["F1"] = lines_of(r["F1"])
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "NO_RESULT" and v["configs"]["F1"]["status"] == "FIT", v
    r, ln = fb_clean()
    next(q for q in r["F1"]["requests"] if q["prompt"] == "X")["logprobs"][0] = "ffffffff"
    assert judge(r, ln, only_fb)["verdict"] == "FAIL"
    r, ln = fb_clean()
    r["F1"]["lines"]["4"]["HY4_POOLED_PREFILL_EXCHANGE"]["comm_config"] = "max_ctas=4"
    ln["F1"] = lines_of(r["F1"])
    v = judge(r, ln, only_fb)
    assert v["verdict"] == "NO_RESULT" and v["configs"]["F1"]["status"] == "INCOMPLETE", v
    # The run directory form.
    with tempfile.TemporaryDirectory() as d:
        records, lines = clean()
        for arm in ("N0", "C1", "C2", "C3"):
            Path(d, arm).mkdir()
            if arm in records:
                Path(d, arm, "record.json").write_text(json.dumps(records[arm]))
            Path(d, arm, "lines.json").write_text(json.dumps(lines[arm]))
        Path(d, "configs.json").write_text(json.dumps(configs))
        assert main([d, "--configs", str(Path(d, "configs.json"))]) == 0
        assert json.loads(Path(d, "cp4s-verdict.json").read_text())["verdict"] == "PASS"
        assert main([d, "--configs", str(Path(d, "configs.json")), "--rehearsal"]) == 0
        assert json.loads(Path(d, "cp4s-verdict.json").read_text())["verdict"] == "MOCK_PASS"
    print("CP4S_GATE_SELFTEST OK")
    return 0


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    if len(argv) < 3 or argv[1] != "--configs":
        print("usage: cp4s_gate.py OUT --configs CONFIGS [--rehearsal] | --selftest", file=sys.stderr)
        return 2
    out, configs = Path(argv[0]), load(argv[2])
    if not configs or configs.get("schema") != CONFIGS_SCHEMA:
        print("cp4s_gate: the configurations file is missing or of another schema", file=sys.stderr)
        return 2
    arms = ["N0"] + [c["name"] for c in configs["configs"]]
    records = {a: load(out / a / "record.json") for a in arms}
    lines = {a: load(out / a / "lines.json") for a in arms}
    v = judge(records, lines, configs)
    if "--rehearsal" in argv:
        v["verdict"] = "MOCK_" + v["verdict"]
    v["schema"] = SCHEMA
    (out / "cp4s-verdict.json").write_text(json.dumps(v, indent=1, sort_keys=True))
    summary = {n: (c["status"], c["communicator_bytes_max"], (c["cost"] or {}).get("k", {}).get("median"))
               for n, c in v["configs"].items()}
    for n, c in v["configs"].items():
        if c.get("retire"):
            ret = c["retire"]
            print(f"CP4S_RETIRE {n} account={ret['account']} short_before_barrier={ret['short_before_barrier']} "
                  f"short_after_barrier={ret['short_after_barrier']} returned={ret['returned_min']}..{ret['returned_max']} "
                  f"outcomes={sorted(set(ret['outcomes'].values()))}")
    print(f"CP4S_VERDICT {v['verdict']} best={v['best']} configs={summary} compared={v['compared']} "
          f"differences={len(v['differences'])} problems={len(v['problems'])} {v['problems'][:3]}")
    return exit_code(dict(v, verdict=v["verdict"].removeprefix("MOCK_")))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
