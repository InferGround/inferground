#!/usr/bin/env python3
"""cpx_gate.py -- the judge of Hy4's one-layer context-parallel exchange measurement (cpx_bench.py, scripts/hy4/cpx1.sh).

Criteria, fixed before any data:
  Per shape, kind (full / shared) and mode, an iteration's value is the slowest rank's (the step waits for it) and the
  statistic is the median over iterations (p90 reported).
    chunk        = median(chunk_alone)            the all-gather, counted as fully exposed (no hiding assumed)
    chunk_busy   = median(chunk_gemm)             the all-gather while a GEMM competes for the SMs
    prefix_cost  = max(0, median(prefix_gemm) - median(gemm_alone))   what the broadcast adds to a layer it overlaps
                   (0 when the shape has no prefix)
  Extrapolated to one prompt step of Hy4's 78 layers (21 full, 57 shared):
    step_ms      = 21 * (chunk + prefix_cost)[full]      + 57 * (chunk + prefix_cost)[shared]
    step_busy_ms = 21 * (chunk_busy + prefix_cost)[full] + 57 * (chunk_busy + prefix_cost)[shared]
    row_us       = step_ms * 1000 / rows a member
  A shape is STOP when step_ms > 40 or row_us > 20 (the replay's gain drops under 7 %); REVIEW when step_ms > 2.5 (the
  price the ledger gave context parallelism) or step_busy_ms > 40 (the gain is to be estimated again with the measured
  cost); GO otherwise. The verdict is the worst shape's (STOP over REVIEW over GO).
  NO_RESULT (no verdict) when: the schema, world (8) or shape list differ; a shape's received bytes were wrong; a mode
  is missing, has another count than `iters`, or a sample that is not a finite positive number; or, on GPUs, a shape's
  gemm_alone median is outside 0.75-3.0 ms (the stand-in compute is not the size it is meant to be).
  A rehearsal (mock) result is judged the same way and printed with a MOCK_ prefix: its numbers mean nothing.
Exit: 0 GO, 1 STOP, 3 NO_RESULT, 5 REVIEW, 2 usage.

Usage: cpx_gate.py judge RESULTS.json [--out VERDICT.json]
       cpx_gate.py selftest
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import math
import statistics
import sys

WORLD = 8
FULL_LAYERS = 21
SHARED_LAYERS = 57
SHAPES = [("A2", 2, 1120, 6720), ("A4", 4, 560, 6720), ("A8", 8, 280, 6720),
          ("W4", 4, 2048, 0), ("W8", 8, 1024, 0), ("H2", 2, 2240, 3712)]
KINDS = ("full", "shared")
STOP_STEP_MS = 40.0
STOP_ROW_US = 20.0
REVIEW_STEP_MS = 2.5
GEMM_RANGE_MS = (0.75, 3.0)
EXIT = {"GO": 0, "STOP": 1, "NO_RESULT": 3, "REVIEW": 5}
RANK = {"GO": 0, "REVIEW": 1, "STOP": 2}


def slowest(samples):
    return [max(row) for row in samples]


def p90(values):
    s = sorted(values)
    return s[min(len(s) - 1, int(math.ceil(0.9 * len(s))) - 1)]


def modes_wanted(prefix):
    base = ["chunk_alone", "gemm_alone", "chunk_gemm"]
    return base + (["prefix_alone", "prefix_gemm"] if prefix else [])


def validate(res):
    problems = []
    if res.get("schema") != "hy4-cpx1/1":
        problems.append(f"schema {res.get('schema')!r}")
    if res.get("world") != WORLD:
        problems.append(f"world {res.get('world')!r}")
    iters = res.get("iters")
    if not isinstance(iters, int) or iters < 1:
        problems.append(f"iters {iters!r}")
        return problems
    cases = res.get("cases") or []
    got = [(c.get("name"), c.get("g"), c.get("rows"), c.get("prefix")) for c in cases]
    if got != SHAPES:
        problems.append(f"shapes {got} differ from {SHAPES}")
        return problems
    for c in cases:
        for kind in KINDS:
            k = (c.get("kinds") or {}).get(kind)
            if not k:
                problems.append(f"{c['name']}/{kind}: missing")
                continue
            if k.get("check") != "ok":
                problems.append(f"{c['name']}/{kind}: received bytes: {k.get('check')}")
            modes = k.get("modes") or {}
            for mode in modes_wanted(c["prefix"]):
                rows = modes.get(mode)
                if rows is None:
                    problems.append(f"{c['name']}/{kind}/{mode}: missing")
                    continue
                if len(rows) != iters:
                    problems.append(f"{c['name']}/{kind}/{mode}: {len(rows)} iterations, want {iters}")
                    continue
                bad = [r for r in rows if not isinstance(r, list) or len(r) != WORLD
                       or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in r)]
                if bad:
                    problems.append(f"{c['name']}/{kind}/{mode}: {len(bad)} iterations without {WORLD} positive samples")
            if res.get("mode") == "gpu" and "gemm_alone" in modes and len(modes["gemm_alone"]) == iters:
                try:
                    g = statistics.median(slowest(modes["gemm_alone"]))
                except (TypeError, ValueError):
                    continue
                if not GEMM_RANGE_MS[0] <= g <= GEMM_RANGE_MS[1]:
                    problems.append(f"{c['name']}/{kind}: gemm_alone median {g:.3f} ms outside {GEMM_RANGE_MS}")
    return problems


def judge(res):
    problems = validate(res)
    out = {"schema": "hy4-cpx1-verdict/1", "rehearsal": bool(res.get("rehearsal")), "problems": problems,
           "criteria": {"stop_step_ms": STOP_STEP_MS, "stop_row_us": STOP_ROW_US, "review_step_ms": REVIEW_STEP_MS,
                        "layers": {"full": FULL_LAYERS, "shared": SHARED_LAYERS}}, "shapes": []}
    if problems:
        out["verdict"] = "NO_RESULT"
        return out
    worst = "GO"
    for c in res["cases"]:
        per = {}
        for kind in KINDS:
            m = c["kinds"][kind]["modes"]
            chunk_s = slowest(m["chunk_alone"])
            busy_s = slowest(m["chunk_gemm"])
            gemm_s = slowest(m["gemm_alone"])
            d = {
                "chunk_ms": statistics.median(chunk_s), "chunk_p90_ms": p90(chunk_s),
                "chunk_busy_ms": statistics.median(busy_s), "chunk_busy_p90_ms": p90(busy_s),
                "gemm_ms": statistics.median(gemm_s),
                "prefix_ms": 0.0, "prefix_p90_ms": 0.0, "prefix_cost_ms": 0.0,
            }
            kb = c["kinds"][kind]
            d["chunk_gbps"] = c["g"] * kb["chunk_bytes_per_member"] / (d["chunk_ms"] * 1e6)
            if c["prefix"]:
                pre_s = slowest(m["prefix_alone"])
                d["prefix_ms"] = statistics.median(pre_s)
                d["prefix_p90_ms"] = p90(pre_s)
                d["prefix_gbps"] = kb["prefix_bytes"] / (d["prefix_ms"] * 1e6)
                d["prefix_cost_ms"] = max(0.0, statistics.median(slowest(m["prefix_gemm"])) - d["gemm_ms"])
            per[kind] = d
        layers = {"full": FULL_LAYERS, "shared": SHARED_LAYERS}
        step = sum(layers[k] * (per[k]["chunk_ms"] + per[k]["prefix_cost_ms"]) for k in KINDS)
        busy = sum(layers[k] * (per[k]["chunk_busy_ms"] + per[k]["prefix_cost_ms"]) for k in KINDS)
        row_us = step * 1000.0 / c["rows"]
        if step > STOP_STEP_MS or row_us > STOP_ROW_US:
            v = "STOP"
        elif step > REVIEW_STEP_MS or busy > STOP_STEP_MS:
            v = "REVIEW"
        else:
            v = "GO"
        if RANK[v] > RANK[worst]:
            worst = v
        out["shapes"].append({"name": c["name"], "g": c["g"], "rows": c["rows"], "prefix": c["prefix"],
                              "step_ms": round(step, 3), "step_busy_ms": round(busy, 3), "row_us": round(row_us, 3),
                              "verdict": v, "kinds": {k: {x: round(y, 4) for x, y in per[k].items()} for k in KINDS}})
    out["verdict"] = worst
    return out


def line(v):
    tag = ("MOCK_" if v["rehearsal"] else "") + v["verdict"]
    if v["verdict"] == "NO_RESULT":
        return f"CPX1_VERDICT {tag} problems={v['problems'][:5]}"
    worst = max(v["shapes"], key=lambda s: s["step_ms"])
    return (f"CPX1_VERDICT {tag} worst step {worst['step_ms']:.2f} ms ({worst['name']}, busy {worst['step_busy_ms']:.2f}"
            f" ms, {worst['row_us']:.2f} us/row) shapes " + " ".join(f"{s['name']}={s['verdict']}" for s in v["shapes"]))


# --- selftest -------------------------------------------------------------------------------------------------------

def synthetic(chunk=0.01, busy=None, prefix=0.05, gemm=1.5, overlap_extra=0.0, iters=20, mode="gpu"):
    busy = chunk if busy is None else busy
    cases = []
    for name, g, rows, pre in SHAPES:
        kinds = {}
        for kind in KINDS:
            rb = 576 + (132 if kind == "full" else 0)
            m = {"chunk_alone": [[chunk] * WORLD for _ in range(iters)],
                 "gemm_alone": [[gemm] * WORLD for _ in range(iters)],
                 "chunk_gemm": [[busy] * WORLD for _ in range(iters)]}
            if pre:
                m["prefix_alone"] = [[prefix] * WORLD for _ in range(iters)]
                m["prefix_gemm"] = [[gemm + overlap_extra] * WORLD for _ in range(iters)]
            kinds[kind] = {"row_bytes": rb, "chunk_bytes_per_member": rows * rb, "prefix_bytes": pre * rb,
                           "check": "ok", "modes": m}
        cases.append({"name": name, "g": g, "rows": rows, "prefix": pre, "kinds": kinds})
    return {"schema": "hy4-cpx1/1", "mode": mode, "rehearsal": mode == "mock", "world": WORLD, "iters": iters,
            "cases": cases}


def selftest():
    fails = []

    def want(label, res, verdict, shape=None, shape_verdict=None):
        v = judge(res)
        if v["verdict"] != verdict:
            fails.append(f"{label}: got {v['verdict']} want {verdict} ({v['problems'][:3]})")
        if shape:
            s = [x for x in v["shapes"] if x["name"] == shape]
            if not s or s[0]["verdict"] != shape_verdict:
                fails.append(f"{label}: shape {shape} {s[0]['verdict'] if s else None} want {shape_verdict}")
        line(v)
        return v

    v = want("small", synthetic(chunk=0.01), "GO")
    if abs(v["shapes"][0]["step_ms"] - 0.78) > 1e-6:
        fails.append(f"small: step {v['shapes'][0]['step_ms']} want 0.78")
    want("review-step", synthetic(chunk=0.05), "REVIEW")
    want("review-busy", synthetic(chunk=0.01, busy=0.6), "REVIEW")
    want("stop-step", synthetic(chunk=0.6), "STOP")
    # 0.33 ms a layer: 25.7 ms a step, under 40 ms, but 25 us a row on W8 (1,024 rows) and 92 us on A8 (280 rows).
    want("stop-row", synthetic(chunk=0.33), "STOP", "W8", "STOP")
    # The broadcast's cost only counts what it adds to the GEMM: 0.03 ms over a 1.5 ms GEMM (not its 0.5 ms alone),
    # so 78 * (0.01 + 0.03) = 3.12 ms on the shapes with a prefix and 0.78 ms on those without.
    v = want("prefix-cost", synthetic(chunk=0.01, prefix=0.5, overlap_extra=0.03), "REVIEW", "W4", "GO")
    a2 = [x for x in v["shapes"] if x["name"] == "A2"][0]
    if abs(a2["step_ms"] - 78 * 0.04) > 1e-6:
        fails.append(f"prefix-cost: A2 step {a2['step_ms']} want {78 * 0.04}")
    # An overlap faster than the GEMM alone is no cost (not a gain).
    v = want("prefix-negative", synthetic(chunk=0.01, overlap_extra=-0.1), "GO")
    res = synthetic()
    res["cases"][2]["kinds"]["full"]["check"] = "1 ranks received wrong bytes"
    want("bad-bytes", res, "NO_RESULT")
    res = synthetic()
    del res["cases"][0]["kinds"]["shared"]["modes"]["prefix_gemm"]
    want("missing-mode", res, "NO_RESULT")
    res = synthetic()
    res["cases"][1]["kinds"]["full"]["modes"]["chunk_alone"].pop()
    want("short", res, "NO_RESULT")
    res = synthetic()
    res["cases"][1]["kinds"]["full"]["modes"]["chunk_alone"][3][2] = float("nan")
    want("nan", res, "NO_RESULT")
    res = synthetic()
    res["cases"][4]["kinds"]["shared"]["modes"]["chunk_gemm"][0] = [0.1] * 7
    want("ranks", res, "NO_RESULT")
    want("gemm-size", synthetic(gemm=0.2), "NO_RESULT")
    want("gemm-size-mock", synthetic(gemm=0.2, mode="mock"), "GO")
    res = synthetic()
    res["cases"] = res["cases"][:5]
    want("shapes", res, "NO_RESULT")
    res = synthetic()
    res["world"] = 4
    want("world", res, "NO_RESULT")
    if fails:
        print("CPX1_GATE_SELFTEST FAIL")
        for f in fails:
            print("  " + f)
        return 1
    print("CPX1_GATE_SELFTEST OK")
    return 0


def main(argv):
    if len(argv) >= 2 and argv[1] == "selftest":
        return selftest()
    if len(argv) >= 3 and argv[1] == "judge":
        out = None
        if len(argv) == 5 and argv[3] == "--out":
            out = argv[4]
        elif len(argv) != 3:
            print(__doc__.split("Usage:")[1].split("English")[0], file=sys.stderr)
            return 2
        try:
            with open(argv[2]) as f:
                res = json.load(f)
        except (OSError, ValueError) as e:
            v = {"schema": "hy4-cpx1-verdict/1", "rehearsal": False, "verdict": "NO_RESULT",
                 "problems": [f"results unreadable: {e}"], "shapes": []}
        else:
            v = judge(res)
        if out:
            with open(out, "w") as f:
                json.dump(v, f, indent=1)
        print(line(v))
        return EXIT[v["verdict"]]
    print(__doc__.split("Usage:")[1].split("English")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
