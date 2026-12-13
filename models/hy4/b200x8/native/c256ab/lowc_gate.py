"""Criteria of Hy4's low-concurrency non-regression comparison (scripts/hy4/c256ab.sh with C256AB_PROFILE=lowc), fixed
before any data.

The same two arms as the C256 comparison (c256ab_gate.py): A and B, each a binary (sha256 pinned) and the [scheduler]
switches set to true on it. Batch 1: A is the candidate as served (every switch off), B the same binary with
static_sparse_decode, share_qkv_gate_quant and ihc_hpc all true. The backlog measurement uses the same criteria with other arms: A the default-on candidate as served (backlog
4,096), B the same binary with the setting [scheduler] speculative_backlog_tokens = 8192.
One lease runs four server starts of the release
form in the lease's order (ABBA or BAAB); on each start testkit runs perf.latency: C1 (32 requests), C16 (256) and C64
(512), 256 output tokens each, testkit's own untimed warmup round at the level's concurrency, then its cache flush
and a 1 s pause before the timed round. Two leases, one of each order, are merged: four adjacent A/B pairs.

Run requirements (a run that misses one is invalid):
  V1 testkit's result for the run: suite verdict PASS, guard ok (a run the host or a stall limited does not time the
     engine), exactly the three cases perf.latency.c1 / .c16 / .c64, each PASS;
  V2 per level: requests and ok equal to the level's count, warmup_ok equal to warmup_requests equal to the level's
     concurrency, flush /flush_cache, output_tok_per_s and the TPOT p50 positive;
  V3 the switch lines of all eight ranks, as c256ab_gate.py V3;
  V4 the run's arm, binary sha256, switches and settings (numeric [scheduler] values) equal to the lease's arm
     definition, and when the definition carries the arm's print-config backlog (backlog_tokens), the backlog the
     server's start line (HY4_KV_POOL) reports equals it.
Lease: OK when its order is ABBA or BAAB and all four runs are valid; else NO_RESULT (the lease is rerun).
Merge (two OK leases, one ABBA and one BAAB, with the same arm definitions; else NO_RESULT). Six checks, one for
each level (C1, C16, C64) and metric (output tok/s; TPOT p50):
  R      = the median of the four adjacent pairs' ratios B/A;
  eps    = A's own spread at that level and metric over its four runs: (max - min) / mean;
  delta  = max(2.0 %, eps). Basis: C256's run-to-run noise is about 1.5 % (the C256 stop line is 2 %), and the
           comparison's own baseline noise in the same job is the other bound (non-regression rule of 2026-12-06:
           same job, old against new, delta registered with its basis).
  A check regresses when R < 1 - delta (output tok/s) or R > 1 + delta (TPOT p50); it cannot be judged when
  eps > 5.0 % (the baseline itself too noisy).
  Verdict: FAIL when any check regresses; else NO_RESULT when any check cannot be judged; else PASS.
Reported, never judged: the mean ratios B/A, the TTFT p50 / p90 ratios B/A, each lease's ratios, every run's values.
Outputs are not compared: ihc_hpc changes the numerics (its own gates are the bitwise, batch-invariance, lossless and
accuracy jobs).
Under rehearsal (MOCK) the verdicts are MOCK_PASS / MOCK_FAIL / MOCK_NO_RESULT and the lease's MOCK_OK.

Usage: lowc_gate.py --selftest
       lowc_gate.py switches CONTROL_DIR --out FILE     the switch lines of a run's actor logs
       lowc_gate.py lease OUT [--rehearsal]             one lease's runs -> OUT/lowc-lease.json
       lowc_gate.py merge OUT1 OUT2 --out FILE [--rehearsal]
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c256ab_gate import LINE, ORDERS, RANKS, load, switch_lines  # noqa: E402

LEASE_SCHEMA = "hy4-lowc-lease/1"
MERGE_SCHEMA = "hy4-lowc-merge/1"
LEVELS = {"c1": (1, 32), "c16": (16, 256), "c64": (64, 512)}   # level: (concurrency, timed requests)
METRICS = {"tok_s": "higher", "tpot_p50": "lower"}
DELTA_MIN = 0.02
EPS_MAX = 0.05


def check_run(run_dir, slot, arm, definition):
    """One run: (record, problems)."""
    d = Path(run_dir)
    problems = []
    meta = load(d / "run.json")
    if "_error" in meta:
        return {"slot": slot, "arm": arm}, [meta["_error"]]
    if meta.get("arm") != arm or meta.get("slot") != slot:
        problems.append(f"V4 run.json says slot {meta.get('slot')} arm {meta.get('arm')}")
    if meta.get("bin_sha256") != definition["bin_sha256"]:
        problems.append("V4 binary sha256 differs from the arm's definition")
    if sorted(meta.get("switches", [])) != sorted(definition["switches"]):
        problems.append(f"V4 switches {meta.get('switches')} are not the arm's {definition['switches']}")
    if (meta.get("settings") or {}) != (definition.get("settings") or {}):
        problems.append(f"V4 settings {meta.get('settings')} are not the arm's {definition.get('settings')}")
    want, got = definition.get("backlog_tokens"), (meta.get("served") or {}).get("backlog_tokens")
    if want is not None and got != want:
        problems.append(f"V4 the server's start line reports backlog_tokens {got}, the arm's print-config {want}")
    rec = {"slot": slot, "arm": arm, "ready_s": meta.get("ready_s"), "testkit_rc": meta.get("testkit_rc"), "levels": {}}
    res = load(d / "testkit" / "result.json")
    if "_error" in res:
        return rec, problems + ["V1 " + res["_error"]]
    if res.get("verdict") != "PASS":
        problems.append(f"V1 suite verdict {res.get('verdict')}")
    guard = (res.get("guard") or {}).get("guard")
    rec["guard"] = guard
    if guard != "ok":
        problems.append(f"V1 guard {guard} (client CPU max {(res.get('guard') or {}).get('client_cpu_max_pct')} %)")
    cases = {c.get("id"): c for c in res.get("cases", [])}
    want_ids = {f"perf.latency.{lv}" for lv in LEVELS}
    if set(cases) != want_ids:
        problems.append(f"V1 cases {sorted(cases)}")
    for lv, (conc, n) in LEVELS.items():
        c = cases.get(f"perf.latency.{lv}")
        if c is None:
            continue
        if c.get("verdict") != "PASS":
            problems.append(f"V1 perf.latency.{lv} {c.get('verdict')}: {c.get('reason', '')}")
        m = c.get("metrics") or {}
        for key, want in (("requests", n), ("ok", n), ("warmup_requests", conc), ("warmup_ok", conc),
                          ("flush", "/flush_cache")):
            if m.get(key) != want:
                problems.append(f"V2 {lv} {key} {m.get(key)} (wanted {want})")
        tps = m.get("output_tok_per_s")
        tpot = (m.get("tpot_s") or {}).get("p50")
        for key, v in (("output_tok_per_s", tps), ("tpot p50", tpot)):
            if not isinstance(v, (int, float)) or v <= 0:
                problems.append(f"V2 {lv} {key} {v}")
        rec["levels"][lv] = {"tok_s": tps, "tpot_p50": tpot, "elapsed_s": m.get("elapsed_s"),
                             "ttft_p50": (m.get("ttft_s") or {}).get("p50"),
                             "ttft_p90": (m.get("ttft_s") or {}).get("p90")}
    if definition.get("keys"):
        lines = load(d / "switches.json")
        if "_error" in lines:
            problems.append("V3 " + lines["_error"])
        else:
            for r in range(RANKS):
                seen = lines.get(str(r), {})
                for key in definition["keys"]:
                    want = "1" if key in definition["switches"] else "0"
                    if seen.get(LINE[key]) != want:
                        problems.append(f"V3 rank {r} {LINE[key]} on={seen.get(LINE[key])} (wanted {want})")
    return rec, problems


def judge_lease(out, rehearsal=False):
    out = Path(out)
    arms = load(out / "arms.json")
    problems, records = [], []
    if "_error" in arms:
        problems.append(arms["_error"])
        order = ""
    else:
        order = "".join(arms.get("order", []))
        if order not in ORDERS:
            problems.append(f"order {order!r} is neither ABBA nor BAAB")
        else:
            for i, arm in enumerate(ORDERS[order], 1):
                slot = f"r{i}"
                rec, p = check_run(out / "runs" / f"{slot}-{arm}", slot, arm, arms["arms"][arm])
                rec["problems"] = p
                records.append(rec)
                problems += [f"{slot}-{arm}: {x}" for x in p]
    ok = not problems
    v = ("MOCK_" if rehearsal else "") + ("OK" if ok else "NO_RESULT")
    summary = summarise(records) if ok else None
    result = {"schema": LEASE_SCHEMA, "verdict": v, "order": order, "arms": arms.get("arms"), "runs": records,
              "problems": problems, "summary": summary, "rehearsal": rehearsal}
    (out / "lowc-lease.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    short = " ".join(f"{lv} tok/s {summary[lv]['tok_s']['median_pair']:.4f} tpot {summary[lv]['tpot_p50']['median_pair']:.4f}"
                     for lv in LEVELS) if summary else ""
    print(f"LOWC_LEASE {v} order={order} {short} problems={len(problems)} {problems[:4]}")
    return result


def pair_ratios(records, lv, key):
    """The adjacent pairs' ratios B/A (records in slot order; ABBA / BAAB pair slots (1, 2) and (3, 4))."""
    out = []
    for i in range(0, len(records) - 1, 2):
        x, y = records[i], records[i + 1]
        a, b = (x, y) if x["arm"] == "A" else (y, x)
        out.append(b["levels"][lv][key] / a["levels"][lv][key])
    return out


def summarise(records, pairs_override=None):
    """Per level and metric: the pairs' median ratio, the mean ratio, A's spread; TTFT ratios reported."""
    s = {}
    for lv in LEVELS:
        s[lv] = {}
        by = {a: [r["levels"][lv] for r in records if r["arm"] == a] for a in ("A", "B")}
        for key in list(METRICS) + ["ttft_p50", "ttft_p90"]:
            va = [x[key] for x in by["A"] if isinstance(x.get(key), (int, float))]
            vb = [x[key] for x in by["B"] if isinstance(x.get(key), (int, float))]
            entry = {"A": va, "B": vb, "mean_ratio": round(statistics.fmean(vb) / statistics.fmean(va), 5) if va and vb else None}
            if key in METRICS:
                pairs = pairs_override[lv][key] if pairs_override else pair_ratios(records, lv, key)
                entry["pairs"] = [round(p, 5) for p in pairs]
                entry["median_pair"] = round(statistics.median(pairs), 5)
                entry["eps_a"] = round((max(va) - min(va)) / statistics.fmean(va), 5)
            s[lv][key] = entry
    return s


def decide(summary):
    """The six checks: (verdict, checks)."""
    checks, fail, unjudged = [], False, False
    for lv in LEVELS:
        for key, better in METRICS.items():
            e = summary[lv][key]
            delta = max(DELTA_MIN, e["eps_a"])
            r = e["median_pair"]
            regress = r < 1 - delta if better == "higher" else r > 1 + delta
            state = "noisy" if e["eps_a"] > EPS_MAX else ("regress" if regress else "ok")
            checks.append({"level": lv, "metric": key, "median_pair": r, "eps_a": e["eps_a"], "delta": round(delta, 5),
                           "state": state})
            fail |= state == "regress"
            unjudged |= state == "noisy"
    return ("FAIL" if fail else "NO_RESULT" if unjudged else "PASS"), checks


def merge(out1, out2, dest, rehearsal=False):
    problems, leases = [], []
    for o in (out1, out2):
        lease = judge_lease(o, rehearsal)
        leases.append(lease)
        if not lease["verdict"].endswith("OK"):
            problems.append(f"{o}: lease {lease['verdict']}")
    orders = sorted(x["order"] for x in leases)
    if orders != ["ABBA", "BAAB"]:
        problems.append(f"orders {orders} (one ABBA and one BAAB wanted)")
    if leases[0].get("arms") != leases[1].get("arms"):
        problems.append("the two leases' arm definitions differ")
    summary, checks = None, []
    if not problems:
        records = [r for x in leases for r in x["runs"]]
        pairs = {lv: {k: [p for x in leases for p in pair_ratios(x["runs"], lv, k)] for k in METRICS} for lv in LEVELS}
        summary = summarise(records, pairs)
        verdict, checks = decide(summary)
    else:
        verdict = "NO_RESULT"
    verdict = ("MOCK_" if rehearsal else "") + verdict
    result = {"schema": MERGE_SCHEMA, "verdict": verdict, "delta_min": DELTA_MIN, "eps_max": EPS_MAX,
              "leases": [str(out1), str(out2)], "arms": leases[0].get("arms"), "problems": problems,
              "checks": checks, "summary": summary, "rehearsal": rehearsal}
    Path(dest).write_text(json.dumps(result, indent=1, sort_keys=True))
    short = " ".join(f"{c['level']}.{c['metric']} {c['median_pair']:.4f}({c['state']})" for c in checks)
    print(f"LOWC_VERDICT {verdict} {short} problems={problems[:4]}")
    return result


# ---- selftest ------------------------------------------------------------------------------------------------------
def _synthetic(root, order, vals, *, keys=("static_sparse_decode", "share_qkv_gate_quant", "ihc_hpc"), bug=None,
               settings=False):
    """vals[arm][level] = (tok/s of the arm's two runs, tpot p50 of its two runs)."""
    root = Path(root)
    arms = {"A": {"bin_sha256": "n" * 64, "commit": "c" * 40, "switches": [], "keys": list(keys)},
            "B": {"bin_sha256": "n" * 64, "commit": "c" * 40, "switches": list(keys), "keys": list(keys)}}
    if settings:   # B: the same binary with a numeric setting; both carry their print-config backlog
        arms["A"]["backlog_tokens"] = 4096
        arms["B"].update(settings={"speculative_backlog_tokens": 8192}, backlog_tokens=8192)
    (root / "runs").mkdir(parents=True)
    (root / "arms.json").write_text(json.dumps({"order": list(order), "arms": arms}))
    seen = {"A": 0, "B": 0}
    for i, arm in enumerate(order, 1):
        k = seen[arm]
        seen[arm] += 1
        d = root / "runs" / f"r{i}-{arm}"
        (d / "testkit").mkdir(parents=True)
        meta = {"slot": f"r{i}", "arm": arm, "bin_sha256": "n" * 64, "switches": arms[arm]["switches"], "ready_s": 70,
                "testkit_rc": 0}
        if settings:
            meta["settings"] = {} if bug == "settings" and i == 2 else arms[arm].get("settings", {})
            meta["served"] = {"backlog_tokens": 4096 if bug == "served" and arm == "B" else arms[arm]["backlog_tokens"]}
        (d / "run.json").write_text(json.dumps(meta))
        cases = []
        for lv, (conc, n) in LEVELS.items():
            tps, tpot = vals[arm][lv][0][k], vals[arm][lv][1][k]
            m = {"requests": n, "ok": n - (1 if bug == "short" and i == 3 and lv == "c16" else 0),
                 "warmup_requests": conc, "warmup_ok": conc,
                 "flush": "unsupported (/flush_cache 404)" if bug == "flush" and i == 2 else "/flush_cache",
                 "output_tok_per_s": tps, "elapsed_s": 60, "ttft_s": {"p50": 0.05, "p90": 0.06}, "tpot_s": {"p50": tpot}}
            cases.append({"id": f"perf.latency.{lv}", "verdict": "PASS", "metrics": m})
        if bug == "missing" and i == 4:
            cases = cases[:2]
        guard = "HOST_BOUND" if bug == "guard" and i == 1 else "ok"
        (d / "testkit" / "result.json").write_text(json.dumps({"verdict": "PASS", "guard": {"guard": guard}, "cases": cases}))
        lines = {str(r): {LINE[k_]: ("1" if k_ in arms[arm]["switches"] else "0") for k_ in keys} for r in range(RANKS)}
        if bug == "off" and arm == "B":
            lines["2"][LINE["ihc_hpc"]] = "0"
        (d / "switches.json").write_text(json.dumps(lines))
    return root


def _vals(b_tok=1.0, b_tpot=1.0, a_noise=0.0, level=None):
    """A at the release's means; B scaled (only at `level` when given); A's second run off by a_noise."""
    base = {"c1": (78.0, 0.0130), "c16": (881.7, 0.0173), "c64": (2795.6, 0.0203)}
    v = {"A": {}, "B": {}}
    for lv, (t, p) in base.items():
        v["A"][lv] = ((t, t * (1 + a_noise)), (p, p))
        f_t, f_p = (b_tok, b_tpot) if level in (None, lv) else (1.0, 1.0)
        v["B"][lv] = ((t * f_t, t * f_t), (p * f_p, p * f_p))
    return v


def selftest():
    fails = 0

    def expect(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} (wanted {want})")

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)

        def run(name, va, vb=None, **kw):
            a = _synthetic(t / f"{name}-1", "ABBA", va, **kw)
            b = _synthetic(t / f"{name}-2", "BAAB", vb or va)
            return merge(a, b, t / f"{name}.json")

        r = run("same", _vals())
        expect("same -> PASS", r["verdict"], "PASS")
        expect("six checks", len(r["checks"]), 6)
        expect("faster -> PASS", run("faster", _vals(1.05, 0.95))["verdict"], "PASS")
        expect("1.5 % slower tok/s -> PASS", run("tiny", _vals(0.985, 1.0))["verdict"], "PASS")
        r = run("c1slow", _vals(0.97, 1.0, level="c1"))
        expect("C1 3 % slower -> FAIL", r["verdict"], "FAIL")
        expect("only c1 tok_s regresses", [(c["level"], c["metric"]) for c in r["checks"] if c["state"] == "regress"],
               [("c1", "tok_s")])
        expect("C64 TPOT 3 % up -> FAIL", run("tpot", _vals(1.0, 1.03, level="c64"))["verdict"], "FAIL")
        expect("3 % slower, A noise 3.5 % -> FAIL", run("quietA", _vals(0.97, 1.0, a_noise=0.035))["verdict"], "FAIL")
        r = run("noisyA", _vals(0.99, 1.0, a_noise=0.035))
        expect("A noise 3.5 % widens delta (median 0.973) -> PASS", r["verdict"], "PASS")
        expect("noisy baseline -> NO_RESULT", run("noisy", _vals(1.0, 1.0, a_noise=0.06))["verdict"], "NO_RESULT")
        expect("regress beats noisy", run("both", _vals(1.0, 1.08, a_noise=0.06, level="c16"), _vals(1.0, 1.08, level="c16"))["verdict"],
               "FAIL")
        for bug in ("short", "flush", "missing", "guard", "off"):
            lease = judge_lease(_synthetic(t / f"bug-{bug}", "ABBA", _vals(), bug=bug))
            expect(f"lease {bug}", lease["verdict"], "NO_RESULT")
        lease = judge_lease(_synthetic(t / "set-ok", "ABBA", _vals(), settings=True))
        expect("lease with a setting", lease["verdict"], "OK")
        for bug in ("settings", "served"):
            lease = judge_lease(_synthetic(t / f"set-{bug}", "ABBA", _vals(), bug=bug, settings=True))
            expect(f"lease {bug}", lease["verdict"], "NO_RESULT")
        r = merge(_synthetic(t / "o1", "ABBA", _vals()), _synthetic(t / "o2", "ABBA", _vals()), t / "o.json")
        expect("same order twice", r["verdict"], "NO_RESULT")
        (t / "ctl").mkdir()
        for r_ in range(RANKS):
            (t / "ctl" / f"actor-{r_}.stderr").write_text(f"HY4_IHC_HPC rank={r_} on=1\n")
        expect("switch lines", switch_lines(t / "ctl")["4"].get("HY4_IHC_HPC"), "1")
    print(f"SELFTEST {'OK' if not fails else 'FAIL'} fails={fails}")
    return 0 if not fails else 1


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    rehearsal = "--rehearsal" in argv
    argv = [a for a in argv if a != "--rehearsal"]
    if len(argv) == 4 and argv[0] == "switches" and argv[2] == "--out":
        Path(argv[3]).write_text(json.dumps(switch_lines(argv[1]), indent=1, sort_keys=True))
        return 0
    if len(argv) == 2 and argv[0] == "lease":
        return 0 if judge_lease(argv[1], rehearsal)["verdict"].endswith("OK") else 3
    if len(argv) == 5 and argv[0] == "merge" and argv[3] == "--out":
        v = merge(argv[1], argv[2], argv[4], rehearsal)["verdict"]
        return 0 if v.endswith("PASS") else (1 if v.endswith("FAIL") else 3)
    print(__doc__.split("Usage:")[1].split("English-only")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
