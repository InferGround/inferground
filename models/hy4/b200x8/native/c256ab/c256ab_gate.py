"""Criteria of Hy4's C256 alternating comparison (scripts/hy4/c256ab.sh), fixed before any data.

Two arms, A and B, each defined by the host env: a binary (sha256 pinned) and the [scheduler] switches set to true
on it (none: the binary as served). Batch 1 of the optimisation round: A is the candidate as served (every switch
off), B is the candidate with static_sparse_decode, share_qkv_gate_quant and ihc_hpc all true.
The backlog measurement uses the same criteria with other arms: A the default-on candidate as served (backlog
4,096), B the same binary with the setting [scheduler] speculative_backlog_tokens = 8192.
One lease runs four official C256 measurements (testkit perf.official: 512 requests at concurrency 256, testkit's
own warmup of 64 requests and its cache flush), each on its own server start of the release form, in the lease's
order: ABBA or BAAB. Two leases, one of each order, are merged.

Run requirements (a run that misses one is invalid):
  V1 testkit's result for the run: one case, perf.official, verdict PASS, exactly one measured run;
  V2 that run: requests 512, ok 512, short_outputs 0, warmup_ok equal to warmup_requests, cached_tokens_after_flush 0;
  V3 the switch lines of all eight ranks (actor-R.stderr): for each of the arm's checked keys the line with on=1
     exactly when the key is among the arm's switches, on=0 otherwise (an arm whose binary predates the lines
     checks no key);
  V4 the run's arm, binary sha256, switches and settings (numeric [scheduler] values) equal to the lease's arm
     definition, and when the definition carries the arm's print-config backlog (backlog_tokens), the backlog the
     server's start line (HY4_KV_POOL) reports equals it.
Lease: OK when its order is ABBA or BAAB and all four runs are valid; else NO_RESULT (the lease is rerun).
Merge (two OK leases, one ABBA and one BAAB, with the same arm definitions; else NO_RESULT):
  gain = mean(output tok/s of B's four runs) / mean(output tok/s of A's four runs) - 1
  GO when gain >= 2.0 %, STOP when gain < 2.0 % (the plan's stop line; C256's run-to-run noise is about 1.5 %).
  A comparison whose plan registered another line passes it as --stop-line (a fraction, at least 2.0 %); the
  merge records the line it judged with. Pooled prefill's: 5.0 %, a third of the +15.0 % its calibrated replay
  predicted.
Reported, never judged: each lease's gain, the four adjacent pairs' ratios B/A, each arm's spread (max / min - 1),
the TTFT p50 / p90 and TPOT p50 ratios B/A, the SM clocks before and after each run.
Under rehearsal (MOCK) the verdicts are MOCK_GO / MOCK_STOP / MOCK_NO_RESULT and the lease's MOCK_OK.

Usage: c256ab_gate.py --selftest
       c256ab_gate.py switches CONTROL_DIR --out FILE     the switch lines of a run's actor logs
       c256ab_gate.py lease OUT [--rehearsal]             one lease's runs -> OUT/c256ab-lease.json
       c256ab_gate.py merge OUT1 OUT2 --out FILE [--stop-line FRACTION] [--rehearsal]
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import statistics
import sys
import tempfile
from pathlib import Path

LEASE_SCHEMA = "hy4-c256ab-lease/1"
MERGE_SCHEMA = "hy4-c256ab-merge/1"
RANKS = 8
REQUESTS = 512
STOP_LINE = 0.02
ORDERS = {"ABBA": ("A", "B", "B", "A"), "BAAB": ("B", "A", "A", "B")}
LINE = {"static_sparse_decode": "HY4_STATIC_SPARSE_DECODE", "share_qkv_gate_quant": "HY4_SHARE_QKV_GATE_QUANT",
        "ihc_hpc": "HY4_IHC_HPC", "pooled_prefill": "HY4_POOLED_PREFILL", "mega_moe": "HY4_MEGA_MOE"}


def switch_lines(control):
    """Per rank the switch lines of its worker log: {rank: {name: on}}."""
    out = {}
    for r in range(RANKS):
        p = Path(control) / f"actor-{r}.stderr"
        seen = {}
        if p.exists():
            for line in p.read_text(errors="replace").splitlines():
                for name in LINE.values():
                    if line.startswith(name + " "):
                        fields = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
                        if "on" in fields:   # a name's other lines (e.g. HY4_MEGA_MOE's sizes) carry no switch
                            seen[name] = fields["on"]
        out[str(r)] = seen
    return out


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return {"_error": f"{path}: {e}"}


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
    rec = {"slot": slot, "arm": arm, "ready_s": meta.get("ready_s"), "testkit_rc": meta.get("testkit_rc")}
    res = load(d / "testkit" / "result.json")
    if "_error" in res:
        return rec, problems + ["V1 " + res["_error"]]
    cases = res.get("cases", [])
    if len(cases) != 1 or cases[0].get("id") != "perf.official":
        problems.append(f"V1 cases {[c.get('id') for c in cases]}")
    elif cases[0].get("verdict") != "PASS":
        problems.append(f"V1 perf.official {cases[0].get('verdict')}: {cases[0].get('reason', '')}")
    runs = (cases[0].get("metrics") or {}).get("runs", []) if cases else []
    if len(runs) != 1:
        return rec, problems + [f"V1 {len(runs)} measured runs"]
    m = runs[0]
    for key, want in (("requests", REQUESTS), ("ok", REQUESTS), ("short_outputs", 0), ("cached_tokens_after_flush", 0)):
        if m.get(key) != want:
            problems.append(f"V2 {key} {m.get(key)} (wanted {want})")
    if m.get("warmup_ok") != m.get("warmup_requests") or not m.get("warmup_requests"):
        problems.append(f"V2 warmup {m.get('warmup_ok')} of {m.get('warmup_requests')}")
    tps = m.get("output_tok_per_s")
    if not isinstance(tps, (int, float)) or tps <= 0:
        problems.append(f"V2 output_tok_per_s {tps}")
    rec.update({"tok_s": tps, "elapsed_s": m.get("elapsed_s"),
                "ttft_p50": (m.get("ttft_s") or {}).get("p50"), "ttft_p90": (m.get("ttft_s") or {}).get("p90"),
                "tpot_p50": (m.get("tpot_s") or {}).get("p50"),
                "sm_mhz_before": [g.get("sm_mhz") for g in (m.get("hw_before") or {}).get("gpus") or []],
                "sm_mhz_after": [g.get("sm_mhz") for g in (m.get("hw_after") or {}).get("gpus") or []]})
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
    summary = summarise([r for r in records if not r["problems"]]) if ok else None
    result = {"schema": LEASE_SCHEMA, "verdict": v, "order": order, "arms": arms.get("arms"), "runs": records,
              "problems": problems, "summary": summary, "rehearsal": rehearsal}
    (out / "c256ab-lease.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    gain = f"gain {summary['gain'] * 100:+.2f}%" if summary else ""
    print(f"C256AB_LEASE {v} order={order} {gain} problems={len(problems)} {problems[:4]}")
    return result


def summarise(records):
    by = {a: [r for r in records if r["arm"] == a] for a in ("A", "B")}
    mean = {a: statistics.fmean(r["tok_s"] for r in by[a]) for a in by}
    pairs = []
    for i in range(0, len(records) - 1, 2):   # ABBA / BAAB: slots (1, 2) and (3, 4) are the adjacent pairs
        x, y = records[i], records[i + 1]
        a, b = (x, y) if x["arm"] == "A" else (y, x)
        pairs.append(round(b["tok_s"] / a["tok_s"], 5))

    def ratio(key):
        va = [r[key] for r in by["A"] if isinstance(r.get(key), (int, float))]
        vb = [r[key] for r in by["B"] if isinstance(r.get(key), (int, float))]
        return round(statistics.fmean(vb) / statistics.fmean(va), 5) if va and vb else None

    return {"mean_tok_s": {a: round(mean[a], 2) for a in mean}, "gain": round(mean["B"] / mean["A"] - 1, 5),
            "pairs_b_over_a": pairs,
            "spread": {a: round(max(r["tok_s"] for r in by[a]) / min(r["tok_s"] for r in by[a]) - 1, 5) for a in by},
            "ttft_p50_b_over_a": ratio("ttft_p50"), "ttft_p90_b_over_a": ratio("ttft_p90"),
            "tpot_p50_b_over_a": ratio("tpot_p50"), "runs": {a: [r["tok_s"] for r in by[a]] for a in by}}


def merge(out1, out2, dest, rehearsal=False, stop_line=STOP_LINE):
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
    summary = None
    if not problems:
        records = [r for x in leases for r in x["runs"]]
        summary = summarise(records)
        summary["pairs_b_over_a"] = [p for x in leases for p in x["summary"]["pairs_b_over_a"]]
        summary["lease_gain"] = {x["order"]: x["summary"]["gain"] for x in leases}
        verdict = "GO" if summary["gain"] >= stop_line else "STOP"
    else:
        verdict = "NO_RESULT"
    verdict = ("MOCK_" if rehearsal else "") + verdict
    result = {"schema": MERGE_SCHEMA, "verdict": verdict, "stop_line": stop_line, "leases": [str(out1), str(out2)],
              "arms": leases[0].get("arms"), "problems": problems, "summary": summary, "rehearsal": rehearsal}
    Path(dest).write_text(json.dumps(result, indent=1, sort_keys=True))
    gain = f"gain {summary['gain'] * 100:+.2f}% (A {summary['mean_tok_s']['A']}, B {summary['mean_tok_s']['B']})" if summary else ""
    print(f"C256AB_VERDICT {verdict} {gain} problems={problems[:4]}")
    return result


# ---- selftest ------------------------------------------------------------------------------------------------------
def _synthetic(root, order, tps, *, keys=("static_sparse_decode", "share_qkv_gate_quant", "ihc_hpc"), bug=None,
               settings=False):
    root = Path(root)
    arms = {"A": {"bin_sha256": "n" * 64, "commit": "c" * 40, "switches": [], "keys": list(keys)},
            "B": {"bin_sha256": "n" * 64, "commit": "c" * 40, "switches": list(keys), "keys": list(keys)}}
    if settings:   # B: the same binary with a numeric setting; both carry their print-config backlog
        arms["A"]["backlog_tokens"] = 4096
        arms["B"].update(settings={"speculative_backlog_tokens": 8192}, backlog_tokens=8192)
    (root / "runs").mkdir(parents=True)
    (root / "arms.json").write_text(json.dumps({"order": list(order), "arms": arms}))
    for i, arm in enumerate(order, 1):
        d = root / "runs" / f"r{i}-{arm}"
        (d / "testkit").mkdir(parents=True)
        sw = arms[arm]["switches"]
        if bug == "switches" and i == 2:
            sw = []
        meta = {"slot": f"r{i}", "arm": arm, "bin_sha256": "n" * 64, "switches": sw, "ready_s": 100, "testkit_rc": 0}
        if settings:
            meta["settings"] = {} if bug == "settings" and i == 2 else arms[arm].get("settings", {})
            meta["served"] = {"backlog_tokens": 4096 if bug == "served" and arm == "B" else arms[arm]["backlog_tokens"]}
        (d / "run.json").write_text(json.dumps(meta))
        ok = REQUESTS - (1 if bug == "short" and i == 3 else 0)
        run = {"requests": REQUESTS, "ok": ok, "short_outputs": 0, "warmup_requests": 64, "warmup_ok": 64,
               "cached_tokens_after_flush": 0, "output_tok_per_s": tps[arm][(i - 1) // 2], "elapsed_s": 140,
               "ttft_s": {"p50": 2.4, "p90": 27}, "tpot_s": {"p50": 0.046},
               "hw_before": {"gpus": [{"sm_mhz": 1965}]}, "hw_after": {"gpus": [{"sm_mhz": 1965}]}}
        if bug == "no-hw" and i == 1:
            run["hw_after"] = {"gpus": None}
        verdict = "FAIL" if bug == "case" and i == 1 else "PASS"
        (d / "testkit" / "result.json").write_text(json.dumps({"cases": [{"id": "perf.official", "verdict": verdict,
                                                                          "metrics": {"runs": [run]}}]}))
        lines = {}
        for r in range(RANKS):
            lines[str(r)] = {LINE[k]: ("1" if k in arms[arm]["switches"] else "0") for k in keys}
            if bug == "no-line" and arm == "B" and r == 5:
                lines[str(r)].pop(LINE["ihc_hpc"])
            if bug == "off" and arm == "B":
                lines[str(r)][LINE["ihc_hpc"]] = "0"
            if bug == "fell-back" and arm == "B":
                lines[str(r)][LINE["pooled_prefill"]] = "0"
        (d / "switches.json").write_text(json.dumps(lines))
    return root


def selftest():
    fails = 0

    def expect(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} (wanted {want})")

    fast = {"A": [3680, 3690], "B": [3850, 3860]}
    slow = {"A": [3680, 3690], "B": [3720, 3730]}
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        a = _synthetic(t / "a", "ABBA", fast)
        b = _synthetic(t / "b", "BAAB", fast)
        r = merge(a, b, t / "m.json")
        expect("go", r["verdict"], "GO")
        expect("go gain", round(r["summary"]["gain"], 4), round(3855 / 3685 - 1, 4))
        expect("go pairs", len(r["summary"]["pairs_b_over_a"]), 4)
        r = merge(_synthetic(t / "c", "ABBA", slow), _synthetic(t / "d", "BAAB", slow), t / "m2.json")
        expect("stop", r["verdict"], "STOP")
        # A registered line of 5.0 %: the +4.6 % gain stops, +6.8 % goes.
        r = merge(a, b, t / "m5.json", stop_line=0.05)
        expect("line 5 %: +4.6 % stops", (r["verdict"], r["stop_line"]), ("STOP", 0.05))
        cp = {"A": [3680, 3690], "B": [3930, 3940]}
        r = merge(_synthetic(t / "cp1", "ABBA", cp, keys=("pooled_prefill",)),
                  _synthetic(t / "cp2", "BAAB", cp, keys=("pooled_prefill",)), t / "m6.json", stop_line=0.05)
        expect("line 5 %: +6.8 % goes", r["verdict"], "GO")
        lease = judge_lease(_synthetic(t / "cp-fb", "ABBA", cp, keys=("pooled_prefill",), bug="fell-back"))
        expect("pooled prefill fell back in B", lease["verdict"], "NO_RESULT")
        expect("cli line below 2 %", main(["merge", str(a), str(b), "--out", str(t / "m7.json"), "--stop-line", "0.01"]), 2)
        r = merge(_synthetic(t / "e", "ABBA", fast), _synthetic(t / "f", "ABBA", fast), t / "m3.json")
        expect("same order", r["verdict"], "NO_RESULT")
        for bug in ("switches", "short", "case", "no-line", "off"):
            lease = judge_lease(_synthetic(t / f"bug-{bug}", "ABBA", fast, bug=bug))
            expect(f"lease {bug}", lease["verdict"], "NO_RESULT")
            r = merge(t / f"bug-{bug}", _synthetic(t / f"ok-{bug}", "BAAB", fast), t / f"m-{bug}.json")
            expect(f"merge {bug}", r["verdict"], "NO_RESULT")
        # A run whose testkit hardware snapshot after it has no GPU list (the query failed): the clock record is
        # empty, the run is judged as any other.
        lease = judge_lease(_synthetic(t / "no-hw", "ABBA", fast, bug="no-hw"))
        expect("lease no-hw", (lease["verdict"], lease["runs"][0]["sm_mhz_after"]), ("OK", []))
        lease = judge_lease(_synthetic(t / "set-ok", "ABBA", fast, settings=True))
        expect("lease with a setting", lease["verdict"], "OK")
        for bug in ("settings", "served"):
            lease = judge_lease(_synthetic(t / f"set-{bug}", "ABBA", fast, bug=bug, settings=True))
            expect(f"lease {bug}", lease["verdict"], "NO_RESULT")
        lease = judge_lease(_synthetic(t / "nokeys", "BAAB", fast, keys=()))
        expect("no keys checked", lease["verdict"], "OK")
        g = _synthetic(t / "g", "ABBA", fast)
        (g / "arms.json").write_text(json.dumps({"order": ["A", "B", "A", "B"], "arms": {}}))
        expect("bad order", judge_lease(g)["verdict"], "NO_RESULT")
        h = _synthetic(t / "h", "BAAB", fast, keys=("ihc_hpc",))
        expect("lease of other arms", judge_lease(h)["verdict"], "OK")
        r = merge(_synthetic(t / "i", "ABBA", fast), h, t / "m4.json")
        expect("arm definitions differ", (r["verdict"], r["problems"]), ("NO_RESULT", ["the two leases' arm definitions differ"]))
        (t / "ctl").mkdir()
        for r_ in range(RANKS):
            (t / "ctl" / f"actor-{r_}.stderr").write_text(f"x\nHY4_IHC_HPC rank={r_} on=1\nHY4_STATIC_SPARSE_DECODE rank={r_} on=0\n"
                                                         f"HY4_MEGA_MOE rank={r_} on=1\nHY4_MEGA_MOE rank={r_} symmetric_bytes=1\n")
        s = switch_lines(t / "ctl")
        expect("switch lines", (s["3"].get("HY4_IHC_HPC"), s["3"].get("HY4_STATIC_SPARSE_DECODE"), s["3"].get("HY4_MEGA_MOE"), len(s)),
               ("1", "0", "1", 8))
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
    stop_line = STOP_LINE
    if len(argv) == 7 and argv[0] == "merge" and argv[5] == "--stop-line":
        try:
            stop_line = float(argv[6])
        except ValueError:
            stop_line = -1.0
        if not STOP_LINE <= stop_line < 1:
            print(f"--stop-line {argv[6]}: a fraction of at least {STOP_LINE} wanted", file=sys.stderr)
            return 2
        argv = argv[:5]
    if len(argv) == 5 and argv[0] == "merge" and argv[3] == "--out":
        v = merge(argv[1], argv[2], argv[4], rehearsal, stop_line)["verdict"]
        return 0 if v.endswith("GO") else (1 if v.endswith("STOP") else 3)
    print(__doc__.split("Usage:")[1].split("English-only")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
