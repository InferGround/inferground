"""Criteria of Hy4's testkit-cases lease (scripts/hy4/b1-tkcases.sh), fixed before any data.

One server start of the release form of one binary with the [scheduler] switches the host env sets to true (batch 1 of
the optimisation round: static_sparse_decode, share_qkv_gate_quant and ihc_hpc), then testkit's cases against it, one
testkit run per case (`testkit run --base-url`, testkit's own gates and thresholds as its hy4 profile gives them:
correctness.batch_invariance bitwise with variant c on the model line, accuracy |z| <= 2.0 against the reference
baseline), then the stop.

Requirements (a miss is NO_RESULT unless a case FAILs):
  R1 the preflight passed (the binary's sha256, print-config with the switches as asked, testkit's inputs);
  R2 the server was ready and every planned case ran (a case not run for the budget is missing);
  R3 every rank's worker log (actor-<r>.stderr) holds each switch line with on=1 for each switch the lease sets
     (on=0 for each checked key it does not set);
  R4 each case's testkit result: one case of that id with a verdict;
  R5 testkit's own verdict of that run (its suite verdict, which also weighs its CPU/GPU guard) is PASS whenever the
     case is PASS: a PASS case under a suite ERROR (for example guard HOST_BOUND or STALL) is reported with the
     guard's numbers and leaves the lease NO_RESULT; how to take such a case is decided outside this gate.
Verdict: FAIL when any case's verdict is FAIL; else NO_RESULT when a requirement misses or a case's verdict is not
PASS (ERROR, SKIP, INFRA, ..); else PASS. An accuracy case reports acc, its reference, delta and z (its gate is
testkit's accuracy_tolerance_sigma, |z| <= 2.0); the verdict file lists them. Under rehearsal (MOCK) the verdicts
are MOCK_PASS / MOCK_FAIL / MOCK_NO_RESULT.

Usage: tkcases_gate.py --selftest
       tkcases_gate.py switches CONTROL_DIR --out FILE
       tkcases_gate.py judge OUT [--rehearsal]          -> OUT/tkcases-verdict.json
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import sys
import tempfile
from pathlib import Path

VERDICT_SCHEMA = "hy4-tkcases-verdict/1"
RANKS = 8
LINE = {"static_sparse_decode": "HY4_STATIC_SPARSE_DECODE", "share_qkv_gate_quant": "HY4_SHARE_QKV_GATE_QUANT",
        "ihc_hpc": "HY4_IHC_HPC", "pooled_prefill": "HY4_POOLED_PREFILL", "mega_moe": "HY4_MEGA_MOE"}


def switch_lines(control):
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


def judge(out, rehearsal=False):
    out = Path(out)
    plan = load(out / "plan.json")
    problems, cases, failed = [], [], []
    if "_error" in plan:
        problems.append("R1 " + plan["_error"])
        plan = {}
    elif not plan.get("preflight_ok"):
        problems.append(f"R1 preflight: {plan.get('preflight_problem', 'not passed')}")
    if plan and not plan.get("ready"):
        problems.append("R2 the server was not ready")
    if plan.get("keys"):
        lines = load(out / "switches.json")
        if "_error" in lines:
            problems.append("R3 " + lines["_error"])
        else:
            for r in range(RANKS):
                for key in plan["keys"]:
                    want = "1" if key in plan.get("switches", []) else "0"
                    got = lines.get(str(r), {}).get(LINE[key])
                    if got != want:
                        problems.append(f"R3 rank {r} {LINE[key]} on={got} (wanted {want})")
    for case in plan.get("cases", []):
        res = load(out / "cases" / case / "result.json")
        rec = {"case": case}
        if "_error" in res:
            problems.append(f"R2/R4 {case}: not run or no result ({res['_error']})")
            rec["verdict"] = None
        else:
            found = [c for c in res.get("cases", []) if c.get("id") == case]
            if len(found) != 1:
                problems.append(f"R4 {case}: {len(found)} results of that id")
                rec["verdict"] = None
            else:
                c = found[0]
                m = c.get("metrics") or {}
                g = res.get("guard") or {}
                rec.update({"verdict": c.get("verdict"), "reason": c.get("reason", ""), "suite_verdict": res.get("verdict"),
                            "guard": g.get("guard"), "client_cpu_max_pct": g.get("client_cpu_max_pct"),
                            "system_cpu_pct": g.get("system_cpu_pct"), "stall_max_s": g.get("stall_max_s")})
                for k in ("acc", "ref_acc", "delta", "z", "n", "stderr", "paired_delta_se"):
                    if k in m:
                        rec[k] = m[k]
                if c.get("verdict") == "FAIL":
                    failed.append(case)
                elif c.get("verdict") != "PASS":
                    problems.append(f"{case}: verdict {c.get('verdict')} {c.get('reason', '')}"[:300])
                elif res.get("verdict") != "PASS":
                    problems.append(f"R5 {case}: case PASS but testkit's suite verdict {res.get('verdict')} (guard "
                                    f"{g.get('guard')}, client CPU max {g.get('client_cpu_max_pct')} %, system CPU "
                                    f"{g.get('system_cpu_pct')} %, stall max {g.get('stall_max_s')} s)")
        cases.append(rec)
    if not plan.get("cases"):
        problems.append("R2 no case planned")
    verdict = "FAIL" if failed else ("NO_RESULT" if problems else "PASS")
    verdict = ("MOCK_" if rehearsal else "") + verdict
    result = {"schema": VERDICT_SCHEMA, "verdict": verdict, "failed": failed, "problems": problems, "cases": cases,
              "switches": plan.get("switches"), "binary_sha256": plan.get("bin_sha256"), "rehearsal": rehearsal}
    (out / "tkcases-verdict.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    brief = " ".join(f"{c['case']}={c.get('verdict')}" + (f"(z {c['z']})" if "z" in c else "") for c in cases)
    print(f"TKCASES_VERDICT {verdict} {brief} problems={len(problems)} {problems[:4]}")
    return result


def _synthetic(root, *, verdicts, lines_bug=None, ready=True, preflight=True, guard="ok"):
    root = Path(root)
    keys = list(LINE)
    plan = {"preflight_ok": preflight, "ready": ready, "keys": keys, "switches": keys, "bin_sha256": "n" * 64,
            "cases": list(verdicts)}
    root.mkdir(parents=True)
    (root / "plan.json").write_text(json.dumps(plan))
    lines = {str(r): {LINE[k]: "1" for k in keys} for r in range(RANKS)}
    if lines_bug == "off":
        lines["3"][LINE["ihc_hpc"]] = "0"
    if lines_bug == "missing":
        lines["7"] = {}
    (root / "switches.json").write_text(json.dumps(lines))
    for case, v in verdicts.items():
        if v is None:
            continue
        d = root / "cases" / case
        d.mkdir(parents=True)
        m = {"acc": 0.95, "ref_acc": 0.948, "delta": 0.002, "z": 0.3} if case.startswith("accuracy.") else {}
        suite = v if guard == "ok" or v != "PASS" else "ERROR"
        (d / "result.json").write_text(json.dumps({"verdict": suite, "guard": {"guard": guard, "client_cpu_max_pct": 120},
                                                   "cases": [{"id": case, "verdict": v, "metrics": m}]}))
    return root


def selftest():
    fails = 0

    def expect(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} (wanted {want})")

    two = ("correctness.batch_invariance", "accuracy.gsm8k_chat")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        r = judge(_synthetic(t / "a", verdicts=dict.fromkeys(two, "PASS")))
        expect("pass", r["verdict"], "PASS")
        expect("pass z", [c.get("z") for c in r["cases"]], [None, 0.3])
        expect("fail", judge(_synthetic(t / "b", verdicts={two[0]: "FAIL", two[1]: "PASS"}))["verdict"], "FAIL")
        expect("fail beats missing", judge(_synthetic(t / "c", verdicts={two[0]: "FAIL", two[1]: None}))["verdict"], "FAIL")
        expect("missing", judge(_synthetic(t / "d", verdicts={two[0]: "PASS", two[1]: None}))["verdict"], "NO_RESULT")
        expect("error", judge(_synthetic(t / "e", verdicts={two[0]: "PASS", two[1]: "ERROR"}))["verdict"], "NO_RESULT")
        expect("skip", judge(_synthetic(t / "f", verdicts={two[0]: "SKIP", two[1]: "PASS"}))["verdict"], "NO_RESULT")
        expect("switch off", judge(_synthetic(t / "g", verdicts=dict.fromkeys(two, "PASS"), lines_bug="off"))["verdict"], "NO_RESULT")
        expect("switch missing", judge(_synthetic(t / "h", verdicts=dict.fromkeys(two, "PASS"), lines_bug="missing"))["verdict"], "NO_RESULT")
        expect("not ready", judge(_synthetic(t / "i", verdicts=dict.fromkeys(two, None), ready=False))["verdict"], "NO_RESULT")
        expect("preflight", judge(_synthetic(t / "j", verdicts=dict.fromkeys(two, "PASS"), preflight=False))["verdict"], "NO_RESULT")
        r = judge(_synthetic(t / "l", verdicts=dict.fromkeys(two, "PASS"), guard="HOST_BOUND"))
        expect("PASS cases under suite ERROR (HOST_BOUND)", (r["verdict"], r["cases"][0]["suite_verdict"], r["cases"][0]["guard"]),
               ("NO_RESULT", "ERROR", "HOST_BOUND"))
        expect("FAIL under HOST_BOUND stays FAIL", judge(_synthetic(t / "m", verdicts={two[0]: "PASS", two[1]: "FAIL"},
                                                                 guard="HOST_BOUND"))["verdict"], "FAIL")
        expect("rehearsal prefix", judge(_synthetic(t / "k", verdicts=dict.fromkeys(two, "PASS")), True)["verdict"], "MOCK_PASS")
        (t / "ctl").mkdir()
        for r_ in range(RANKS):
            (t / "ctl" / f"actor-{r_}.stderr").write_text(f"HY4_IHC_HPC rank={r_} on=1\nHY4_MEGA_MOE rank={r_} on=1\n"
                                                         f"HY4_MEGA_MOE rank={r_} symmetric_bytes=1\n")
        expect("switch lines", switch_lines(t / "ctl")["4"], {"HY4_IHC_HPC": "1", "HY4_MEGA_MOE": "1"})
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
    if len(argv) == 2 and argv[0] == "judge":
        v = judge(argv[1], rehearsal)["verdict"]
        return 0 if v.endswith("PASS") else (1 if v.endswith("FAIL") else 3)
    print(__doc__.split("Usage:")[1].split("English-only")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
