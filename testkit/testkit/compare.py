"""`testkit compare A B`: case-by-case diff of two result directories.

Case ids are stable across models and hardware, so any two
runs can be compared: two builds, two engines, two machines.
"""

from __future__ import annotations

import json
from pathlib import Path


def _load(d: Path) -> dict[str, dict]:
    out = {}
    files = [d / "result.json"] if (d / "result.json").exists() else sorted(d.glob("*/result.json"))
    for f in files:
        res = json.loads(f.read_text())
        for c in res["cases"]:
            out[c["id"]] = {"verdict": c["verdict"], "metrics": c.get("metrics", {}), "suite": res["suite"],
                            "job_id": res.get("job_id"), "reason": c.get("reason", "")}
    return out


# Against a reference engine run, a case the reference itself does not pass says nothing about the
# system under test: it keeps its absolute verdict and is never counted as a regression.
REF_LABELS = {
    "both_pass": "both pass",
    "ref_noncompliant": "reference non-compliant; judged by absolute gates",
    "ref_not_run": "reference did not run this case; judged by absolute gates",
    "ref_crashed": "reference server crashed on this case; judged by absolute gates",
    "regression": "fails where the reference passes",
    "both_fail": "both fail (reference non-compliant too); judged by absolute gates",
    "skipped": "skipped on one side",
}


def classify(ra: dict | None, rb: dict | None) -> str:
    """Class of one case: ``ra`` from the system under test, ``rb`` from the reference."""
    a = ra["verdict"] if ra else None
    b = rb["verdict"] if rb else None
    if a in (None, "SKIP") or b == "SKIP":
        return "skipped"
    if b is None or (b == "ERROR" and rb["reason"].startswith("not run")):
        return "ref_not_run"
    if b in ("ERROR", "FAIL") and rb["reason"].startswith("server crashed during this case"):
        return "ref_crashed"
    if b == "PASS":
        return "both_pass" if a == "PASS" else "regression"
    return "ref_noncompliant" if a == "PASS" else "both_fail"


def reference_comparison(a: Path, ref: Path) -> dict:
    A, B = _load(a), _load(ref)
    rows = [{"id": cid, "verdict": A[cid]["verdict"], "reference": B[cid]["verdict"] if cid in B else None,
             "class": classify(A[cid], B.get(cid))} for cid in sorted(A)]
    for r in rows:
        r["label"] = REF_LABELS[r["class"]]
    counts: dict = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    return {"reference_dir": str(ref), "counts": counts, "rows": rows}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare_dirs(a: Path, b: Path, json_out: bool = False, reference: bool = False) -> int:
    """With ``reference``, B is a reference engine run: rows carry the reference class and only
    regressions (A fails where the reference passes) make the exit status non-zero."""
    if reference:
        rep = reference_comparison(a, b)
        if json_out:
            print(json.dumps(rep, indent=1))
        else:
            print(f"{'case':<48} {'A':<10} {'reference':<10} class")
            for r in rep["rows"]:
                print(f"{r['id']:<48} {str(r['verdict']):<10} {str(r['reference']):<10} {r['label']}")
            print("counts: " + ", ".join(f"{k}={v}" for k, v in sorted(rep["counts"].items())))
        return 1 if rep["counts"].get("regression") else 0
    A, B = _load(a), _load(b)
    rows = []
    for cid in sorted(set(A) | set(B)):
        ra, rb = A.get(cid), B.get(cid)
        row = {"id": cid, "a": ra["verdict"] if ra else None, "b": rb["verdict"] if rb else None, "deltas": {}}
        if ra and rb:
            for k in sorted(set(ra["metrics"]) & set(rb["metrics"])):
                va, vb = ra["metrics"][k], rb["metrics"][k]
                if _num(va) and _num(vb):
                    row["deltas"][k] = {"a": va, "b": vb, "delta": vb - va,
                                        "rel": ((vb - va) / va) if va else None}
        rows.append(row)
    changed = [r for r in rows if r["a"] != r["b"]]
    if json_out:
        print(json.dumps({"rows": rows, "verdict_changes": len(changed)}, indent=1))
    else:
        print(f"{'case':<48} {'A':<10} {'B':<10} key deltas")
        for r in rows:
            ds = ", ".join(f"{k}={d['a']:.4g}->{d['b']:.4g}" for k, d in list(r["deltas"].items())[:3])
            mark = " *" if r["a"] != r["b"] else ""
            print(f"{r['id']:<48} {str(r['a']):<10} {str(r['b']):<10} {ds}{mark}")
        print(f"verdict changes: {len(changed)}")
    return 1 if changed else 0
