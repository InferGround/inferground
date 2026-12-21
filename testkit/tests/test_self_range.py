"""correctness.self_consistency reports its agreement as a range over correctness.self_runs greedy runs
(default 3): one pair of runs is one draw, and it can swing by many points between runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from testkit.suites.correctness import agreement_range  # noqa: E402


def test_the_range_covers_every_pair():
    a, b, c = ["x", "y", "z", "w"], ["x", "y", "z", "q"], ["x", "q", "q", "q"]
    r = agreement_range([a, b, c])
    assert r["pairs"] == {"ab": 0.75, "ac": 0.25, "bc": 0.5}
    assert (r["runs"], r["min"], r["median"], r["max"]) == (3, 0.25, 0.5, 0.75)
    two = agreement_range([a, b])
    assert (two["runs"], two["min"], two["median"], two["max"]) == (2, 0.75, 0.75, 0.75)


def _run(tmp: Path, *extra: str) -> dict:
    out = tmp / "out"
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), TESTKIT_NO_NVIDIA_SMI="1")
    p = subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                        "--engine-config", "fake default", "--model", "fake", "--hw", "cpu", "--suite", "correctness",
                        "--launch", "fake", "--quick", "--only", "correctness.self_consistency", *extra,
                        "--out", str(out)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    res = json.loads((out / "result.json").read_text())
    c = res["cases"][0]
    assert c["verdict"] == "PASS", (c, p.stderr[-800:])
    return c


@pytest.mark.parametrize("runs,want", [(None, 3), ("2", 2), ("4", 4)])
def test_the_case_runs_the_configured_number_of_runs(tmp_path, runs, want):
    c = _run(tmp_path, *(["--set", f"correctness.self_runs={runs}"] if runs else []))
    rng = c["metrics"]["agreement_range"]
    assert rng["runs"] == want and len(rng["pairs"]) == want * (want - 1) // 2
    assert rng["min"] <= c["metrics"]["agreement"] <= rng["max"]
