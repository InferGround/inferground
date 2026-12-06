"""stability.soak against a server whose in-flight limit is below max_running + max_queued:
the concurrency comes from the reported (or configured) limit, and 503s are backed off and counted."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from testkit.bench.loadgen import BACKOFF_CAP_S, RETRY_AFTER_CAP_S, backoff_delay

ROOT = Path(__file__).resolve().parents[1]


def test_backoff_delay():
    rng = random.Random(0)
    assert all(2.0 <= backoff_delay("2", 0, rng) <= 2.4 for _ in range(100))
    assert backoff_delay("1000", 0, rng) <= RETRY_AFTER_CAP_S * 1.2
    # no header, or an HTTP-date: exponential with full jitter, capped
    assert all(0.0 <= backoff_delay(None, 0, rng) <= 0.25 for _ in range(100))
    assert all(0.0 <= backoff_delay("Wed, 21 Oct 2026 07:28:00 GMT", 3, rng) <= 2.0 for _ in range(100))
    assert max(backoff_delay(None, 40, rng) for _ in range(200)) <= BACKOFF_CAP_S
    assert max(backoff_delay(None, 6, rng) for _ in range(200)) > 4.0


def _soak(tmp_path: Path, name: str, faults: list[str], sets: list[str]) -> dict:
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / name
    argv = [sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick",
            "--suite", "stability", "--only", "stability.soak", "--out", str(out)]
    for f in faults:
        argv += ["--fake-fault", f]
    for s in sets:
        argv += ["--set", s]
    subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return json.loads((out / "result.json").read_text())["cases"][0]


def test_soak_capacity_and_backoff(tmp_path):
    # fake: max_running 8 + max_queued 56 = 64, but inflight_half admits only 32 at once
    runs = {
        "unreported": (["inflight_half"], []),
        "reported": (["inflight_half", "inflight_report"], []),
        "retry_after": (["inflight_half", "retry_after"], ["server.max_inflight=64"]),
    }
    with ThreadPoolExecutor(len(runs)) as ex:
        futs = {k: ex.submit(_soak, tmp_path, k, f, s) for k, (f, s) in runs.items()}
        res = {k: f.result() for k, f in futs.items()}

    # the formula overstates the limit: 48 slots against 32, rejections backed off, not a storm
    m = res["unreported"]["metrics"]
    assert res["unreported"]["verdict"] == "FAIL", res["unreported"]
    assert m["capacity"] == 64 and m["concurrency"] == 48 and "max_queued" in m["capacity_source"], m
    assert m["rejected_503"] > 0 and m["backoff_s_total"] > 0, m
    # 16 surplus slots for 60 s: without a wait each would resubmit thousands of times
    assert m["rejected_503"] < 1500, m

    # the reported in-flight limit wins: 0.75 x 32 slots, nothing rejected
    m = res["reported"]["metrics"]
    assert res["reported"]["verdict"] == "PASS", res["reported"]
    assert m["capacity"] == 32 and m["concurrency"] == 24 and m["rejected_503"] == 0, m
    assert m["capacity_source"] == "server_info max_in_flight_requests", m

    # a configured limit wins over the server; Retry-After: 1 sets the wait
    m = res["retry_after"]["metrics"]
    assert m["capacity_source"] == "configured server.max_inflight" and m["concurrency"] == 48, m
    assert m["rejected_503"] > 0, m
    per = m["backoff_s_total"] / m["rejected_503"]
    assert 0.9 <= per <= 1.25, m
