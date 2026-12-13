"""stability.soak output accounting: streamed outputs counted from usage (else the chunks), a
request with no output count fails the case, and the report splits rate and latency by kind."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from testkit.bench.loadgen import hist_percentiles, lat_bucket

ROOT = Path(__file__).resolve().parents[1]


def test_latency_histogram():
    hist: dict = {}
    for ms in range(1, 1001):  # 1 ms .. 1 s, uniform
        b = lat_bucket(ms / 1000.0)
        hist[b] = hist.get(b, 0) + 1
    p = hist_percentiles(hist)
    assert 0.5 <= p["p50"] <= 0.5 * 1.06 and 0.99 <= p["p99"] <= 0.99 * 1.06, p
    assert hist_percentiles({}) == {"p50": None, "p90": None, "p99": None}


def _soak(tmp_path: Path, name: str, faults: list[str]) -> dict:
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / name
    argv = [sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick",
            "--suite", "stability", "--only", "stability.soak", "--out", str(out)]
    for f in faults:
        argv += ["--fake-fault", f]
    subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return json.loads((out / "result.json").read_text())["cases"][0]


def _why(c: dict) -> str:
    """The whole case, its notes (a traceback) untruncated: a rare ERROR here must be diagnosable from the log."""
    return json.dumps(c, indent=1, default=str)


def test_soak_output_counts(tmp_path):
    runs = {"usage": [], "no_stream_usage": ["no_include_usage"],
            "no_usage_at_all": ["no_include_usage", "missing_usage"]}
    with ThreadPoolExecutor(len(runs)) as ex:
        futs = {k: ex.submit(_soak, tmp_path, k, f) for k, f in runs.items()}
        res = {k: f.result() for k, f in futs.items()}

    c = res["usage"]
    assert c["verdict"] == "PASS", _why(c)
    kinds = c["metrics"]["by_kind"]
    assert {"sharegpt", "long", "disconnect"} <= set(kinds), kinds
    for k, v in kinds.items():
        assert v["output_tok_per_s"] > 0 and v["latency_s"]["p50"] is not None, (k, v)
    # usage on every completed stream; only disconnects (cut before the usage chunk) count chunks
    assert kinds["sharegpt"]["n_out_from_chunks"] == 0 and kinds["disconnect"]["n_out_from_chunks"] > 0, kinds
    rate = c["metrics"]["output_tok_per_s"]
    assert abs(rate - sum(v["output_tok_per_s"] for v in kinds.values())) <= 0.1 * len(kinds) + 1e-9, c["metrics"]

    # streams without usage fall back to the chunk count, never 0
    c = res["no_stream_usage"]
    assert c["verdict"] == "PASS", _why(c)
    sg = c["metrics"]["by_kind"]["sharegpt"]
    assert sg["n_out_from_chunks"] == sg["ok"] and sg["output_tokens"] > 0, sg

    # non-streamed replies without usage have no count at all: the case says so instead of a 0
    c = res["no_usage_at_all"]
    assert c["verdict"] == "FAIL" and "no output count" in c["reason"], c


def test_monitor_records_vram_per_gpu():
    """The soak monitor keeps each GPU's VRAM next to the sum (from the guard's last sample)."""
    from types import SimpleNamespace

    from testkit.suites.stability import Monitor

    guard = SimpleNamespace(samples=[{"vram_per_gpu": [100, 200, 300]}])

    class _Client:
        def get(self, path):
            return SimpleNamespace(status_code=200, text="")

        def close(self):
            pass

    ctx = SimpleNamespace(server=None, guard=guard, new_client=lambda timeout=60: _Client())
    row = Monitor(ctx, 1.0).sample()
    assert row["vram_mib"] == 600.0 and row["vram_per_gpu_mib"] == [100.0, 200.0, 300.0]
