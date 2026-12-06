"""perf.latency warms each level up (untimed, at the level's concurrency), flushes, then times it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run_level(monkeypatch, flush_status: int):
    """perf._latency at concurrency 4 against a stub client; returns (call order, metrics)."""
    from types import SimpleNamespace

    from testkit.suites import perf

    order, metrics = [], {}

    class Client:
        base_url, api_key, dialect = "http://127.0.0.1:1", None, "sglang"

        def chat_body(self, messages, **kw):
            return {"messages": messages, **kw}

        def post(self, path, body=None):
            order.append(("post", path, (body or {}).get("messages", [{}])[0].get("content")))
            return SimpleNamespace(status_code=flush_status if "messages" not in (body or {}) else 200, text="")

    def run(spec):
        order.append(("timed", len(spec.items), spec.concurrency))
        recs = [{"ok": True, "n_out": 4, "ttft": 0.1, "itl": [0.01] * 3, "latency": 0.2, "t0": 0.0}] * spec.total
        return {"records": recs, "elapsed_s": 1.0, "worker_exitcodes_bad": [], "released": None}

    monkeypatch.setattr(perf.loadgen, "run", run)
    monkeypatch.setattr("time.sleep", lambda s: None)
    rows = [{"prompt": f"p{i}"} for i in range(8)]
    ctx = SimpleNamespace(client=Client(), model={}, hw={}, art_dir=Path("/nonexistent"),
                          data=SimpleNamespace(jsonl=lambda name: rows),
                          rec=SimpleNamespace(metric=lambda k, v: metrics.__setitem__(k, v)),
                          median=lambda *a: None)
    perf._latency(ctx, 4, 8)
    return order, metrics


def test_latency_warmup_before_timing(monkeypatch):
    """The warmup requests (the level's first request, `conc` times) and the flush come before the
    timed load; the result carries the method label."""
    from testkit.suites import perf

    order, metrics = _run_level(monkeypatch, 200)
    assert order[:4] == [("post", "/v1/chat/completions", "p0")] * 4
    assert order[4] == ("post", "/flush_cache", None) and order[5] == ("timed", 8, 4)
    assert metrics["latency_method"] == perf.LATENCY_METHOD and metrics["warmup_ok"] == 4
    assert metrics["flush"] == "/flush_cache"


def test_latency_flush_unsupported_is_recorded(monkeypatch):
    """An engine that cannot flush still warms up and is timed; the result says flush unsupported."""
    order, metrics = _run_level(monkeypatch, 404)
    assert order[-1][0] == "timed" and metrics["warmup_ok"] == 4
    assert metrics["flush"].startswith("unsupported"), metrics["flush"]


def test_latency_runs_on_the_fake_with_warmup(tmp_path):
    """End to end against the CPU fake: each level records its warmup and flush."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake",
                    "--quick", "--suite", "perf", "--only", "perf.latency",
                    "--out", str(tmp_path / "run")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    for c in res["cases"]:
        assert c["verdict"] == "PASS", c
        m = c["metrics"]
        assert m["latency_method"] and m["warmup_ok"] == m["warmup_requests"] and m["flush"], m
