"""robust.soak's fixed probe: its window counts decode tokens by time, its prompts never share a prefix, a run
against the CPU fake measures a rate with nothing cached; and the reports of the agent load (server counters
by hour, the load's make-up and its normalised prefill view)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from testkit.client import Client
from testkit.suites import robust as rb

ROOT = Path(__file__).resolve().parents[1]


class _Model(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def _rec(t0, ttft, lat, n):
    return {"ok": True, "t0": t0, "ttft": ttft, "latency": lat, "n_out": n}


def test_window_tokens_spreads_decode_time():
    # decode from 10 to 20 (100 tokens): half of it inside [15, 30]
    assert rb.window_tokens([_rec(0.0, 10.0, 20.0, 100)], 15.0, 30.0) == pytest.approx(50.0)
    # wholly inside, wholly outside, a failed request
    recs = [_rec(0.0, 1.0, 3.0, 10), _rec(100.0, 1.0, 3.0, 10), {"ok": False, "t0": 0, "ttft": 1, "latency": 2, "n_out": 5}]
    assert rb.window_tokens(recs, 0.0, 50.0) == pytest.approx(10.0)


def test_probe_settings_options():
    ctx = SimpleNamespace(quick=False, options={"robust.soak_probe_seconds": "300"}, model=_Model())
    p = rb.probe_settings(ctx)
    assert p == {"concurrency": 128, "isl": 2048, "osl": 512, "seconds": 300.0, "warm_s": 120.0}
    ctx.options["robust.soak_probe_warm_s"] = 400
    with pytest.raises(rb.InfraError):
        rb.probe_settings(ctx)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake():
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "testkit.fake_server", "--port", str(port), "--served-name", "fake-model"],
                         cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("fake server did not start")
        yield base
    finally:
        p.terminate()
        p.wait(timeout=30)


def test_probe_on_the_fake(fake, tmp_path):
    ctx = SimpleNamespace(quick=True, options={"robust.soak_probe_seconds": 8, "robust.soak_probe_warm_s": 2},
                          model=_Model(), hw={"load.client_procs": 2}, art_dir=tmp_path,
                          client=Client(fake, served_name="fake-model"))
    a = rb.run_probe(ctx, "before")
    b = rb.run_probe(ctx, "after")
    for r in (a, b):
        assert r["ok"] == r["requests"] > 0 and r["short_outputs"] == 0, r
        assert r["output_tok_per_s"] > 0 and len(r["parts_tok_per_s"]) == 4, r
        assert r["cached_share"] < 0.01, r   # unique prompts, the same probe twice included
    recs = [json.loads(x) for f in (tmp_path / "probe.after").glob("loadgen.*.jsonl") for x in f.read_text().splitlines()]
    assert recs and all(r["ok"] for r in recs)
    # a server that refuses the request fails the probe at once
    ctx.client = Client(fake, served_name="no-such-model")
    t = time.time()
    with pytest.raises(Exception, match="refused the probe"):
        rb.run_probe(ctx, "refused")
    assert time.time() - t < 5


def test_server_hourly_and_breakdown(tmp_path):
    h = 3_600_000_000_000
    s0 = 10 * h
    sl = [{"start_ns": s0 + k * 600_000_000_000, "total": 3600.0} for k in range(13)]   # 10-minute slices, 2 h + 1
    exp = {"summary": {"phase_time_ranges": {"profiling": {"start_ns": s0, "end_ns": s0 + 2 * h + 1}}},
           "metrics": {"x:generation_tokens": {"series": [{"timeslices": sl}]},
                       "x:prompt_tokens": {"series": [{"timeslices": sl}]}}}
    f = tmp_path / "server_metrics_export.json"
    f.write_text(json.dumps(exp))
    out = rb.server_hourly(f)
    assert out["generation_tokens"] == [6.0, 6.0] and out["prompt_tokens_cached"] is None
    assert rb.server_hourly(tmp_path / "none.json") is None

    recs = []
    for k in range(400):   # 4 h of requests, the context growing with time
        t = k * 36.0
        recs.append({"metadata": {"request_start_ns": int(t * 1e9), "request_end_ns": int((t + 30) * 1e9),
                                  "conversation_id": f"c{k % 40}", "turn_index": k // 40, "agent_depth": k % 2},
                     "metrics": {"input_sequence_length": {"value": 1000 + 10 * k}, "output_sequence_length": {"value": 100},
                                 "usage_prompt_cache_read_tokens": {"value": 100}, "time_to_first_token": {"value": 500.0},
                                 "decode_duration": {"value": 9900.0}}})
    b = rb.load_breakdown(recs)
    hrs = b["by_hour"]
    assert [x["hour"] for x in hrs] == [0, 1, 2, 3] and hrs[0]["mean_input"] < hrs[-1]["mean_input"]
    assert hrs[0]["subagent_share"] == 0.5 and hrs[0]["itl_p50_ms"] == 100.0
    assert len(b["prefill_normalised"]["predicted_busy_by_hour"]) == 4
    assert rb.load_breakdown([]) == {}


def test_harness_tmpdir_stays_short(tmp_path, monkeypatch):
    from testkit.suites import perf_agent as pa

    longest = "/tmpabcdefgh/aiperf/dataset_manager_proxy_frontend.ipc"
    assert pa.HARNESS_TMPDIR_MAX == 53 and len(longest) == len(pa.HARNESS_SOCKET_SUFFIX) == 54
    deep = tmp_path / ("x" * 80)
    ctx = SimpleNamespace(art_dir=deep)
    monkeypatch.setenv("TMPDIR", "/data/t")
    assert pa.harness_tmpdir(ctx) == "/data/t"
    monkeypatch.setenv("TMPDIR", str(deep))   # too long: the artifact directory is too, so a new one under /tmp
    d = pa.harness_tmpdir(ctx)
    assert d.startswith("/tmp/tk-agent-") and len(d + longest) <= 107
    Path(d).rmdir()
    monkeypatch.delenv("TMPDIR")
    ctx.art_dir = Path("/data/a")
    assert pa.harness_tmpdir(ctx) == "/data/a"
    # the boundary: a 53-character TMPDIR (and artifact directory) is used, a 54-character one is not
    at53, at54 = "/d" + "x" * 51, "/d" + "x" * 52
    assert len(at53 + longest) == 107 and len(at54 + longest) == 108
    monkeypatch.setenv("TMPDIR", at53)
    assert pa.harness_tmpdir(ctx) == at53
    monkeypatch.setenv("TMPDIR", at54)
    assert pa.harness_tmpdir(ctx) == "/data/a"
    monkeypatch.delenv("TMPDIR")
    ctx.art_dir = Path(at53)
    assert pa.harness_tmpdir(ctx) == at53
    ctx.art_dir = Path(at54)
    d = pa.harness_tmpdir(ctx)
    assert d.startswith("/tmp/tk-agent-") and len(d) <= pa.HARNESS_TMPDIR_MAX
    Path(d).rmdir()
