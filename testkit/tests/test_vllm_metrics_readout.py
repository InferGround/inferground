"""vllm-metrics-readout.py: per-rank deltas over the harness window from the launcher's /metrics samples."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "jobs" / "internal" / "vllm-metrics-readout.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="internal job scripts are not published")


def _mod():
    spec = importlib.util.spec_from_file_location("vllm_metrics_readout", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sample(t, reqs, hits):
    lines = [f"# {t} 2026-12-18T00:00:00Z"]
    for e, (r, h) in enumerate(zip(reqs, hits)):
        lines += [f'vllm:request_success_total{{engine="{e}",finished_reason="stop",model_name="m"}} {r}.0',
                  f'vllm:request_success_total{{engine="{e}",finished_reason="length",model_name="m"}} 1.0',
                  f'vllm:prefix_cache_hits_total{{engine="{e}",model_name="m"}} {h}.0',
                  f'vllm:prefix_cache_queries_total{{engine="{e}",model_name="m"}} {h * 2}.0',
                  f'vllm:num_preemptions_total{{engine="{e}",model_name="m"}} 0.0']
    return "\n".join(lines) + "\n"


def test_per_rank_deltas_over_the_window(tmp_path):
    log = tmp_path / "m.log"
    log.write_text(_sample(100, [1, 1], [10, 10]) + _sample(130, [5, 5], [50, 50]) + "# scrape failed: URLError\n"
                   + _sample(400, [41, 21], [410, 210]) + _sample(430, [50, 30], [500, 300]))
    exp = tmp_path / "e.jsonl"
    recs = [{"metadata": {"benchmark_phase": "warmup", "request_start_ns": 50 * 10**9, "request_end_ns": 60 * 10**9}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": 140 * 10**9, "request_end_ns": 200 * 10**9}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": 300 * 10**9, "request_end_ns": 390 * 10**9}}]
    exp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = _mod().readout(str(log), str(exp))
    assert out["window_unix"] == [140.0, 390.0] and out["samples_used_unix"] == [130.0, 400.0]
    assert out["ranks"]["0"]["requests"] == 36 and out["ranks"]["1"]["requests"] == 16
    assert out["ranks"]["0"]["prefix_hit_ratio"] == 0.5 and out["ranks"]["0"]["preemptions"] == 0
    assert out["requests_max_over_min"] == 2.25 and out["totals"]["requests"] == 52


def test_a_server_stopped_before_a_sample_past_the_end_reports_the_gap(tmp_path):
    log = tmp_path / "m.log"
    log.write_text(_sample(100, [1], [1]) + _sample(190, [9], [5]))
    exp = tmp_path / "e.jsonl"
    exp.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling", "request_start_ns": 140 * 10**9,
                                            "request_end_ns": 200 * 10**9}}) + "\n")
    out = _mod().readout(str(log), str(exp))
    assert out["end_gap_s"] == 10.0 and out["start_gap_s"] == 0.0 and out["ranks"]["0"]["requests"] == 8


def test_a_single_sample_is_refused(tmp_path):
    log = tmp_path / "m.log"
    log.write_text(_sample(100, [1], [1]))
    exp = tmp_path / "e.jsonl"
    exp.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling", "request_start_ns": 140 * 10**9,
                                            "request_end_ns": 200 * 10**9}}) + "\n")
    with pytest.raises(SystemExit):
        _mod().readout(str(log), str(exp))
