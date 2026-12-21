"""baseline-ref.sh MOCK=1 writes nothing outside OUT: a prewarm's report row goes to
OUT/mock-cache/<cache name>, never into the machine's private JIT cache, whose
prewarm-reports.jsonl rows satisfy the prerequisite of a real stage (a MOCK row there once made
a real sglang/dsv4pro perf-mix skip its prewarm)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "jobs" / "internal" / "baseline-ref.sh"


@pytest.mark.skipif(not SCRIPT.exists(), reason="internal job scripts are not published")
def test_mock_prewarm_writes_only_under_out(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    real_cache = tmp_path / "sglang-297e54fd"          # stands in for the machine's private warm cache
    real_cache.mkdir()
    (real_cache / "keep.txt").write_text("warm")
    stub = tmp_path / "venv" / "bin" / "python"       # the recipe asks the SGLang venv for its version only
    stub.parent.mkdir(parents=True)
    stub.write_text("#!/bin/sh\necho 0.0.0-mock\n")
    stub.chmod(0o755)
    host = tmp_path / "host.env"
    host.write_text("\n".join([
        f"TK_PY={sys.executable}",
        f"TESTKIT_DATA={os.environ.get('TESTKIT_DATA', ROOT / 'data' / 'cache')}",
        f"MODEL_PATH_DSV4PRO={weights}",
        f"SGLANG_PRO_PY={stub}",
        f"SGLANG_PRO_CACHE={real_cache}",
    ]) + "\n")
    out = tmp_path / "out"
    env = dict(os.environ, MOCK="1", CUDA_VISIBLE_DEVICES="",
               TESTKIT_BASELINES=str(tmp_path / "baselines"),
               TK_SET="perf.mix_phases=greedy perf.mix_warmup_s=1 perf.mix_window_s=2 perf.mix_drain_s=1")
    p = subprocess.run(["bash", str(SCRIPT), str(host), "sglang", "dsv4pro", "prewarm-perf-mix", str(out)],
                       env=env, capture_output=True, text=True, timeout=900)
    assert "PREWARM_DONE stage=prewarm-perf-mix" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    # the real cache is exactly as it was: no report row, no other file
    assert sorted(q.name for q in real_cache.rglob("*")) == ["keep.txt"], list(real_cache.rglob("*"))
    rows = [json.loads(line) for line in (out / "mock-cache" / real_cache.name / "prewarm-reports.jsonl")
            .read_text().splitlines()]
    assert [r["stage"] for r in rows] == ["prewarm-perf-mix"], rows


@pytest.mark.skipif(not SCRIPT.exists(), reason="internal job scripts are not published")
def test_mock_api_structured_runs_only_the_structured_cases(tmp_path):
    """api-structured: SGLang on V4.1-Flash runs the three structured-output cases and nothing else."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    cache = tmp_path / "sglang-297e54fd"
    cache.mkdir()
    stub = tmp_path / "venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    stub.write_text("#!/bin/sh\necho 0.0.0-mock\n")
    stub.chmod(0o755)
    host = tmp_path / "host.env"
    host.write_text("\n".join([
        f"TK_PY={sys.executable}",
        f"TESTKIT_DATA={os.environ.get('TESTKIT_DATA', ROOT / 'data' / 'cache')}",
        f"MODEL_PATH_DSV41F={weights}",
        f"SGLANG_PRO_PY={stub}",
        f"SGLANG_PRO_CACHE={cache}",
    ]) + "\n")
    out = tmp_path / "out"
    env = dict(os.environ, MOCK="1", CUDA_VISIBLE_DEVICES="", TESTKIT_BASELINES=str(tmp_path / "baselines"))
    p = subprocess.run(["bash", str(SCRIPT), str(host), "sglang", "dsv41f", "api-structured", str(out)],
                       env=env, capture_output=True, text=True, timeout=900)
    results = list(out.rglob("result.json"))
    assert results, p.stdout[-3000:] + p.stderr[-3000:]
    ids = sorted(c["id"] for r in results for c in json.loads(r.read_text())["cases"])
    assert ids == ["api.structured.json_object", "api.structured.json_schema", "api.structured.regex"], ids
