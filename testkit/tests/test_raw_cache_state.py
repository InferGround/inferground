"""The raw path's two passes are both cold: a fresh cache_salt and a
prefix-cache flush before each, so on an engine with a prefix cache the second pass no longer hits
the first one's prefixes; correctness.greedy_raw reports each pass's cache state (raw_cache_state)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_greedy_raw_passes_are_both_cold(tmp_path):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick",
                    "--suite", "correctness", "--only", "correctness.greedy_raw", "--out", str(out)],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    c = json.loads((out / "result.json").read_text())["cases"][0]
    st = c["metrics"]["raw_cache_state"]          # recorded before the missing-reference ERROR
    a, b = st["a"], st["b"]
    assert a["n"] == b["n"] > 0 and a["cached_reported"] == a["n"], st
    assert a["with_cached_tokens"] == 0 and a["cached_tokens_total"] == 0, st
    assert b["with_cached_tokens"] == 0 and b["cached_tokens_total"] == 0, st   # before 2026-11-28: every request hit
    assert a["flush"] == b["flush"] == "/flush_cache", st
    assert a["latency_p50_s"] is not None and b["latency_p50_s"] is not None, st
