"""--only: a trailing dot is a prefix; a pattern selecting nothing stops the run before the engine
starts; a suite the filter leaves empty is an ERROR, never a PASS."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit import core  # noqa: E402


def _run(tmp: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    return subprocess.run([sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake",
                           "--quick", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


def test_only_match():
    assert core.only_match("api.tools.auto", ["api.tools"])
    assert core.only_match("api.tools.auto", ["api.tools."])
    assert core.only_match("api.tools.auto", ["api.tools.auto"])
    assert not core.only_match("api.tools.auto", ["api.tool"])
    assert not core.only_match("api.tools.auto", ["api.tool."])
    assert not core.only_match("api.toolsx", ["api.tools"])


def test_dead_pattern_stops_before_launch(tmp_path):
    p = _run(tmp_path, "--suite", "smoke", "--only", "smoke.healt.", "--out", str(tmp_path / "o"))
    assert p.returncode != 0 and "matches no case" in (p.stdout + p.stderr), p.stdout + p.stderr
    assert "launching" not in p.stdout
    assert not (tmp_path / "o" / "result.json").exists()


def test_trailing_dot_selects_the_prefix(tmp_path):
    p = _run(tmp_path, "--suite", "smoke", "--only", "smoke.", "--out", str(tmp_path / "o"))
    res = json.loads((tmp_path / "o" / "result.json").read_text())
    assert res["cases"] and all(c["id"].startswith("smoke.") for c in res["cases"]), p.stdout[-800:]


def test_suite_left_empty_is_an_error(tmp_path):
    p = _run(tmp_path, "--suite", "smoke,api", "--only", "smoke.health", "--out", str(tmp_path / "o"))
    api = json.loads((tmp_path / "o" / "api" / "result.json").read_text())
    assert api["verdict"] == "ERROR" and not api["cases"], api
    assert "selects no case of suite api" in api.get("verdict_reason", "")
    assert p.returncode != 0

