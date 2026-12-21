"""sglang-agentx-dp8.sh, hy4: SGLANG_HY4_MEMF replaces the recipe's memory fraction and SGLANG_HY4_EXTRA appends
the row's launch flags last; the public description names both."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "jobs" / "internal" / "sglang-agentx-dp8.sh"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="internal job scripts are not published")


def _run(tmp_path: Path, **env) -> subprocess.CompletedProcess:
    argv = tmp_path / "argv"
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(exist_ok=True)
    py.write_text(f'#!/bin/sh\nfor a in "$@"; do echo "$a"; done > {argv}\nexit 7\n')
    py.chmod(0o755)
    e = dict(os.environ, SGLANG_E45_ROOT=str(tmp_path), SGL_AGENT_ROUTER="0", SGL_HOST_MIN_GB="0",
             SGLANG_HY4_PY=str(py), SGLANG_HY4_HOME=str(tmp_path / "home"), **env)
    for k in ("SGLANG_HY4_MEMF", "SGLANG_HY4_EXTRA"):
        if k not in env:
            e.pop(k, None)
    return subprocess.run(["bash", str(SCRIPT), "hy4", "1", "hy4", "/weights", str(tmp_path / "c"), "900086"],
                          env=e, capture_output=True, text=True, timeout=60)


def _argv(tmp_path: Path, **env) -> list[str]:
    r = _run(tmp_path, **env)
    assert r.returncode != 0 and (tmp_path / "argv").is_file(), r.stderr
    return (tmp_path / "argv").read_text().split("\n")[:-1]


def test_the_recipe_fraction_without_row_settings(tmp_path):
    a = _argv(tmp_path)
    assert a[a.index("--mem-fraction-static") + 1] == "0.85"
    assert a[-1] == "write_back"


def test_the_row_fraction_and_flags_go_in_and_last(tmp_path):
    a = _argv(tmp_path, SGLANG_HY4_MEMF="0.935",
              SGLANG_HY4_EXTRA="--cuda-graph-backend-prefill,disabled,--max-running-requests,512")
    assert a[a.index("--mem-fraction-static") + 1] == "0.935"
    assert a[-4:] == ["--cuda-graph-backend-prefill", "disabled", "--max-running-requests", "512"]


def test_bad_values_are_refused(tmp_path):
    assert _run(tmp_path, SGLANG_HY4_MEMF="1.2").returncode == 2
    assert _run(tmp_path, SGLANG_HY4_EXTRA="--x,a b").returncode == 2


def test_the_public_description_names_the_row_settings():
    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    base = "bash /x/jobs/internal/sglang-agentx-dp8.sh hy4 {port} hy4 /w /c 900086"
    plain = pc.public(f"env SGLANG_HY4_PY=/v/bin/python SGLANG_HY4_MEMF= SGLANG_HY4_EXTRA= {base}")
    assert "--mem-fraction-static 0.85" in plain
    tuned = pc.public(f"env SGLANG_HY4_PY=/v/bin/python SGLANG_HY4_MEMF=0.935 "
                      f"SGLANG_HY4_EXTRA=--enable-prefill-delayer,--schedule-policy,shortest-prefill-first {base}")
    assert "--mem-fraction-static 0.935" in tuned and "0.85" not in tuned
    assert "--enable-prefill-delayer --schedule-policy shortest-prefill-first" in tuned
