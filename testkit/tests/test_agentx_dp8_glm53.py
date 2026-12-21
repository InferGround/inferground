"""sglang-agentx-dp8.sh, glm53: with SGLANG_GLM53_PY set the server is that python's sglang.launch_server with
the official C256 recipe, the radix cache and HiCache on, and the row's SGLANG_GLM53_ARGS last; the public
description of such a reference names its scheduling arguments."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "jobs" / "internal" / "sglang-agentx-dp8.sh"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="internal job scripts are not published")


def _launch(tmp_path: Path, **env) -> list[str]:
    argv = tmp_path / "argv"
    py = tmp_path / "bin" / "python"
    py.parent.mkdir()
    py.write_text(f'#!/bin/sh\nfor a in "$@"; do echo "$a"; done > {argv}\nexit 7\n')
    py.chmod(0o755)
    e = dict(os.environ, SGLANG_E45_ROOT=str(tmp_path), SGL_AGENT_ROUTER="0", SGL_HOST_MIN_GB="0",
             SGLANG_GLM53_PY=str(py), SGLANG_GLM53_CACHE=str(tmp_path / "cache"), **env)
    if "GLM53_MEMF" not in env:
        e.pop("GLM53_MEMF", None)
    r = subprocess.run(["bash", str(SCRIPT), "glm53", "1", "glm-5.3", "/weights", str(tmp_path / "c"), "1048576"],
                       env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and argv.is_file(), r.stderr   # the fake server exits at once
    return argv.read_text().split("\n")[:-1]


def test_an_installed_sglang_gets_the_recipe_with_the_cache_on_and_the_row_arguments_last(tmp_path):
    a = _launch(tmp_path, SGLANG_GLM53_ARGS="--prefill-decode-interval 128 --schedule-policy lpm")
    assert a[:2] == ["-m", "sglang.launch_server"]
    assert a[a.index("--context-length") + 1] == "1048576"
    assert a[a.index("--mem-fraction-static") + 1] == "0.80"
    assert "--disable-radix-cache" not in a
    assert a[a.index("--hicache-ratio") + 1] == "2" and "--enable-hierarchical-cache" in a
    for flag in ("--enable-dp-attention", "--enable-cache-report", "--enable-metrics"):
        assert flag in a
    assert a[a.index("--moe-a2a-backend") + 1] == "deepep"
    assert a[a.index("--speculative-num-draft-tokens") + 1] == "2"
    assert a[-4:] == ["--prefill-decode-interval", "128", "--schedule-policy", "lpm"]


def test_the_kv_fraction_follows_glm53_memf(tmp_path):
    a = _launch(tmp_path, GLM53_MEMF="0.75")
    assert a[a.index("--mem-fraction-static") + 1] == "0.75"
    assert a[-2:] == ["--reasoning-parser", "glm45"]


def test_the_public_description_names_the_release_path_and_its_scheduling():
    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    base = "bash /x/jobs/internal/sglang-agentx-dp8.sh glm53 {port} glm-5.3 /w /c 1048576"
    old = pc.public(f"env SGLANG_E45_ROOT=/e SGLANG_GLM53_STAGE=/s SGLANG_GLM53_PY= SGLANG_GLM53_ARGS='' {base}")
    assert old.startswith("SGLang 20a491d1")
    new = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_ARGS='--enable-prefill-delayer' GLM53_MEMF= {base}")
    assert "installed SGLang release" in new and "--mem-fraction-static 0.80" in new
    assert "scheduling --enable-prefill-delayer" in new and "/v/bin" not in new


def test_a_host_size_replaces_the_ratio_and_the_write_policy_follows_the_row(tmp_path):
    a = _launch(tmp_path, SGLANG_GLM53_HICACHE_SIZE_GB="194", SGLANG_GLM53_HICACHE_WRITE_POLICY="write_through",
                SGLANG_GLM53_HOST_TIER_BYTES="1536G")
    assert "--hicache-ratio" not in a
    assert a[a.index("--hicache-size") + 1] == "194"
    assert a[a.index("--hicache-write-policy") + 1] == "write_through"
    (tmp_path / "b").mkdir()
    b = _launch(tmp_path / "b")
    assert b[b.index("--hicache-ratio") + 1] == "2" and b[b.index("--hicache-write-policy") + 1] == "write_back"


def _refused(tmp_path: Path, **env) -> str:
    e = dict(os.environ, SGLANG_E45_ROOT=str(tmp_path), SGL_AGENT_ROUTER="0", SGL_HOST_MIN_GB="0",
             SGLANG_GLM53_PY=str(tmp_path / "python"), SGLANG_GLM53_CACHE=str(tmp_path / "cache"), **env)
    r = subprocess.run(["bash", str(SCRIPT), "glm53", "1", "glm-5.3", "/weights", str(tmp_path / "c"), "1048576"],
                       env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2, r.stderr
    return r.stderr


def test_a_host_size_without_its_recorded_budget_or_a_bad_value_is_refused(tmp_path):
    assert "needs SGLANG_GLM53_HOST_TIER_BYTES" in _refused(tmp_path, SGLANG_GLM53_HICACHE_SIZE_GB="194")
    assert "whole number" in _refused(tmp_path, SGLANG_GLM53_HICACHE_SIZE_GB="1.5T",
                                      SGLANG_GLM53_HOST_TIER_BYTES="1536G")
    assert "write_back | write_through" in _refused(tmp_path, SGLANG_GLM53_HICACHE_WRITE_POLICY="wb")


def test_the_public_description_names_the_host_size_and_write_policy():
    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    base = "bash /x/jobs/internal/sglang-agentx-dp8.sh glm53 {port} glm-5.3 /w /c 1048576"
    sized = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_ARGS='' GLM53_MEMF=0.75 "
                      f"SGLANG_GLM53_HICACHE_SIZE_GB=194 SGLANG_GLM53_HICACHE_WRITE_POLICY=write_through "
                      f"SGLANG_GLM53_HOST_TIER_BYTES=1536G {base}")
    assert "--hicache-size 194 --hicache-write-policy write_through" in sized and "--hicache-ratio" not in sized
    plain = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_ARGS='' GLM53_MEMF= "
                      f"SGLANG_GLM53_HICACHE_SIZE_GB= SGLANG_GLM53_HICACHE_WRITE_POLICY= SGLANG_GLM53_HOST_TIER_BYTES= {base}")
    assert "--hicache-ratio 2 --hicache-write-policy write_back" in plain


def test_attn_dp_size_spells_dp_attention_for_sglang_1_and_the_default_keeps_the_older_spelling(tmp_path):
    a = _launch(tmp_path, SGLANG_GLM53_ATTN_DP_SIZE="1")
    assert a[a.index("--attn-dp-size") + 1] == "8" and a[a.index("--tp") + 1] == "8"
    assert "--enable-dp-attention" not in a and "--dp" not in a
    (tmp_path / "b").mkdir()
    b = _launch(tmp_path / "b")
    assert b[b.index("--dp") + 1] == "8" and "--enable-dp-attention" in b and "--attn-dp-size" not in b


def test_attn_dp_size_takes_0_or_1_only(tmp_path):
    assert "SGLANG_GLM53_ATTN_DP_SIZE: 0 | 1" in _refused(tmp_path, SGLANG_GLM53_ATTN_DP_SIZE="8")


def test_the_public_description_follows_the_dp_attention_spelling():
    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    base = "bash /x/jobs/internal/sglang-agentx-dp8.sh glm53 {port} glm-5.3 /w /c 1048576"
    new = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_ATTN_DP_SIZE=1 {base}")
    assert "--tp 8 --attn-dp-size 8 --ep 8" in new and "--enable-dp-attention" not in new
    old = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_ATTN_DP_SIZE=0 {base}")
    assert "--tp 8 --dp 8 --ep 8 --enable-dp-attention" in old


def test_dp_rank_compat_runs_the_server_through_the_wrapper_and_the_default_keeps_launch_server(tmp_path):
    a = _launch(tmp_path, SGLANG_GLM53_DP_RANK_COMPAT="1")
    assert a[0].endswith("jobs/internal/sglang-dp-rank-compat.py") and "-m" not in a[:1]
    assert a[a.index("--served-model-name") + 1] == "glm-5.3"
    (tmp_path / "b").mkdir()
    assert _launch(tmp_path / "b")[:2] == ["-m", "sglang.launch_server"]
    assert "SGLANG_GLM53_DP_RANK_COMPAT: 0 | 1" in _refused(tmp_path / "b", SGLANG_GLM53_DP_RANK_COMPAT="yes")


def test_the_public_description_names_the_dp_rank_compat():
    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    base = "bash /x/jobs/internal/sglang-agentx-dp8.sh glm53 {port} glm-5.3 /w /c 1048576"
    on = pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_DP_RANK_COMPAT=1 {base}")
    assert "routed_dp_rank" in on and "--chunked-prefill-size 65536" in on
    assert "routed_dp_rank" not in pc.public(f"env SGLANG_GLM53_PY=/v/bin/python SGLANG_GLM53_DP_RANK_COMPAT=0 {base}")
