"""The internal DeepInfer front's greedy logprobs: with the recipe's
front.greedy_logprobs = "two_pass" a greedy request that asks for logprobs is served as pass A
(greedy tokens) and pass B (T=1, golden_token_ids = A's tokens), so the reported distribution is the
model's log_softmax, not the one-hot of a temperature clamped to SAMPLING_EPS; /flush_cache is a
no-op (no prefix cache). Runs the front on CPU stub ranks (DEEPINFER_FRONT_STUB=1), which follow
golden_token_ids and report one-hot logprobs below SAMPLING_EPS as the engine does."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RECIPES = ROOT / "jobs" / "internal" / "recipes"


def _internal(*keys: str) -> list[str]:
    files = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    host = {}
    for line in (files[0].read_text().splitlines() if files else []):
        k, sep, v = line.partition("=")
        if sep and k.isidentifier() and not line.lstrip().startswith("#"):
            host[k] = v.strip()
    vals = [host.get(k) for k in keys]
    if not all(vals) or not all(Path(v).exists() for v in vals):
        pytest.skip("internal environment not present")
    return vals


def _baseline(tmp: Path, recipe: str) -> dict:
    py, weights = _internal("DEEPINFER_PY", "MODEL_PATH_DSV41F")
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), PYTHONPATH=str(ROOT),
               DEEPINFER_FRONT_STUB="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               DEEPINFER_RANK_LOG_DIR=str(tmp / "ranks"))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    cmd = (f"{py} jobs/internal/deepinfer_server.py --model-path {weights} --port {{port}} --served-model-name "
           f"deepseek-v4.1-flash --recipe {RECIPES / recipe} --examples /nonexistent --world 2")
    subprocess.run([PY, "-m", "testkit", "baseline", "--engine", "deepinfer", "--engine-version", "stub",
                    "--engine-config", "stub", "--weights-sha256", "w", "--model", "dsv41f", "--hw", "cpu",
                    "--quick", "--suite", "api", "--only", "api.prompt_lengths", "--guard-gpu", "none",
                    "--launch-cmd", cmd, "--ready-timeout", "300", "--out", str(tmp / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return json.loads((tmp / "bl" / "result.json").read_text())["cases"][0]


def test_logprobs_recipe():
    r = json.loads((RECIPES / "deepinfer-dsv41f-logprobs.json").read_text())
    base = json.loads((RECIPES / "deepinfer-dsv41f.json").read_text())
    assert r["common_env"]["sampler_force_topk"] == 0 and r["front"]["greedy_logprobs"] == "two_pass"
    assert r["env"] == base["env"] and r["llm"] == base["llm"]          # the reference recipe otherwise


def test_two_pass_greedy_logprobs_are_raw(tmp_path):
    c = _baseline(tmp_path / "two", "deepinfer-dsv41f-logprobs.json")
    assert c["verdict"] == "PASS", c
    assert c["metrics"]["reference_runs"] == 3 and len(c["metrics"]["prompt_by_length"]) == 7, c["metrics"]
    # the default recipe: one greedy pass, one-hot logprobs, refused as a reference
    c = _baseline(tmp_path / "one", "deepinfer-dsv41f.json")
    assert c["verdict"] == "ERROR" and "not raw" in c.get("reason", ""), c
