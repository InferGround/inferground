"""robust.thresholds on the CPU fake: inputs on both sides of each threshold the profile lists, every answer
required; a miss is labelled with the reference's answer to the same prompt."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from testkit.suites import robust as rb  # noqa: E402

BASE = ["--model", "fake", "--hw", "cpu", "--suite", "robust", "--only", "robust.thresholds", "--launch", "fake",
        "--quick", "--guard-gpu", "none"]


def _tk(args, tmp: Path):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    return subprocess.run([sys.executable, "-m", "testkit", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=900)


def _case(out: Path) -> dict:
    return next(c for c in json.loads((out / "result.json").read_text())["cases"] if c["id"] == "robust.thresholds")


def test_answered_reads_the_first_word():
    assert rb.answered(" Anchor.", "anchor") and rb.answered("anchor, I think", "anchor")
    assert not rb.answered(" rohcna.", "anchor") and not rb.answered("", "anchor") and not rb.answered(None, "anchor")


def test_code_word_prompt_is_exact_length():
    assert len(rb.code_word_prompt([1, 2], list(range(100)), [7, 8, 9], 50)) == 50
    with pytest.raises(rb.InfraError):
        rb.code_word_prompt([1, 2], list(range(10)), [7], 50)


def test_both_sides_of_each_threshold(tmp_path):
    p = _tk(["run", *BASE, "--out", str(tmp_path / "ok")], tmp_path)
    c = _case(tmp_path / "ok")
    assert c["verdict"] == "PASS", (c["reason"], p.stdout[-1500:])
    by = c["metrics"]["by_size"]
    assert by["context_limit@32768"] == [1, 1] and by["batch8@9"] == [9, 9] and by["long_prompt@8193"][0] > 0, by
    assert c["metrics"]["batch_identical"] == {"batch8": True}


def test_a_miss_past_the_threshold_fails_and_says_what_the_reference_did(tmp_path):
    """A wrong answer only above 8192 tokens fails; with a reference that was wrong on the same prompts the
    miss says 'reference also wrong' and the case still fails."""
    _tk(["run", *BASE, "--fake-fault", "long_prompt_wrong", "--out", str(tmp_path / "bad")], tmp_path)
    c = _case(tmp_path / "bad")
    assert c["verdict"] == "FAIL" and "long_prompt at 8193: wrong" in c["reason"], c["reason"]
    assert all(m["size"] == 8193 and m["reference"] is None for m in c["metrics"]["misses"]), c["metrics"]["misses"]
    p = _tk(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default", *BASE,
             "--fake-fault", "long_prompt_wrong", "--out", str(tmp_path / "bl")], tmp_path)
    assert (tmp_path / "baselines" / "fake" / "cpu" / "robust.json").is_file(), p.stderr[-1500:]
    _tk(["run", *BASE, "--fake-fault", "long_prompt_wrong", "--out", str(tmp_path / "bad2")], tmp_path)
    c = _case(tmp_path / "bad2")
    assert c["verdict"] == "FAIL" and "reference also wrong" in c["reason"], c["reason"]
