"""correctness.stop_token: the token that ends a reply is in completion_tokens and the logprobs. A build that
leaves it out everywhere is not applicable unless the profile promises it; one that does it by halves fails."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.suites.correctness import _stop_row  # noqa: E402


def _case(tmp_path, *extra, promise=None):
    prof = tmp_path / "fake.toml"
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    if promise is not None:
        line = f"stop_token_counted = {str(promise).lower()}\n"
        text = text.replace("[correctness]\n", "[correctness]\n" + line) if "[correctness]\n" in text else (
            text + "\n[correctness]\n" + line)
    prof.write_text(text)
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "TESTKIT_BASELINES": str(tmp_path / "baselines")}
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--suite",
                        "correctness", "--only", "correctness.stop_token", "--launch", "fake", "--quick",
                        "--out", str(out), *extra], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert (out / "result.json").exists(), p.stdout + p.stderr
    res = json.loads((out / "result.json").read_text())
    return res["cases"][0], res


def test_a_build_that_counts_it_passes(tmp_path):
    c, _ = _case(tmp_path, promise=True)
    assert c["verdict"] == "PASS", c
    assert {r["kind"] for r in c["metrics"]["replies"]} == {"eos", "eos.stream", "stop_token_ids",
                                                             "stop_token_ids.stream"}, c


@pytest.mark.parametrize("promise,sets,verdict", [(None, [], "SKIP"), (True, [], "FAIL"),
                                                  (True, ["--set", "correctness.stop_token_counted=false"], "SKIP")])
def test_a_build_that_leaves_it_out(tmp_path, promise, sets, verdict):
    c, res = _case(tmp_path, "--fake-fault", "stop_token_uncounted", *sets, promise=promise)
    assert c["verdict"] == verdict, c
    assert bool(res["config"]["promise_overrides"]) == bool(sets)


@pytest.mark.parametrize("fault", ["stop_token_no_logprob", "stop_token_in_text"])
def test_half_way_fails_whatever_the_promise(tmp_path, fault):
    c, _ = _case(tmp_path, "--fake-fault", fault)
    assert c["verdict"] == "FAIL", c


def test_rows():
    def row(entries, text, n, piece=None):
        return _stop_row("k", {"entries": entries, "text": text, "n": n, "finish": "stop"}, piece)

    assert row(["ok", "<end>"], "ok", 2)["counted"] and not row(["ok"], "ok", 1)["counted"]
    assert row(["a", "b", "c"], "ab", 3, "c")["counted"] and not row(["a", "b"], "ab", 2, "c")["counted"]
    assert row(["a", "<end>"], "a", 2, "c")["counted"]   # the end of sequence came before the stop token
    assert row(["a", "b"], "ab", 3)["problems"]          # counted, no logprob entry
    assert row(["a", "b"], "abc", 2, "c")["problems"]    # shown
