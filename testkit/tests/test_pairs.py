"""robust.pairs: a pairwise cover of request features, each reply judged by its own features' contract."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from testkit.suites import robust as rb  # noqa: E402

BASE = ["--model", "fake", "--hw", "cpu", "--suite", "robust", "--only", "robust.pairs", "--launch", "fake",
        "--quick", "--guard-gpu", "none"]


def test_every_allowed_pair_of_values_is_covered():
    f = list(rb.PAIR_FEATURES)
    rows = rb.pairwise(f)
    assert len(rows) <= 16
    for a, b in itertools.combinations(f, 2):
        for va, vb in itertools.product((False, True), repeat=2):
            if va and vb and frozenset((a, b)) in rb.PAIR_EXCLUDED:
                assert not any(r[a] and r[b] for r in rows), (a, b)
                continue
            assert any(r[a] == va and r[b] == vb for r in rows), (a, va, b, vb)


def test_stream_reassembles_choices_tools_logprobs_and_usage():
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": "1, "}, "logprobs": {"content": [{"logprob": -0.1}]}}]},
              {"choices": [{"index": 1, "delta": {"content": "1"}, "logprobs": {"content": [{"logprob": -0.2}]}}]},
              {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f", "arguments": "{\"a\""}}]}}]},
              {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}, "finish_reason": "tool_calls"}]},
              {"choices": [{"index": 1, "delta": {}, "finish_reason": "stop"}]},
              {"choices": [], "usage": {"completion_tokens": 2}}]
    d = rb.assemble_stream(chunks)
    assert [c["index"] for c in d["choices"]] == [0, 1] and d["usage"] == {"completion_tokens": 2}
    assert d["choices"][0]["message"]["tool_calls"][0]["function"] == {"name": "f", "arguments": "{\"a\": 1}"}
    assert d["choices"][1]["message"]["content"] == "1" and len(d["choices"][1]["logprobs"]["content"]) == 1


def test_contract_names_what_broke():
    ok = {"choices": [{"index": 0, "message": {"content": "1, 2"}, "finish_reason": "stop",
                       "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]}}], "usage": {"completion_tokens": 2}}
    assert rb.pair_contract(ok, {"n": 1, "logprobs": True, "stop": "7"}) == []
    assert "2 logprob entries for 3" in rb.pair_contract(dict(ok, usage={"completion_tokens": 3}), {"n": 1, "logprobs": True})[0]
    assert "stop string" in rb.pair_contract(ok, {"n": 1, "stop": "2"})[0]
    assert "1 choices, asked 2" in rb.pair_contract(ok, {"n": 2})[0]
    cut = {"choices": [{"index": 0, "message": {"content": "{\"na"}, "finish_reason": "length"}]}
    assert rb.pair_contract(cut, {"n": 1, "json": True}) == []


def test_at_most_four_launches_of_known_names():
    def ctx(names, launches=None):
        prof = {"robust.pairs.launches": names, **{f"robust.launches.{k}": v for k, v in (launches or {}).items()}}
        return SimpleNamespace(model=SimpleNamespace(get=prof.get))
    assert rb.pair_launches(ctx(["default", "agent"])) == ["default", "agent"]
    with pytest.raises(rb.InfraError, match="neither default"):
        rb.pair_launches(ctx(["nope"]))
    with pytest.raises(rb.InfraError, match="at most 4"):
        rb.pair_launches(ctx(["default", "agent", "a", "b", "c"], {k: {"config": {}} for k in "abc"}))


def _tk(args, tmp: Path):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    return subprocess.run([sys.executable, "-m", "testkit", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=900)


@pytest.mark.parametrize("fault,expect", [(None, None), ("n_logprobs_dropped", "choice 1: no logprobs"),
                                          ("json_invalid", "not JSON")])
def test_pairs_on_the_fake(tmp_path, fault, expect):
    args = ["run", *BASE, "--out", str(tmp_path / "p")] + (["--fake-fault", fault] if fault else [])
    p = _tk(args, tmp_path)
    c = next(c for c in json.loads((tmp_path / "p" / "result.json").read_text())["cases"] if c["id"] == "robust.pairs")
    if expect is None:
        assert c["verdict"] == "PASS", (c["reason"], p.stdout[-1500:])
        assert c["metrics"]["requests"] == len(c["metrics"]["combinations"]) * 2
    else:
        assert c["verdict"] == "FAIL" and expect in c["reason"], c["reason"]
