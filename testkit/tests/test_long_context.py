"""api.long_context on the fake: lengths cut at the served context, a two-run cold reference, the
engine judged on first tokens and logprob MAE, a long-prompt defect caught, a promised context the
server does not serve failed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from testkit.suites.api import LONG_CONTEXT_LENGTHS, _long_context_lengths  # noqa: E402

# the fake serves 32768 tokens: 65536 is dropped and the cap (32768 - 32) is sent instead
LENGTHS = "1024,4096,16384,65536"
ARGS = ["--model", "fake", "--hw", "cpu", "--launch", "fake", "--suite", "api", "--only", "api.long_context",
        "--set", f"api.long_context_lengths={LENGTHS}"]


def _env(tmp: Path) -> dict:
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    return env


def _profile(tmp: Path, extra: str = "") -> str:
    prof = tmp / "fake-long.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text() + "\n[long_context]\nrun = true\n" + extra)
    return str(prof)


def _case(tmp: Path, out: str, *cmd: str, model: str | None = None) -> dict:
    args = list(ARGS)
    args[1] = model or _profile(tmp)
    p = subprocess.run([sys.executable, "-m", "testkit", *cmd, *args, "--out", str(tmp / out)], cwd=ROOT,
                       env=_env(tmp), capture_output=True, text=True, timeout=900)
    res = tmp / out / "result.json"
    assert res.exists(), p.stderr[-2000:]
    return json.loads(res.read_text())["cases"][0]


def _baseline(tmp: Path, *extra: str) -> dict:
    return _case(tmp, "bl", "baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake",
                 "--weights-sha256", "w", *extra)


class _Ctx:
    def __init__(self, opts=None, max_len=None):
        self.options = opts or {}
        self.model = {"model.max_model_len": max_len}


def test_lengths_are_cut_at_the_served_context():
    assert _long_context_lengths(_Ctx(), 1048576)[0] == list(LONG_CONTEXT_LENGTHS)
    keep, cap = _long_context_lengths(_Ctx(), 262144)
    assert keep == [16384, 32768, 65536, 131072, 262144 - 32] and cap == 262144 - 32
    keep, _ = _long_context_lengths(_Ctx(), 9472)   # a short served context: the cap alone
    assert keep == [9472 - 32]
    keep, _ = _long_context_lengths(_Ctx({"api.long_context_lengths": "2048,1024"}), None)
    assert keep == [1024, 2048]
    ctx = _Ctx(max_len=None)
    ctx.model["long_context.lengths"] = [4096, 2048]
    assert _long_context_lengths(ctx, None)[0] == [2048, 4096]   # the profile's own lengths
    keep, cap = _long_context_lengths(_Ctx(), 900086)              # HY4's default served context (pooled prefill on)
    assert keep[-1] == 900054 and cap == 900054 and 1048544 not in keep


def test_reference_then_run_then_a_long_prompt_defect(tmp_path):
    c = _baseline(tmp_path)
    assert c["verdict"] == "PASS", c
    m = c["metrics"]
    assert m["lengths"] == [1024, 4096, 16384, 32736] and m["reference_runs"] == 2, m
    assert m["reference_failed_lengths"] == {} and m["reference_unreproducible_lengths"] == {}, m
    entry = [e for e in json.loads((tmp_path / "baselines" / "fake" / "cpu" / "api.json").read_text())["entries"]
             if e["case"] == "api.long_context" and e["metric"] == "logprobs"][0]
    assert entry["lengths"] == [1024, 4096, 16384, 32736] and entry["flush"] == "/flush_cache", entry
    assert entry["corpus_sha"] and entry["reference_self_mae"] is not None, entry

    c = _case(tmp_path, "run", "run")
    assert c["verdict"] == "PASS", c
    m = c["metrics"]
    assert m["first_token_match"] == "4/4" and m["first_token_differs"] == [], m
    assert m["mae_basis"] == "mean of 2 runs" and m["positions"] >= 20, m
    assert all(v["prompt_tokens"] == int(L) for L, v in m["requests"].items()), m["requests"]

    c = _case(tmp_path, "wrong", "run", "--fake-fault", "long_prompt_wrong")
    assert c["verdict"] == "FAIL", c
    assert c["metrics"]["first_token_differs"] == ["16384", "32736"], c["metrics"]


def test_without_a_reference_lengths_and_health_only(tmp_path):
    c = _case(tmp_path, "noref", "run")
    assert c["verdict"] == "PASS" and c["metrics"]["failed_lengths"] == {}, c
    assert any("no reference" in n for n in c["metrics"].get("notes", [])), c


def test_a_promised_context_the_server_does_not_serve_fails(tmp_path):
    c = _case(tmp_path, "promise", "run", model=_profile(tmp_path, "required_max = 1048576\n"))
    assert c["verdict"] == "FAIL" and "1048576" in c["reason"], c


def test_off_unless_the_profile_turns_it_on(tmp_path):
    c = _case(tmp_path, "off", "run", model="fake")
    assert c["verdict"] == "SKIP", c


def test_a_promise_override_is_recorded_and_marked(tmp_path):
    """--set long_context.required_max=0 (a run at a shorter context tier): the case passes, result.json
    records the override with the profile's value, and round-summary marks the round as no release
    evidence; without the override the same profile fails."""
    prof = _profile(tmp_path, "required_max = 1048576\n")
    c = _case(tmp_path, "round/api", "run", "--set", "long_context.required_max=0", model=prof)
    assert c["verdict"] == "PASS", c
    assert c["metrics"]["required_max_override"] == {"profile": 1048576, "run": 0}, c["metrics"]
    res = json.loads((tmp_path / "round" / "api" / "result.json").read_text())
    assert res["config"]["promise_overrides"] == {"long_context.required_max": {"run": 0, "profile": 1048576}}
    p = subprocess.run([sys.executable, "-m", "testkit", "round-summary", str(tmp_path / "round")], cwd=ROOT,
                       env=_env(tmp_path), capture_output=True, text=True, timeout=120)
    assert "OVERRIDE" in p.stdout and "not release evidence" in p.stdout, p.stdout
    rnd = json.loads((tmp_path / "round" / "round.json").read_text())
    assert rnd["release_evidence"] is False and rnd["promise_overrides"][0]["stage"] == "api", rnd
    c = _case(tmp_path, "kept", "run", model=prof)
    assert c["verdict"] == "FAIL" and "1048576" in c["reason"], c
