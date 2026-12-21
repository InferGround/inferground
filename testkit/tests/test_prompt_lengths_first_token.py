"""api.prompt_lengths' first-token rule: lengths where the two references disagree are not judged, and a
token the judging reference scores within logprob_mae_max of its own first token is a tie that matches."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from testkit.suites.api import _first_token_judgement

ROOT = Path(__file__).resolve().parents[1]


def _pos(tok, tops):
    """one length's answer: first position only, chosen token tok, top list tops {token: logprob}"""
    return [[tok, tops[tok], sorted(([t, v] for t, v in tops.items()), key=lambda x: -x[1])]]


def test_same_token_matches():
    ref = {"143": _pos("a", {"a": -0.1, "b": -2.0})}
    ft = _first_token_judgement({"143": _pos("a", {"a": -0.1})}, ref, [ref] * 3, None, (), 0.05)
    assert ft == {"judged": ["143"], "accepted": ["143"], "references_disagree": [], "ties": {}}


def test_references_that_disagree_on_the_same_prompt_are_not_judged():
    ref = {"511": _pos("by", {"by": -0.70, "from": -0.75})}
    other = {"511": _pos("from", {"from": -0.6, "by": -0.9})}
    mine = {"511": _pos("from", {"from": -0.64, "by": -0.87})}
    ft = _first_token_judgement(mine, ref, [ref] * 3, [other] * 3, ["511"], 0.0)
    assert ft["judged"] == [] and ft["references_disagree"] == ["511"]


def test_a_second_reference_on_another_prompt_does_not_exclude_the_length():
    ref = {"145": _pos("give", {"give": -0.2, "I": -3.0})}
    other = {"145": _pos("I", {"I": -0.1})}
    mine = {"145": _pos("I", {"I": -0.1})}
    ft = _first_token_judgement(mine, ref, [ref] * 3, [other] * 3, [], 0.05)
    assert ft["judged"] == ["145"] and ft["accepted"] == [] and ft["references_disagree"] == []


def test_a_tie_within_the_tolerance_matches():
    ref = {"512": _pos("the", {"the": -1.198, "this": -1.198, "our": -2.198})}
    mine = {"512": _pos("this", {"this": -1.117, "the": -1.242})}
    ft = _first_token_judgement(mine, ref, [ref] * 3, None, (), 0.05)
    assert ft["accepted"] == ["512"] and ft["ties"]["512"] == {"engine": "this", "reference": "the", "gap": 0.0}


def test_a_gap_over_the_tolerance_or_a_token_outside_the_top_list_does_not_match():
    ref = {"512": _pos("the", {"the": -1.0, "this": -1.2})}
    over = _first_token_judgement({"512": _pos("this", {"this": -1.0})}, ref, [ref] * 3, None, (), 0.05)
    assert over["judged"] == ["512"] and over["accepted"] == []
    absent = _first_token_judgement({"512": _pos("zz", {"zz": -0.5})}, ref, [ref] * 3, None, (), 0.05)
    assert absent["accepted"] == [] and absent["ties"] == {}


def test_the_tie_is_taken_on_the_mean_of_the_runs():
    runs = [{"512": _pos("the", {"the": -1.0, "this": -1.0})}, {"512": _pos("the", {"the": -1.0, "this": -1.2})}]
    ft = _first_token_judgement({"512": _pos("this", {"this": -1.0})}, runs[0], runs, None, (), 0.05)
    assert ft["accepted"] == []                     # mean gap 0.1
    ft = _first_token_judgement({"512": _pos("this", {"this": -1.0})}, runs[0], runs, None, (), 0.11)
    assert ft["accepted"] == ["512"]


def _runs(model, engine):
    p = ROOT / "baselines" / model / "b200x8" / "artifacts" / engine / "api.prompt_lengths.logprobs_runs.json.gz"
    if not p.exists():
        pytest.skip(f"no {model} {engine} prompt_lengths reference in this tree")
    return json.loads(gzip.open(p).read())["runs"]


def test_recorded_references_hy4_511_and_glm53_512():
    # Hy4: vLLM (judging) and SGLang chose different first tokens at 511 on the same prompt
    v, s = _runs("hy4", "vllm"), _runs("hy4", "sglang")
    mine = {"511": _pos(" from", {" from": -0.641, " by": -0.870})}
    ft = _first_token_judgement(mine, v[0], v, s, ["511"], 0.05)
    assert ft["references_disagree"] == ["511"]
    # GLM-5.3: both references agree at 512, the judging one scores " the" and " this" alike
    v, s = _runs("glm53", "vllm"), _runs("glm53", "sglang")
    mine = {"512": _pos(" this", {" this": -1.117, " the": -1.242})}
    ft = _first_token_judgement(mine, v[0], v, s, ["512"], 0.05)
    assert ft["references_disagree"] == [] and ft["accepted"] == ["512"] and ft["ties"]["512"]["gap"] < 1e-6
