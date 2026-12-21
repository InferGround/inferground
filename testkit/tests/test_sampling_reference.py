"""correctness.sampling.reference names the prompt of every p-value and KL it reports; the gates do not move."""

from __future__ import annotations

from testkit.core import CaseRecorder
from testkit.suites import correctness as co

PROMPTS = co.SAMPLING_PROMPTS[:2]
SAME = {"1": 500, "2": 500}
OFF = {"1": 600, "2": 400}


class _Baselines:
    engine_pref = ["sglang", "vllm"]

    def __init__(self, hists):
        self.hists = hists

    def all(self, case, metric):
        return [{"provenance": {"engine": e}} for e in self.hists]

    def artifact(self, entry):
        return self.hists[entry["provenance"]["engine"]]


class _Model:
    def get(self, key, default=None):
        return default


def _run(mine, **refs):
    class C:
        mode, model, baselines, shared = "run", _Model(), _Baselines(refs), {"sampling_hists": mine}
    c = C()
    c.rec = CaseRecorder("correctness.sampling.reference", c.model, c.baselines)
    co.sampling_reference(c)
    return c.rec


def test_each_prompt_is_named_with_one_reference():
    rec = _run({PROMPTS[0]: SAME, PROMPTS[1]: OFF}, sglang={p: SAME for p in PROMPTS})
    a, b = rec.metrics["by_prompt"]
    assert [a["prompt"], b["prompt"]] == PROMPTS
    assert a["p"] == 1.0 and a["kl"] == 0.0 and 0 < b["p"] < 0.0005 and b["kl"] > 0
    assert float(f"{b['p']:.3g}") == b["p"]          # three significant digits: a small p does not round to 0
    assert len(rec.metrics["pvalues"]) == 2 and [g["key"] for g in rec.gates] == ["sampling_chi2_pvalue_min"]
    assert rec.failed_gates


def test_a_prompt_the_reference_lacks_is_not_mistaken_for_another():
    rec = _run({PROMPTS[0]: SAME, PROMPTS[1]: OFF}, sglang={PROMPTS[1]: SAME})
    assert [r["prompt"] for r in rec.metrics["by_prompt"]] == [PROMPTS[1]]


def test_two_references_add_their_own_kl():
    rec = _run({PROMPTS[0]: SAME}, sglang={PROMPTS[0]: SAME}, vllm={PROMPTS[0]: OFF})
    row, = rec.metrics["by_prompt"]
    assert row["kl_reference_pair"] > row["kl"] == 0.0
    assert [g["key"] for g in rec.gates] == ["kl_above_reference_pair"] and not rec.failed_gates
