"""api.prompt_lengths reference recording: a recorded reference is
REFERENCE_RUNS cold runs whose first tokens agree at every length, or no reference (InfraError); a
reference without raw logprobs is refused for the logprob comparison while the first-token gate is
still judged; correctness.logprobs warns when the reference's own self MAE is near the gate."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from testkit.core import CaseRecorder, InfraError
from testkit.profiles import load_model
from testkit.suites import api, common, correctness

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = [143, 144, 145, 146, 511, 512]


def _seq(first, lp=-0.3):
    return [[first, lp, [[first, lp], ["zz", lp - 2.0]]]] + [["t", -0.1, [["t", -0.1], ["u", -2.5]]]] * 15


def test_runs_agree_per_length():
    a = {"143": _seq("a"), "144": _seq("b")}
    b = {"143": _seq("a"), "144": _seq("c")}
    out = api._length_runs_agree([a, copy.deepcopy(a), b])
    assert out["143"]["first_agree"] and out["143"]["sequence_agree"]
    assert not out["144"]["first_agree"] and out["144"]["first_tokens"] == ["b", "b", "c"]


class _Client:
    dialect = "sglang"

    def __init__(self):
        self.posts = []

    def post(self, path, body):
        self.posts.append(path)
        return types.SimpleNamespace(status_code=200)

    def completion_body(self, prompt, **kw):
        return {"prompt": prompt, **kw}


def _ctx(mode, firsts_by_run, *, lp=-0.3, baselines=None):
    """A stub context whose run_items returns, for run i, first token firsts_by_run[i][j] at length j."""
    ctx = types.SimpleNamespace(mode=mode, quick=True, options={})
    ctx.model = load_model("fake")
    ctx.model = copy.deepcopy(ctx.model)
    ctx.model.data.setdefault("correctness", {})["raw_corpus"] = "corpus"
    ctx.data = types.SimpleNamespace(json=lambda ds: {"prompts": [list(range(600))]}, excluded=lambda ds: set())
    ctx.client = _Client()
    ctx.rec = CaseRecorder("api.prompt_lengths", ctx.model, None)
    ctx.emitted = []
    ctx.emit_baseline = lambda metric, mean, **kw: ctx.emitted.append((metric, kw))
    ctx.baselines = baselines
    calls = {"i": 0}

    def run_items(_ctx, items, name=None, **kw):
        firsts = firsts_by_run[min(calls["i"], len(firsts_by_run) - 1)]
        calls["i"] += 1
        recs = []
        for j, it in enumerate(items):
            f = firsts[j]
            recs.append({"ok": True, "n_in": len(it["body"]["prompt"]),
                         "logprobs": {"tokens": [f] + ["t"] * 15, "token_logprobs": [lp] + [lp] * 15,
                                      "top_logprobs": [{f: lp, "zz": lp - 2.0}] + [{"t": lp, "u": lp - 2.0}] * 15}})
        return {"records": recs}
    ctx.calls = calls
    return ctx, run_items


def test_reference_is_three_cold_runs(monkeypatch):
    ctx, ri = _ctx("baseline", [list("abcdef")])
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    assert ctx.calls["i"] == api.REFERENCE_RUNS == 3
    assert ctx.client.posts == ["/flush_cache"] * 3
    (metric, kw), (metric_runs, kw_runs) = ctx.emitted
    assert metric == "logprobs" and kw["extra"]["reference_runs"] == 3, kw
    assert metric_runs == "logprobs_runs" and len(kw_runs["artifact_obj"]["runs"]) == 3, kw_runs
    assert ctx.rec.metrics["reference_first_tokens"]["143"] == ["a", "a", "a"]
    assert ctx.rec.metrics["reference_self_mae"] == 0.0 and kw["extra"]["reference_self_mae"] == 0.0
    assert ctx.rec.metrics["reference_first_logprob_spread"]["512"] == 0.0


def test_reference_self_noise_is_reported(monkeypatch):
    ctx, ri = _ctx("baseline", [list("abcdef")])
    lps = iter([-0.3, -0.7, -0.3])                  # run 2's logprobs 0.4 lower everywhere

    def noisy(c, items, name=None, **kw):
        lp = next(lps)
        out = ri(c, items, name=name, **kw)
        for r in out["records"]:
            r["logprobs"]["token_logprobs"] = [lp] * 16
        return out
    monkeypatch.setattr(common, "run_items", noisy)
    api.prompt_lengths(ctx)                           # first tokens agree: recorded, noise reported
    m = ctx.rec.metrics
    assert abs(m["reference_self_mae"] - 0.4) < 1e-9
    assert sorted(round(x, 6) for x in m["reference_self_mae_pairs"]) == [0.0, 0.4, 0.4]
    assert abs(m["reference_first_logprob_spread"]["143"] - 0.4) < 1e-9 and not ctx.rec.gates


def test_reference_not_reproducible_is_an_error(monkeypatch):
    ctx, ri = _ctx("baseline", [list("abcdef"), list("abcdef"), list("abcdeX")])
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match=r"not reproducible.*length\(s\) 512"):
        api.prompt_lengths(ctx)
    assert not ctx.emitted                      # no reference recorded


def test_reference_without_raw_logprobs(monkeypatch):
    # recording: an engine with one-hot logprobs cannot be the reference
    ctx, ri = _ctx("baseline", [list("abcdef")], lp=0.0)
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match="not raw"):
        api.prompt_lengths(ctx)
    # judging against such a reference: the first-token gate is judged, the logprob part is an ERROR
    ref = {str(n): [[f, 0.0, [[f, 0.0]]]] * 16 for n, f in zip(LENGTHS, "abcdef")}
    bl = types.SimpleNamespace(find=lambda c, m, engine=None: {"provenance": {"engine": "deepinfer"}},
                               artifact=lambda e: ref)
    ctx, ri = _ctx("run", [list("abcdef")], baselines=bl)
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match="deepinfer logprobs are not raw"):
        api.prompt_lengths(ctx)
    (g,) = ctx.rec.gates
    assert g["metric"] == "first_token_match" and g["pass"], g
    assert ctx.rec.metrics["reference_runs"] == 1


def test_judged_against_a_good_reference(monkeypatch):
    ref = {str(n): _seq(f) for n, f in zip(LENGTHS, "abcdef")}
    bl = types.SimpleNamespace(find=lambda c, m, engine=None: None if m == "logprobs_runs"
                               else {"provenance": {"engine": "sglang"}, "reference_runs": 3},
                               artifact=lambda e: ref)
    ctx, ri = _ctx("run", [list("abcdeX")], baselines=bl)
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    assert ctx.calls["i"] == 1 and not ctx.client.posts      # one run, no flush when judging
    assert ctx.rec.metrics["first_token_differs"] == ["512"] and ctx.rec.failed_gates
    assert ctx.rec.metrics["reference_runs"] == 3


def _lp_ctx(mode):
    ctx = types.SimpleNamespace(mode=mode, quick=True, options={})
    ctx.model = load_model("fake")
    ctx.rec = CaseRecorder("correctness.logprobs", ctx.model, None)
    ctx.emitted = []
    ctx.emit_baseline = lambda metric, mean, **kw: ctx.emitted.append((metric, mean, kw))
    return ctx


def test_logprobs_reference_self_noise_warning(monkeypatch):
    a = {"p": [["x", -1.0, [["x", -1.0], ["y", -2.0]]]] * 40}
    b = {"p": [["x", -1.045, [["x", -1.045], ["y", -2.0]]]] * 40}      # self MAE 0.045: 90% of 0.05
    seq = iter([a, b])
    monkeypatch.setattr(correctness, "_logprob_runs", lambda ctx: next(seq))
    ctx = _lp_ctx("baseline")
    correctness.logprobs(ctx)
    (_, mean, kw), = ctx.emitted
    assert abs(mean - 0.045) < 1e-9 and "self_mae_warning" in kw["extra"], kw
    assert any(n.startswith("warning: reference self MAE") for n in ctx.rec.notes) and not ctx.rec.gates
    seq = iter([a, a])
    monkeypatch.setattr(correctness, "_logprob_runs", lambda ctx: next(seq))
    ctx = _lp_ctx("baseline")
    correctness.logprobs(ctx)
    assert ctx.emitted[0][2]["extra"] is None and not ctx.rec.notes


def test_vllm_dialect_reference_is_cold_on_the_fake(tmp_path):
    """The vLLM dialect flushes with /reset_prefix_cache (served by vLLM in dev mode); the fake server
    answers it as SGLang's /flush_cache, so a MOCK recording on either dialect is cold."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "vllm", "--engine-version", "fake",
                    "--engine-config", "fake", "--weights-sha256", "w", "--dialect", "vllm", "--model", "fake", "--hw", "cpu",
                    "--launch", "fake", "--quick", "--suite", "api", "--only", "api.prompt_lengths",
                    "--out", str(tmp_path / "bl")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    c = json.loads((tmp_path / "bl" / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS", c
    entry = [e for e in json.loads((tmp_path / "baselines" / "fake" / "cpu" / "api.json").read_text())["entries"]
             if e["case"] == "api.prompt_lengths" and e["metric"] == "logprobs"][0]
    assert entry["flush"] == "/reset_prefix_cache" and entry["provenance"]["engine"] == "vllm", entry


def test_fake_baseline_then_run(tmp_path):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    args = ["--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick", "--suite", "api",
            "--only", "api.prompt_lengths"]
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                    "--engine-config", "fake", "--weights-sha256", "w", *args, "--out", str(tmp_path / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    bl = json.loads((tmp_path / "bl" / "result.json").read_text())
    c = bl["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["reference_runs"] == 3, c
    entry = [e for e in json.loads((tmp_path / "baselines" / "fake" / "cpu" / "api.json").read_text())["entries"]
             if e["case"] == "api.prompt_lengths" and e["metric"] == "logprobs"][0]
    assert entry["reference_runs"] == 3 and entry["flush"] == "/flush_cache", entry
    assert "mean of 3" in entry["reference_basis"] and entry["reference_self_mae"] is not None, entry
    subprocess.run([sys.executable, "-m", "testkit", "run", *args, "--out", str(tmp_path / "run")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    c = json.loads((tmp_path / "run" / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["reference_runs"] == 3, c
    assert c["metrics"]["first_token_differs"] == [], c
    assert c["metrics"]["mae_basis"] == "mean of 3 runs" and c["metrics"]["mae_single"] is not None, c


def test_mae_against_the_mean_of_the_runs(monkeypatch):
    def run(lp, last="t"):
        return {str(n): [[f, lp, [[f, lp]]]] + [["t", lp, [["t", lp]]]] * 14 + [[last, lp, [[last, lp]]]]
                for n, f in zip(LENGTHS, "abcdef")}
    runs = [run(-0.3), run(-0.7), run(-0.5, last="v")]      # the runs diverge at the last position
    mean = api._mean_reference(runs)
    assert abs(mean["143"][0][1] + 0.5) < 1e-9 and mean["143"][15][1] == -0.3   # run 1 beyond the common prefix
    entry = {"provenance": {"engine": "sglang", "job_ids": ["j"]}, "reference_runs": 3}

    def find(c, m, engine=None):
        return entry if m == "logprobs" else {"provenance": {"engine": "sglang", "job_ids": ["j"]}}
    bl = types.SimpleNamespace(find=find, artifact=lambda e: runs[0] if "reference_runs" in e else {"runs": runs},
                               all=lambda c, m: [entry])
    ctx, ri = _ctx("run", [list("abcdef")], lp=-0.5, baselines=bl)
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert m["mae_basis"] == "mean of 3 runs" and abs(m["mae_single"] - 0.2) < 1e-9, m
    assert m["mae_mean"] < 0.02 and m["mae"] == m["mae_mean"] and not ctx.rec.failed_gates, m


def _sel_ctx(mode, first_of, *, baselines=None, options=None):
    """Stub context over a corpus of three prompts; first_of(prompt index, run index, length) is the
    first token the stub server returns."""
    ctx, _ = _ctx(mode, [list("abcdef")], baselines=baselines)
    ctx.options = options or {}
    corpus = [[i] * 600 for i in range(3)]
    ctx.data = types.SimpleNamespace(json=lambda ds: {"prompts": corpus}, excluded=lambda ds: set())
    runs = {"n": 0}

    def run_items(_ctx, items, name=None, **kw):
        r = runs["n"]
        runs["n"] += 1
        recs = []
        for it in items:
            p = it["body"]["prompt"]
            f = first_of(p[0], r, len(p))
            recs.append({"ok": True, "n_in": len(p),
                         "logprobs": {"tokens": [f] + ["t"] * 15, "token_logprobs": [-0.3] * 16,
                                      "top_logprobs": [{f: -0.3, "zz": -2.3}] + [{"t": -0.3, "u": -2.3}] * 15}})
        return {"records": recs}
    return ctx, run_items, corpus


def test_a_length_takes_the_first_reproducible_prompt(monkeypatch):
    # prompt 0 is not reproducible at 512 (its first token changes run to run); prompt 1 is
    ctx, ri, corpus = _sel_ctx("baseline", lambda p, r, n: f"x{r}" if (p == 0 and n == 512) else f"p{p}n{n}")
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    (_, kw), (_, kw_runs) = ctx.emitted
    e = kw["extra"]
    s0, s1 = api._psha(corpus[0]), api._psha(corpus[1])
    assert e["prompt_by_length"]["512"] == s1 and e["prompt_by_length"]["511"] == s0, e
    assert e["replaced"]["512"]["prompt"] == s0 and e["replaced"]["512"]["first_tokens"] == ["x0", "x1", "x2"], e
    assert "first corpus prompt" in e["selection_rule"]
    assert kw["artifact_obj"]["512"][0][0] == "p1n512" and len(kw_runs["artifact_obj"]["runs"]) == 3
    # no reproducible prompt within the candidates: no reference
    ctx, ri, _ = _sel_ctx("baseline", lambda p, r, n: f"x{r}" if n == 512 else "a")
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match=r"no prompt whose 3 cold runs agree .* length\(s\) 512"):
        api.prompt_lengths(ctx)
    assert not ctx.emitted


def test_second_reference_must_reproduce_the_first(monkeypatch):
    first_tok = lambda p, r, n: f"p{p}n{n}"                                  # noqa: E731
    ctx, ri, corpus = _sel_ctx("baseline", first_tok)
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    (_, kw), _ = ctx.emitted
    entry = {"provenance": {"engine": "sglang"}, **kw["extra"]}
    art = kw["artifact_obj"]
    bl = types.SimpleNamespace(find=lambda c, m, engine=None: entry if engine == "sglang" else None,
                               artifact=lambda e: art)
    ctx, ri, _ = _sel_ctx("baseline", first_tok, baselines=bl, options={"api.prompt_lengths_agree_with": "sglang"})
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    assert ctx.emitted[0][1]["extra"]["agrees_with"] == "sglang"
    ctx, ri, _ = _sel_ctx("baseline", lambda p, r, n: "other" if n == 146 else first_tok(p, r, n), baselines=bl,
                          options={"api.prompt_lengths_agree_with": "sglang"})
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match=r"length\(s\) 146 \(agreeing with sglang\)"):
        api.prompt_lengths(ctx)


def test_engine_is_judged_on_the_reference_prompts(monkeypatch):
    ctx, ri, corpus = _sel_ctx("run", lambda p, r, n: f"p{p}n{n}")
    s0, s1 = api._psha(corpus[0]), api._psha(corpus[1])
    ref = {str(n): _seq(f"p1n{n}" if n == 512 else f"p0n{n}") for n in LENGTHS}
    entry = {"provenance": {"engine": "sglang"}, "reference_runs": 3,
             "prompt_by_length": {**{str(n): s0 for n in LENGTHS}, "512": s1},
             "replaced": {"512": {"prompt": s0, "first_tokens": ["x0", "x1", "x2"]}}}
    ctx.baselines = types.SimpleNamespace(find=lambda c, m, engine=None: entry if m == "logprobs" else None,
                                          artifact=lambda e: ref)
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert m["first_token_match"] == "6/6", m
    assert [g["pass"] for g in ctx.rec.gates if g["metric"] == "first_token_match"] == [True], ctx.rec.gates
    assert m["prompt_by_length"]["512"] == s1
    rep = m["replaced_report_only"]["512"]
    assert rep["engine_first"] == "p0n512" and rep["reference_first_tokens"] == ["x0", "x1", "x2"], rep
    assert all(g["metric"] != "replaced_report_only" for g in ctx.rec.gates)


def test_threshold_is_the_larger_of_the_gate_and_the_two_references_gap(monkeypatch):
    """MAE threshold = max(logprob_mae_max, MAE between two references'
    means); the judging reference is the profile's api.prompt_lengths_reference."""
    def run(lp):
        return {str(n): [[f, lp, [[f, lp]]]] + [["t", lp, [["t", lp]]]] * 15 for n, f in zip(LENGTHS, "abcdef")}
    v_runs = [run(-0.30), run(-0.32), run(-0.31)]            # judging reference (mean -0.31)
    s_runs = [run(-0.38), run(-0.39), run(-0.37)]            # second reference (mean -0.38): gap 0.07
    pbl = {str(n): "p0" for n in LENGTHS}
    ent = {"vllm": {"provenance": {"engine": "vllm", "job_ids": ["jv"]}, "reference_runs": 3, "prompt_by_length": pbl},
           "sglang": {"provenance": {"engine": "sglang", "job_ids": ["js"]}, "reference_runs": 3,
                      "prompt_by_length": pbl}}
    runs_of = {"vllm": v_runs, "sglang": s_runs}

    def find(c, m, engine=None):
        e = ent[engine or "sglang"]
        return e if m == "logprobs" else {"provenance": e["provenance"], "runs_of": e["provenance"]["engine"]}

    def artifact(e):
        return {"runs": runs_of[e["runs_of"]]} if "runs_of" in e else runs_of[e["provenance"]["engine"]][0]
    bl = types.SimpleNamespace(find=find, artifact=artifact, all=lambda c, m: list(ent.values()))
    ctx, ri = _ctx("run", [list("abcdef")], lp=-0.37, baselines=bl)   # 0.06 from the judging mean
    ctx.model.data.setdefault("api", {})["prompt_lengths_reference"] = "vllm"
    ctx.client.posts = []
    monkeypatch.setattr(common, "run_items", ri)
    # the stub's p0 is not the corpus prompt's sha: judge on the first prompt as an old reference does
    for e in ent.values():
        e["prompt_by_length"] = {}
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert m["inter_reference_mae"] is None and m["mae_threshold"] == 0.05      # no common prompts: the gate
    assert ctx.rec.failed_gates                                                # 0.06 > 0.05
    for e in ent.values():
        e["prompt_by_length"] = pbl
    monkeypatch.setattr(api, "_psha", lambda p: "p0")
    ctx, ri = _ctx("run", [list("abcdef")], lp=-0.37, baselines=bl)
    ctx.model.data.setdefault("api", {})["prompt_lengths_reference"] = "vllm"
    monkeypatch.setattr(common, "run_items", ri)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert ctx.rec.baseline_ref == "vllm"
    assert abs(m["inter_reference_mae"] - 0.07) < 1e-9 and abs(m["mae_threshold"] - 0.07) < 1e-9, m
    assert m["inter_reference"]["job_ids"] == ["jv", "js"] and abs(m["mae_mean"] - 0.06) < 1e-9, m
    g = [g for g in ctx.rec.gates if g["key"] == "logprob_mae_max"][0]
    assert g["pass"] and g["threshold"] == 0.07 and "inter_reference" in g["source"], g
    # a named judging engine without a reference is an ERROR
    ctx, ri = _ctx("run", [list("abcdef")], baselines=types.SimpleNamespace(find=lambda c, m, engine=None: None))
    ctx.model.data.setdefault("api", {})["prompt_lengths_reference"] = "vllm"
    monkeypatch.setattr(common, "run_items", ri)
    with pytest.raises(InfraError, match="no vllm api.prompt_lengths reference"):
        api.prompt_lengths(ctx)


def _two_refs(monkeypatch, b_diverges_at, *, engine_firsts=None, pbl_b=None, a_tail_lp=-0.50, a_tail_tok="t"):
    """The judging reference A (vllm) follows the engine's 16 tokens (unless a_tail_tok is not "t": then
    A leaves them at position 1); B (sglang) leaves them at position b_diverges_at. Engine lp -0.30;
    A -0.31 before B's divergence and a_tail_lp after it; B -0.32."""
    k = b_diverges_at

    def seq(f, tail, lps):
        return [[f, lps[0], [[f, lps[0]]]]] + [[t, v, [[t, v]]] for t, v in zip(tail, lps[1:])]
    a_lps = [-0.31] * k + [a_tail_lp] * (16 - k)
    a = {str(n): seq(f, [a_tail_tok] * 15, a_lps) for n, f in zip(LENGTHS, "abcdef")}
    b = {str(n): seq(f, ["t"] * (k - 1) + ["x"] * (16 - k), [-0.32] * 16) for n, f in zip(LENGTHS, "abcdef")}
    pbl = {str(n): "p0" for n in LENGTHS}
    ent = {"vllm": {"provenance": {"engine": "vllm", "job_ids": ["jv"]}, "reference_runs": 3, "prompt_by_length": pbl},
           "sglang": {"provenance": {"engine": "sglang", "job_ids": ["js"]}, "reference_runs": 3,
                      "prompt_by_length": pbl_b or pbl}}
    runs_of = {"vllm": [a, copy.deepcopy(a), copy.deepcopy(a)], "sglang": [b, copy.deepcopy(b), copy.deepcopy(b)]}

    def find(c, m, engine=None):
        e = ent[engine or "sglang"]
        return e if m == "logprobs" else {"provenance": e["provenance"], "runs_of": e["provenance"]["engine"]}

    def artifact(e):
        return {"runs": runs_of[e["runs_of"]]} if "runs_of" in e else runs_of[e["provenance"]["engine"]][0]
    bl = types.SimpleNamespace(find=find, artifact=artifact, all=lambda c, m: list(ent.values()))
    monkeypatch.setattr(api, "_psha", lambda p: "p0")
    ctx, ri = _ctx("run", [engine_firsts or list("abcdef")], lp=-0.30, baselines=bl)
    ctx.model.data.setdefault("api", {})["prompt_lengths_reference"] = "vllm"
    monkeypatch.setattr(common, "run_items", ri)
    return ctx


def test_mae_and_threshold_on_the_same_positions(monkeypatch):
    """The engine's MAE and the threshold's inter-reference MAE are taken on one position set: the
    common prefix of the engine and every run of both references. Red before 2026-11-29: the engine's
    MAE ran over all 16 positions it shares with A (0.1525 > 0.05, FAIL) while the threshold came from
    the 4 positions A shares with B; on the shared 4 per length the engine is 0.01 (PASS)."""
    ctx = _two_refs(monkeypatch, 4)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert abs(m["mae_engine_prefix"] - (4 * 0.01 + 12 * 0.2) / 16) < 1e-9 and m["positions_engine_prefix"] == 96, m
    assert m["positions"] == 24 and m["shared_positions_by_length"] == {str(n): 4 for n in LENGTHS}, m
    assert abs(m["mae"] - 0.01) < 1e-9 and abs(m["inter_reference_mae"] - 0.01) < 1e-9 and m["mae_threshold"] == 0.05, m
    assert m["positions_rule"] == api.SHARED_POSITIONS_RULE and m["inter_reference"]["positions"] == 24
    assert not ctx.rec.failed_gates, ctx.rec.gates


def test_too_few_shared_positions_fall_back_to_the_judging_reference(monkeypatch):
    """As with references that share at most 28 positions: the two references share 3 positions per
    length (18 < MIN_POSITIONS) while the engine follows the judging reference for all 16. The case
    then takes the one-reference rule: the engine's common prefix with the judging reference (96
    positions), threshold the gate alone, positions_rule_used says so. Red before the fallback: InfraError."""
    ctx = _two_refs(monkeypatch, 3, a_tail_lp=-0.31)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert m["positions_rule_used"] == "judging_reference_fallback", m
    assert m["positions"] == 96 and abs(m["mae"] - 0.01) < 1e-9 and m["mae_threshold"] == 0.05, m
    assert m["inter_reference_mae"] is None and m["shared_positions_report_only"]["positions"] == 18, m
    assert not [g for g in ctx.rec.gates if not g["pass"]], ctx.rec.gates
    # the fallback is never looser: an engine 0.2 off the judging reference after the shared prefix fails
    ctx = _two_refs(monkeypatch, 3)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert m["positions_rule_used"] == "judging_reference_fallback" and abs(m["mae"] - (3 * 0.01 + 13 * 0.2) / 16) < 1e-9
    assert [g["metric"] for g in ctx.rec.gates if not g["pass"]] == ["mae"], ctx.rec.gates
    # enough shared positions: the shared rule, recorded as such
    ctx = _two_refs(monkeypatch, 4)
    api.prompt_lengths(ctx)
    assert ctx.rec.metrics["positions_rule_used"] == "shared_positions"


def test_too_few_positions_after_the_fallback_is_an_error(monkeypatch):
    """The engine leaves the judging reference at position 1 too (6 positions): InfraError, not PASS or
    FAIL; with a first token that differs, the first-token gate fails and the MAE is not judged."""
    ctx = _two_refs(monkeypatch, 3, a_tail_tok="y")
    with pytest.raises(InfraError, match="too few to judge.*judging_reference_fallback"):
        api.prompt_lengths(ctx)
    assert ctx.rec.metrics["positions"] == 6 and ctx.rec.metrics["min_positions"] == api.MIN_POSITIONS
    ctx = _two_refs(monkeypatch, 3, engine_firsts=list("abcdeQ"), a_tail_tok="y")
    api.prompt_lengths(ctx)
    assert [g["metric"] for g in ctx.rec.gates if not g["pass"]] == ["first_token_match"], ctx.rec.gates
    assert all(g["key"] != "logprob_mae_max" for g in ctx.rec.gates)


def test_a_length_with_different_reference_prompts_is_reported_only(monkeypatch):
    """Where the two references chose different prompts the second has no positions on the engine's
    prompt: that length is compared with the judging reference and reported only."""
    pbl_b = {**{str(n): "p0" for n in LENGTHS}, "512": "p1"}
    ctx = _two_refs(monkeypatch, 4, pbl_b=pbl_b)
    api.prompt_lengths(ctx)
    m = ctx.rec.metrics
    assert "512" not in m["shared_positions_by_length"] and m["positions"] == 20, m
    rep = m["one_reference_lengths_report_only"]
    assert rep["lengths"] == ["512"] and rep["positions"] == 16, rep
    assert not ctx.rec.failed_gates, ctx.rec.gates
