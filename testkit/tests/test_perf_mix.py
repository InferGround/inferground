"""perf.mix: window accounting, the batch-means test, and the gate against a competitor baseline
recorded on the fake server (a slow sampled phase and late first tokens fail, a clean run passes)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from testkit.core import InfraError
from testkit.suites.perf_mix import (compare, kind_tail_p, known_gaps, known_key, length_band, one_sided_p,
                                     summarise, tokens_in)

ROOT = Path(__file__).resolve().parents[1]
PHASES = "greedy,t07,schema10,disconnect5,soak_mix"


def test_window_accounting():
    # a stream with 4 chunks at t = 10.5, 11.5, 12.5, 13.5 and 8 tokens: 2 chunks in [11, 13)
    rec = {"ok": True, "n_out": 8, "t0": 10.0, "ttft": 0.5, "itl": [1.0, 1.0, 1.0], "latency": 3.6}
    from testkit.suites.perf_mix import chunk_times
    ch = chunk_times(rec)
    assert ch == [10.5, 11.5, 12.5, 13.5]
    assert tokens_in(rec, ch, 11.0, 13.0) == 4.0
    # not streamed: by time overlap
    rec = {"ok": True, "n_out": 10, "t0": 0.0, "latency": 10.0}
    assert abs(tokens_in(rec, [], 5.0, 20.0) - 5.0) < 1e-9
    assert tokens_in({**rec, "ok": False}, [], 0.0, 10.0) == 0.0
    s = summarise([{"ok": True, "n_out": 8, "t0": 0.0, "ttft": 0.5, "itl": [1.0] * 7, "latency": 8.0, "kind": "a"}],
                  0.0, 8.0, 4)
    assert s["output_tok_per_s"] == 1.0 and s["batches"]["output_tok_per_s"] == [1.0] * 4, s
    assert s["batches"]["ttft_p50_s"] == [0.5, None, None, None] and s["ttft_p50_s"] == 0.5, s


def test_rate_less_the_token_that_ended_a_reply():
    """One token less per reply that ended by itself; a reply at max_tokens or cut keeps all of its."""
    base = {"ok": True, "n_out": 8, "t0": 0.0, "ttft": 0.5, "itl": [1.0] * 7, "latency": 8.0}
    s = summarise([{**base, "finish": "stop"}, {**base, "finish": "tool_calls"}, {**base, "finish": "length"},
                   {**base, "finish": None, "disconnected": True}], 0.0, 8.0, 4)
    assert s["output_tok_per_s"] == 4.0 and s["output_tok_per_s_less_stop_token"] == 3.8, s   # (32 - 2) / 8
    half = summarise([{**base, "finish": "stop"}], 0.0, 4.0, 2)   # half of the reply in the window
    assert half["output_tok_per_s"] == 1.0 and half["output_tok_per_s_less_stop_token"] == 0.9, half


def test_input_and_total_rates_count_prompts_by_first_token():
    """input / total tok/s (report only): a prompt counts in the window its first token came in;
    a request without usage prompt tokens is counted apart, a request before the window not at all."""
    recs = [{"ok": True, "n_out": 8, "n_in": 100, "t0": 0.0, "ttft": 0.5, "itl": [1.0] * 7, "latency": 8.0},
            {"ok": True, "n_out": 8, "t0": 1.0, "ttft": 0.5, "itl": [1.0] * 7, "latency": 8.0},
            {"ok": True, "n_out": 2, "n_in": 1000, "t0": -10.0, "ttft": 0.5, "itl": [1.0], "latency": 2.0}]
    s = summarise(recs, 0.0, 10.0, 2)
    assert s["input_tok_per_s"] == 10.0 and s["input_unknown_requests"] == 1, s
    assert s["total_tok_per_s"] == round(10.0 + s["output_tok_per_s"], 1), s


def test_batch_means_test():
    ref = {"output_tok_per_s": [100.0, 102, 98, 101, 99, 100], "ttft_p50_s": [0.10, 0.11, 0.09, 0.10, 0.10, 0.10],
           "ttft_p90_s": [0.2, 0.21, 0.19, 0.2, 0.2, 0.2]}
    same = compare(ref, ref, 0.02, 0.05)
    assert all(v["p"] > 0.5 for v in same.values()), same
    slow = {**ref, "output_tok_per_s": [v * 0.7 for v in ref["output_tok_per_s"]]}
    assert compare(slow, ref, 0.02, 0.05)["output_tok_per_s"]["p"] < 1e-4
    late = {**ref, "ttft_p90_s": [v * 2 for v in ref["ttft_p90_s"]]}
    t = compare(late, ref, 0.02, 0.05)
    assert t["ttft_p90_s"]["p"] < 1e-4 and t["ttft_p50_s"]["p"] > 0.5, t
    # faster or earlier than the reference is never a failure
    fast = {"output_tok_per_s": [v * 1.3 for v in ref["output_tok_per_s"]],
            "ttft_p50_s": [v / 2 for v in ref["ttft_p50_s"]], "ttft_p90_s": [v / 2 for v in ref["ttft_p90_s"]]}
    assert all(v["p"] > 0.99 for v in compare(fast, ref, 0.0, 0.0).values())
    # no first token in the window at all
    assert compare({**ref, "ttft_p50_s": [None] * 6}, ref, 0.02, 0.05)["ttft_p50_s"]["p"] == 0.0
    assert one_sided_p([1.0], [1.0, 2.0], "less") is None
    assert one_sided_p([1.0, 1.0], [2.0, 2.0], "less") == 0.0


def test_kind_and_length_band_ttft():
    # a minority kind with late first tokens: invisible in the phase p90, visible per kind and band
    recs = [{"ok": True, "n_out": 4, "n_in": 100, "t0": 0.0, "ttft": 0.1, "itl": [0.1] * 3, "latency": 0.4,
             "kind": "sharegpt"} for _ in range(98)]
    recs += [{"ok": True, "n_out": 4, "n_in": 6000, "t0": 0.0, "ttft": 50.0, "itl": [0.1] * 3, "latency": 50.3,
              "kind": "long"} for _ in range(2)]
    recs += [{"ok": True, "n_out": 4, "n_in": None, "t0": 0.0, "ttft": 0.2, "itl": [], "latency": 0.2,
              "kind": "disconnect", "disconnected": True}]
    s = summarise(recs, 0.0, 100.0, 4)
    assert s["ttft_p90_s"] < 1.0, s["ttft_p90_s"]
    assert s["by_kind"]["long"]["ttft_s"] == {"n": 2, "p50": 50.0, "p90": 50.0, "p99": 50.0}, s["by_kind"]["long"]
    assert s["by_kind"]["long"]["latency_s"] == {"n": 2, "p50": 50.3, "p90": 50.3, "p99": 50.3}, s["by_kind"]["long"]
    bands = s["by_prompt_len"]
    assert list(bands) == ["le2048", "gt2048", "unknown"], bands
    assert bands["gt2048"]["requests"] == 2 and bands["gt2048"]["ttft_s"]["p50"] == 50.0, bands
    assert bands["le2048"]["requests"] == 98 and bands["unknown"]["requests"] == 1, bands
    assert [length_band({"n_in": n}) for n in (2048, 2049, None)] == ["le2048", "gt2048", "unknown"]
    # the per-kind test: all later than the reference's p90 fails; the reference's own spread passes
    p, above = kind_tail_p([50.0] * 20, 20, 2.0, 0.0)
    assert above == 20 and p < 1e-10, p
    ref = [0.1 * i for i in range(1, 101)]
    assert kind_tail_p(ref, 100, 9.0, 0.0)[0] > 0.3
    assert kind_tail_p([], 5, 2.0, 0.0) == (0.0, 0)      # requests, none reached a first token
    assert kind_tail_p([], 0, 2.0, 0.0) == (None, 0)


def _run(tmp_path: Path, name: str, cmd: str, faults=(), sets=(), engine=None) -> dict:
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / name
    argv = [sys.executable, "-m", "testkit", cmd, "--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick",
            "--suite", "perf", "--only", "perf.mix", "--out", str(out)]
    if engine:
        # the reference is recorded the way an SGLang one is (its request dialect)
        argv += ["--engine", engine, "--engine-version", "selftest", "--engine-commit", "selftest",
                 "--engine-config", "fake server", "--dialect", engine]
    for f in faults:
        argv += ["--fake-fault", f]
    for s in sets:
        argv += ["--set", s]
    p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    res = out / "result.json"
    assert res.exists(), p.stdout[-2000:] + p.stderr[-2000:]
    return json.loads(res.read_text())["cases"][0]


def test_mix_gate(tmp_path):
    # no competitor baseline yet: the gate cannot run
    c = _run(tmp_path, "none", "run", sets=["perf.mix_phases=greedy"])
    assert c["verdict"] == "ERROR" and "no competitor perf.mix baseline" in c["reason"], c

    ref = _run(tmp_path, "ref", "baseline", sets=[f"perf.mix_phases={PHASES}"], engine="sglang")
    assert ref["verdict"] == "PASS", ref
    doc = json.loads((tmp_path / "baselines" / "fake" / "cpu" / "perf.json").read_text())
    names = {e["metric"] for e in doc["entries"] if e["case"] == "perf.mix"}
    phase_names = {n for n in names if ".kind." not in n}
    assert len(phase_names) == 15 and all(e["provenance"]["engine"] == "sglang" for e in doc["entries"]), names
    assert {"soak_mix.kind.sharegpt.ttft_p90_s", "soak_mix.kind.long.latency_p90_s"} <= names, names   # per kind
    kinds = ref["metrics"]["phases"]["soak_mix"]["by_kind"]
    assert {"sharegpt", "long", "disconnect"} <= set(kinds), kinds

    runs = {
        "clean": ([], [f"perf.mix_phases={PHASES}"]),
        # 8 quick batches of 1 s leave the Welch test few degrees of freedom: a narrower tolerance for the
        # fault runs (the clean run keeps the profile's wide one against CPU timing noise)
        "sampled_slow": (["mix_sampled_slow"], ["perf.mix_phases=greedy,t07", "perf.mix_tok_s_tolerance=0.2"]),
        "slow_first": (["mix_slow_first"], ["perf.mix_phases=greedy"]),
        "other_conc": ([], ["perf.mix_phases=greedy", "perf.mix_concurrency=4"]),
        # long documents (about 2 % of soak_mix's requests) wait: only the per-kind gate sees it
        "long_starved": (["mix_long_starved"], ["perf.mix_phases=soak_mix"]),
    }
    with ThreadPoolExecutor(len(runs)) as ex:
        futs = {k: ex.submit(_run, tmp_path, k, "run", f, s) for k, (f, s) in runs.items()}
        res = {k: f.result() for k, f in futs.items()}

    # The verdicts against the reference depend on the machine's load when each was measured (the
    # reference minutes before the runs, the four runs at once): the end-to-end checks here are the
    # ones load cannot flip (a fault only slows a run further; another concurrency is refused), and
    # which phase / metric a fault hits is judged between the runs measured together, by compare().
    c = res["clean"]
    assert c["verdict"] in ("PASS", "FAIL"), c
    assert set(c["metrics"]["vs_reference"]) == set(PHASES.split(",")) and c["baseline_ref"] == "sglang", c
    assert all(set(v) == {"sglang"} for v in c["metrics"]["vs_reference_all"].values()), c
    assert c["metrics"]["comparisons"] == 15 and "known_gap" not in c["metrics"], c
    assert isinstance(c["metrics"]["behind_not_significant"], list), c
    assert all("mean_behind_pct" in v["output_tok_per_s"] for v in c["metrics"]["vs_reference"].values()), c
    kt = c["metrics"]["vs_reference_kind_p90"]
    assert kt["soak_mix.sharegpt.ttft@sglang"]["n"] > 0 and kt["soak_mix.long.latency@sglang"]["n"] > 0, kt   # long: not streamed
    assert any(g["key"] == "mix_kind_pvalue_min" for g in c["gates"]), c["gates"]
    bands = c["metrics"]["phases"]["soak_mix"]["by_prompt_len"]
    assert set(bands) <= {"le2048", "gt2048", "unknown"} and sum(b["requests"] for b in bands.values()) \
        == c["metrics"]["phases"]["soak_mix"]["requests"], bands
    assert res["sampled_slow"]["verdict"] == "FAIL", res["sampled_slow"]
    assert res["slow_first"]["verdict"] == "FAIL", res["slow_first"]
    c = res["long_starved"]
    assert c["verdict"] == "FAIL", c
    kt = c["metrics"]["vs_reference_kind_p90"]["soak_mix.long.latency@sglang"]
    assert kt["p"] < 0.001 and kt["above"] >= 0.8 * kt["n"], kt   # a few documents are under 2048 tokens
    assert next(g for g in c["gates"] if g["key"] == "mix_kind_pvalue_min")["pass"] is False, c["gates"]
    # a baseline of another concurrency is never compared with
    c = res["other_conc"]
    assert c["verdict"] == "ERROR" and "concurrency" in c["reason"], c

    def batches(name, phase):
        return res[name]["metrics"]["phases"][phase]["batches"]

    def p_bonf(t):
        return min(1.0, 3 * min(v["p"] for v in t.values()))

    # two clean greedy phases measured side by side: not significantly apart (the profile's tolerance)
    t = compare(batches("sampled_slow", "greedy"), batches("clean", "greedy"), 0.5, 0.5)
    assert p_bonf(t) >= 0.001, t
    # sampled requests decode slowly: the t07 rate fails against the clean run's t07
    t = compare(batches("sampled_slow", "t07"), batches("clean", "t07"), 0.2, 0.5)
    assert t["output_tok_per_s"]["p"] < 0.001 and min(t.items(), key=lambda kv: kv[1]["p"])[0] == "output_tok_per_s", t
    # every first token late: greedy TTFT fails against the clean run's greedy
    t = compare(batches("slow_first", "greedy"), batches("clean", "greedy"), 0.5, 0.5)
    assert min(t.items(), key=lambda kv: kv[1]["p"])[0].startswith("ttft_p") and p_bonf(t) < 0.001, t


def test_soak_mix_long_chars(tmp_path):
    # perf.mix_long_chars cuts the soak mix's long documents; unset, the sequence is the soak's own
    from types import SimpleNamespace
    from testkit.client import Client
    from testkit.data import DataStore
    from testkit.suites.perf_mix import phase_items

    def ctx(model, options=None):
        return SimpleNamespace(model=model, options=options or {}, data=DataStore(os.environ.get("TESTKIT_DATA")),
                               client=Client("http://127.0.0.1:1", served_name="m"), has=lambda f: True)

    def longest(items):
        return max(len(i["body"]["messages"][0]["content"]) for i in items if i["kind"] == "long")

    base = phase_items(ctx({"stability.long_chars": 60000}), "soak_mix")
    same = phase_items(ctx({"stability.long_chars": 60000}), "soak_mix")
    assert json.dumps(base, sort_keys=True) == json.dumps(same, sort_keys=True)
    cut = phase_items(ctx({"stability.long_chars": 60000, "perf.mix_long_chars": 2000}), "soak_mix")
    assert longest(cut) <= 2000 + len("\n\nSummarise briefly.") < longest(base)
    assert [i["kind"] for i in cut] == [i["kind"] for i in base]   # same mix, only the documents shorter
    opt = phase_items(ctx({"stability.long_chars": 60000}, {"perf.mix_long_chars": "2000"}), "soak_mix")
    assert json.dumps(opt, sort_keys=True) == json.dumps(cut, sort_keys=True)


def test_mix_cache_on_arm(tmp_path):
    """--set perf.mix_prefix_cache=on: the server keeps its prefix cache (no cache-off config, no
    restart), the mix is measured with no competitor comparison (PASS without a baseline); the
    default arm still needs the competitor baseline."""
    c = _run(tmp_path, "on", "run", sets=["perf.mix_phases=greedy", "perf.mix_prefix_cache=on"])
    assert c["verdict"] == "PASS", c
    m = c["metrics"]
    assert m["prefix_cache"]["state"] == "on" and m["prefix_cache"]["arm"] == "on", m["prefix_cache"]
    assert "prefix_cache_restart" not in m and "vs_reference" not in m, m
    assert any("measured only" in n for n in m.get("notes", [])), m
    c = _run(tmp_path, "bad", "run", sets=["perf.mix_phases=greedy", "perf.mix_prefix_cache=maybe"])
    assert c["verdict"] == "ERROR" and "on or off" in c["reason"], c


def test_known_gaps_keys():
    from types import SimpleNamespace

    def ctx(model=None, options=None):
        return SimpleNamespace(model=model or {}, options=options or {})

    assert known_gaps(ctx()) == {}
    k = known_gaps(ctx({"perf.mix_known_gaps": {"soak_mix@deepinfer": "why"}}))
    assert k == {"soak_mix@deepinfer": "why"}
    assert known_key("soak_mix.output_tok_per_s@deepinfer", k) == "soak_mix@deepinfer"
    assert known_key("soak_mix.long.latency@deepinfer", k) == "soak_mix@deepinfer"   # its kinds too
    assert known_key("soak_mix.output_tok_per_s@sglang", k) is None
    assert known_key("greedy.output_tok_per_s@deepinfer", k) is None
    k = known_gaps(ctx(options={"perf.mix_known_gaps": "t07.ttft_p90_s@sglang, greedy@vllm"}))
    assert set(k) == {"t07.ttft_p90_s@sglang", "greedy@vllm"}
    assert known_key("t07.ttft_p90_s@sglang", k) and not known_key("t07.ttft_p50_s@sglang", k)
    for bad in ("soak_mix", "soak_mix@inferground", "warp@sglang", "soak_mix.a.b@sglang"):
        try:
            known_gaps(ctx({"perf.mix_known_gaps": {bad: "x"}}))
        except InfraError:
            continue
        raise AssertionError(bad)


def test_mix_every_reference(tmp_path):
    """Two competitors with matching baselines: each phase is compared with both, the Bonferroni
    factor counts both, the stronger one decides; a known gap is reported, not gated."""
    ph = "perf.mix_phases=greedy,t07"
    # SGLang recorded slow on sampled requests, DeepInfer clean
    a = _run(tmp_path, "ref_sg", "baseline", ["mix_sampled_slow"], [ph], engine="sglang")
    b = _run(tmp_path, "ref_di", "baseline", (), [ph], engine="deepinfer")
    assert a["verdict"] == "PASS" and b["verdict"] == "PASS", (a, b)
    sets = [ph, "perf.mix_tok_s_tolerance=0.2"]
    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(_run, tmp_path, "slow", "run", ["mix_sampled_slow"], sets)
        f2 = ex.submit(_run, tmp_path, "slow_known", "run", ["mix_sampled_slow"],
                       sets + ["perf.mix_known_gaps=t07.output_tok_per_s@deepinfer"])
        c, k = f1.result(), f2.result()
    m = c["metrics"]
    assert c["baseline_ref"] == "deepinfer,sglang" and m["comparisons"] == 12, c
    assert all(set(v) == {"sglang", "deepinfer"} for v in m["vs_reference_all"].values()), m["vs_reference_all"]
    # the sampled phase is slow against the clean DeepInfer, not against the equally slow SGLang
    assert m["vs_reference_all"]["t07"]["deepinfer"]["output_tok_per_s"]["p"] < 1e-4, m["vs_reference_all"]
    assert m["vs_reference"]["t07"]["engine"] == "deepinfer", m["vs_reference"]
    assert c["verdict"] == "FAIL" and m["worst"].endswith("@deepinfer"), (c["verdict"], m["worst"])
    m = k["metrics"]
    g = m["known_gap"]["t07.output_tok_per_s@deepinfer"]
    assert g["known_gap"] == "t07.output_tok_per_s@deepinfer" and g["significant"] is True, g
    assert m["worst"] != "t07.output_tok_per_s@deepinfer" and m["comparisons"] == 12, m
    assert not any("did not reproduce" in n for n in m.get("notes", [])), m.get("notes")
