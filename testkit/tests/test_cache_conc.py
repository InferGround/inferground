"""cache.concurrent_hit when a server reports no cached tokens."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_concurrent_hit_without_cache_report(tmp_path):
    """No cached_tokens at all: the engine under test fails cache.concurrent_hit; a reference
    (baseline mode) is non-compliant and skips the case instead of failing the row."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    common = ["--model", "fake", "--hw", "cpu", "--launch", "fake", "--quick", "--fake-fault", "no_cache_report",
              "--suite", "cache", "--only", "cache.concurrent_hit"]
    subprocess.run([sys.executable, "-m", "testkit", "run", *common, "--out", str(tmp_path / "run")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    run = json.loads((tmp_path / "run" / "result.json").read_text())
    assert run["cases"][0]["verdict"] == "FAIL", run["cases"]
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                    "--engine-config", "fake", *common, "--out", str(tmp_path / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    bl = json.loads((tmp_path / "bl" / "result.json").read_text())
    assert bl["cases"][0]["verdict"] == "SKIP" and "non-compliant" in bl["cases"][0]["reason"], bl["cases"]


def test_prefix_cache_not_implemented_switch(tmp_path):
    """cache.prefix_cache = "not_implemented": the engine under test's cache cases are not run and
    are ERROR (never PASS); a reference run (baseline mode) runs them as usual."""
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    text = text.replace("[cache]\n", '[cache]\nprefix_cache = "not_implemented"\n', 1) if "[cache]\n" in text \
        else text + '\n[cache]\nprefix_cache = "not_implemented"\n'
    prof = tmp_path / "fake-nocache.toml"
    prof.write_text(text)
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    common = ["--model", str(prof), "--hw", "cpu", "--launch", "fake", "--quick", "--suite", "cache",
              "--only", "cache.multi_turn"]
    subprocess.run([sys.executable, "-m", "testkit", "run", *common, "--out", str(tmp_path / "run")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    run = json.loads((tmp_path / "run" / "result.json").read_text())
    assert run["verdict"] == "ERROR" and run["cases"][0]["verdict"] == "ERROR", run["cases"]
    assert "not implemented" in run["cases"][0]["reason"]
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                    "--engine-config", "fake", "--weights-sha256", "w", *common, "--out", str(tmp_path / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    bl = json.loads((tmp_path / "bl" / "result.json").read_text())
    assert bl["cases"][0]["verdict"] == "PASS", bl["cases"]


def test_perf_flush_without_prefix_cache(tmp_path):
    """/flush_cache answering 400 "no prefix cache to flush" is noted, not a failure of perf.official."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake",
                    "--quick", "--fake-fault", "no_prefix_cache", "--suite", "perf", "--only", "perf.official",
                    "--out", str(tmp_path / "run")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    case = json.loads((tmp_path / "run" / "result.json").read_text())["cases"][0]
    assert case["id"] == "perf.official" and case["verdict"] != "FAIL" and "reason" in case, case
    assert "no prefix cache to flush" in case["metrics"]["runs"][0]["flush"], case["metrics"]["runs"][0]


def test_cache_equiv_without_cache_report(tmp_path):
    """No cached_tokens at all: cache_equiv.device_logprobs says the engine does not report them
    (not "0 hits")."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                    "--engine-config", "fake", "--weights-sha256", "w", "--model", "fake", "--hw", "cpu",
                    "--launch", "fake", "--quick", "--fake-fault", "no_cache_report", "--suite", "correctness",
                    "--only", "correctness.cache_equiv.device_logprobs", "--out", str(tmp_path / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    bl = json.loads((tmp_path / "bl" / "result.json").read_text())
    c = bl["cases"][0]
    assert c["verdict"] == "FAIL" and "does not report cached tokens" in c["reason"], bl["cases"]


def test_cache_logprob_exact_mode(tmp_path):
    """gates.cache_logprob_exact: device_logprobs requires mae_hit 0 and every argmax kept, with or
    without a reference (reported only); a hit that changes the model state fails."""
    for released in ("dsv41f", "dsv4pro", "glm53"):   # their reference-relative gates are unchanged
        assert "cache_logprob_exact" not in (ROOT / "profiles" / "models" / f"{released}.toml").read_text()
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "\n[gates]\n" in text
    prof = tmp_path / "fake-exact.toml"
    prof.write_text(text.replace("\n[gates]\n", "\n[gates]\ncache_logprob_exact = true\n", 1))
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    common = ["--model", str(prof), "--hw", "cpu", "--launch", "fake", "--quick", "--suite", "correctness",
              "--only", "correctness.cache_equiv.device_logprobs"]

    def run(out, *extra):
        subprocess.run([sys.executable, "-m", "testkit", "run", *common, *extra, "--out", str(tmp_path / out)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        return json.loads((tmp_path / out / "result.json").read_text())["cases"][0]

    c = run("no-ref")   # no reference recorded: the bitwise gates still judge
    assert c["verdict"] == "PASS", c
    gates = {g["key"]: g for g in c["gates"]} if isinstance(c.get("gates"), list) else c["gates"]
    assert gates["cache_logprob_mae"]["threshold"] == 0.0 and gates["cache_logprob_mae"]["source"] == "bitwise"
    c = run("corrupt", "--fake-fault", "cache_corrupt")
    assert c["verdict"] == "FAIL" and not {g["key"]: g for g in c["gates"]}["cache_logprob_mae"]["pass"], c


def test_released_profiles_have_no_unwired_prefix_cache():
    """No released model profile keeps cache.prefix_cache = "not_implemented": with it the cache suite
    and correctness.cache_equiv.* would not judge that engine at all (a missing gate, not a pass)."""
    sys.path.insert(0, str(ROOT))
    from testkit import profiles

    listed = {ln.strip() for ln in (ROOT / "INTERNAL-ONLY.txt").read_text().splitlines()
              if ln and not ln[0].isspace() and " " not in ln.strip()}
    bad = []
    for name in profiles.list_profiles("model"):
        if name in ("fake", "mock") or f"profiles/models/{name}.toml" in listed:
            continue
        if profiles.load_model(name).get("cache.prefix_cache") == "not_implemented":
            bad.append(name)
    assert not bad, f"released profiles with the prefix cache transition switch on: {bad}"


def test_eviction_working_set_is_capped():
    """cache.eviction_pressure caps its working set (cache.eviction_max_docs, default 4096); an
    engine whose 2x-host-tier size stays below it keeps the size it had."""
    import re

    src = (ROOT / "testkit" / "suites" / "cache.py").read_text()
    assert re.search(r'cache\.eviction_max_docs", 4096\)\)', src) and "n_docs = min(n_docs, cap)" in src
    # 2 x 512G / 55296 B per token / (32000 // 4) tokens per document + 1 = 2486 < 4096: unchanged
    assert int(2 * 512 * 2 ** 30 // 55296 // (32000 // 4)) + 1 == 2486


def test_cache_equiv_records_hit_ratio(tmp_path):
    """cache_equiv.device and device_logprobs record their hit counts as k/n (hit_ratio_k_of_n,
    corpus_hits), so a FAIL of the 90% hit check shows whether hits were short."""
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                    "--engine-config", "fake", "--weights-sha256", "w", "--model", "fake", "--hw", "cpu",
                    "--launch", "fake", "--quick", "--suite", "correctness", "--only", "correctness.cache_equiv.device",
                    "--only", "correctness.cache_equiv.device_logprobs", "--out", str(tmp_path / "bl")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    cases = {c["id"]: c for c in json.loads((tmp_path / "bl" / "result.json").read_text())["cases"]}
    k, n = cases["correctness.cache_equiv.device"]["metrics"]["hit_ratio_k_of_n"].split("/")
    assert int(n) > 0 and int(k) == int(n), cases["correctness.cache_equiv.device"]["metrics"]
    k, n = cases["correctness.cache_equiv.device_logprobs"]["metrics"]["corpus_hits"].split("/")
    assert int(n) > 0 and int(k) == int(n)



def test_eviction_device_pool_only(monkeypatch):
    """A profile with no host tier and cache.device_pool_tokens: eviction_pressure is not relaunched
    and its working set is twice the device pool (2 x 8,388,608 tokens / 8,000 per document + 1 = 2098
    documents); a profile with a host tier still relaunches."""
    from testkit.suites import cache

    class Model(dict):
        def get(self, k, d=None):
            return dict.get(self, k, d)

    class Rec:
        def __init__(self):
            self.m = {}

        def metric(self, k, v):
            self.m[k] = v

        def note(self, _):
            pass

        def gate(self, *a, **k):
            pass

    class Ctx:
        quick = False
        options: dict = {}

        def __init__(self, model):
            self.model, self.rec = Model(model), Rec()
            self.client = type("C", (), {"get": staticmethod(lambda _p: type("R", (), {"status_code": 200})())})()

        def check_budget(self):
            pass

    relaunched = []
    monkeypatch.setattr(cache, "host_tier_restart", lambda ctx: relaunched.append(1))
    monkeypatch.setattr(cache, "host_tier_bytes", lambda ctx: 512 * 2 ** 30)
    monkeypatch.setattr(cache, "chat_item", lambda *a, **k: {})
    monkeypatch.setattr(cache, "_doc", lambda *a, **k: "")
    monkeypatch.setattr(cache, "run_items", lambda ctx, items, name: {"elapsed_s": 0.0, "records": []})
    monkeypatch.setattr(cache, "failed", lambda res: [])
    monkeypatch.setattr(cache, "no_think", lambda ctx: {})

    device = {"features.cache_tiers": ["device"], "cache.device_pool_tokens": 8388608,
              "cache.kv_bytes_per_token": 23040}
    ctx = Ctx(device)
    cache.eviction_pressure(ctx)
    assert not relaunched
    assert ctx.rec.m["docs"] == 2098 and ctx.rec.m["working_set_tokens"] == 2 * 8388608

    # the same pool size with a host tier listed: sized on the host tier and relaunched, as before
    ctx = Ctx(dict(device, **{"features.cache_tiers": ["device", "host"]}))
    cache.eviction_pressure(ctx)
    assert relaunched == [1] and ctx.rec.m["docs_uncapped"] == 2 * 512 * 2 ** 30 // 23040 // 8000 + 1
    assert ctx.rec.m["docs"] == 4096


def test_cache_logprob_reference_none(tmp_path):
    """gates.cache_logprob_reference = "none": no reference is needed and device_logprobs reports its
    figures without gates (the reference engine gives no hit counter to judge against)."""
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    prof = tmp_path / "fake-noref.toml"
    prof.write_text(text.replace("\n[gates]\n", "\n[gates]\ncache_logprob_reference = \"none\"\n", 1))
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--launch", "fake",
                    "--quick", "--suite", "correctness", "--only", "correctness.cache_equiv.device_logprobs",
                    "--out", str(tmp_path / "o")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    c = json.loads((tmp_path / "o" / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS" and not c.get("gates"), c
    assert "mae_hit" in c["metrics"], c
    # preflight asks for that reference only where the case is judged by it
    for name, asked in ((str(prof), False), ("fake", True)):
        p = subprocess.run([sys.executable, "-m", "testkit", "preflight", "--model", name, "--hw", "cpu", "--suite",
                            "correctness"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert ("correctness.cache_equiv.device_logprobs/mae_hit: MISSING" in p.stdout + p.stderr) is asked, p.stdout + p.stderr
