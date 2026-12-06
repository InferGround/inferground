"""correctness.batch_invariance: bitwise comparison of a request alone, among decoding fillers and in
one forward with another prompt (CPU fake; no model is named)."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.suites.correctness import _bi_compare  # noqa: E402


def test_compare_is_bitwise():
    x = {"tokens": ["a", "b"], "tops": [[("a", -0.1), ("c", -2.5)], [("b", -0.2), ("d", float("-inf"))]]}
    same = {"tokens": list(x["tokens"]), "tops": [[(k, float(v)) for k, v in t] for t in x["tops"]]}
    assert _bi_compare(x, same) == {"first": None, "top1_diff": None}   # -inf equals -inf
    y = {"tokens": ["a", "b"], "tops": [[("a", -0.1), ("c", -2.5)], [("b", -0.2000001), ("d", float("-inf"))]]}
    r = _bi_compare(x, y)
    assert r["first"] == 1 and abs(r["top1_diff"] - 1e-7) < 1e-9
    z = {"tokens": ["a", "e"], "tops": x["tops"]}   # same logprobs, other token: a difference too
    assert _bi_compare(x, z)["first"] == 1
    w = {"tokens": ["a", "b"], "tops": [[("c", -2.5), ("a", -0.1)], x["tops"][1]]}   # order matters
    assert _bi_compare(x, w)["first"] == 0


def _profile(tmp_path) -> str:
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "\n[correctness]\n" not in text and "\n[gates]\n" in text
    text = text.replace("\n[gates]\n", "\n[gates]\nbatch_invariance_exact = true\n", 1)
    assert "\n[features]\n" in text
    text = text.replace("\n[features]\n", "\n[features]\nrouted_dp_rank = true\n", 1)   # the fake ignores it
    text += "\n[correctness]\nbatch_invariance = true\ncache_routed_dp = 2\nbatch_invariance_tokens = 8\n"
    prof = tmp_path / "fake-bi.toml"
    prof.write_text(text)
    return str(prof)


def _run(tmp_path, model, out, *extra):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", model, "--hw", "cpu", "--launch", "fake",
                        "--quick", "--suite", "correctness", "--only", "correctness.batch_invariance", *extra,
                        "--out", str(tmp_path / out)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return json.loads((tmp_path / out / "result.json").read_text())["cases"][0], p


def test_batch_invariance_on_the_fake(tmp_path):
    """Three pairs judged bitwise on a deterministic engine; a prompt-list forward that changes the
    model state fails the c pair only; a profile without the switch does not run the case."""
    prof = _profile(tmp_path)
    c, p = _run(tmp_path, prof, "ok")
    assert c["verdict"] == "PASS", (c, p.stderr[-800:])
    pairs = c["metrics"]["pairs"]
    assert set(pairs) == {"a1_vs_a2", "b_vs_a1", "c_vs_a1"}
    assert all(v["identical"].split("/")[0] == v["identical"].split("/")[1] for v in pairs.values()), pairs
    gates = {g["key"]: g for g in c["gates"]}
    assert {k for k in gates} == {"batch_invariance_a1_vs_a2", "batch_invariance_b_vs_a1", "batch_invariance_c_vs_a1"}
    assert all(g["source"] == "bitwise" for g in gates.values())
    c, _ = _run(tmp_path, prof, "variant", "--fake-fault", "batch_variant")
    assert c["verdict"] == "FAIL", c
    gates = {g["key"]: g for g in c["gates"]}
    assert not gates["batch_invariance_c_vs_a1"]["pass"] and gates["batch_invariance_b_vs_a1"]["pass"]
    assert c["metrics"]["first_difference"]["pair"] == "c_vs_a1"
    unpinned = tmp_path / "fake-bi-unpinned.toml"   # gate on, no DP pinning: variant c skipped -> FAIL
    unpinned.write_text(Path(prof).read_text().replace("cache_routed_dp = 2\n", ""))
    c, _ = _run(tmp_path, str(unpinned), "unpinned")
    gates = {g["key"]: g for g in c["gates"]}
    assert c["verdict"] == "FAIL" and not gates["batch_invariance_c_vs_a1"]["pass"], c
    assert c["metrics"]["variant_c"].startswith("SKIP") and gates["batch_invariance_b_vs_a1"]["pass"]
    undeclared = tmp_path / "fake-bi-undeclared.toml"   # pinning asked of a front end that does not declare it
    undeclared.write_text(Path(prof).read_text().replace("routed_dp_rank = true\n", ""))
    c, _ = _run(tmp_path, str(undeclared), "undeclared")
    assert c["verdict"] == "ERROR" and "routed_dp_rank" in c["reason"], c
    c, _ = _run(tmp_path, "fake", "off")
    assert c["verdict"] == "SKIP", c
    for released in ("dsv41f", "dsv4pro", "glm53"):   # the case runs only where a profile turns it on
        assert "batch_invariance" not in (ROOT / "profiles" / "models" / f"{released}.toml").read_text()


def _gen_profile(tmp_path, exact=True) -> str:
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    if exact:
        text = text.replace("\n[gates]\n", "\n[gates]\ncache_logprob_exact = true\n", 1)
    text += "\n[correctness]\ncache_generated = true\ncache_generated_tokens = 8\n"
    prof = tmp_path / ("fake-gen.toml" if exact else "fake-gen-report.toml")
    prof.write_text(text)
    return str(prof)


def _run_gen(tmp_path, model, out, *extra):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    launch = [] if "--launch-cmd" in extra else ["--launch", "fake"]
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", model, "--hw", "cpu", *launch,
                        "--quick", "--suite", "correctness", "--only", "correctness.cache_equiv.generated", *extra,
                        "--out", str(tmp_path / out)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return json.loads((tmp_path / out / "result.json").read_text())["cases"][0], p


def test_cache_equiv_generated(tmp_path):
    """A follow-up that repeats the reply hits the generated tokens and matches its cold run bitwise;
    a hit that changes the model state fails; no hit on the generated tokens is no result (ERROR);
    without the switch the case does not run."""
    prof = _gen_profile(tmp_path)
    c, p = _run_gen(tmp_path, prof, "ok")
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    m = c["metrics"]
    assert m["hit_generated"].split("/")[0] == m["hit_generated"].split("/")[1] and m["no_hit"] == []
    assert {g["key"] for g in c["gates"]} == {"cache_generated_identical"}
    # every request is a token-id prompt: the follow-up repeats the reply's own ids, kept in the artifact
    assert m["reply_ids_source"] == {"tokenize": m["prompts"]}, m
    art = next((tmp_path / "ok" / "artifacts").glob("cache_equiv.generated.ids.jsonl*"))
    raw = gzip.decompress(art.read_bytes()) if art.suffix == ".gz" else art.read_bytes()
    sent = [json.loads(ln) for ln in raw.decode().splitlines()]
    assert len(sent) == m["prompts"] and all(s["prompt_ids"] and s["reply_ids"] and s["suffix_ids"] for s in sent)
    assert all(s["cached"] >= s["want"] > 0 for s in sent), sent[0]
    c, _ = _run_gen(tmp_path, prof, "retok", "--fake-fault", "tokenize_mismatch")
    assert c["verdict"] == "ERROR" and "NO_RESULT" in c["reason"] and "ids sent" in c["reason"], c
    assert c["metrics"]["no_hit"][0]["reply_ids"].startswith("tokenize:"), c["metrics"]["no_hit"]
    c, _ = _run_gen(tmp_path, prof, "corrupt", "--fake-fault", "cache_corrupt")
    assert c["verdict"] == "FAIL", c
    c, _ = _run_gen(tmp_path, prof, "nohit", "--fake-fault", "no_generated_cache")
    assert c["verdict"] == "ERROR" and "NO_RESULT" in c["reason"], c
    c, _ = _run_gen(tmp_path, "fake", "off")
    assert c["verdict"] == "SKIP", c
    for released in ("dsv4pro",):   # only a profile that turns it on runs it
        assert "cache_generated" not in (ROOT / "profiles" / "models" / f"{released}.toml").read_text()


def test_cache_equiv_generated_follow_ups_and_responses(tmp_path):
    """The follow-ups are sent with ignore_eos and both responses are kept in the artifact. An engine
    that ignores ignore_eos and replies with nothing fails (the responses are still in the artifact);
    one that leaves out the top logprobs fails."""
    prof = _gen_profile(tmp_path)
    c, p = _run_gen(tmp_path, prof, "ok")
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    sent = _artifact(tmp_path / "ok")
    assert all(s["hit_response"]["choice"]["logprobs"]["top_logprobs"] and s["cold_response"]["usage"]["completion_tokens"]
               for s in sent), sent[0]
    c, _ = _run_gen(tmp_path, prof, "empty", "--fake-fault", "eos_ignored")
    assert c["verdict"] == "FAIL" and "returned 0 tokens" in c["reason"], c
    assert _artifact(tmp_path / "empty")[0]["hit_response"]["usage"]["completion_tokens"] == 0
    c, _ = _run_gen(tmp_path, prof, "nolp", "--fake-fault", "no_top_logprobs")
    assert c["verdict"] == "FAIL" and "top_logprobs" in c["reason"], c


def test_cache_equiv_generated_banned_eos(tmp_path):
    """An engine whose ignore_eos does not mask the end of sequence and whose model would end at once
    (fake fault eos_first_sglang): without a ban the first replies end at once and nothing generated can
    be hit (NO_RESULT); with correctness.cache_generated_ban_tokens = [EOS] every request carries
    logit_bias -100 on it, the replies are G tokens and the case passes bitwise."""
    c, _ = _run_gen(tmp_path, _gen_profile(tmp_path), "noban", "--fake-fault", "eos_first_sglang")
    assert c["verdict"] == "ERROR" and "NO_RESULT" in c["reason"], c
    prof = Path(_gen_profile(tmp_path))
    banned = tmp_path / "fake-gen-ban.toml"
    banned.write_text(prof.read_text().replace("cache_generated = true\n",
                                               "cache_generated = true\ncache_generated_ban_tokens = [256]\n", 1))
    c, p = _run_gen(tmp_path, str(banned), "ban", "--fake-fault", "eos_first_sglang")
    assert c["verdict"] == "PASS" and c["metrics"]["banned_tokens"] == [256], (c, p.stderr[-600:])
    assert c["metrics"]["hit_generated"].split("/")[0] == c["metrics"]["hit_generated"].split("/")[1], c["metrics"]
    sent = _artifact(tmp_path / "ban")
    assert all(256 not in (s["reply_ids"] or []) and s["reply_ids"] for s in sent), sent[0]


def _artifact(out: Path) -> list:
    art = next((out / "artifacts").glob("cache_equiv.generated.ids.jsonl*"))
    raw = gzip.decompress(art.read_bytes()) if art.suffix == ".gz" else art.read_bytes()
    return [json.loads(ln) for ln in raw.decode().splitlines()]


def test_cache_equiv_generated_uncached_tail(tmp_path):
    """A model that always recomputes the last 144 prompt tokens: with the default short suffix the
    follow-up cannot reach P + R (no result); with cache.uncached_tail_tokens = 144 the suffix is long
    enough, the expected hit stays the whole pages of P + R, and the case passes."""
    fake = (f"{sys.executable} -m testkit.fake_server --port {{port}} --served-name fake-model --wrap-token-ids "
            "--uncached-tail 144")
    prof = _gen_profile(tmp_path)
    c, _ = _run_gen(tmp_path, prof, "short", "--launch-cmd", fake)
    assert c["verdict"] == "ERROR" and "NO_RESULT" in c["reason"], c
    tail = Path(prof).read_text().replace("\n[cache]\n", "\n[cache]\nuncached_tail_tokens = 144\n", 1)
    prof_tail = tmp_path / "fake-gen-tail.toml"
    prof_tail.write_text(tail)
    c, p = _run_gen(tmp_path, str(prof_tail), "tail", "--launch-cmd", fake)
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    assert c["metrics"]["suffix_tokens"] >= 144, c["metrics"]
    assert c["metrics"]["no_hit"] == [], c["metrics"]["no_hit"]
    page = 16   # the fake's page
    art = next((tmp_path / "tail" / "artifacts").glob("cache_equiv.generated.ids.jsonl*"))
    raw = gzip.decompress(art.read_bytes()) if art.suffix == ".gz" else art.read_bytes()
    for s in map(json.loads, raw.decode().splitlines()):
        assert s["want"] == (len(s["prompt_ids"]) + len(s["reply_ids"]) - 1) // page * page, s   # unchanged
        assert s["cached"] >= s["want"], s


def test_batch_invariance_unpinned_with_c_elsewhere(tmp_path):
    """No DP pinning and batch_invariance_c = "model_line": a and b run (b's fillers form
    cache.dp_ranks groups), c is recorded COVERED_ELSEWHERE and fails nothing; an unknown value is an ERROR."""
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    text = text.replace("\n[gates]\n", "\n[gates]\nbatch_invariance_exact = true\n", 1)
    text = text.replace("\n[cache]\n", "\n[cache]\ndp_ranks = 3\n", 1)
    text += "\n[correctness]\nbatch_invariance = true\nbatch_invariance_tokens = 8\nbatch_invariance_c = \"model_line\"\n"
    prof = tmp_path / "fake-bi-elsewhere.toml"
    prof.write_text(text)
    c, p = _run(tmp_path, str(prof), "elsewhere")
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    assert c["metrics"]["variant_c"].startswith("COVERED_ELSEWHERE") and set(c["metrics"]["pairs"]) == {"a1_vs_a2", "b_vs_a1"}
    assert {g["key"] for g in c["gates"]} == {"batch_invariance_a1_vs_a2", "batch_invariance_b_vs_a1"}
    assert c["metrics"]["dp_pinned"] == 0
    bad = tmp_path / "fake-bi-bad.toml"
    bad.write_text(text.replace('"model_line"', '"elsewhere"'))
    c, _ = _run(tmp_path, str(bad), "bad")
    assert c["verdict"] == "ERROR" and "batch_invariance_c" in c["reason"], c


def test_cache_equiv_generated_unpinned(tmp_path):
    """cache_equiv.generated without any pinning option runs (no InfraError) and passes on the fake."""
    c, p = _run_gen(tmp_path, _gen_profile(tmp_path), "unpinned")
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
