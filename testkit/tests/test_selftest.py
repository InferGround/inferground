"""Self-test against the CPU fake server.

1. A clean run of every suite passes.
2. Each injected defect turns the case that guards it into FAIL.
3. Suite code never names a model.
4. Derived data sets rebuild bit-identically.

Run: ``pytest -q tests`` (CPU only; about five minutes).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

FAULTS = [
    ("missing_usage", "api", "api.chat.schema"),
    ("missing_field_id", "api", "api.chat.schema"),
    ("sse_no_done", "api", "api.chat.sse"),
    ("sse_truncate", "api", "api.chat.sse"),
    ("bad_status", "api", "api.errors.400"),
    ("wrong_finish", "api", "api.max_tokens"),
    ("no_include_usage", "api", "api.chat.include_usage"),
    ("tool_args_invalid", "api", "api.tools.required"),
    ("reasoning_leak", "api", "api.reasoning.split"),
    ("json_invalid", "api", "api.structured.json_schema"),
    ("constrained_logprobs_null", "api", "api.structured.logprobs.json_schema"),
    ("constrained_logprobs_null", "api", "api.structured.logprobs.regex"),
    ("constrained_logprobs_crash", "api", "api.structured.logprobs.json_schema"),
    ("logprobs_unsorted", "api", "api.logprobs.chat"),
    ("stop_id_crash", "api", "api.bounds.fields"),
    ("stop_ignored", "api", "api.stop.string"),
    ("tokenize_mismatch", "api", "api.tokenize.roundtrip"),
    ("anthropic_bad_events", "api", "api.anthropic.stream"),
    ("overload_500", "api", "api.errors.overload"),
    ("crash_on_fuzz", "stability", "stability.fuzz"),
    ("shutdown_hang", "smoke", "smoke.shutdown"),
    ("nondeterministic", "correctness", "correctness.self_consistency"),
    ("cache_corrupt", "correctness", "correctness.cache_equiv.device"),
    ("cache_corrupt", "correctness", "correctness.cache_equiv.device_logprobs"),
    ("sampling_biased", "correctness", "correctness.sampling.self"),
    ("sampling_hot", "correctness", "correctness.sampling.reference"),
    ("min_p_first_only", "correctness", "correctness.sampling.min_p_multi"),
    ("temperature_ignored", "correctness", "correctness.sampling.not_greedy"),
    ("stop_token_no_logprob", "correctness", "correctness.stop_token"),
    ("stop_token_in_text", "correctness", "correctness.stop_token"),
    ("odd_long_prompt", "api", "api.prompt_lengths"),
    ("leak", "stability", "stability.soak"),
]


def _internal_host() -> dict:
    """KEY=VALUE pairs of the first internal host file (jobs/internal is not published; the
    internal-only tests skip without it)."""
    files = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    if not files:
        return {}
    out = {}
    for line in files[0].read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and k.isidentifier() and not line.lstrip().startswith("#"):
            out[k] = v.strip()
    return out


def _internal_paths(*keys: str) -> list[Path]:
    host = _internal_host()
    paths = [Path(host[k]) for k in keys if host.get(k)]
    if len(paths) != len(keys) or not all(p.exists() for p in paths):
        pytest.skip("internal environment not present")
    return paths


def _env(tmp: Path) -> dict:
    env = dict(os.environ)
    env["TESTKIT_BASELINES"] = str(tmp / "baselines")
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run(args: list[str], tmp: Path, timeout=900) -> subprocess.CompletedProcess:
    return subprocess.run([PY, "-m", "testkit"] + args, cwd=ROOT, env=_env(tmp), capture_output=True, text=True,
                          timeout=timeout)


def _result(d: Path) -> dict:
    return json.loads((d / "result.json").read_text())


@pytest.fixture(scope="session")
def tk_tmp(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tk")
    # Reference baselines from the fake itself (engine 'sglang' for correctness / accuracy / api and
    # the perf.mix competitor, 'inferground' for the perf regression gate).
    for suite, engine, only in (("correctness", "sglang", None), ("accuracy", "sglang", None),
                                ("perf", "inferground", "perf.official"), ("perf", "sglang", "perf.mix"),
                                ("api", "sglang", None)):
        p = _run(["baseline", "--engine", engine, "--engine-version", "fake", "--engine-config", "fake default",
                  "--model", "fake", "--hw", "cpu", "--suite", suite, "--launch", "fake", "--quick",
                  *(["--only", only] if only else []), "--out", str(tmp / f"bl-{suite}-{engine}")], tmp)
        assert "wrote" in p.stdout, p.stdout + p.stderr
    return tmp


def test_clean_full_run(tk_tmp):
    out = tk_tmp / "full"
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "full", "--launch", "fake", "--quick",
              "--api-key", "sk-selftest", "--out", str(out)], tk_tmp, timeout=1800)
    summary = json.loads((out / "summary.json").read_text())
    bad = {}
    for suite in summary["suites"]:
        res = _result(out / suite)
        for c in res["cases"]:
            if c["verdict"] not in ("PASS", "SKIP"):
                bad[c["id"]] = (c["verdict"], c.get("reason"))
        assert res["guard"]["guard"] == "ok", (suite, res["guard"])
    assert not bad, bad
    assert summary["verdict"] == "PASS", p.stdout[-4000:]


@pytest.mark.parametrize("fault,suite,case_id", FAULTS, ids=[f[0] for f in FAULTS])
def test_fault_is_caught(tk_tmp, fault, suite, case_id):
    out = tk_tmp / f"fault-{fault}"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", suite, "--launch", "fake", "--quick",
          "--fake-fault", fault, "--only", case_id, "--out", str(out)], tk_tmp)
    res = _result(out)
    got = {c["id"]: c["verdict"] for c in res["cases"]}
    assert got.get(case_id) == "FAIL", (fault, got, [c.get("reason") for c in res["cases"]])
    assert res["verdict"] in ("FAIL", "ERROR")


def test_min_p_values_are_judged_one_by_one(tmp_path):
    """correctness.min_p_values: every value gets its own prompts and its own floor."""
    prof = tmp_path / "fake-min-p.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text()
                    + "\n[correctness]\nmin_p_values = [0.05, 0.5, 1.0]\n")
    for fault in (None, "min_p_first_only"):
        out = tmp_path / f"min-p-values-{fault}"
        _run(["run", "--model", str(prof), "--hw", "cpu", "--suite", "correctness", "--launch", "fake", "--quick",
              *(["--fake-fault", fault] if fault else []), "--only", "correctness.sampling.min_p_multi",
              "--out", str(out)], tmp_path)
        c = next(c for c in _result(out)["cases"] if c["id"] == "correctness.sampling.min_p_multi")
        by = c["metrics"]["by_min_p"]
        assert list(by) == ["0.05", "0.5", "1.0"] and len({v["positions"] for v in by.values()}) == 1, by
        assert c["verdict"] == ("FAIL" if fault else "PASS"), c
        assert (by["1.0"]["violations"] >= by["0.5"]["violations"] > 0) if fault else not any(v["violations"] for v in by.values()), by


def test_result_schema(tk_tmp):
    out = tk_tmp / "schema"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--launch", "fake", "--out", str(out)], tk_tmp)
    res = _result(out)
    for key in ("job_id", "suite", "verdict", "config", "env", "guard", "cases", "n_runs", "medians", "artifacts"):
        assert key in res, key
    for key in ("model", "hw", "profile_sha", "baseline_sha"):
        assert key in res["config"], key
    for key in ("binary_sha256", "git_sha", "binary_info", "driver", "cuda", "weights_sha256", "launch"):
        assert key in res["env"], key
    for key in ("client_cpu_pct", "client_cpu_max_pct", "system_cpu_pct", "gpu_util_pct", "guard"):
        assert key in res["guard"], key
    for c in res["cases"]:
        assert re.fullmatch(r"[a-z_]+\.[a-z0-9_]+(\.[a-z0-9_]+)?", c["id"]), c["id"]
        assert c["verdict"] in ("PASS", "FAIL", "ERROR", "SKIP", "TEST_BOUND")


def test_missing_guard_is_error(tk_tmp):
    """With guard numbers unavailable (GPU sampler on a GPU-less host) the suite is ERROR, never PASS."""
    from testkit.core import nvidia_smi

    if nvidia_smi():
        pytest.skip("nvidia-smi is in use")
    out = tk_tmp / "noguard"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--launch", "fake", "--guard-gpu", "auto",
          "--out", str(out)], tk_tmp)
    assert _result(out)["verdict"] == "ERROR"


def test_cpu_self_tests_never_run_nvidia_smi(tk_tmp, tmp_path):
    """A testkit run the self-tests start does not query the GPU driver, even with guard-gpu auto."""
    shim = tmp_path / "bin"
    shim.mkdir()
    called = tmp_path / "called"
    (shim / "nvidia-smi").write_text(f"#!/bin/sh\necho \"$@\" >> {called}\nexit 1\n")
    (shim / "nvidia-smi").chmod(0o755)
    env = _env(tk_tmp)
    env["PATH"] = f"{shim}{os.pathsep}{env['PATH']}"
    out = tmp_path / "run"
    subprocess.run([PY, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--launch",
                    "fake", "--guard-gpu", "auto", "--out", str(out)], cwd=ROOT, env=env, capture_output=True,
                   text=True, timeout=600)
    assert (out / "result.json").exists() and not called.exists()


MODEL_WORDS = re.compile(r"glm|deepseek|dsv4|dsv41|v4\.1|kimi|qwen|llama|minimax", re.I)


def test_suites_do_not_name_models():
    offenders = []
    for p in sorted((ROOT / "testkit" / "suites").glob("*.py")):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if MODEL_WORDS.search(line):
                offenders.append(f"{p.name}:{n}: {line.strip()}")
    assert not offenders, offenders


def test_derived_data_rebuilds_identically(tmp_path):
    from testkit.data import DataStore, build, sha256_file

    store = DataStore()
    for ds_id, e in store.manifest.items():
        if e.get("kind") != "derived":
            continue
        if not all(store.present(dep) for dep in e.get("from", [])):
            pytest.skip(f"raw sources for {ds_id} not imported")
        dst = tmp_path / Path(e["file"]).name
        build(store, e, dst)
        assert sha256_file(dst) == e["sha256"], ds_id


def test_baseline_without_provenance_is_rejected(tmp_path):
    from testkit.baselines import Baselines
    from testkit.core import InfraError

    d = tmp_path / "m" / "h"
    d.mkdir(parents=True)
    (d / "accuracy.json").write_text(json.dumps({"schema": 1, "entries": [
        {"case": "accuracy.gsm8k", "metric": "acc", "mean": 0.9, "n": 10, "provenance": {"engine": "sglang"}}]}))
    with pytest.raises(InfraError):
        Baselines("m", "h", root=tmp_path).load("accuracy")


def test_startup_failure_pattern_aborts_fast(tmp_path):
    """A lingering process whose log shows a fatal start-up error is abandoned at once, not after ready-timeout."""
    import time as _t

    t0 = _t.monotonic()
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--guard-gpu", "none",
              "--launch-cmd", "bash -c 'echo ValueError: No available memory for the cache blocks; sleep 600'",
              "--ready-fail-pattern", "No available memory for the cache blocks", "--ready-timeout", "300",
              "--out", str(tmp_path / "fail")], tmp_path, timeout=200)
    assert p.returncode != 0
    assert _t.monotonic() - t0 < 60, "start-up failure was not detected promptly"
    assert "start-up failure in server log" in (p.stdout + p.stderr)
    res = _result(tmp_path / "fail")
    assert res["verdict"] == "ERROR" and res["startup_failure"]["excerpt"], res


def test_child_death_with_errors_aborts_fast(tmp_path):
    """The leader lingers but a long-lived child exits after logging an error: abandon start-up."""
    import time as _t

    t0 = _t.monotonic()
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--guard-gpu", "none",
              "--launch-cmd", "bash -c '(sleep 10; echo ERROR worker exploded) & sleep 600'",
              "--ready-timeout", "300", "--out", str(tmp_path / "child")], tmp_path, timeout=200)
    assert p.returncode != 0
    assert _t.monotonic() - t0 < 60, "child death was not detected promptly"
    assert _result(tmp_path / "child")["verdict"] == "ERROR"


def test_deepinfer_front_rank_death_exits(tmp_path):
    """The internal DeepInfer front exits when a rank dies, so its launcher fails fast."""
    import shutil
    import time as _t

    sg, wv = _internal_paths("DEEPINFER_PY", "MODEL_PATH_DSV41F")
    t0 = _t.monotonic()
    env = _env(tmp_path)
    env.update(DEEPINFER_FRONT_STUB="1", DEEPINFER_FRONT_STUB_DIE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               DEEPINFER_RANK_LOG_DIR=str(tmp_path / "ranks"))
    cmd = (f"{sg} jobs/internal/deepinfer_server.py --model-path {wv} --port {{port}} --served-model-name x "
           f"--recipe jobs/internal/recipes/deepinfer-dsv41f.json --examples /nonexistent --world 2")
    p = subprocess.run([PY, "-m", "testkit", "run", "--model", "dsv41f", "--hw", "cpu", "--suite", "smoke",
                        "--guard-gpu", "none", "--launch-cmd", cmd, "--ready-timeout", "300",
                        "--out", str(tmp_path / "di")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=200)
    assert p.returncode != 0
    assert _t.monotonic() - t0 < 90
    assert _result(tmp_path / "di")["verdict"] == "ERROR"
    log = (tmp_path / "di" / "server" / "server.1.log").read_text()
    assert "exitcode 7" in log and "dying on purpose" in log, log[-2000:]  # exit code + the rank's own tail
    del shutil


def test_deepinfer_front_orderly_shutdown(tmp_path):
    """SIGTERM to the internal DeepInfer front: exit 0, the ranks' orphaned workers gone too
    (f0c: the watchdog took the stop for a dead rank and exited 3, leaving 9 workers)."""
    sg, wv = _internal_paths("DEEPINFER_PY", "MODEL_PATH_DSV41F")
    env = _env(tmp_path)
    env.update(DEEPINFER_FRONT_STUB="1", DEEPINFER_FRONT_STUB_WORKER="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               DEEPINFER_RANK_LOG_DIR=str(tmp_path / "ranks"), DEEPINFER_FRONT_STUB_SHM=str(tmp_path / "shm"))
    cmd = (f"{sg} jobs/internal/deepinfer_server.py --model-path {wv} --port {{port}} --served-model-name x "
           f"--recipe jobs/internal/recipes/deepinfer-dsv41f.json --examples /nonexistent --world 2")
    p = subprocess.run([PY, "-m", "testkit", "run", "--model", "dsv41f", "--hw", "cpu", "--suite", "smoke",
                        "--only", "smoke.shutdown", "--guard-gpu", "none", "--launch-cmd", cmd, "--ready-timeout", "300",
                        "--out", str(tmp_path / "di")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    c = next(c for c in _result(tmp_path / "di")["cases"] if c["id"] == "smoke.shutdown")
    assert c["verdict"] == "PASS", (c, p.stdout[-2000:])
    assert c["metrics"]["exit_code"] == 0 and c["metrics"]["leftover_pids"] == 0, c
    # The shared memory the ranks never unlinked is gone with them.
    segs = [(tmp_path / f"shm.{r}").read_text() for r in range(2)]
    assert all(s.startswith("psm_") for s in segs) and not [s for s in segs if os.path.exists(f"/dev/shm/{s}")], segs


def test_ready_without_health_generate(tmp_path):
    """A server without /health_generate (vLLM) is ready on /health + /v1/models."""
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "api", "--guard-gpu", "none", "--only", "api.metrics",
              "--launch-cmd", f"{PY} -m testkit.fake_server --port {{port}} --served-name fake-model --no-health-generate",
              "--ready-timeout", "60", "--out", str(tmp_path / "nohg")], tmp_path, timeout=200)
    res = _result(tmp_path / "nohg")
    assert {c["id"]: c["verdict"] for c in res["cases"]}.get("api.metrics") == "PASS", p.stdout[-2000:]


def test_server_warning_reaches_the_result(tmp_path):
    """inferground serve's warning about an overridden JIT cache root (printed before ready) is copied
    into result.json as server_warnings; it changes no verdict."""
    line = "inferground: WARN DG_JIT_CACHE_DIR is set (/x): the JIT cache prepared under --cache-dir is not used"
    cmd = (f"sh -c 'echo \"{line}, so instances compile after ready\" >&2; "
           f"exec {PY} -m testkit.fake_server --port {{port}} --served-name fake-model'")
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "api", "--guard-gpu", "none", "--only", "api.metrics",
              "--launch-cmd", cmd, "--ready-timeout", "60", "--out", str(tmp_path / "w")], tmp_path, timeout=200)
    res = _result(tmp_path / "w")
    assert res["verdict"] == "PASS", p.stdout[-2000:]
    assert res.get("server_warnings") == [line + ", so instances compile after ready"], res.get("server_warnings")


def _marked(run_id):
    from testkit.launch import marked_pids

    return marked_pids(run_id)


def _pid_alive(pidfile):
    import time as _t

    for _ in range(50):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        _t.sleep(0.1)
    pid = int(pidfile.read_text())
    return pid, os.path.exists(f"/proc/{pid}")


def test_escaped_child_is_cleaned_up(tmp_path):
    """A server child that double-forks out of the session and ignores SIGTERM (vLLM EngineCore
    style) is still found by TESTKIT_RUN_ID and killed; smoke.shutdown reports it as a defect."""
    pf = tmp_path / "esc.pid"
    p = _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--guard-gpu", "none",
              "--launch-cmd", f"{PY} -m testkit.fake_server --port {{port}} --served-name fake-model --escape-child "
                              f"--escape-pidfile {pf}",
              "--ready-timeout", "60", "--out", str(tmp_path / "esc")], tmp_path, timeout=300)
    res = _result(tmp_path / "esc")
    run_id = res["env"]["run_id"]
    assert run_id
    got = {c["id"]: c for c in res["cases"]}
    assert got["smoke.shutdown"]["verdict"] == "FAIL", got["smoke.shutdown"]
    assert "left after shutdown" in got["smoke.shutdown"]["reason"]
    assert _marked(run_id) == [], "marked processes survived testkit clean-up"
    assert res["leftover_processes"] == []
    pid, alive = _pid_alive(pf)
    assert pid > 0 and not alive, f"escaped child {pid} still alive"
    del p


def test_escaped_child_cleaned_without_shutdown_case(tmp_path):
    """Same, on a path that never runs smoke.shutdown (end-of-run clean-up only)."""
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "api", "--guard-gpu", "none", "--only", "api.metrics",
          "--launch-cmd", f"{PY} -m testkit.fake_server --port {{port}} --served-name fake-model --escape-child",
          "--ready-timeout", "60", "--out", str(tmp_path / "esc2")], tmp_path, timeout=300)
    res = _result(tmp_path / "esc2")
    assert _marked(res["env"]["run_id"]) == []
    assert res["leftover_processes"] == []
    assert {c["id"]: c["verdict"] for c in res["cases"]}["api.metrics"] == "PASS"


def test_escaped_child_cleaned_after_startup_failure(tmp_path):
    """Start-up failure path: the escaped child is cleaned up too, and the ERROR result records it."""
    pf = tmp_path / "esc3.pid"
    # Port 1 cannot be bound by an unprivileged user: the server forks the escaped child, then dies.
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--guard-gpu", "none",
          "--launch-cmd", f"{PY} -m testkit.fake_server --port 1 --served-name fake-model --escape-child "
                          f"--escape-pidfile {pf}",
          "--ready-timeout", "60", "--out", str(tmp_path / "esc3")], tmp_path, timeout=300)
    res = _result(tmp_path / "esc3")
    assert res["verdict"] == "ERROR" and res["startup_failure"]
    assert _marked(res["env"]["run_id"]) == []
    pid, alive = _pid_alive(pf)
    assert pid > 0 and not alive, f"escaped child {pid} still alive after a start-up failure"


def test_preflight_perf_needs_release_profile(tmp_path):
    """preflight rejects a non-release binary for perf (performance numbers come from the release
    profile only) and accepts it otherwise."""
    fake_bin = tmp_path / "inferground"
    fake_bin.write_text("#!/bin/sh\necho '{\"model\": \"fake\", \"hw\": \"cpu\", \"profile\": \"release-fast\"}'\n")
    fake_bin.chmod(0o755)
    p = _run(["preflight", "--model", "fake", "--hw", "cpu", "--suite", "perf", "--launch", str(fake_bin)], tmp_path)
    assert p.returncode == 1 and "canonical 'release'" in p.stdout, p.stdout
    p = _run(["preflight", "--model", "fake", "--hw", "cpu", "--suite", "smoke", "--launch", str(fake_bin)], tmp_path)
    assert p.returncode == 0, p.stdout


def test_preflight_only_checks_the_stage_cases(tmp_path):
    """preflight --only (the cases a stage runs) checks those cases' baselines only: a stage that
    leaves a case out is not refused for that case's missing baseline."""
    prov = {"engine": "sglang", "version": "v", "weights_sha256": "w", "config": "c", "hw": "cpu",
            "date": "2026-12-14", "runs": 1, "job_ids": ["j"]}
    doc = {"schema": 1, "model": "fake", "hw": "cpu", "suite": "accuracy",
           "entries": [{"case": "accuracy.gsm8k", "metric": "acc", "mean": 0.9, "n": 10, "provenance": prov}]}
    d = tmp_path / "baselines" / "fake" / "cpu"
    d.mkdir(parents=True)
    (d / "accuracy.json").write_text(json.dumps(doc))
    base = ["preflight", "--model", "fake", "--hw", "cpu", "--suite", "accuracy"]
    p = _run(base, tmp_path)
    assert p.returncode == 1 and "baseline accuracy.mmlu_pro/" in p.stdout and ": MISSING" in p.stdout, p.stdout
    p = _run(base + ["--only", "accuracy.gsm8k"], tmp_path)
    lines = [ln for ln in p.stdout.splitlines() if "baseline accuracy." in ln]
    assert any("accuracy.gsm8k/acc: ok" in ln for ln in lines), p.stdout
    assert not any("MISSING" in ln for ln in lines), p.stdout
    assert not any(c in p.stdout for c in ("accuracy.mmlu_pro/", "accuracy.gpqa_diamond/", "accuracy.longbench_v2/")), \
        p.stdout


def test_preflight_warns_on_jit_root_override(tmp_path):
    """A JIT cache root set outside inferground serve (environment, or a launcher script that exports
    it) is a WARN, never a problem: preflight still passes."""
    from testkit.cli import jit_override_warnings

    plain = tmp_path / "inferground"
    plain.write_text("#!/bin/sh\necho '{\"model\": \"fake\", \"hw\": \"cpu\", \"profile\": \"release\"}'\n")
    plain.chmod(0o755)
    wrapper = tmp_path / "launch.sh"
    wrapper.write_text("#!/bin/sh\nexport DG_JIT_CACHE_DIR=/x\nexec python3 serve-wrapper.py \"$@\"\n")
    wrapper.chmod(0o755)
    elf = tmp_path / "elf"
    elf.write_bytes(b"\x7fELF" + b"DG_JIT_CACHE_DIR")
    assert jit_override_warnings(str(plain), {}) == []
    assert jit_override_warnings(str(elf), {}) == []   # a binary's strings are not a launcher's exports
    w = jit_override_warnings(str(wrapper), {})
    assert len(w) == 1 and "may set DG_JIT_CACHE_DIR, serve-wrapper.py" in w[0], w
    # a launcher that only removes the variables keeps the prepared root: no warning
    for i, body in enumerate(["unset DG_JIT_CACHE_DIR EP_JIT_CACHE_DIR\nexec inferground serve\n",
                              "exec env -u DG_JIT_CACHE_DIR -u EP_JIT_CACHE_DIR inferground serve\n",
                              "exec env --unset=DG_JIT_CACHE_DIR inferground serve\n",
                              "os.environ.pop('DG_JIT_CACHE_DIR', None)\ndel os.environ['EP_JIT_CACHE_DIR']\n"]):
        u = tmp_path / f"unset{i}.sh"
        u.write_text("#!/bin/sh\n" + body)
        assert jit_override_warnings(str(u), {}) == [], (body, jit_override_warnings(str(u), {}))
    mixed = tmp_path / "mixed.sh"   # removing one and setting the other still warns for the one set
    mixed.write_text("#!/bin/sh\nunset EP_JIT_CACHE_DIR\nDG_JIT_CACHE_DIR=/x exec inferground serve\n")
    w = jit_override_warnings(str(mixed), {})
    assert len(w) == 1 and "may set DG_JIT_CACHE_DIR:" in w[0], w
    w = jit_override_warnings(str(plain), {"EP_JIT_CACHE_DIR": "/y"})
    assert len(w) == 1 and w[0].startswith("WARN env EP_JIT_CACHE_DIR=/y overrides"), w
    env = _env(tmp_path)
    env["DG_JIT_CACHE_DIR"] = "/z"
    p = subprocess.run([PY, "-m", "testkit", "preflight", "--model", "fake", "--hw", "cpu", "--suite", "smoke",
                        "--launch", str(plain)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "WARN env DG_JIT_CACHE_DIR=/z" in p.stdout, p.stdout


def test_runtime_crash_aborts_suite_fast(tmp_path):
    """The server dies mid-suite and keeps dying (the fake crashes after 12 requests of every start): the
    runner restarts it runner.crash_restarts times (2), each crashing case FAILs with its evidence in
    crash-<n>/, then the rest are not run (ERROR), and the next suite gets a fresh server."""
    import time as _t

    t0 = _t.monotonic()
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "correctness,smoke", "--launch", "fake", "--quick",
          "--fake-fault", "crash_mid", "--out", str(tmp_path / "crash")], tmp_path, timeout=600)
    out = tmp_path / "crash" / "correctness"
    res = _result(out)
    assert res["verdict"] == "ERROR" and res["server_crash"]["excerpt"], res.get("server_crash")
    assert len(res["restarts"]) == 2 and all("restart_s" in r for r in res["restarts"]), res.get("restarts")
    assert len(res["server_crashes"]) == 3, res.get("server_crashes")
    for c in res["server_crashes"]:
        d = out / c["forensics"]
        assert (d / "README.txt").is_file() and list(d.glob("server.*.log")), c
    crashed = [c for c in res["cases"] if (c.get("reason") or "").startswith("server crashed during this case")]
    assert crashed and all(c["verdict"] == "FAIL" for c in crashed), crashed
    verdicts = [c["verdict"] for c in res["cases"]]
    assert verdicts and set(verdicts) <= {"ERROR", "SKIP", "PASS", "FAIL"}, verdicts
    assert any("not run: server crashed" in (c.get("reason") or "") for c in res["cases"])
    assert _t.monotonic() - t0 < 360
    # runner.crash_restarts=0: the first crash ends the suite, as before
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "correctness", "--launch", "fake", "--quick",
          "--fake-fault", "crash_mid", "--set", "runner.crash_restarts=0", "--out", str(tmp_path / "crash0")], tmp_path,
         timeout=600)
    r0 = _result(tmp_path / "crash0")
    assert r0["verdict"] == "ERROR" and "restarts" not in r0 and len(r0["server_crashes"]) == 1, r0.get("server_crashes")
    smoke = _result(tmp_path / "crash" / "smoke")
    assert {c["id"]: c["verdict"] for c in smoke["cases"]}["smoke.health"] == "PASS"


def test_round_dry_run_parses_the_command_line(tmp_path):
    """round.sh's dry run hands the stage's final testkit command line to testkit's own argument
    parsing: a serve argument string that starts with -- and has no space still passes, and a line
    testkit would reject fails the dry run (DRY_RUN_FAIL, rc 3) instead of a lease."""
    hosts = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    if not hosts:
        pytest.skip("no internal host file")
    script = ROOT / "jobs" / "internal" / "round.sh"

    def dry(**env):
        e = dict(os.environ, DRY_RUN="1", TK_BIN="__BIN__", **env)
        return subprocess.run(["bash", str(script), str(hosts[0]), "hy4", "correctness", str(tmp_path / "r")],
                              env=e, capture_output=True, text=True, timeout=300)

    for args in ("--disable-speculative-decoding", "--config=/x/serve.toml"):
        r = dry(TK_SERVE_ARGS=args)
        assert r.returncode == 0 and "DRY_RUN_OK" in r.stdout, r.stdout + r.stderr
    r = dry(TK_ONLY="--bogus")
    assert r.returncode == 3 and "DRY_RUN_FAIL" in r.stdout and "DRY_RUN_OK" not in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "r").exists()


def test_dry_run_refuses_a_launch_the_profile_does_not_have(tmp_path):
    """robust.launch NAME is resolved at start, after the lease began: a dry run resolves it too, so a
    lifecycle line naming a launch its model's profile lacks fails the dry run (DRY_RUN_FAIL, rc 3)."""
    hosts = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    if not hosts:
        pytest.skip("no internal host file")
    script = ROOT / "jobs" / "internal" / "round.sh"

    def dry(model, launch):
        e = dict(os.environ, DRY_RUN="1", TK_BIN="__BIN__", TK_SET=f"robust.launch={launch}", TK_ONLY="robust.pressure")
        return subprocess.run(["bash", str(script), str(hosts[0]), model, "lifecycle", str(tmp_path / f"r-{model}")],
                              env=e, capture_output=True, text=True, timeout=300)

    from testkit import profiles

    assert profiles.load_model("hy4").get("robust.launches.pressure") is None
    r = dry("hy4", "pressure")
    assert r.returncode == 3 and "DRY_RUN_FAIL" in r.stdout and "DRY_RUN_OK" not in r.stdout, r.stdout + r.stderr
    assert "robust.launch 'pressure'" in r.stdout + r.stderr
    assert profiles.load_model("dsv4pro").get("robust.launches.pressure")
    r = dry("dsv4pro", "pressure")
    assert r.returncode == 0 and "DRY_RUN_OK" in r.stdout, r.stdout + r.stderr


def test_a_serve_config_file_is_published_as_its_settings(tmp_path):
    """An inferground --config file in a baseline's recorded launch is expanded into its settings; a file
    that cannot be read, sets nothing or names a machine path has no published form and is refused, and
    a perf-baseline dry run with such a file fails before any lease."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("public_config", ROOT / "jobs" / "internal" / "public_config.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    off = tmp_path / "off.toml"
    off.write_text("[scheduler]\nihc_hpc = false\nmega_moe = false\n[cache.host]\nsize_gb = 64\n")
    want = "inferground serve --config '[scheduler] ihc_hpc = false; mega_moe = false [cache.host] size_gb = 64'"
    assert pc.public(f"inferground serve --config={off} ") == want
    assert pc.public(f"inferground serve --config {off}") == want
    assert pc.public("inferground serve --disable-speculative-decoding") == "inferground serve --disable-speculative-decoding"
    empty, local = tmp_path / "empty.toml", tmp_path / "local.toml"
    empty.write_text("# nothing\n")
    local.write_text('[cache]\ndir = "/data/x"\n')
    for bad in (tmp_path / "missing.toml", empty, local):
        with pytest.raises(ValueError):
            pc.public(f"inferground serve --config={bad}")
    hosts = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    if not hosts:
        return
    script = ROOT / "jobs" / "internal" / "round.sh"
    for args, rc in ((f"--config={off}", 0), (f"--config={tmp_path / 'missing.toml'}", 3)):
        e = dict(os.environ, DRY_RUN="1", TK_BIN="__BIN__", TK_SERVE_ARGS=args)
        r = subprocess.run(["bash", str(script), str(hosts[0]), "hy4", "perf-baseline", str(tmp_path / "r")],
                           env=e, capture_output=True, text=True, timeout=300)
        assert r.returncode == rc and ("DRY_RUN_OK" in r.stdout) == (rc == 0), r.stdout + r.stderr
        assert rc == 0 or "DRY_RUN_FAIL" in r.stdout


def test_every_plan_line_is_valid():
    """Every internal plan line (label, lease <= 3.5 h, payload) names a stage the payload script
    knows and a recipe it can build (DRY_RUN=1; no GPU, no engine start). Rows of other sessions'
    scripts are checked for their columns and that the script exists. Only rows for this machine
    (their host file is the first one, as _internal_host reads it) are dry-run here: a row for
    another machine names that machine's paths, so here its fields are checked and its host file
    must exist; its paths are checked on that machine (host-env-paths.sh) before it is handed over."""
    import shlex
    from concurrent.futures import ThreadPoolExecutor

    plans = sorted((ROOT / "jobs" / "internal").glob("plan-*.tsv"))
    if not plans:
        pytest.skip("no internal plan files")
    # outputs live under the machines' shared work root: two levels above the data cache
    data = _internal_host().get("TESTKIT_DATA", "")
    run_root = "/" + "/".join(Path(data).parts[1:3]) + "/" if data else "/"
    hosts = sorted((ROOT / "jobs" / "internal" / "hosts").glob("*.env"))
    local_host = hosts[0].name if hosts else None
    bad, outs, runs = [], {}, []
    for plan in plans:
        for n, line in enumerate(plan.read_text().splitlines(), 1):
            if not line.strip():
                continue
            cols = line.split("\t")
            label, lease, payload = cols[:3]
            minutes = int(lease.rstrip("m").split("@")[0])
            if minutes > 210:
                bad.append(f"{plan.name}:{n} lease {lease}")
            argv = shlex.split(payload)
            extra_env = {}
            if argv[:2] == ["env", "-C"]:
                argv = argv[3:]
            # leading VAR=value words (after env -C, or a bare shell prefix as the executor runs it)
            while argv and "=" in argv[0] and not argv[0].startswith(("/", "-")):
                k, _, v = argv.pop(0).partition("=")
                extra_env[k] = v
            if len(cols) == 4:  # remote-executor form: column 4 is the output directory pulled back
                out = cols[3]
                # baseline-ref.sh writes OUT itself; round.sh writes ROUND_DIR/<stage>
                # (or an argument of another session's script, e.g. OUT followed by an arm order)
                outs_ok = (*argv[1:], f"{argv[-1]}/{argv[-2]}") if argv[-2:-1] else (argv[-1],)
                if not out.startswith(run_root) or out not in outs_ok:
                    bad.append(f"{plan.name}:{n} {label}: column 4 {out} must be the payload's OUT under {run_root}")
                if out in outs:
                    bad.append(f"{plan.name}:{n} {label}: output directory also used by {outs[out]}")
                outs[out] = f"{plan.name}:{n}"
            elif len(cols) != 3:
                bad.append(f"{plan.name}:{n}: {len(cols)} columns")
            # Another session's payload (its script outside this tree) is rehearsed by its owner and
            # may preflight paths of the target machine only: here it must exist, not run.
            script = next((a for a in argv[1:] if a.endswith((".sh", ".py"))), "")
            if argv[:1] == ["bash"] and script and "/testkit/jobs/internal/" not in script:
                if not Path(script).is_file():
                    bad.append(f"{plan.name}:{n} {label}: payload script {script} missing")
                continue
            host = next((a for a in argv[1:] if a.endswith(".env") and "/hosts/" in a), None)
            if host is not None and Path(host).name != local_host:
                if not (ROOT / "jobs" / "internal" / "hosts" / Path(host).name).is_file():
                    bad.append(f"{plan.name}:{n} {label}: host file {Path(host).name} missing")
                continue
            runs.append((f"{plan.name}:{n} {label}", argv, dict(os.environ, DRY_RUN="1", **extra_env)))

    def dry_run(job):
        where, argv, env = job
        r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or "DRY_RUN_OK" not in r.stdout:
            return f"{where}: rc={r.returncode} {r.stderr.strip()[-200:]}"
        return None

    # the dry runs are independent (no GPU, no engine start): eight at a time
    with ThreadPoolExecutor(8) as ex:
        bad += [e for e in ex.map(dry_run, runs) if e]
    assert not bad, bad


def test_baseline_to_out_and_merge(tmp_path):
    """By default `testkit baseline` records into <out>/baselines and leaves the tree alone;
    baseline-merge lists first and writes only with --apply; a tampered artifact is refused."""
    tree = tmp_path / "tree"
    env = dict(_env(tmp_path), TESTKIT_BASELINES=str(tree))
    env.pop("TESTKIT_BASELINE_TO_OUT", None)   # the default (conftest sets 0 for the other self-tests)
    out = tmp_path / "bl"
    p = subprocess.run([PY, "-m", "testkit", "baseline", "--engine", "vllm", "--engine-version", "fake",
                        "--engine-config", "fake default", "--model", "fake", "--hw", "cpu", "--suite", "correctness",
                        "--only", "correctness.self_consistency", "--only", "correctness.sampling.self",
                        "--launch", "fake", "--quick", "--out", str(out)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert "wrote" in p.stdout, p.stdout + p.stderr
    assert not tree.exists(), "the baseline tree must not be written"
    rec = out / "baselines" / "fake" / "cpu" / "correctness.json"
    doc = json.loads(rec.read_text())
    assert {e["case"] for e in doc["entries"]} >= {"correctness.sampling.self"}
    merge = [PY, "-m", "testkit", "baseline-merge", str(out / "baselines"), "--dest", str(tree)]
    p = subprocess.run(merge, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "NEW" in p.stdout and not tree.exists(), p.stdout + p.stderr
    p = subprocess.run(merge + ["--apply"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    merged = json.loads((tree / "fake" / "cpu" / "correctness.json").read_text())
    assert [e["case"] for e in merged["entries"]] == [e["case"] for e in doc["entries"]]
    for e in merged["entries"]:
        if e.get("artifact"):
            assert (tree / "fake" / "cpu" / e["artifact"]["path"]).exists()
    p = subprocess.run(merge, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert "REPLACE" in p.stdout, p.stdout
    art = next(e["artifact"]["path"] for e in doc["entries"] if e.get("artifact"))
    (rec.parent / art).write_bytes(b"tampered")
    p = subprocess.run(merge + ["--apply"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "sha256" in (p.stdout + p.stderr)


def test_reference_comparison_classes():
    """A case the reference fails never counts against the system under test."""
    from testkit.compare import classify

    def c(v, reason=""):
        return {"verdict": v, "reason": reason}
    assert classify(c("PASS"), c("PASS")) == "both_pass"
    assert classify(c("FAIL"), c("PASS")) == "regression"
    assert classify(c("PASS"), c("FAIL")) == "ref_noncompliant"
    assert classify(c("FAIL"), c("FAIL")) == "both_fail"
    assert classify(c("PASS"), c("ERROR", "not run: server crashed earlier (x)")) == "ref_not_run"
    assert classify(c("PASS"), c("ERROR", "server crashed during this case (x); y")) == "ref_crashed"
    assert classify(c("PASS"), None) == "ref_not_run"
    assert classify(c("SKIP"), c("FAIL")) == "skipped"


def test_chat_null_distribution_modes():
    """The chat wide gate's null: the reference's own runs, or the second reference engine."""
    from testkit.core import InfraError
    from testkit.suites.correctness import chat_null

    ref = ({"1": "abcdef", "2": "xyz"}, {"1": "abcxyz", "2": "xyz"})
    other = ({"1": "abQ", "2": "xQ"}, None)
    by = {"sglang": ref, "vllm": other}
    d, name = chat_null(by, "sglang", ["1", "2"], "reference_self")
    assert (d, name) == ([3, 3], "sglang~sglang")
    d, name = chat_null(by, "sglang", ["1", "2"], "cross_reference", pref=("sglang", "vllm"))
    assert (d, name) == ([2, 1], "vllm~sglang")
    d, name = chat_null({"sglang": ref}, "sglang", ["1", "2"], "cross_reference")
    assert d == [3, 3] and name.startswith("sglang~sglang (fallback")
    with pytest.raises(InfraError):
        chat_null(by, "sglang", ["1"], "bogus")
    # reference_batch: the reference's two runs under different batch conditions, else ERROR
    cond = {"a": {"concurrency": 1}, "b": {"concurrency": 32}}
    d, name = chat_null(by, "sglang", ["1", "2"], "reference_batch", conditions=cond)
    assert (d, name) == ([3, 3], "sglang@c1~sglang@c32")
    for bad in (None, {"a": {"concurrency": 32}, "b": {"concurrency": 32}}, {"a": {"concurrency": 1}}):
        with pytest.raises(InfraError, match="two batch conditions"):
            chat_null(by, "sglang", ["1", "2"], "reference_batch", conditions=bad)


def test_chat_null_reference_batch_end_to_end(tmp_path):
    """--set correctness.self_concurrency=1,4 records the reference's two runs with their conditions;
    a profile with chat_divergence_null = "reference_batch" is judged against them, and ERRORs on a
    reference recorded without them."""
    base = ["--model", "fake", "--hw", "cpu", "--suite", "correctness", "--launch", "fake", "--quick"]
    p = _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
              *base, "--only", "correctness.self_consistency", "--set", "correctness.self_concurrency=1,4",
              "--out", str(tmp_path / "bl")], tmp_path)
    c = _result(tmp_path / "bl")["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["conditions"] == {"a": {"concurrency": 1}, "b": {"concurrency": 4}}, \
        (c, p.stderr[-800:])
    prof = tmp_path / "fake-batch-null.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text()
                    + '\n[correctness]\nchat_divergence_null = "reference_batch"\n')
    run = ["run", "--model", str(prof), *base[2:], "--only", "correctness.greedy_agreement"]
    _run(run + ["--out", str(tmp_path / "run")], tmp_path)
    c = _result(tmp_path / "run")["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["null_distribution"] == "sglang@c1~sglang@c4", c
    # a reference recorded without the conditions: the null cannot be formed
    _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
          *base, "--only", "correctness.self_consistency", "--out", str(tmp_path / "bl2")], tmp_path)
    _run(run + ["--out", str(tmp_path / "run2")], tmp_path)
    c = _result(tmp_path / "run2")["cases"][0]
    assert c["verdict"] == "ERROR" and "two batch conditions" in c["reason"], c


def test_reference_failed_rate_is_kept_and_not_compared(tmp_path):
    """A constrained-output rate the reference itself fails is recorded with its verdict; the
    system under test is then judged by the absolute gates only (no Fisher comparison)."""
    out = tmp_path / "bl"
    p = _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
              "--model", "fake", "--hw", "cpu", "--suite", "api", "--only", "api.tools.required",
              "--only", "api.structured.regex", "--launch", "fake", "--quick", "--fake-fault", "tool_args_invalid",
              "--out", str(out)], tmp_path)
    doc = json.loads((tmp_path / "baselines" / "fake" / "cpu" / "api.json").read_text())
    by = {e["case"]: e for e in doc["entries"]}
    assert by["api.tools.required"]["reference_verdict"] == "FAIL", (by, p.stdout[-1500:])
    assert by["api.tools.required"]["mean"] == 0.0
    assert "reference_verdict" not in by["api.structured.regex"]
    run = tmp_path / "run"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "api", "--only", "api.tools.required",
          "--only", "api.structured.regex", "--launch", "fake", "--quick", "--out", str(run)], tmp_path)
    cases = {c["id"]: c for c in _result(run)["cases"]}
    t = cases["api.tools.required"]
    assert t["verdict"] == "PASS" and t["metrics"]["reference"].startswith("non-compliant"), t
    assert "reference_rate_pvalue_min" not in [g["key"] for g in t["gates"]]
    assert "reference_rate_pvalue_min" in [g["key"] for g in cases["api.structured.regex"]["gates"]]


def test_forced_tool_call_classes():
    """Non-strict forced tools: format / name / type errors are violations, a missing required
    argument is schema non-compliance; with strict, the latter is a violation too."""
    from testkit.suites.api import TIME_TOOL, _call_kind, _strict

    def call(args):
        return {"id": "c1", "type": "function", "function": {"name": "get_local_time", "arguments": args}}
    assert _call_kind(call('{"city": "Berlin"}'), [TIME_TOOL], False) == (None, None)
    assert _call_kind(call("{}"), [TIME_TOOL], False)[0] == "schema"
    assert _call_kind(call("{}"), [_strict(TIME_TOOL)], True)[0] == "violation"
    assert _call_kind(call('{"city": 7}'), [TIME_TOOL], False)[0] == "violation"
    assert _call_kind(call('{"city": "B"'), [TIME_TOOL], False)[0] == "violation"
    assert _call_kind(call('{"city": "B", "x": 1}'), [_strict(TIME_TOOL)], True)[0] == "violation"
    assert _call_kind(call('{"city": "B", "x": 1}'), [TIME_TOOL], False) == (None, None)


def test_accuracy_budget_tier_and_truncation(tmp_path):
    """--set accuracy.max_tokens=N records acc@N / truncated@N beside the default tier."""
    _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
          "--model", "fake", "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gpqa_diamond",
          "--launch", "fake", "--quick", "--set", "accuracy.max_tokens=99", "--out", str(tmp_path / "bl")], tmp_path)
    doc = json.loads((tmp_path / "baselines" / "fake" / "cpu" / "accuracy.json").read_text())
    metrics = {(e["case"], e["metric"]) for e in doc["entries"]}
    assert ("accuracy.gpqa_diamond", "acc@99") in metrics and ("accuracy.gpqa_diamond", "truncated@99") in metrics
    assert all(e["provenance"]["options"] == {"accuracy.max_tokens": 99} for e in doc["entries"])
    run = tmp_path / "run"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gpqa_diamond",
          "--launch", "fake", "--quick", "--set", "accuracy.max_tokens=99", "--out", str(run)], tmp_path)
    c = _result(run)["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["max_tokens_tier"] == 99, c
    assert "truncated_fisher_p_higher" in c["metrics"] and "truncated_fisher_p_lower" in c["metrics"], c["metrics"]


def test_perf_official_method(tmp_path):
    """perf.official: warmup + verified flush + synchronised start (the first wave leaves together);
    a InferGround baseline of another method is never gated against (ERROR)."""
    base = tmp_path / "baselines" / "fake" / "cpu"
    base.mkdir(parents=True)
    prov = {"engine": "inferground", "version": "x", "weights_sha256": "w", "config": "c", "hw": "cpu",
            "date": "2026-11-18", "runs": 1, "job_ids": ["j"]}
    (base / "perf.json").write_text(json.dumps({"schema": 1, "model": "fake", "hw": "cpu", "suite": "perf", "entries": [
        {"case": "perf.official", "metric": "output_tok_per_s", "mean": 1000.0, "stderr": None, "n": 1, "provenance": prov}]}))
    out = tmp_path / "run"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "perf", "--only", "perf.official", "--launch", "fake",
          "--quick", "--out", str(out)], tmp_path)
    c = _result(out)["cases"][0]
    assert c["verdict"] == "ERROR" and "re-record" in c["reason"], c
    run = c["metrics"]["runs"][0]
    assert run["warmup_ok"] == run["warmup_requests"] and run["start_spread_s"] < 0.5, run
    assert c["metrics"]["method"] == "bench_serving-aligned-2026-11-19"


def test_accuracy_recommended_decoding(tmp_path):
    """accuracy.decoding = recommended: chat evals sample with [sampling] and record acc.sampled
    beside greedy readings; gsm8k (completion) stays greedy under the plain name."""
    prof = tmp_path / "fake-sampled.toml"
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    prof.write_text(text.replace("[accuracy]\n", "[accuracy]\ndecoding = \"recommended\"\n", 1))
    _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
          "--model", str(prof), "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gpqa_diamond",
          "--only", "accuracy.gsm8k", "--launch", "fake", "--quick", "--out", str(tmp_path / "bl")], tmp_path)
    doc = json.loads(next((tmp_path / "baselines").glob("*/cpu/accuracy.json")).read_text())
    got = {(e["case"], e["metric"]): e["decoding"] for e in doc["entries"]}
    assert got[("accuracy.gpqa_diamond", "acc.sampled")] == "sampled", got
    assert got[("accuracy.gsm8k", "acc")] == "greedy", got
    run = tmp_path / "run"
    _run(["run", "--model", str(prof), "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gpqa_diamond",
          "--launch", "fake", "--quick", "--out", str(run)], tmp_path)
    c = _result(run)["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["decoding"]["name"] == "sampled", c
    assert "looping" in c["metrics"]


def test_preflight_kernel_groups(tmp_path):
    """preflight stops a binary whose install tree lacks kernel groups the profile lists."""
    kdir = tmp_path / "inferground-kernels"
    (kdir / "glm53" / "flashinfer-cubin").mkdir(parents=True)
    fake = tmp_path / "inferground"
    info = {"model": "glm53", "hw": "b200x8", "profile": "release", "git_sha": "x", "kernel_stamp": "s",
            "kernels": {"dir": str(kdir)}}
    fake.write_text("#!/bin/sh\necho '" + json.dumps(info) + "'\n")
    fake.chmod(0o755)
    p = _run(["preflight", "--model", "glm53", "--hw", "b200x8", "--suite", "smoke", "--launch", str(fake),
              "--model-path", str(tmp_path)], tmp_path)
    assert p.returncode != 0 and "kernel groups missing" in p.stdout and "deepgemm-runtime" in p.stdout, p.stdout


def test_engine_neutral_output_forms():
    """vLLM's 'reasoning' field and SGLang's think-in-content compare equal; answers are found
    after the think block whichever field holds it."""
    from testkit.client import answer_part, comparable

    vllm = "The user asks X. Let me think.\x00Answer: B"
    sglang_split_failed = "\x00The user asks X. Let me think.</think>Answer: B"
    inferground = "The user asks X. Let me think.\x00Answer: B"
    assert comparable(vllm) == comparable(sglang_split_failed) == comparable(inferground)
    assert answer_part(vllm) == "Answer: B"
    assert answer_part(sglang_split_failed) == "Answer: B"
    unfinished = "\x00The user asks X. Still thinking"
    assert answer_part(unfinished, always_thinks=True) == ""
    assert answer_part(unfinished, always_thinks=False) == "The user asks X. Still thinking"


def test_serve_config_merges_into_the_single_config_file(tmp_path):
    """serve accepts one --config file: the profile's [serve.config] table is deep-merged into the
    file the serve arguments already pass (keys such as "glm53.stage_manifest" survive)."""
    from testkit import tomlcompat
    from testkit.launch import merged_serve_config

    given = tmp_path / "given.toml"
    given.write_text('[scheduler]\n"glm53.stage_manifest" = "/x/manifest.json"\nmax_running = 32\n')
    args = merged_serve_config({"scheduler": {"prefix_cache": True}},
                               ["--port", "1", "--config", str(given)], tmp_path / "merged.toml")
    assert args.count("--config") == 1 and args[:2] == ["--port", "1"]
    merged = tomlcompat.load_path(tmp_path / "merged.toml")
    assert merged == {"scheduler": {"glm53.stage_manifest": "/x/manifest.json", "max_running": 32,
                                    "prefix_cache": True}}
    args = merged_serve_config({"scheduler": {"prefix_cache": True}}, [f"--config={given}"], tmp_path / "m2.toml")
    assert args == ["--config", str(tmp_path / "m2.toml")]
    import pytest as _pytest

    with _pytest.raises(ValueError):
        merged_serve_config({}, ["--config", "a", "--config", "b"], tmp_path / "m3.toml")


def test_recorded_serve_config_is_the_merged_launch(tmp_path, monkeypatch):
    """result.json's env.serve_config is --print-config of the start itself: when the run merges the
    profile's config (here the prefix cache of a correctness run) into the --config file the serve
    arguments pass, the recorded configuration is that of server/serve-config.toml, not of the given file."""
    import json as _json

    from testkit import cli, runner, tomlcompat

    stub = tmp_path / "engine"
    stub.write_text(
        "#!" + sys.executable + "\n"
        "import json, sys, tomllib\n"
        "a = sys.argv[1:]\n"
        "if a[:1] == ['info']:\n"
        "    print(json.dumps({'git_sha': 'stub'})); sys.exit(0)\n"
        "cfg = {}\n"
        "for i, x in enumerate(a):\n"
        "    if x == '--config': cfg = tomllib.load(open(a[i + 1], 'rb'))\n"
        "    elif x.startswith('--config='): cfg = tomllib.load(open(x.split('=', 1)[1], 'rb'))\n"
        "print(json.dumps(cfg))\n")
    stub.chmod(0o755)
    given = tmp_path / "given.toml"
    given.write_text("[scheduler]\nmax_running = 32\n")
    seen = {}
    real = runner.serve_config

    def capture(binary, model_path, serve_args=""):
        seen["cfg"] = real(binary, model_path, serve_args)
        raise SystemExit(0)

    monkeypatch.setattr(runner, "serve_config", capture)
    out = tmp_path / "o"
    with pytest.raises(SystemExit):
        cli.main(["run", "--model", "glm53", "--hw", "cpu", "--suite", "correctness", "--out", str(out),
                  "--launch", str(stub), "--model-path", str(tmp_path), f"--serve-args=--config={given}"])
    launched = tomlcompat.load_path(out / "server" / "serve-config.toml")
    assert launched["scheduler"]["prefix_cache"] is True and launched["scheduler"]["max_running"] == 32
    assert _json.loads(_json.dumps(seen["cfg"])) == launched, seen


def test_round_summary_use_and_binaries(tmp_path):
    """--use STAGE=DIR supersedes the round's own stage; every part names its build."""
    def res(d: Path, suite, job, sha, verdict="PASS"):
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({
            "suite": suite, "job_id": job, "verdict": verdict, "counts": {}, "guard": {"guard": "ok"},
            "env": {"binary_sha256": "ab" * 32, "binary_info": {"git_sha": sha * 5, "kernel_stamp": "k"}}}))
    rnd = tmp_path / "round"
    res(rnd / "smoke", "smoke", "j1", "a1b2")
    res(rnd / "correctness", "correctness", "j2", "a1b2", "FAIL")
    res(tmp_path / "rerun" / "correctness", "correctness", "j3", "c3d4")
    p = _run(["round-summary", str(rnd), "--use", f"correctness={tmp_path / 'rerun' / 'correctness'}"], tmp_path)
    doc = json.loads((rnd / "round.json").read_text())
    part = doc["suites"]["correctness"]["parts"][0]
    assert part["job_id"] == "j3" and part["binary"]["git_sha"] == "c3d4c3d4c" and part["from"]
    assert doc["suites"]["correctness"]["verdict"] == "PASS"
    assert [e["job_id"] for e in doc["superseded"]] == ["j2"]
    assert {b["git_sha"] for b in doc["binaries"]} == {"a1b2a1b2a", "c3d4c3d4c"}
    assert "@c3d4c3d4c" in p.stdout


def test_round_summary_perf_rerun_hint(tmp_path):
    """A perf stage failing the regression gate gets a re-run hint with both stages' readings and
    their mean; the verdict stays per stage (no averaging of the gate)."""
    def perf(d: Path, job, tput, ok):
        d.mkdir(parents=True)
        gate = {"key": "perf_regression_max", "value": 0.0 if ok else 0.03, "op": "<=", "threshold": 0.02, "pass": ok}
        (d / "result.json").write_text(json.dumps({
            "suite": "perf", "job_id": job, "verdict": "PASS" if ok else "FAIL", "counts": {}, "guard": {"guard": "ok"},
            "config": {"model": "fake", "hw": "cpu"},
            "env": {"binary_sha256": "ab" * 32, "binary_info": {"git_sha": "a1b2" * 5, "kernel_stamp": "k"}},
            "cases": [{"id": "perf.official", "verdict": "PASS" if ok else "FAIL",
                       "metrics": {"output_tok_per_s": tput}, "gates": [gate]}]}))
    rnd = tmp_path / "round"
    perf(rnd / "perf-baseline", "j1", 1000.0, True)
    perf(rnd / "perf", "j2", 960.0, False)
    p = _run(["round-summary", str(rnd)], tmp_path)
    doc = json.loads((rnd / "round.json").read_text())
    adv = doc["suites"]["perf"]["advice"]
    assert doc["suites"]["perf"]["verdict"] == "FAIL"
    assert adv["mean_output_tok_per_s"] == 980.0
    assert sorted(r["stage"] for r in adv["readings"]) == ["perf", "perf-baseline"]
    assert "re-run to confirm" in adv["note"] and "perf advice" in p.stdout


def test_baseline_provenance_is_scrubbed(tmp_path):
    """Published provenance carries no machine-local paths or gpuNN host names; every write scrubs."""
    from testkit.baselines import scrub, write_entries

    prov = {"engine": "sglang", "version": "v", "weights_sha256": "w", "hw": "cpu", "date": "d", "runs": 1,
            "job_ids": ["j"], "config": "x --model-path /data/w/M --stage /home/u/ex/stage-1 /usr/local/cuda/bin/nvcc",
            "note": "gpu42, measured", "extra": [{"cache": "/tmp/a/b/c"}]}
    assert scrub(prov)["config"] == "x --model-path <local>/w/M --stage <local>/ex/stage-1 /usr/local/cuda/bin/nvcc"
    assert scrub(prov)["note"] == "b200-node, measured" and scrub(prov)["extra"] == [{"cache": "<local>/b/c"}]
    p = write_entries("m", "h", "s", [{"case": "c", "metric": "x", "mean": 1.0, "n": 1, "provenance": prov}], {},
                      root=tmp_path)
    text = p.read_text()
    assert "/data/" not in text and "/home/" not in text and "gpu42" not in text


def test_reasoning_toggle_values():
    """A template whose thinking switch takes other values than true / false (an effort name) gets
    the profile's reasoning.toggle_on / toggle_off; without them the switch is a boolean."""
    from types import SimpleNamespace

    from testkit.profiles import list_profiles, load_model
    from testkit.suites import api, common

    def ctx(reasoning):
        return SimpleNamespace(model=SimpleNamespace(get=lambda k, d=None: {
            f"model.reasoning.{n}": v for n, v in reasoning.items()}.get(k, d)))

    named = ctx({"toggle": "chat_template_kwargs.reasoning_effort", "toggle_on": "high", "toggle_off": "no_think"})
    assert common.no_think(named) == {"chat_template_kwargs": {"reasoning_effort": "no_think"}}
    assert api._thinking_kwargs(named, True) == {"reasoning_effort": "high"}
    plain = ctx({"toggle": "chat_template_kwargs.thinking"})
    assert common.thinking_kwargs(plain, False) == {"chat_template_kwargs": {"thinking": False}}
    assert common.no_think(ctx({})) == {}
    # the released profiles keep the boolean switch: the request bodies are unchanged
    want = {"glm53": {}, "dsv4pro": {"chat_template_kwargs": {"thinking": False}},
            "dsv41f": {"chat_template_kwargs": {"thinking": False}}}
    for name, body in want.items():
        prof = SimpleNamespace(model=load_model(name))
        assert common.no_think(prof) == body, name
        assert common.thinking_kwargs(prof, True) == ({"chat_template_kwargs": {"thinking": True}} if body else {}), name
    # a profile that names one value of the switch names both
    for name in list_profiles("model"):
        r = load_model(name).get("model.reasoning") or {}
        if "toggle_on" in r or "toggle_off" in r:
            assert r.get("toggle_on") is not None and r.get("toggle_off") is not None, (name, r)


def test_suite_data_covers_reads():
    """preflight's per-suite dataset list covers every dataset a suite's cases read, including reads
    in helpers imported from other suite modules (perf.mix reuses stability's mixed items)."""
    from testkit.cli import SUITE_DATA, SUITE_DATA_IF

    sdir = ROOT / "testkit" / "suites"
    read = re.compile(r'ctx\.data\.\w+\("([^"]+)"')
    src = {f.stem: f.read_text() for f in sdir.glob("*.py")}
    for mod, text in src.items():
        suites = {cid.split(".")[0] for cid in re.findall(r'@case\("([^"]+)"', text)}
        if not suites:
            continue
        names = set(read.findall(text))
        for dep in re.findall(r"from testkit\.suites\.(\w+) import", text):
            names |= set(read.findall(src.get(dep, "")))
        for s in suites:
            missing = names - set(SUITE_DATA.get(s, [])) - {d for _, d in SUITE_DATA_IF.get(s, [])}
            assert not missing, f"{mod}.py: suite {s!r} reads {sorted(missing)} not in SUITE_DATA[{s!r}]"


def test_manifest_local_additions(tmp_path, monkeypatch):
    """data/MANIFEST.d/*.toml adds dataset entries (the directory may be absent, as in an export that
    leaves out every file in it); an id already in the manifest is refused."""
    import testkit.data as data
    from testkit.core import InfraError

    (tmp_path / "MANIFEST").write_text('[[dataset]]\nid = "a"\nkind = "raw"\nfile = "a.json"\n')
    monkeypatch.setattr(data, "MANIFEST", tmp_path / "MANIFEST")
    assert sorted(data.DataStore(str(tmp_path)).manifest) == ["a"]   # no MANIFEST.d: no additions
    (tmp_path / "MANIFEST.d").mkdir()
    (tmp_path / "MANIFEST.d" / "x.toml").write_text('[[dataset]]\nid = "b"\nkind = "raw"\nfile = "b.json"\n')
    assert sorted(data.DataStore(str(tmp_path)).manifest) == ["a", "b"]
    assert sorted(data.DataStore(str(tmp_path), tmp_path / "MANIFEST").manifest) == ["a"]   # an explicit manifest only
    (tmp_path / "MANIFEST.d" / "y.toml").write_text('[[dataset]]\nid = "a"\nkind = "raw"\nfile = "c.json"\n')
    with pytest.raises(InfraError, match="already in the manifest"):
        data.DataStore(str(tmp_path))


def test_max_context_uses_the_served_limit(tmp_path):
    """stability.max_context judges the server's own max_model_len (/v1/models), not a longer limit
    in the profile: the fake serves 32768 while the profile says 65536; the case passes at 32768."""
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "max_model_len = 32768\n" in text
    prof = tmp_path / "fake-long.toml"
    prof.write_text(text.replace("max_model_len = 32768\n", "max_model_len = 65536\n", 1))
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "bl"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--launch", "fake",
                    "--quick", "--suite", "stability", "--only", "stability.max_context", "--out", str(tmp_path / "run")],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    c = json.loads((tmp_path / "run" / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS", c
    m = c["metrics"]
    assert m["max_model_len"] == 32768 and m["max_model_len_source"] == "server" and m["profile_max_model_len"] == 65536, m


def test_gsm8k_reference_scored_another_way_is_not_compared(tmp_path):
    """A GSM8K reference records its scoring rule in its provenance; a run against one scored with
    another rule (or none recorded) is an ERROR that asks for a rescore, not a verdict."""
    from testkit.evals import simple_evals as se

    _run(["baseline", "--engine", "sglang", "--engine-version", "fake", "--engine-config", "fake default",
          "--model", "fake", "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gsm8k",
          "--launch", "fake", "--quick", "--into-tree", "--out", str(tmp_path / "bl")], tmp_path)
    f = tmp_path / "baselines" / "fake" / "cpu" / "accuracy.json"
    doc = json.loads(f.read_text())
    [e] = [x for x in doc["entries"] if x["case"] == "accuracy.gsm8k" and x["metric"] == "acc"]
    assert e["provenance"]["scoring"] == se.GSM8K_SCORING and "scoring" not in {k for k in e if k != "provenance"}
    run = tmp_path / "run"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gsm8k",
          "--launch", "fake", "--quick", "--out", str(run)], tmp_path)
    c = _result(run)["cases"][0]
    assert c["verdict"] == "PASS" and c["metrics"]["scoring"] == se.GSM8K_SCORING, c
    del e["provenance"]["scoring"]
    f.write_text(json.dumps(doc))
    run2 = tmp_path / "run2"
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "accuracy", "--only", "accuracy.gsm8k",
          "--launch", "fake", "--quick", "--out", str(run2)], tmp_path)
    c = _result(run2)["cases"][0]
    assert c["verdict"] == "ERROR" and "rescore" in c["reason"], c


def test_timed_readings_after_a_crash_restart_are_void(tmp_path):
    """perf after a crash and restart: the crashing case FAILs, a case that ran on the restarted server is
    ERROR marked void (its numbers kept), and the restarts are listed."""
    _run(["run", "--model", "fake", "--hw", "cpu", "--suite", "perf", "--launch", "fake", "--quick",
          "--fake-fault", "crash_mid", "--guard-gpu", "none", "--out", str(tmp_path / "pv")], tmp_path, timeout=600)
    res = _result(tmp_path / "pv")
    by = {c["id"]: c for c in res["cases"]}
    assert by["perf.official"]["verdict"] == "FAIL", by["perf.official"]
    void = [c for c in res["cases"] if c["reason"].startswith("void: ran on a server restarted after a crash")]
    assert void and all(c["verdict"] == "ERROR" and c["metrics"].get("void_after_restart") for c in void), res["cases"]
    assert res["restarts"] and res["forensics"], res.get("restarts")


def test_round_summary_lists_the_escapes_of_its_release(tmp_path):
    """--escapes FILE --release V: the records caught from V are listed with their proof; one without proof
    is marked (and would fail a passing round)."""
    rnd = tmp_path / "round" / "smoke"
    rnd.mkdir(parents=True)
    (rnd / "result.json").write_text(json.dumps({
        "suite": "smoke", "job_id": "j1", "verdict": "PASS", "counts": {}, "guard": {"guard": "ok"},
        "env": {"binary_sha256": "ab" * 32, "binary_info": {"git_sha": "a1b2" * 5, "kernel_stamp": "k"}}}))
    esc = tmp_path / "escapes.toml"
    esc.write_text('[[escape]]\nid = "a"\ncaught_from = "9.9.9"\nproof = "tests/x.py::t"\n'
                   '[[escape]]\nid = "b"\ncaught_from = "9.9.9"\n[[escape]]\nid = "c"\ncaught_from = "1.1.1"\n')
    p = _run(["round-summary", str(tmp_path / "round"), "--escapes", str(esc), "--release", "9.9.9"], tmp_path)
    doc = json.loads((tmp_path / "round" / "round.json").read_text())
    assert [r["id"] for r in doc["escapes"]["records"]] == ["a", "b"] and doc["escapes"]["no_proof"] == ["b"]
    assert "NO PROOF" in p.stdout
    p = _run(["round-summary", str(tmp_path / "round"), "--escapes", str(esc)], tmp_path)
    assert p.returncode != 0 and "needs --release" in p.stderr
