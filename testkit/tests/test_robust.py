"""robust: /metrics parsing, path coverage (command and round-summary), the soak's judgements, the launch
of a robust run, and robust.lifecycle against the CPU fake (clean, and with a leaked cancel or a panic)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from testkit.suites import robust as rb

ROOT = Path(__file__).resolve().parents[1]

PROM = """# HELP inferground:client_disconnects_total x
# TYPE inferground:client_disconnects_total counter
inferground:client_disconnects_total{model_name="m"} 7
inferground:cached_tokens_total{model_name="m",source="device"} 100
inferground:cached_tokens_total{model_name="m",source="host"} 30
inferground:kv_used_pages{model_name="m",rank="0"} 3
inferground:kv_used_pages{model_name="m",rank="1"} 4
inferground:time_to_first_token_seconds_bucket{le="0.1"} 9
process_resident_memory_bytes 1e9
"""


class _Model:
    def __init__(self, data):
        self.data = data
        self.id = data.get("id", "m")

    def get(self, dotted, default=None):
        cur = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def test_parse_and_metric_value():
    s = rb.parse_prom(PROM)
    assert not any(k.endswith("_bucket") or "_bucket{" in k for k in s)
    assert rb.metric_value(s, "inferground:client_disconnects_total") == 7
    assert rb.metric_value(s, "inferground:cached_tokens_total") == 130
    assert rb.metric_value(s, 'inferground:cached_tokens_total{source="device"}') == 100
    assert rb.metric_value(s, "inferground:kv_used_pages") == 7
    # an exporter that prints a counter only once it moved: absent, not an error (coverage reads 0)
    assert rb.metric_value(s, "inferground:dsv4pro_unstarted_cancellations_total") is None


def _run(d: Path, sha: str, snaps: list[dict], hits=None):
    d.mkdir(parents=True)
    (d / "metrics.final.json").write_text(json.dumps({"snapshots": snaps, "log_hits": hits or {}}))
    (d / "result.json").write_text(json.dumps({"env": {"binary_info": {"git_sha": sha}}}))


MODEL = _Model({"paths": {
    "required": [{"name": "disconnect", "metric": "inferground:client_disconnects_total", "stage": "lifecycle"},
                 {"name": "device hit", "metric": 'inferground:cached_tokens_total{source="device"}', "stage": "cache"},
                 {"name": "switch", "log": "SWITCH_AUDIT", "stage": "lifecycle"}],
    "gaps": [{"name": "unstarted cancel", "where": "x.rs"}]}})


def test_coverage_adds_generations_and_runs(tmp_path):
    a = rb.snapshot_entry({"inferground:client_disconnects_total": 2.0})
    b = rb.snapshot_entry({"inferground:client_disconnects_total": 3.0})   # after a restart: counters restart
    _run(tmp_path / "lifecycle", "abc", [a, b], {"switch": 4})
    _run(tmp_path / "cache", "abc", [rb.snapshot_entry({'inferground:cached_tokens_total{source="device"}': 9.0})])
    rep = rb.coverage(MODEL, rb.collect_runs([tmp_path]))
    assert rep["verdict"] == "PASS", rep
    counts = {r["name"]: r["count"] for r in rep["required"]}
    assert counts == {"disconnect": 5.0, "device hit": 9.0, "switch": 4}
    assert rep["gaps"][0]["name"] == "unstarted cancel"


def test_coverage_reports_a_gap_with_its_count_and_note(tmp_path, capsys):
    from testkit import cli

    model = _Model({"paths": {"required": [], "gaps": [
        {"name": "page reclaim", "metric": "inferground:reclaims_total", "where": "x.rs", "note": "accepted"}]}})
    for i, moved in enumerate((0.0, 2.0)):
        _run(tmp_path / str(i) / "lifecycle", "abc", [rb.snapshot_entry({"inferground:reclaims_total": moved})])
        rep = rb.coverage(model, rb.collect_runs([tmp_path / str(i)]))
        assert rep["verdict"] == "PASS" and rep["gaps"][0]["count"] == moved, rep
        cli._print_coverage(rep)
        line = capsys.readouterr().out.splitlines()[0]
        assert line.startswith("path gap") and "page reclaim" in line and line.endswith("accepted"), line


def test_coverage_fails_on_an_unreached_path_and_errors_on_mixed_builds(tmp_path):
    _run(tmp_path / "r1" / "lifecycle", "abc", [rb.snapshot_entry({"inferground:client_disconnects_total": 1.0})])
    rep = rb.coverage(MODEL, rb.collect_runs([tmp_path / "r1"]))
    assert rep["verdict"] == "FAIL"
    assert rep["not_reached"] == ["device hit", "switch"]
    assert "path not reached: device hit" in rep["reasons"]
    _run(tmp_path / "r1" / "cache", "def", [rb.snapshot_entry({'inferground:cached_tokens_total{source="device"}': 1.0})])
    assert rb.coverage(MODEL, rb.collect_runs([tmp_path / "r1"]))["verdict"] == "ERROR"
    assert rb.coverage(MODEL, [])["verdict"] == "ERROR"


def test_path_coverage_command_exit_codes(tmp_path):
    prof = tmp_path / "m.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text() + """
[paths]
required = [{ name = "disconnect", metric = "inferground:client_disconnects_total", stage = "lifecycle" }]
""")
    _run(tmp_path / "rnd" / "lifecycle", "abc", [rb.snapshot_entry({"inferground:client_disconnects_total": 0.0})])
    cmd = [sys.executable, "-m", "testkit", "path-coverage", "--model", str(prof), str(tmp_path / "rnd"),
           "--out", str(tmp_path / "cov.json")]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and "NOT REACHED" in p.stdout, p.stdout + p.stderr
    assert json.loads((tmp_path / "cov.json").read_text())["not_reached"] == ["disconnect"]
    _run(tmp_path / "rnd" / "lifecycle2", "abc", [rb.snapshot_entry({"inferground:client_disconnects_total": 4.0})])
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr


def _ns(h):
    return int(h * 3_600_000_000_000)


def _rec(start_h, end_h, osl=100, error=None):
    r = {"metadata": {"benchmark_phase": "profiling", "request_start_ns": _ns(start_h), "request_end_ns": _ns(end_h),
                      "was_cancelled": False},
         "metrics": {"output_sequence_length": {"value": osl}}}
    if error:
        r["error"] = error
    return r


def test_hourly_output_full_hours_only():
    recs = [_rec(i / 100, i / 100 + 0.001, 360) for i in range(250)]   # 2.5 h, 100 requests an hour
    recs.append(_rec(0.5, 0.6, 10_000, error={"code": 500}))            # a failure counts no output
    per_h = rb.hourly_output(recs)
    assert len(per_h) == 2 and per_h == [10.0, 10.0]                     # 100 x 360 tokens / 3600 s
    assert rb.hourly_output([]) == []


def test_gauge_growth_hourly_minima():
    rows = [{"t": 1000 + i * 60, "g": 10 + (i // 60) * 5 + (i % 3)} for i in range(180)]   # 3 h, minimum +5 an hour
    g = rb.gauge_growth(rows, "g", 1000)
    assert g["hours"] == 3 and g["first_min"] == 10 and g["last_min"] == 20
    assert g["excess"] == pytest.approx(20 - (10 * 1.05 + 2))
    flat = rb.gauge_growth([{"t": 1000 + i * 60, "g": 4} for i in range(180)], "g", 1000)
    assert flat["excess"] < 0
    assert rb.gauge_growth([{"t": 1, "g": None}], "g", 0) is None


def test_robust_launch_of():
    from testkit.cli import robust_launch_of

    model = _Model({"cache": {"on": {"config": {"scheduler": {"prefix_cache": True}}}},
                    "perf": {"agent_points": {"c256": {"concurrency": 256}}},
                    "perf.agent_launch": {},
                    "robust": {"launches": {"switch": {"config": {"scheduler": {"prefill_switch": True}},
                                                     "env": {"A": 1}}}}})

    def args(only=None, sets=None):
        return SimpleNamespace(only=only, set=sets or [])

    assert robust_launch_of(model, ["cache"], args()) == (None, None)
    name, how = robust_launch_of(model, ["robust"], args(["robust.lifecycle"]))
    assert name == "default" and how["cache_on"] is False
    name, how = robust_launch_of(model, ["robust"], args(["robust.soak"]))
    assert name == "agent" and how["cache_on"] is True
    name, how = robust_launch_of(model, ["robust"], args(["robust.lifecycle"], ["robust.launch=agent"]))
    assert name == "agent" and how["cache_on"] is True
    name, how = robust_launch_of(model, ["robust"], args(["robust.lifecycle"], ["robust.launch=switch"]))
    assert how == {"config": {"scheduler": {"prefill_switch": True}}, "env": {"A": "1"}, "cache_on": False}
    with pytest.raises(SystemExit):
        robust_launch_of(model, ["robust"], args(["robust.lifecycle"], ["robust.launch=nope"]))

    # a model whose device prefix cache is on by default: the default lease and a switch lease have it on
    on = _Model({"cache": {"default_on": True, "on": {"config": {"scheduler": {"prefix_cache": True}}}},
                 "robust": {"launches": {"switch": {"config": {"scheduler": {"prefill_switch": True}}}}}})
    name, how = robust_launch_of(on, ["robust"], args(["robust.lifecycle"]))
    assert name == "default" and how["cache_on"] is True and how["config"] == {}
    assert robust_launch_of(on, ["robust"], args(["robust.lifecycle"], ["robust.launch=switch"]))[1]["cache_on"] is True


def test_missing_parts():
    m = _Model({"perf": {"agent_points": {"c256": 256}}, "lifecycle": {"pressure": {"launch": "pressure"}}})

    def r(case, launch, verdict="PASS"):
        return {"env": {"robust_launch": {"name": launch}}, "cases": [{"id": case, "verdict": verdict}]}
    full = [r("robust.lifecycle", "default"), r("robust.lifecycle", "agent"), r("robust.soak", "agent"),
            r("robust.pressure", "pressure", "FAIL")]
    assert rb.missing_parts(m, full) == []
    assert rb.missing_parts(m, [full[0], r("robust.soak", "agent", "SKIP")]) == [
        "robust.lifecycle@agent", "robust.soak@agent", "robust.pressure@pressure"]


def test_release_profiles_list_paths_and_lifecycle():
    from testkit import profiles

    for m in ("dsv4pro", "dsv41f", "glm53", "hy4"):
        p = profiles.load_model(m)
        assert p.get("model.spec_config_key") and p.get("correctness.spec_off_args"), m
        assert "inferground:aborted_requests_total" in {e.get("metric") for e in p.get("paths.required")}, m
        req = p.get("paths.required")
        assert req and all(e.get("name") and (e.get("metric") or e.get("log")) and e.get("stage") for e in req), m
        assert all(e.get("name") and e.get("where") for e in p.get("paths.gaps") or []), m
        assert int(p.get("lifecycle.long_prompt_tokens")) > 2048, m
        assert p.get("lifecycle.fatal_log"), m


def test_every_profile_of_a_drafting_model_can_check_its_speculation():
    """A profile that names no speculation for a model that drafts skips correctness.spec_decode_equiv unseen."""
    from testkit import profiles

    for m in ("dsv4pro", "dsv41f", "glm53", "hy4", "mimo26f"):
        p = profiles.load_model(m)
        assert p.get("model.spec_decode") not in (None, "", "none"), m
        assert p.get("model.spec_config_key") and p.get("correctness.spec_off_args"), m


@pytest.mark.parametrize("spec,config,bad", [
    ("mtp", {"scheduler": {"drafts": 3}}, False), ("mtp", {"scheduler": {"drafts": 0}}, True),
    ("none", {"a": {"drafts": "dfly"}}, True), ("none", {"drafts": False}, False),
    ("mtp", {"drafts": 0, "derived": {"drafts": 5}}, False), ("mtp", {}, True), ("mtp", "print-config exit 2", True)])
def test_spec_mismatch(spec, config, bad):
    from testkit.runner import spec_mismatch

    m = _Model({"model": {"spec_decode": spec, "spec_config_key": "drafts"}})
    assert bool(spec_mismatch(m, config)) is bad


def _tk(args, tmp, timeout=900):
    env = dict(os.environ, TMPDIR=str(tmp), CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, "-m", "testkit", *args], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout, env=env)


def test_profiles_spell_the_unstarted_load_in_full():
    """A key the point reads and a profile leaves out would only show on the machine."""
    for f in sorted((ROOT / "profiles" / "models").glob("*.toml")):
        own = (tomllib.loads(f.read_text()).get("lifecycle") or {}).get("unstarted")
        if own:
            assert {"at_once", "prompt_tokens", "within_s"} <= set(own), f.name
            assert ("loaders" in own) == ("loader_tokens" in own), f.name
        burst = (tomllib.loads(f.read_text()).get("lifecycle") or {}).get("unstarted_cached")
        if burst:
            assert set(burst) == {"loaders", "loader_tokens", "ranks", "shared_tokens", "at_once", "prompt_tokens",
                                  "within_s"}, f.name


def test_the_unstarted_burst_with_the_cache_on(tmp_path):
    """Bursts on one rank replace the point's own load; the spared request of each ends well."""
    burst = {"loaders": 0, "loader_tokens": 0, "ranks": 2, "shared_tokens": 60, "at_once": 4, "prompt_tokens": 30,
             "within_s": 0.05}
    out = tmp_path / "lc"
    p = _tk(["run", "--model", "fake", "--hw", "cpu", "--suite", "robust", "--only", "robust.lifecycle", "--launch",
             "fake", "--quick", "--set", "lifecycle.drain_s=10", "--set",
             f"lifecycle.unstarted_cached={json.dumps(burst)}", "--out", str(out)], tmp_path)
    c = next(c for c in json.loads((out / "result.json").read_text())["cases"] if c["id"] == "robust.lifecycle")
    pt = c["metrics"]["points"]["unstarted"]
    assert c["verdict"] == "PASS", (c["reason"], p.stdout[-1500:])
    assert pt["attempts"] % 3 == 0 and pt["landed_client_side"] > 0 and not pt["errors"], pt


@pytest.mark.parametrize("fault,expect", [(None, "PASS"), ("cancel_leak", "gauges not back"),
                                          ("cancel_panic", "fatal server log lines"),
                                          ("waiting_zero", "num_requests_waiting stayed 0"),
                                          ("usage_over_one", "kv_cache_usage_perc outside 0 to 1"),
                                          ("abort_ignored", "point not reached: abort")])
def test_lifecycle_on_the_fake(tmp_path, fault, expect):
    out = tmp_path / "lc"
    args = ["run", "--model", "fake", "--hw", "cpu", "--suite", "robust", "--only", "robust.lifecycle",
            "--launch", "fake", "--quick", "--set", "lifecycle.drain_s=10", "--out", str(out)]
    if fault:
        args += ["--fake-fault", fault]
    p = _tk(args, tmp_path)
    res = json.loads((out / "result.json").read_text())
    c = next(c for c in res["cases"] if c["id"] == "robust.lifecycle")
    if fault is None:
        assert c["verdict"] == "PASS", (c.get("reason"), p.stdout[-2000:])
        pts = c["metrics"]["points"]
        assert {"queued", "unstarted", "prefill", "decode", "headers", "timeout", "resend"} <= set(pts)
        assert c["metrics"]["control_agreement"]["share"] == 1.0
        assert c["metrics"]["counter_deltas"]["inferground:client_disconnects_total"] > 0
        v = c["metrics"]["vllm_gauges"]
        assert v["waiting_max"] > 0 and v["kv_usage_min_max"][1] == 0.5, v
        assert v["after_drain"]["vllm:num_requests_waiting"] == v["after_drain"]["vllm:kv_cache_usage_perc"] == 0, v
        snap = json.loads((out / "metrics.final.json").read_text())
        assert rb.metric_value(snap["snapshots"][-1]["series"], "inferground:client_disconnects_total") > 0
    else:
        assert c["verdict"] == "FAIL" and expect in c["reason"], c


def test_a_stuck_point_ends_the_lifecycle_at_its_deadline(tmp_path):
    """/abort_request never answered: the abort point passes its deadline, the case says where it stuck and
    how many of its own requests were unanswered, no later point runs, and the case ends long before the
    requests' own read timeout."""
    out = tmp_path / "lc"
    t0 = time.monotonic()
    p = _tk(["run", "--model", "fake", "--hw", "cpu", "--suite", "robust", "--only", "robust.lifecycle", "--launch",
             "fake", "--quick", "--set", "lifecycle.drain_s=5", "--set", "lifecycle.phase_deadline_s=15",
             "--fake-fault", "abort_hang", "--out", str(out)], tmp_path)
    assert time.monotonic() - t0 < 300, p.stdout[-1500:]
    c = next(c for c in json.loads((out / "result.json").read_text())["cases"] if c["id"] == "robust.lifecycle")
    st = c["metrics"]["stuck"]
    assert c["verdict"] == "FAIL" and "stuck in point abort" in c["reason"], c["reason"]
    assert st["phase"] == "point abort" and st["unanswered_own_requests"] > 0, st
    assert "resend" not in c["metrics"]["points"] and "decode" in c["metrics"]["points"], c["metrics"]["points"]
    assert "robust.lifecycle point abort begin" in p.stderr and "STUCK" in p.stderr, p.stderr[-1500:]


@pytest.mark.parametrize("need,launch,verdict", [(4, "pressure", "PASS"), (10_000, "pressure", "FAIL"),
                                                 (10_000, "other", "PASS")])
def test_pressure_judges_its_counters(tmp_path, need, launch, verdict):
    """"other" is a launch with counters of its own."""
    prof = tmp_path / "fake-pressure.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text() + f"""
[lifecycle.pressure]
launch = "pressure"

[lifecycle.pressure.counters]
"inferground:requests_total" = {need}
"inferground:prompt_tokens_total" = 0

[[lifecycle.pressure.phases]]
requests = 4
prompt_tokens = 100
max_tokens = 8

[[lifecycle.pressure.phases]]
kind = "branch"
families = 2
requests = 4
prompt_tokens = 100
max_tokens = 8

[robust.launches.pressure]
cache_on = false

[robust.launches.other]
cache_on = false
pressure_counters = {{ "inferground:requests_total" = 4 }}
""")
    out = tmp_path / "p"
    _tk(["run", "--model", str(prof), "--hw", "cpu", "--suite", "robust", "--only", "robust.pressure",
         "--launch", "fake", "--quick", "--set", f"robust.launch={launch}", "--out", str(out)], tmp_path)
    c = next(c for c in json.loads((out / "result.json").read_text())["cases"] if c["id"] == "robust.pressure")
    assert c["verdict"] == verdict, c
    assert [r["counters"]["inferground:requests_total"] for r in c["metrics"]["phases"]] == [4.0, 8.0]
    if verdict == "FAIL":
        assert "path not reached: inferground:requests_total +12 of 10000" in c["reason"], c


def test_pressure_branch_prompts():
    """Each prompt of a branch batch follows its conversation past the first turn and leaves it before the end."""
    (first, whole), batch = rb.pressure_prompts(
        {"kind": "branch", "families": 4, "requests": 10, "prompt_tokens": 2000}, 1)
    assert len(first) == len(whole) == 4 and len(set(batch)) == 10
    for i, p in enumerate(batch):
        assert whole[i % 4].startswith(first[i % 4]) and p.startswith(first[i % 4])
        assert not p.startswith(whole[i % 4])


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_round_summary_partial(tmp_path, verdict):
    d = tmp_path / "round" / "smoke"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"suite": "smoke", "verdict": verdict, "counts": {}, "env": {}}))
    for flag, want, rc in (([], "ERROR", 1), (["--partial"], "PARTIAL", 3)):
        p = subprocess.run([sys.executable, "-m", "testkit", "round-summary", str(tmp_path / "round"), *flag],
                           cwd=ROOT, capture_output=True, text=True)
        doc = json.loads((tmp_path / "round" / "round.json").read_text())
        assert p.returncode == rc and doc["verdict"] == want, p.stdout + p.stderr
        assert "robust" in doc["missing_suites"]
    assert doc["ran_verdict"] == verdict and doc["release_evidence"] is False
    assert f"what ran: {verdict}; not run: " in p.stdout


def test_soak_skips_off_the_agent_launch(tmp_path):
    """In a run of the whole suite (the release default launch) the soak does not start: it runs on the
    agent load's launch, selected with --only robust.soak."""
    prof = tmp_path / "fake-agent.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text().replace(
        "[perf]\n", "[perf]\nagent_points = { c256 = { concurrency = 4 } }\n", 1))
    out = tmp_path / "s"
    _tk(["run", "--model", str(prof), "--hw", "cpu", "--suite", "robust", "--only", "robust.soak",
         "--launch", "fake", "--quick", "--set", "robust.launch=default", "--out", str(out)], tmp_path)
    c = next(c for c in json.loads((out / "result.json").read_text())["cases"] if c["id"] == "robust.soak")
    assert c["verdict"] == "SKIP" and "agent load's launch" in c["reason"], c


def _budget_ctx(opts, launch="agent", quick=False, agent_only=False):
    from testkit import profiles

    class C:
        model = _Model({"perf": {"agent_points": {"c256": {"concurrency": 256}, "low": 4}}})
        hw = profiles.load_hw("b200x8")
        options, shared = opts, {"robust_launch": launch, "agent_only": agent_only}

        def has(self, req):
            return bool(self.model.get(req))
    c = C()
    c.quick = quick
    return c


@pytest.mark.parametrize("opts, load_s, warm_s", [
    ({}, 21600, 14400),
    ({"robust.soak_hours": 6, "perf.agent_timeout_extra_s": 16200}, 21600, 16200),
    ({"robust.soak_hours": 12}, 43200, 14400),
    ({"robust.soak_hours": 0.5, "perf.agent_timeout_extra_s": 600}, 1800, 600),
])
def test_soak_budget_follows_the_run(opts, load_s, warm_s):
    """The suite's time budget holds the soak the run asked for: the load harness's own limit always comes
    before it, and a run without the soak keeps the suite's plain budget."""
    from testkit import runner

    runner.load_suites(["robust"])
    ctx = _budget_ctx(opts)
    assert rb.soak_seconds(ctx) == (load_s, load_s + warm_s)
    b = runner.suite_budget("robust", ctx, ["robust.soak"])
    assert b >= rb.soak_seconds(ctx)[1] + 120 + 3600
    assert runner.suite_budget("robust", ctx, ["robust.lifecycle"]) == 3600
    assert runner.suite_budget("robust", _budget_ctx(opts, launch="default")) == 3600


def test_perf_agent_budget_follows_the_run():
    from testkit import runner

    runner.load_suites(["perf"])
    plain = runner.suite_budget("perf", _budget_ctx({}), None)
    one = {"perf.agent_point": "c256", "perf.agent_timeout_extra_s": 16200}
    assert runner.suite_budget("perf", _budget_ctx(one, agent_only=True), ["perf.agent"]) == plain + 900 + 16200
    assert runner.suite_budget("perf", _budget_ctx({}, agent_only=True), ["perf.agent"]) == plain + 2 * (900 + 10800)
