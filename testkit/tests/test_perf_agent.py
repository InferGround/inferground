"""perf.agent: batch series from the AgentX harness export, the gate's comparisons, known gaps and the
acceptance-length reading (no harness, no server)."""

from __future__ import annotations

import json

import pytest

from testkit.core import InfraError
from testkit.suites import perf_agent as pa


def _rec(i, start_s, dur_s, isl=100_000, osl=400, ttft_ms=200.0, itl_ms=10.0, cached=90_000, phase="profiling",
         error=None, lag_s=0.01):
    ns = 1_000_000_000
    r = {"metadata": {"benchmark_phase": phase, "credit_issued_ns": int((start_s - lag_s) * ns),
                      "request_start_ns": int(start_s * ns), "request_end_ns": int((start_s + dur_s) * ns),
                      "was_cancelled": False, "turn_index": i},
         "metrics": {"input_sequence_length": {"value": isl}, "output_sequence_length": {"value": osl},
                     "time_to_first_token": {"value": ttft_ms}, "inter_token_latency": {"value": itl_ms},
                     "usage_prompt_tokens": {"value": isl}, "usage_prompt_cache_read_tokens": {"value": cached}}}
    if error:
        r["error"] = error
    return r


def _records(n=240, span=120.0, **kw):
    return [_rec(i, i * span / n, 1.0, **kw) for i in range(n)]


def test_read_records_drops_warmup(tmp_path):
    p = tmp_path / "profile_export.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [_rec(0, 0, 1, phase="warmup"), _rec(1, 1, 1)]) + "\n")
    assert [r["metadata"]["turn_index"] for r in pa.read_records(p)] == [1]


def test_summarise_totals_batches_and_accounting():
    recs = _records() + [_rec(999, 50, 1, error={"code": 500})]
    s = pa.summarise(recs, 12)
    assert s["requests"] == 241 and s["ok"] == 240 and s["failed"] == 1
    assert s["failed_share"] == round(1 / 241, 4)
    # (100,000 in + 400 out) x 240 requests over the span (first start to last end)
    assert s["total_tok_per_s"] == pytest.approx(240 * 100_400 / s["span_s"], rel=1e-3)
    assert s["output_tok_per_s"] == pytest.approx(240 * 400 / s["span_s"], rel=1e-3)
    assert s["ttft_p50_s"] == 0.2 and s["intvty_p50"] == 100.0
    assert s["cache_hit_usage"] == 0.9
    assert s["client_lag_s"]["p99"] == pytest.approx(0.01, abs=1e-6)
    assert all(len(v) == 12 for v in s["batches"].values())
    assert sum(s["batches"]["output_tok_per_s"]) * (s["span_s"] / 12) == pytest.approx(240 * 400, rel=1e-3)


def test_compare_directions():
    ours = pa.summarise(_records(ttft_ms=400.0, itl_ms=20.0, osl=200), 12)["batches"]
    ref = pa.summarise(_records(), 12)["batches"]
    t = pa.compare(ours, ref)
    # ours: half the output, twice the TTFT and ITL -> significantly behind on those
    assert t["output_tok_per_s"]["p"] < 1e-6
    assert t["ttft_p50_s"]["p"] < 1e-6 and t["intvty_p50"]["p"] < 1e-6
    back = pa.compare(ref, ours)
    assert all(back[m]["p"] > 0.5 for m in ("output_tok_per_s", "ttft_p50_s", "intvty_p50"))


def test_known_gaps_keys():
    class Ctx:
        options = {"perf.agent_known_gaps": "all@sglang,throughput.ttft_p90_s@vllm"}
        model = {}
    known = pa.known_gaps(Ctx, ["interactive", "throughput"])
    assert pa.known_key("interactive.total_tok_per_s@sglang", known) == "all@sglang"
    assert pa.known_key("throughput.ttft_p90_s@vllm", known) == "throughput.ttft_p90_s@vllm"
    assert pa.known_key("throughput.ttft_p50_s@vllm", known) is None
    for bad in ("nowhere@sglang", "throughput.bogus@sglang", "throughput@lmdeploy"):
        Ctx.options = {"perf.agent_known_gaps": bad}
        with pytest.raises(InfraError):
            pa.known_gaps(Ctx, ["interactive", "throughput"])


def test_acceptance_length_readers():
    sg0 = {"sglang:spec_verify_calls": 0, "sglang:generation_tokens": 0, "sglang:num_requests": 0}
    sg1 = {"sglang:spec_verify_calls": 1000, "sglang:generation_tokens": 3600, "sglang:num_requests": 100}
    assert pa.acceptance_length(sg0, sg1)[0] == 3.5        # 1 + (3600 - 100 - 1000) / 1000
    ig1 = {"inferground:spec_verifications": 200, "inferground:spec_accepted_draft_tokens": 500}
    assert pa.acceptance_length({}, ig1)[0] == 3.5
    al, how = pa.acceptance_length({}, {"inferground:prompt_tokens": 5})
    assert al is None and "no speculative" in how


def test_scrape_sums_series():
    class R:
        status_code = 200
        text = "# HELP x\nsglang:num_requests_total{a=\"1\"} 3\nsglang:num_requests_total{a=\"2\"} 4\nfoo 1.5\n"

    class Client:
        def get(self, path):
            return R()

    class Ctx:
        client = Client()
    assert pa.scrape(Ctx) == {"sglang:num_requests": 7.0, "foo": 1.5}


def test_scrape_behind_router_reads_every_worker():
    """sglang-router's /metrics has its own counters only: the workers' /metrics are read (each worker
    once, --dp-aware ranks deduplicated) and summed, so the reference's acceptance length is measured."""
    class R:
        def __init__(self, body=None, text=""):
            self.status_code, self._b, self.text = 200, body, text

        def json(self):
            return self._b

    w = "sglang:spec_verify_calls_total {v}\nsglang:generation_tokens_total {g}\nsglang:num_requests_total {n}\n"
    routes = {"/get_server_info": R({"router_manager": True, "workers_count": 2}),
              "/workers": R({"workers": [{"url": f"http://w{i}@{r}"} for i in range(2) for r in range(4)]}),
              "/metrics": R(text="smg_requests_total 99\n"),
              "http://w0/metrics": R(text=w.format(v=10, g=50, n=5)),
              "http://w1/metrics": R(text=w.format(v=20, g=95, n=5))}
    seen = []

    class Client:
        def get(self, path):
            seen.append(path)
            return routes[path]

    class Ctx:
        client = Client()
    after = pa.scrape(Ctx)
    assert after == {"sglang:spec_verify_calls": 30.0, "sglang:generation_tokens": 145.0, "sglang:num_requests": 10.0}
    assert seen.count("http://w0/metrics") == 1 and "/metrics" not in seen
    al, how = pa.acceptance_length({}, after)
    assert al == round(1 + (145 - 10 - 30) / 30, 3) and how.startswith("sglang")


def test_session_hits_split_by_conversation():
    def rec(cid, start, cached, isl=1000):
        r = _rec(0, start, 1.0, isl=isl, cached=cached)
        r["metadata"]["conversation_id"] = cid
        return r
    # session a: a cold first request then full hits; session b: never hits (spread over ranks)
    recs = [rec("a", 0, 0), rec("a", 1, 900), rec("a", 2, 900), rec("b", 0, 0), rec("b", 1, 0)]
    h = pa.session_hits(recs)
    assert h["all_requests"]["sessions"] == 2 and h["after_first"]["sessions"] == 2
    # two sessions after their first request: b 0.0, a 0.9 (quantiles interpolate linearly)
    assert h["after_first"]["p50"] == pytest.approx(0.45, abs=1e-3)
    assert h["after_first"]["p90"] == pytest.approx(0.81, abs=1e-3)
    assert h["all_requests"]["p90"] == pytest.approx(0.9 * 1800 / 3000, abs=1e-3)
    assert pa.summarise(recs, 2)["cache_hit_by_session"] == h


def test_dp_routing_reads_server_info_and_declared_text():
    class R:
        status_code = 200

        @staticmethod
        def json():
            return {"model": "m", "dp_size": 8, "load_balance_method": "round_robin",
                    "scheduler": {"router_cache_threshold": 1.0, "other": 3}, "derived": {"prefix_cache_mb": 1024}}

    class Ctx:
        options = {"perf.agent_dp_routing": "sglang-router cache_aware"}

        class client:
            @staticmethod
            def get(path):
                assert path == "/get_server_info"
                return R()
    got = pa.dp_routing(Ctx)
    assert got == {"dp_size": 8, "load_balance_method": "round_robin", "scheduler.router_cache_threshold": 1.0,
                   "derived.prefix_cache_mb": 1024, "declared": "sglang-router cache_aware"}


def test_point_specs_forms_and_checks():
    s = pa.point_specs({"a": 8, "b": {"concurrency": 64, "side": "ours", "compare_with": "a", "report_only": "x",
                                      "config": {"scheduler": {"k": 1}}}})
    assert s["a"] == {"concurrency": 8, "side": "both", "compare_with": "a", "report_only": None, "config": None,
                    "reference_host_tier": None}
    assert s["b"]["side"] == "ours" and s["b"]["compare_with"] == "a" and s["b"]["config"]
    assert pa.point_specs("i:8,t:64")["t"]["concurrency"] == 64
    for bad in ({"a": {"side": "ours"}}, {"a": {"concurrency": 1, "side": "x"}},
                {"a": {"concurrency": 1, "compare_with": "nowhere"}}, {"a": {"concurrency": 1, "what": 1}}):
        with pytest.raises(InfraError):
            pa.point_specs(bad)


def test_reference_looked_up_with_its_own_host_tier():
    """A point whose competitor runs its own deployment (e.g. HiCache at C256) is matched against the
    reference recorded with that host tier, not ours; a point without it needs the same budget."""
    class _B:
        def __init__(self, host):
            self.host = host

        def find(self, case, metric, engine=None):
            if engine != "sglang":
                return None
            return {"mean": 1.0, "batches": [1.0], "concurrency": 256, "host_tier_bytes": self.host}

    class _Ctx:
        def __init__(self, host):
            self.baselines = _B(host)

    want = {"concurrency": 256, "host_tier_bytes": "0"}
    refs, why = pa._references(_Ctx("hicache-ratio-2"), "c256", want)
    assert not refs and "host_tier_bytes" in why
    refs, why = pa._references(_Ctx("hicache-ratio-2"), "c256", {**want, "host_tier_bytes": "hicache-ratio-2"})
    assert [e for e, _ in refs] == ["sglang"] and why is None
    s = pa.point_specs({"c256": {"concurrency": 256, "reference_host_tier": "hicache-ratio-2"}})
    assert s["c256"]["reference_host_tier"] == "hicache-ratio-2" and s["c256"]["side"] == "both"


def test_report_only_point_key_wins():
    known = {"t@*": "report-only", "all@sglang": "draft"}
    assert pa.known_key("t.total_tok_per_s@sglang", known) == "t@*"
    assert pa.known_key("i.total_tok_per_s@sglang", known) == "all@sglang"


STEP_LOG = """\
DS41F-KV-ARENA chunks=4648 chunk_mb=2
DS41F-SERVE-STEP rank=0 prefill rows=1 host_us=10 running=3 waiting=2 t_us=5
DS41F-SERVE-STEP rank=0 verify rows=32 host_us=10 running=32 waiting=0 t_us=6 emitted=96 drafted=160 emitted_hist=4,6,7,5,4,6
DS41F-SERVE-STEP rank=1 verify rows=8 host_us=10 running=8 waiting=5 t_us=7 emitted=24 drafted=40 emitted_hist=1,1,2,2,1,1
DS41F-SERVE-STEP rank=1 verify rows=8 host_us=10 running=8 waiting=1 t_us=8
"""


def test_step_log_acceptance_and_queueing():
    a = pa.log_acceptance(STEP_LOG)
    assert a["al"] == round(120 / 40, 3) and a["verify_lines"] == 2 and a["drafted"] == 200
    assert a["draft_accept_rate"] == round((120 - 40) / 200, 4)
    assert a["emitted_hist"] == [5, 7, 9, 7, 5, 7]
    assert pa.log_acceptance("DS41F-SERVE-STEP rank=0 verify rows=8 t_us=1\n") is None   # older binary: not measured
    q = pa.log_queueing(STEP_LOG)
    assert q["lines"] == 4 and q["max"] == 5 and q["max_per_rank"] == {"0": 2, "1": 5} and q["share_waiting"] == 0.75
    assert pa._ARENA.findall(STEP_LOG) == ["KV-ARENA chunks=4648 chunk_mb=2"]


def test_agent_launch_config_dsv41f():
    from testkit.cli import agent_launch_config
    from testkit.profiles import load_model

    m = load_model("dsv41f")
    base = agent_launch_config(m, {})
    assert base == {"scheduler": {"prefix_cache_mb": 16384, "router_cache_threshold": 0.5}}
    assert agent_launch_config(m, {"perf.agent_point": "throughput"}) == base
    ab = agent_launch_config(m, {"perf.agent_point": "throughput_route_default"})
    assert ab == {"scheduler": {"prefix_cache_mb": 16384, "router_cache_threshold": 1.0}}
    assert m.get("perf.agent_launch.env") == {"DS41F_SERVE_STEP_LOG": "1"}


def test_wait_harness_stops_an_aborted_run(tmp_path):
    """A harness that logged an aborted run but stays up is stopped after the grace, code -9."""
    import subprocess
    import sys
    import time

    from testkit.suites.perf_agent import wait_harness

    log = tmp_path / "h.log"
    log.write_text("x WARNING  Run aborted (warmup_failure): A root AgentX warmup request failed\n")
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    t0 = time.monotonic()
    assert wait_harness(p, log, timeout=60, grace=0.5, every=0.2) == -9
    assert time.monotonic() - t0 < 10
    q = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert wait_harness(q, tmp_path / "none.log", timeout=60, every=0.2) == 3
    r = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert wait_harness(r, tmp_path / "none.log", timeout=0.5, every=0.2) is None


def test_failed_traces_lists_every_failure_by_trace():
    from testkit.suites.perf_agent import failed_traces, summarise

    def rec(trace, err=None, cancelled=False, start=1, end=2):
        return {"metadata": {"source_trace_id": trace, "was_cancelled": cancelled, "request_start_ns": start,
                             "request_end_ns": end, "credit_issued_ns": start, "benchmark_phase": "profiling"},
                "metrics": {}, **({"error": err} if err else {})}
    bad = [rec("t2", {"type": "TimeoutError"}), rec("t1", {"code": 400}), rec("t2", {"type": "TimeoutError"}),
           rec("t3", cancelled=True)]
    f = failed_traces(bad)
    assert f["traces"] == 3 and f["kinds"] == {"TimeoutError": 2, "400": 1, "cancelled": 1}
    assert list(f["by_trace"]) == ["t1", "t2", "t3"] and f["by_trace"]["t2"] == {"TimeoutError": 2}
    assert failed_traces(bad, cap=1)["truncated"] is True
    s = summarise([rec("t0", start=0, end=10**9)] + bad, 2)
    assert s["failed"] == 4 and s["failed_traces"]["traces"] == 3


def test_harness_start_race_signature(tmp_path):
    from testkit.suites.perf_agent import harness_start_race

    log = tmp_path / "h.log"
    log.write_text("ERROR Error processing credit: AttributeError(\"'Worker' object has no attribute "
                   "'_conversation_cache'\")\nWARNING  Run aborted (warmup_failure): A root AgentX warmup\n")
    assert harness_start_race(log)
    log.write_text("WARNING  Run aborted (warmup_failure): A root AgentX warmup request failed\n")
    assert not harness_start_race(log)
    assert not harness_start_race(tmp_path / "none.log")


def test_worker_log_acceptance_and_vram_summary():
    from testkit.suites.perf_agent import vram_summary, worker_log_acceptance
    log = ("[x DP2] Decode batch, #running-req: 1, #full token: 3, accept len: 3.00, accept rate: 0.5\n"
           "[x DP3] Decode batch, #running-req: 3, #full token: 9, accept len: 2.00, accept rate: 0.4\n")
    w = worker_log_acceptance(log)
    assert w == {"al_mean": 2.5, "al_by_running": 2.25, "lines": 2}, w
    assert worker_log_acceptance("verify rows=1") is None
    v = vram_summary("2026/12/09 10:00:00.000, 0, 100\n2026/12/09 10:00:00.200, 0, 300\n"
                     "2026/12/09 10:00:00.000, 1, 50\nbad line\n")
    assert v["max_mib"] == 300 and v["per_gpu"]["0"]["max_mib"] == 300 and v["samples"] == 2, v
    assert vram_summary("") is None


def test_per_request_normalised():
    from testkit.suites.perf_agent import per_request

    def rec(cid, s, e, i, o):
        return {"metadata": {"conversation_id": cid, "request_start_ns": int(s * 1e9), "request_end_ns": int(e * 1e9)},
                "metrics": {"input_sequence_length": {"value": i}, "output_sequence_length": {"value": o}}}
    p = per_request([rec("a", 0, 1, 100, 10), rec("a", 3, 4, 200, 20), rec("b", 0, 2, 300, 30)])
    assert p["sessions"] == 2 and p["mean_isl"] == 200.0 and p["mean_osl"] == 20.0, p
    assert p["think_s"] == {"mean": 2.0, "p50": 2.0, "n": 1} and p["session_ids"] == ["a", "b"], p


def test_write_scrapes_keeps_both_sides_and_the_difference(tmp_path):
    f = tmp_path / "agent.c256.metrics.json"
    pa.write_scrapes(f, {"a": 1.0, "b": 5.0}, {"a": 4.0, "c": 2.0})
    d = json.loads(f.read_text())
    assert d == {"before": {"a": 1.0, "b": 5.0}, "after": {"a": 4.0, "c": 2.0}, "delta": {"a": 3.0}}
