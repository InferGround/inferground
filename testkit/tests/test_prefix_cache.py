"""perf.mix runs with the prefix cache off on both sides (decided 2026-11-24): the state is established
before measuring (print-config of a launched InferGround binary, server info, launch flags, or evidence
given by hand), a state that is on or unknown is an ERROR, and a reference recorded without the
prefix_cache field matches nothing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.core import InfraError  # noqa: E402
from testkit.suites.perf_mix import _references, prefix_cache_state  # noqa: E402


class _Resp:
    def __init__(self, d):
        self._d = d

    def json(self):
        return self._d


def _ctx(info=None, argv=(), model=None, options=None):
    def get(path):
        if info is None:
            raise OSError("no route")
        return _Resp(info)

    server = SimpleNamespace(argv=lambda: list(argv)) if argv else None
    prof = model or {}
    return SimpleNamespace(server=server, client=SimpleNamespace(get=get), options=options or {},
                           model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))


def test_server_info_and_flags():
    assert prefix_cache_state(_ctx({"disable_radix_cache": True}))[0] == "off"       # SGLang
    assert prefix_cache_state(_ctx({"disable_radix_cache": False}))[0] == "on"
    assert prefix_cache_state(_ctx({"prefix_cache": False}))[0] == "off"             # fake, DeepInfer front
    assert prefix_cache_state(_ctx({"prefix_cache": True}))[0] == "on"
    assert prefix_cache_state(_ctx(None, argv=("vllm", "serve-x", "--no-enable-prefix-caching")))[0] == "off"
    assert prefix_cache_state(_ctx(None, argv=("vllm", "x", "--enable-prefix-caching")))[0] == "on"
    st, ev = prefix_cache_state(_ctx(None, options={"perf.mix_prefix_cache_evidence": "no cache in source"}))
    assert st == "off" and ev.startswith("verified by hand")
    with pytest.raises(InfraError, match="cannot establish"):
        prefix_cache_state(_ctx(None))


def test_inferground_print_config(tmp_path):
    """A launched engine binary is judged by its own --print-config, per the profile's check table. It is
    recognised by `info --json` naming a model, not by its file name."""
    for value, want in ((False, "off"), (True, "on")):
        b = tmp_path / f"v{int(value)}" / "any-engine-name"
        b.parent.mkdir()
        cfg = json.dumps({"scheduler": {"prefix_cache": value}})
        b.write_text(f"#!/bin/sh\nif [ \"$1\" = info ]; then echo '{{\"model\": \"glm53\"}}'; else echo '{cfg}'; fi\n")
        b.chmod(0o755)
        prof = {"perf.mix_cache_off.check": {"scheduler.prefix_cache": False}}
        st, ev = prefix_cache_state(_ctx({"prefix_cache": False}, argv=(str(b), "serve", "--port", "1"), model=prof))
        assert st == want and "print-config" in ev, (value, st, ev)   # print-config wins over server info
    with pytest.raises(InfraError, match="check table"):
        prefix_cache_state(_ctx(None, argv=(str(b), "serve"), model={}))


def test_reference_without_field_does_not_match():
    want = {"method": "m", "concurrency": 8, "window_s": 8.0, "batch_count": 8, "prefix_cache": "off"}
    old = {"mean": 1.0, "method": "m", "concurrency": 8, "window_s": 8.0, "batch_count": 8}

    class B:
        def __init__(self, extra):
            self.extra = extra

        def find(self, case, metric, engine=None):
            return dict(old, **self.extra) if engine == "sglang" else None

    refs, why = _references(SimpleNamespace(baselines=B({})), "greedy", want)
    assert refs == [] and "prefix_cache" in why, why
    refs, why = _references(SimpleNamespace(baselines=B({"prefix_cache": "off"})), "greedy", want)
    assert [eng for eng, _ in refs] == ["sglang"] and why is None, (refs, why)


def test_cli_injects_cache_off(tmp_path, monkeypatch):
    """perf.mix selected in a perf-only run: a InferGround launch gets the profile's config, the fake
    --no-prefix-cache; with other suites in the run nothing is injected at launch."""
    from testkit import cli

    seen = {}

    def fake_build(args, served, out, serve_config=None):
        seen["cfg"], seen["fake_args"] = serve_config, getattr(args, "fake_args", None)
        raise SystemExit(0)

    monkeypatch.setattr("testkit.launch.build_launcher", fake_build)
    base = ["run", "--model", "glm53", "--hw", "cpu", "--suite", "perf", "--out", str(tmp_path / "o")]
    for extra, want in ((["--only", "perf.mix", "--launch", "/x/inferground", "--model-path", "/w"], "config"),
                        (["--only", "perf.official", "--launch", "/x/inferground", "--model-path", "/w"], None),
                        (["--only", "perf.mix", "--launch", "fake"], "fake"),
                        # a perf-only fake run queues the profile's concurrency (C256), cache kept for perf.official
                        (["--only", "perf.official", "--launch", "fake"], "fake-official"),
                        # perf sharing the run with other suites: nothing at launch, perf.mix restarts
                        (["--only", "perf.mix", "--launch", "fake", "--suite", "cache,perf"], "none")):
        seen.clear()
        with pytest.raises(SystemExit):
            cli.main(base + extra)
        if want == "none":
            assert not seen["fake_args"], seen
        elif want == "config":
            assert seen["cfg"]["scheduler"]["prefix_cache"] is False, seen
        elif want == "fake":
            assert seen["fake_args"] == ["--max-queued", "256", "--no-prefix-cache"], seen
        elif want == "fake-official":
            assert seen["fake_args"] == ["--max-queued", "256"], seen
        else:
            assert (seen["cfg"] or {}).get("scheduler", {}).get("prefix_cache") is not False, seen


def test_mock_build_has_no_prefix_cache(tmp_path):
    """A mock build (`info --json` model "mock") gets no cache switches at launch and counts as off."""
    b = tmp_path / "engine"
    b.write_text('#!/bin/sh\nif [ "$1" = info ]; then echo \'{"model": "mock"}\'; else echo \'{}\'; fi\n')
    b.chmod(0o755)
    prof = {"perf.mix_cache_off.check": {"scheduler.prefix_cache": False}}
    st, ev = prefix_cache_state(_ctx(None, argv=(str(b), "serve", "--port", "1"), model=prof))
    assert st == "off" and "mock" in ev, (st, ev)


def test_tier_hit_metrics():
    """cache_equiv tier attribution: cached_tokens_total{source=...}, or the profile's own counter per tier."""
    from testkit.suites.correctness import _metrics_snapshot

    text = ("# HELP x\n"
            'inferground_cached_tokens_total{source="device"} 5\n'
            'inferground_cached_tokens_total{source="storage"} 7\n'
            'dsv4pro_prefix_disk_prefetched_tokens_total{rank="0"} 100\n'
            'dsv4pro_prefix_disk_prefetched_tokens_total{rank="1"} 28\n'
            "dsv4pro_prefix_disk_prefetched_tokens_total_other 999\n"
            'inferground:glm53_prefix_host_hit_tokens_total{rank="0"} 3\n'
            'glm53_prefix_host_hit_tokens_total{rank="1"} 4\n')

    def ctx(prof):
        return SimpleNamespace(client=SimpleNamespace(get=lambda p: SimpleNamespace(text=text)),
                               model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))

    assert _metrics_snapshot(ctx({})) == {"device": 5.0, "storage": 7.0}
    own = {"cache.tier_hit_metrics": {"storage": "dsv4pro_prefix_disk_prefetched_tokens_total"}}
    assert _metrics_snapshot(ctx(own)) == {"device": 5.0, "storage": 128.0}
    glm = {"cache.tier_hit_metrics": {"host": "glm53_prefix_host_hit_tokens_total"}}
    assert _metrics_snapshot(ctx(glm)) == {"device": 5.0, "host": 7.0, "storage": 7.0}


def test_device_tier_derived():
    """An engine with no device-tier counter but its own host counter: cache_equiv.device derives the
    device tier's hits from the front end's prompt_tokens_cached_total less the host and storage tiers'."""
    from testkit.suites.correctness import _metrics_snapshot, _tier_delta

    def ctx(text, prof):
        return SimpleNamespace(client=SimpleNamespace(get=lambda p: SimpleNamespace(text=text)),
                               model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))

    pro = {"cache.tier_hit_metrics": {"host": "dsv4pro_prefix_host_hit_tokens_total",
                                      "storage": "dsv4pro_prefix_disk_prefetched_tokens_total"}}

    def text(total, host, disk):
        return (f'inferground:prompt_tokens_cached_total{{model_name="m"}} {total}\n'
                f'dsv4pro_prefix_host_hit_tokens_total{{rank="0"}} {host}\n'
                f'inferground:dsv4pro_prefix_disk_prefetched_tokens_total{{rank="1"}} {disk}\n')

    before = _metrics_snapshot(ctx(text(100, 10, 0), pro))
    assert before == {"total": 100.0, "host": 10.0, "storage": 0.0}
    after = _metrics_snapshot(ctx(text(1100, 10, 0), pro))
    assert _tier_delta(before, after) == ({"device": 1000.0, "host": 0.0, "storage": 0.0}, True)
    # host hits are not device hits
    assert _tier_delta(before, {"total": 1100.0, "host": 610.0, "storage": 0.0})[0]["device"] == 400.0
    # a disk read counted by both: never below 0
    assert _tier_delta(before, {"total": 600.0, "host": 510.0, "storage": 500.0})[0]["device"] == 0.0
    # an engine's own device counter is used as is
    own = {"device": 5.0, "host": 0.0, "total": 9.0}
    assert _tier_delta(own, {"device": 50.0, "host": 0.0, "total": 900.0}) == ({"device": 45.0, "host": 0.0, "storage": 0}, False)
    # no host counter: nothing derived (host hits would count as device hits)
    assert _tier_delta({"total": 1.0, "storage": 0.0}, {"total": 9.0, "storage": 0.0})[1] is False
    # the total alone is no tier attribution
    assert _tier_delta({"total": 1.0}, {"total": 9.0}) == (None, False)
    assert _tier_delta({}, {}) == (None, False)


def test_a_binary_without_info_is_not_the_engine(tmp_path):
    """A command whose `info --json` names no model (another engine's launcher, a script) is not treated
    as the engine binary, whatever its file name."""
    from testkit.suites.perf_mix import engine_binary_launch

    b = tmp_path / "inferground"
    b.write_text("#!/bin/sh\necho '{}'\n")
    b.chmod(0o755)
    assert not engine_binary_launch([str(b), "serve"])
    assert not engine_binary_launch(["/nonexistent/x", "serve"])


def _router_ctx(worker_infos):
    """sglang-router in front: its own info at /get_server_info, the workers at /workers."""
    routes = {"/get_server_info": {"router_manager": True, "routers_count": 1, "workers_count": len(worker_infos)},
              "/workers": {"workers": [{"url": f"http://w{i}"} for i in range(len(worker_infos))]}}
    for i, wi in enumerate(worker_infos):
        if wi is not None:
            routes[f"http://w{i}/server_info"] = wi

    def get(path):
        if path not in routes:
            raise OSError("no route")
        return _Resp(routes[path])

    return SimpleNamespace(server=None, client=SimpleNamespace(get=get), options={},
                           model=SimpleNamespace(get=lambda k, d=None: d))


def test_router_dp_aware_ranks():
    """--dp-aware: every DP rank is listed as URL@RANK; each worker URL is read once."""
    ctx = _router_ctx([{"disable_radix_cache": False}] * 2)
    get = ctx.client.get

    def ranks(path):
        if path == "/workers":
            return _Resp({"workers": [{"url": f"http://w{i}@{r}"} for i in range(2) for r in range(4)]})
        return get(path)
    ctx.client.get = ranks
    st, ev = prefix_cache_state(ctx)
    assert st == "on" and "router workers (2)" in ev


def test_router_reads_every_worker():
    st, ev = prefix_cache_state(_router_ctx([{"disable_radix_cache": False}] * 2))
    assert st == "on" and "router workers (2)" in ev
    assert prefix_cache_state(_router_ctx([{"disable_radix_cache": True}] * 2))[0] == "off"
    for bad in ([{"disable_radix_cache": False}, {"disable_radix_cache": True}],   # disagree
                [{"disable_radix_cache": False}, None],                            # one silent
                [{"disable_radix_cache": False}, {"tp_size": 4}]):                 # one without it
        with pytest.raises(InfraError):
            prefix_cache_state(_router_ctx(bad))
