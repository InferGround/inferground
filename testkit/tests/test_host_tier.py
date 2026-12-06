"""The host-memory KV tier is off by default on every model: the cases that use it relaunch a server
testkit launched with it on (host_tier_args / host_tier_restart) and restore the launch after; the
CPU fake keeps no host tier unless --kv-host-cache-size turns it on (CPU fake; no model is named)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.suites.common import _host_size_on, host_tier_args, host_tier_bytes, host_tier_restart  # noqa: E402


class _Get(dict):
    def get(self, k, default=None):
        return super().get(k, default)


class _Srv:
    def __init__(self, argv):
        self.argv_template, self.extra_args, self.drop_args, self.log_dir = list(argv), [], [], "/nonexistent"

    def argv(self):
        return self.argv_template + self.extra_args


class _Rec:
    def __init__(self):
        self.metrics = {}

    def metric(self, k, v):
        self.metrics[k] = v


class _Ctx:
    def __init__(self, argv, model=None, server=True):
        self.server = _Srv(argv) if server else None
        self.model, self.hw, self.rec = _Get(model or {}), _Get({"hw.kv_host_cache": "64M"}), _Rec()
        self.restarts = []

    def restart(self, extra=None, drop=None):
        self.restarts.append((list(extra or []), list(drop or [])))
        self.server.extra_args, self.server.drop_args = list(extra or []), list(drop or [])


def test_size_values():
    assert _host_size_on("64G") and _host_size_on("auto") and _host_size_on("AUTO") and _host_size_on("0.5G")
    assert not _host_size_on(None) and not _host_size_on("0") and not _host_size_on("0G") and not _host_size_on("bad")


def test_args_follow_the_launch():
    # not on at launch: the hw profile's size, any earlier value of the flag dropped
    assert host_tier_args(_Ctx(["bin", "serve"])) == (["--kv-host-cache-size", "64M"], ["--kv-host-cache-size"])
    assert host_tier_args(_Ctx(["bin", "serve", "--kv-host-cache-size", "0"]))[0] == ["--kv-host-cache-size", "64M"]
    # already on: nothing to change; the last value wins
    assert host_tier_args(_Ctx(["bin", "serve", "--kv-host-cache-size", "8G"])) is None
    assert host_tier_args(_Ctx(["bin", "serve", "--kv-host-cache-size=auto"])) is None
    assert host_tier_args(_Ctx(["bin", "serve", "--kv-host-cache-size", "8G", "--kv-host-cache-size", "0"])) is not None
    # the profile's own arguments; an external server is never touched
    ctx = _Ctx(["bin", "serve"], {"cache.host_args": ["--kv-host-cache-size", "auto"]})
    assert host_tier_args(ctx)[0] == ["--kv-host-cache-size", "auto"]
    assert host_tier_args(_Ctx([], server=False)) is None


def test_restart_and_restore():
    ctx = _Ctx(["bin", "serve", "--kv-host-cache-size", "0"])
    ctx.server.extra_args = ["--x"]
    restore = host_tier_restart(ctx, ["--kv-disk-cache-dir", "d"])
    assert restore == (["--x"], [])
    assert ctx.restarts == [(["--x", "--kv-host-cache-size", "64M", "--kv-disk-cache-dir", "d"], ["--kv-host-cache-size"])]
    assert ctx.rec.metrics["host_tier"] == "--kv-host-cache-size 64M"
    assert host_tier_bytes(ctx) == 64 << 20
    on = _Ctx(["bin", "serve", "--kv-host-cache-size", "2G"])
    assert host_tier_restart(on) is None and on.restarts == [] and on.rec.metrics["host_tier"] == "as launched"
    assert host_tier_bytes(on) == 2 << 30
    ext = _Ctx([], server=False)
    assert host_tier_restart(ext) is None and ext.rec.metrics["host_tier"].startswith("as served")
    assert host_tier_bytes(ext) == 64 << 20


def _run(tmp_path, out, *extra):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--launch", "fake",
                        "--quick", *extra, "--out", str(tmp_path / out)], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=600)
    return {c["id"]: c for c in json.loads((tmp_path / out / "result.json").read_text())["cases"]}, p


def test_host_case_turns_the_tier_on(tmp_path):
    """The fake starts without a host tier (as every model now does); cache_equiv.host relaunches it
    with the tier on, so the hits after a device flush come from the host tier."""
    cases, p = _run(tmp_path, "host", "--suite", "correctness", "--only", "correctness.cache_equiv.host")
    c = cases["correctness.cache_equiv.host"]
    assert c["verdict"] == "PASS", (c, p.stderr[-800:])
    assert c["metrics"]["host_tier"] == "--kv-host-cache-size 64M", c["metrics"]
    assert c["metrics"]["hit_cached_tokens_mean"] > 0


def test_eviction_pressure_turns_the_tier_on(tmp_path):
    cases, p = _run(tmp_path, "evict", "--suite", "cache", "--only", "cache.eviction_pressure")
    c = cases["cache.eviction_pressure"]
    assert c["verdict"] == "PASS", (c, p.stderr[-800:])
    assert c["metrics"]["host_tier"] == "--kv-host-cache-size 64M", c["metrics"]


def test_config_file_size_counts(tmp_path):
    """A --config file's kv-host-cache-size turns the tier on as the command line does (no relaunch at
    512G over it); the command line wins over the file, as in serve."""
    on = tmp_path / "on.toml"
    on.write_text('kv-host-cache-size = "auto"\n[scheduler]\nprefix_cache = true\n')
    sized = tmp_path / "sized.toml"
    sized.write_text('kv-host-cache-size = "2G"\n')
    off = tmp_path / "off.toml"
    off.write_text("kv-host-cache-size = 0\n")
    assert host_tier_args(_Ctx(["bin", "serve", "--config", str(on)])) is None
    assert host_tier_args(_Ctx(["bin", "serve", f"--config={sized}"])) is None
    assert host_tier_bytes(_Ctx(["bin", "serve", "--config", str(sized)])) == 2 << 30
    assert host_tier_args(_Ctx(["bin", "serve", "--config", str(off)]))[0] == ["--kv-host-cache-size", "64M"]
    # the command line wins: 0 there turns the tier off whatever the file says
    assert host_tier_args(_Ctx(["bin", "serve", "--config", str(on), "--kv-host-cache-size", "0"])) is not None
    ctx = _Ctx(["bin", "serve", "--config", str(on)])
    assert host_tier_restart(ctx) is None and ctx.restarts == [] and ctx.rec.metrics["host_tier"] == "as launched"
    # an unreadable file is no host size
    assert host_tier_args(_Ctx(["bin", "serve", "--config", str(tmp_path / "missing.toml")])) is not None
