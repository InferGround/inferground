"""The prefix cache is off by default on every model (decided 2026-12-04): a InferGround binary testkit
launches gets the profile's [cache.on] config for every run but a perf-only or stability one
(perf.official and the soak measure the default launch); the cache-on arm of perf.mix and
--set stability.cache=on get it too; perf, or a default stability, with suites that need the cache in
one run is refused (no model is started)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit import profiles  # noqa: E402


def _launch(tmp_path, monkeypatch, model, *extra):
    from testkit import cli

    seen = {}

    def fake_build(args, served, out, serve_config=None):
        seen["cfg"] = serve_config
        raise SystemExit(0)

    monkeypatch.setattr("testkit.launch.build_launcher", fake_build)
    with pytest.raises(SystemExit) as ex:
        cli.main(["run", "--model", model, "--hw", "cpu", "--out", str(tmp_path / "o"), *extra])
    return seen.get("cfg"), ex.value.code


def test_cache_on_follows_the_suites(tmp_path, monkeypatch):
    b = ["--launch", "/x/inferground", "--model-path", "/w"]
    for model, key, on in (("glm53", "prefix_cache", True), ("hy4", "prefix_cache", True),
                           ("dsv4pro", "prefix_cache", True), ("dsv41f", "prefix_cache_mb", 1024)):
        for suite in ("cache", "correctness", "api", "smoke,api"):
            cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", suite, *b)
            assert code == 0 and cfg["scheduler"][key] == on, (model, suite, cfg)
        cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", "perf", "--only", "perf.official", *b)
        assert code == 0 and (cfg or {}).get("scheduler", {}).get(key) in (None, False, 0), (model, cfg)
        cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", "perf", "--only", "perf.mix", *b)
        assert code == 0 and cfg["scheduler"][key] in (False, 0), (model, cfg)
        cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", "perf", "--only", "perf.mix",
                            "--set", "perf.mix_prefix_cache=on", *b)
        assert code == 0 and cfg["scheduler"][key] == on, (model, cfg)
        cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", "cache,perf", *b)
        assert cfg is None and "run perf on its own" in str(code), (model, code)
        # stability: the default launch (the release configuration), or [cache.on] when asked
        for suite in ("stability", "smoke", "smoke,stability"):
            cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", suite, *b)
            assert code == 0 and (cfg or {}).get("scheduler", {}).get(key) in (None, False, 0), (model, suite, cfg)
        for suite in ("stability", "stability,cache"):
            cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", suite, "--set", "stability.cache=on", *b)
            assert code == 0 and cfg["scheduler"][key] == on, (model, suite, cfg)
        cfg, code = _launch(tmp_path, monkeypatch, model, "--suite", "stability,cache", *b)
        assert cfg is None and "run stability on its own" in str(code), (model, code)
    cfg, code = _launch(tmp_path, monkeypatch, "glm53", "--suite", "stability", "--set", "stability.cache=x", *b)
    assert cfg is None and "stability.cache" in str(code), code


def test_fake_launch_is_unchanged(tmp_path, monkeypatch):
    cfg, code = _launch(tmp_path, monkeypatch, "glm53", "--suite", "cache", "--launch", "fake")
    assert code == 0 and not (cfg or {}).get("scheduler", {}).get("prefix_cache"), cfg


def test_released_profiles_have_cache_on():
    for model in ("glm53", "hy4", "dsv4pro", "dsv41f"):
        assert profiles.load_model(model).get("cache.on.config"), model
