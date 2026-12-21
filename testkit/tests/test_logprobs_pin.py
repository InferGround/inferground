"""correctness.cache_logprobs_routed_dp pins correctness.cache_equiv.device_logprobs alone."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.core import InfraError  # noqa: E402
from testkit.suites.correctness import LOGPROBS_PIN_KEY, _dp_pin, _logprobs_pin  # noqa: E402


class _Model(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _Client:
    def __init__(self, dialect):
        self.dialect = dialect


class _Ctx:
    def __init__(self, model=None, options=None, dialect="inferground"):
        self.model = _Model({"features.routed_dp_rank": True, **(model or {})})
        self.options = options or {}
        self.client = _Client(dialect)


def test_the_key_pins_device_logprobs_and_nothing_else():
    ctx = _Ctx({LOGPROBS_PIN_KEY: 8})
    assert _logprobs_pin(ctx) == (8, LOGPROBS_PIN_KEY)
    assert _dp_pin(ctx) == 0          # cache_equiv.device / host / disk / generated / batch_invariance


def test_without_the_key_nothing_changes():
    assert _logprobs_pin(_Ctx()) == (0, "correctness.cache_routed_dp")
    ctx = _Ctx(options={"correctness.cache_routed_dp": 8}, dialect="sglang")   # a reference recording
    assert _logprobs_pin(ctx) == (8, "correctness.cache_routed_dp") and _dp_pin(ctx) == 8
    ctx = _Ctx({"correctness.cache_routed_dp": 2, LOGPROBS_PIN_KEY: 8})
    assert _logprobs_pin(ctx) == (8, LOGPROBS_PIN_KEY) and _dp_pin(ctx) == 2


def test_an_undeclared_front_end_is_refused():
    ctx = _Ctx({LOGPROBS_PIN_KEY: 8})
    ctx.model.pop("features.routed_dp_rank")
    with pytest.raises(InfraError, match="routed_dp_rank"):
        _logprobs_pin(ctx)


def test_one_profile_sets_it_and_the_released_ones_do_not():
    setting = {}
    for f in sorted((ROOT / "profiles" / "models").glob("*.toml")):
        corr = tomllib.loads(f.read_text()).get("correctness", {})
        assert "cache_routed_dp" not in corr, f.name
        if "cache_logprobs_routed_dp" in corr:
            setting[f.stem] = corr["cache_logprobs_routed_dp"]
    assert list(setting.values()) == [8], setting
    assert not set(setting) & {"dsv41f", "dsv4pro", "glm53", "hy4", "fake"}, setting
