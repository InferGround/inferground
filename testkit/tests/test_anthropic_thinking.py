"""api.anthropic_thinking: the Anthropic cases send thinking {type: ...} when a profile sets it (a model
that thinks by default turns it off for these protocol checks); unset sends no field; another value is
an ERROR."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.core import InfraError  # noqa: E402
from testkit.suites.api import _anth_thinking  # noqa: E402


class _Model(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _Ctx:
    def __init__(self, **kv):
        self.model = _Model(kv)


def test_field_follows_the_profile():
    assert _anth_thinking(_Ctx()) == {}
    assert _anth_thinking(_Ctx(**{"api.anthropic_thinking": "disabled"})) == {"thinking": {"type": "disabled"}}
    assert _anth_thinking(_Ctx(**{"api.anthropic_thinking": "enabled"})) == {"thinking": {"type": "enabled"}}
    try:
        _anth_thinking(_Ctx(**{"api.anthropic_thinking": "adaptive"}))
    except InfraError:
        pass
    else:
        raise AssertionError("adaptive accepted")


def test_anthropic_cases_pass_with_thinking_disabled(tmp_path):
    prof = tmp_path / "fake-anth.toml"
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    text = text.replace("\n[api]\n", '\n[api]\nanthropic_thinking = "disabled"\n', 1) if "\n[api]\n" in text \
        else text + '\n[api]\nanthropic_thinking = "disabled"\n'
    prof.write_text(text)
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--launch", "fake",
                        "--quick", "--suite", "api", "--only", "api.anthropic", "--out", str(tmp_path / "out")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    cases = json.loads((tmp_path / "out" / "result.json").read_text())["cases"]
    assert {c["id"] for c in cases} == {"api.anthropic.messages", "api.anthropic.stream", "api.anthropic.sdk"}, p.stderr[-400:]
    assert all(c["verdict"] == "PASS" for c in cases), [(c["id"], c["verdict"], c.get("reason")) for c in cases]
