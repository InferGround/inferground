"""ITL per streamed event and per decode step: engines that send a speculative step's tokens as one
event or as one event each give different per-event ITLs and the same per-step ITL."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.bench import loadgen  # noqa: E402

STEP = 0.0224          # decode step, s
TOKENS = 4             # tokens accepted per step
STEPS = 50


def _one_event_per_step() -> dict:
    """One event per step carrying all of the step's tokens (the first event is the first token)."""
    return {"ok": True, "n_out": 1 + STEPS * TOKENS, "events": 1 + STEPS, "itl": [STEP] * STEPS}


def _one_event_per_token() -> dict:
    """Each token its own event, a step's events 50 us apart."""
    gaps = []
    for _ in range(STEPS):
        gaps += [STEP - (TOKENS - 1) * 5e-5] + [5e-5] * (TOKENS - 1)
    return {"ok": True, "n_out": 1 + STEPS * TOKENS, "events": 1 + STEPS * TOKENS, "itl": gaps}


def test_multi_token_events_step_itl_is_the_step_time():
    s = loadgen.stream_stats([_one_event_per_step()])
    assert s["itl_step_s"]["p50"] == pytest.approx(STEP) and s["itl_step_s"]["p99"] == pytest.approx(STEP)
    assert s["itl_s"]["p50"] == pytest.approx(STEP)
    assert s["tokens_per_event"] == pytest.approx((1 + STEPS * TOKENS) / (1 + STEPS), abs=1e-3)
    assert "TPOT" in s["itl_note"]


def test_token_events_step_itl_matches_and_event_itl_does_not():
    s = loadgen.stream_stats([_one_event_per_token()])
    assert s["itl_step_s"]["p50"] == pytest.approx(STEP)          # step start to step start
    assert s["itl_s"]["p50"] == pytest.approx(5e-5)                # what an event ITL reports
    assert s["tokens_per_event"] == 1.0 and "itl_note" in s


def test_plain_stream_has_no_note():
    r = {"ok": True, "n_out": 101, "events": 101, "itl": [0.006] * 100}
    s = loadgen.stream_stats([r])
    assert s["itl_s"] == s["itl_step_s"] and s["tokens_per_event"] == 1.0 and "itl_note" not in s


def test_step_gaps_threshold():
    assert loadgen.step_gaps([0.0009, 0.0011, 0.0004, 0.0004, 0.002]) == pytest.approx([0.002, 0.0028])
    assert loadgen.step_gaps([]) == []


def test_records_without_event_counts():
    """Records written before events were counted: ITLs still reported, tokens_per_event None."""
    s = loadgen.stream_stats([{"ok": True, "n_out": 4, "itl": [0.01] * 3}])
    assert s["tokens_per_event"] is None and s["itl_step_s"]["p50"] == pytest.approx(0.01)


def test_latency_level_reports_step_itl(monkeypatch):
    """perf.latency records itl_step_s, tokens_per_event and the note beside itl_s."""
    from types import SimpleNamespace

    from testkit.suites import perf

    metrics = {}

    class Client:
        base_url, api_key, dialect = "http://127.0.0.1:1", None, "sglang"

        def chat_body(self, messages, **kw):
            return {"messages": messages, **kw}

        def post(self, path, body=None):
            return SimpleNamespace(status_code=200, text="")

    def run(spec):
        rec = {**_one_event_per_step(), "ttft": 0.1, "latency": 0.1 + STEP * STEPS, "t0": 0.0}
        return {"records": [rec] * spec.total, "elapsed_s": 1.0, "worker_exitcodes_bad": [], "released": None}

    monkeypatch.setattr(perf.loadgen, "run", run)
    monkeypatch.setattr("time.sleep", lambda s: None)
    ctx = SimpleNamespace(client=Client(), model={}, hw={}, art_dir=Path("/nonexistent"),
                          data=SimpleNamespace(jsonl=lambda name: [{"prompt": "p"}]),
                          rec=SimpleNamespace(metric=lambda k, v: metrics.__setitem__(k, v)),
                          median=lambda *a: None)
    perf._latency(ctx, 2, 4)
    assert metrics["itl_step_s"]["p50"] == pytest.approx(STEP)
    assert metrics["tokens_per_event"] > 1.2 and "itl_note" in metrics
    assert metrics["tpot_s"]["p50"] == pytest.approx(STEP * STEPS / (STEPS * TOKENS))
