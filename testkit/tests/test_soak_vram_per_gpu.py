"""stability.soak's per-GPU VRAM bound (stability.vram_gate = "per_gpu_bound"): growth after the
warm-up per GPU against the margin (+ the allocation pool unless the warm-up fill ran), ERROR without
per-GPU samples, margin or a needed pool size, the summed slope reported only; the warm-up fill
(stability.soak_fill) runs before the mixed load; profiles without the keys keep the slope gate."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from testkit.core import CaseRecorder, InfraError
from testkit.profiles import load_model
from testkit.suites import stability as st

ROOT = Path(__file__).resolve().parents[1]


def _rows(per_gpu_at, *, hours=4.0, step_s=60.0, per_gpu=True):
    rows, t = [], 1000.0
    while t <= 1000.0 + hours * 3600.0:
        v = per_gpu_at(t - 1000.0)
        row = {"t": t, "vram_mib": float(sum(v)), "rss_mib": 1.0, "fds": 10}
        if per_gpu:
            row["vram_per_gpu_mib"] = v
        rows.append(row)
        t += step_s
    return rows


def _ctx(model, info=None, log=""):
    ctx = types.SimpleNamespace(model=model)
    ctx.client = types.SimpleNamespace(get=lambda p: types.SimpleNamespace(json=lambda: info or {}))
    ctx.server = types.SimpleNamespace(log_since=lambda off, n: log) if log else None
    ctx.rec = CaseRecorder("stability.soak", model, None)
    return ctx


def _step(after_warmup_mib):
    # warm-up growth (not counted), then a step-like high-water rise and a flat tail
    def f(dt):
        base = 80000.0 + min(dt, 600.0) * 20.0
        return [base + (after_warmup_mib if dt > 7200.0 else 0.0) + i for i in range(8)]
    return f


def test_growth_window_and_tail_median():
    rows = _rows(_step(5000.0))
    rows[-1]["vram_per_gpu_mib"] = [v + 30000.0 for v in rows[-1]["vram_per_gpu_mib"]]   # one transient peak
    g = st.vram_per_gpu_growth(rows, 900.0)
    assert g["gpus"] == 8 and g["warmup_s"] == 900.0 and not g["short_window"]
    assert g["growth_mib"] == [5000.0] * 8, g            # the warm-up's 12000 MiB and the last peak are not growth
    assert g["peak_growth_mib"] == [35000.0] * 8, g
    short = st.vram_per_gpu_growth(_rows(_step(0.0), hours=0.25), 900.0)
    assert short["short_window"] and short["warmup_s"] == 450.0, short
    assert st.vram_per_gpu_growth(_rows(_step(0.0), per_gpu=False), 900.0) is None


def test_dsv41f_bound_pass_fail_error():
    model = load_model("dsv41f")
    assert model.get("stability.vram_gate") == "per_gpu_bound"
    info = {"derived": {"alloc_pool_mb": 40960}}
    if model.get("stability.vram_per_gpu_margin_mib") is None:   # not measured yet: the gate is an ERROR
        with pytest.raises(InfraError, match="margin"):
            st._gate_vram_per_gpu(_ctx(model, info), _rows(_step(0.0)))
    model = copy.deepcopy(model)
    model.data["stability"]["vram_per_gpu_margin_mib"] = 3072
    margin = 3072.0

    ctx = _ctx(model, info)
    st._gate_vram_per_gpu(ctx, _rows(_step(40960.0 + margin)))
    (g,) = ctx.rec.gates
    assert g["pass"] and g["threshold"] == 40960.0 + margin and "get_server_info" in g["source"], g
    assert ctx.rec.metrics["vram_mib_slope_per_h"] > 16.0 and ctx.rec.metrics["vram_mib_slope_gated"] is False

    ctx = _ctx(model, info)
    st._gate_vram_per_gpu(ctx, _rows(_step(40960.0 + margin + 1.0)))
    assert ctx.rec.failed_gates, ctx.rec.gates

    # the pool from the start-up log when server_info has none
    ctx = _ctx(model, {}, log="inferground: dsv41f alloc_pool_mb = 46080 (auto: ...)\n")
    st._gate_vram_per_gpu(ctx, _rows(_step(46080.0)))
    assert ctx.rec.gates[0]["threshold"] == 46080.0 + margin and not ctx.rec.failed_gates

    with pytest.raises(InfraError, match="per-GPU"):
        st._gate_vram_per_gpu(_ctx(model, info), _rows(_step(0.0), per_gpu=False))
    with pytest.raises(InfraError, match="pool"):
        st._gate_vram_per_gpu(_ctx(model, {}), _rows(_step(0.0)))


def test_other_models_keep_the_slope_gate():
    for name in ("fake", "glm53"):
        assert load_model(name).get("stability.vram_gate") is None, name


def test_dsv4pro_bound_is_the_margin_after_a_fill():
    """dsv4pro: per-GPU bound with a fill warm-up, so the bound is the margin
    alone and no pool size is needed (the engine reports none)."""
    m = load_model("dsv4pro")
    assert m.get("stability.vram_gate") == "per_gpu_bound"
    assert m.get("stability.soak_fill") and int(m.get("stability.vram_per_gpu_margin_mib")) > 0


def test_bound_after_the_fill_is_the_margin_alone():
    model = copy.deepcopy(load_model("dsv41f"))
    assert model.get("stability.soak_fill")["requests"] > 0
    model.data["stability"]["vram_per_gpu_margin_mib"] = 3072
    ctx = _ctx(model, {})                               # no pool size: not needed after the fill
    st._gate_vram_per_gpu(ctx, _rows(_step(3072.0)), fill_s=300.0)
    (g,) = ctx.rec.gates
    assert g["pass"] and g["threshold"] == 3072.0 and "filled" in g["source"], g
    assert ctx.rec.metrics["vram_per_gpu"]["warmup_s"] == 900.0
    ctx = _ctx(model, {})
    st._gate_vram_per_gpu(ctx, _rows(_step(3073.0)), fill_s=1200.0)   # a long fill moves the base past it
    assert ctx.rec.failed_gates and ctx.rec.metrics["vram_per_gpu"]["warmup_s"] == 1260.0, ctx.rec.metrics


def test_soak_fill_runs_on_the_fake(tmp_path):
    prof = tmp_path / "fake-fill.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text()
                    + '\nsoak_fill = { chars = [2000, 4000], requests = 64, concurrency = 16 }\n')
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--launch", "fake",
                    "--quick", "--suite", "stability", "--only", "stability.soak", "--out", str(out)],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    c = json.loads((out / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS", c
    fill = c["metrics"]["soak_fill"]
    assert fill["requests"] == 4 and fill["statuses"] == {"200": 4} and fill["concurrency"] == 8, fill


def test_slope_gate_still_reports_per_gpu_growth():
    """A model on the summed-slope gate gets each GPU's growth after the warm-up reported (not gated),
    with the fill's end pushing the warm-up out as for the per-GPU bound."""
    model = load_model("glm53")
    assert model.get("stability.vram_gate") is None
    ctx = _ctx(model)
    st._report_vram_per_gpu(ctx, _rows(_step(5000.0)), fill_s=1200.0)
    m = ctx.rec.metrics
    assert m["vram_per_gpu_gated"] is False and not ctx.rec.gates
    assert m["vram_per_gpu"]["warmup_s"] == 1260.0 and m["vram_per_gpu_growth_max_mib"] == 5000.0
    ctx = _ctx(model)
    st._report_vram_per_gpu(ctx, _rows(_step(0.0), per_gpu=False))
    assert ctx.rec.metrics["vram_per_gpu"] is None and "vram_per_gpu_growth_max_mib" not in ctx.rec.metrics


def _len_ctx(served):
    model = copy.deepcopy(load_model("dsv4pro"))
    ctx = _ctx(model)
    ctx.client = types.SimpleNamespace(
        get=lambda p: types.SimpleNamespace(json=lambda: {"data": [{"max_model_len": served}]} if served else {}),
        tokenize=lambda text: list(range(len(text) // 3)))          # 3 characters per token
    return ctx


def _item(chars, max_tokens=1):
    return {"body": {"messages": [{"role": "user", "content": "x" * chars}], "max_tokens": max_tokens}}


def test_soak_prompts_are_checked_against_the_served_context():
    """The longest prompt of each group, by the server's /tokenize plus template room and max_tokens,
    must fit the server's own context; too long is an ERROR before any load (a 9,472-token release
    default given 60,000-character fill prompts)."""
    ctx = _len_ctx(9472)
    out = st._check_soak_lengths(ctx, {"soak_fill": [_item(25000), _item(6000)], "long": [_item(24000, 64)]})
    assert out["max_model_len"] == 9472 and out["source"] == "server"
    assert out["soak_fill"]["worst_tokens"] == 25000 // 3 + st.PROMPT_OVERHEAD_TOKENS + 1
    ctx = _len_ctx(9472)
    with pytest.raises(InfraError, match="soak_fill: .* > max_model_len 9472"):
        st._check_soak_lengths(ctx, {"soak_fill": [_item(60000)], "long": []})
    ctx = _len_ctx(None)                                            # no report: the profile's limit
    assert st._check_soak_lengths(ctx, {"soak_fill": [_item(60000)]})["source"] == "profile"



def test_vram_scope(monkeypatch):
    """Which GPUs' VRAM is the engine's: none when no GPU is in use, a subset
    only when the mapping to nvidia-smi indices is certain, the whole machine (with the reason) otherwise."""
    auto = types.SimpleNamespace(guard=types.SimpleNamespace(gpu_mode="auto"))
    monkeypatch.setattr(st, "_gpu_ids", lambda: [(0, "GPU-a"), (1, "GPU-b"), (2, "GPU-c"), (3, "GPU-d")])
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert st.vram_scope(types.SimpleNamespace(guard=types.SimpleNamespace(gpu_mode="none")))["mode"] == "not_applicable"
    assert st.vram_scope(types.SimpleNamespace(guard=None))["mode"] == "not_applicable"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert st.vram_scope(auto)["mode"] == "all"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert st.vram_scope(auto)["mode"] == "not_applicable"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-c,GPU-b")
    assert st.vram_scope(auto) == {"mode": "subset", "indices": [1, 2], "reason": "CUDA_VISIBLE_DEVICES UUIDs GPU-c,GPU-b"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-c,GPU-x")
    assert st.vram_scope(auto)["mode"] == "all"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    s = st.vram_scope(auto)
    assert s["mode"] == "all" and "PCI_BUS_ID" in s["reason"], s          # CUDA's order: not mappable
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert st.vram_scope(auto)["indices"] == [2, 3]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,9")
    assert st.vram_scope(auto)["mode"] == "all"


def test_monitor_takes_the_scoped_gpus():
    guard = types.SimpleNamespace(gpu_mode="auto", samples=[{"vram_per_gpu": [10, 20, 30, 40]}])
    ctx = types.SimpleNamespace(guard=guard, server=None, new_client=lambda timeout: (_ for _ in ()).throw(OSError()))
    row = st.Monitor(ctx, 1, {"mode": "subset", "indices": [1, 3]}).sample()
    assert row["vram_per_gpu_mib"] == [20.0, 40.0] and row["vram_mib"] == 60.0
    row = st.Monitor(ctx, 1, {"mode": "not_applicable"}).sample()
    assert row["vram_mib"] is None and "vram_per_gpu_mib" not in row
    assert st.Monitor(ctx, 1).sample()["vram_mib"] == 100.0        # default: the whole machine


def test_gpu_less_soak_does_not_judge_vram(tmp_path):
    """A per-GPU-bound profile on a GPU-less target (the fake server): the VRAM gate is not applicable,
    not an ERROR for missing samples, and the machine's VRAM is not read as the engine's."""
    prof = tmp_path / "fake-pergpu.toml"
    prof.write_text((ROOT / "profiles" / "models" / "fake.toml").read_text()
                    + '\nvram_gate = "per_gpu_bound"\nvram_per_gpu_margin_mib = 1024\n'
                    + 'soak_fill = { chars = [2000], requests = 8, concurrency = 4 }\n')
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "testkit", "run", "--model", str(prof), "--hw", "cpu", "--launch", "fake",
                    "--quick", "--suite", "stability", "--only", "stability.soak", "--out", str(out)],
                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    c = json.loads((out / "result.json").read_text())["cases"][0]
    assert c["verdict"] == "PASS", c
    assert c["metrics"]["vram_gate"] == "not_applicable" and c["metrics"]["vram_scope"]["mode"] == "not_applicable", c
    assert not any("vram" in g["key"] for g in c["gates"]), c["gates"]
