"""MMMU prompt building, scoring, subset and the derived-set build, on synthetic rows only (no MMMU
question text or image is kept in the repository)."""

from __future__ import annotations

import base64
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.evals import mmmu as mm  # noqa: E402
from testkit.suites.accuracy import MMMU_COUNT, mmmu_subset  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 8
IMG = {"mime": "image/png", "b64": base64.b64encode(PNG).decode()}


def test_prompt_and_image_placement():
    mc = {"question": "Which part of <image 1> is red?", "options": "['top', 'bottom']",
          "question_type": "multiple-choice", "answer": "A"}
    prompt, choices, index2ans = mm.construct_prompt(mc)
    assert prompt == ("Which part of <image 1> is red?\n(A) top\n(B) bottom\n\n"
                      "Answer with the option's letter from the given choices directly.")
    assert choices == ["A", "B"] and index2ans == {"A": "top", "B": "bottom"}
    parts = mm.message_content(prompt, IMG)
    assert [p["type"] for p in parts] == ["text", "image_url", "text"]
    assert parts[0]["text"] == "Which part of " and parts[2]["text"].startswith(" is red?")
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # the image goes where the first "<...>" was, as SGLang's _get_prefix_suffix; an empty prefix is left out
    op = {"question": "<image 1> How many?", "options": "[]", "question_type": "open", "answer": "3"}
    prompt, choices, _ = mm.construct_prompt(op)
    assert choices is None and prompt.endswith("?\nAnswer the question using a single word or phrase.")
    assert [p["type"] for p in mm.message_content(prompt, IMG)] == ["image_url", "text"]


def test_scoring():
    rng = random.Random(42)
    mc = {"question": "q", "options": "['red', 'blue', 'green']", "question_type": "multiple-choice", "answer": "B"}
    assert mm.score("B", mc, rng) == 1.0
    assert mm.score("The answer is (B).", mc, rng) == 1.0
    assert mm.score("Answer: C", mc, rng) == 0.0
    assert mm.score("it looks blue to me in this picture", mc, rng) == 1.0
    op = {"question": "q", "options": "[]", "question_type": "open", "answer": "1.06"}
    assert mm.score("so the result is 1.06", op, rng) == 1.0
    assert mm.score("so the result is 2.5", op, rng) == 0.0
    # a list-literal gold is parsed (not iterated over as characters)
    lst = {"question": "q", "options": "[]", "question_type": "open", "answer": "['12', '12.0']"}
    assert mm.score("12", lst, rng) == 1.0 and mm.score("1", lst, rng) == 0.0


def test_subset():
    rows = [{"id": i} for i in range(900)]
    sub = mmmu_subset(rows)
    assert len(sub) == MMMU_COUNT and [r["id"] for r in sub] == sorted(r["id"] for r in sub)
    assert sub == mmmu_subset(rows)
    with pytest.raises(Exception):
        mmmu_subset(rows[:899])


def test_derived_build_is_deterministic(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from testkit.data import DataStore, build, sha256_file

    def table(subject, n):
        cols = {"id": [f"validation_{subject}_{i}" for i in range(n, 0, -1)], "question": ["q <image 1>"] * n,
                "options": ["['a', 'b']"] * n, "answer": ["A"] * n, "question_type": ["multiple-choice"] * n}
        cols["image_1"] = [{"bytes": PNG if i % 2 else JPG, "path": None} for i in range(n)]
        cols["image_2"] = [{"bytes": PNG, "path": None} if i == 0 else None for i in range(n)]
        for k in range(3, 8):
            cols[f"image_{k}"] = [None] * n
        return pa.table(cols)

    cache = tmp_path / "cache"
    ids = []
    for subject in ("Zoo", "Art"):   # listed out of order: the build orders subjects by name
        rel = f"raw/mmmu/{subject}/validation-00000-of-00001.parquet"
        (cache / rel).parent.mkdir(parents=True)
        pq.write_table(table(subject, 3), cache / rel)
        ids.append((f"mmmu-val-{subject.lower()}", rel, sha256_file(cache / rel)))
    text = "".join(f'[[dataset]]\nid = "{i}"\nkind = "raw"\nfile = "{f}"\nsha256 = "{s}"\n\n' for i, f, s in ids)
    text += ('[[dataset]]\nid = "mmmu-validation"\nkind = "derived"\nbuild = "mmmu_validation"\nfrom = ['
             + ", ".join(f'"{i}"' for i, _, _ in ids) + ']\nfile = "derived/mmmu-validation.jsonl"\nsha256 = ""\n')
    (tmp_path / "MANIFEST").write_text(text)
    store = DataStore(str(cache), tmp_path / "MANIFEST")
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    build(store, store.entry("mmmu-validation"), a)
    build(store, store.entry("mmmu-validation"), b)
    assert sha256_file(a) == sha256_file(b)
    rows = [json.loads(line) for line in a.read_text().splitlines()]
    # subjects by name, rows in file order
    assert [r["id"] for r in rows] == [f"validation_{s}_{i}" for s in ("Art", "Zoo") for i in (3, 2, 1)]
    assert [r["image_1"]["mime"] for r in rows[:3]] == ["image/jpeg", "image/png", "image/jpeg"]
    assert [r["extra_images"] for r in rows[:3]] == [1, 0, 0]


def test_baseline_import_scores(tmp_path):
    """baseline-import --scores records mean, binomial stderr, n and the per-item artifact."""
    import os
    import subprocess

    from testkit.baselines import Baselines

    prov = {"engine": "refengine", "version": "1", "weights_sha256": "w" * 64, "config": "its own script",
            "hw": "cpu", "date": "2026-11-22", "runs": 1, "job_ids": ["j1"], "harness": "a script, items verified"}
    (tmp_path / "prov.json").write_text(json.dumps(prov))
    (tmp_path / "scores.json").write_text(json.dumps({"a": 1, "b": 0, "c": 1, "d": 1}))
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "bl"), PYTHONPATH=str(ROOT))
    base = [sys.executable, "-m", "testkit", "baseline-import", "--model", "fake", "--hw", "cpu",
            "--case", "accuracy.mmmu", "--metric", "acc", "--provenance", str(tmp_path / "prov.json")]
    p = subprocess.run(base + ["--scores", str(tmp_path / "scores.json")], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    bl = Baselines("fake", "cpu", root=tmp_path / "bl")
    e = bl.find("accuracy.mmmu", "acc")
    assert e["n"] == 4 and e["mean"] == 0.75 and abs(e["stderr"] - (0.75 * 0.25 / 4) ** 0.5) < 1e-12
    assert bl.artifact(e) == {"a": 1.0, "b": 0.0, "c": 1.0, "d": 1.0}
    both = subprocess.run(base + ["--scores", str(tmp_path / "scores.json"), "--readings", "1"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert both.returncode != 0


class _Stop(Exception):
    pass


def _thinking_profile(tmp_path) -> str:
    """A profile of a model that reasons by default (accuracy.thinking on), whose template switch is
    chat_template_kwargs.reasoning_effort with explicit on / off values, and that turns
    accuracy.gsm8k_chat on: a released profile with those settings changed (no model is named)."""
    text = (ROOT / "profiles" / "models" / "dsv41f.toml").read_text()
    old_r = 'reasoning = { parser = "deepseek-v41", toggle = "chat_template_kwargs.thinking", default_on = false }'
    new_r = ('reasoning = { parser = "deepseek-v41", toggle = "chat_template_kwargs.reasoning_effort", '
             'toggle_on = "high", toggle_off = "no_think", default_on = true }')
    assert old_r in text and "\n[accuracy]\nthinking = false\n" in text
    text = text.replace(old_r, new_r).replace("\n[accuracy]\nthinking = false\n",
                                              "\n[accuracy]\nthinking = true\ngsm8k_chat = true\n")
    prof = tmp_path / "thinker.toml"
    prof.write_text(text)
    return str(prof)


def _mmmu_request(monkeypatch, model: str) -> dict:
    """The first request body accuracy.mmmu sends under a model profile (no server: run_items stops)."""
    from types import SimpleNamespace

    from testkit import profiles
    from testkit.client import Client
    from testkit.suites import accuracy

    seen = []

    def stop(ctx, items, **kw):
        seen.extend(items)
        raise _Stop

    monkeypatch.setattr(accuracy, "run_items", stop)
    rows = [{"id": f"validation_X_{i}", "question": "What is <image 1>?", "options": "['a', 'b']",
             "question_type": "multiple-choice", "answer": "A", "image_1": IMG, "extra_images": []}
            for i in range(900)]
    ctx = SimpleNamespace(model=profiles.load_model(model), options={}, quick=False, shared={},
                          client=Client("http://127.0.0.1:1", served_name="m"),
                          data=SimpleNamespace(jsonl=lambda name: rows),
                          rec=SimpleNamespace(metric=lambda *a, **k: None, case_id="accuracy.mmmu"),
                          n=lambda full, quick: full)
    with pytest.raises(_Stop):
        accuracy.mmmu.__wrapped__(ctx) if hasattr(accuracy.mmmu, "__wrapped__") else accuracy.mmmu(ctx)
    assert len(seen) == MMMU_COUNT
    body = dict(seen[0]["body"])
    body.pop("messages")
    return body


def test_mmmu_request_reasoning_off(monkeypatch, tmp_path):
    """MMMU is greedy, 256 tokens, reasoning off with the template's switch, whatever the profile's
    accuracy.thinking. The V4.1-Flash request is pinned as its reference recorded it (thinking off
    by its own profile then): its baseline stays valid. A model that reasons by default
    (accuracy.thinking on) is sent its switch's off value."""
    assert _mmmu_request(monkeypatch, "dsv41f") == {
        "model": "m", "max_tokens": 256, "temperature": 0.0, "chat_template_kwargs": {"thinking": False}}
    thinker = _mmmu_request(monkeypatch, _thinking_profile(tmp_path))
    assert thinker["chat_template_kwargs"] == {"reasoning_effort": "no_think"}
    assert thinker["max_tokens"] == 256 and thinker["temperature"] == 0.0 and "top_p" not in thinker


def _switchless_profile(tmp_path) -> str:
    """A profile of a model that always reasons (no template switch) and gives MMMU its own budget: a
    released profile with those settings changed."""
    text = (ROOT / "profiles" / "models" / "dsv41f.toml").read_text()
    old = 'reasoning = { parser = "deepseek-v41", toggle = "chat_template_kwargs.thinking", default_on = false }'
    assert old in text and "\n[accuracy]\nthinking = false\n" in text
    text = text.replace(old, 'reasoning = { parser = "deepseek-v41", toggle = "", default_on = true }').replace(
        "\n[accuracy]\nthinking = false\n", "\n[accuracy]\nthinking = true\nmmmu_max_tokens = 8192\n"
        'mmmu_chat_template_kwargs = { reasoning_effort = "low" }\n')
    prof = tmp_path / "switchless.toml"
    prof.write_text(text)
    return str(prof)


def test_mmmu_own_budget_request(monkeypatch, tmp_path):
    """A model whose reasoning has no switch: its own budget and effort, still greedy."""
    assert _mmmu_request(monkeypatch, _switchless_profile(tmp_path)) == {
        "model": "m", "max_tokens": 8192, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "low"}}


@pytest.mark.parametrize("cut, ref_cut, want", [(20, 0.0, None), (40, 0.0, "this run was cut"), (0, 0.06, "the reference was cut")])
def test_mmmu_own_budget_verdict(monkeypatch, tmp_path, cut, ref_cut, want):
    """Figures are named acc@8192 / truncated@8192, the case still meets the usual z gate, and more
    than 5% of the replies cut before an answer on either side is an ERROR."""
    from types import SimpleNamespace

    from testkit import profiles
    from testkit.client import Client
    from testkit.core import InfraError
    from testkit.suites import accuracy

    rows = [{"id": f"validation_X_{i}", "question": "What is <image 1>?", "options": "['a', 'b']",
             "question_type": "multiple-choice", "answer": "A", "image_1": IMG, "extra_images": []}
            for i in range(900)]

    def records(ctx, items, **kw):
        done = {"ok": True, "finish": "stop", "text": "thinking\x00Answer: A"}
        late = {"ok": True, "finish": "length", "text": "thinking\x00Answer: A, because"}   # cut after its answer
        gone = {"ok": True, "finish": "length", "text": "still thinking\x00"}
        return {"records": [gone] * cut + [late] * 30 + [done] * (len(items) - cut - 30)}

    monkeypatch.setattr(accuracy, "run_items", records)
    monkeypatch.setattr(accuracy, "failed", lambda res: [])
    metrics, gates, asked = {}, [], []

    def find(case_id, metric, **kw):
        asked.append(metric)
        return {"mean": ref_cut if metric.startswith("truncated") else 1.0, "n": 512, "stderr": 0.02,
                "provenance": {"engine": "vllm"}}

    def no_artifact(ref):
        raise InfraError("none")

    ctx = SimpleNamespace(model=profiles.load_model(_switchless_profile(tmp_path)), options={}, quick=False, shared={}, mode="run",
                          client=Client("http://127.0.0.1:1", served_name="m"), data=SimpleNamespace(jsonl=lambda name: rows),
                          rec=SimpleNamespace(metric=metrics.__setitem__, metrics=metrics, case_id="accuracy.mmmu",
                                              gate=lambda *a, **k: gates.append(a)),
                          baselines=SimpleNamespace(find=find, artifact=no_artifact), n=lambda full, quick: full,
                          artifact=lambda *a: None, median=lambda *a: None, emit_baseline=lambda *a, **k: None)
    if want:
        with pytest.raises(InfraError, match=want):
            accuracy.mmmu(ctx)
    else:
        accuracy.mmmu(ctx)
    assert metrics["truncated"] == f"{cut}/512" and set(asked) == {"acc@8192", "truncated@8192"}
    assert gates and gates[0][0] == "accuracy_tolerance_sigma" and ctx.shared == {}


def _gsm8k_requests(monkeypatch, model: str, case: str) -> list:
    """The request bodies a GSM8K case sends under a model profile (no server: run_items stops)."""
    from types import SimpleNamespace

    from testkit import profiles
    from testkit.client import Client
    from testkit.suites import accuracy

    seen = []

    def stop(ctx, items, **kw):
        seen.extend(items)
        raise _Stop

    monkeypatch.setattr(accuracy, "run_items", stop)
    lines = [{"question": f"q{i}?", "answer": f"step\n#### {i}"} for i in range(12)]
    ctx = SimpleNamespace(model=profiles.load_model(model), options={}, quick=False,
                          client=Client("http://127.0.0.1:1", served_name="m"),
                          data=SimpleNamespace(jsonl=lambda name: lines),
                          rec=SimpleNamespace(metric=lambda *a, **k: None, case_id=case),
                          n=lambda full, quick: full)
    with pytest.raises(_Stop):
        getattr(accuracy, case.split(".", 1)[1])(ctx)
    return seen


def test_gsm8k_completion_unchanged_and_chat_beside(monkeypatch, tmp_path):
    """accuracy.gsm8k keeps its 5-shot completion request for every model (pinned); the chat
    variant, on where a profile turns accuracy.gsm8k_chat on (no released profile does), sends the
    same prompt as one user message with reasoning off."""
    from testkit import profiles
    from testkit.evals import simple_evals as se

    thinker = _thinking_profile(tmp_path)
    for model in ("dsv41f", "dsv4pro", "glm53", thinker):
        items = _gsm8k_requests(monkeypatch, model, "accuracy.gsm8k")
        assert items[0]["path"] == "/v1/completions"
        body = dict(items[0]["body"])
        prompt = body.pop("prompt")
        assert prompt.startswith("Question: q0?\nAnswer: step\n#### 0\n\n") and prompt.endswith("Answer:")
        assert body == {"model": "m", "max_tokens": 512, "temperature": 0, "stop": se.GSM8K_STOP}, model
        assert bool(profiles.load_model(model).get("accuracy.gsm8k_chat")) == (model == thinker)
    chat = _gsm8k_requests(monkeypatch, thinker, "accuracy.gsm8k_chat")
    done = _gsm8k_requests(monkeypatch, thinker, "accuracy.gsm8k")
    assert chat[0]["path"] == "/v1/chat/completions"
    body = dict(chat[0]["body"])
    assert body.pop("messages") == [{"role": "user", "content": done[0]["body"]["prompt"]}]
    assert body == {"model": "m", "max_tokens": 512, "temperature": 0.0, "stop": se.GSM8K_STOP,
                    "chat_template_kwargs": {"reasoning_effort": "no_think"}}


def test_gsm8k_chat_runs_end_to_end(tmp_path):
    """accuracy.gsm8k_chat against the CPU fake: recorded as its own case (acc, truncated); a profile
    without the switch skips it."""
    import os
    import subprocess

    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "\n[accuracy]\n" in text
    prof = tmp_path / "fake-gsm8k-chat.toml"
    prof.write_text(text.replace("\n[accuracy]\n", "\n[accuracy]\ngsm8k_chat = true\n", 1))
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    for model, out, verdict in ((str(prof), "on", "PASS"), ("fake", "off", "SKIP")):
        subprocess.run([sys.executable, "-m", "testkit", "baseline", "--engine", "sglang", "--engine-version", "fake",
                        "--engine-config", "fake", "--weights-sha256", "w", "--model", model, "--hw", "cpu",
                        "--launch", "fake", "--quick", "--suite", "accuracy", "--only", "accuracy.gsm8k_chat",
                        "--out", str(tmp_path / out)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        res = json.loads((tmp_path / out / "result.json").read_text())
        assert res["cases"][0]["verdict"] == verdict, res["cases"]
    got = json.loads(next((tmp_path / "baselines").rglob("accuracy.json")).read_text())
    assert {(e["case"], e["metric"]) for e in got["entries"]} == {
        ("accuracy.gsm8k_chat", "acc"), ("accuracy.gsm8k_chat", "truncated")}
