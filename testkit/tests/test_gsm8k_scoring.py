"""GSM8K scoring: the first "#### N" answer line, else the last number, and the references rescored
from their recorded outputs (CPU only)."""
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from testkit import profiles
from testkit.client import answer_part
from testkit.data import DataStore
from testkit.evals import simple_evals as se
from testkit.suites.accuracy import gsm8k_preds
from testkit.suites.common import always_thinks

ROOT = Path(__file__).resolve().parents[1]

# (model, engine, case) -> (correct when recorded, correct under the last-number rule now,
# correct under the answer-line rule). Recomputed offline from the same recorded outputs.
EXPECTED = {
    ("glm53", "sglang", "gsm8k"): (1221, 1221, 1222),
    ("glm53", "vllm", "gsm8k"): (1216, 1216, 1217),
    ("dsv41f", "deepinfer", "gsm8k"): (1208, 1208, 1209),
    ("dsv4pro", "sglang", "gsm8k"): (1256, 1256, 1257),
    ("hy4", "sglang", "gsm8k"): (750, 747, 849),
    ("hy4", "vllm", "gsm8k"): (777, 775, 881),
    ("hy4", "sglang", "gsm8k_chat"): (1253, 1253, 1253),
    ("hy4", "vllm", "gsm8k_chat"): (1259, 1259, 1259),
    ("mimo26f", "sglang", "gsm8k"): (1141, 1141, 1184),
}
# Replies whose only answer line is inside the think block, the answer after it cut at the token
# limit: scored right when recorded (the think block was not yet split off), wrong since.
SPLIT_AFTER_RECORDING = {("hy4", "sglang", "gsm8k"): {729, 1103, 1250}, ("hy4", "vllm", "gsm8k"): {723, 1026}}


def internal_models() -> set:
    """Models INTERNAL-ONLY.txt keeps out of the snapshot (their expectations live in a test file
    that is kept out too)."""
    listed = {ln.strip() for ln in (ROOT / "INTERNAL-ONLY.txt").read_text().splitlines()
              if ln and not ln[0].isspace() and " " not in ln.strip()}
    return {p.stem for p in (ROOT / "profiles" / "models").glob("*.toml") if f"profiles/models/{p.name}" in listed}


def _refs(internal: bool = False):
    """The GSM8K references of released models, or with internal=True of internal ones."""
    out, hidden = [], internal_models()
    for f in sorted((ROOT / "baselines").glob("*/*/accuracy.json")):
        if (f.parent.parent.name in hidden) != internal:
            continue
        for e in json.loads(f.read_text())["entries"]:
            if e["case"] in ("accuracy.gsm8k", "accuracy.gsm8k_chat") and e["metric"] == "acc":
                out.append((f.parent, e))
    return out


def _gz(base: Path, art: dict):
    data = (base / art["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == art["sha256"], art["path"]
    return json.loads(gzip.decompress(data))


@pytest.fixture(scope="module")
def labels():
    return [se.get_answer_value(r["answer"]) for r in DataStore(os.environ.get("TESTKIT_DATA")).jsonl("gsm8k-test")]


def _records(base: Path, e: dict) -> list:
    outs = _gz(base, e["outputs"])
    return [{"ok": outs[str(i)] is not None, "text": outs[str(i)]} for i in range(e["n"])]


def _thinks(model: str, case: str) -> bool:
    return case == "accuracy.gsm8k_chat" and always_thinks(SimpleNamespace(model=profiles.load_model(model)))


def test_answer_line_first_else_last_number():
    assert se.gsm8k_answer("x = 3\n#### 18\n\nQuestion 2 ... #### 7 and 99") == 18
    assert se.gsm8k_answer("so 1,234 in all.\n#### 1,234") == 1234
    assert se.gsm8k_answer("The total is 5 + 7 = 12 dollars.") == 12        # no answer line: last number
    assert se.gsm8k_answer("**Answer: 42**\nThat took 3 steps.") == 3        # a chat reply, as before
    assert se.gsm8k_answer("") == se.INVALID and se.gsm8k_answer(None) == se.INVALID


def test_every_reference_is_listed_and_carries_the_rule():
    got = {(b.parent.name, e["provenance"]["engine"], e["case"].split(".", 1)[1]) for b, e in _refs()}
    assert got == set(EXPECTED), got ^ set(EXPECTED)
    for _, e in _refs():
        assert e["provenance"].get("scoring") == se.GSM8K_SCORING, e["case"]
        assert e.get("outputs"), e["case"]


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_reference_rescored_from_its_outputs(key, labels):
    check_reference(key, EXPECTED[key], labels)


def check_reference(key, expected, labels, internal: bool = False):
    """Each reference's per-item scores and mean are the answer-line rule applied to its recorded
    outputs; the last-number rule on the same outputs gives the numbers recorded before."""
    model, engine, case = key
    [(base, e)] = [(b, x) for b, x in _refs(internal) if b.parent.name == model
                   and x["provenance"]["engine"] == engine and x["case"] == f"accuracy.{case}"]
    recorded, last_now, new = expected
    records = _records(base, e)
    thinks = _thinks(model, e["case"])
    scores = [1.0 if p == labels[i] else 0.0 for i, p in enumerate(gsm8k_preds(records, thinks=thinks))]
    assert _gz(base, e["artifact"]) == {str(i): s for i, s in enumerate(scores)}
    assert int(sum(scores)) == new and e["mean"] == sum(scores) / e["n"]
    old = [r["ok"] and se.get_answer_value(answer_part(r["text"], thinks)) == labels[i] for i, r in enumerate(records)]
    assert sum(old) == last_now
    split = SPLIT_AFTER_RECORDING.get(key, set())
    assert recorded == last_now + len(split)
    for i in split:
        raw, body = records[i]["text"], answer_part(records[i]["text"], thinks)
        assert not old[i] and "####" in raw and "####" not in body, i


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_chat_reply_without_answer_line_scores_its_last_number(engine, labels):
    """The chat references write no answer line in most replies; those score by the last number,
    so no item changes from the earlier rule."""
    [(base, e)] = [(b, x) for b, x in _refs() if b.parent.name == "hy4" and x["provenance"]["engine"] == engine
                   and x["case"] == "accuracy.gsm8k_chat"]
    thinks = _thinks("hy4", e["case"])
    bodies = [answer_part(r["text"], thinks) or "" for r in _records(base, e) if r["ok"]]
    plain = [b for b in bodies if not se.GSM8K_ANSWER_LINE.search(b)]
    assert len(plain) > 0.8 * len(bodies)
    assert all(se.gsm8k_answer(b) == se.get_answer_value(b) for b in plain)
