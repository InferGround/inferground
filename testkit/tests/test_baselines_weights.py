"""References belong to the weights they were recorded on: a run on other weights of the same model
(a retrained checkpoint) gets no reference instead of the old one, records its own id, and a reference
recorded on the new weights never replaces the old weights' one."""

import json
import os
import stat
from types import SimpleNamespace

from testkit.baselines import Baselines, entry_key, weights_group, write_entries
from testkit.cli import run_weights
from testkit.data import weights_id

A, A2, B = "a" * 64, "c" * 64, "b" * 64


class _Model:
    def __init__(self, canon, aliases=None):
        self.d = {"model.weights_sha256": canon, "model.weights_aliases": aliases}

    def get(self, k, default=None):
        v = self.d.get(k)
        return default if v is None else v


def _entry(case, metric, mean, engine, weights):
    return {"case": case, "metric": metric, "mean": mean, "n": 10,
            "provenance": {"engine": engine, "version": "v", "weights_sha256": weights, "config": "c",
                           "hw": "cpu", "date": "2026-12-21", "runs": 1, "job_ids": ["j"]}}


def test_weights_group():
    m = _Model(A, [A2])
    assert weights_group(m, None) == frozenset()            # unknown weights: every entry
    assert weights_group(m, A) == {A, A2}
    assert weights_group(m, A2) == {A, A2}                  # an alias uses the profile's references
    assert weights_group(m, B) == {B}                       # other weights: only their own
    assert weights_group(_Model(A), A) == {A}


def test_find_and_all_keep_to_the_weights(tmp_path, capsys):
    write_entries("m", "cpu", "accuracy", [_entry("accuracy.gsm8k", "acc", 0.9, "sglang", A),
                                          _entry("accuracy.mmlu_pro", "acc", 0.7, "sglang", A2)], {}, root=tmp_path)
    old = Baselines("m", "cpu", root=tmp_path, weights={A, A2})
    assert old.find("accuracy.gsm8k", "acc")["mean"] == 0.9
    assert old.find("accuracy.mmlu_pro", "acc")["mean"] == 0.7
    assert len(old.all("accuracy.gsm8k", "acc")) == 1
    new = Baselines("m", "cpu", root=tmp_path, weights={B})
    assert new.find("accuracy.gsm8k", "acc") is None and new.all("accuracy.gsm8k", "acc") == []
    new.find("accuracy.gsm8k", "acc")
    err = capsys.readouterr().err
    assert err.count("no reference for accuracy.gsm8k/acc") == 1 and B[:12] in err and A[:12] in err
    assert Baselines("m", "cpu", root=tmp_path).find("accuracy.gsm8k", "acc")["mean"] == 0.9   # no weights: all


def test_new_weights_do_not_replace_the_old_reference(tmp_path):
    write_entries("m", "cpu", "accuracy", [_entry("accuracy.gsm8k", "acc", 0.9, "sglang", A)], {}, root=tmp_path)
    write_entries("m", "cpu", "accuracy", [_entry("accuracy.gsm8k", "acc", 0.8, "sglang", B)], {}, root=tmp_path)
    doc = json.loads((tmp_path / "m" / "cpu" / "accuracy.json").read_text())
    assert sorted((e["provenance"]["weights_sha256"], e["mean"]) for e in doc["entries"]) == [(A, 0.9), (B, 0.8)]
    write_entries("m", "cpu", "accuracy", [_entry("accuracy.gsm8k", "acc", 0.85, "sglang", B)], {}, root=tmp_path)
    doc = json.loads((tmp_path / "m" / "cpu" / "accuracy.json").read_text())
    assert sorted((e["provenance"]["weights_sha256"], e["mean"]) for e in doc["entries"]) == [(A, 0.9), (B, 0.85)]
    assert entry_key(doc["entries"][0]) == ("accuracy.gsm8k", "acc", "sglang", A)
    assert Baselines("m", "cpu", root=tmp_path, weights={B}).find("accuracy.gsm8k", "acc")["mean"] == 0.85
    assert Baselines("m", "cpu", root=tmp_path, weights={A}).find("accuracy.gsm8k", "acc")["mean"] == 0.9


def _binary(tmp_path, model):
    b = tmp_path / f"bin-{model}"
    b.write_text(f"#!/bin/sh\necho '{{\"model\": \"{model}\"}}'\n")
    b.chmod(b.stat().st_mode | stat.S_IXUSR)
    return str(b)


def test_run_weights(tmp_path):
    mp = tmp_path / "w"
    mp.mkdir()
    (mp / "config.json").write_text("{}")
    (mp / "model-00001.safetensors").write_bytes(b"x" * 10)
    m = _Model(A)
    ns = lambda **k: SimpleNamespace(**{"weights_sha256": None, "model_path": str(mp), "launch": None, **k})  # noqa: E731
    assert run_weights(ns(weights_sha256=B, launch="fake"), m) == B            # a reference engine's own id
    assert run_weights(ns(launch=_binary(tmp_path, "dsv41f")), m) == weights_id(mp)
    assert run_weights(ns(launch=_binary(tmp_path, "mock")), m) is None        # a stand-in directory
    assert run_weights(ns(launch="fake"), m) is None
    assert run_weights(ns(launch=_binary(tmp_path, "dsv41f"), model_path=None), m) is None
    assert run_weights(ns(launch=_binary(tmp_path, "dsv41f"), model_path=str(tmp_path / "none")), m) is None
    assert os.path.isdir(mp)


def test_profiles_list_their_aliases():
    """The aliases of the published profiles are full ids, none the profile's own."""
    from testkit import profiles

    for mid in ("dsv41f", "mimo26f"):
        m = profiles.load_model(mid)
        al = m.get("model.weights_aliases")
        assert al and all(len(x) == 64 and x != m.get("model.weights_sha256") for x in al), mid
