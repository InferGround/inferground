"""Official C256 corpus generation (testkit.bench.official_corpus) and its `data import` path, with a
stub tokenizer and synthetic ShareGPT rows (no transformers, no network)."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.bench import official_corpus as oc  # noqa: E402
from testkit.core import InfraError  # noqa: E402
from testkit.data import DataStore, sha256_file  # noqa: E402


class StubTokenizer:
    """One id per character (ord), the empty string encodes to nothing."""

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def encode(self, text):
        return [ord(c) for c in text]


@pytest.fixture
def stub_transformers(monkeypatch):
    mod = types.ModuleType("transformers")
    mod.AutoTokenizer = StubTokenizer
    monkeypatch.setitem(sys.modules, "transformers", mod)


def _sharegpt(path: Path) -> None:
    rows = [{"conversations": [{"value": "abcdefghij"}, {"value": "x"}]},
            {"conversations": [{"value": "one turn only"}]},
            {"conversation": [{"value": "xyz"}, {"value": "y"}]},
            {"conversations": [{"value": ""}, {"value": "empty first turn"}]},
            {"conversations": [{"value": "0123456789ABCDEF"}, {"value": "z"}]}]
    path.write_text(json.dumps(rows), encoding="utf-8")


def _expected(input_len, n, seed):
    firsts = ["abcdefghij", "xyz", "", "0123456789ABCDEF"]
    random.seed(seed)
    random.shuffle(firsts)
    out = []
    for t in firsts:
        if len(out) == n:
            break
        ids = [ord(c) for c in t]
        if not ids:
            continue
        out.append(ids[:input_len] if len(ids) > input_len else (ids * -(-input_len // len(ids)))[:input_len])
    return out


def test_generate_follows_the_bench_serving_procedure(tmp_path, stub_transformers):
    src = tmp_path / "sg.json"
    _sharegpt(src)
    raw = oc.generate(tmp_path, src, input_len=12, num_prompts=3, seed=42)
    got = json.loads(raw)
    assert got == _expected(12, 3, 42)
    assert all(len(p) == 12 for p in got)
    assert raw == json.dumps(got, separators=(",", ":")).encode()  # canonical: its sha256 is the corpus id
    with pytest.raises(ValueError, match="only 3 of 4"):
        oc.generate(tmp_path, src, input_len=12, num_prompts=4, seed=42)


def _manifest(tmp_path: Path, sg_sha: str, corpus_sha: str, generated_sha: str | None = None) -> Path:
    gen_sha = f'sha256 = "{generated_sha}"\n' if generated_sha else ""
    m = tmp_path / "MANIFEST"
    m.write_text(f"""
[[dataset]]
id = "sg"
kind = "raw"
file = "raw/sg/sg.json"
sha256 = "{sg_sha}"

[[dataset]]
id = "corpus"
kind = "raw"
file = "raw/official/corpus.json"
sha256 = "{corpus_sha}"

[dataset.generate]
from = "sg"
tokenizer = "org/name"
revision = "0123abcd"
input_len = 12
num_prompts = 3
seed = 42
{gen_sha}""", encoding="utf-8")
    return m


def test_data_import_generates_and_checks_the_manifest(tmp_path, stub_transformers, monkeypatch):
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    sg = src_dir / "sg.json"
    _sharegpt(sg)
    monkeypatch.setenv("TESTKIT_DATA_SOURCES", str(src_dir))
    want = hashlib.sha256(json.dumps(_expected(12, 3, 42), separators=(",", ":")).encode()).hexdigest()
    fetched = []
    monkeypatch.setattr(oc, "fetch_tokenizer", lambda repo, rev, cache: fetched.append((repo, rev)) or cache)

    store = DataStore(str(tmp_path / "cache"), _manifest(tmp_path, sha256_file(sg), want))
    with pytest.raises(InfraError, match="network not allowed"):
        store.import_one("corpus")  # no local copy, no network, no local tokenizer
    assert store.import_one("corpus", allow_network=True) == f"corpus: ok ({want})"
    assert fetched == [("org/name", "0123abcd")]
    assert sha256_file(store.require("corpus")) == want
    assert store.import_one("corpus") == "corpus: ok (cached)"

    # a local tokenizer directory generates without the network
    store = DataStore(str(tmp_path / "cache2"), _manifest(tmp_path, sha256_file(sg), want), tokenizer_dir=str(tmp_path))
    assert store.import_one("corpus").startswith("corpus: ok")
    assert len(fetched) == 1

    # a generated file that does not hash to the manifest is an ERROR, never accepted
    store = DataStore(str(tmp_path / "cache3"), _manifest(tmp_path, sha256_file(sg), "0" * 64), tokenizer_dir=str(tmp_path))
    with pytest.raises(InfraError, match="!= manifest"):
        store.import_one("corpus")


def test_recorded_layout_and_generated_layout_are_both_accepted(tmp_path, stub_transformers, monkeypatch):
    """An entry whose recorded file wraps the prompts (another sha256) names the generated file's sha256
    in generate.sha256: either file passes, anything else does not."""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    sg = src_dir / "sg.json"
    _sharegpt(sg)
    monkeypatch.setenv("TESTKIT_DATA_SOURCES", str(src_dir))
    prompts = _expected(12, 3, 42)
    generated = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    wrapped = json.dumps({"name": "corpus", "prompts": prompts}).encode()
    recorded = hashlib.sha256(wrapped).hexdigest()
    m = _manifest(tmp_path, sha256_file(sg), recorded, generated)

    store = DataStore(str(tmp_path / "cache"), m, tokenizer_dir=str(tmp_path))
    assert store.import_one("corpus") == f"corpus: ok ({generated})"
    assert store.require("corpus")

    old = DataStore(str(tmp_path / "cache-old"), m)
    p = old.path("corpus")
    p.parent.mkdir(parents=True)
    p.write_bytes(wrapped)
    assert old.require("corpus") == p

    p.write_bytes(b"[]")
    p.with_name(p.name + ".sha256ok").unlink()
    with pytest.raises(InfraError, match="sha256 mismatch"):
        old.require("corpus")


def test_official_corpora_name_a_pinned_generation():
    """Every official C256 corpus in the shipped manifest can be generated: ShareGPT plus a tokenizer at
    a full commit, the official parameters."""
    store = DataStore()
    official = [e for e in store.manifest.values() if e["id"].startswith("official-c256-")]
    assert official
    for e in official:
        g = e.get("generate")
        assert g, e["id"]
        assert g["from"] == "sharegpt-v3" and store.entry("sharegpt-v3").get("url")
        assert len(g["revision"]) == 40 and int(g["revision"], 16) >= 0, e["id"]
        assert (g["input_len"], g["num_prompts"], g["seed"]) == (8192, 512, 42), e["id"]
