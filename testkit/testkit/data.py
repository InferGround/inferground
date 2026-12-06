"""Offline eval data: manifest, sha256 verification, import from local copies.

``data/MANIFEST`` (TOML) lists every dataset the suites read. Raw sources are
never committed; they are imported into the data cache (``$TESTKIT_DATA`` or
``testkit/data/cache``) either from a local copy found under one of the
directories in ``$TESTKIT_DATA_SOURCES`` (matched by sha256) or, only with
``--allow-network``, from the upstream URL. Derived sets (fixed subsets and
prompt lists) are rebuilt deterministically from raw sources and must hash to
the sha256 recorded in the manifest. An entry with a ``generate`` table (the
official C256 corpora) has no upstream file: with no local copy it is generated
from its ``from`` source and a pinned tokenizer (testkit.bench.official_corpus),
then checked against the manifest like any import.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import urllib.request
from pathlib import Path

from testkit import tomlcompat
from testkit.core import InfraError

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "MANIFEST"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_id(d: Path) -> str:
    """Identity of a weight directory without hashing terabytes.

    If the directory carries a sha256 manifest (``*sha256*.txt``: "<sha>  <path>"
    lines), the id is the sha256 of its sorted lines. Otherwise it is the sha256
    of sorted "<relpath> <size>" lines plus the full sha256 of every *.json and
    *.jinja file (config, tokenizer, chat template). Python bytecode (__pycache__, *.pyc), which an
    engine importing the weights' encoding module may write there, is left out.
    """
    mans = sorted(d.glob("*sha256*.txt"))
    h = hashlib.sha256()
    if mans:
        lines = sorted(line.strip() for line in mans[0].read_text().splitlines() if line.strip())
        h.update(("\n".join(lines) + "\n").encode())
        return h.hexdigest()
    for p in sorted(d.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = p.relative_to(d).as_posix()
        if p.suffix in (".json", ".jinja"):
            h.update(f"{rel} {sha256_file(p)}\n".encode())
        else:
            h.update(f"{rel} {p.stat().st_size}\n".encode())
    return h.hexdigest()


class DataStore:
    def __init__(self, cache_dir: str | None = None, manifest: Path | None = None, tokenizer_dir: str | None = None):
        self.cache = Path(cache_dir or os.environ.get("TESTKIT_DATA") or (ROOT / "data" / "cache"))
        self.tokenizer_dir = tokenizer_dir  # a local tokenizer for `generate` entries (else fetched)
        path = manifest or MANIFEST
        doc = tomlcompat.load_path(path) if path.exists() else {"dataset": []}
        self.manifest = {e["id"]: e for e in doc.get("dataset", [])}
        if manifest is None:
            # local additions: every data/MANIFEST.d/*.toml, same format; an id may appear once
            for extra in sorted(MANIFEST.with_name("MANIFEST.d").glob("*.toml")):
                for e in tomlcompat.load_path(extra).get("dataset", []):
                    if e["id"] in self.manifest:
                        raise InfraError(f"dataset {e['id']!r} of {extra.name} is already in the manifest")
                    self.manifest[e["id"]] = e

    def entry(self, ds_id: str) -> dict:
        if ds_id not in self.manifest:
            raise InfraError(f"dataset {ds_id!r} is not in data/MANIFEST")
        return self.manifest[ds_id]

    def path(self, ds_id: str) -> Path:
        return self.cache / self.entry(ds_id)["file"]

    def present(self, ds_id: str) -> bool:
        return self.path(ds_id).exists()

    def require(self, ds_id: str) -> Path:
        """Path of a verified dataset file; never touches the network."""
        e = self.entry(ds_id)
        p = self.path(ds_id)
        if not p.exists():
            raise InfraError(f"dataset {ds_id} missing at {p}; run `python -m testkit data import {ds_id}`")
        want = e.get("sha256")
        if not want:
            raise InfraError(f"dataset {ds_id} has no sha256 in data/MANIFEST")
        stamp = p.with_name(p.name + ".sha256ok")
        if stamp.exists() and stamp.read_text().strip() == f"{want} {p.stat().st_mtime_ns}":
            return p
        got = sha256_file(p)
        if got not in self.accepted_sha256(e):
            raise InfraError(f"dataset {ds_id} sha256 mismatch: {got} != {want}")
        stamp.write_text(f"{want} {p.stat().st_mtime_ns}\n")
        return p

    @staticmethod
    def accepted_sha256(e: dict) -> set:
        """sha256 values a file of this entry may have: ``sha256``, and for a ``generate`` entry whose
        recorded file has another layout (same prompts), the generated file's ``generate.sha256``."""
        return {v for v in (e.get("sha256"), (e.get("generate") or {}).get("sha256")) if v}

    def excluded(self, ds_id: str) -> set[str]:
        """Item ids (or prompt keys) of a set that cases recording outputs leave out: their outputs
        echo third-party secrets or personal paths from the source text, so no engine's output on
        them is recorded or published (data/MANIFEST `exclude`)."""
        return set(self.entry(ds_id).get("exclude", []))

    def jsonl(self, ds_id: str) -> list[dict]:
        with open(self.require(ds_id), encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def json(self, ds_id: str):
        with open(self.require(ds_id), encoding="utf-8") as fh:
            return json.load(fh)

    def verify_all(self, ids=None) -> list[tuple[str, str]]:
        bad = []
        for i in ids or list(self.manifest):
            try:
                self.require(i)
            except InfraError as exc:
                bad.append((i, str(exc)))
        return bad

    # -- import ----------------------------------------------------------
    def _find_local(self, e: dict) -> Path | None:
        name = Path(e.get("source_name") or e["file"]).name
        dirs = [d for d in os.environ.get("TESTKIT_DATA_SOURCES", "").split(":") if d]
        for d in dirs:
            for cand in Path(d).rglob(name):
                if cand.is_file() and sha256_file(cand) == e["sha256"]:
                    return cand
        return None

    def import_one(self, ds_id: str, allow_network: bool = False) -> str:
        e = self.entry(ds_id)
        dst = self.path(ds_id)
        if dst.exists() and e.get("sha256") and sha256_file(dst) in self.accepted_sha256(e):
            return f"{ds_id}: ok (cached)"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if e.get("kind") == "derived":
            for dep in e.get("from", []):
                self.import_one(dep, allow_network)
            build(self, e, dst)
        else:
            src = self._find_local(e)
            if src is not None:
                shutil.copyfile(src, dst)
            elif allow_network and e.get("url"):
                tmp = dst.with_name(dst.name + ".part")
                urllib.request.urlretrieve(e["url"], tmp)  # noqa: S310 - manifest URL
                tmp.rename(dst)
            elif e.get("generate") and (allow_network or self.tokenizer_dir):
                self._generate(e, dst, allow_network)
            else:
                raise InfraError(f"{ds_id}: no local copy with sha256 {e.get('sha256')} under "
                                 f"$TESTKIT_DATA_SOURCES and network not allowed")
        got = sha256_file(dst)
        if not e.get("sha256"):
            return f"{ds_id}: built, UNPINNED sha256 = {got} (record it in data/MANIFEST)"
        if got not in self.accepted_sha256(e):
            raise InfraError(f"{ds_id}: imported file sha256 {got} != manifest "
                             f"{' / '.join(sorted(self.accepted_sha256(e)))}")
        return f"{ds_id}: ok ({got})"

    def _generate(self, e: dict, dst: Path, allow_network: bool) -> None:
        """Generate a ``generate`` entry: its ``from`` source (imported first) tokenized by the pinned
        tokenizer (``tokenizer`` repository at ``revision``; a local directory given with
        --tokenizer is used instead of fetching)."""
        from testkit.bench import official_corpus

        g = e["generate"]
        self.import_one(g["from"], allow_network)
        tok = self.tokenizer_dir
        if not tok:
            try:
                tok = official_corpus.fetch_tokenizer(g["tokenizer"], g["revision"], self.cache / "tokenizers")
            except ImportError as exc:
                raise InfraError(f"{e['id']}: generating needs the corpus extra "
                                 f"(pip install -e 'testkit[corpus]'): {exc}") from exc
        try:
            raw = official_corpus.generate(tok, self.require(g["from"]), input_len=int(g["input_len"]),
                                           num_prompts=int(g["num_prompts"]), seed=int(g["seed"]))
        except ImportError as exc:
            raise InfraError(f"{e['id']}: generating needs the corpus extra "
                             f"(pip install -e 'testkit[corpus]'): {exc}") from exc
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(raw)
        tmp.rename(dst)


# ---------------------------------------------------------------------------
# deterministic builders for derived sets


def _write_jsonl(rows, dst: Path) -> None:
    with open(dst, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def build(store: DataStore, e: dict, dst: Path) -> None:
    fn = BUILDERS.get(e["build"])
    if fn is None:
        raise InfraError(f"unknown builder {e['build']}")
    fn(store, e, dst)


def _b_sharegpt_prompts(store, e, dst):
    """First human turn of ShareGPT conversations, length-filtered, seeded sample."""
    raw = store.json(e["from"][0])
    lo, hi = e.get("min_chars", 32), e.get("max_chars", 2000)
    rows = []
    seen = set()
    for conv in raw:
        turns = conv.get("conversations") or []
        if not turns or turns[0].get("from") != "human":
            continue
        text = (turns[0].get("value") or "").strip()
        if not (lo <= len(text) <= hi) or text in seen:
            continue
        seen.add(text)
        rows.append({"id": conv.get("id"), "prompt": text})
    rng = random.Random(e["seed"])
    rng.shuffle(rows)
    _write_jsonl(rows[: e["count"]], dst)


def _b_sharegpt_conversations(store, e, dst):
    """Multi-turn ShareGPT conversations (human turns only) for cache / soak loads."""
    raw = store.json(e["from"][0])
    rows = []
    for conv in raw:
        turns = [t.get("value") or "" for t in conv.get("conversations") or [] if t.get("from") == "human"]
        turns = [t for t in turns if 8 <= len(t) <= e.get("max_chars", 4000)]
        if len(turns) >= e.get("min_turns", 3):
            rows.append({"id": conv.get("id"), "turns": turns[: e.get("max_turns", 8)]})
    rng = random.Random(e["seed"])
    rng.shuffle(rows)
    _write_jsonl(rows[: e["count"]], dst)


def _b_mmlu_pro_subset(store, e, dst):
    """Per-category seeded sample of MMLU-Pro test (parquet needs the [fetch] extra)."""
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise InfraError("building the MMLU-Pro subset needs pandas+pyarrow (pip install .[fetch])") from exc
    df = pd.read_parquet(store.require(e["from"][0]))
    rows = []
    for cat in sorted(df["category"].unique()):
        sub = df[df["category"] == cat].sort_values("question_id")
        idx = list(range(len(sub)))
        random.Random(f"{e['seed']}:{cat}").shuffle(idx)
        for i in sorted(idx[: e["per_category"]]):
            r = sub.iloc[i]
            rows.append({"question_id": int(r["question_id"]), "category": cat, "question": r["question"],
                         "options": [str(o) for o in r["options"]], "answer": r["answer"],
                         "answer_index": int(r["answer_index"])})
    _write_jsonl(rows, dst)


def _b_longbench_subset(store, e, dst):
    raw = store.json(e["from"][0])
    keep = set(e.get("lengths", ["short"]))
    rows = [x for x in raw if x["length"] in keep]
    rows.sort(key=lambda x: x["_id"])
    _write_jsonl(rows, dst)


def _image_mime(data: bytes) -> str:
    for magic, mime in ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
                        (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"), (b"BM", "image/bmp")):
        if data.startswith(magic):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise InfraError(f"unrecognised image format (first bytes {data[:8]!r})")


def _b_mmmu_validation(store, e, dst):
    """MMMU validation: subjects by name, questions in file order (the order the shared subset
    indexes); image_1 as base64 of its original bytes, and how many further images were dropped
    (only image_1 is sent). Parquet needs the [fetch] extra; the eval only reads the jsonl."""
    import base64

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise InfraError("building the MMMU set needs pyarrow (pip install .[fetch])") from exc
    by_subject = {Path(store.entry(ds_id)["file"]).parent.name: ds_id for ds_id in e["from"]}
    rows = []
    for subject in sorted(by_subject):
        for r in pq.read_table(store.require(by_subject[subject])).to_pylist():
            im = (r.get("image_1") or {}).get("bytes")
            rows.append({"id": r["id"], "subject": subject, "question": r["question"], "options": r["options"],
                         "answer": r["answer"], "question_type": r["question_type"],
                         "image_1": {"mime": _image_mime(im), "b64": base64.b64encode(im).decode()} if im else None,
                         "extra_images": sum(1 for k in range(2, 8) if r.get(f"image_{k}"))})
    _write_jsonl(rows, dst)


def _b_random_ids(store, e, dst):
    """Seeded random token-id prompts (self-test corpus for the fake server's byte vocabulary)."""
    rng = random.Random(e["seed"])
    lo, hi = e.get("id_range", [32, 126])
    prompts = [[rng.randint(lo, hi) for _ in range(e["input_len"])] for _ in range(e["count"])]
    with open(dst, "w") as fh:
        json.dump(prompts, fh)


BUILDERS = {
    "random_ids": _b_random_ids,
    "sharegpt_prompts": _b_sharegpt_prompts,
    "sharegpt_conversations": _b_sharegpt_conversations,
    "mmlu_pro_subset": _b_mmlu_pro_subset,
    "longbench_subset": _b_longbench_subset,
    "mmmu_validation": _b_mmmu_validation,
}
