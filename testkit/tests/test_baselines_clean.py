"""Published baseline artifacts never hold an output on a prompt the data manifest excludes."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.data import DataStore  # noqa: E402


def _keys(obj, out: set) -> set:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, out)
    return out


def test_no_excluded_prompt_in_artifacts():
    store = DataStore(manifest=ROOT / "data" / "MANIFEST")
    excluded = set().union(*(store.excluded(d) for d in store.manifest))
    assert excluded, "the manifest lists no excluded prompts"
    bad = []
    for f in sorted((ROOT / "baselines").glob("*/*/artifacts/**/*.json*")):
        raw = f.read_bytes()
        doc = json.loads(gzip.decompress(raw) if f.suffix == ".gz" else raw)
        hit = excluded & _keys(doc, set())
        if hit:
            bad.append(f"{f.relative_to(ROOT)}: {sorted(hit)[:3]}")
    assert not bad, bad


def test_every_published_artifact_passes_the_content_check():
    from testkit.baselines import check_artifact

    for f in sorted((ROOT / "baselines").glob("*/*/artifacts/**/*.json*")):
        check_artifact(str(f), f.read_bytes())


def test_content_check_refuses_key_ids_and_named_homes():
    import pytest

    from testkit.baselines import check_artifact
    from testkit.core import InfraError

    key = "ASIA" + "Q" * 16   # built here so the source itself holds no key-shaped literal
    for text in (f"https://b.s3.amazonaws.com/x?X-Amz-Credential={key}%2F", "cat /home/" + "pablo/.azure/pat.txt",
                 "see /Users/" + "someone/Desktop"):
        with pytest.raises(InfraError):
            check_artifact("a.json.gz", gzip.compress(json.dumps({"a": {"k": text}}).encode()))
    check_artifact("a.json", json.dumps({"a": {"k": "ls /home/user/src and /home/username"}}).encode())


# What a published provenance string may not name (oss-release 2026-11-23): the internal job tree,
# machine-local paths, job output directories, scripts and internal documents that are not published.
_INTERNAL = [r"<local>", r"internal/", r"/(home|data|tmp)/", r"sglang-env", r"--(out|stage|cache|allow-jit)\s",
             r"\.sh\b", r"\b\w+\.py\b", r"\b[A-Z]{1,3}[0-9]+[a-z]?\.(r[0-9]+|s)\b", r"CONTRACT-", r"PLAN-",
             r"docs/", r"\barm[0-9]"]


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_provenance_names_nothing_internal():
    import re

    pat = re.compile("|".join(_INTERNAL))
    bad = []
    # history/ is published too (entries a newer measurement replaced, informational records)
    for f in sorted([*(ROOT / "baselines").glob("*/*/*.json"), *(ROOT / "baselines").glob("*/*/history/*.json")]):
        for e in json.loads(f.read_text()).get("entries", []):
            for s in _strings(e.get("provenance", {})):
                m = pat.search(s)
                if m:
                    bad.append(f"{f.relative_to(ROOT)} {e.get('case')} {e.get('metric')}: {m.group(0)!r} in {s[:120]!r}")
    assert not bad, bad[:10]


def test_internal_model_baselines_are_listed_internal_only():
    """A model whose profile INTERNAL-ONLY.txt keeps out of the snapshot keeps every baseline file
    out too: each file under baselines/<model>/ is listed there (the list is per file)."""
    listed = {ln.strip() for ln in (ROOT / "INTERNAL-ONLY.txt").read_text().splitlines()
              if ln and not ln[0].isspace() and " " not in ln.strip()}
    missing = []
    for prof in sorted((ROOT / "profiles" / "models").glob("*.toml")):
        if f"profiles/models/{prof.name}" not in listed:
            continue
        for f in sorted((ROOT / "baselines" / prof.stem).rglob("*")):
            rel = f.relative_to(ROOT).as_posix()
            if f.is_file() and rel not in listed:
                missing.append(rel)
    assert not missing, f"not in INTERNAL-ONLY.txt: {missing}"


def test_internal_models_are_not_named_in_exported_files():
    """A model INTERNAL-ONLY.txt keeps out of the snapshot is named in no file that goes into it
    (tests, suites, profiles, jobs, docs): a test of such a model's behaviour builds a neutral
    profile instead (the export scan refuses the name)."""
    import re

    listed = {ln.strip() for ln in (ROOT / "INTERNAL-ONLY.txt").read_text().splitlines()
              if ln and not ln[0].isspace() and " " not in ln.strip()}
    names = [p.stem for p in sorted((ROOT / "profiles" / "models").glob("*.toml"))
             if f"profiles/models/{p.name}" in listed]
    if not names:
        return
    # the stem with an optional - or _ between its letters and digits, not inside a longer token
    pats = [re.compile(r"(?<![A-Za-z0-9])" + r"[-_]?".join(re.findall(r"[A-Za-z]+|[0-9]+", n))
                       + r"(?![A-Za-z0-9])", re.I) for n in names]
    hits = []
    for f in sorted(ROOT.rglob("*")):
        rel = f.relative_to(ROOT).as_posix()
        if (not f.is_file() or rel in listed or rel == "INTERNAL-ONLY.txt" or "__pycache__" in rel
                or rel.startswith(("data/cache/", ".")) or f.suffix in (".gz", ".pyc")):
            continue
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if any(p.search(line) for p in pats):
                hits.append(f"{rel}:{n}")
    assert not hits, f"internal-only model named in exported files: {hits[:20]}"
