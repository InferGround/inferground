"""Reference baselines: every entry carries its provenance.

File: ``baselines/<model>/<hw>/<suite>.json``::

    {"schema": 1, "model": "...", "hw": "...", "suite": "...",
     "entries": [{"case": "...", "metric": "...", "mean": 0.0, "stderr": 0.0, "n": 0,
                  "artifact": {"path": "...", "sha256": "..."} | null,
                  "provenance": {"engine": "...", "version": "...", "commit": "...",
                                 "weights_sha256": "...", "config": "...", "hw": "...",
                                 "date": "...", "runs": 1, "job_ids": ["..."]}}]}

An entry without complete provenance is rejected at load time: a number with no
source must never become a baseline. Provenance is published with the baselines, so every write
passes it through ``scrub``: machine-local absolute paths keep only their last components and
host names of the ``gpuNN`` form become ``b200-node``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from pathlib import Path

from testkit.core import InfraError
from testkit.profiles import BASELINE_DIR

REQUIRED_PROVENANCE = ("engine", "version", "weights_sha256", "config", "hw", "date", "runs", "job_ids")


# Absolute paths under machine-local roots (home directories, data and scratch mounts). System
# paths such as /usr/local/cuda stay: they say which toolkit ran, not whose machine it was.
_LOCAL_PATH = re.compile(r"(?<![\w.<>-])/(?:home|data|mnt|scratch|work|nfs|root|tmp)/[^\s'\",;:)]*")
_HOST = re.compile(r"\bgpu\d{2}\b")


def _scrub_str(s: str) -> str:
    def short(m: re.Match) -> str:
        parts = [p for p in m.group(0).split("/") if p]
        return "<local>/" + "/".join(parts[-2:] if len(parts) > 2 else parts[1:])
    return _HOST.sub("b200-node", _LOCAL_PATH.sub(short, s))


def scrub(obj):
    """Provenance without machine-local paths or host names (strings anywhere in the structure)."""
    if isinstance(obj, str):
        return _scrub_str(obj)
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    return obj


# Content a published artifact must not carry (model outputs can copy it from a source prompt):
# cloud access key ids and home directories of a named user ("user" / "username" are placeholders).
_SECRET = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_HOME = re.compile(r"/(?:home|Users)/(?!(?:user|username)(?:/|\b))[A-Za-z_][\w.-]*")


def _offending(obj, path: str = "") -> list[str]:
    """'item path: matched text' for every string of an artifact that holds a secret or home path."""
    if isinstance(obj, str):
        hits = _SECRET.findall(obj) + _HOME.findall(obj)
        return [f"{path or '<root>'}: {h[:4]}... (key id)" if _SECRET.fullmatch(h) else f"{path or '<root>'}: {h}"
                for h in hits]
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _offending(v, f"{path}/{k}")]
    if isinstance(obj, list):
        return [x for i, v in enumerate(obj) for x in _offending(v, f"{path}[{i}]")]
    return []


def check_artifact(rel: str, data: bytes) -> None:
    """Refuse an artifact that would publish a cloud key id or a named user's home path. The fix is
    to leave the item out (data/MANIFEST `exclude`), not to re-encode it."""
    raw = gzip.decompress(data) if rel.endswith(".gz") else data
    try:
        obj = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        obj = raw.decode("utf-8", "replace")
    bad = _offending(obj)
    if bad:
        raise InfraError(f"baseline artifact {rel} holds content that must not be published "
                         f"(exclude the items in data/MANIFEST): {bad[:5]}")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Baselines:
    def __init__(self, model_id: str, hw_id: str, root: Path | None = None, engine_pref: tuple | None = None):
        # Reference preference for comparisons; TESTKIT_BASELINE_ENGINES narrows it (reference self-check).
        if engine_pref is None:
            env = os.environ.get("TESTKIT_BASELINE_ENGINES")
            engine_pref = tuple(env.split(",")) if env else ("sglang", "vllm", "deepinfer", "inferground")
        self.root = Path(root or BASELINE_DIR) / model_id / hw_id
        self.model_id, self.hw_id = model_id, hw_id
        self.engine_pref = engine_pref
        self._cache: dict[str, dict] = {}

    def path(self, suite: str) -> Path:
        return self.root / f"{suite}.json"

    def sha(self, suite: str) -> str | None:
        p = self.path(suite)
        return _sha(p) if p.exists() else None

    def load(self, suite: str) -> dict:
        if suite in self._cache:
            return self._cache[suite]
        p = self.path(suite)
        if not p.exists():
            doc = {"schema": 1, "model": self.model_id, "hw": self.hw_id, "suite": suite, "entries": []}
        else:
            doc = json.loads(p.read_text())
            for e in doc.get("entries", []):
                validate_entry(e, p)
        self._cache[suite] = doc
        return doc

    def find(self, case_id: str, metric: str, engine: str | None = None) -> dict | None:
        suite = case_id.split(".", 1)[0]
        entries = [e for e in self.load(suite)["entries"] if e["case"] == case_id and e["metric"] == metric]
        if engine:
            entries = [e for e in entries if e["provenance"]["engine"] == engine]
        if not entries:
            return None
        rank = {name: i for i, name in enumerate(self.engine_pref)}
        if os.environ.get("TESTKIT_BASELINE_ENGINES"):
            entries = [e for e in entries if e["provenance"]["engine"] in rank]
            if not entries:
                return None
        entries.sort(key=lambda e: (rank.get(e["provenance"]["engine"], 99), e["provenance"]["date"]))
        return entries[0]

    def all(self, case_id: str, metric: str) -> list[dict]:
        suite = case_id.split(".", 1)[0]
        return [e for e in self.load(suite)["entries"] if e["case"] == case_id and e["metric"] == metric]

    def artifact(self, entry: dict):
        """Load a baseline's artifact (JSON or gzip JSON); verify its sha256."""
        art = entry.get("artifact")
        if not art:
            raise InfraError(f"baseline {entry['case']}/{entry['metric']} has no artifact")
        p = self.root / art["path"]
        if not p.exists():
            raise InfraError(f"baseline artifact missing: {p}")
        if _sha(p) != art["sha256"]:
            raise InfraError(f"baseline artifact sha mismatch: {p}")
        raw = p.read_bytes()
        if p.suffix == ".gz":
            raw = gzip.decompress(raw)
        return json.loads(raw)


def validate_entry(e: dict, where) -> None:
    for k in ("case", "metric", "mean", "n", "provenance"):
        if k not in e:
            raise InfraError(f"{where}: baseline entry missing {k}: {e}")
    prov = e["provenance"]
    missing = [k for k in REQUIRED_PROVENANCE if not prov.get(k) and prov.get(k) != 0]
    if missing:
        raise InfraError(f"{where}: baseline {e['case']}/{e['metric']} provenance missing {missing}")


def write_entries(model_id: str, hw_id: str, suite: str, entries: list[dict], artifacts: dict[str, bytes],
                  root: Path | None = None, replace_engine: str | None = None) -> Path:
    """Merge entries into the suite file. Entries for the same (case, metric, engine)
    are replaced; everything else is kept. ``artifacts`` maps relative path -> bytes."""
    base = Path(root or BASELINE_DIR) / model_id / hw_id
    base.mkdir(parents=True, exist_ok=True)
    for rel, data in artifacts.items():
        check_artifact(rel, data)
    for rel, data in artifacts.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(data)
    p = base / f"{suite}.json"
    doc = json.loads(p.read_text()) if p.exists() else {"schema": 1, "model": model_id, "hw": hw_id,
                                                         "suite": suite, "entries": []}
    doc["entries"] = [{**x, "provenance": scrub(x["provenance"])} for x in doc["entries"]]
    for e in entries:
        e = {**e, "provenance": scrub(e["provenance"])}
        validate_entry(e, p)
        if e.get("artifact"):
            e["artifact"]["sha256"] = _sha(base / e["artifact"]["path"])
        key = (e["case"], e["metric"], e["provenance"]["engine"])
        doc["entries"] = [x for x in doc["entries"]
                          if (x["case"], x["metric"], x["provenance"]["engine"]) != key]
        doc["entries"].append(e)
    doc["entries"].sort(key=lambda x: (x["case"], x["metric"], x["provenance"]["engine"]))
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)   # readers never see a half-written file
    return p
