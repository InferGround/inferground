"""Escapes: defects found after a release that the gates did not catch, one record each, and what catches them now.

A record ([[escape]] of the escapes file) names the release it was found in (`found_in`), the model, what was
seen, why the gates missed it (`why_missed`), the release whose gates now catch it (`caught_from`), what
catches it (`caught_by`: case ids and / or paths of the profile, "MODEL:path name") and the run that shows they do
(`proof`: a self-test node id for a mock proof, or a result directory of a run). round-summary --escapes lists
the records caught from that round's release and fails the round when one has no proof.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

WHY = ("path_not_reached", "gate_too_loose", "load_missing", "case_missing", "accepted_bounded")
FIELDS = ("id", "found_in", "model", "symptom", "why_missed", "caught_from", "caught_by")


def load(path: Path) -> list[dict]:
    return list(tomllib.loads(Path(path).read_text()).get("escape") or [])


def check(records: list[dict], case_ids: set[str], path_names: dict[str, set[str]]) -> list[str]:
    """Every problem of the records: a missing field, an unknown reason, a caught_by that names no existing case
    or required path, an id used twice."""
    errs, seen = [], set()
    for r in records:
        rid = r.get("id", "?")
        for f in FIELDS:
            if not r.get(f):
                errs.append(f"{rid}: no {f}")
        if r.get("why_missed") and r["why_missed"] not in WHY:
            errs.append(f"{rid}: why_missed {r['why_missed']!r} (one of {', '.join(WHY)})")
        if rid in seen:
            errs.append(f"{rid}: id used twice")
        seen.add(rid)
        for c in r.get("caught_by") or []:
            if ":" in c:
                model, _, name = c.partition(":")
                if name not in path_names.get(model, set()):
                    errs.append(f"{rid}: caught_by {c!r} is not a path ([paths] required or gaps) of the {model} profile")
            elif c not in case_ids:
                errs.append(f"{rid}: caught_by {c!r} is not a case id")
    return errs


def for_release(records: list[dict], release: str) -> dict:
    """The records caught from `release`, with those that have no proof run."""
    rows = [{k: r.get(k) for k in ("id", "model", "caught_by", "proof")} for r in records if r.get("caught_from") == release]
    return {"release": release, "records": rows, "no_proof": [r["id"] for r in rows if not r.get("proof")]}
