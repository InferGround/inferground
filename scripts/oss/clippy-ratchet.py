#!/usr/bin/env python3
"""Clippy ratchet of a model sub-workspace: its clippy warnings may only go away, never come in.

ci-cpu-gates.sh runs clippy on every sub-workspace without denying warnings, because the lines
carry warnings from before the gate (hundreds in some). A baseline per line
(scripts/oss/clippy-baselines/<line>.json) records them, and this check fails on any warning the
baseline does not hold:

  per (lint, file, source line text), the number of distinct warned lines may not exceed the
  baseline's. The key is the line's text, not its number, so edits elsewhere in a file do not
  count as new warnings; a warning reported for both the library and its test build counts once.
  The baseline holds a hash of the text, not the text: the source is the record of what it says.

A warning fixed lowers the current count below the baseline and passes (reported as gone);
`record` rewrites the baseline to the current warnings, which the line may do when it wants the
lower numbers held. Only warnings of the sub-workspace's own files are counted (paths under it).

  check   --line NAME --ws DIR [--features F] [--baseline FILE] [--messages FILE]
  record  --line NAME --ws DIR [--features F] [--baseline FILE] [--messages FILE]
  --self-test

The clippy run is ci-cpu-gates.sh's form (cargo clippy --workspace --all-targets, with the leg's
features) with --message-format=json, in DIR; --messages reads saved cargo JSON output instead.
Prints CLIPPY_RATCHET_OK line=... baseline=N current=M gone=G, or CLIPPY_RATCHET_FAIL with each new
warning. Exit: 0 OK, 1 a new warning, 2 clippy did not build or usage.
"""
import argparse
import collections
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def baseline_path(line: str) -> Path:
    return ROOT / "scripts/oss/clippy-baselines" / f"{line}.json"


def parse(lines, ws_rel: str):
    """Distinct warned lines {(lint, file, line, text)} and the compile errors of cargo JSON output."""
    out, errors = set(), []
    for raw in lines:
        try:
            m = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if m.get("reason") != "compiler-message":
            continue
        msg = m["message"]
        if msg["level"] == "error":
            errors.append(msg.get("rendered") or msg["message"])
            continue
        if msg["level"] != "warning":
            continue
        spans = [s for s in msg["spans"] if s.get("is_primary")]
        if not spans:
            continue  # summary lines ("N warnings emitted")
        s = spans[0]
        name = s["file_name"]
        if name.startswith("/") or name.startswith(".."):
            continue  # another crate's file (a path dependency outside the sub-workspace)
        text = (s.get("text") or [{}])[0].get("text", "").strip()
        lint = (msg.get("code") or {}).get("code") or msg["message"]
        out.add((lint, f"{ws_rel}/{name}", s["line_start"], text))
    return out, errors


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def counts(warned):
    """({(lint, file, text hash): distinct lines}, {same key: (line, text) of one of them})."""
    c, where = collections.Counter(), {}
    for lint, path, line, text in sorted(warned):
        k = (lint, path, text_key(text))
        c[k] += 1
        where.setdefault(k, (line, text))
    return c, where


def clippy_output(ws: Path, features: str):
    feats = ["--features", features] if features else []
    cmd = ["cargo", "clippy", "--workspace", *feats, "--all-targets", "--message-format=json"]
    p = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
    return p.stdout.splitlines(), p.returncode, p.stderr


def to_json(c):
    rows = [{"lint": k[0], "file": k[1], "text_sha256_16": k[2], "count": n} for k, n in sorted(c.items())]
    return {"format": 2, "warnings": rows}


def from_json(d):
    if d.get("format") != 2:
        raise SystemExit(f"CLIPPY_RATCHET_FAIL baseline format {d.get('format')} (2 expected; record it again)")
    return collections.Counter({(r["lint"], r["file"], r["text_sha256_16"]): r["count"] for r in d["warnings"]})


def compare(base, cur):
    """New warnings: [(key, baseline count, current count)] where the current count is higher."""
    return [(k, base.get(k, 0), n) for k, n in sorted(cur.items()) if n > base.get(k, 0)]


def run(args) -> int:
    ws = (ROOT / args.ws).resolve()
    ws_rel = str(ws.relative_to(ROOT))
    if args.messages:
        lines, rc, err = Path(args.messages).read_text().splitlines(), 0, ""
    else:
        lines, rc, err = clippy_output(ws, args.features or "")
    warned, errors = parse(lines, ws_rel)
    if errors or rc != 0:
        print("CLIPPY_RATCHET_FAIL clippy did not build:", *errors[:5], err[-2000:], sep="\n")
        return 2
    cur, where = counts(warned)
    path = Path(args.baseline) if args.baseline else baseline_path(args.line)
    if args.cmd == "record":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(to_json(cur), indent=1, sort_keys=True) + "\n")
        print(f"CLIPPY_RATCHET_RECORDED line={args.line} warnings={sum(cur.values())} keys={len(cur)} -> {path}")
        return 0
    if not path.is_file():
        print(f"CLIPPY_RATCHET_FAIL line={args.line}: no baseline {path} (record it on a commit the line accepts)")
        return 1
    base = from_json(json.loads(path.read_text()))
    new = compare(base, cur)
    gone = sum(max(0, n - cur.get(k, 0)) for k, n in base.items())
    for (lint, f, h), b, n in new:
        line, text = where[(lint, f, h)]
        print(f"CLIPPY_RATCHET_FAIL new {lint} at {f}:{line} (baseline {b}, now {n}): {text[:160]}")
    tail = f"line={args.line} baseline={sum(base.values())} current={sum(cur.values())} gone={gone}"
    if new:
        print(f"CLIPPY_RATCHET_FAIL new={sum(n - b for _, b, n in new)} {tail}")
        return 1
    print(f"CLIPPY_RATCHET_OK {tail}")
    return 0


def self_test() -> int:
    def msg(lint, f, line, text, level="warning"):
        return json.dumps({"reason": "compiler-message", "message": {
            "level": level, "message": lint, "code": {"code": lint}, "rendered": lint,
            "spans": [{"is_primary": True, "file_name": f, "line_start": line, "text": [{"text": text}]}]}})

    a = msg("clippy::x", "e/src/a.rs", 3, "let a = 1;")
    a_test = a  # the same warning from the test build
    moved = msg("clippy::x", "e/src/a.rs", 9, "let a = 1;")
    other = msg("clippy::y", "e/src/b.rs", 1, "fn f() {}")
    foreign = msg("clippy::y", "/abs/crates/c.rs", 1, "fn g() {}")
    err = msg("E0308", "e/src/a.rs", 1, "x", level="error")
    ok = 0
    with tempfile.TemporaryDirectory(dir=None) as d:
        dd = Path(d)
        base = dd / "base.json"

        def call(cmd, lines):
            mf = dd / "m.jsonl"
            mf.write_text("\n".join(lines) + "\n")
            ns = argparse.Namespace(cmd=cmd, line="t", ws="scripts/oss", features="", baseline=str(base), messages=str(mf))
            return run(ns)

        cases = [
            ("record", [a, a_test, other, foreign], 0, "record"),
            ("check", [a, a_test, other], 0, "same warnings pass (a test build's copy counts once)"),
            ("check", [moved, other], 0, "a warned line moved within its file passes"),
            ("check", [other], 0, "a fixed warning passes"),
            ("check", [a, moved, other], 1, "a second line of the same text fails"),
            ("check", [a, other, msg("clippy::z", "e/src/a.rs", 4, "x")], 1, "a new lint fails"),
            ("check", [a, other, foreign, msg("clippy::y", "/abs/crates/d.rs", 2, "h")], 0, "files outside the workspace are not counted"),
            ("check", [a, err], 2, "a compile error is not a pass"),
        ]
        for cmd, lines, want, what in cases:
            got = call(cmd, lines)
            mark = "ok" if got == want else "WRONG"
            ok += got == want
            print(f"  {mark} rc={got} want={want}: {what}")
        (dd / "m.jsonl").write_text(a + "\n")
        missing = argparse.Namespace(cmd="check", line="t", ws="scripts/oss", features="",
                                     baseline=str(dd / "none.json"), messages=str(dd / "m.jsonl"))
        got = run(missing)
        ok += got == 1
        print(f"  {'ok' if got == 1 else 'WRONG'} rc={got} want=1: no baseline fails")
        total = len(cases) + 1
    print(f"CLIPPY_RATCHET_SELFTEST {'OK' if ok == total else 'FAIL'} {ok}/{total}")
    return 0 if ok == total else 1


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "record"])
    ap.add_argument("--line", required=True)
    ap.add_argument("--ws", required=True, help="the sub-workspace, relative to the repository root")
    ap.add_argument("--features", default="")
    ap.add_argument("--baseline")
    ap.add_argument("--messages")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
