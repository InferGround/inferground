#!/usr/bin/env python3
"""Replay a recorded native build with relative source paths, so that a release asset whose
code or data holds host paths can be rebuilt without them (checked by compare-elf.py).

A recorded build lists every command it ran (`commands`: argv lists, or {"command": argv}).
The replay runs the same commands with three changes and nothing else:

  --subst OLD=NEW   every argument that starts with OLD (or holds it after `-I`, `-L`, `-o`,
                    `=`) gets NEW instead: the recorded source tree becomes this checkout, the
                    recorded output directory becomes --out
  --label DIR=NAME  each compiler gets -ffile-prefix-map=DIR=NAME (nvcc through -Xcompiler,
                    which also covers the preprocessing of device code), so __FILE__ strings
                    and debug paths name NAME/... instead of the host directory
  --only REGEX      replay only the commands whose output (-o) matches REGEX

Before running, every recorded input digest (`inputs`: {path: sha256}) is checked after
substitution: a source that differs from the recorded build stops the replay. Commands that
only inspect (nm, readelf) are skipped. Writes OUT/replay.json: the commands as run, their exit
codes and the sha256 of every file in OUT.

A record holds `commands` (a list of argv lists, {"command": argv} or {"args": argv}, or
{name: argv}) or a
single `command`; inputs come from `inputs` ({path: sha256}) and `sources` ([{path, sha256}],
paths relative to --source-root).

Usage: replay-build.py --record JSON --out DIR [--subst OLD=NEW]... [--label DIR=NAME]...
                       [--only REGEX] [--source-root DIR] [--cwd DIR] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

INSPECT = {"nm", "readelf", "objdump", "cuobjdump", "sha256sum"}
COMPILERS = {"cc", "gcc", "g++", "c++", "nvcc"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def substitute(arg, pairs):
    for old, new in pairs:
        if old in arg:
            arg = arg.replace(old, new)
    return arg


def output_of(argv):
    for i, a in enumerate(argv):
        if a == "-o" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("-o") and len(a) > 2 and not a.startswith("-o="):
            return a[2:]
    return ""


def with_labels(argv, labels):
    tool = Path(argv[0]).name
    if tool not in COMPILERS:
        return argv
    flags = []
    for directory, name in labels:
        flag = f"-ffile-prefix-map={directory}={name}"
        flags.append(f"-Xcompiler={flag}" if tool == "nvcc" else flag)
    return [argv[0], *flags, *argv[1:]]


def commands_of(record):
    rows = record.get("commands") or []
    if isinstance(rows, dict):   # {output name: argv}
        rows = list(rows.values())
    if not rows and isinstance(record.get("command"), list):   # one argv
        rows = [record["command"]]
    for row in rows:
        argv = (row.get("command") or row.get("args")) if isinstance(row, dict) else row
        if isinstance(argv, str):
            raise SystemExit(f"command recorded as a string, not an argv list: {argv[:80]}")
        yield list(argv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subst", action="append", default=[])
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--only")
    ap.add_argument("--source-root", type=Path, help="where relative recorded inputs live")
    ap.add_argument("--cwd", type=Path, help="directory the recorded commands ran in")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pairs = [tuple(p.split("=", 1)) for p in args.subst]
    labels = [tuple(p.split("=", 1)) for p in args.label]
    if any(len(p) != 2 for p in pairs + labels):
        raise SystemExit("--subst and --label take OLD=NEW")
    record = json.loads(args.record.read_bytes())
    problems = []
    inputs = {}
    if isinstance(record.get("inputs"), dict):
        inputs.update(record["inputs"])
    for row in record.get("sources") or []:   # [{path relative to the source tree, sha256}]
        if isinstance(row, dict) and "path" in row:
            inputs[row["path"]] = row.get("sha256")
    selected = [a for argv in commands_of(record) for a in argv
                if not args.only or re.search(args.only, output_of(argv))]
    for path, digest in inputs.items():
        if not isinstance(digest, str):
            continue
        # With --only, only the inputs a selected command names (by path or file name).
        if args.only and not any(Path(path).name in a for a in selected):
            continue
        local = substitute(path, pairs)
        if not Path(local).is_absolute():
            if args.source_root is None:
                problems.append(f"relative input {path} needs --source-root")
                continue
            local = str(args.source_root / local)
        if not Path(local).is_file():
            problems.append(f"missing input {local}")
        elif sha256(local) != digest:
            problems.append(f"input differs from the recorded build: {local}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    ran = []
    for argv in commands_of(record):
        if Path(argv[0]).name in INSPECT:
            continue
        argv = with_labels([substitute(a, pairs) for a in argv], labels)
        if args.only and not re.search(args.only, output_of(argv)):
            continue
        if args.dry_run:
            print(" ".join(argv))
            continue
        p = subprocess.run(argv, capture_output=True, text=True, cwd=args.cwd)
        ran.append({"command": argv, "exit_code": p.returncode, "stderr": p.stderr[-4000:]})
        if p.returncode != 0:
            print(p.stderr, file=sys.stderr)
            break
    if args.dry_run:
        return 0
    files = {f.relative_to(args.out).as_posix(): sha256(f) for f in sorted(args.out.rglob("*"))
             if f.is_file() and f.name != "replay.json"}
    report = {"record": str(args.record), "record_sha256": sha256(args.record), "subst": pairs,
              "labels": labels, "commands": ran, "files": files}
    (args.out / "replay.json").write_text(json.dumps(report, indent=1) + "\n")
    failed = [r for r in ran if r["exit_code"] != 0]
    print(json.dumps({"commands": len(ran), "failed": len(failed), "files": files}, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
