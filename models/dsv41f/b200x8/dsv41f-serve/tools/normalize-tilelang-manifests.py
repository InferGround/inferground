#!/usr/bin/env python3
"""Replace export-host paths and host names in the vendored TileLang manifests.

The manifest.json / index.json files under models/dsv41f/b200x8/vendor/TileLang/kernels
record how each kernel was exported: nvcc command lines, compile errors, the
toolchain and the export host. Those build-record fields carry absolute paths
of the export machine. Nothing reads them at build or run time (ds41f-shim's
w4a_sched test reads only `params_cu_order`), so they can be rewritten to
placeholders without touching any cubin, source or sha.

Rules:
- Only whitelisted fields change: nvcc.cmd, nvcc.obj_cmd, compile_path_error,
  host, struct_check.cu and every string under toolchain (plus fields named
  with --extra-field).
  A path or host name anywhere else is an error; nothing is rewritten then.
- Known prefixes map to fixed placeholders (PREFIXES); an unknown home path or
  host name inside a whitelisted field is an error too, never passed through.
- The files are written back with the exact serialization they already use
  (json.dumps(indent=1), ASCII, trailing newline or not; checked per file), so the
  diff is confined to the rewritten values. A second run changes nothing.
- Other files under the root (kernel.cu/.c sources the pinned cubins were built
  from) are never modified: changing them would change the cubins. Leaks in
  them are listed as UNHANDLED lines and counted, so they are not missed.
- After writing, each file is re-read and compared with the original outside
  the rewritten fields; any other difference aborts.

Usage:
  normalize-tilelang-manifests.py [--root DIR] --dry-run   field-level diff, no writes
  normalize-tilelang-manifests.py [--root DIR]             rewrite in place
  normalize-tilelang-manifests.py [--root DIR] --check     exit 1 if anything would change
  --extra-field DOTTED.PATH   also allow rewriting that field (repeatable)
  --report FILE               JSON report of every change
  --prefix OLD=PLACEHOLDER    an export-machine path prefix to replace (repeatable)
Exit status: 0 ok, 1 changes pending (--check), 2 error (nothing written).
"""
import argparse
import copy
import json
from pathlib import Path
import re
import sys

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "vendor" / "TileLang" / "kernels"

# struct_check.cu: the exported source path; only struct_check_status is read
# (ds41f-shim w5v_ops.rs), agreed with the DSV41F line on 2026-11-18.
WHITELIST = ["nvcc.cmd", "nvcc.obj_cmd", "compile_path_error", "host", "toolchain.*", "struct_check.cu"]

# The export machine's path prefixes and their placeholders, from --prefix OLD=PLACEHOLDER
# (repeatable; applied longest first, each must end at a path boundary). The vendored
# manifests already carry the placeholders (<tilelang-0.1.15-site-packages>,
# <tilelang-0.1.15-venv>, <tilelang-export>, <export-root>, <torch-2.13.0-site-packages>,
# <reference-venv>); a later export passes its own machine's prefixes.
PREFIXES = []
HOSTS = [(re.compile(r"(?<![A-Za-z0-9_-])gpu0[0-9](?![A-Za-z0-9_-])"), "<export-host>")]

# What counts as leaking. Stricter than the snapshot scanner on purpose (its
# home-path rule skips "-I/home/..." because of a look-behind): any /home,
# /Users, /data or /root tree, also JSON-escaped (\/home\/), machine names,
# and the user names of PREFIXES as bare words.
LEAK_RES = []


def set_prefixes(pairs):
    """Install the --prefix pairs and the leak patterns that follow from them (the user
    names of the prefixes count as leaks as bare words)."""
    PREFIXES[:] = sorted(pairs, key=lambda pair: -len(pair[0]))
    users = sorted({old.split("/")[2] for old, _ in PREFIXES if old.count("/") >= 2 and old.split("/")[2]})
    LEAK_RES[:] = [re.compile(r"\\?/(?:home|Users|data|root)\\?/[A-Za-z0-9_]"),
                   re.compile(r"(?<![A-Za-z0-9_-])gpu[0-9]{2}(?![A-Za-z0-9_-])")]
    if users:
        LEAK_RES.append(re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, users)) + r")(?![A-Za-z0-9_])"))


def leaks(text):
    return [m.group(0) for rx in LEAK_RES for m in rx.finditer(text)]


def rewrite(value):
    out = value
    for old, new in PREFIXES:
        out = re.sub(re.escape(old) + r"(?=$|[/\s\"':;,)])", new, out)
    for rx, new in HOSTS:
        out = rx.sub(new, out)
    return out


def allowed(path, patterns):
    for p in patterns:
        if p.endswith(".*") and (path == p[:-2] or path.startswith(p[:-1])):
            return True
        if path == p:
            return True
    return False


def strings(obj, path=""):
    """(dotted path, setter, value) for every string; list items share the parent path."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else k
            if isinstance(v, str):
                yield sub, (lambda o=obj, key=k: lambda val: o.__setitem__(key, val))(), v
            else:
                yield from strings(v, sub)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, str):
                yield path, (lambda o=obj, idx=i: lambda val: o.__setitem__(idx, val))(), v
            else:
                yield from strings(v, path)


def serialize(obj, newline):
    return json.dumps(obj, indent=1, ensure_ascii=True) + ("\n" if newline else "")


def blank_allowed(obj, patterns):
    """A copy with every whitelisted string blanked, for the outside-fields comparison."""
    out = copy.deepcopy(obj)
    for path, setter, _ in list(strings(out)):
        if allowed(path, patterns):
            setter("")
    return out


def plan(root, patterns):
    changes, errors = [], []
    files = sorted(root.rglob("*.json"))
    for f in files:
        rel = f.relative_to(root).as_posix()
        text = f.read_text()
        obj = json.loads(text)
        newline = text.endswith("\n")
        if serialize(obj, newline) != text:
            errors.append(f"{rel}: not in the indent=1 ASCII layout; refusing to re-serialize")
            continue
        new = copy.deepcopy(obj)
        fields = []
        for path, setter, value in list(strings(new)):
            found = leaks(value)
            if not found:
                continue
            if not allowed(path, patterns):
                errors.append(f"{rel}: {path} is not a whitelisted field but holds {sorted(set(found))}")
                continue
            replaced = rewrite(value)
            left = leaks(replaced)
            if left:
                errors.append(f"{rel}: {path}: no placeholder for {sorted(set(left))}")
                continue
            setter(replaced)
            fields.append(dict(field=path, old=value, new=replaced))
        if fields:
            changes.append(dict(file=rel, path=f, obj=obj, new=new, fields=fields, newline=newline))
    unhandled = []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix != ".json"):
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            found = leaks(line)
            if found:
                unhandled.append(dict(file=f.relative_to(root).as_posix(), line=n, leaks=sorted(set(found))))
    return files, changes, errors, unhandled


def show(changes):
    for c in changes:
        print(f"=== {c['file']}")
        for fld in c["fields"]:
            print(f"  {fld['field']}")
            print(f"    - {fld['old']!r}")
            print(f"    + {fld['new']!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--extra-field", action="append", default=[])
    ap.add_argument("--report", type=Path)
    ap.add_argument("--prefix", action="append", default=[], metavar="OLD=PLACEHOLDER",
                    help="an export-machine path prefix and its placeholder (repeatable)")
    args = ap.parse_args()
    pairs = [tuple(p.split("=", 1)) for p in args.prefix]
    if any(len(pair) != 2 or not pair[0].startswith("/") or not pair[1] for pair in pairs):
        ap.error("--prefix takes OLD=PLACEHOLDER with an absolute OLD")
    set_prefixes(pairs)
    patterns = WHITELIST + args.extra_field
    files, changes, errors, unhandled = plan(args.root, patterns)
    for u in unhandled:
        print(f"UNHANDLED {u['file']}:{u['line']} {u['leaks']} (not a manifest; left as is)", file=sys.stderr)
    nfields = sum(len(c["fields"]) for c in changes)
    if args.report:
        args.report.write_text(json.dumps(dict(
            root=str(args.root), whitelist=patterns, files_scanned=len(files),
            files_changed=len(changes), fields_changed=nfields, errors=errors, unhandled=unhandled,
            changes=[dict(file=c["file"], fields=c["fields"]) for c in changes]), indent=1) + "\n")
    if errors:
        for e in errors:
            print("ERROR " + e, file=sys.stderr)
        print(f"NORMALIZE_ERROR files={len(files)} errors={len(errors)}; nothing written", file=sys.stderr)
        return 2
    if args.dry_run or args.check:
        if args.dry_run:
            show(changes)
        print(f"NORMALIZE_{'DRY_RUN' if args.dry_run else 'CHECK'} files={len(files)} "
              f"files_to_change={len(changes)} fields_to_change={nfields} unhandled_lines={len(unhandled)}")
        return 1 if args.check and changes else 0
    for c in changes:
        c["path"].write_text(serialize(c["new"], c["newline"]))
    for c in changes:
        back = json.loads(c["path"].read_text())
        if blank_allowed(back, patterns) != blank_allowed(c["obj"], patterns) or leaks(c["path"].read_text()):
            print(f"NORMALIZE_VERIFY_FAIL {c['file']}", file=sys.stderr)
            return 2
    print(f"NORMALIZE_DONE files={len(files)} files_changed={len(changes)} fields_changed={nfields} "
          f"unhandled_lines={len(unhandled)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
