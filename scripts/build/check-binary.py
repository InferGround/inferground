#!/usr/bin/env python3
"""Check a built inferground binary against its model's build-check.toml
(the release check after `./build.sh --profile release`; no GPU needed).

  scripts/build/check-binary.py [--check FILE] [--info] <out>/inferground

FILE defaults to the selected model's models/*/b200x8/<model>-serve/build-check.toml,
where <model> is what `inferground info --json` reports. Its [binary] table:

    [binary]
    needed = ["libdeep_gemm_cabi.so"]      # must be DT_NEEDED entries
    rpath = ["$ORIGIN/inferground-kernels/runtime/cublas/nvidia/cu13/lib"]
                                           # must be in DT_RPATH / DT_RUNPATH
    resolve_under = "inferground-kernels"    # every library ldd resolves, other
                                           # than the system ones, lies under
                                           # <exe_dir>/<this>
    system = ["libfoo.so.1"]               # more system libraries (added to
                                           # the built-in list below)
    forbid_strings = ["/home/", "/data/"]  # host paths that must not occur in
                                           # the binary (default: this list)
    allow_strings = ["/tmp/jitify2_cache"] # whole strings (the printable run
                                           # around a hit) that may contain one,
                                           # e.g. from a prebuilt third-party
                                           # library; say where each comes from
    [[binary.runpath_ok]]                  # a bundled library that may keep a
    glob = "<model>/<group>/*"             # DT_RUNPATH (path under resolve_under,
    reason = "..."                         # fnmatch); the reason is required

The binary embeds its model's build-check.toml (crates/inferground build.rs);
that text is left out of the scan, since its forbid_strings line would match
itself.

ldd runs with an empty environment (no LD_LIBRARY_PATH), so it shows what a
serving host resolves from the binary's own RPATH. A library that is not found
is a failure unless it is a system one (libcuda.so.1 is the driver's).

LD_LIBRARY_PATH must not move a library: ldd runs again with LD_LIBRARY_PATH
set to a directory of decoys (one symlink per library the first run resolved
outside the system ones), then /usr/local/cuda/lib64 when it exists, then the
--ld-library-path directories. Every library must resolve as in the first run.
The binary's DT_RPATH (not DT_RUNPATH) is what makes that hold.

With resolve_under, no ELF library under it outside runtime/ may carry a
DT_RUNPATH, unless [[binary.runpath_ok]] lists it. (runtime/ holds the pinned
upstream wheels byte for byte; several carry NVIDIA's own RUNPATH $ORIGIN,
and the LD_LIBRARY_PATH run above covers what the binary loads from them.)
The rule is there because the dependencies of such a library are looked
up in LD_LIBRARY_PATH before its RUNPATH, and the binary's RPATH is not used
for them. (ldd on a lone library cannot show this: it does not see the RPATH
of the binary that loads it.) A runpath_ok entry that matches no library is a
failure too, so an exception goes away with the reason for it. A library the
LD_LIBRARY_PATH run moves only because runpath_ok libraries need it (ld.so's
LD_DEBUG=files names who asked) is not reported again.

--info also runs `<binary> info --check` (the compiled-in capabilities against
[caps]).

Prints CHECK_BINARY_OK / CHECK_BINARY_FAIL with one line per problem.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = {
    "linux-vdso.so.1", "ld-linux-x86-64.so.2", "libc.so.6", "libm.so.6", "libdl.so.2",
    "libpthread.so.0", "librt.so.1", "libutil.so.1", "libgcc_s.so.1", "libstdc++.so.6",
    "libcuda.so.1",
}
FORBID = ["/home/", "/data/", "/tmp/", "/root/"]
SYSTEM_CUDA_LIB = Path("/usr/local/cuda/lib64")
MAX_SHOWN = 5


def readelf_dynamic(binary: Path) -> tuple[list[str], list[str]]:
    out = subprocess.run(["readelf", "-d", "-W", str(binary)], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)
    rpath: list[str] = []
    for m in re.findall(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath): \[([^\]]*)\]", out):
        rpath += [p for p in m.split(":") if p]
    return needed, rpath


def ldd(binary: Path, env: dict[str, str] | None = None) -> list[tuple[str, str | None]]:
    """(library, resolved path or None when not found)."""
    r = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, env=env or {})
    libs = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if "=>" in line:
            name, rest = (s.strip() for s in line.split("=>", 1))
            if rest.startswith("not found"):
                libs.append((name, None))
            else:
                path = rest.split(" (", 1)[0].strip()
                libs.append((name, path or None))
        elif line:
            path = line.split(" (", 1)[0].strip()
            libs.append((Path(path).name, path))
    return libs


def requesters(binary: Path, env: dict[str, str]) -> dict[str, set[str]]:
    """Library name -> the objects whose NEEDED asked for it (ld.so's LD_DEBUG=files)."""
    r = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, env={**env, "LD_DEBUG": "files"})
    out: dict[str, set[str]] = {}
    # In trace mode ld.so writes the traced program's debug lines to stdout.
    for m in re.finditer(r"file=(\S+) \[\d+\];\s+needed by (\S+) \[\d+\]", r.stdout + r.stderr):
        out.setdefault(m.group(1), set()).add(m.group(2))
    return out


def exempt(path: str, under: Path | None, globs: list[str]) -> bool:
    """`path` is a library under `under` that a runpath_ok glob lists."""
    if under is None:
        return False
    p = Path(path).resolve()
    return p.is_relative_to(under) and any(fnmatch.fnmatch(p.relative_to(under).as_posix(), g) for g in globs)


def moved_by_ld_library_path(binary: Path, resolved: dict[str, str], system: set[str], extra: list[Path],
                             under: Path | None, globs: list[str]) -> list[str]:
    """Libraries that resolve elsewhere once LD_LIBRARY_PATH is set (see the module doc).
    A library that moves only because runpath_ok libraries asked for it is left to that rule."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="check-binary-decoy-") as tmp:
        decoy = Path(tmp)
        for name, path in resolved.items():
            (decoy / name).symlink_to(path)
        dirs = [decoy] + ([SYSTEM_CUDA_LIB] if SYSTEM_CUDA_LIB.is_dir() else []) + extra
        for d in dirs:
            env = {"LD_LIBRARY_PATH": str(d)}
            moved = [(name, path) for name, path in ldd(binary, env)
                     if not (name in system or Path(name).name in system or name not in resolved)
                     and path != resolved[name]]
            asked = requesters(binary, env) if moved else {}
            for name, path in moved:
                by = asked.get(name, set())
                if by and all(exempt(b, under, globs) for b in by):
                    continue
                where = "the decoy directory" if d == decoy else str(d)
                problems.append(f"LD_LIBRARY_PATH={where}: {name} resolves to {path} instead of {resolved[name]}"
                                + (f" (needed by {', '.join(sorted(by))})" if by else ""))
    return problems


def is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def runpath_problems(under: Path, allowed: list[dict]) -> list[str]:
    """ELF libraries under `under` that carry a DT_RUNPATH and no runpath_ok entry."""
    problems: list[str] = []
    for e in allowed:
        if not isinstance(e, dict) or set(e) != {"glob", "reason"} or not str(e.get("reason", "")).strip():
            problems.append(f"build-check.toml: runpath_ok entry {e!r} needs exactly a glob and a reason")
    globs = [str(e["glob"]) for e in allowed if isinstance(e, dict) and "glob" in e]
    used: set[str] = set()
    for path in sorted(under.rglob("*.so*")):
        rel = path.relative_to(under).as_posix()
        if rel.startswith("runtime/"):
            continue  # unmodified upstream wheels (module doc)
        if path.is_symlink() or not path.is_file() or not re.search(r"\.so(\.\d+)*$", path.name) or not is_elf(path):
            continue
        out = subprocess.run(["readelf", "-d", "-W", str(path)], capture_output=True, text=True).stdout
        m = re.search(r"\(RUNPATH\)\s+Library runpath: \[([^\]]*)\]", out)
        if not m:
            continue
        hit = [g for g in globs if fnmatch.fnmatch(rel, g)]
        if hit:
            used.update(hit)
        else:
            problems.append(f"{rel} carries DT_RUNPATH [{m.group(1)}]: its dependencies follow LD_LIBRARY_PATH first")
    for g in globs:
        if g not in used:
            problems.append(f"runpath_ok glob {g!r} matches no library with a DT_RUNPATH (drop it)")
    return problems


def string_hits(binary: Path, needles: list[str], allow: set[str], skip: bytes) -> dict[str, list[str]]:
    data = binary.read_bytes()
    if skip:
        data = data.replace(skip, b"")
    hits: dict[str, list[str]] = {}
    for n in needles:
        found, start = [], 0
        nb = n.encode()
        while len(found) < 1000:
            i = data.find(nb, start)
            if i < 0:
                break
            if i > 0 and (chr(data[i - 1]).isalnum() or data[i - 1] in b"._-/"):
                start = i + 1  # inside a longer path ("src/../data/x"): not a host path
                continue
            lo, hi = i, i
            while lo > 0 and 32 <= data[lo - 1] < 127:
                lo -= 1
            while hi < len(data) and 32 <= data[hi] < 127:
                hi += 1
            text = data[lo:hi].decode("ascii", "replace")
            if text not in allow:
                found.append(text)
            start = hi
        if found:
            hits[n] = found
    return hits


def model_check_file(binary: Path) -> Path:
    r = subprocess.run([str(binary), "info", "--json"], capture_output=True, text=True,
                       env={"CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        sys.exit(f"check-binary: {binary} info --json failed:\n{r.stderr}")
    model = json.loads(r.stdout)["model"]
    found = sorted(ROOT.glob(f"models/*/b200x8/{model}-serve/build-check.toml"))
    if not found:
        sys.exit(f"check-binary: no models/*/b200x8/{model}-serve/build-check.toml (pass --check FILE)")
    return found[0]


def check(binary: Path, spec: dict, run_info: bool, spec_text: bytes = b"",
          ld_library_path: list[Path] | None = None) -> list[str]:
    problems: list[str] = []
    b = spec.get("binary", {})
    unknown = set(b) - {"needed", "rpath", "resolve_under", "system", "forbid_strings", "allow_strings",
                        "runpath_ok"}
    if unknown:
        problems.append(f"build-check.toml: unknown [binary] keys {sorted(unknown)}")
    needed, rpath = readelf_dynamic(binary)
    for lib in b.get("needed", []):
        if lib not in needed:
            problems.append(f"NEEDED lacks {lib} (has {', '.join(needed)})")
    for p in b.get("rpath", []):
        if p not in rpath:
            problems.append(f"RPATH lacks {p}")
    for p in rpath:
        if not p.startswith("$ORIGIN"):
            problems.append(f"RPATH entry {p} is not relative to $ORIGIN")
    system = SYSTEM | set(b.get("system", []))
    under = (binary.resolve().parent / b["resolve_under"]).resolve() if "resolve_under" in b else None
    resolved: dict[str, str] = {}
    for name, path in ldd(binary):
        if name in system or Path(name).name in system:
            continue
        if path is None:
            problems.append(f"ldd: {name} not found from the binary's RPATH")
            continue
        resolved[name] = path
        if under is not None and not Path(path).resolve().is_relative_to(under):
            problems.append(f"ldd: {name} resolves to {path}, outside {under}")
    globs = [str(e["glob"]) for e in b.get("runpath_ok", []) if isinstance(e, dict) and "glob" in e]
    problems += moved_by_ld_library_path(binary, resolved, system, ld_library_path or [], under, globs)
    if under is not None:
        if under.is_dir():
            problems += runpath_problems(under, b.get("runpath_ok", []))
        else:
            problems.append(f"resolve_under: {under} is not a directory")
    allow = set(b.get("allow_strings", []))
    for needle, found in string_hits(binary, b.get("forbid_strings", FORBID), allow, spec_text).items():
        shown = "; ".join(f[:160] for f in found[:MAX_SHOWN])
        problems.append(f"{len(found)} occurrence(s) of {needle!r} in the binary, e.g. {shown}")
    if run_info:
        r = subprocess.run([str(binary), "info", "--check"], capture_output=True, text=True,
                           env={"CUDA_VISIBLE_DEVICES": ""})
        if r.returncode != 0:
            problems.append(f"info --check: {(r.stderr.strip().splitlines() or ['failed'])[-1]}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("binary", type=Path)
    ap.add_argument("--check", type=Path, help="build-check.toml (default: the binary's model's)")
    ap.add_argument("--info", action="store_true", help="also run `<binary> info --check`")
    ap.add_argument("--ld-library-path", type=Path, action="append", default=[], metavar="DIR",
                    help="one more LD_LIBRARY_PATH that must not move a library (repeatable)")
    args = ap.parse_args()
    if not args.binary.is_file():
        sys.exit(f"check-binary: {args.binary} is not a file")
    path = args.check or model_check_file(args.binary)
    raw = path.read_bytes()
    spec = tomllib.loads(raw.decode("utf-8"))
    problems = check(args.binary, spec, args.info, raw, args.ld_library_path)
    print(f"check-binary: {args.binary} against {path}")
    for p in problems:
        print(f"  {p}")
    print("CHECK_BINARY_OK" if not problems else "CHECK_BINARY_FAIL")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
