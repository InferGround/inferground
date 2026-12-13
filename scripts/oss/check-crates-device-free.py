#!/usr/bin/env python3
"""Keep device code out of the shared crates: crates/ holds only device-independent code.

Code tied to a device (CUDA sources, nvcc invocations, an architecture default) lives in the
hardware layer of the model that uses it, models/<model>/<hw>/, so adding a hardware target
never changes the build of an existing one. In every crate under crates/ (in the internal tree,
those the public snapshot includes: the crates scripts/oss/snapshot-manifest.toml excludes are
skipped and listed), this fails on

  source    a file named *.cu, *.cuh, *.ptx or *.cubin
  nvcc      a build.rs that drives nvcc: `nvcc`, `.cuda(true)`, `-gencode` or `arch=compute_`
  arch      an architecture setting in a .rs, .toml, .py or .sh file: a *_CUDA_ARCH variable,
            or an sm_NN / compute_NN architecture name

Usage:
  check-crates-device-free.py [--root DIR]
  check-crates-device-free.py --self-test
Prints DEVICE_IN_CRATES <rule> <path>:<line> per finding, SKIP_INTERNAL <crate> per skipped
crate, then DEVICE_FREE_OK crates=N files=M or DEVICE_FREE_FAIL findings=K. Exit: 0 ok, 1 a
finding. Standard library only (Python >= 3.11 for tomllib).
"""
import argparse
import re
import sys
import tempfile
import tomllib
from pathlib import Path

DEVICE_SUFFIXES = {".cu", ".cuh", ".ptx", ".cubin"}
TEXT_SUFFIXES = {".rs", ".toml", ".py", ".sh"}
NVCC = re.compile(r"\bnvcc\b|\.cuda\(\s*true\s*\)|-gencode|arch=compute_")
ARCH = re.compile(r"\b[A-Z][A-Z0-9_]*_CUDA_ARCH\b|\b(?:sm|compute)_[0-9]{2,3}[a-z]?\b")
SKIP_DIRS = {"target", ".git"}
SELF = "scripts/oss/check-crates-device-free.py"


def internal_crates(root: Path) -> set:
    """Crates the public snapshot leaves out (none in a public tree, which has no manifest)."""
    manifest = root / "scripts/oss/snapshot-manifest.toml"
    if not manifest.is_file():
        return set()
    with manifest.open("rb") as f:
        data = tomllib.load(f)
    out = set()
    for ex in data.get("exclude", []):
        for p in ex.get("paths", []):
            parts = p.strip("/").split("/")
            if len(parts) == 2 and parts[0] == "crates":
                out.add(parts[1])
    return out


def files_of(crate: Path):
    for p in sorted(crate.rglob("*")):
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(crate).parts):
            yield p


def check(root: Path, out=print) -> int:
    crates_dir = root / "crates"
    skipped = internal_crates(root)
    findings = crates = files = 0
    for crate in sorted(d for d in crates_dir.iterdir() if d.is_dir()) if crates_dir.is_dir() else []:
        if crate.name in skipped:
            out(f"SKIP_INTERNAL crates/{crate.name}")
            continue
        crates += 1
        for p in files_of(crate):
            files += 1
            rel = p.relative_to(root).as_posix()
            if p.suffix in DEVICE_SUFFIXES:
                out(f"DEVICE_IN_CRATES source {rel}")
                findings += 1
                continue
            if p.suffix not in TEXT_SUFFIXES and p.name != "build.rs":
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if p.name == "build.rs" and NVCC.search(line):
                    out(f"DEVICE_IN_CRATES nvcc {rel}:{n}")
                    findings += 1
                if ARCH.search(line):
                    out(f"DEVICE_IN_CRATES arch {rel}:{n}")
                    findings += 1
    if findings:
        out(f"DEVICE_FREE_FAIL findings={findings}")
        return 1
    out(f"DEVICE_FREE_OK crates={crates} files={files}")
    return 0


def self_test() -> int:
    failed = 0

    def case(name, tree, want_rc, want_lines):
        nonlocal failed
        with tempfile.TemporaryDirectory(prefix="device-free-") as td:
            root = Path(td)
            for rel, body in tree.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(body)
            lines = []
            rc = check(root, out=lines.append)
            ok = rc == want_rc and all(any(w in l for l in lines) for w in want_lines)
            print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": rc={rc} {lines}"))
            failed += not ok

    clean = {"crates/a/src/lib.rs": "pub const CUDA_LIB: &str = \"libcudart.so\";\n// cuda_archs = \"100a\"\n",
             "crates/a/build.rs": "fn main() {}\n"}
    case("a device-free tree passes", clean, 0, ["DEVICE_FREE_OK crates=1 files=2"])
    case("a CUDA source fails", {**clean, "crates/a/csrc/k.cu": "__global__ void k() {}\n"}, 1,
         ["DEVICE_IN_CRATES source crates/a/csrc/k.cu"])
    case("a header fails", {**clean, "crates/a/csrc/k.cuh": "\n"}, 1, ["source crates/a/csrc/k.cuh"])
    case("nvcc in build.rs fails", {**clean, "crates/a/build.rs": "fn main() { let _ = \"nvcc\"; }\n"}, 1,
         ["DEVICE_IN_CRATES nvcc crates/a/build.rs:1"])
    case("cc's cuda mode in build.rs fails", {**clean, "crates/a/build.rs": "fn main() { b.cuda(true); }\n"}, 1,
         ["nvcc crates/a/build.rs:1"])
    case("an arch variable fails", {**clean, "crates/a/src/lib.rs": "env!(\"IG_CUDA_ARCH\");\n"}, 1,
         ["DEVICE_IN_CRATES arch crates/a/src/lib.rs:1"])
    case("an arch name fails", {**clean, "crates/a/tools/x.py": "ARCH = 'sm_100a'\n"}, 1,
         ["arch crates/a/tools/x.py:1"])
    case("a crate the snapshot excludes is skipped",
         {**clean, "crates/old/k.cu": "\n",
          "scripts/oss/snapshot-manifest.toml": "[[exclude]]\npaths = [\"crates/old/\"]\n"}, 0,
         ["SKIP_INTERNAL crates/old", "DEVICE_FREE_OK crates=1"])
    case("target/ is not looked at", {**clean, "crates/a/target/debug/k.cu": "\n"}, 0, ["DEVICE_FREE_OK"])
    print("SELFTEST_OK" if not failed else f"SELFTEST_FAIL failed={failed}")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return check(args.root.resolve())


if __name__ == "__main__":
    sys.exit(main())
