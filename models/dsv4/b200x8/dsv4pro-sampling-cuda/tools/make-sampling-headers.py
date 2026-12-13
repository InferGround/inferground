#!/usr/bin/env python3
"""Stage the pinned upstream headers dsv4pro-sampling-cuda builds with.

`cuda/sampling.cu` includes FlashInfer 0.7.1 (0b46115d238d29ea2e92c6b9b2cb077d40fbc352)
and SGLang v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d) headers. They are fetched
at build time as two `kind = "source"` release assets (kernels.toml next to this
directory). This script rebuilds the staging tree those assets are packed from:

  1. checks that both trees are the pinned commits;
  2. runs `nvcc -M` on `cuda/sampling.cu` to list the headers it really includes
     (dependency scan only, no code generation);
  3. copies exactly those headers into STAGE/flashinfer/include/... and
     STAGE/sglang/include/...;
  4. prints the pack command (scripts/oss/release-assets.py pack, scope `common`).

Adapted from models/dsv4/b200x8/dsv4pro-serve/tools/make-sampling-headers.py (pro-serve-prep).

Usage:
  make-sampling-headers.py --flashinfer-include DIR --sglang-repo DIR --stage DIR [--nvcc PATH]

`--flashinfer-include` is a FlashInfer `include/` tree (the `flashinfer/data/include`
directory of the 0.7.1 wheel, whose `_build_meta.py` records the commit);
`--sglang-repo` is a checkout of the v0.5.22 tag.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

FLASHINFER_VERSION = "0.7.1"
FLASHINFER_COMMIT = "0b46115d238d29ea2e92c6b9b2cb077d40fbc352"
SGLANG_VERSION = "0.5.22"
SGLANG_COMMIT = "baa9befa381511cd4d56f83980951e5a45fffc6d"
SGLANG_INCLUDE = Path("python/sglang/kernels/jit/include")
CRATE = Path(__file__).resolve().parent.parent


def die(message: str) -> None:
    print(f"make-sampling-headers: {message}", file=sys.stderr)
    sys.exit(1)


def check_flashinfer(include: Path) -> None:
    meta = include.parent.parent / "_build_meta.py"
    if not meta.is_file():
        die(f"{meta} not found: cannot prove the FlashInfer commit")
    text = meta.read_text()
    version = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    commit = re.search(r'__git_(?:commit|version)__\s*=\s*"([0-9a-f]+)"', text)
    if not version or version.group(1) != FLASHINFER_VERSION or not commit or commit.group(1) != FLASHINFER_COMMIT:
        die(f"{meta} is not FlashInfer {FLASHINFER_VERSION} at {FLASHINFER_COMMIT}")


def check_sglang(repo: Path) -> None:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != SGLANG_COMMIT:
        die(f"{repo} is not SGLang v{SGLANG_VERSION} at {SGLANG_COMMIT}")


def dependencies(nvcc: str, flashinfer: Path, sglang: Path) -> list[Path]:
    result = subprocess.run(
        [nvcc, "-std=c++17", "-gencode", "arch=compute_100a,code=sm_100a", f"-I{flashinfer}", f"-I{sglang}",
         "-M", str(CRATE / "cuda/sampling.cu")],
        capture_output=True, text=True)
    if result.returncode != 0:
        die(f"nvcc -M failed:\n{result.stderr}")
    names = result.stdout.replace("\\\n", " ").split()
    return [Path(n).resolve() for n in names[1:] if n.endswith((".h", ".cuh", ".hpp", ".inc", ".inl"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flashinfer-include", type=Path, required=True)
    parser.add_argument("--sglang-repo", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    args = parser.parse_args()
    flashinfer = args.flashinfer_include.resolve()
    sglang_repo = args.sglang_repo.resolve()
    check_flashinfer(flashinfer)
    check_sglang(sglang_repo)
    sglang = sglang_repo / SGLANG_INCLUDE
    stage = args.stage.resolve()
    if stage.exists():
        die(f"{stage} exists; stage into a new directory")
    counts = {"flashinfer": 0, "sglang": 0}
    for header in dependencies(args.nvcc, flashinfer, sglang):
        for name, root in (("flashinfer", flashinfer), ("sglang", sglang)):
            if header.is_relative_to(root):
                target = stage / name / "include" / header.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(header, target)
                counts[name] += 1
    if not counts["flashinfer"] or not counts["sglang"]:
        die(f"unexpected dependency scan: {counts}")
    print(f"staged {counts['flashinfer']} FlashInfer and {counts['sglang']} SGLang headers in {stage}")
    print("pack with:")
    print(f"  python3 scripts/oss/release-assets.py pack models/dsv4/b200x8/dsv4pro-sampling-cuda/release-assets.toml "
          f"--model common --stage {stage} --out <dir> --tag assets --lock models/dsv4/b200x8/dsv4pro-sampling-cuda/kernels.toml")


if __name__ == "__main__":
    main()
