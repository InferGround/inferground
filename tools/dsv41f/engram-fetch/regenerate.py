#!/usr/bin/env python3
"""Rebuild the two Engram fetch cubins that libd41f_engram_r11 loads (D41F_R11_ENGRAM_DI_FETCH=1).

Usage (Triton 3.8.0, CPU only; no GPU is touched):
  TRITON_DISABLE_LINE_INFO=1 CUDA_VISIBLE_DEVICES= python3 regenerate.py OUT_DIR

Writes OUT_DIR/DS41F_R11_NATIVE_ENGRAM_FETCH_{ALIGNED,GENERIC}_DIR/kernel.cubin and prints their
sha256. The two are `_fetch_kernel` (r11_nvl_engram.py) specialized the way Triton's launcher
specializes the DeepInfer reference's calls on this model:
  ENTRIES=24 entries per token, ROW_WORDS=32 (256-byte rows), NSF=2 SF packs, BLOCK=64;
  num_warps 4, num_stages 3, target sm_100 (warp 32);
  every pointer 16-byte aligned and rows_per_rank divisible by 16 in both;
  aligned: num_entries and sf_hidden_stride also divisible by 16; generic: neither.
Line info is disabled so the cubins carry no source path. Their SASS is the same as the cubins
the reference's own Triton cache holds (a3d322c6... aligned, 27082f94... generic; those embed
the path of the file they were compiled from); see README.md.
"""
import hashlib
import os
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r11_nvl_engram import _fetch_kernel  # noqa: E402

TRITON_VERSION = "3.8.0"
SIGNATURE = {
    "idx_ptr": "*i32", "bases_ptr": "*i64", "out_ptr": "*i64", "sf_ptr": "*i32", "out_sf_ptr": "*i32",
    "num_entries": "i32", "rows_per_rank": "i32", "sf_hidden_stride": "i32",
    "ENTRIES": "constexpr", "ROW_WORDS": "constexpr", "NSF": "constexpr", "BLOCK": "constexpr",
}
CONSTEXPRS = {"ENTRIES": 24, "ROW_WORDS": 32, "NSF": 2, "BLOCK": 64}
POINTERS = ["idx_ptr", "bases_ptr", "out_ptr", "sf_ptr", "out_sf_ptr"]
VARIANTS = {
    "DS41F_R11_NATIVE_ENGRAM_FETCH_ALIGNED_DIR": POINTERS + ["num_entries", "rows_per_rank", "sf_hidden_stride"],
    "DS41F_R11_NATIVE_ENGRAM_FETCH_GENERIC_DIR": POINTERS + ["rows_per_rank"],
}


def build(divisible):
    names = list(SIGNATURE)
    attrs = {(names.index(name),): [["tt.divisibility", 16]] for name in divisible}
    constexprs = {(names.index(name),): value for name, value in CONSTEXPRS.items()}
    source = ASTSource(fn=_fetch_kernel, signature=SIGNATURE, constexprs=constexprs, attrs=attrs)
    kernel = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                            options=dict(num_warps=4, num_stages=3))
    return kernel.asm["cubin"]


def main(out):
    if triton.__version__ != TRITON_VERSION:
        raise SystemExit(f"Triton {TRITON_VERSION} is required, found {triton.__version__}")
    if os.environ.get("TRITON_DISABLE_LINE_INFO") != "1":
        raise SystemExit("Set TRITON_DISABLE_LINE_INFO=1 so the cubins carry no source path")
    for env, divisible in VARIANTS.items():
        cubin = build(divisible)
        directory = Path(out) / env
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "kernel.cubin").write_bytes(cubin)
        print(hashlib.sha256(cubin).hexdigest(), directory / "kernel.cubin")


if __name__ == "__main__":
    main(sys.argv[1])
