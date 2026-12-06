#!/usr/bin/env python3
"""Map TileLang 0.1.15 JIT kernel-cache entries (kernels/<key>/device_kernel.cu) to the
CUDABinaryCache cubins (cuda-binaries/<key>/kernel.cubin) that TileLang itself compiled from them.

Recomputes tilelang/cache/cuda_binary_cache.py::make_key + binary_cache._finalize_key
(lib stamp disabled) for the option variants TileLang's tilelang_callback_cuda_compile can
produce (fast-math, ptxas register-usage-level). The key hashes the nvcc options, which contain
the absolute TileLang root the cache was produced with, so --tilelang-src must be that root.
CPU only; does not import tilelang.

Usage: cuda_binary_key.py JIT_CACHE [OUT.json] --tilelang-src DIR [--relative]
  JIT_CACHE      TileLang 0.1.15 JIT cache root (holds linux-x86_64/kernels and cuda-binaries)
  --tilelang-src TileLang 0.1.15 source root used by the JIT run (holds 3rdparty/cutlass);
                 default $TILELANG_SRC
  --relative     write cubin paths relative to JIT_CACHE and options with ${TILELANG_SRC}
"""
import argparse
import hashlib
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regen_common as rc  # noqa: E402


def options_for(tilelang_src, fast_math, reg_level):
    options = ["-std=c++20", *rc.tilelang_include_options(tilelang_src)]
    if fast_math:
        options.append("--use_fast_math")
    if reg_level is not None:
        options.append(f"--ptxas-options=--register-usage-level={reg_level}")
    return options


def make_key(code, options):
    key_data = {
        "tilelang_version": "0.1.15",
        "code_hash": hashlib.sha256(code.encode()).hexdigest(),
        "target_kind": "cuda",
        "target_arch": "100a",
        "target_code": tuple(),
        "compile_format": "cubin",
        "options": tuple(options),
    }
    return hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()


def build_map(root, tilelang_src, relative=False):
    kernels = os.path.join(root, "linux-x86_64", "kernels")
    binaries = os.path.join(root, "cuda-binaries")
    result = {}
    for key in sorted(os.listdir(kernels)):
        dev = os.path.join(kernels, key, "device_kernel.cu")
        if not os.path.exists(dev):
            continue
        code = open(dev).read()
        hits = []
        for fm, reg in itertools.product([False, True], [None, 10, 5, 0]):
            opts = options_for(tilelang_src, fm, reg)
            bkey = make_key(code, opts)
            cubin = os.path.join(binaries, bkey, "kernel.cubin")
            if os.path.exists(cubin):
                hits.append(dict(binary_key=bkey,
                                 options=rc.relativize_options(opts, tilelang_src) if relative else opts,
                                 fast_math=fm, register_usage_level=reg,
                                 cubin=os.path.relpath(cubin, root) if relative else cubin,
                                 cubin_sha256=rc.sha256_file(cubin)))
        result[key] = dict(device_kernel_sha256=hashlib.sha256(code.encode()).hexdigest(), binaries=hits)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jit_cache")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--tilelang-src", default=os.environ.get("TILELANG_SRC"))
    ap.add_argument("--relative", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if not a.tilelang_src:
        ap.error("--tilelang-src (or $TILELANG_SRC) is required: the TileLang root of the JIT run")
    result = build_map(a.jit_cache, a.tilelang_src, a.relative)
    out = json.dumps(result, indent=1)
    if a.out:
        open(a.out, "w").write(out)
    if not a.quiet:
        for k, v in result.items():
            print(k, v["device_kernel_sha256"][:16],
                  [(h["binary_key"][:16], h["fast_math"], h["register_usage_level"]) for h in v["binaries"]])


if __name__ == "__main__":
    main()
