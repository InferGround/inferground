#!/usr/bin/env python3
"""Rebuild the two libraries of the prefill kernel group that Mega MoE verify changed or
added, from this repository (CPU only):

  libprefill.so                  the capacity prefill MoE layer; adds the interleaved entries
                                 (r10_silu_mul_quant_interleaved, r10_moe_prefill_interleaved,
                                 r10_moe_prefill_interleaved_on_stream)
  libactivation_interleaved.so   run_activation_interleaved, the BF16 SiLU-and-multiply of the
                                 group's libactivation.so over interleaved gate/up columns

The prefill asset ships the bytes measured on the GPU; this is the recipe they come from.
nvcc output is not byte-reproducible (internal symbol names are random per compile), so a
rebuild is checked against the shipped files with compare-elf.py: the same code function by
function (host and SASS), the same exports, and string differences only in paths.

libprefill.so follows scripts/glm53f/capacity-build-prefill.py for the serving bundle
(--input-tokens 4096 --grouped-rows 70144): the same sources, flags and capacity checks. The
TVM FFI C header comes from the repository's vendored apache-tvm-ffi
(models/glm53f/b200x8/glm53f-kvio-cuda/csrc/vendor/tvm_ffi) under its snapshot name
`tvm_ffi_c_api.h`; torch headers and the c10 libraries from an install's runtime torch group.

libactivation_interleaved.so builds native/r5_deepgemm/activation_interleaved.cu with the
flags of the release libactivation.so against SGLang v0.5.22's JIT headers: sgl_kernel/ from
the copy vendored in models/glm53f/b200x8/glm53f-kvio-cuda, csrc/elementwise/activation.cuh from
native/vendor/sglang (see its UPSTREAM.md), and the vendored tvm-ffi headers. No torch,
FlashInfer or other header is included.

Usage: build-prefill-modules.py --out DIR --torch DIR [--cuda DIR] [--compare-to DIR]
  --torch       <install>/inferground-kernels/runtime/torch (holds torch/include, torch/lib)
  --compare-to  a prefill kernel group (an install's inferground-kernels/glm53f/prefill or the
                unpacked asset): each rebuilt library is compared with its namesake there
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[5]
MODEL = REPO / "models/glm53f/b200x8"
NATIVE = MODEL / "native"
VENDOR = MODEL / "glm53f-kvio-cuda/csrc/vendor"
TVM_FFI = VENDOR / "tvm_ffi/include"
SGL_INCLUDE = VENDOR / "sglang/include"
SGL_ELEMENTWISE = NATIVE / "vendor/sglang/csrc/elementwise"
COMPARE = Path(__file__).with_name("compare-elf.py")

INPUT_TOKENS = 4096
GROUPED_ROWS = 70144
PREFILL_SOURCES = ["r5_moe/prefill_layer.c", "r5_moe/prefill_repack.c", "r5_deepgemm/contiguous.c",
                   "r5_moe/prefill_stream.cc", "r5_moe/silu_quant.cu"]
PREFILL_EXPORTS = ["r5_moe_prefill_eager", "r5_moe_prefill_eager_on_stream", "r5_moe_prefill_scatter",
                   "r5_moe_prefill_gather", "r5_deepgemm_contiguous", "r5_deepgemm_group_capacity",
                   "r5_prefill_group_capacity", "r5_prefill_token_capacity", "r10_silu_mul_quant",
                   "r10_moe_prefill_quantized_async_on_stream", "r10_quantize_rows_on_stream",
                   "r10_deepgemm_set_num_sms", "r10_dense_gemm_on_stream", "r10_deepgemm_set_pdl",
                   "r10_silu_mul_quant_interleaved", "r10_moe_prefill_interleaved",
                   "r10_moe_prefill_interleaved_on_stream"]
ACTIVATION_SOURCE = "r5_deepgemm/activation_interleaved.cu"
ACTIVATION_EXPORT = "__tvm_ffi_run_activation_interleaved"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(command, env):
    subprocess.run(command, env=env, check=True, timeout=900)
    return [str(c) for c in command]


def function_body(disassembly, name):
    return disassembly.split(f"<{name}>:", 1)[1].split("\n\n", 1)[0]


def build_prefill(out, cuda, torch, env):
    shim = out / "ffi-shim"
    shim.mkdir(parents=True, exist_ok=True)
    # The sources include the C header under its snapshot name.
    (shim / "tvm_ffi_c_api.h").write_text('#include "tvm/ffi/c_api.h"\n')
    defines = [f"-DGLM53F_CAPACITY_INPUT_TOKENS={INPUT_TOKENS}", f"-DGLM53F_CAPACITY_GROUPED_ROWS={GROUPED_ROWS}"]
    includes = [f"-I{cuda / 'include'}", f"-I{shim}", f"-I{TVM_FFI}",
                f"-I{NATIVE / 'r5_deepep'}", f"-I{NATIVE / 'r5_deepgemm'}"]
    nice = ["nice", "-n", "19"]
    objects, commands = [], []
    for name in PREFILL_SOURCES:
        source = NATIVE / name
        obj = out / (source.stem + ".o")
        if source.suffix == ".cu":
            command = [*nice, str(cuda / "bin/nvcc"), "-use_fast_math", "-O3", "-std=c++17",
                       "-gencode", "arch=compute_100a,code=sm_100a", "-Xcompiler=-fPIC", *defines,
                       "-c", str(source), "-o", str(obj)]
        elif source.suffix == ".c":
            command = [*nice, "gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC",
                       *defines, *includes, "-c", str(source), "-o", str(obj)]
        else:
            command = [*nice, "g++", "-std=c++20", "-O3", "-fPIC", "-Wno-deprecated-declarations",
                       *defines, *includes, f"-I{torch / 'torch/include'}",
                       f"-I{torch / 'torch/include/torch/csrc/api/include'}",
                       "-c", str(source), "-o", str(obj)]
        commands.append(run(command, env))
        objects.append(str(obj))
    target = out / "libprefill.so"
    commands.append(run(["g++", "-shared", *objects, f"-L{cuda / 'lib64'}", "-lcudart",
                         f"-L{torch / 'torch/lib'}", "-lc10_cuda", "-lc10", "-o", str(target)], env))
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(target)], text=True)
    missing = [name for name in PREFILL_EXPORTS if f" T {name}\n" not in exports]
    if missing:
        sys.exit(f"libprefill.so misses exports {missing}")
    disassembly = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", str(target)], text=True)
    for symbol, value in (("r5_prefill_token_capacity", INPUT_TOKENS), ("r5_prefill_group_capacity", GROUPED_ROWS),
                          ("r5_deepgemm_group_capacity", GROUPED_ROWS)):
        if f"${value:#x}," not in function_body(disassembly, symbol):
            sys.exit(f"libprefill.so: {symbol} does not return {value}")
    return target, commands, {name: sha256(NATIVE / name) for name in PREFILL_SOURCES}


def build_activation(out, cuda, env):
    target = out / "libactivation_interleaved.so"
    source = NATIVE / ACTIVATION_SOURCE
    command = ["nice", "-n", "19", str(cuda / "bin/nvcc"),
               # Source paths the objects keep (assert and source-location strings) are relative.
               f"-Xcompiler=-ffile-prefix-map={REPO}=.",
               "-std=c++20", "-O3", "--use_fast_math", "--expt-relaxed-constexpr", "--extended-lambda",
               "-DSGL_CUDA_ARCH=1000", "-gencode=arch=compute_100a,code=sm_100a", "-Xcompiler=-fPIC",
               "--shared", "-DGLM53F_CAPACITY_ROWS=1024", "-DGLM53F_CAPACITY_INPUT_TOKENS=1024",
               f"-I{cuda / 'include'}", f"-I{cuda / 'include/cccl'}", f"-I{TVM_FFI}", f"-I{SGL_INCLUDE}",
               f"-I{SGL_ELEMENTWISE}", str(source), "-o", str(target)]
    commands = [run(command, env)]
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(target)], text=True)
    if f" T {ACTIVATION_EXPORT}\n" not in exports:
        sys.exit(f"libactivation_interleaved.so misses {ACTIVATION_EXPORT}")
    inputs = {ACTIVATION_SOURCE: sha256(source),
              "vendor/sglang/csrc/elementwise/activation.cuh": sha256(SGL_ELEMENTWISE / "activation.cuh")}
    return target, commands, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--torch", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-13.0"))
    parser.add_argument("--compare-to", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    records = {}
    for name, (target, commands, inputs) in (
            ("libprefill.so", build_prefill(args.out, args.cuda, args.torch.resolve(), env)),
            ("libactivation_interleaved.so", build_activation(args.out, args.cuda, env))):
        record = {"library": target.name, "sha256": sha256(target), "bytes": target.stat().st_size,
                  "inputs": inputs, "commands": commands}
        if args.compare_to:
            report = args.out / f"compare-{target.stem}.json"
            r = subprocess.run([sys.executable, str(COMPARE), str(args.compare_to / name), str(target),
                                "--json", str(report)], capture_output=True, text=True)
            record["compare_to"] = {"official": sha256(args.compare_to / name), "rc": r.returncode,
                                    "report": report.name}
        records[name] = record
    (args.out / "provenance.json").write_text(json.dumps(records, indent=1) + "\n")
    summary = {name: {k: v for k, v in r.items() if k != "commands"} for name, r in records.items()}
    print(json.dumps(summary, indent=1))
    bad = [name for name, r in records.items() if r.get("compare_to", {}).get("rc", 0) != 0]
    if bad:
        sys.exit(f"PREFILL_MODULES_DIFFER {bad}")
    print("PREFILL_MODULES_OK" + (" (same code as --compare-to)" if args.compare_to else ""))


if __name__ == "__main__":
    main()
