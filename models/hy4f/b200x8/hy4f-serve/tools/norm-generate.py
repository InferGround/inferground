#!/usr/bin/env python3
"""Generate Hy4f's norm kernel group (inferground-kernels/hy4f/norm) locally (build-time fallback).

The norm group holds three files the engine loads (hy4f-engine r5_native_qkv_norm.rs):

    libnormkernels.so  FlashInfer's CuTe DSL RMSNorm and fused add-RMSNorm, compiled for sm_100a by
                       NVIDIA's CuTe DSL compiler: 16 objects (widths 512, 2048, 6144; with and
                       without PDL; compact and strided rows; the fused add only at 6144), exported
                       through TVM-FFI and linked by the host C compiler against
                       libcute_dsl_runtime.so and libtvm_ffi.so
    libnorm.so         the row-bounded C wrapper, models/hy4f/b200x8/native/r5_flashinfer/norm.c
    manifest.json      the group's manifest (tools/norm-manifest.json, pinned here)

When the prebuilt norm release asset cannot be redistributed (its libnormkernels.so is CuTe DSL
output), the build generates the group here from the user's own copies of the compiler
(nvidia-cutlass-dsl 4.8.0 and its libraries, fetched from PyPI by the build) and of FlashInfer
0.7.1's Python sources, and refuses any output that is not byte-identical to the pinned files (the
ones every measurement of this release ran). The license texts of the asset are copied from the
repository.

No GPU and no CUDA toolkit are used: the compile runs with CUDA_VISIBLE_DEVICES="" and
CUTE_DSL_ARCH=sm_100a, torch is replaced by the few attributes FlashInfer's modules import, and
the device query FlashInfer makes is answered with the B200's opt-in shared memory per block
(227 KiB), which selects the kernel's cluster and copy configuration. The CuTe DSL objects do not
depend on the host; the link (libnormkernels.so) and the wrapper (libnorm.so) are made by the host
C compiler, so their bytes are those of the pinned toolchain (GCC 13.3.0 and GNU ld 2.42, as in
the Ubuntu 24.04 build image). Another toolchain gives other bytes, which this tool refuses: it
then says whether the objects matched (only the host link differs) or not.

usage: norm-generate.py --wheels DIR --out DIR [--work DIR] [--cc CC]
  --wheels  directory holding the pinned wheels (WHEELS below, by file name, anywhere below it:
            the build passes inferground-sources/hy4f-norm-dsl, one directory per wheel)
  --out     directory to write the group into (libnormkernels.so, libnorm.so, manifest.json,
            LICENSES/, norm-generate.json; created; existing files are replaced only by
            byte-identical ones)
  --work    scratch directory (default: a temporary directory, removed afterwards)
  --cc      the host C compiler (default: gcc)
Exit 0 with every file written and verified, otherwise non-zero with the reason.

Adapted from the DeepSeek-V4-Pro line's tools/cute-norm-generate.py (structure, wheel handling,
torch stand-in, child interpreter, byte check), the GLM-5.3 line's CPU-only norm AOT script
(capacity-build-norm-aot.py: the 16 objects, their export and the link) and Hy4f's wide-NN build
(the compile of libnorm.so), as of 2026-12-01; copied here under the model isolation rule
(record: the copy record of the Hy4f line).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
# The wheels the generation needs, as published on PyPI (file name -> sha256).
WHEELS = {
    "nvidia_cutlass_dsl-4.8.0-py3-none-any.whl":
        "24f996e0e5fa88c8b417f4893e615af135bdfdfdbdbed7e239faf36a88df711b",
    "nvidia_cutlass_dsl_libs_base-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        "5bdc80989b0fbbac3d58960057e74e2ce8676fafa76b852d9422b9c4b9b74bdd",
    "nvidia_cutlass_dsl_libs_core-4.8.0-py3-none-any.whl":
        "b32716d2ed10c185cdbbb6b5c6fca26a3113a60e6e2fe4e2f0cb15966422b621",
    "nvidia_cutlass_dsl_libs_cu13-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        "463cd7f0c452ffeeecb530a15aeb1b10cbbd2c8da6c5aa2fecf65f836258a732",
    "apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "2843f084cdc94dedacd8b257a395a2b71b8a3dc7fc99711b148bf1d161983128",
    "cuda_bindings-13.4.4-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "433efa31e33c2868621b5f6036bd3bf5de9c45c5546cb1361a5f6ff3415b8bb5",
    "cuda_pathfinder-1.8.4-py3-none-any.whl":
        "85a4e708c725d603f576042ef32781a3d1737c51e84c35fe361d2680191af65a",
    "protobuf-6.33.6-cp39-abi3-manylinux2014_x86_64.whl":
        "e9db7e292e0ab79dd108d7f1a94fe31601ce1ee3f7b79e0692043423020b0593",
    "typing_extensions-4.16.0-py3-none-any.whl":
        "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8",
    "flashinfer_python-0.7.1-py3-none-any.whl":
        "69302ed6e91314a85a4392324becc194594a782ba181646d25d5c305e1b7e8c4",
}
FLASHINFER_WHEEL = "flashinfer_python-0.7.1-py3-none-any.whl"
# FlashInfer's sources the modules import (path inside the wheel -> sha256), read from the
# FlashInfer wheel without installing it (its package __init__ needs torch and a GPU).
FLASHINFER_SOURCES = {
    "flashinfer/cute_dsl/availability.py": "39d47171f5dc1c92d73290a5dfdc7c018da7fd2bcdee498b16547e6ea08bc024",
    "flashinfer/cute_dsl/utils.py": "971faf2b712c8d973cf7b81fdb97b12d04d0fb9ff350c314981c1049b3816a25",
    "flashinfer/norm/utils.py": "3f44ac6727c58883420068bf0aa5b239b12d2e86819ad80e54bc1bc016ec881a",
    "flashinfer/norm/kernels/rmsnorm.py": "7d42251b7a880af07799b26ddcfc768857d74c617755f1bcd35623cba241f114",
    "flashinfer/norm/kernels/fused_add_rmsnorm.py": "e2ed311cf8e4fe9fea3f6aa997ac220322acc6781524b129e9ffbeb8f19c2d5e",
}
# tvm-ffi's C API header (in the apache-tvm-ffi wheel), which norm.c includes.
TVM_FFI_C_API = ("tvm_ffi/include/tvm/ffi/c_api.h", "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca")
# Repository inputs (path below the repository root -> sha256).
NORM_C = ("models/hy4f/b200x8/native/r5_flashinfer/norm.c", "440840e56e68932f1790a7e41ff57620d9e426fc1cf6120dabb8bf84d3013b21")
MANIFEST = ("models/hy4f/b200x8/hy4f-serve/tools/norm-manifest.json",
            "80e6afe2cf4474a74c8efbd8b51fd64b1ae3a3e58a8db243fc92d1c89427e3b4")
# The asset's license texts: name in LICENSES/ -> (repository path, sha256).
LICENSES = {
    "LICENSE": ("LICENSE", "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    "NOTICE": ("NOTICE", "9874e366b5e9d94882eb3904058bf73abd3583817de0c04527962024f8bfe69b"),
    "cutlass.LICENSE": ("LICENSES/cutlass.LICENSE", "80a7a18b73d41f64dd9ca881af35938f8de88b18c728703251f4c94d1299884d"),
    "tvm-ffi.LICENSE": ("LICENSES/tvm-ffi.LICENSE", "bb354d8b94589ad8817f2dff029d39a1133d217407f73679d0b0311c980e511f"),
    "tvm-ffi.NOTICE": ("LICENSES/tvm-ffi.NOTICE", "5181189219b74687e08884d813b8f98c874d0e4ba84eb7afc4bb350d22502c24"),
}
# The pinned libraries: name -> (sha256, bytes). Also in norm-manifest.json's modules (checked).
LIBRARIES = {
    "libnormkernels.so": ("4501e1f3b0fd0f2e160962448f18d210e76d30fe6d45dc10c2ce53346125f9dd", 506_080),
    "libnorm.so": ("0b0306eb421186e52f0fbe0f27a291af42baf5e94f2ea25f3b346e8d0eb2348d", 15_616),
}
# libnorm.so's compile (the wide-NN build's flags; its capacity is the manifest's capacity_rows).
CAPACITY_ROWS = 4096
CFLAGS = ["-std=c11", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-DHY4_CAPACITY_ROWS={CAPACITY_ROWS}"]
SMEM_OPTIN = 227 * 1024
TOOLCHAIN = "GCC 13.3.0 and GNU ld 2.42 (Ubuntu 24.04)"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    print(f"norm-generate: {message}", file=sys.stderr)
    raise SystemExit(1)


def repo_input(rel: str, sha: str) -> bytes:
    path = REPO / rel
    if not path.is_file():
        fail(f"{rel} is missing from the repository")
    data = path.read_bytes()
    if digest(data) != sha:
        fail(f"{rel}: sha256 {digest(data)}, expected {sha}")
    return data


def find_wheel(wheels: Path, name: str) -> Path:
    hits = sorted(p for p in wheels.rglob(name) if p.is_file())
    if len(hits) != 1:
        fail(f"{'missing' if not hits else 'more than one'} wheel {name} below {wheels}")
    return hits[0]


def install(wheels: Path, site: Path) -> dict:
    """Check every pinned wheel and unpack the compiler's into one site directory (no scripts)."""
    seen = {}
    for name, sha in WHEELS.items():
        path = find_wheel(wheels, name)
        got = digest(path.read_bytes())
        if got != sha:
            fail(f"{name}: sha256 {got}, expected {sha}")
        seen[name] = got
        if name != FLASHINFER_WHEEL:
            with zipfile.ZipFile(path) as wheel:
                wheel.extractall(site)
    return seen


def objects(manifest: dict) -> list[dict]:
    """The manifest's 16 objects, in link order, with the getter arguments each one is made with."""
    rows = manifest["objects"]
    for row in rows:
        kind = "addnorm" if row["symbol"].startswith("r5_addnorm_") else "norm"
        want = f"r5_{kind}_{row['width']}_{int(row['pdl'])}_{int(row['compact'])}"
        if row["symbol"] != want or row["file"] != want + ".o":
            fail(f"norm-manifest.json: object {row['symbol']} does not name its arguments")
    if len(rows) != 16 or len({r["symbol"] for r in rows}) != 16:
        fail("norm-manifest.json: expected 16 distinct objects")
    return rows


def compile_in_child(site: Path, sources: Path, objdir: Path, cache: Path, rows: list[dict]) -> list[str]:
    """Run the CuTe DSL compile in a fresh interpreter (only `site` and the standard library);
    returns the runtime libraries the objects link against, as the compiler names them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CUTE_DSL_", "CUTLASS_"))}
    env.update(CUDA_VISIBLE_DEVICES="", CUTE_DSL_ARCH="sm_100a", CUTE_DSL_CACHE_DIR=str(cache), CUTE_DSL_NO_CACHE="1")
    plan = objdir / "plan.json"
    plan.write_text(json.dumps([[r["symbol"], r["width"], r["pdl"], r["compact"]] for r in rows]))
    done = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--child", str(site),
                           str(sources), str(objdir)], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        fail(f"compile failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return json.loads((objdir / "runtime.json").read_text())


def child(site: str, sources: str, objdir: str) -> None:
    """The compile itself (in the child interpreter started by compile_in_child)."""
    import importlib.util
    import types
    sys.path.insert(0, site)
    import nvidia_cutlass_dsl  # what the wheel's .pth does at site initialisation
    sys.path.insert(0, os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages"))
    assert "torch" not in sys.modules
    import cutlass.cute as cute
    import tvm_ffi  # noqa: F401  (before the torch stand-in: it probes torch's dtypes when torch is loaded)
    import importlib.metadata as metadata
    if metadata.version("nvidia-cutlass-dsl") != "4.8.0" or metadata.version("apache-tvm-ffi") != "0.1.11":
        raise SystemExit("unexpected compiler versions")
    for package in ("flashinfer", "flashinfer.cute_dsl", "flashinfer.norm", "flashinfer.norm.kernels"):
        module = types.ModuleType(package)
        module.__path__ = []
        sys.modules[package] = module
    torch = types.ModuleType("torch")
    for name in ("Tensor", "dtype", "device"):
        setattr(torch, name, type(name, (), {}))
    for dtype in ("float16", "bfloat16", "float32", "float8_e4m3fn", "float8_e5m2"):
        setattr(torch, dtype, object())
    torch.cuda = types.SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda device: types.SimpleNamespace(shared_memory_per_block_optin=SMEM_OPTIN))
    sys.modules["torch"] = torch

    def load(name: str, file: str):
        spec = importlib.util.spec_from_file_location(name, os.path.join(sources, file))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("flashinfer.cute_dsl.availability", "flashinfer/cute_dsl/availability.py")
    load("flashinfer.cute_dsl.utils", "flashinfer/cute_dsl/utils.py")
    load("flashinfer.norm.utils", "flashinfer/norm/utils.py")
    rms = load("flashinfer.norm.kernels.rmsnorm", "flashinfer/norm/kernels/rmsnorm.py")
    fused = load("flashinfer.norm.kernels.fused_add_rmsnorm", "flashinfer/norm/kernels/fused_add_rmsnorm.py")
    plan = json.loads(Path(objdir, "plan.json").read_text())
    for symbol, width, pdl, compact in plan:
        getter = fused._get_compiled_fused_add_rmsnorm_kernel if symbol.startswith("r5_addnorm_") \
            else rms._get_compiled_rmsnorm_kernel
        getter("bfloat16", width, 0.0, pdl, 100, contiguous=compact).export_to_c(
            os.path.join(objdir, symbol + ".o"), function_name=symbol)
    runtime = [str(p) for p in cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)]
    Path(objdir, "runtime.json").write_text(json.dumps(runtime))


def run(command: list[str], cwd: Path) -> None:
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        fail(f"{' '.join(command[:2])} ... failed (exit {done.returncode}):\n{done.stderr[-2500:]}")


def tool_version(cc: str) -> str:
    done = subprocess.run([cc, "-dumpfullversion"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        fail(f"needs Python 3.12 (the compiler's wheels are cp312), this is {sys.version.split()[0]}")
    if shutil.which(args.cc) is None:
        fail(f"the host C compiler {args.cc} is not found")
    began = time.time()
    # Repository inputs first: a changed source or manifest refuses before anything is unpacked.
    norm_c = repo_input(*NORM_C)
    manifest_bytes = repo_input(*MANIFEST)
    licenses = {name: repo_input(rel, sha) for name, (rel, sha) in LICENSES.items()}
    manifest = json.loads(manifest_bytes)
    for name, (sha, size) in LIBRARIES.items():
        entry = manifest["modules"].get(name, {})
        if entry.get("sha256") != sha or entry.get("bytes") != size:
            fail(f"norm-manifest.json does not pin {name} as this tool does")
    if manifest.get("capacity_rows") != CAPACITY_ROWS:
        fail(f"norm-manifest.json: capacity_rows {manifest.get('capacity_rows')}, this tool builds {CAPACITY_ROWS}")
    rows = objects(manifest)
    work = (args.work or Path(tempfile.mkdtemp(prefix="hy4f-norm-"))).resolve()
    try:
        site, sources, objdir, cache, wrapper = (work / d for d in ("site", "sources", "objects", "cache", "wrapper"))
        for d in (site, sources, objdir, cache, wrapper):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        wheels = install(args.wheels, site)
        with zipfile.ZipFile(find_wheel(args.wheels, FLASHINFER_WHEEL)) as fi:
            for path, sha in FLASHINFER_SOURCES.items():
                data = fi.read(path)
                if digest(data) != sha:
                    fail(f"FlashInfer {path}: sha256 {digest(data)}, expected {sha}")
                (sources / path).parent.mkdir(parents=True, exist_ok=True)
                (sources / path).write_bytes(data)
        header = site / TVM_FFI_C_API[0]
        if not header.is_file() or digest(header.read_bytes()) != TVM_FFI_C_API[1]:
            fail(f"{TVM_FFI_C_API[0]} is not the pinned tvm-ffi C API header")

        # 1. The 16 CuTe DSL objects, each against the manifest.
        runtime = compile_in_child(site, sources, objdir, cache, rows)
        differ = [r["file"] for r in rows if digest((objdir / r["file"]).read_bytes()) != r["sha256"]]
        if differ:
            fail(f"{len(differ)} of the 16 CuTe DSL objects differ from the pinned ones: {', '.join(differ)}")
        names = sorted(Path(p).name for p in runtime)
        if names != ["libcute_dsl_runtime.so", "libtvm_ffi.so"]:
            fail(f"unexpected CuTe DSL runtime libraries {names}")

        # 2. The link, in the manifest's object order, relative to the work directory.
        run([args.cc, "-shared", "-o", "libnormkernels.so", *(f"objects/{r['file']}" for r in rows), *runtime], work)

        # 3. libnorm.so: norm.c with the adapter-style header shim, relative paths only.
        (wrapper / "norm.c").write_bytes(norm_c)
        (wrapper / "tvm_ffi_c_api.h").write_text('#include "tvm/ffi/c_api.h"\n')
        include = os.path.relpath(site / "tvm_ffi/include", wrapper)
        run([args.cc, *CFLAGS, "-I.", f"-I{include}", "-c", "norm.c", "-o", "norm.o"], wrapper)
        run([args.cc, "-shared", "wrapper/norm.o", "-o", "libnorm.so"], work)

        built = {name: (work / name).read_bytes() for name in LIBRARIES}
        wrong = [f"{n} sha256 {digest(d)} ({len(d)} bytes), expected {LIBRARIES[n][0]} ({LIBRARIES[n][1]} bytes)"
                 for n, d in built.items() if digest(d) != LIBRARIES[n][0] or len(d) != LIBRARIES[n][1]]
        if wrong:
            fail("the CuTe DSL objects are the pinned ones, but the host C compiler "
                 f"({args.cc} {tool_version(args.cc)}) gives other library bytes than the pinned toolchain, "
                 f"{TOOLCHAIN}: " + "; ".join(wrong))

        files = {**built, "manifest.json": manifest_bytes, **{f"LICENSES/{n}": d for n, d in licenses.items()}}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            target = args.out / name
            if target.exists() and target.read_bytes() != data:
                fail(f"{target} exists with other contents")
        for name, data in files.items():
            target = args.out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        report = dict(files={n: dict(sha256=digest(d), bytes=len(d)) for n, d in files.items()},
                      objects={r["file"]: r["sha256"] for r in rows}, wheels=wheels,
                      flashinfer_sources=FLASHINFER_SOURCES, arch="sm_100a", gpu=False, smem_optin=SMEM_OPTIN,
                      cc=f"{args.cc} {tool_version(args.cc)}", python=sys.version.split()[0],
                      seconds=round(time.time() - began, 1))
        (args.out / "norm-generate.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"norm-generate: OK libnormkernels.so {LIBRARIES['libnormkernels.so'][0][:16]}, "
              f"libnorm.so {LIBRARIES['libnorm.so'][0][:16]}, manifest.json {MANIFEST[1][:16]} ({report['seconds']} s)")
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
