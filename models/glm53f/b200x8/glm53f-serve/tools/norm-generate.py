#!/usr/bin/env python3
"""Generate GLM-5.3-Flash's norm kernel group locally (build-time fallback of the prebuilt norm asset).

The norm group (inferground-kernels/glm53f/norm) holds FlashInfer's CuTe DSL RMSNorm and fused
add + RMSNorm kernels for BF16, compiled for sm_100a by NVIDIA's CuTe DSL compiler and exported
as TVM FFI functions, plus the row-bounded C adapter the engine calls them through:

    libnormkernels.so  16 TVM FFI objects (widths 512 / 1536 / 4096, PDL on/off, compact or
                       strided; fused add + norm at 4096) linked against libcute_dsl_runtime.so
                       and libtvm_ffi.so
    libnorm.so         models/glm53f/b200x8/native/r5_flashinfer/norm.c, GLM53F_CAPACITY_ROWS=4096
    manifest.json      what the engine checks the two modules (and the CuTe runtime) against

When the prebuilt asset cannot be redistributed, the build generates the group here from the
user's own copies of the compiler (nvidia-cutlass-dsl 4.8.0 and its libraries, fetched from
PyPI by the build) and of FlashInfer 0.7.4's Python sources (the flashinfer-python source
artifact kernels.toml already pins), and refuses any object that is not byte-identical to the
pinned ones (the ones every measurement of this release ran).

No GPU and no CUDA toolkit are used: the compile runs with CUDA_VISIBLE_DEVICES="" and
CUTE_DSL_ARCH=sm_100a, torch is replaced by the few attributes FlashInfer's modules import,
and the device query FlashInfer makes is answered with the B200's opt-in shared memory per
block (227 KiB). The host C compiler (cc, default gcc) only links the objects and compiles
the adapter: with GCC 13.3 (Ubuntu 24.04, the Docker build image) both libraries come out
byte-identical to the prebuilt asset; another compiler gives other host bytes around the same
device code, which manifest.json then records (the engine checks the modules against it) and
the report flags (`identical_to_prebuilt`: false).

usage: norm-generate.py --wheels DIR --flashinfer DIR --out DIR [--work DIR] [--cc CC]
  --wheels      directory holding the pinned compiler wheels (WHEELS below, by file name,
                anywhere below it: the build passes inferground-sources/glm53f-cute-dsl)
  --flashinfer  the installed flashinfer-python 0.7.4 source artifact (inferground-sources/
                glm53f/flashinfer-python); only the six norm sources below are read
  --out         directory to write libnorm.so, libnormkernels.so, manifest.json and
                norm-generate.json into (created; existing files are replaced)
  --work        scratch directory (default: a temporary directory, removed afterwards)
  --cc          the host C compiler (default gcc)
Exit 0 with the group written and verified, otherwise non-zero with the reason.

Adapted from DeepSeek-V4-Pro's tools/cute-norm-generate.py (wheel handling, child compile)
and scripts/glm53f/capacity-build-norm-aot.py (the objects and the link), copied here under
the model isolation rule.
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
NORM_C = HERE.parents[1] / "native/r5_flashinfer/norm.c"
CAPACITY_ROWS = 4096
# The compiler wheels, as published on PyPI (file name -> sha256).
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
}
# FlashInfer 0.7.4's sources (path in the installed artifact -> sha256); norm-generate.json
# records them by these keys.
FLASHINFER_SOURCES = {
    "availability.py": ("flashinfer/cute_dsl/availability.py",
                        "3de9ab0267f99e2a3d56159c47c44f6b935b8bbff6a010d2217a733cbb3a0a15"),
    "cute_utils.py": ("flashinfer/cute_dsl/utils.py",
                      "df35130f8c8c867a440d7ff3392ac23b19c8628429a7b65177c80bd0410c75cf"),
    "fused_add_rmsnorm.py": ("flashinfer/norm/kernels/fused_add_rmsnorm.py",
                             "8519f660705e44da4feb5c8d0945fe8ecbc2d19938c6d7f4e98992680e0e0697"),
    "norm_init.py": ("flashinfer/norm/__init__.py",
                     "a9cfee06cd8e02cca5922ddd1fc8134329d8ea740adefa81ae472798d5412f87"),
    "norm_utils.py": ("flashinfer/norm/utils.py",
                      "39b30af1c8160fcb01f855fd9c7ecde5076231764b87bb100e2011781a9152cb"),
    "rmsnorm.py": ("flashinfer/norm/kernels/rmsnorm.py",
                   "837a4c785cda9cedf8ee6179a0f98f91af291847fff605188db0c81e9b392d7f"),
}
# The 16 pinned TVM FFI objects, in link order (symbol, width, pdl, compact, sha256).
OBJECTS_FILE = HERE / "norm-objects.json"
# The prebuilt asset's files (glm53f-norm-e51dd9e8914a): what a byte-identical generation gives.
PREBUILT = {
    "libnormkernels.so": "15bac4f0021584032f005e635eabef24255be2c126c8f2168ce2ff515ba024cf",
    "libnorm.so": "cd67833d918ce0233eb5acf32bce3c0751320e3ff064ec7c32a49a95cf444a8b",
    "manifest.json": "d3ca191d0e93e109ed06ecfa61e4e8c672f88170882065813ade9c260d42e2dc",
}
CUTE_RUNTIME = "nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so"
SMEM_OPTIN = 227 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fail(message: str) -> None:
    print(f"norm-generate: {message}", file=sys.stderr)
    raise SystemExit(1)


def pinned_objects() -> list[dict]:
    """The 16 objects of norm-objects.json: symbol, width, pdl, compact, sha256."""
    rows = json.loads(OBJECTS_FILE.read_text())
    if len(rows) != 16 or len({r["symbol"] for r in rows}) != 16:
        fail(f"{OBJECTS_FILE.name}: expected 16 distinct objects")
    return rows


def find_wheel(wheels: Path, name: str) -> Path:
    hits = sorted(p for p in wheels.rglob(name) if p.is_file())
    if len(hits) != 1:
        fail(f"{'missing' if not hits else 'more than one'} wheel {name} below {wheels}")
    return hits[0]


def install(wheels: Path, site: Path) -> dict:
    """Unpack every pinned wheel into one site directory, as pip would (no scripts)."""
    seen = {}
    for name, sha in WHEELS.items():
        path = find_wheel(wheels, name)
        got = digest(path.read_bytes())
        if got != sha:
            fail(f"{name}: sha256 {got}, expected {sha}")
        seen[name] = got
        with zipfile.ZipFile(path) as wheel:
            wheel.extractall(site)
    return seen


def compile_in_child(site: Path, sources: Path, objects: Path, cache: Path) -> list[str]:
    """Run the compile in a fresh interpreter: only `site` and the standard library."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CUTE_DSL_", "CUTLASS_"))}
    env.update(CUDA_VISIBLE_DEVICES="", CUTE_DSL_ARCH="sm_100a", CUTE_DSL_CACHE_DIR=str(cache),
               CUTE_DSL_NO_CACHE="1")
    done = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--child",
                           str(site), str(sources), str(objects)], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        fail(f"compile failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    return json.loads((objects / "runtime.json").read_text())


def child(site: str, sources: str, objects: str) -> None:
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

    def load(name: str, key: str):
        spec = importlib.util.spec_from_file_location(name, os.path.join(sources, key))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("flashinfer.cute_dsl.availability", "availability.py")
    load("flashinfer.cute_dsl.utils", "cute_utils.py")
    load("flashinfer.norm.utils", "norm_utils.py")
    rms = load("flashinfer.norm.kernels.rmsnorm", "rmsnorm.py")
    fused = load("flashinfer.norm.kernels.fused_add_rmsnorm", "fused_add_rmsnorm.py")
    for row in pinned_objects():
        getter = fused._get_compiled_fused_add_rmsnorm_kernel if row["symbol"].startswith("r5_addnorm_") \
            else rms._get_compiled_rmsnorm_kernel
        module = getter("bfloat16", row["width"], 0.0, row["pdl"], 100, contiguous=row["compact"])
        module.export_to_c(os.path.join(objects, row["symbol"] + ".o"), function_name=row["symbol"])
    runtime = [str(p) for p in cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)]
    Path(objects, "runtime.json").write_text(json.dumps(runtime))


def run(command: list[str], what: str) -> None:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        fail(f"{what} failed (exit {done.returncode}): {' '.join(command)}\n{done.stderr[-3000:]}")


def manifest(rows: list[dict], files: dict[str, bytes]) -> bytes:
    """manifest.json in the prebuilt asset's form (build-native-so.py key order, indent 2)."""
    modules = {
        name: {"bytes": len(data), "fnv1a64": fnv1a64(data), "sha256": digest(data)}
        for name, data in sorted(files.items())
    }
    report = {
        "arch": "sm_100a",
        "capacity_rows": CAPACITY_ROWS,
        "compiler": "nvidia-cutlass-dsl 4.8.0 cu13",
        "tvm_ffi": "0.1.11",
        "modules": modules,
        "objects": [
            {
                "symbol": r["symbol"],
                "width": r["width"],
                "pdl": r["pdl"],
                "compact": r["compact"],
                "file": r["symbol"] + ".o",
                "sha256": r["sha256"],
            }
            for r in rows
        ],
    }
    return (json.dumps(report, indent=2) + "\n").encode()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--flashinfer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        fail(f"needs Python 3.12 (the compiler's wheels are cp312), this is {sys.version.split()[0]}")
    if shutil.which(args.cc) is None:
        fail(f"host C compiler {args.cc} not found")
    began = time.time()
    rows = pinned_objects()
    work = args.work or Path(tempfile.mkdtemp(prefix="glm53f-norm-"))
    try:
        site, sources, objects, cache, shim = (work / d for d in ("site", "sources", "objects", "cache", "shim"))
        for d in (site, sources, objects, cache, shim):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        wheels = install(args.wheels, site)
        for key, (path, sha) in FLASHINFER_SOURCES.items():
            data = (args.flashinfer / path).read_bytes()
            if digest(data) != sha:
                fail(f"FlashInfer {path}: sha256 {digest(data)}, expected {sha}")
            (sources / key).write_bytes(data)
        runtime = compile_in_child(site, sources, objects, cache)
        for row in rows:
            got = digest((objects / (row["symbol"] + ".o")).read_bytes())
            if got != row["sha256"]:
                fail(f"{row['symbol']}.o: sha256 {got}, expected {row['sha256']} (the CuTe DSL output differs)")
        cute_runtime = site / CUTE_RUNTIME
        if [Path(p).name for p in runtime] != ["libcute_dsl_runtime.so", "libtvm_ffi.so"] \
                or Path(runtime[0]).resolve() != cute_runtime.resolve():
            fail(f"unexpected CuTe runtime libraries {runtime}")
        kernels = work / "libnormkernels.so"
        run([args.cc, "-shared", "-o", str(kernels), *(str(objects / (r["symbol"] + ".o")) for r in rows), *runtime],
            "linking libnormkernels.so")
        # norm.c includes the TVM FFI C header under its snapshot name.
        include = site / "tvm_ffi/include"
        shutil.copyfile(include / "tvm/ffi/c_api.h", shim / "tvm_ffi_c_api.h")
        adapter_obj, adapter = work / "norm.o", work / "libnorm.so"
        run([args.cc, "-std=c11", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror",
             f"-DGLM53F_CAPACITY_ROWS={CAPACITY_ROWS}", f"-I{shim}", f"-I{include}", "-c", str(NORM_C),
             "-o", str(adapter_obj)], "compiling norm.c")
        run([args.cc, "-shared", str(adapter_obj), "-o", str(adapter)], "linking libnorm.so")
        symbols = subprocess.run(["nm", "-D", "--defined-only", str(kernels)], capture_output=True, text=True).stdout
        missing = [r["symbol"] for r in rows if f"__tvm_ffi_{r['symbol']}" not in symbols]
        if missing:
            fail(f"libnormkernels.so does not export {missing}")
        out = {"libnormkernels.so": kernels.read_bytes(), "libnorm.so": adapter.read_bytes()}
        out["manifest.json"] = manifest(rows, {"libcute_dsl_runtime.so": cute_runtime.read_bytes(),
                                               "libnormkernels.so": out["libnormkernels.so"],
                                               "libnorm.so": out["libnorm.so"]})
        identical = {name: digest(data) == PREBUILT[name] for name, data in out.items()}
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in out.items():
            target = args.out / name
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        cc_version = subprocess.run([args.cc, "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
        report = dict(files={n: dict(sha256=digest(d), bytes=len(d)) for n, d in out.items()},
                      identical_to_prebuilt=all(identical.values()), identical=identical,
                      objects={r["symbol"]: r["sha256"] for r in rows}, wheels=wheels,
                      flashinfer_sources={k: v[1] for k, v in FLASHINFER_SOURCES.items()}, arch="sm_100a", gpu=False,
                      smem_optin=SMEM_OPTIN, cc=f"{args.cc} {cc_version}", python=sys.version.split()[0],
                      seconds=round(time.time() - began, 1))
        (args.out / "norm-generate.json").write_text(json.dumps(report, indent=1) + "\n")
        state = "byte-identical to the prebuilt asset" if report["identical_to_prebuilt"] else \
            "objects as pinned, host code linked by " + report["cc"] + " (not the prebuilt bytes)"
        print(f"norm-generate: OK 16 objects, libnormkernels.so {digest(out['libnormkernels.so'])[:16]}, "
              f"libnorm.so {digest(out['libnorm.so'])[:16]}: {state} ({report['seconds']} s)")
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
