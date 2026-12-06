#!/usr/bin/env python3
"""Generate the two CuTe DSL RMSNorm cubins of DeepSeek-V4-Pro locally (build-time fallback).

The B32 decode graph, the MTP verify graph and the M8192 prefill launch two cubins of
FlashInfer's CuTe DSL RMSNorm (`flashinfer.norm.kernels.rmsnorm`, the kernel SGLang's
DeepSeek-V4 `q_norm` runs), compiled for sm_100a by NVIDIA's CuTe DSL compiler:

    q_lora_rmsnorm.cubin    H = 1536, BF16, strided input, PDL   (Q-LoRA norm)
    terminal_rmsnorm.cubin  H = 7168, BF16, contiguous, PDL      (final norm before the head)

When the prebuilt cubins cannot be redistributed, the build generates them here from the
user's own copies of the compiler (nvidia-cutlass-dsl 4.8.0 and its libraries, fetched from
PyPI by the build) and of FlashInfer 0.7.2's Python sources, and refuses any output that is
not byte-identical to the pinned cubins (the ones every measurement of this release ran).

No GPU and no CUDA toolkit are used: the compile runs with CUDA_VISIBLE_DEVICES="" and
CUTE_DSL_ARCH=sm_100a, torch is replaced by the few attributes FlashInfer's module imports,
and the device query FlashInfer makes is answered with the B200's opt-in shared memory per
block (227 KiB), which selects the kernel's cluster and copy configuration.

usage: cute-norm-generate.py --wheels DIR --out DIR [--work DIR] [--site DIR]
  --wheels  directory holding the pinned wheels (WHEELS below, by file name, anywhere below it:
            the build passes inferground-sources/dsv4pro-cute-dsl, one directory per wheel)
  --site    use this already installed site directory (the same package versions) instead
            of unpacking the compiler wheels; the FlashInfer sources still come from the
            pinned FlashInfer wheel in --wheels (for checks on hosts holding no wheels)
  --out     directory to write q_lora_rmsnorm.cubin, terminal_rmsnorm.cubin and
            cute-norm-generate.json into (created; existing cubins are replaced only
            by byte-identical ones)
  --work    scratch directory (default: a temporary directory, removed afterwards)
Exit 0 with both cubins written and verified, otherwise non-zero with the reason.

Adapted from the GLM-5.3 line's CPU-only norm AOT script (capacity-build-norm-aot.py as of
November 2026: the import of FlashInfer's norm module with a torch stand-in and the
pinned source digests), copied here under the model isolation rule; the Pro widths, the
cubin output instead of TVM-FFI objects, the wheel handling and the byte check are new.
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
    "flashinfer_python-0.7.2-py3-none-any.whl":
        "770550a0aa92b2f10e6c9a1f048dd43713f0f3bb6a12710186fcf8e4e9c99bd8",
}
# FlashInfer's sources the module imports (path inside the wheel -> sha256), read from the
# FlashInfer wheel without installing it (its package __init__ needs torch and a GPU).
FLASHINFER_SOURCES = {
    "flashinfer/cute_dsl/availability.py": "39d47171f5dc1c92d73290a5dfdc7c018da7fd2bcdee498b16547e6ea08bc024",
    "flashinfer/cute_dsl/utils.py": "971faf2b712c8d973cf7b81fdb97b12d04d0fb9ff350c314981c1049b3816a25",
    "flashinfer/norm/utils.py": "3f44ac6727c58883420068bf0aa5b239b12d2e86819ad80e54bc1bc016ec881a",
    "flashinfer/norm/kernels/rmsnorm.py": "7d42251b7a880af07799b26ddcfc768857d74c617755f1bcd35623cba241f114",
}
# The pinned cubins: name -> (width, contiguous, sha256, bytes). The getter is
# _get_compiled_rmsnorm_kernel("bfloat16", width, 0.0, pdl=True, sm=100, contiguous=...).
CUBINS = {
    "q_lora_rmsnorm.cubin": (1536, False, "b880cbf5a7c530217b608ea38b2e5d040e5fb3a252a93baf47e7a72732fd583f", 19_600),
    "terminal_rmsnorm.cubin": (7168, True, "4cd0cb0fd7418cb10f530997cec9f1f901eda899ae12a92eb942a9f334273c44", None),
}
SMEM_OPTIN = 227 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    print(f"cute-norm-generate: {message}", file=sys.stderr)
    raise SystemExit(1)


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
        data = path.read_bytes()
        got = digest(data)
        if got != sha:
            fail(f"{name}: sha256 {got}, expected {sha}")
        seen[name] = got
        if name.startswith("flashinfer_python-"):
            continue
        with zipfile.ZipFile(path) as wheel:
            wheel.extractall(site)
    return seen


def compile_in_child(site: Path, sources: Path, dump: Path, cache: Path) -> None:
    """Run the compile in a fresh interpreter: only `site` and the standard library."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CUTE_DSL_", "CUTLASS_"))}
    env.update(CUDA_VISIBLE_DEVICES="", CUTE_DSL_ARCH="sm_100a", CUTE_DSL_KEEP="cubin",
               CUTE_DSL_DUMP_DIR=str(dump), CUTE_DSL_CACHE_DIR=str(cache), CUTE_DSL_NO_CACHE="1")
    child = Path(__file__).resolve()
    done = subprocess.run([sys.executable, "-I", "-S", str(child), "--child", str(site), str(sources)],
                          env=env, capture_output=True, text=True)
    if done.returncode != 0:
        fail(f"compile failed (exit {done.returncode}):\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")


def child(site: str, sources: str) -> None:
    """The compile itself (in the child interpreter started by compile_in_child)."""
    import importlib.util
    import types
    sys.path.insert(0, site)
    import nvidia_cutlass_dsl  # what the wheel's .pth does at site initialisation
    sys.path.insert(0, os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages"))
    assert "torch" not in sys.modules
    import cutlass.cute  # noqa: F401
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
    for width, contiguous, _, _ in CUBINS.values():
        rms._get_compiled_rmsnorm_kernel("bfloat16", width, 0.0, True, 100, contiguous=contiguous)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--site", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        fail(f"needs Python 3.12 (the compiler's wheels are cp312), this is {sys.version.split()[0]}")
    began = time.time()
    work = args.work or Path(tempfile.mkdtemp(prefix="cute-norm-"))
    try:
        site, sources, dump, cache = (work / d for d in ("site", "sources", "dump", "cache"))
        for d in (site, sources, dump, cache):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        if args.site is None:
            wheels = install(args.wheels, site)
        else:
            site = args.site.resolve()
            wheels = {"site": str(site)}
        flashinfer = find_wheel(args.wheels, next(n for n in WHEELS if n.startswith("flashinfer_python-")))
        if digest(flashinfer.read_bytes()) != WHEELS[flashinfer.name]:
            fail(f"{flashinfer.name}: sha256 differs from the pinned one")
        with zipfile.ZipFile(flashinfer) as fi:
            for path, sha in FLASHINFER_SOURCES.items():
                data = fi.read(path)
                if digest(data) != sha:
                    fail(f"FlashInfer {path}: sha256 {digest(data)}, expected {sha}")
                (sources / path).parent.mkdir(parents=True, exist_ok=True)
                (sources / path).write_bytes(data)
        compile_in_child(site, sources, dump, cache)
        dumped = sorted(dump.rglob("*.cubin"))
        out = {}
        for name, (width, contiguous, sha, size) in CUBINS.items():
            hits = [p for p in dumped if digest(p.read_bytes()) == sha]
            if not hits:
                fail(f"{name}: no generated cubin has sha256 {sha}; generated: "
                     + ", ".join(f"{p.name}={digest(p.read_bytes())[:16]}" for p in dumped))
            data = hits[0].read_bytes()
            if size is not None and len(data) != size:
                fail(f"{name}: {len(data)} bytes, expected {size}")
            out[name] = data
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in out.items():
            target = args.out / name
            if target.exists() and target.read_bytes() != data:
                fail(f"{target} exists with other contents")
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
        report = dict(cubins={n: dict(sha256=CUBINS[n][2], bytes=len(d), width=CUBINS[n][0], contiguous=CUBINS[n][1])
                              for n, d in out.items()},
                      wheels=wheels, flashinfer_sources=FLASHINFER_SOURCES, arch="sm_100a", gpu=False,
                      smem_optin=SMEM_OPTIN, python=sys.version.split()[0], seconds=round(time.time() - began, 1))
        (args.out / "cute-norm-generate.json").write_text(json.dumps(report, indent=1) + "\n")
        print(f"cute-norm-generate: OK {', '.join(f'{n} {CUBINS[n][2][:16]}' for n in out)} ({report['seconds']} s)")
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
