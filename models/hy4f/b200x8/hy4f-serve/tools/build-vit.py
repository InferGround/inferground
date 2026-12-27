#!/usr/bin/env python3
"""Build libhy4f_vit.so, the native library of Hy4f's vision tower, on the build host (CPU only).

libhy4f_vit.so holds the vision tower's host glue over competitor kernels: cuBLASLt BF16 GEMMs
(vit_gemm.c), CUDA runtime wrappers (vit_rt.c), FlashInfer 0.7.4's LayerNorm, RMSNorm and
gelu_and_mul kernels (vit_norm_act.cu: instantiated and launched, no device code of its own), and
the trtllm-gen packed-QKV dense context attention run through FlashInfer's own runner
(vit_fmha_fi.cu). The sources are models/hy4f/b200x8/native/p6_vit. It is not shipped: FlashInfer's
trtllm/fmha/kernelParams.h, which the attention part includes, carries an NVIDIA notice that does
not allow redistribution, so the library is compiled on the machine that builds the service, from
the flashinfer-python 0.7.4 wheel (kernels.toml, kind "source", unpacked) and the
flashinfer-cubin 0.7.4 wheel (kind "kernel"); nothing built from that header is published.

What is fixed, and what is checked:

  * inputs: the FlashInfer files the build reads, each against the wheel's own RECORD and a sha256
    pinned here (INPUTS), plus every file of the include trees the compiler searches against the
    RECORD (a tree must hold nothing the wheel does not list); the cubin against the wheel's
    checksums.txt, the metadata row and the pin;
  * paths: every path the compiler sees is relative to the work directory (site-packages/flashinfer
    and site-packages/flashinfer_cubin are symbolic links to the unpacked wheels, src/ a copy of
    the sources), so nothing depends on where the build runs; the toolkit's own headers are mapped
    to cuda/;
  * nvcc: V13.0.88, the release the device code is pinned with, else the build stops; the host
    compiler is not pinned (a GCC other than 13.3.0, the one measured, gives a warning);
  * CPU checks before the link, each must print its PASS line: vit_fmha_test.cu (FlashInfer's
    runner through the library's C ABI over stand-ins for every CUDA entry, no CUDA library
    linked), vit_fmha_cubin_check.py (the cubin's ELF metadata against the runner's parameter
    block), vit_gemm_test.c (the cuBLASLt mapping against a stand-in);
  * the library: only hy4f_vit_* exported (every symbol of libhy4f_vit.exports next to this script
    present: the ones the engine resolves), no run path, no absolute path of the build in its
    strings, and only FlashInfer's kernel templates as device functions (norm.cuh, activation.cuh,
    and lse.cuh's ComputeLSEFromMDKernel, which the runner's headers define and this attention
    never launches); `strip --strip-unneeded` drops nvcc's static symbols (named after its
    temporary files). The library holds FlashInfer's whole trtllm-gen kernel table (about 38,000
    rows of flashInferMetaInfo.h), so it is about 15 MB;
  * device code: the device digest of scripts/build/device-sections.py (the one definition of
    the device digest, device-sections.md; this script only calls it) against the pin of
    vit.device.json next to this script (written by that tool's `emit`).

Output in --out: libhy4f_vit.so; libhy4f_vit.so.json (bytes, sha256, fnv1a64 of the library, its
device digest, the toolchain, the exports and the input hashes); manifest.json (the library as
{"built": "host", "device_digest": <the pin>} and the attention cubin by its key in the
flashinfer-cubin install and its whole-file sha256, the form the engine checks; the cubin itself
is read from that install, it is not copied); LICENSES/ and NOTICE. The objects, the generated
header, the test programs and this script's log go to <work>/vit/ (never shipped), which is emptied
at the start; nothing else in --work is touched (the caller keeps its own log and state there).

Usage:
  build-vit.py --flashinfer-dir DIR --cubin-dir DIR --nvcc PATH --cxx PATH --work DIR --out DIR
               [--cuda DIR] [--device-sections PATH] [--jobs N]
    --flashinfer-dir   the unpacked flashinfer-python 0.7.4 wheel (holds flashinfer/data/)
    --cubin-dir        the unpacked flashinfer-cubin 0.7.4 wheel (holds flashinfer_cubin/cubins/)
    --nvcc, --cxx      the CUDA 13.0 nvcc and the host C++ compiler (also used for the C sources)
    --cuda             the CUDA home of that nvcc (default: CUDA_HOME, else nvcc's ../..)
    --device-sections  scripts/build/device-sections.py (default: the repository's)
Prints BUILD_VIT_OK or BUILD_VIT_FAIL <why>. Exit: 0 built, 1 a check failed, 2 usage.
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
SOURCES_DIR = REPO / "models/hy4f/b200x8/native/p6_vit"
DEVICE_JSON = HERE / "vit.device.json"
EXPORTS_FILE = HERE / "libhy4f_vit.exports"
DEVICE_SCHEMA = "inferground-native-device/2"
LIBRARY = "libhy4f_vit.so"
NVCC_RELEASE = "V13.0.88"
MEASURED_CXX = "13.3.0"
FLASHINFER = ("0.7.4", "77039051b0be921788dc2784ec41423b558878ec")
DIST_INFO = "flashinfer_python-0.7.4.dist-info"
CUBIN_HASH = "f50085594b9adcf9cbde7b8ea108c8587fa99b4c"
ARTIFACT = f"{CUBIN_HASH}/fmha/trtllm-gen/"
META_SHA = "fd21c38fd4a8992ab4e91c677fec458d10ecdecef3beb4a39247662d31648d32"
KERNEL = "fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext"
KERNEL_SHA = "0db0dd9b17b542984aa0c2ba86dcf544aa58d51cdfa13d7677a6af408722cf8a"
CUBIN_BASE = f"flashinfer_cubin/cubins/{ARTIFACT}"

# The FlashInfer files the build reads, by path inside the unpacked wheels: the headers and the
# JIT scripts of the flashinfer-python wheel (also checked against its RECORD), and the cubin set's
# metadata, checksums and the one cubin of the flashinfer-cubin wheel.
INPUTS = {
    "flashinfer/_build_meta.py": "c4306357888b3d5aec4b5946fa8fc2c8ac6bca33c02b1566fcb39831f652ebd4",
    "flashinfer/data/include/flashinfer/norm.cuh": "31156798c949ae551b3149ce22c4edf80013b324a7ac695340dd378ea9903704",
    "flashinfer/data/include/flashinfer/activation.cuh": "0e9f0bfe76e6e98be187f7a5c4f3ebaae048c5faef8772a1d947820f4e1bcaec",
    "flashinfer/data/include/flashinfer/math.cuh": "b3ddf230d450ec0d76fb0f8b636daf9d5b43a0c9884282cef5962b26be3b9d0e",
    "flashinfer/data/include/flashinfer/utils.cuh": "7252218a8a7bd890213484a7b1567dbde47aa7f87641738e1c6d34b9e32205f6",
    "flashinfer/data/include/flashinfer/vec_dtypes.cuh": "ced77dd54852bf097882e26d7c3db16554671b7fef6732e221640a007dfb10a0",
    "flashinfer/data/csrc/norm.cu": "33a537f1d2762f71702e9e02d2c289225b3339e103641295679c3163432d869e",
    "flashinfer/jit/activation.py": "e395d1891316f06e9cd67b734b06ed33bd6592788de9f6eb40e0d9ab348d2cf2",
    "flashinfer/jit/norm.py": "884f111ec573eddd5c0d4da8c40f47cc4c8730359171b0071351e0781bd5dd37",
    "flashinfer/jit/core.py": "52e45cf2e7011a426f3d4169ba34bffc81b53eea284b08d876f1589c952cb74a",
    "flashinfer/jit/cpp_ext.py": "6cc6c732ac5b1e3e2f02d45239bf9507a6343ba97d35dc6725214770c389675f",
    "flashinfer/data/include/flashinfer/trtllm/fmha/kernelParams.h": "e5e961399859e0212de31d60cf55d05e759a480e064a3444678ed38e1a5bfe11",
    "flashinfer/data/include/flashinfer/trtllm/fmha/fmhaKernels.cuh": "5bd164bcadbb1c9ff9e187113ad76796fdc0b25e40f4c6a26053a7fb14b2ffc9",
    "flashinfer/data/include/flashinfer/trtllm/fmha/fmhaRunner.cuh": "aa967bd682f840034ae01c3f7df7cc43465349ac4fde6511b2d7dc7f6661f12e",
    "flashinfer/data/include/flashinfer/trtllm/fmha/fmhaRunnerParams.h": "6a2e87bbfb0c03aa5420e5611b6877670bb39416f6a4e2c2ad8f7291935d6e0c",
    f"{DIST_INFO}/licenses/LICENSE": "cb67c224f503e0a063908950b12f89a7280c6e527dcffac972aa114e4bf3c5de",
}
CUBIN_INPUTS = {
    f"{CUBIN_BASE}include/flashInferMetaInfo.h": META_SHA,
    f"{CUBIN_BASE}checksums.txt": "f53552f4c10c58b222162cd56f62eda24ae967aed88a955ea6b07be7416cbddc",
    f"{CUBIN_BASE}{KERNEL}.cubin": KERNEL_SHA,
}
# The include trees the compiler searches inside the flashinfer-python wheel: every file in them is
# checked against the RECORD.
TREES = ["flashinfer/data/include", "flashinfer/data/cccl/cub", "flashinfer/data/cccl/libcudacxx/include",
         "flashinfer/data/cccl/thrust", "flashinfer/data/cutlass/include", "flashinfer/data/cutlass/tools/util/include",
         "flashinfer/data/spdlog/include"]

# FlashInfer 0.7.4's JIT flags (jit/core.py gen_jit_spec, jit/cpp_ext.py for the sm100a target).
JIT_CUDA_FLAGS = ["--compiler-options=-fPIC", "--expt-relaxed-constexpr", "-static-global-template-stub=false",
                  "-gencode=arch=compute_100a,code=sm_100a", "-DFLASHINFER_ENABLE_FP8_E8M0",
                  "-DFLASHINFER_ENABLE_FP4_E2M1", "-std=c++17", "--threads=1", "-use_fast_math",
                  "-Xfatbin=-compress-all", "--compress-mode=size", "-DFLASHINFER_ENABLE_F16",
                  "-DFLASHINFER_ENABLE_BF16", "-DFLASHINFER_ENABLE_FP8_E4M3", "-DFLASHINFER_ENABLE_FP8_E5M2",
                  "-DNDEBUG", "-O3"]
NORM_MODULE_FLAGS = ["-DENABLE_BF16", "-DENABLE_FP8"]  # jit/norm.py gen_norm_module
FMHA_DEFINES = [f'-DTLLM_GEN_FMHA_CUBIN_PATH="{ARTIFACT}"', f'-DTLLM_GEN_FMHA_METAINFO_HASH="{META_SHA}"']
C_FLAGS = ["-x", "c", "-std=c11", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror"]
GELU_HEADER = "hy4f_vit_flashinfer_gelu.inc"

# The sources copied into the work directory, and the library's objects in link order:
# (object, source, kind, what).
SOURCE_FILES = ["vit_fmha.h", "vit_fmha_fi.h", "vit_fmha_fi.cu", "vit_norm_act.h", "vit_norm_act.cu", "vit_rt.h",
                "vit_rt.c", "vit_gemm.h", "vit_gemm.c", "vit_fmha_test.cu", "vit_fmha_cubin_check.py",
                "vit_gemm_test.c"]
OBJECTS = [
    ("vit_fmha_fi.o", "vit_fmha_fi.cu", "nvcc-fmha", "the attention through FlashInfer's runner"),
    ("vit_norm.cuda.o", "vit_norm_act.cu", "nvcc-norm", "FlashInfer LayerNorm and RMSNorm (the norm module's flags)"),
    ("vit_act.cuda.o", "vit_norm_act.cu", "nvcc-act", "FlashInfer gelu_and_mul (the gelu_and_mul module's flags)"),
    ("vit_rt.o", "vit_rt.c", "c", "CUDA runtime wrappers"),
    ("vit_gemm.o", "vit_gemm.c", "c", "cuBLASLt BF16 GEMMs"),
]
# The device functions the library may hold: FlashInfer's kernel templates (norm.cuh, activation.cuh,
# and lse.cuh's kernel, which fmhaKernels.cuh pulls in).
DEVICE_FUNCTIONS = re.compile(r"generalLayerNorm|RMSNormKernel|act_and_mul_split_kernel|act_and_mul_kernel|ComputeLSEFromMD")
TESTS = {"vit_fmha_test": r"^HY4F_VIT_FMHA_CHECK PASS", "vit_fmha_cubin_check": r"^VIT_FMHA_CUBIN_CHECK PASS",
         "vit_gemm_test": r"^HY4F_VIT_GEMM_ABI PASS"}
CUDA_LIBRARIES = re.compile(r"lib(cuda|cudart|cublas|cublasLt|nvrtc)\.so")


class Failed(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def entry(path):
    data = Path(path).read_bytes()
    return {"bytes": len(data), "fnv1a64": fnv1a64(data), "sha256": hashlib.sha256(data).hexdigest()}


def run(argv, log, cwd, timeout=7200):
    """One step; its command, status and output go to the log. Raises Failed on a nonzero exit."""
    argv = [str(a) for a in argv]
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    with open(log, "a") as f:
        f.write("$ " + " ".join(argv) + f"\n# rc={done.returncode}\n{done.stdout}{done.stderr}\n")
    if done.returncode:
        raise Failed(f"{Path(argv[0]).name} rc={done.returncode}: {(done.stderr or done.stdout)[-3000:]}")
    return done


def version_line(tool):
    out = subprocess.run([str(tool), "--version"], capture_output=True, text=True).stdout
    return out


def record_hashes(dist_info):
    """{path: sha256 hex} of the wheel's RECORD (urlsafe base64 without padding there)."""
    out = {}
    with open(dist_info / "RECORD", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].startswith("sha256="):
                raw = base64.urlsafe_b64decode(row[1][7:] + "=" * (-len(row[1][7:]) % 4))
                out[row[0]] = raw.hex()
    return out


def check_inputs(fi_dir, cubin_dir):
    """The pinned files and the include trees against the wheel's RECORD and the pins; returns the
    input hashes."""
    if not (fi_dir / DIST_INFO / "RECORD").is_file():
        raise Failed(f"{fi_dir} holds no {DIST_INFO}/RECORD: not the unpacked flashinfer-python {FLASHINFER[0]} wheel")
    record = record_hashes(fi_dir / DIST_INFO)
    if len(record) < 1000:
        raise Failed(f"{fi_dir / DIST_INFO}/RECORD lists {len(record)} files: not the flashinfer-python wheel")
    bad, hashes = [], {}
    for rel, want in INPUTS.items():
        path = fi_dir / rel
        got = sha256(path) if path.is_file() else None
        hashes[rel] = got
        if got is None or got != want or record.get(rel) != got:
            bad.append(f"{rel} (sha256 {got and got[:16]}, pinned {want[:16]}, RECORD {(record.get(rel) or '-')[:16]})")
    meta = (fi_dir / "flashinfer/_build_meta.py").read_text()
    if f'__version__ = "{FLASHINFER[0]}"' not in meta or f'__git_commit__ = "{FLASHINFER[1]}"' not in meta:
        bad.append("flashinfer/_build_meta.py (not FlashInfer 0.7.4 at the pinned commit)")
    checked = 0
    for tree in TREES:
        root = fi_dir / tree
        if not root.is_dir():
            bad.append(f"{tree} (missing)")
            continue
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                bad.append(f"{path.relative_to(fi_dir)} (a symbolic link)")
            elif path.is_file():
                rel = path.relative_to(fi_dir).as_posix()
                if record.get(rel) != sha256(path):
                    bad.append(f"{rel} (not as the wheel's RECORD lists it)")
                checked += 1
    for rel, want in CUBIN_INPUTS.items():
        path = cubin_dir / rel
        got = sha256(path) if path.is_file() else None
        hashes[rel] = got
        if got != want:
            bad.append(f"{rel} (sha256 {got and got[:16]}, pinned {want[:16]})")
    if bad:
        raise Failed(f"inputs differ from the pinned wheels: {bad[:12]}{' ...' if len(bad) > 12 else ''}")
    # The cubin's own entries: checksums.txt and the metadata row name the same sha256.
    base = cubin_dir / CUBIN_BASE
    listed = [l.split()[0] for l in (base / "checksums.txt").read_text().splitlines()
              if len(l.split()) == 2 and l.split()[1] == f"{KERNEL}.cubin"]
    rows = [l for l in (base / "include/flashInferMetaInfo.h").read_text().splitlines() if f'"{KERNEL}"' in l]
    if listed != [KERNEL_SHA] or len(rows) != 1 or re.findall(r'"([0-9a-f]{64})"', rows[0]) != [KERNEL_SHA]:
        raise Failed(f"the cubin {KERNEL}: checksums.txt {listed}, metadata rows {len(rows)}")
    return hashes, checked


def extract_strings(path):
    """gelu_def_cu_str of jit/activation.py (Python ast; nothing of FlashInfer is imported)."""
    import ast
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "gelu_def_cu_str"):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return node.value.value, node.lineno, node.end_lineno
    raise Failed("jit/activation.py has no string constant gelu_def_cu_str")


def needed(path):
    out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True).stdout
    return (re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out),
            re.findall(r"\((?:RUNPATH|RPATH)\)\s+\S+.*\[([^\]]*)\]", out))


def elf_function_names(data):
    """Names of the STT_FUNC symbols of an ELF64 little-endian image (its .symtab)."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise Failed("a device image is not a little-endian ELF64 file")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names = []
    for _, typ, _, _, off, size, link, _, _, entsize in sections:
        if typ != 2 or not entsize:  # SHT_SYMTAB
            continue
        stroff = sections[link][4]
        for i in range(size // entsize):
            st_name, st_info = struct.unpack_from("<IB", data, off + i * entsize)
            if st_info & 0xF == 2:  # STT_FUNC
                end = data.index(b"\0", stroff + st_name)
                names.append(data[stroff + st_name:end].decode("utf-8", "replace"))
    return names


def required_exports():
    """The symbols of libhy4f_vit.exports (one per line, # comments): those the engine resolves."""
    names = [l.strip() for l in EXPORTS_FILE.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if not names or len(set(names)) != len(names) or not all(n.startswith("hy4f_vit_") for n in names):
        raise Failed(f"{EXPORTS_FILE.name} must list distinct hy4f_vit_* symbols")
    return names


def device_digest(tool, cuobjdump, lib):
    """The device digest of `lib` as scripts/build/device-sections.py defines it (device-sections.md:
    the one definition; this script does not compute digests itself).
    TODO: call the tool in-process once scripts/build/ offers it as a module; until then one
    subprocess per library."""
    if not tool or not Path(tool).is_file():
        raise Failed(f"{tool} is missing (scripts/build/device-sections.py; set --device-sections)")
    done = subprocess.run([sys.executable, "-I", str(tool), "digest", "--cuobjdump", str(cuobjdump), str(lib)],
                          capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if done.returncode:
        raise Failed(f"device-sections.py digest: {(done.stderr or done.stdout)[-1500:]}")
    fields = done.stdout.split()
    if not fields or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
        raise Failed(f"device-sections.py digest printed no digest: {done.stdout[-500:]}")
    return fields[0]


def pinned_digest():
    """The pinned device digest of libhy4f_vit.so (vit.device.json, written by device-sections.py emit);
    None while nothing is pinned (the build then reports its digest and the manifest names none)."""
    if not DEVICE_JSON.is_file():
        return None
    pin = json.loads(DEVICE_JSON.read_text())
    if pin.get("schema") != DEVICE_SCHEMA:
        raise Failed(f"{DEVICE_JSON.name}: schema must be {DEVICE_SCHEMA}")
    if pin.get("nvcc") != NVCC_RELEASE.lstrip("V"):
        raise Failed(f"{DEVICE_JSON.name} was made with nvcc {pin.get('nvcc')}, this build pins {NVCC_RELEASE}")
    digest = pin.get("files", {}).get(LIBRARY, {}).get("device_digest")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise Failed(f"{DEVICE_JSON.name} has no device_digest for {LIBRARY}")
    return digest


def build(a):
    cuda = Path(a.cuda or os.environ.get("CUDA_HOME") or Path(os.path.realpath(a.nvcc)).parent.parent).resolve()
    cuobjdump = cuda / "bin/cuobjdump"
    for tool, what in ((cuobjdump, "cuobjdump of the CUDA toolkit"), (cuda / "include/cuda.h", "the toolkit's headers")):
        if not Path(tool).exists():
            raise Failed(f"{tool} is missing ({what}; set --cuda or CUDA_HOME)")
    for tool in ("strip", "nm", "readelf", "strings"):
        if shutil.which(tool) is None:
            raise Failed(f"{tool} not found (binutils)")
    nvcc_text = version_line(a.nvcc)
    if NVCC_RELEASE not in nvcc_text.replace(",", " ").split():
        raise Failed(f"nvcc must be {NVCC_RELEASE}, got: {(nvcc_text.strip().splitlines() or ['(no output)'])[-1]}")
    cxx_line = (version_line(a.cxx).strip().splitlines() or [""])[0]
    cxx_version = subprocess.run([str(a.cxx), "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
    if cxx_version != MEASURED_CXX:
        print(f"BUILD_VIT_WARNING the host compiler is version {cxx_version or 'unknown'} ({cxx_line}), the build was "
              f"measured with GCC {MEASURED_CXX}: host code may differ; device code is checked", flush=True)
    wanted_exports = required_exports()
    fi_dir, cubin_dir = a.flashinfer_dir.resolve(), a.cubin_dir.resolve()
    inputs, tree_files = check_inputs(fi_dir, cubin_dir)

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise Failed(f"{out} is not empty")
    # Only this script's own subdirectory is emptied: the caller may keep its log in --work.
    work = a.work.resolve() / "vit"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log = work / "build.log"
    (work / "site-packages").mkdir()
    (work / "site-packages/flashinfer").symlink_to(fi_dir / "flashinfer")
    (work / "site-packages/flashinfer_cubin").symlink_to(cubin_dir / "flashinfer_cubin")
    (work / "src").mkdir()
    sources = {}
    for name in SOURCE_FILES:
        shutil.copy2(SOURCES_DIR / name, work / "src" / name)
        sources[f"models/hy4f/b200x8/native/p6_vit/{name}"] = sha256(work / "src" / name)
    for sub in ("gen", "obj", "tests", "device"):
        (work / sub).mkdir()
    gelu, gelu_first, gelu_last = extract_strings(fi_dir / "flashinfer/jit/activation.py")
    (work / "gen" / GELU_HEADER).write_text(gelu)
    gelu_sha = sha256(work / "gen" / GELU_HEADER)

    d = "site-packages/flashinfer/data"
    includes = [f"-I{d}/cccl/cub", f"-I{d}/cccl/libcudacxx/include", f"-I{d}/cccl/thrust", "-isystem", f"{cuda}/include",
                "-isystem", f"{d}/include", "-isystem", f"{d}/cutlass/include", "-isystem",
                f"{d}/cutlass/tools/util/include", "-isystem", f"{d}/spdlog/include"]
    meta_include = f"-Isite-packages/{CUBIN_BASE}include"
    maps = [f"-Xcompiler=-ffile-prefix-map={cuda}=cuda"]
    nvcc = [str(a.nvcc), "-ccbin", str(a.cxx)]
    identity = f"flashinfer {FLASHINFER[0]} {FLASHINFER[1]}"
    commands = []
    for obj, src, kind, what in OBJECTS:
        if kind == "c":
            argv = [a.cxx, *C_FLAGS, f"-ffile-prefix-map={cuda}=cuda", f"-I{cuda}/include", "-Isrc", "-c", f"src/{src}",
                    "-o", f"obj/{obj}"]
        else:
            part = {"nvcc-norm": ["-DHY4F_VIT_PART_NORM", *NORM_MODULE_FLAGS],
                    "nvcc-act": ["-DHY4F_VIT_PART_ACT", "-Igen", f'-DHY4F_VIT_GELU_DEF="{GELU_HEADER}"',
                                 f'-DHY4F_VIT_GELU_DEF_SHA256="{gelu_sha}"', f'-DHY4F_VIT_FLASHINFER_IDENTITY="{identity}"'],
                    "nvcc-fmha": [meta_include, *FMHA_DEFINES]}[kind]
            argv = [*nvcc, *includes, *JIT_CUDA_FLAGS, *part, *maps, "-Isrc", "-c", f"src/{src}", "-o", f"obj/{obj}"]
        commands.append((obj, src, kind, what, argv))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run, c[4], log, work) for c in commands]):
            f.result()

    # CPU checks before the link.
    tests = {}
    t = "tests"
    steps = [[*nvcc, *includes, *JIT_CUDA_FLAGS, meta_include, *FMHA_DEFINES, *maps, "-Isrc", "-c", "src/vit_fmha_test.cu",
              "-o", f"{t}/vit_fmha_test.o"],
             [a.cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{cuda}/include", "-x", "c++",
              "-DHY4F_VIT_FMHA_TEST_REGISTRATION", "-c", "src/vit_fmha_test.cu", "-o", f"{t}/vit_fmha_test_registration.o"],
             [*nvcc, "-cudart", "none", f"{t}/vit_fmha_test.o", f"{t}/vit_fmha_test_registration.o", "obj/vit_fmha_fi.o",
              "-o", f"{t}/vit_fmha_test"],
             [a.cxx, "-x", "c", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{cuda}/include", "-Isrc",
              "src/vit_gemm_test.c", "-o", f"{t}/vit_gemm_test"]]
    for step in steps:
        run(step, log, work)
    for prog in ("vit_fmha_test", "vit_gemm_test"):
        libs, paths = needed(work / t / prog)
        if any(CUDA_LIBRARIES.search(l) for l in libs) or paths:
            raise Failed(f"{prog} links a CUDA library or a run path: {libs} {paths}")
    cubin_rel = f"site-packages/{CUBIN_BASE}{KERNEL}.cubin"
    outputs = {
        "vit_fmha_test": run([f"{t}/vit_fmha_test", "--cubin", cubin_rel, "--layout"], log, work).stdout,
    }
    layout = [l[len("LAYOUT "):] for l in outputs["vit_fmha_test"].splitlines() if l.startswith("LAYOUT ")]
    if len(layout) != 1:
        raise Failed("vit_fmha_test printed no LAYOUT line")
    (work / t / "layout.json").write_text(layout[0] + "\n")
    outputs["vit_fmha_cubin_check"] = run(
        [sys.executable, "-I", "src/vit_fmha_cubin_check.py", "--cubin", cubin_rel, "--metainfo",
         f"site-packages/{CUBIN_BASE}include/flashInferMetaInfo.h", "--checksums", f"site-packages/{CUBIN_BASE}checksums.txt",
         "--layout", f"{t}/layout.json", "--cuobjdump", cuobjdump, "--json", f"{t}/cubin_check.json"], log, work).stdout
    outputs["vit_gemm_test"] = run([f"{t}/vit_gemm_test"], log, work).stdout
    for name, pattern in TESTS.items():
        lines = [l for l in outputs[name].splitlines() if re.match(pattern, l)]
        if not lines:
            raise Failed(f"{name} printed no PASS line: {outputs[name][-1500:]}")
        tests[name] = lines[-1]
        print(f"BUILD_VIT_TEST {name} {lines[-1]}", flush=True)

    # Link under the final name (cuobjdump names the device ELFs after it), strip, check.
    (work / "exports.map").write_text("{\n  global: hy4f_vit_*;\n  local: *;\n};\n")
    link = [a.cxx, *[f"obj/{o[0]}" for o in OBJECTS], "-shared", "-Wl,-z,defs", "-Wl,--as-needed",
            "-Wl,--version-script=exports.map", f"-L{cuda}/lib64", f"-L{cuda}/lib64/stubs", "-lcudart", "-lcuda",
            "-lcublasLt", "-o", LIBRARY]
    run(link, log, work)
    run(["strip", "--strip-unneeded", LIBRARY], log, work)
    library = work / LIBRARY
    libs_needed, run_paths = needed(library)
    if run_paths:
        raise Failed(f"the library carries a run path: {run_paths}")
    exports = sorted(subprocess.run(["nm", "-D", "--defined-only", "--format=just-symbols", str(library)],
                                    capture_output=True, text=True, check=True).stdout.split())
    missing = sorted(set(wanted_exports) - set(exports))
    stray = [s for s in exports if not s.startswith("hy4f_vit_")]
    if missing or stray:
        raise Failed(f"exports: missing {missing}, not hy4f_vit_* {stray}")
    strings = subprocess.run(["strings", "-a", "-n", "6", str(library)], capture_output=True, text=True).stdout
    roots = {str(work), str(fi_dir), str(cubin_dir), str(REPO), str(Path.home())}
    hits = sorted({s for s in strings.splitlines() for r in roots if r and r in s})
    if hits:
        raise Failed(f"absolute build paths in the library: {hits[:5]}")
    run([cuobjdump, "--extract-elf", "all", f"../{LIBRARY}"], log, work / "device")
    elves = sorted(p for p in (work / "device").iterdir() if p.suffix == ".cubin")
    if not elves:
        raise Failed("cuobjdump found no device code in the library")
    foreign = sorted({n for p in elves for n in elf_function_names(p.read_bytes()) if not DEVICE_FUNCTIONS.search(n)})
    if foreign:
        raise Failed(f"device functions that are not FlashInfer's kernel templates: {foreign[:5]}")

    digest = device_digest(a.device_sections, cuobjdump, library)
    pin = pinned_digest()
    if pin is not None and digest != pin:
        raise Failed(f"the device code differs from the pinned build ({DEVICE_JSON.name}): digest {digest}, pinned {pin}")
    elif pin is None:
        print(f"BUILD_VIT_NOTE nothing pinned yet ({DEVICE_JSON.name} absent); this build's device digest is {digest}",
              flush=True)

    # Outputs, each through a .part file.
    blob = library.read_bytes()
    record = {"module": LIBRARY, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "fnv1a64": fnv1a64(blob),
              "device_digest": digest, "device_digest_pinned": pin, "nvcc": NVCC_RELEASE,
              "cxx": cxx_line, "cxx_version": cxx_version, "exports": exports, "needed": libs_needed, "inputs": inputs,
              "include_tree_files_checked": tree_files, "sources": sources,
              "generated": {GELU_HEADER: {"sha256": gelu_sha,
                                          "from": f"flashinfer/jit/activation.py:{gelu_first}-{gelu_last} gelu_def_cu_str"}},
              "tests": tests, "host_code": "not pinned: another host compiler gives other host bytes",
              "flashinfer": {"version": FLASHINFER[0], "commit": FLASHINFER[1]},
              "builder": "models/hy4f/b200x8/hy4f-serve/tools/build-vit.py"}
    cubin = cubin_dir / CUBIN_BASE / f"{KERNEL}.cubin"
    manifest = {"group": "vit", "arch": "sm_100a", "flashinfer": FLASHINFER[0],
                "modules": {LIBRARY: {"built": "host", "device_digest": pin}},
                "cubins": [{"key": f"{ARTIFACT}{KERNEL}.cubin", "function": KERNEL, **entry(cubin)}]}
    notice = ("Hy4f vision-tower native library (libhy4f_vit.so), built on this machine.\n\n"
              "It contains, compiled from FlashInfer " + FLASHINFER[0] + " (commit " + FLASHINFER[1] + ", Apache-2.0,\n"
              "LICENSES/flashinfer.LICENSE) as the flashinfer-python wheel ships it, unmodified: the device code of the\n"
              "LayerNorm, RMSNorm and gelu_and_mul kernels (include/flashinfer/norm.cuh, activation.cuh, the gelu\n"
              "definition of jit/activation.py) and FlashInfer's trtllm-gen FMHA runner (include/flashinfer/trtllm/fmha/),\n"
              "whose kernelParams.h carries an NVIDIA notice that does not grant redistribution: this library is\n"
              "therefore built where it runs and not distributed.\n\n"
              "The attention kernel it runs, " + KERNEL + ",\n"
              "is an NVIDIA trtllm-gen binary of the flashinfer-cubin " + FLASHINFER[0] + " wheel (sha256 " + KERNEL_SHA + "),\n"
              "read from that wheel's install; manifest.json names it by its key there.\n\n"
              "The library links the CUDA 13.0 runtime, driver and cuBLASLt dynamically.\n")
    files = {LIBRARY: blob, f"{LIBRARY}.json": (json.dumps(record, indent=1, sort_keys=True) + "\n").encode(),
             "manifest.json": (json.dumps(manifest, indent=1) + "\n").encode(), "NOTICE": notice.encode(),
             "LICENSES/flashinfer.LICENSE": (fi_dir / DIST_INFO / "licenses/LICENSE").read_bytes()}
    for name, payload in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(payload)
        os.replace(part, target)
    os.chmod(out / LIBRARY, 0o755)
    print(f"BUILD_VIT_OK {out / LIBRARY} sha256={record['sha256'][:16]} bytes={record['bytes']} device_digest={digest}"
          f" pinned={pin}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("--flashinfer-dir", "--cubin-dir", "--work", "--out"):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument("--nvcc", required=True)
    ap.add_argument("--cxx", required=True)
    ap.add_argument("--cuda")
    ap.add_argument("--device-sections", default=str(REPO / "scripts/build/device-sections.py"))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.cxx = shutil.which(a.cxx) or a.cxx
    a.nvcc = shutil.which(a.nvcc) or a.nvcc
    try:
        build(a)
    except (Failed, subprocess.SubprocessError, OSError, ValueError) as e:
        print(f"BUILD_VIT_FAIL {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
