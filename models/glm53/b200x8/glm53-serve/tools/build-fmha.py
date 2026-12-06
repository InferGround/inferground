#!/usr/bin/env python3
"""Build libfmha.so of the GLM-5.3 sdk kernel group on the build host (CPU only).

libfmha.so is FlashInfer's trtllm-gen FMHA launcher and three companion sources, compiled
for sm_100a against the metainfo header of the 47 FMHA cubins the sdk group loads. It is not
part of the sdk release asset: the build compiles the module on the user's host from the
pinned flashinfer-python 0.7.1 wheel (kernels.toml, kind "source").

What is fixed, and what is checked:

  * inputs: the four sources and the metainfo header by sha256 (the wheels themselves are
    pinned in kernels.toml), the flags and the include order of the measured build, and one
    patch to a copy of FlashInfer's FMHA headers (GLM-5.3 R10-e: a sparse-MLA launch whose
    single-CTA tiles outnumber the SMs takes the static tile scheduler, one tile per CTA,
    instead of the persistent one, whose second tile per CTA races, FlashInfer #6389);
  * paths: every path the compiler sees is relative to the work directory, so the module
    does not depend on where the build runs (nvcc names each source's anonymous namespace
    after the path it is given; the host code keeps the __FILE__ paths);
  * nvcc: the release the device code was pinned with (V13.0.88), else the build stops;
  * device code: the device digest of scripts/build/device-sections.py (every device ELF of
    the module, nvcc's anonymous-namespace names normalized), against DEVICE_DIGEST below,
    the digest of the measured module;
  * exported symbols: the dynamic symbols the engine resolves.

The host C++ compiler is not pinned: another GCC gives other host bytes, so the module's
sha256 is recorded, not checked. A version other than the measured one (13.3.0) is reported
as a warning. `strip --strip-unneeded` drops nvcc's static symbols, which are named after its
temporary files and carry its process id.

Output: <out>/libfmha.so and <out>/libfmha.so.json (bytes, sha256, fnv1a64 of the module;
the device digest; the toolchain and the input hashes). The engine accepts the module when
the sdk manifest marks it as built on the host and the record's device digest is the one
the engine was validated with.

Derived from scripts/glm53/capacity-build-fmha.py (internal tree), which built the module
of the measured runs; this copy takes its inputs from the build's installed artifacts.

Usage:
  build-fmha.py --flashinfer DIR --tvm-ffi DIR --cubin DIR --work DIR --out DIR
                [--nvcc PATH] [--cxx PATH] [--cuda DIR] [--emit-device-hashes]
    --flashinfer  the unpacked flashinfer-python 0.7.1 wheel (holds flashinfer/data/)
    --tvm-ffi     the unpacked apache-tvm-ffi 0.1.11 wheel (holds tvm_ffi/include/)
    --cubin       the unpacked flashinfer-cubin 0.7.1 wheel (holds flashinfer_cubin/cubins/)
    --work        a scratch directory (never shipped); the objects go to <work>/fmha/, emptied first
    --out         where libfmha.so and its record go
    --nvcc        CUDA 13.0 nvcc (default: $CUDA_HOME/bin/nvcc, else nvcc on PATH)
    --cxx         the host C++ compiler (default: $CXX, else c++)
    --cuda        the CUDA home of --nvcc, when --nvcc is a wrapper (default: two levels
                  above the resolved nvcc)
    --emit-device-hashes  print the device pin of this build instead of checking it
  build-fmha.py --self-test
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DEVICE_TOOL = HERE.parents[4] / "scripts/build/device-sections.py"
# The device digest of the measured module (device-sections.py digest of the module the
# official runs loaded; a build from these inputs with this nvcc reproduces it).
DEVICE_DIGEST = "12c7c8b32178be217c61b63a799e914c5a93c959b012abba2c0fc4d59aab63ea"
ARTIFACT = "2d6a5a029eefcc388ec0ceb87efb55d8bcce5c3c/fmha/trtllm-gen/"
META_SHA = "892b5a755dde041ec97eacd1ba2156643977cc8e34d882a108a7e45096c0fae4"
METAINFO = "flashinfer_cubin/cubins/" + ARTIFACT + "include/flashInferMetaInfo.h"
TVM_C_API = "tvm_ffi/include/tvm/ffi/c_api.h"
TVM_C_API_SHA = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca"
SOURCES = {
    "trtllm_fmha_kernel_launcher.cu": "599c503c756b6d9e7de48766a8e0737b19dd0b68e4c1b2fac83748b94b8e9422",
    "fmhaReduction.cu": "3041a072fc1a4316148d168ae9d77b1cd0097a52f56f4b3fba7ee58bca7702af",
    "trtllm_sage_quant.cu": "25f606743b96c7f0194070e77b4d9119e49da07bc36f0d16bf790ad8900b62ed",
    "nv_internal/tensorrt_llm/common/sageQuant.cu": "f0757994821027a44228b85588ebcba0a35daab387b5ac2afcfe9cbfc1c2cc8e",
}
NVCC_RELEASE = "V13.0.88"
MEASURED_CXX = "13.3.0"
ANCHOR = """      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // Enable the persistent scheduler for better performance.
        selectKernelParams.mTileScheduler = TileScheduler::Persistent;
"""
PATCH = """      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // GLM-5.3 R10-e: a sparse-MLA launch with more single-CTA tiles than SMs takes the
        // static scheduler (one tile per CTA); the persistent scheduler's second tile per CTA
        // races (FlashInfer #6389). Launches of at most one tile per SM are unchanged.
        if (isSparseMla(params.mSparseMlaType) && totalNumCtas > params.mMultiProcessorCount) {
          selectKernelParams.mTileScheduler = TileScheduler::Static;
        } else {
          // Enable the persistent scheduler for better performance.
          selectKernelParams.mTileScheduler = TileScheduler::Persistent;
        }
"""
# The dynamic symbols the module must define, one per line (native-build.toml names the same
# file as required_exports; the engine resolves each before use).
SYMBOLS = tuple(line.strip() for line in (HERE / "fmha.exports").read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


class BuildError(Exception):
    pass


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def check_version(kind, text, want):
    """`text` is the tool's version output; refuse it unless it names `want`."""
    if want not in text.replace(",", " ").split():
        last = text.strip().splitlines()[-1] if text.strip() else "(no output)"
        raise BuildError(f"{kind} must be {want}, got: {last}")


def device_digest(cuda, lib):
    """The device digest of `lib`: the one definition the build uses for every model
    (scripts/build/device-sections.py digest), so the sdk manifest, the record and the
    engine's sdk identity all carry the same value."""
    proc = subprocess.run([sys.executable, "-I", str(DEVICE_TOOL), "digest", "--cuobjdump",
                           str(cuda / "bin/cuobjdump"), str(lib)],
                          capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    # One line: the digest.
    words = proc.stdout.split()
    digest = words[0] if len(words) == 1 else ""
    if proc.returncode != 0 or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise BuildError(f"{DEVICE_TOOL.name} digest failed (exit {proc.returncode}): "
                         f"{(proc.stderr or proc.stdout).strip()[-400:]}")
    return digest


def missing_exports(lib):
    """The names of SYMBOLS that `lib` does not export (nm -D --defined-only)."""
    out = subprocess.run(["nm", "-D", "--defined-only", str(lib)], capture_output=True, text=True)
    if out.returncode != 0:
        raise BuildError(f"nm cannot read {lib}: {out.stderr.strip()}")
    defined = {line.split()[-1] for line in out.stdout.splitlines() if line.split()}
    return [s for s in SYMBOLS if s not in defined]


def inputs(args):
    """Every input path, checked; returns (package, metainfo, tvm_include, cuda)."""
    package = args.flashinfer / "flashinfer/data"
    metainfo = args.cubin / METAINFO
    tvm_include = args.tvm_ffi / "tvm_ffi/include"
    for p in (package / "include/flashinfer", package / "csrc", tvm_include):
        if not p.is_dir():
            raise BuildError(f"{p} is missing")
    if not (args.tvm_ffi / TVM_C_API).is_file() or sha256(args.tvm_ffi / TVM_C_API) != TVM_C_API_SHA:
        raise BuildError(f"{args.tvm_ffi / TVM_C_API}: missing, or not the pinned apache-tvm-ffi 0.1.11 header")
    if not metainfo.is_file() or sha256(metainfo) != META_SHA:
        raise BuildError(f"{metainfo}: missing, or not the pinned cubin metainfo header")
    for name, digest in SOURCES.items():
        path = package / "csrc" / name
        if not path.is_file() or sha256(path) != digest:
            raise BuildError(f"{path} is not the pinned flashinfer-python 0.7.1 source")
    cuda = args.cuda or Path(os.path.realpath(args.nvcc)).parent.parent
    if not (cuda / "include/cccl").is_dir():
        raise BuildError(f"{cuda}/include/cccl is missing (the CUDA 13.0 toolkit; pass --cuda)")
    return package, metainfo, tvm_include, cuda


def build(args):
    for tool in ("strip", "nm"):
        if shutil.which(tool) is None:
            raise BuildError(f"{tool} not found (binutils)")
    package, metainfo, tvm_include, cuda = inputs(args)
    if not (cuda / "bin/cuobjdump").exists():
        raise BuildError(f"{cuda}/bin/cuobjdump not found (the CUDA toolkit)")
    if not DEVICE_TOOL.is_file():
        raise BuildError(f"{DEVICE_TOOL} is missing (the build's device-code tool)")
    nvcc_version = subprocess.run([args.nvcc, "--version"], capture_output=True, text=True).stdout
    check_version("nvcc", nvcc_version, NVCC_RELEASE)
    cxx_version = subprocess.run([args.cxx, "-dumpfullversion"], capture_output=True, text=True).stdout.strip()
    if cxx_version != MEASURED_CXX:
        print(f"build-fmha: warning: host compiler {cxx_version or '(unknown)'}, the measured build used GCC "
              f"{MEASURED_CXX}; the host code may differ (the device code is checked)", file=sys.stderr)
    # Only our own subdirectory is emptied: the caller may keep its log in --work.
    work = args.work / "fmha"
    shutil.rmtree(work, ignore_errors=True)
    # The wheels are linked in as site-packages would hold them; fmha/ holds the patched
    # header copy, sources/ the cubin metainfo header.
    (work / "site-packages").mkdir(parents=True)
    (work / "site-packages/flashinfer").symlink_to(package.parent)
    (work / "site-packages/tvm_ffi").symlink_to(tvm_include.parent)
    overlay = Path("fmha/include-overlay")
    shutil.copytree(package / "include/flashinfer", work / overlay / "flashinfer")
    kernels = work / overlay / "flashinfer/trtllm/fmha/fmhaKernels.cuh"
    text = kernels.read_text()
    if text.count(ANCHOR) != 1 or text.index("int totalNumCtas = numCtasX * numCtasZ * numCtasY;") > text.index(ANCHOR):
        raise BuildError("FlashInfer's FMHA scheduler anchor moved")
    kernels.write_text(text.replace(ANCHOR, PATCH))
    meta_dir = Path("sources/fmha-2d6a5a02/include")
    (work / meta_dir).mkdir(parents=True)
    shutil.copyfile(metainfo, work / meta_dir / metainfo.name)
    data = Path("site-packages/flashinfer/data")
    src = data / "csrc"
    includes = [overlay, meta_dir, data / "cccl/cub", data / "cccl/libcudacxx/include", data / "cccl/thrust",
                data / "cutlass/tools/util/include", data / "spdlog/include", data / "include", src,
                src / "nv_internal", src / "nv_internal/tensorrt_llm/cutlass_extensions/include",
                data / "cutlass/include", Path("site-packages/tvm_ffi/include"), cuda / "include/cccl"]
    # The toolkit's own headers are named by absolute path; they become cuda/...
    maps = sorted({f"{cuda}=cuda", f"{os.path.realpath(cuda)}=cuda"})
    flags = ["-ccbin", args.cxx, "-diag-suppress=174", "-std=c++17", "-O3", "--compiler-options=-fPIC",
             "--expt-relaxed-constexpr", "-static-global-template-stub=false",
             "-gencode=arch=compute_100a,code=sm_100a", "-DFLASHINFER_ENABLE_BF16",
             "-DFLASHINFER_ENABLE_FP8_E4M3", "-DFLASHINFER_ENABLE_FP8_E5M2",
             f'-DTLLM_GEN_FMHA_CUBIN_PATH="{ARTIFACT}"', f'-DTLLM_GEN_FMHA_METAINFO_HASH="{META_SHA}"',
             *["-I" + str(p) for p in includes], *[f"-Xcompiler=-ffile-prefix-map={m}" for m in maps]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    objects = []
    for name in SOURCES:
        obj = Path(name).stem + ".o"
        print(f"nvcc {name}", file=sys.stderr, flush=True)
        subprocess.run([args.nvcc, *flags, "-c", str(src / name), "-o", obj], check=True, env=env, cwd=work)
        objects.append(obj)
    subprocess.run([args.cxx, "-shared", *objects, f"-L{cuda}/lib64", f"-L{cuda}/lib64/stubs",
                    "-lcudart", "-lcuda", "-o", "libfmha.so"], check=True, env=env, cwd=work)
    host = work / "libfmha.so"
    subprocess.run(["strip", "--strip-unneeded", str(host)], check=True)
    missing = missing_exports(host)
    if missing:
        raise BuildError(f"libfmha.so lacks the exported symbols {missing}")
    digest = device_digest(cuda, host)
    if args.emit_device_hashes:
        print(digest)
        return host
    if digest != DEVICE_DIGEST:
        raise BuildError(f"the device code of libfmha.so (digest {digest}) is not the measured module's "
                         f"({DEVICE_DIGEST}): another nvcc, or other inputs")
    blob = host.read_bytes()
    record = {"module": "libfmha.so", "bytes": len(blob), "sha256": sha256_bytes(blob), "fnv1a64": fnv1a64(blob),
              "device_digest": digest, "nvcc": NVCC_RELEASE, "cxx": cxx_version, "exports": list(SYMBOLS),
              "sources": SOURCES, "metainfo_sha256": META_SHA, "tvm_ffi_c_api_sha256": TVM_C_API_SHA,
              "builder": "glm53-serve/tools/build-fmha.py"}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("libfmha.so", blob),
                          ("libfmha.so.json", (json.dumps(record, indent=1, sort_keys=True) + "\n").encode())):
        part = args.out / (name + ".part")
        part.write_bytes(payload)
        os.replace(part, args.out / name)
    print(f"libfmha.so -> {args.out / 'libfmha.so'} (sha256 {record['sha256']}, device {digest})")
    return args.out / "libfmha.so"


def self_test():
    """CPU checks of the decisions that need no compiler."""
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        ok = ok and cond

    def refused(fn, needle):
        try:
            fn()
        except BuildError as e:
            return needle in str(e)
        return False

    check(refused(lambda: check_version("nvcc", "Cuda compilation tools, release 13.0, V13.0.48", NVCC_RELEASE),
                  "V13.0.88"), "another nvcc patch release is refused")
    try:
        check_version("nvcc", "Cuda compilation tools, release 13.0, V13.0.88\nBuild cuda_13.0", NVCC_RELEASE)
        check(True, "the pinned nvcc is accepted")
    except BuildError:
        check(False, "the pinned nvcc is accepted")

    cc = shutil.which("cc")
    if cc is None or shutil.which("nm") is None:
        print("skip exported symbols: no C compiler (cc) or nm on this host")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for drop in (None, SYMBOLS[1]):
                src = Path(tmp) / "x.c"
                src.write_text("".join(f"void {s}(void) {{}}\n" for s in SYMBOLS if s != drop))
                lib = Path(tmp) / "libx.so"
                subprocess.run([cc, "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
                got = missing_exports(lib)
                if drop is None:
                    check(got == [], "a module with every required export passes")
                else:
                    check(got == [drop], f"a module without {drop} is refused, naming it")
    with tempfile.TemporaryDirectory() as tmp:
        args = argparse.Namespace(flashinfer=Path(tmp) / "none", cubin=Path(tmp), tvm_ffi=Path(tmp), nvcc="/bin/true",
                                  cuda=None)
        check(refused(lambda: inputs(args), "is missing"), "missing inputs are refused before compiling")
    check(len(DEVICE_DIGEST) == 64 and all(c in "0123456789abcdef" for c in DEVICE_DIGEST),
          "the device digest is pinned")
    # The tool ships in every tree with this script: a missing one means the repository root is
    # computed wrongly (the release build would fail on it), so it fails here.
    check(DEVICE_TOOL.is_file(), f"the device-code tool is at {DEVICE_TOOL.relative_to(HERE.parents[4])}")
    check(fnv1a64(b"") == 0xCBF29CE484222325 and fnv1a64(b"a") == 0xAF63DC4C8601EC8C, "fnv1a64")
    return 0 if ok else 1


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--flashinfer", "--tvm-ffi", "--cubin", "--work", "--out"):
        parser.add_argument(name, type=lambda p: Path(os.path.abspath(p)), required=True)
    cuda_home = os.environ.get("CUDA_HOME")
    parser.add_argument("--nvcc", default=str(Path(cuda_home) / "bin/nvcc") if cuda_home else shutil.which("nvcc"))
    parser.add_argument("--cxx", default=os.environ.get("CXX") or shutil.which("c++"))
    parser.add_argument("--cuda", type=lambda p: Path(os.path.abspath(p)), default=None,
                        help="the CUDA home of --nvcc (default: two levels above the resolved nvcc)")
    parser.add_argument("--emit-device-hashes", action="store_true")
    args = parser.parse_args()
    if not args.nvcc or not args.cxx:
        print("build-fmha: no nvcc or no C++ compiler (set CUDA_HOME / --nvcc, CXX / --cxx)", file=sys.stderr)
        return 2
    args.cxx = shutil.which(args.cxx) or args.cxx
    try:
        build(args)
    except (BuildError, subprocess.CalledProcessError, OSError) as e:
        print(f"build-fmha: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
