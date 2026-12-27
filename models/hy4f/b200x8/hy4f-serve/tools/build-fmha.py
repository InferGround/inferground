#!/usr/bin/env python3
"""Build libfmha.so of the Hy4f sdk kernel group on the build host (CPU only).

libfmha.so is FlashInfer 0.7.4's trtllm-gen FMHA launcher and three companion sources,
compiled for sm_100a against the metainfo header of the 47 FP8 576/512 token-sparse cubins
the sdk group loads. It is not part of the sdk release asset: FlashInfer's
trtllm/fmha/kernelParams.h, which it includes, carries an NVIDIA notice that does not allow
redistribution, so the build compiles the module from the pinned flashinfer-python 0.7.4
wheel (kernels.toml, kind "source") and nothing built from that header is published.

What is fixed, and what is checked:

  * inputs: the four sources, the metainfo header and tvm-ffi's C API header by sha256 (the
    wheels themselves are pinned in kernels.toml), and the compile commands of the measured
    build: FlashInfer 0.7.4's own for its prebuilt fmha_gen module, as its JIT spec writes them
    (-use_fast_math and the compressed fatbin included), whose device code they reproduce. By
    default no source or header is patched: the decoder splits every launch to at most one row
    per SM. --static-sparse applies one patch to a copy of FlashInfer's FMHA headers, the GLM-5.3
    line's (STATIC_ANCHOR below): a sparse-MLA launch whose single-CTA tiles outnumber the SMs
    takes the static tile scheduler, one tile per CTA, instead of the persistent one, whose
    second tile per CTA races (FlashInfer #6389). The patch is host code only, so the device
    digest is the same; the record names it ("patches"). The serve build passes it
    (native-build.toml): a launch of at most one tile per SM, every launch the decoder splits,
    runs unchanged, and only the decoder's opt-in single launch ([scheduler] static_sparse_decode,
    which the engine refuses over a module whose record does not name the patch) reaches the
    patched branch. An SDK manifest's own static_sparse_scheduler flag stays false;
  * paths: every path the compiler sees is relative to the work directory, so the module
    does not depend on where the build runs (nvcc names each source's anonymous namespace
    after the path it is given; the host code keeps the __FILE__ paths). The measured build's
    Python include directory is not passed: none of the sources includes a Python header;
  * nvcc: the release the device code was pinned with (V13.0.88), else the build stops;
  * device code: the device digest of scripts/build/device-sections.py (every device ELF of
    the module, by that tool's one definition), against DEVICE_DIGEST below, the digest of the
    measured module;
  * exported symbols: the dynamic symbols the engine resolves.

The host C++ compiler is not pinned: another GCC gives other host bytes, so the module's
sha256 is recorded, not checked. A version other than the measured one (13.3.0) is reported
as a warning. `strip --strip-unneeded` drops nvcc's static symbols, which are named after its
temporary files and carry its process id.

Output: <out>/libfmha.so and <out>/libfmha.so.json (bytes, sha256, fnv1a64 of the module;
the device digest; the toolchain and the input hashes). The engine accepts the module when
the sdk manifest marks it as built on the host and the record's device digest is the one
the engine was validated with.

Derived from the GLM-5.3 line's build script of the same name (source and sha256:
scripts/hy4f/COPIED-FROM.json), with Hy4f's FlashInfer 0.7.4 inputs and compile commands (the
internal build of the measured module).

Usage:
  build-fmha.py --flashinfer DIR --tvm-ffi DIR --cubin DIR --work DIR --out DIR
                [--nvcc PATH] [--cxx PATH] [--cuda DIR] [--static-sparse] [--emit-device-hashes]
    --flashinfer  the unpacked flashinfer-python 0.7.4 wheel (holds flashinfer/data/)
    --tvm-ffi     the unpacked apache-tvm-ffi 0.1.11 wheel (holds tvm_ffi/include/)
    --cubin       the unpacked flashinfer-cubin 0.7.4 wheel (holds flashinfer_cubin/cubins/)
    --work        a scratch directory (never shipped); the objects go to <work>/fmha/, emptied first
    --out         where libfmha.so and its record go
    --nvcc        CUDA 13.0 nvcc (default: $CUDA_HOME/bin/nvcc, else nvcc on PATH)
    --cxx         the host C++ compiler (default: $CXX, else c++)
    --cuda        the CUDA home of --nvcc, when --nvcc is a wrapper (default: two levels
                  above the resolved nvcc)
    --static-sparse  apply the static-scheduler patch (off by default)
    --emit-device-hashes  print the device digest of this build instead of checking it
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
# The device digest of the measured module (device-sections.py digest of the module the measured
# runs loaded, equal to the prebuilt fmha_gen.so of FlashInfer 0.7.4's JIT cache; a build from
# these inputs with this nvcc reproduces it; scripts/build/device-sections.md lists the vector).
DEVICE_DIGEST = "2cb590c97d3a4fe18bdefabb1e9aaf8882b4d47ff818fcff86fa3ffea3620845"
CUBIN_HASH = "f50085594b9adcf9cbde7b8ea108c8587fa99b4c"
ARTIFACT = f"{CUBIN_HASH}/fmha/trtllm-gen/"
META_SHA = "fd21c38fd4a8992ab4e91c677fec458d10ecdecef3beb4a39247662d31648d32"
METAINFO = "flashinfer_cubin/cubins/" + ARTIFACT + "include/flashInferMetaInfo.h"
TVM_C_API = "tvm_ffi/include/tvm/ffi/c_api.h"
TVM_C_API_SHA = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca"
SOURCES = {
    "trtllm_fmha_kernel_launcher.cu": "91f74f4e78aea8a2d2b1615b84ec597b57a01d8ff1a4f339d643160196c5ae4f",
    "fmhaReduction.cu": "261e13081eb4c83c464ff11b0a6aee95d42f5a1a6de7815647562b3a9020c650",
    "trtllm_sage_quant.cu": "25f606743b96c7f0194070e77b4d9119e49da07bc36f0d16bf790ad8900b62ed",
    "nv_internal/tensorrt_llm/common/sageQuant.cu": "f0757994821027a44228b85588ebcba0a35daab387b5ac2afcfe9cbfc1c2cc8e",
}
NVCC_RELEASE = "V13.0.88"
MEASURED_CXX = "13.3.0"
# The static-scheduler patch of --static-sparse, from the GLM-5.3 line's build-fmha.py (its path
# and sha256: scripts/hy4f/COPIED-FROM.json): the same anchor, found once after the line that counts the CTAs,
# in FlashInfer 0.7.4's trtllm/fmha/fmhaKernels.cuh as in 0.7.1's.
STATIC_NAME = "static-sparse-scheduler"
STATIC_HEADER = "flashinfer/trtllm/fmha/fmhaKernels.cuh"
STATIC_COUNT = "int totalNumCtas = numCtasX * numCtasZ * numCtasY;"
STATIC_ANCHOR = """      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // Enable the persistent scheduler for better performance.
        selectKernelParams.mTileScheduler = TileScheduler::Persistent;
"""
STATIC_PATCH = """      if (numCtasPerSeqKv <= 1) {
        selectKernelParams.mMultiCtasKvMode = MultiCtasKvMode::Disabled;
        // Hy4f (the GLM-5.3 line's patch): a sparse-MLA launch with more single-CTA tiles than SMs
        // takes the static scheduler (one tile per CTA); the persistent scheduler's second tile per
        // CTA races (FlashInfer #6389). Launches of at most one tile per SM are unchanged.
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
            raise BuildError(f"{path} is not the pinned flashinfer-python 0.7.4 source")
    cuda = args.cuda or Path(os.path.realpath(args.nvcc)).parent.parent
    if not (cuda / "include").is_dir():
        raise BuildError(f"{cuda}/include is missing (the CUDA 13.0 toolkit; pass --cuda)")
    return package, metainfo, tvm_include, cuda


def static_patch(text):
    """fmhaKernels.cuh with the static-scheduler patch; BuildError if the anchor is not where the
    patch expects it (once, after the CTA count)."""
    if text.count(STATIC_ANCHOR) != 1 or STATIC_COUNT not in text \
            or text.index(STATIC_COUNT) > text.index(STATIC_ANCHOR):
        raise BuildError("FlashInfer's FMHA scheduler anchor moved")
    return text.replace(STATIC_ANCHOR, STATIC_PATCH)


def compile_flags(cuda, cxx, meta_dir, overlay=None):
    """FlashInfer 0.7.4's JIT commands for its fmha_gen module (flashinfer/jit/attention/modules.py
    gen_trtllm_gen_fmha_module; flags of flashinfer/jit/core.py gen_jit_spec and jit/cpp_ext.py), on
    the relative paths of the work directory and without the Python include directory. `overlay`
    (--static-sparse): the patched copy of FlashInfer's headers, searched just before the wheel's."""
    data = Path("site-packages/flashinfer/data")
    tvm = Path("site-packages/tvm_ffi/include")
    first = ["-isystem", str(overlay)] if overlay is not None else []
    common = ["-DPy_LIMITED_API=0x03090000", "-D_GLIBCXX_USE_CXX11_ABI=1", f"-I{meta_dir}",
              f"-I{data}/cccl/cub", f"-I{data}/cccl/libcudacxx/include", f"-I{data}/cccl/thrust",
              "-isystem", f"{cuda}/include", "-isystem", str(tvm), "-isystem", str(tvm),
              *first, "-isystem", f"{data}/include", "-isystem", f"{data}/csrc",
              "-isystem", f"{data}/cutlass/include", "-isystem", f"{data}/cutlass/tools/util/include",
              "-isystem", f"{data}/spdlog/include"]
    cuda_flags = ["--compiler-options=-fPIC", "--expt-relaxed-constexpr", "-static-global-template-stub=false",
                  "-gencode=arch=compute_100a,code=sm_100a", "-DFLASHINFER_ENABLE_FP8_E8M0",
                  "-DFLASHINFER_ENABLE_FP4_E2M1", "-std=c++17", "--threads=1", "-use_fast_math",
                  "-Xfatbin=-compress-all", "--compress-mode=size", "-DFLASHINFER_ENABLE_F16",
                  "-DFLASHINFER_ENABLE_BF16", "-DFLASHINFER_ENABLE_FP8_E4M3", "-DFLASHINFER_ENABLE_FP8_E5M2",
                  "-DNDEBUG", "-O3", f'-DTLLM_GEN_FMHA_CUBIN_PATH="{ARTIFACT}"',
                  f'-DTLLM_GEN_FMHA_METAINFO_HASH="{META_SHA}"']
    # The toolkit's own headers are named by absolute path; they become cuda/...
    maps = sorted({f"{cuda}=cuda", f"{os.path.realpath(cuda)}=cuda"})
    return ["-ccbin", cxx, *common, *cuda_flags, *[f"-Xcompiler=-ffile-prefix-map={m}" for m in maps]]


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
        print(f"build-fmha: warning: host compiler {cxx_version or '(unknown)'}; GCC {MEASURED_CXX} is recommended. "
              f"The build continues and checks the GPU code; if it does not match, the build stops", file=sys.stderr)
    # Only our own subdirectory is emptied: the caller may keep its log in --work.
    work = args.work / "fmha"
    shutil.rmtree(work, ignore_errors=True)
    # The wheels are linked in as site-packages would hold them; sources/ holds the cubin
    # metainfo header.
    (work / "site-packages").mkdir(parents=True)
    (work / "site-packages/flashinfer").symlink_to(package.parent)
    (work / "site-packages/tvm_ffi").symlink_to(tvm_include.parent)
    meta_dir = Path(f"sources/fmha-{CUBIN_HASH[:8]}/include")
    (work / meta_dir).mkdir(parents=True)
    shutil.copyfile(metainfo, work / meta_dir / metainfo.name)
    overlay, patches = None, []
    if args.static_sparse:
        # The whole header tree is copied, so every FlashInfer header comes from one place.
        overlay = Path("include-overlay")
        shutil.copytree(package / "include/flashinfer", work / overlay / "flashinfer")
        header = work / overlay / STATIC_HEADER
        header.write_text(static_patch(header.read_text()))
        patches.append(STATIC_NAME)
    src = Path("site-packages/flashinfer/data/csrc")
    flags = compile_flags(cuda, args.cxx, meta_dir, overlay)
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
        raise BuildError(f"the GPU code of libfmha.so does not match the validated build (device digest {digest}, "
                         f"expected {DEVICE_DIGEST}), so it was not installed. Build with GCC {MEASURED_CXX} and nvcc "
                         f"{NVCC_RELEASE} (CUDA 13.0), from the pinned flashinfer-python wheel, then run the build again")
    blob = host.read_bytes()
    record = {"module": "libfmha.so", "bytes": len(blob), "sha256": sha256_bytes(blob), "fnv1a64": fnv1a64(blob),
              "device_digest": digest, "nvcc": NVCC_RELEASE, "cxx": cxx_version, "exports": list(SYMBOLS),
              "sources": SOURCES, "metainfo_sha256": META_SHA, "tvm_ffi_c_api_sha256": TVM_C_API_SHA,
              "builder": "hy4f-serve/tools/build-fmha.py"}
    if patches:
        # Only a patched build names its patches: the default record stays as it was.
        record["patches"] = patches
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
    flags = compile_flags(Path("/opt/cuda"), "/usr/bin/c++", Path("sources/m/include"))
    check(not [f for f in flags if f.startswith("/") and not f.startswith(("/opt/cuda", "/usr/bin/c++"))]
          and "-I/usr/include/python3.12" not in flags and "/usr/include/python3.12" not in flags,
          "the compile commands name no host path but the toolkit's and the compiler's")
    plain = compile_flags(Path("/opt/cuda"), "/usr/bin/c++", Path("sources/m/include"), None)
    over = compile_flags(Path("/opt/cuda"), "/usr/bin/c++", Path("sources/m/include"), Path("include-overlay"))
    wheel = "site-packages/flashinfer/data/include"
    check("include-overlay" not in plain and plain == flags, "the default build passes no header overlay")
    i = plain.index(wheel) - 1
    check(plain[i] == "-isystem" and over == plain[:i] + ["-isystem", "include-overlay"] + plain[i:],
          "--static-sparse searches the patched headers just before the wheel's")
    head = "  int totalNumCtas = numCtasX * numCtasZ * numCtasY;\n"
    patched = static_patch("x\n" + head + STATIC_ANCHOR + "y\n")
    check(patched == "x\n" + head + STATIC_PATCH + "y\n" and "TileScheduler::Static" in patched
          and "TileScheduler::Persistent" in patched, "the static-scheduler patch replaces its anchor")
    check(refused(lambda: static_patch(STATIC_ANCHOR + head), "anchor moved")
          and refused(lambda: static_patch(head + STATIC_ANCHOR + STATIC_ANCHOR), "anchor moved")
          and refused(lambda: static_patch(head), "anchor moved"), "a moved or missing anchor is refused")
    check(len(DEVICE_DIGEST) == 64 and all(c in "0123456789abcdef" for c in DEVICE_DIGEST),
          "the device digest is pinned")
    # The repository root is four levels above this directory (models/hy4f/b200x8/hy4f-serve/tools); the build
    # needs the device-code tool there, in the repository and in an exported tree alike.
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
    parser.add_argument("--static-sparse", action="store_true",
                        help="apply the static-scheduler patch to a copy of FlashInfer's FMHA headers")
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
