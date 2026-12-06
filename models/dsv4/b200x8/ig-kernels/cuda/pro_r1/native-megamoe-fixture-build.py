#!/usr/bin/env python3
"""Link the native MegaMoE GPU fixture against the exact reference environment."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "sgl-deep-gemm": "0.2.3.post2",
    "torch": "2.14.1+cu130",
    "apache-tvm-ffi": "0.1.11",
}
DEEP_GEMM_SHA = "481bbb33419a4ddd5c29aee9c955425058429651b6adb5225df0317fd5d31fcc"
HEADER = """\
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include "ds_vmm_sockpath.h"
"""


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--cuda-home", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    versions = {name: metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED:
        raise RuntimeError(f"Run with the pinned reference Python. Found {versions}")
    import torch
    from tvm_ffi.libinfo import find_dlpack_include_path, find_include_path, find_libtvm_ffi

    cuda = args.cuda_home.resolve(strict=True)
    cuda_dir = args.canonical.resolve(strict=True) / "models/dsv4/b200x8/ig-kernels/cuda"
    torch_root = Path(torch.__file__).resolve().parent
    tvm_lib = Path(find_libtvm_ffi()).resolve(strict=True)
    tvm_include = Path(find_include_path()).resolve(strict=True)
    dlpack_include = Path(find_dlpack_include_path()).resolve(strict=True)
    deep_gemm = Path(metadata.distribution("sgl-deep-gemm").locate_file("deep_gemm")).resolve(strict=True)
    plugin = deep_gemm / "_C.so"
    if sha(plugin) != DEEP_GEMM_SHA:
        raise RuntimeError("The exact measured DeepGEMM plugin digest did not match")
    if str(torch.version.cuda) != "13.0":
        raise RuntimeError(f"Unexpected Torch CUDA version {torch.version.cuda}")

    wheel_libs = sorted(path for path in (torch_root.parent / "nvidia").glob("*/lib") if path.is_dir())
    runtime_paths = [torch_root / "lib", tvm_lib.parent, *wheel_libs, cuda / "lib64"]
    runtime_path = ":".join(map(str, runtime_paths))
    env = os.environ.copy()
    if env.get("LD_LIBRARY_PATH"):
        runtime_path += ":" + env["LD_LIBRARY_PATH"]
    env["LD_LIBRARY_PATH"] = runtime_path

    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    source = (cuda_dir / "ig_kernels.cu").read_text()
    start = source.index("#ifndef SYS_pidfd_open")
    end = source.index("/* =========== W-ING-2/3:", start)
    pieces = ["fixture", "torch", "a8", "vmm", "rendezvous"]
    files = [HERE / f"native-megamoe-{piece}.cpp" for piece in pieces]
    with tempfile.TemporaryDirectory(prefix="native-megamoe-build-", dir=target.parent) as name:
        work = Path(name)
        transport = work / "exact-native-pidfd.cpp"
        transport.write_text(HEADER + source[start:end])
        binary = work / "native-megamoe-fixture"
        command = [
            args.cxx, "-std=c++20", "-O2", "-g1", "-rdynamic", "-fno-omit-frame-pointer", "-pthread",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            "-isystem", str(torch_root / "include"), "-isystem", str(tvm_include),
            "-isystem", str(dlpack_include),
            "-isystem", str(cuda / "include"), "-I", str(cuda_dir),
            *map(str, files), str(transport), *(f"-L{path}" for path in runtime_paths),
            f"-L{cuda / 'lib64/stubs'}", f"-Wl,-rpath-link,{runtime_path}",
            "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", str(tvm_lib),
            "-lcudart", "-lcuda", "-ldl", "-o", str(binary),
        ]
        subprocess.run(command, env=env, check=True, timeout=300)
        ldd = subprocess.check_output(["ldd", str(binary)], env=env, text=True, timeout=20)
        if "not found" in ldd:
            raise RuntimeError(f"Unresolved native fixture dependency\n{ldd}")
        receipt = {
            "executable": str(target),
            "executable_sha256": sha(binary),
            "environment": {"LD_LIBRARY_PATH": runtime_path},
            "versions": versions,
            "plugin": str(plugin),
            "plugin_sha256": DEEP_GEMM_SHA,
            "tvm_ffi_sha256": sha(tvm_lib),
            "package": str(deep_gemm),
            "cuda_home": str(cuda),
            "pidfd_host_source_sha256": sha(transport),
            "sources": {path.name: sha(path) for path in files + [HERE / "native-megamoe-abi.h"]},
            "ldd": ldd,
        }
        os.link(binary, target)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
