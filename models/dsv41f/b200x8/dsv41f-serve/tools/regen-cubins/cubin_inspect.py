#!/usr/bin/env python3
"""CPU-only static inspection of an sm_100a cubin with cuobjdump (no GPU, no driver).

Reports, per global kernel entry: parameter sizes by ordinal (EIATTR_KPARAM_INFO),
and a SASS digest (instruction text + encodings from `cuobjdump -sass`, which is
independent of -lineinfo paths). Usage: cubin_inspect.py <kernel.cubin> [...]
cuobjdump: $CUOBJDUMP, else $CUDA_HOME/bin/cuobjdump (default /usr/local/cuda); build_pins.py
sets CUOBJDUMP to the cuobjdump next to its --nvcc.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

CUOBJDUMP = os.environ.get("CUOBJDUMP") or os.path.join(
    os.environ.get("CUDA_HOME") or "/usr/local/cuda", "bin", "cuobjdump")


def run(*args):
    return subprocess.run([CUOBJDUMP, *args], capture_output=True, text=True, check=True,
                          env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}).stdout


def kernel_params(elf_text):
    """Return {kernel: [(ordinal, offset, size), ...]} from .nv.info.<kernel> sections."""
    kernels = {}
    current = None
    for line in elf_text.splitlines():
        m = re.match(r"^\.nv\.info\.(\S+)$", line.strip())
        if m and not line.startswith("\t"):
            current = m.group(1)
            kernels.setdefault(current, [])
            continue
        if line.startswith(".") and not line.startswith(".nv.info."):
            current = None
        if current is None:
            continue
        m = re.search(r"Ordinal : 0x([0-9a-f]+)\s+Offset\s+: 0x([0-9a-f]+)\s+Size\s+: 0x([0-9a-f]+)", line)
        if m:
            kernels[current].append(tuple(int(x, 16) for x in m.groups()))
    return {k: sorted(v) for k, v in kernels.items()}


def global_functions(cubin):
    out = run("-symbols", cubin)
    funcs = []
    for line in out.splitlines():
        if "STT_FUNC" in line and "STB_GLOBAL" in line:
            name = line.split()[-1]
            funcs.append(name)
    return funcs


def sass_digests(cubin):
    text = run("-sass", cubin)
    funcs = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            current = m.group(1)
            funcs[current] = []
            continue
        if current is not None and re.match(r"\s*/\*[0-9a-f]{4,}\*/", line):
            funcs[current].append(" ".join(line.split()))
        elif current is not None:
            # encoding continuation lines: "/* 0x... */"
            s = line.strip()
            if s.startswith("/* 0x"):
                funcs[current].append(s)
    arch = re.findall(r"code for (sm_\w+)", text)
    return {k: dict(instructions=sum(1 for x in v if x.startswith("/*") and not x.startswith("/* 0x")),
                    sha256=hashlib.sha256("\n".join(v).encode()).hexdigest()) for k, v in funcs.items()}, sorted(set(arch))


def inspect(cubin):
    raw = open(cubin, "rb").read()
    elf = run("-elf", cubin)
    params = kernel_params(elf)
    sass, arch = sass_digests(cubin)
    globals_ = global_functions(cubin)
    entries = sorted(set(params) & set(sass))
    header = re.search(r"sm=(\w+), toolkit=([\d.]+)", elf)
    return dict(
        elf_sm=header.group(1) if header else None,
        toolkit=header.group(2) if header else None,
        path=cubin,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        arch=arch,
        global_functions=globals_,
        entries={k: dict(param_count=len(params[k]),
                         param_sizes=[s for (_, _, s) in params[k]],
                         param_bytes=(max(o + s for (_, o, s) in params[k]) if params[k] else 0),
                         sass_sha256=sass[k]["sha256"],
                         sass_instructions=sass[k]["instructions"]) for k in entries},
    )


if __name__ == "__main__":
    print(json.dumps([inspect(p) for p in sys.argv[1:]], indent=1))
