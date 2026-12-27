#!/usr/bin/env python3
"""Generate Hy4f's DeepGEMM Mega MoE cache entries (the eight Mega MoE rows of the deepgemm kernel
group) from DeepGEMM's own headers, with nvcc only.

Copied from GLM-5.3's generator of the same name, in its serve crate's tools/ (commit 8fe47612c7d5,
sha256 3b6cc40b42073aef8578362c08f7b3ad138d3304cd0699c52a25dfcd033fbdb4); the code is unchanged,
this text names Hy4f's entries and kernel groups, and megamoe-kernels.json beside it lists Hy4f's
entries.

The deepgemm group (inferground-kernels/hy4f/deepgemm) is a DeepGEMM JIT cache: the engine sets
DG_JIT_CACHE_DIR to it and DeepGEMM finds every kernel by its entry name, `<tag>.<cache key>`,
under cache/. Each entry holds `.committed`, `kernel.cu` (the template instantiation DeepGEMM's
host code formats) and `kernel.cubin`. This tool writes the Mega MoE entries listed in
megamoe-kernels.json:

    sm100_fp8_fp4_mega_moe       the fused dispatch + expert MLP + combine kernel at the Hy4f MoE
                                 shape (8 ranks, 256 experts, top-8, no shared expert inside the
                                 kernel, hidden 6144, expert intermediate 2048, FP8 x FP8,
                                 activation clamp 10), 3,840-token symmetric buffer, fast math
                                 off; one entry per tile height (BLOCK_M 16, 32, 64, 128, 192 and
                                 240), which DeepGEMM's heuristic picks from a rank's rows
    sm100_mega_moe_pre_dispatch  the routing pre-pass, without and with PDL

For each entry it renders kernel.cu from the template arguments in the json (the values
DeepGEMM ec226bcf's heuristics choose for that case, recorded when the entries were first
generated), recomputes DeepGEMM's cache key (DeepJIT's FNV-1a over the extra signature, the
nvcc version, the nvcc flags and the source with every `deep_gemm/` header it includes) and
refuses an entry whose key does not give the recorded name, then runs nvcc with DeepGEMM's
flags. The include directory is passed as the relative path `include` from a scratch
directory that links it, so the only path nvcc writes into a cubin (__FILE__ of DeepGEMM's
device asserts) is `include/deep_gemm/...`.

nvcc gives symbols with internal linkage a per-run random name hash, so two compiles of the
same source differ in those names and nowhere else. An entry therefore counts as reproduced
when its cubin is byte-identical to the recorded one, or when --reference is given and every
device function's SASS (`cuobjdump -sass`) is identical once those name hashes are
normalised, and the cubin holds no absolute path.

No GPU is used (CUDA_VISIBLE_DEVICES=""). Requirements:
  - nvcc of CUDA 13.0 (V13.0.88: the cache key hashes the version text, so another nvcc
    gives other entry names, which a DeepGEMM runtime using this nvcc would look up instead);
  - DeepGEMM ec226bcf's installed headers: the deepgemm-runtime kernel group
    (inferground-kernels/hy4f/deepgemm-runtime, sgl-deep-gemm 0.2.2), whose include/ holds
    deep_gemm/ and the CUTLASS headers (cute/, cutlass/) it was built with;
  - cuobjdump of the same toolkit, only for --reference.

usage: megamoe-generate.py --runtime DIR --out DIR [--reference DIR] [--source DIR]
                           [--nvcc PATH] [--entries NAME[,NAME...]] [--work DIR]
  --runtime    the deepgemm-runtime group (or any directory whose include/ is DeepGEMM
               ec226bcf's installed include tree)
  --out        cache directory to write into: <out>/cache/<entry>/ (an existing entry of the
               same name is replaced) and <out>/megamoe-generate.json (the report)
  --reference  an existing cache holding the same entries (the deepgemm group) to compare
               each generated cubin with, SASS function by function
  --source     a DeepGEMM ec226bcf source tree: also check that the kernel.cu templates below
               are the ones its host code formats
  --nvcc       nvcc to run (default $CUDA_HOME/bin/nvcc, else /usr/local/cuda/bin/nvcc)
  --entries    only these entries (default: all in the json)
  --work       scratch directory (default: a temporary directory, removed afterwards)
Exit 0 when every entry has its recorded name and is reproduced, otherwise 1 with the reason
in the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE / "megamoe-kernels.json"

# kernel.cu as DeepGEMM ec226bcf's host code formats it (std::format: `{}` is the next
# argument, `{{` and `}}` are literal braces, as in Python's str.format).
TEMPLATES = {
    "sm100_fp8_fp4_mega_moe": dict(
        source="csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp",
        anchor='jit->compile("sm100_fp8_fp4_mega_moe", std::format(R"(',
        text="""
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {}, {},
        {},
        {},
        {}, {}, {}, {}, {}, {},
        {}
    >);
}};
"""),
    "sm100_mega_moe_pre_dispatch": dict(
        source="csrc/jit_kernels/impls/sm100_mega_moe_pre_dispatch.hpp",
        anchor='return std::format(R"(',
        text="""
#include <deep_gemm/impls/sm100_mega_moe_pre_dispatch.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&mega_moe_pre_dispatch_kernel<
        {}, {}, {}
    >);
}};
"""),
}

MASK = (1 << 64) - 1
# nvcc's per-run module id in internal-linkage names: <hex8>_<length>_<file>_<hex8>_<number>,
# with the mangled length of the whole name in front of it.
MODULE = r"[0-9a-f]{8}_\d+_\w+?_[0-9a-f]{8}_\d+"
NAME_HASHES = [
    (re.compile(r"\d*_INTERNAL_" + MODULE), "N_INTERNAL_H"),
    (re.compile(r"\d*_GLOBAL__N__" + MODULE), "N_GLOBAL__N__H"),
    (re.compile(r"_GLOBAL__N__[0-9a-f]+_"), "_GLOBAL__N__H_"),
    (re.compile(r"_INTERNAL_[0-9a-f]{8,}_"), "_INTERNAL_H_"),
    (re.compile(r"tmpxft_[0-9a-f]+_[0-9a-f]+"), "tmpxft_H"),
]
ABSOLUTE = re.compile(r"(^|[\s\"'=])/[A-Za-z0-9_.+-]+/")


class Fnv1a:
    """DeepJIT's cache-key hash (deep_jit/utils/hash.hpp): two 64-bit FNV-1a lanes, every update
    prefixed with its length, finished with SplitMix64."""

    def __init__(self):
        self.lanes = [0xC6A4A7935BD1E995, 0xFF51AFD7ED558CCD]

    def update(self, data: str | bytes) -> "Fnv1a":
        if isinstance(data, str):
            data = data.encode()
        a, b = self.lanes
        for byte in len(data).to_bytes(8, "little") + data:
            a = ((a ^ byte) * 0x100000001B3) & MASK
            b = ((b ^ byte) * 0x9E3779B97F4A7C15) & MASK
        self.lanes = [a, b]
        return self

    def hexdigest(self) -> str:
        def mix(value):
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
            return value ^ (value >> 31)
        return "".join(f"{mix(lane):016x}" for lane in self.lanes)


def include_of(line: str, prefixes: list[str]) -> str:
    """The `<deep_gemm/...>` header a line includes, as DeepJIT's parser reads it, or ''."""
    blank = " \t\f\v"
    line = line.lstrip(blank)
    if not line.startswith("#"):
        return ""
    line = line[1:].lstrip(blank)
    if not line.startswith("include"):
        return ""
    line = line[len("include"):].lstrip(blank)
    if not line or line[0] not in "<\"":
        return ""
    ends = [i for i in (line.find(">", 1), line.find('"', 1)) if i >= 0]
    if not ends:
        return ""
    close = min(ends)
    name = line[1:close]
    if line[0] != "<" or line[close] != ">" or not name or name[0] in blank or name[-1] in blank:
        raise SystemExit(f"non-standard include: {line[:close + 1]}")
    return name if any(name.startswith(p) for p in prefixes) else ""


def source_hash(code: str, include: Path, prefixes: list[str], memo: dict) -> str:
    digest = Fnv1a().update(code)
    for line in code.split("\n"):
        name = include_of(line, prefixes)
        if name:
            if name not in memo:
                text = (include / name).read_bytes().decode("utf-8", "surrogateescape")
                memo[name] = source_hash(text, include, prefixes, memo)
            digest.update(memo[name])
    return digest.hexdigest()


def cache_key(spec: dict, code: str, include: Path, nvcc_version: str) -> str:
    digest = Fnv1a().update(spec["extra_signature"]).update(Fnv1a().update(nvcc_version).hexdigest())
    digest.update(" ".join(spec["nvcc_flags"])).update("")  # flags, then no post hook
    return digest.update(source_hash(code, include, spec["include_prefixes"], {})).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(argv, **kwargs) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=True, **kwargs).stdout


def sass_functions(cuobjdump: Path, cubin: Path) -> list:
    """[(function, [instruction lines])] in file order, name hashes normalised."""
    functions = []
    for line in run([str(cuobjdump), "-sass", str(cubin)]).splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            functions.append((unhash(m.group(1)), []))
        elif functions and line.strip():
            text = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line)  # address column
            functions[-1][1].append(unhash(text).strip())
    return functions


def unhash(text: str) -> str:
    for pattern, replacement in NAME_HASHES:
        text = pattern.sub(replacement, text)
    return text


def absolute_paths(cubin: Path) -> list[str]:
    out = run(["strings", "-a", "-n", "6", str(cubin)])
    return [s for s in out.splitlines() if ABSOLUTE.search(s)]


def check_templates(source: Path) -> dict:
    found = {}
    for tag, template in TEMPLATES.items():
        text = (source / template["source"]).read_text()
        start = text.index(template["anchor"]) + len(template["anchor"])
        found[tag] = text[start:text.index(')"', start)] == template["text"]
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--nvcc", type=Path)
    parser.add_argument("--entries")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()

    spec = json.loads(SPEC.read_text())
    include = (args.runtime / "include").resolve()
    if not (include / "deep_gemm").is_dir() or not (include / "cute").is_dir():
        raise SystemExit(f"{include} is not DeepGEMM's installed include tree (deep_gemm/, cute/, cutlass/)")
    cuda = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    nvcc = (args.nvcc or cuda / "bin/nvcc").resolve()
    cuobjdump = nvcc.parent / "cuobjdump"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    version = run([str(nvcc), "--version"], env=env)
    report = dict(nvcc=str(nvcc), nvcc_version=version, include_tree=str(include), entries=[])
    if version != spec["nvcc_version"]:
        report["error"] = "nvcc version differs from the one the entry names were made with"
        print(json.dumps(report, indent=1))
        return 1
    if args.source:
        report["templates_match_source"] = check_templates(args.source)
        if not all(report["templates_match_source"].values()):
            print(json.dumps(report, indent=1))
            return 1

    wanted = set(args.entries.split(",")) if args.entries else None
    entries = [e for e in spec["entries"] if wanted is None or e["name"] in wanted]
    if wanted and len(entries) != len(wanted):
        raise SystemExit(f"unknown entries: {sorted(wanted - {e['name'] for e in entries})}")
    work = args.work or Path(tempfile.mkdtemp(prefix="megamoe-generate-"))
    work.mkdir(parents=True, exist_ok=True)
    scratch = work / "nvcc-cwd"
    scratch.mkdir(exist_ok=True)
    link = scratch / "include"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(include, target_is_directory=True)
    ok = True
    try:
        for entry in entries:
            tag = entry["name"].split(".", 1)[0]
            code = TEMPLATES[tag]["text"].format(*entry["template_args"])
            row = dict(name=entry["name"], case=entry["case"])
            row["kernel_cu_sha256"] = hashlib.sha256(code.encode()).hexdigest()
            row["kernel_cu_as_recorded"] = row["kernel_cu_sha256"] == entry["kernel_cu_sha256"]
            row["name_as_recorded"] = f"{tag}.{cache_key(spec, code, include, version)}" == entry["name"]
            if not (row["kernel_cu_as_recorded"] and row["name_as_recorded"]):
                ok = False
                report["entries"].append(row)
                continue
            tmp = work / "entries" / entry["name"]
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            (tmp / "kernel.cu").write_text(code)
            command = [str(nvcc), str((tmp / "kernel.cu").resolve()), "--cubin", "--output-file",
                       str((tmp / "kernel.cubin").resolve()), *spec["nvcc_flags"], "--include-path", "include"]
            done = subprocess.run(command, cwd=scratch, env=env, capture_output=True, text=True)
            row["command"] = command
            if done.returncode != 0:
                row["nvcc_error"] = done.stderr[-4000:]
                ok = False
                report["entries"].append(row)
                continue
            (tmp / ".committed").write_bytes(b"")
            final = args.out / "cache" / entry["name"]
            if final.exists():
                shutil.rmtree(final)
            final.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(tmp, final)
            cubin = final / "kernel.cubin"
            row.update(cubin_bytes=cubin.stat().st_size, cubin_sha256=sha256(cubin),
                       absolute_paths=absolute_paths(cubin))
            row["identical"] = row["cubin_sha256"] == entry["cubin"]["sha256"]
            reproduced = row["identical"]
            if args.reference and not reproduced:
                old = args.reference / "cache" / entry["name"] / "kernel.cubin"
                a, b = sass_functions(cuobjdump, old), sass_functions(cuobjdump, cubin)
                row["sass_functions"] = [len(a), len(b)]
                row["sass_identical"] = bool(a) and a == b
                if not row["sass_identical"]:
                    row["sass_differing"] = [x[0] for x, y in zip(a, b) if x != y][:8]
                reproduced = row["sass_identical"]
            row["reproduced"] = reproduced and not row["absolute_paths"]
            ok = ok and row["reproduced"]
            report["entries"].append(row)
    finally:
        if args.work is None:
            shutil.rmtree(work, ignore_errors=True)
    report["ok"] = ok
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "megamoe-generate.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(dict(ok=ok, entries=[{k: r.get(k) for k in ("name", "identical", "sass_identical", "reproduced")}
                                          for r in report["entries"]]), indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
