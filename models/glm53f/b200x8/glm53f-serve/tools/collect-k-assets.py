#!/usr/bin/env python3
"""Collect the K-class runtime artifacts of one official GLM-5.3 stage into release-asset
groups without host paths.

For every file of every group the stage loads, exactly one action applies:

  ship         no host path anywhere in the file: copied as it is
  empty-lines  a Triton cubin whose host paths sit only in its line tables
               (.debug_line, .nv.merc.debug_line): those sections and the relocation
               sections that apply to them are emptied in place; every other byte is kept
  rebuild      host paths in code or data (.rodata __FILE__ strings, .nv.global.init):
               rebuilt from source with relative paths (replay-build.py); until
               a rebuilt file is given with --rebuilt the group is reported incomplete
  exclude      not read at run time (build and qualification scripts, DeepGEMM meta.json)
  manifest     a bundle's manifest.json: rewritten without host-path keys, the hashes of
               changed files updated

A file that still holds a host path after its action, or one no rule covers, is an error.
The moe bundle's dependency roots (deep_ep_root, deepgemm_root, nccl_root, cuda_root) are
read at run time; they leave the manifest and are reported in `runtime_roots` for the
loader to take from the installed layout.

Usage: collect-k-assets.py --stage MANIFEST --out DIR [--rebuilt DIR] [--check]
  --check   classify and report only (no files written)
Writes DIR/<group>/... and DIR/COLLECT.json (per file: action, reason, sha256 before and
after); exit 0 when every group is complete, 3 when some wait for a rebuild, 1 on error.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

HOST_ROOT = re.compile(rb"/(home|data)/")
PATH_CHARS = set(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-")


def host_path(s):
    """True when the bytes s hold an absolute path under /home or /data. A '/home/' or '/data/'
    that continues a relative path (site-packages/flashinfer/data/include: the component before
    it starts the text or follows a '/') is a package directory, not a host path; an option
    such as -I/data/... is one."""
    for m in HOST_ROOT.finditer(s):
        j = m.start()
        while j > 0 and s[j - 1] in PATH_CHARS:
            j -= 1
        if j < m.start() and s[j] != ord("-") and (j == 0 or s[j - 1] == ord("/")):
            continue
        return True
    return False

LINE_TABLES = {".debug_line", ".nv.merc.debug_line"}
RUNTIME_ROOTS = ("deep_ep_root", "deepgemm_root", "nccl_root", "cuda_root")

# (group, glob of the path inside the group, reason). Class 3: nvcc / gcc libraries with
# __FILE__ strings in .rodata; class 4: DeepEP JIT cubins with a source path in
# .nv.global.init.
REBUILD = [
    ("dense", "libpack.so", "class 3: header __FILE__ strings in .rodata"),
    ("dense", "libflat.so", "class 3: header __FILE__ strings in .rodata"),
    ("dense", "libactivation.so", "class 3: header __FILE__ strings in .rodata"),
    ("moe", "libtransport.so", "class 3: header __FILE__ strings in .rodata"),
    ("moe", "libinput_quant.so", "class 3: header __FILE__ strings in .rodata"),
    ("moe", "libactivation_quant.so", "class 3: header __FILE__ strings in .rodata"),
    ("moe", "libweight_pack.so", "class 3: header __FILE__ strings in .rodata"),
    ("prefill", "libtransport.so", "class 3: header __FILE__ strings in .rodata"),
    ("prefill", "libactivation.so", "class 3: header __FILE__ strings in .rodata"),
    ("leaves", "libmqa_paged.so", "class 3: header __FILE__ strings in .rodata"),
    ("fp8", "libcapacity_fp8_main.so", "class 3: header __FILE__ strings in .rodata"),
    ("sdk", "libfmha.so", "class 3: header __FILE__ strings in .rodata"),
    ("projection", "libcapacity_absorb.so", "class 3: header __FILE__ strings in .rodata"),
    ("deepep", "cache/kernel.dispatch.*/kernel.cubin", "class 4: source path in .nv.global.init"),
    ("deepep", "cache/kernel.dispatch_copy_epilogue.*/kernel.cubin", "class 4: source path in .nv.global.init"),
]
EXCLUDE = [
    ("deepgemm", "cache/*/meta.json", "written by deep_jit, never read"),
    ("leaves", "*.py", "build and qualification script, not read at run time"),
    ("leaves", "*.sh", "build and qualification script, not read at run time"),
    ("fp8", "*.py", "build and qualification script, not read at run time"),
    ("fp8", "*.sh", "build and qualification script, not read at run time"),
    # Copied into the measured bundles but never opened by the serving worker.
    ("leaves", "ig-capacity-packed-mla", "qualification tool, never loaded by the worker"),
    ("leaves", "libcapacity_fp8_main.so", "stale copy: the worker loads the fp8 group's build"),
    ("fp8", "libreference_fp8_main.so", "qualification reference, not loaded when serving"),
    ("deepgemm-runtime", "__pycache__/*", "Python bytecode cache"),
    ("deepgemm-runtime", "*/__pycache__/*", "Python bytecode cache"),
]
EMPTY_LINES = [("moe", "*.cubin"), ("prefill", "*.cubin"), ("router", "*.cubin")]


# Not collected: the compiler-refusal guard (stage preload 0) is built from
# native/guard/no_compile.c with the binary, and its table of DeepEP cubin paths is written
# per run by the launcher.
def groups_of(stage):
    a = stage["artifacts"]
    out = {k: Path(v["directory"]) for k, v in a["nn"].items()}
    out.update({k: Path(a[k]) for k in ("leaves", "fp8", "sdk", "projection")})
    # The rope cache: computed once on the GPU from the checkpoint's fixed rope
    # configuration (CUDA sinf/cosf, not reproducible on the CPU), shipped as it is.
    out["rope"] = Path(a["rope"])
    out["deepgemm"] = Path(stage["deepgemm"]["path"])
    out["deepep"] = Path(stage["deepep"]["path"])
    # The DeepGEMM provider package (sgl-deep-gemm): its _C.so is preloaded and its include
    # tree feeds the JIT cache key (moe's deepgemm_root).
    deep_gemm = [Path(p["path"]).parent for p in stage["preloads"] if Path(p["path"]).parent.name == "deep_gemm"]
    if deep_gemm:
        out["deepgemm-runtime"] = deep_gemm[0]
    # DeepEP's JIT headers (moe's deep_ep_root): the transport opens DeepEP with them.
    moe = json.loads((out["moe"] / "manifest.json").read_bytes())
    if "deep_ep_root" in moe:
        out["deepep-runtime"] = Path(moe["deep_ep_root"])
    return out


def wheel_record(package_dir):
    """{relative path: sha256 hex} of the package's wheel RECORD (pristine-install check)."""
    import base64
    import csv
    site = package_dir.parent
    records = sorted(site.glob(f"*.dist-info/RECORD"))
    for record in records:
        rows = {}
        for row in csv.reader(record.read_text().splitlines()):
            if len(row) >= 2 and row[0].startswith(package_dir.name + "/") and row[1].startswith("sha256="):
                digest = base64.urlsafe_b64decode(row[1][7:] + "==").hex()
                rows[row[0][len(package_dir.name) + 1:]] = digest
        if rows:
            return record, rows
    return None, {}


def rule(table, group, rel):
    for g, pattern, *reason in table:
        if g == group and fnmatch.fnmatch(rel, pattern):
            return reason[0] if reason else ""
    return None


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for x in data:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def empty_sections(data, names):
    """Zero the named ELF64 sections and set their size to 0, and do the same for the
    relocation sections (SHT_RELA, NVIDIA's 0x70000082) that apply to them; the file
    layout and every other byte stay. Returns the emptied section names."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    e_shoff, = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)

    def sh(i):
        return e_shoff + i * e_shentsize

    stroff, = struct.unpack_from("<Q", data, sh(e_shstrndx) + 0x18)

    def name_of(i):
        off, = struct.unpack_from("<I", data, sh(i))
        return data[stroff + off:data.index(b"\0", stroff + off)].decode()

    targets = {i for i in range(e_shnum) if name_of(i) in names}
    relocs = set()
    for i in range(e_shnum):
        sh_type, = struct.unpack_from("<I", data, sh(i) + 4)
        sh_info, = struct.unpack_from("<I", data, sh(i) + 0x2C)
        if sh_type in (4, 0x70000082) and sh_info in targets:
            relocs.add(i)
    for i in targets | relocs:
        off, size = struct.unpack_from("<QQ", data, sh(i) + 0x18)
        data[off:off + size] = bytes(size)
        struct.pack_into("<Q", data, sh(i) + 0x20, 0)
    return sorted(name_of(i) for i in targets | relocs)


def strip_paths(value):
    """A manifest without the keys whose value holds a host path; the runtime roots too."""
    if isinstance(value, dict):
        return {k: strip_paths(v) for k, v in value.items()
                if k not in RUNTIME_ROOTS and not host_path(json.dumps(v).encode())}
    if isinstance(value, list):
        return [strip_paths(v) for v in value if not host_path(json.dumps(v).encode())]
    return value


def drop_entries(value, excluded):
    """Without the {sha256, ..} entries that describe an excluded file."""
    if isinstance(value, dict):
        return {k: drop_entries(v, excluded) for k, v in value.items()
                if not (isinstance(v, dict) and v.get("sha256") in excluded)}
    if isinstance(value, list):
        return [drop_entries(v, excluded) for v in value]
    return value


def rehash(value, changed):
    """Update every {sha256, bytes, fnv1a64} entry whose sha256 names a changed file."""
    if isinstance(value, dict):
        if value.get("sha256") in changed:
            new = changed[value["sha256"]]
            value = dict(value, sha256=new["sha256"])
            if "bytes" in value:
                value["bytes"] = new["bytes"]
            if "fnv1a64" in value:
                value["fnv1a64"] = new["fnv1a64"]
        return {k: rehash(v, changed) for k, v in value.items()}
    if isinstance(value, list):
        return [rehash(v, changed) for v in value]
    return value


def collect(stage, out, rebuilt, check):
    report = {"groups": {}, "runtime_roots": {}, "errors": []}
    for group, src in sorted(groups_of(stage).items()):
        files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file())
        rows, changed, waiting, excluded = {}, {}, [], set()
        for rel in files:
            data = bytearray((src / rel).read_bytes())
            row = {"sha256_before": sha256(data)}
            if rel == "manifest.json":
                row["action"] = "manifest"
            elif (reason := rule(EXCLUDE, group, rel)) is not None:
                row.update(action="exclude", reason=reason)
                excluded.add(row["sha256_before"])
            elif (reason := rule(REBUILD, group, rel)) is not None:
                given = rebuilt / group / rel if rebuilt else None
                if given and given.is_file():
                    data = bytearray(given.read_bytes())
                    row.update(action="rebuild", reason=reason, rebuilt=str(given))
                else:
                    row.update(action="rebuild", reason=reason, waiting=True)
                    waiting.append(rel)
            elif rule([(g, p, "") for g, p in EMPTY_LINES], group, rel) is not None and host_path(data):
                row.update(action="empty-lines", emptied=empty_sections(data, LINE_TABLES))
            else:
                row["action"] = "ship"
            if row["action"] in ("ship", "empty-lines", "rebuild") and not row.get("waiting"):
                if host_path(data):
                    report["errors"].append(f"{group}/{rel}: host path left after {row['action']}")
                row["sha256"] = sha256(data)
                if row["sha256"] != row["sha256_before"]:
                    changed[row["sha256_before"]] = {"sha256": row["sha256"], "bytes": len(data), "fnv1a64": fnv1a64(data)}
                if not check:
                    dst = out / group / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                    shutil.copymode(src / rel, dst)
            rows[rel] = row
        if "manifest.json" in rows:
            raw = json.loads((src / "manifest.json").read_bytes())
            roots = {k: raw[k] for k in RUNTIME_ROOTS if k in raw}
            if roots:
                report["runtime_roots"][group] = sorted(roots)
            manifest = rehash(drop_entries(strip_paths(raw), excluded - {row["sha256"] for row in rows.values() if "sha256" in row}), changed)
            text = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
            if host_path(text):
                report["errors"].append(f"{group}/manifest.json: host path left")
            rows["manifest.json"]["sha256"] = sha256(text)
            if not check:
                (out / group).mkdir(parents=True, exist_ok=True)
                (out / group / "manifest.json").write_bytes(text)
        if group == "deepgemm-runtime":
            # Shipped as the wheel installed it: every file must match the wheel's RECORD.
            record, expected = wheel_record(src)
            for rel, row in rows.items():
                if row["action"] == "ship" and expected.get(rel) != row["sha256_before"]:
                    report["errors"].append(f"{group}/{rel}: not as the wheel RECORD lists it ({record})")
        report["groups"][group] = {"source": str(src), "complete": not waiting, "waiting": waiting, "files": rows}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rebuilt", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    stage = json.loads(a.stage.read_bytes())
    if not a.check:
        a.out.mkdir(parents=True, exist_ok=True)
    report = collect(stage, a.out, a.rebuilt, a.check)
    summary = {g: {"complete": r["complete"], "waiting": len(r["waiting"]),
                   "actions": {x: sum(1 for f in r["files"].values() if f["action"] == x)
                               for x in ("ship", "empty-lines", "rebuild", "exclude", "manifest")}}
               for g, r in report["groups"].items()}
    if not a.check:
        (a.out / "COLLECT.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"groups": summary, "runtime_roots": report["runtime_roots"], "errors": report["errors"]}, indent=1))
    if report["errors"]:
        return 1
    return 0 if all(g["complete"] for g in report["groups"].values()) else 3


if __name__ == "__main__":
    sys.exit(main())
