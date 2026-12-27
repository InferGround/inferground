#!/usr/bin/env python3
"""Collect the K-class kernel artifacts one official Pro run actually used.

The Pro worker today reads its kernels from out-of-tree caches named by
environment variables and per-run manifests (PRO_R1_NATIVE_B32_FULL_MANIFEST,
IG_PRO_D4A_MANIFEST, the run's packed-assets.json, megamoe-assets.json, ...).
This script walks every manifest of one official run, closes over every file
they reference, and sorts each file into exactly one class:

  skip     toolchain, system or binary files (nvcc, gcc, libc, the ig-pro
           binaries): build receipts reference them, the worker does not load
           them from a release asset;
  wheel    libraries a `kind = "runtime"` entry of kernels.toml already
           fetches from PyPI (torch, CUDA runtime, CuTe DSL runtime, tvm-ffi,
           NCCL); never redistributed;
  asset    files that go into one of the Pro release assets (groups below):
           generated kernels (SGLang JIT, TileLang, Triton cubins, DeepGEMM
           JIT cache) and InferGround's own bridges, plus three redistributable
           vendor libraries (TileLang's TVM runtime, sgl-deep-gemm `_C.so`,
           sgl-flash-mla `_C_legacy.abi3.so`).

An unclassified file is an error, so nothing slips into or out of a release
unnoticed. Recorded sha256 values are checked, and every ELF's NEEDED list must
resolve to a system library, a runtime wheel or a file of the same group.

Staged copies are fixed up for publication: an ELF's RUNPATH is rewritten in
place to $ORIGIN-relative directories of inferground-kernels/runtime/ (only the
wheels its NEEDED list names) and published as a DT_RPATH (the tag flipped in
place, as `patchelf --force-rpath` would), so the loader takes those directories
before LD_LIBRARY_PATH and for the libraries they load too; a search path that
names only system directories (/usr/...) is cleared instead, as it would come
before the runtime directories. The first two components of every internal
absolute path (/home/<user>/, /data/<dir>/, ...) plus every path component
containing a name of the layout's mask_components are masked with same-length
underscores in every file, so offsets and sizes do not change and no host path
or user name ships. The originals stay untouched; RELOCATION.json records both
hashes.

For each group it writes <stage>/assets/<group>/...; <stage>/internal/ gets the
per-run manifests and RELOCATION.json (original absolute path -> group, path
inside the asset, sha256, bytes). internal/ names host paths and is never
packed or published. The worker change that reads assets from
inferground-kernels/dsv4pro/<group> instead of the environment uses
RELOCATION.json.

Regeneration: the files are produced on a B200 by the official launcher's
preparation scripts (scripts/dsv4/native-*.py at the pinned SGLang 297e54fd,
TileLang 0.1.12, Triton 3.8.0); rerun this script on that run's raw directory
and pack each group with scripts/oss/release-assets.py (specs in assets/).

Usage:
  collect-k-assets.py --raw RUN_RAW_DIR --recipe RECIPE.json --layout HOST.json --stage DIR
                      [--specs models/dsv4/b200x8/dsv4pro-serve/assets] [--lock models/dsv4/b200x8/dsv4pro-serve/kernels.toml]
                      [--summary-only]
  collect-k-assets.py --check inferground-kernels/dsv4pro/<group> ...
  collect-k-assets.py --force-rpath UNPACKED_ASSET_DIR ... --stage DIR --specs DIR

--force-rpath applies the DT_RPATH step to groups published before it existed,
without the run they were collected from: each unpacked asset (its top
directory) is copied to <stage>/assets/<group> without the MANIFEST.json and
LICENSES/ that packing adds, its DT_RUNPATH entries become DT_RPATH, the nested
manifests follow the new hashes, the group's RELOCATION.json keeps the hashes
the files had before (previous_sha256) and COLLECT.json is rewritten, and a new
spec with the new pin is written. Pack each group from the stage as usual.

Nested manifests: producer manifests and receipts inside a group record hashes
from before staging; they are rewritten to the published hashes (see "nested
manifests" below), each group gets RELOCATION.json (path, byte ranges and
hashes before / after, never the masked text) and COLLECT.json (rewritten
manifests, hashes of files outside the group), and every in-group hash must
match the packed file or the collection fails. --check repeats that check on
an installed group.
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
from pathlib import Path

# Host layout (where one host's caches live, which absolute prefixes are
# toolchain or binaries, and which further path components name a user or a
# host): read from --layout, a JSON file kept outside the repository, so no host
# path or user name appears here. Format:
#   {"group_roots": [["b32-graph", "/abs/cache/full-b32"], ...],   most specific first
#    "skip_prefixes": ["/usr/", "/abs/bin/", ...],
#    "runtime_dir_prefixes": ["/abs/exchange/dsv4-pro-runtime-"],  directories whose whole tree is used
#    "mask_components": ["name", ...],                            masked wherever they appear in a path
#    "extra_trees": [{"group": "jit-cache", "dest": "frequencies/9472", "root": "/abs/dir",
#                     "include": ["*"], "verbatim": true,
#                     "sha256": {"main.bin": "<hex>", ...}, "sha256_list": "manifest.txt"}, ...]}
# extra_trees adds files no run manifest names (inputs the official launcher
# seeds into a per-rank directory before the worker starts): every file under
# `root` matching `include` goes to <group>/<dest>/<path relative to root>.
# `sha256` / `sha256_list` (lines "<path relative to root> <hex>") pin them; a
# verbatim tree is copied byte for byte and must contain nothing to mask.
GROUP_ROOTS: list[tuple[str, str]] = []
SKIP_PREFIXES: tuple[str, ...] = ("/usr/", "/lib/", "/lib64/")
RUNTIME_DIR_PREFIXES: tuple[str, ...] = ()
EXTRA_TREES: list[dict] = []
# Inside a run's raw directory (relative prefixes).
RAW_GROUPS = [
    ("jit-cache", "stage2-cache/"),
    ("jit-cache", "expert-assets/sglang-jit/"),
    ("megamoe", "expert-assets/"),
    ("packed-attention", "packed-build/"),
    ("packed-attention", "r2-flash-bridge/"),
    ("packed-attention", "r2-writer-bridge/"),
    ("full-prefill", "r3-c4np-bridge/"),
    ("full-prefill", "r3-compressor-bridge/"),
    ("megamoe", "r3-megamoe-bridge/"),
]
VENDOR = {
    "tilelang/lib/libtvm_runtime.so": "vendor",
    "deep_gemm/_C.so": "vendor",
    "flash_mla/_C_legacy.abi3.so": "vendor",
}
# Libraries some caches carry a copy of although a runtime wheel provides
# them; matched by file name wherever they sit. libcute_dsl_runtime.so is
# NVIDIA proprietary and must never enter a release asset.
WHEEL_BASENAMES = {
    "libcute_dsl_runtime.so": "cutlass-dsl-cu13",
    "libtvm_ffi.so": "tvm-ffi",
}
# Libraries several caches carry identical copies of; one copy ships in the
# vendor group next to its own dependencies (TileLang's TVM runtime needs the
# libstub_*.so beside it).
VENDOR_BASENAMES = {"libtvm_runtime.so": "tilelang/lib/libtvm_runtime.so"}
WHEEL = {
    "/torch/lib/": "torch",
    "/nvidia/cu13/lib/": "cuda-runtime",
    "/nvidia_cutlass_dsl/": "cutlass-dsl-cu13",
    "/tvm_ffi/lib/": "tvm-ffi",
    "/nvidia/nccl/lib/": "nccl",
}
SKIP_SUFFIXES = ("/venv/bin/python", "/done.json", "/source/python/sglang/__init__.py")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def closure(raw: Path, env: dict) -> tuple[dict[str, str | None], list[str]]:
    """Every referenced file -> recorded sha256 (or None), plus directory roots."""
    files: dict[str, str | None] = {}
    dirs: list[str] = []
    seen: set[str] = set()

    def visit(value):
        if isinstance(value, dict):
            path, digest = value.get("path"), value.get("sha256")
            if isinstance(path, str) and os.path.isfile(path) and isinstance(digest, str) and len(digest) == 64:
                files[path] = digest
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and value.startswith("/") and os.path.isfile(value):
            files.setdefault(value, None)
            if value.endswith(".json") and value not in seen:
                seen.add(value)
                try:
                    visit(json.loads(Path(value).read_text()))
                except (ValueError, OSError):
                    pass

    for path in sorted(raw.glob("*.json")):
        seen.add(str(path))
        files.setdefault(str(path), None)
        visit(json.loads(path.read_text()))
    for key, value in sorted(env.items()):
        if not (isinstance(value, str) and value.startswith("/")):
            continue
        if os.path.isdir(value):
            dirs.append(value)
        elif value.endswith(".json") and os.path.isfile(value):
            visit(value)
            relative_manifest(Path(value), files)
        elif os.path.isfile(value):
            files.setdefault(value, None)
    return files, dirs


def relative_manifest(manifest: Path, files: dict[str, str | None]) -> None:
    """Manifests that list files relative to their own directory (d4a:
    `groups.<name>.files.<relative path>.sha256`)."""
    try:
        data = json.loads(manifest.read_text())
    except (ValueError, OSError):
        return
    for group in (data.get("groups") or {}).values():
        if not isinstance(group, dict):
            continue
        for rel, meta in (group.get("files") or {}).items():
            path = manifest.parent / rel
            if path.is_file():
                digest = meta.get("sha256") if isinstance(meta, dict) else None
                files[str(path)] = digest


def classify(path: str, raw: Path) -> tuple[str, str | None, str | None]:
    """(class, group or wheel name, path inside the asset)."""
    if path.startswith(SKIP_PREFIXES) or path.endswith(SKIP_SUFFIXES):
        return "skip", None, None
    if os.path.basename(path) in WHEEL_BASENAMES:
        return "wheel", WHEEL_BASENAMES[os.path.basename(path)], None
    for marker, wheel in WHEEL.items():
        if marker in path:
            return "wheel", wheel, None
    if os.path.basename(path) in VENDOR_BASENAMES:
        return "asset", "vendor", VENDOR_BASENAMES[os.path.basename(path)]
    for tail, group in VENDOR.items():
        if path.endswith("/site-packages/" + tail):
            return "asset", group, tail
    raw_prefix = str(raw) + "/"
    if path.startswith(raw_prefix):
        rel = path[len(raw_prefix):]
        for group, prefix in RAW_GROUPS:
            if rel.startswith(prefix):
                return "asset", group, "run/" + rel
        if rel.count("/") == 0:
            # Per-run manifests hold internal absolute paths: kept for the
            # relocation table only, never packed.
            return "internal", "manifests", rel
    for group, root in GROUP_ROOTS:
        root = root.rstrip("/") + "/"
        if path.startswith(root):
            return "asset", group, path[len(root):]
    return "unknown", None, None


# --- ELF fix-ups ------------------------------------------------------------

SYSTEM_SONAMES = {
    "libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0", "libgcc_s.so.1",
    "libstdc++.so.6", "ld-linux-x86-64.so.2", "libgomp.so.1", "libcuda.so.1",
}
# Soname prefix -> directory under inferground-kernels/runtime/ (the runtime
# entries of kernels.toml: dest, then the wheel's own layout).
WHEEL_SONAMES = [
    ("libtorch", "torch/torch/lib"), ("libc10", "torch/torch/lib"), ("libshm", "torch/torch/lib"),
    ("libcudart.so", "cuda/nvidia/cu13/lib"), ("libnvrtc", "nvrtc/nvidia/cu13/lib"),
    ("libcublasLt", "cublas/nvidia/cu13/lib"), ("libcublas", "cublas/nvidia/cu13/lib"),
    ("libcudnn", "cudnn/nvidia/cudnn/lib"), ("libcufft", "cufft/nvidia/cu13/lib"),
    ("libcurand", "curand/nvidia/cu13/lib"), ("libcusparseLt", "cusparselt/nvidia/cusparselt/lib"),
    ("libcusparse", "cusparse/nvidia/cu13/lib"), ("libcufile", "cufile/nvidia/cu13/lib"),
    ("libnvJitLink", "nvjitlink/nvidia/cu13/lib"), ("libcupti", "cupti/nvidia/cu13/lib"),
    ("libnccl", "nccl/nvidia/nccl/lib"), ("libnvshmem", "nvshmem/nvidia/nvshmem/lib"),
    ("libtvm_ffi.so", "tvm-ffi/tvm_ffi/lib"),
]
# The first two path components that identify a host or a user; masked with
# same-length underscores so no internal path or user name ships.
INTERNAL_PATH = re.compile(rb"/(?:home|data|srv|tmp)/[A-Za-z0-9._-]+/")
# Further path components that name a user or an internal host directory
# (built from the layout's mask_components).
INTERNAL_COMPONENT: re.Pattern | None = None
# A Windows user directory seen through WSL (/mnt/<drive>/Users/<name>/), masked like the
# first two components above (11-28: release asset scan rule for WSL paths).
WSL_USER_PATH = re.compile(rb"/mnt/[A-Za-z]/Users/[A-Za-z0-9._ -]+/")
# Any path component naming the project's former name or its organisation (11-28): masked
# whole, wherever it appears in a path.
NAME_COMPONENT = re.compile(rb"/[A-Za-z0-9._-]*(?i:inferground|deepinsight)[A-Za-z0-9._-]*(?=[/\x00\"'\s:;]|$)")


def load_layout(path: Path) -> None:
    global GROUP_ROOTS, SKIP_PREFIXES, RUNTIME_DIR_PREFIXES, INTERNAL_COMPONENT, EXTRA_TREES
    layout = json.loads(path.read_text())
    GROUP_ROOTS = [(group, root) for group, root in layout["group_roots"]]
    SKIP_PREFIXES = tuple(dict.fromkeys(SKIP_PREFIXES + tuple(layout.get("skip_prefixes", []))))
    RUNTIME_DIR_PREFIXES = tuple(layout.get("runtime_dir_prefixes", []))
    EXTRA_TREES = list(layout.get("extra_trees", []))
    names = [re.escape(n.encode()) for n in layout.get("mask_components", [])]
    if names:
        INTERNAL_COMPONENT = re.compile(rb"/[A-Za-z0-9._-]*(?:" + b"|".join(names)
                                        + rb")[A-Za-z0-9._-]*(?=[/\x00\"'\s:;]|$)")


def extra_tree_files(tree: dict) -> list[tuple[str, str, str]]:
    """(absolute path, path inside the asset, pinned sha256) of one extra tree."""
    root = Path(tree["root"])
    pins = dict(tree.get("sha256", {}))
    if tree.get("sha256_list"):
        for line in (root / tree["sha256_list"]).read_text().splitlines():
            if line.strip():
                rel, digest = line.split()
                pins.setdefault(rel, digest)
    found = sorted({p for pat in tree.get("include", ["**/*"]) for p in root.glob(pat) if p.is_file()})
    if not found:
        raise SystemExit(f"EXTRA_TREE_EMPTY {tree['group']}/{tree['dest']}")
    out = []
    for path in found:
        rel = str(path.relative_to(root))
        if rel not in pins:
            raise SystemExit(f"EXTRA_TREE_UNPINNED {tree['group']}/{tree['dest']}/{rel}")
        out.append((str(path), str(Path(tree["dest"]) / rel), pins[rel]))
    return out


def elf_dynamic(path: str) -> tuple[list[str], str | None]:
    out = subprocess.run(["readelf", "-d", path], capture_output=True, text=True).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[(.*)\]", out)
    runpath = re.search(r"\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[(.*)\]", out)
    return needed, runpath.group(1) if runpath else None


def wheel_dir(soname: str) -> str | None:
    for prefix, directory in WHEEL_SONAMES:
        if soname.startswith(prefix):
            return directory
    return None


def new_runpath(inner_dir: str, group: str, needed: list[str], local: set[str]) -> str:
    """$ORIGIN-relative RUNPATH for a file at inferground-kernels/dsv4pro/<group>/<inner_dir>."""
    depth = 2 + (len(Path(inner_dir).parts) if inner_dir not in ("", ".") else 0)
    up = "$ORIGIN/" + "../" * depth
    entries: list[str] = []
    if any(name in local for name in needed):
        entries.append("$ORIGIN")
    for name in needed:
        directory = wheel_dir(name)
        if directory is not None:
            entry = up + "runtime/" + directory
            if entry not in entries:
                entries.append(entry)
    return ":".join(entries)


def rewrite_runpath(data: bytearray, old: str, new: str, path: str) -> dict | None:
    if all(entry.startswith("/usr/") for entry in old.split(":") if entry):
        # Only the system CUDA toolkit (C1 requires CUDA 13): nothing internal.
        return None
    raw_old, raw_new = old.encode(), new.encode()
    if len(raw_new) > len(raw_old):
        raise SystemExit(f"RUNPATH_TOO_LONG {path}: {len(raw_new)} > {len(raw_old)}")
    at = data.find(raw_old + b"\0")
    if at < 0 or data.find(raw_old + b"\0", at + 1) >= 0:
        raise SystemExit(f"RUNPATH_NOT_UNIQUE {path}")
    data[at:at + len(raw_old)] = raw_new + b"\0" * (len(raw_old) - len(raw_new))
    return {"kind": "runpath", "offset": at, "length": len(raw_old)}


DT_NULL, DT_RPATH, DT_RUNPATH = 0, 15, 29


def force_rpath(data: bytearray, path: str) -> list[dict]:
    """Turn the DT_RUNPATH entry of an ELF64 little-endian file into DT_RPATH in
    place (same entry, same string); a value naming only system directories is
    cleared. Returns the edits (offset, length), empty when there is no RUNPATH."""
    import struct
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2 or data[5] != 1:
        return []
    shoff, = struct.unpack_from("<Q", data, 40)
    shentsize, shnum = struct.unpack_from("<HH", data, 58)
    # (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, ...)
    sections = [struct.unpack_from("<IIQQQQII", data, shoff + i * shentsize) for i in range(shnum)]
    dynamic = [s for s in sections if s[1] == 6]
    if not dynamic:
        return []
    if len(dynamic) > 1:
        raise SystemExit(f"DYNAMIC_NOT_UNIQUE {path}")
    dyn = dynamic[0]
    strtab_offset = sections[dyn[6]][4]
    entries = []
    for offset in range(dyn[4], dyn[4] + dyn[5], 16):
        tag, value = struct.unpack_from("<qQ", data, offset)
        if tag == DT_NULL:
            break
        entries.append((offset, tag, value))
    runpaths = [e for e in entries if e[1] == DT_RUNPATH]
    if not runpaths:
        return []
    if len(runpaths) > 1 or any(e[1] == DT_RPATH for e in entries):
        raise SystemExit(f"RPATH_AMBIGUOUS {path}")
    offset, _, value = runpaths[0]
    struct.pack_into("<q", data, offset, DT_RPATH)
    edits = [{"kind": "rpath-tag", "offset": offset, "length": 8}]
    at = strtab_offset + value
    end = data.index(b"\0", at)
    text = data[at:end].decode()
    if text and all(entry.startswith("/usr/") for entry in text.split(":") if entry):
        # Any other dynamic string inside this one would change with it.
        string_tags = (1, 14, 15, 29)  # NEEDED, SONAME, RPATH, RUNPATH
        if any(t in string_tags and at <= strtab_offset + v < end for o, t, v in entries if o != offset):
            raise SystemExit(f"RPATH_STRING_SHARED {path}")
        data[at:end] = b"\0" * (end - at)
        edits.append({"kind": "rpath-system-dirs-cleared", "offset": at, "length": end - at})
    return edits


def mask_internal_paths(data: bytearray) -> list[dict]:
    """Mask in place; returns the masked byte ranges (offset, length), never the masked text."""
    edits = []
    for match in list(INTERNAL_PATH.finditer(bytes(data))):
        start, end = match.span()
        data[start + 1:end - 1] = b"_" * (end - start - 2)
        edits.append({"kind": "mask", "offset": start + 1, "length": end - start - 2})
    for match in list(WSL_USER_PATH.finditer(bytes(data))):
        start, end = match.span()
        data[start + 1:end - 1] = b"_" * (end - start - 2)
        edits.append({"kind": "mask", "offset": start + 1, "length": end - start - 2})
    for pattern in [INTERNAL_COMPONENT, NAME_COMPONENT]:
        for match in list(pattern.finditer(bytes(data))) if pattern else []:
            start, end = match.span()
            data[start + 1:end] = b"_" * (end - start - 1)
            edits.append({"kind": "mask", "offset": start + 1, "length": end - start - 1})
    return edits


# --- nested manifests ------------------------------------------------------
#
# Several groups carry the manifests and receipts their producers wrote
# (verify-graph/manifest.json, triton receipts, the b32 / full-prefill /
# deepgemm-runtime manifests, the MegaMoE receipt). They record the sha256 of
# files before masking and RUNPATH rewriting, so after staging they are
# rewritten: every hash of an in-group file is replaced by its published
# value (sizes follow), the top level gains relocated_by / relocation_table,
# and the result is checked. Hashes of anything outside the group (sources,
# wheels, inputs) stay as recorded and are listed in COLLECT.json.

RELOCATION_TABLE = "RELOCATION.json"
COLLECT_FILE = "COLLECT.json"
# Files of a group that are not producer manifests: the two tables above and
# release-assets.py's MANIFEST.json.
OWN_FILES = {RELOCATION_TABLE, COLLECT_FILE, "MANIFEST.json"}
HEX64 = re.compile(r"[0-9a-f]{64}")
SIZE_KEYS = ("bytes", "size", "size_bytes")


def hash_refs(node, trail: tuple = ()):
    """(container, key, trail) of every 64-hex string value, whatever its key
    (manifests also map paths straight to hashes: files[<path>] = <hex>)."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, value in items:
        sub = trail + (str(key),)
        if isinstance(value, str):
            if HEX64.fullmatch(value):
                yield node, key, sub
        else:
            yield from hash_refs(value, sub)


def names_a_hash(node, trail: tuple) -> bool:
    """Whether a 64-hex value is recorded as a file hash (for COLLECT.json's
    external references; other 64-hex values, cache keys for example, are not listed)."""
    return any("sha" in part.lower() for part in trail) or (len(trail) >= 2 and trail[-2] == "files")


def pointer(trail: tuple) -> str:
    return "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in trail)


def dump_json(doc) -> bytes:
    # Key order kept, fixed indent, trailing newline: repacking gives the same pin.
    return (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode()


def load_json(data: bytes):
    try:
        return json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return None


def locate(inner_json: str, locator: str, inners: set[str]) -> str | None:
    """The in-group file a manifest entry names, if any: an absolute (masked)
    path ending in a group path, or a path relative to the manifest."""
    if locator.startswith("/"):
        best = None
        for inner in inners:
            if locator.endswith("/" + inner) and (best is None or len(inner) > len(best)):
                best = inner
        return best
    joined = os.path.normpath(os.path.join(os.path.dirname(inner_json), locator))
    return joined if joined in inners else None


def entry_target(inner_json: str, node, trail: tuple, inners: set[str]) -> str | None:
    """The in-group file a hash entry's own locator names: the key it sits
    under, or a path / file field beside it."""
    if not isinstance(node, dict):
        return None
    locators = [trail[-2]] if len(trail) >= 2 else []
    locators += [node[k] for k in ("path", "file") if isinstance(node.get(k), str)]
    for locator in locators:
        target = locate(inner_json, locator, inners)
        if target is not None:
            return target
    return None


def check_group(root: Path, current: dict[str, str], stale: set[str], skip: set[str]) -> tuple[list[str], list[dict]]:
    """Problems and external references of the nested manifests of one group.

    current: path inside the group -> actual sha256; stale: hashes in-group
    files had before publication. Two independent checks: the parsed one
    below, and a byte search: no file of the group except the two tables may
    contain a pre-publication hash anywhere."""
    problems, external = [], []
    inners = set(current)
    published = set(current.values())
    old = sorted(sha for sha in stale if sha not in published)
    for inner in sorted(inners):
        if inner in (RELOCATION_TABLE, COLLECT_FILE):
            continue
        data = (root / inner).read_bytes()
        for sha in old:
            if sha.encode() in data:
                problems.append(f"STALE_HASH_BYTES {inner} {sha}")
    for inner in sorted(inners):
        if not inner.endswith(".json") or inner in OWN_FILES or inner in skip:
            continue
        doc = load_json((root / inner).read_bytes())
        if doc is None:
            continue
        for node, key, trail in hash_refs(doc):
            value = node[key]
            if value in stale and value not in published:
                problems.append(f"STALE_NESTED_SHA {inner}{pointer(trail)}")
                continue
            target = entry_target(inner, node, trail, inners)
            if target is not None and current[target] != value:
                problems.append(f"NESTED_SHA_MISMATCH {inner}{pointer(trail)} names {target}")
            elif value not in published and names_a_hash(node, trail):
                external.append({"file": inner, "pointer": pointer(trail), "sha256": value})
    return problems, external


def relocate_manifests(root: Path, records: dict[str, dict], verbatim: set[str]) -> list[str]:
    """Rewrite the nested manifests of one staged group in place (records:
    path inside the group -> relocation record, updated). Returns the rewritten paths."""
    # Every hash a file has had -> its byte count then; rewriting a manifest
    # changes its own hash, which other manifests may record, so iterate.
    history = {inner: {**r.get("previous", {}), r["source_sha256"]: r["source_bytes"], r["sha256"]: r["bytes"]}
               for inner, r in records.items()}
    rewritten: list[str] = []
    for _ in range(16):
        stale: dict[str, list[tuple[str, int]]] = {}
        for inner, seen in sorted(history.items()):
            for sha, size in seen.items():
                if sha != records[inner]["sha256"]:
                    stale.setdefault(sha, []).append((inner, size))
        changed = False
        for inner in sorted(records):
            if not inner.endswith(".json") or inner in verbatim:
                continue
            data = (root / inner).read_bytes()
            doc = load_json(data)
            if doc is None:
                continue
            hits = 0
            for node, key, trail in list(hash_refs(doc)):
                if node[key] in stale:
                    # One source file staged at two places can end up with two
                    # published hashes (different RUNPATH depth): the entry's
                    # own locator decides, and an undecidable entry fails.
                    candidates = stale[node[key]]
                    named = entry_target(inner, node, trail, set(records))
                    picked = [c for c in candidates if c[0] == named]
                    if not picked:
                        if len({records[c[0]]["sha256"] for c in candidates}) > 1:
                            raise SystemExit(f"AMBIGUOUS_NESTED_SHA {inner}{pointer(trail)}: "
                                             f"{sorted(c[0] for c in candidates)}")
                        picked = candidates
                    target, old_size = picked[0]
                    node[key] = records[target]["sha256"]
                    hits += 1
                    if isinstance(node, dict):
                        for size_key in SIZE_KEYS:
                            if node.get(size_key) == old_size:
                                node[size_key] = records[target]["bytes"]
            if not hits:
                continue
            if isinstance(doc, dict):
                doc["relocated_by"] = REGENERATE
                doc["relocation_table"] = RELOCATION_TABLE
            new = dump_json(doc)
            if new == data:
                continue
            (root / inner).write_bytes(new)
            digest = hashlib.sha256(new).hexdigest()
            records[inner].update(sha256=digest, bytes=len(new))
            records[inner].setdefault("edits", []).append({"kind": "json-sha256", "count": hits})
            history[inner][digest] = len(new)
            if inner not in rewritten:
                rewritten.append(inner)
            changed = True
        if not changed:
            return sorted(rewritten)
    raise SystemExit(f"NESTED_MANIFESTS_DO_NOT_CONVERGE {root}")


def write_group_tables(root: Path, records: dict[str, dict], rewritten: list[str], verbatim: set[str]) -> list[str]:
    """RELOCATION.json and COLLECT.json of one group, then the self-check."""
    table = {"relocated_by": REGENERATE, "files": {
        inner: {"source_sha256": r["source_sha256"], "sha256": r["sha256"], "source_bytes": r["source_bytes"],
                "bytes": r["bytes"], "edits": r.get("edits", []),
                **({"previous_sha256": sorted(r["previous"])} if r.get("previous") else {})}
        for inner, r in sorted(records.items()) if r["source_sha256"] != r["sha256"] or r.get("edits")}}
    (root / RELOCATION_TABLE).write_bytes(dump_json(table))
    current = {inner: r["sha256"] for inner, r in records.items()}
    stale = {r["source_sha256"] for r in records.values()} | {sha for r in records.values() for sha in r.get("previous", {})}
    problems, external = check_group(root, current, stale, set())
    collect = {"collector": REGENERATE, "relocation_table": RELOCATION_TABLE,
               "rewritten_manifests": rewritten, "external_refs": external}
    (root / COLLECT_FILE).write_bytes(dump_json(collect))
    return problems


def check_installed(root: Path) -> list[str]:
    """--check: the nested manifests of an installed or unpacked group."""
    current = {str(p.relative_to(root)): sha256(str(p)) for p in root.rglob("*") if p.is_file()}
    table = load_json((root / RELOCATION_TABLE).read_bytes()) if (root / RELOCATION_TABLE).is_file() else None
    stale = {r["source_sha256"] for r in (table or {}).get("files", {}).values()}
    stale |= {sha for r in (table or {}).get("files", {}).values() for sha in r.get("previous_sha256", [])}
    problems, _ = check_group(root, current, stale, set())
    return problems


def force_rpath_group(unpacked: Path, stage_assets: Path, specs: Path | None) -> tuple[str, list[str]]:
    """--force-rpath on one unpacked published asset. Returns the group and the problems."""
    manifest = json.loads((unpacked / "MANIFEST.json").read_text())
    group = manifest["name"]
    if group not in GROUP_META:
        raise SystemExit(f"NO_LICENSE_META {group}")
    root = stage_assets / group
    if root.exists():
        raise SystemExit(f"STAGE_EXISTS {root}")
    shutil.copytree(unpacked, root, symlinks=True, ignore=lambda d, names: (
        {"MANIFEST.json", "LICENSES"} if Path(d) == unpacked else set()))
    problems = check_installed(root)
    if problems:
        return group, problems
    table = load_json((root / RELOCATION_TABLE).read_bytes()) or {}
    collect = load_json((root / COLLECT_FILE).read_bytes()) or {}
    old = table.get("files", {})
    records: dict[str, dict] = {}
    needed: set[str] = set()
    for p in sorted(root.rglob("*")):
        inner = str(p.relative_to(root))
        if not p.is_file() or inner in OWN_FILES:
            continue
        data = bytearray(p.read_bytes())
        digest, size = hashlib.sha256(data).hexdigest(), len(data)
        r = old.get(inner, {"source_sha256": digest, "source_bytes": size, "edits": []})
        r = {"source_sha256": r["source_sha256"], "source_bytes": r["source_bytes"], "sha256": digest, "bytes": size,
             "edits": list(r.get("edits", [])),
             "previous": {sha: size for sha in r.get("previous_sha256", [])}}
        if data[:4] == b"\x7fELF":
            needed.update(elf_dynamic(str(p))[0])
            edits = force_rpath(data, str(p))
            if edits:
                p.write_bytes(bytes(data))
                r["previous"][digest] = size
                r["sha256"] = hashlib.sha256(data).hexdigest()
                r["edits"] += edits
        records[inner] = r
    # Only the manifests the collector rewrote may change: any other names
    # bytes a consumer pins (a verbatim tree), which must not be rewritten.
    before = set(collect.get("rewritten_manifests", []))
    others = {inner for inner in records if inner.endswith(".json") and inner not in before}
    rewritten = relocate_manifests(root, records, others)
    problems = write_group_tables(root, records, sorted(before | set(rewritten)), others)
    if not problems and specs is not None:
        write_spec(specs, group, root, needed)
    return group, problems


# --- release-asset specs ----------------------------------------------------

LIC = "models/dsv4/b200x8/dsv4pro-serve/LICENSES/"
REGENERATE = "models/dsv4/b200x8/dsv4pro-serve/tools/collect-k-assets.py"
TOOLCHAIN = {"sglang": "297e54fd105e974cdf401e5b4d20253a22c16f90", "tilelang": "0.1.12", "triton": "3.8.0",
             "sgl-deep-gemm": "0.2.3.post2", "sgl-flash-mla": "1.0.0", "nvcc": "13.0.88", "python": "3.12"}
# The cute-norm group is not collected from a run: its two cubins come from the CuTe DSL
# compiler (tools/cute-norm-generate.py, which a build without the prebuilt asset runs too).
GROUP_REGENERATE = {"cute-norm": "models/dsv4/b200x8/dsv4pro-serve/tools/cute-norm-generate.py"}
GROUP_TOOLCHAIN = {"cute-norm": {"nvidia-cutlass-dsl": "4.8.0", "flashinfer": "0.7.2", "python": "3.12",
                                 "arch": "sm_100a"}}
# group -> (SPDX expression of the files, license texts). Generated kernels
# carry the license of the source they were generated from; InferGround's own
# bridges are Apache-2.0 and ship with the repository NOTICE (Apache-2.0
# section 4(d)). Every group holds kernels compiled from DeepGEMM headers
# (CUTLASS CuTe inside): the sgl-deep-gemm fork's Apache-2.0 text plus the
# upstream deepseek-ai/DeepGEMM MIT notice; groups that contain deep_jit
# (vendor's headers, the C ABI in deepgemm-runtime) add the DeepJIT MIT notice.
# A bare name is models/dsv4/b200x8/dsv4pro-serve/LICENSES/<name>.LICENSE; a path is
# repository-relative.
DEEPGEMM = ["sgl-deep-gemm", "LICENSES/DeepGEMM.LICENSE", "cutlass"]
# The Q-LoRA RMSNorm and the terminal RMSNorm cubins (cute-norm) are FlashInfer's CuTe
# RMSNorm (Apache-2.0), compiled by NVIDIA's CuTe DSL; b32-graph and full-prefill no longer
# carry them.
FLASHINFER = "LICENSES/flashinfer.LICENSE"
# Libraries linked with the static CUDA runtime carry the CUDA Toolkit EULA.
CUDA_EULA = "LICENSES/NVIDIA-CUDA-13.0-EULA.txt"
GROUP_META = {
    "b32-graph": ("Apache-2.0 AND MIT AND BSD-3-Clause",
                  ["InferGround", "NOTICE", "sglang", "tilelang", "triton", *DEEPGEMM]),
    "full-prefill": ("Apache-2.0 AND MIT AND BSD-3-Clause AND LicenseRef-NVIDIA-CUDA-EULA",
                     ["InferGround", "NOTICE", "sglang", "tilelang", "triton", *DEEPGEMM, CUDA_EULA]),
    "cute-norm": ("Apache-2.0", ["NOTICE", FLASHINFER]),
    "verify-graph": ("Apache-2.0 AND MIT AND BSD-3-Clause",
                     ["InferGround", "NOTICE", "sglang", "tilelang", "triton", *DEEPGEMM]),
    # SGLang's index kernels, and the CCCL headers of the CUDA 13.0 toolkit in its metadata module.
    "packed-attention": ("Apache-2.0 AND MIT AND BSD-3-Clause AND LicenseRef-NVIDIA-CUDA-EULA AND Apache-2.0 WITH LLVM-exception",
                         ["InferGround", "NOTICE", "sgl-flash-mla", *DEEPGEMM, "triton", "sglang", CUDA_EULA,
                          "LICENSES/cccl-3.0.1.LICENSE"]),
    "megamoe": ("Apache-2.0 AND MIT AND BSD-3-Clause", ["InferGround", "NOTICE", *DEEPGEMM, "sglang"]),
    "jit-cache": ("Apache-2.0 AND MIT AND BSD-3-Clause", ["sglang", "tilelang", *DEEPGEMM]),
    # Harvested and relocated outside a collector run (assets/varlen-mhc.toml says how).
    "varlen-mhc": ("Apache-2.0 AND MIT AND BSD-3-Clause", ["InferGround", "NOTICE", "sglang", "tilelang", *DEEPGEMM]),
    # SGLang's Triton index combine rebuilt offline, relocated outside a collector run
    # (assets/varlen-c4.toml says how); no DeepGEMM or InferGround code inside.
    "varlen-c4": ("Apache-2.0 AND MIT", ["sglang", "triton"]),
    # The C ABI library compiles in code of PyTorch's c10 headers without linking libc10.
    "deepgemm-runtime": ("Apache-2.0 AND MIT AND BSD-3-Clause",
                         [*DEEPGEMM, "LICENSES/DeepJIT.LICENSE", "LICENSES/pytorch.LICENSE"]),
    "vendor": ("Apache-2.0 AND MIT AND BSD-3-Clause",
               ["tilelang", "sgl-flash-mla", *DEEPGEMM, "LICENSES/DeepJIT.LICENSE"]),
}
# Libraries a group's ELF files link (NEEDED) whose license asks for its text
# to travel with binaries built against its headers: torch (BSD-3-Clause) and
# tvm-ffi (Apache-2.0 with a NOTICE). Added to a group's texts from the actual
# NEEDED lists, so a newly linked library cannot ship without its text.
NEEDED_LICENSES = [
    (("libtorch", "libc10"), ["LICENSES/pytorch.LICENSE"]),
    (("libtvm_ffi.so",), ["LICENSES/tvm-ffi.LICENSE", "LICENSES/tvm-ffi.NOTICE"]),
]
# Redistributed third-party binaries (matched by file name in the group)
# whose own license texts must ship with them: TileLang's libtvm_runtime.so is
# Apache TVM (tile-ai/tvm 3a10c4d8, the tilelang v0.1.12 submodule); TVM's
# LICENSE points readers to its licenses/ directory, shipped whole.
TVM_TEXTS = ["LICENSES/tvm.LICENSE", "LICENSES/tvm.NOTICE"] + [
    f"LICENSES/tvm.licenses.{name}.txt" for name in (
        "blockingconcurrentqueue", "builtin_fp16", "concurrentqueue", "cutlass", "cutlass_fpA_intB_gemm",
        "l2_cache_flush", "libflash_attn", "rang", "tensorrt_llm", "vllm")]
CONTENT_LICENSES = [(("libtvm_runtime.so",), TVM_TEXTS)]
REPO = Path(__file__).resolve().parents[5]


def group_texts(group: str, needed: set[str], basenames: set[str]) -> list[str]:
    """Repository-relative license texts of one group: GROUP_META, then the
    texts its NEEDED libraries and its redistributed binaries require."""
    paths = [license_path(name) for name in GROUP_META[group][1]]
    for prefixes, texts in NEEDED_LICENSES:
        if any(soname.startswith(prefixes) for soname in needed):
            paths += [text for text in texts if text not in paths]
    for names, texts in CONTENT_LICENSES:
        if basenames & set(names):
            paths += [text for text in texts if text not in paths]
    return paths


def license_path(name: str) -> str:
    return name if "/" in name or name == "NOTICE" else f"{LIC}{name}.LICENSE"


def host_executable(data: bytes) -> bool:
    """Same rule as scripts/oss/release-assets.py host_executable: a script (#!) or
    an x86-64 / AArch64 ELF program (ET_EXEC, or a PT_INTERP header); shared
    libraries and CUDA cubins are not."""
    import struct
    if data.startswith(b"#!"):
        return True
    # ELF64 little-endian only (EI_CLASS 2, EI_DATA 1): the fields below are read as such.
    if data[:4] != b"\x7fELF" or len(data) < 64 or data[4] != 2 or data[5] != 1:
        return False
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if e_machine not in (62, 183):
        return False
    if e_type == 2:
        return True
    phoff, = struct.unpack_from("<Q", data, 32)
    phentsize, phnum = struct.unpack_from("<HH", data, 54)
    return any(struct.unpack_from("<I", data, phoff + i * phentsize)[0] == 3
               for i in range(phnum) if phoff + i * phentsize + 4 <= len(data))


def group_pin(root: Path, licenses: list[str]) -> str:
    """Content pin of one group: 16 hex digits of the SHA-256 over the sorted
    (path, sha256) list of its staged files and of the license texts packed
    beside them (LICENSES/<basename>). Changed content, a license text
    included, always gets a new pin, so an uploaded asset is never replaced."""
    # A host executable's line carries " x" (release-assets.py packs it 0755), so a
    # mode change gets a new pin; groups without one keep their pin.
    lines = sorted(f"{p.relative_to(root)} {sha256(str(p))}{' x' if host_executable(p.read_bytes()) else ''}\n"
                   for p in root.rglob("*") if p.is_file())
    lines += sorted(f"LICENSES/{Path(lic).name} {sha256(str(REPO / lic))}\n" for lic in licenses)
    return hashlib.sha256("".join(lines).encode()).hexdigest()[:16]


def write_spec(specs: Path, group: str, root: Path, needed: set[str]) -> None:
    spdx = GROUP_META[group][0]
    regenerate = GROUP_REGENERATE.get(group, REGENERATE)
    toolchain = ", ".join(f'{k} = "{v}"' for k, v in GROUP_TOOLCHAIN.get(group, TOOLCHAIN).items())
    paths = group_texts(group, needed, {p.name for p in root.rglob("*") if p.is_file()})
    missing = [path for path in paths if not (REPO / path).is_file()]
    if missing:
        raise SystemExit(f"LICENSE_TEXT_MISSING {group}: {missing}")
    licenses = ", ".join(f'"{path}"' for path in paths)
    specs.mkdir(parents=True, exist_ok=True)
    (specs / f"{group}.toml").write_text(
        f"# Generated by {REGENERATE}; pack with\n"
        f"#   scripts/oss/release-assets.py pack <this file> --model dsv4pro --stage <stage>/assets/{group} ...\n"
        f"[[asset]]\n"
        f'name = "{group}"\n'
        f'version = "{group_pin(root, paths)}"\n'
        f'license = "{spdx}"\n'
        f'files = ["**/*"]\n'
        f"licenses = [{licenses}]\n"
        f'regenerate = "{regenerate}"\n'
        f'dest = "dsv4pro/{group}"\n'
        f'kind = "kernel"\n'
        f"toolchain = {{ {toolchain} }}\n")


# Libraries the serve binary itself links out of a release asset: their
# directory goes into kernels.toml as a `# asset-lib:` line, which
# crates/inferground/build.rs turns into a DT_RPATH entry.
ASSET_LIBS = {"libdeep_gemm_cabi.so": "deepgemm-runtime"}


def update_asset_libs(lock: Path, stage_assets: Path) -> list[str]:
    """Rewrite the `# asset-lib:` lines of kernels.toml from the staged groups.

    They live in the comment header (before the first [[artifact]]), which
    release-assets.py keeps when it rewrites the kernel entries; one must
    already be there to mark the place."""
    lines = []
    for soname, group in sorted(ASSET_LIBS.items()):
        hits = sorted((stage_assets / group).rglob(soname))
        if len(hits) != 1:
            raise SystemExit(f"ASSET_LIB_NOT_UNIQUE {group}/{soname}: {len(hits)}")
        lines.append(f"# asset-lib: dsv4pro/{group}/{hits[0].parent.relative_to(stage_assets / group)}\n")
    text = lock.read_text()
    cut = text.find("[[artifact]]")
    head, rest = (text, "") if cut < 0 else (text[:cut], text[cut:])
    if "# asset-lib:" in rest:
        raise SystemExit("ASSET_LIB_OUTSIDE_HEADER: release-assets.py drops comments inside kernel entries")
    old = [line for line in head.splitlines(keepends=True) if line.lstrip().startswith("# asset-lib:")]
    if not old:
        raise SystemExit(f"ASSET_LIB_ANCHOR_MISSING in the header of {lock}")
    out, placed = [], False
    for line in head.splitlines(keepends=True):
        if line.lstrip().startswith("# asset-lib:"):
            if not placed:
                out += lines
                placed = True
            continue
        out.append(line)
    lock.write_text("".join(out) + rest)
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--recipe", type=Path)
    ap.add_argument("--layout", type=Path, help="host layout JSON (kept outside the repository)")
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--specs", type=Path, help="write one release-asset spec per group here (assets/)")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--lock", type=Path, help="kernels.toml whose `# asset-lib:` header lines follow the stage")
    ap.add_argument("--check", type=Path, nargs="+", metavar="GROUP_DIR",
                    help="only check the nested manifests of installed groups (inferground-kernels/dsv4pro/<group>)")
    ap.add_argument("--force-rpath", type=Path, nargs="+", metavar="UNPACKED_ASSET_DIR",
                    help="turn the DT_RUNPATH of published groups into DT_RPATH (needs --stage)")
    args = ap.parse_args()
    if args.force_rpath:
        if args.stage is None:
            ap.error("--force-rpath needs --stage")
        problems = []
        for unpacked in args.force_rpath:
            group, lines = force_rpath_group(unpacked, args.stage / "assets", args.specs)
            problems += [f"{group}: {line}" for line in lines]
        for line in problems:
            print(line, file=sys.stderr)
        print(f"FORCE_RPATH_{'FAIL' if problems else 'OK'} groups={len(args.force_rpath)} problems={len(problems)}")
        return 1 if problems else 0
    if args.check:
        problems = [line for root in args.check for line in check_installed(root)]
        for line in problems:
            print(line, file=sys.stderr)
        print(f"NESTED_MANIFESTS_{'FAIL' if problems else 'OK'} groups={len(args.check)} problems={len(problems)}")
        return 1 if problems else 0
    if args.raw is None or args.recipe is None or args.layout is None:
        ap.error("--raw, --recipe and --layout are required unless --check is given")
    load_layout(args.layout)
    env = json.loads(args.recipe.read_text()).get("env", {})
    files, dirs = closure(args.raw.resolve(), env)
    for root in dirs:
        if root.startswith(RUNTIME_DIR_PREFIXES):
            for path in Path(root).rglob("*"):
                if path.is_file():
                    files.setdefault(str(path), None)
    groups: dict[str, list[tuple[str, str, str | None]]] = {}
    wheels: set[str] = set()
    unknown, bad, internal = [], [], []
    for path, digest in sorted(files.items()):
        kind, name, inner = classify(path, args.raw.resolve())
        if kind == "unknown":
            unknown.append(path)
        elif kind == "internal":
            internal.append(path)
        elif kind == "wheel":
            wheels.add(name)
        elif kind == "asset":
            if digest is not None and sha256(path) != digest:
                bad.append(path)
            items = groups.setdefault(name, [])
            twin = next((p for p, i, _ in items if i == inner), None)
            if twin is None:
                items.append((path, inner, digest))
            elif sha256(twin) != sha256(path):
                bad.append(f"{path} differs from {twin} at {name}/{inner}")
            elif "/site-packages/" in path:
                # Prefer the installed copy: its NEEDED siblings sit beside it.
                items[[i for _, i, _ in items].index(inner)] = (path, inner, digest)
    verbatim: set[str] = set()
    for tree in EXTRA_TREES:
        items = groups.setdefault(tree["group"], [])
        for path, inner, digest in extra_tree_files(tree):
            if sha256(path) != digest:
                bad.append(path)
            if any(i == inner for _, i, _ in items):
                bad.append(f"{path} collides at {tree['group']}/{inner}")
            items.append((path, inner, digest))
            if tree.get("verbatim"):
                verbatim.add(path)
    # Same-directory NEEDED libraries the loader finds through $ORIGIN (for
    # example TileLang's libstub_*.so next to libtvm_runtime.so) join the group.
    missing = []
    for name, items in groups.items():
        index = 0
        while index < len(items):
            path, inner, _ = items[index]
            index += 1
            with open(path, "rb") as f:
                if f.read(4) != b"\x7fELF":
                    continue
            needed, _ = elf_dynamic(path)
            present = {os.path.basename(p) for p, _, _ in items}
            for soname in needed:
                if soname in SYSTEM_SONAMES or wheel_dir(soname) or soname in present:
                    continue
                sibling = os.path.join(os.path.dirname(path), soname)
                if os.path.isfile(sibling):
                    items.append((sibling, str(Path(inner).parent / soname), None))
                else:
                    missing.append(f"{path} needs {soname}")
    for line in missing:
        print(f"UNRESOLVED {line}", file=sys.stderr)
    for path in unknown:
        print(f"UNCLASSIFIED {path}", file=sys.stderr)
    for path in bad:
        print(f"SHA_MISMATCH {path}", file=sys.stderr)
    for name, items in sorted(groups.items()):
        size = sum(os.path.getsize(p) for p, _, _ in items)
        print(f"group {name:18s} files {len(items):4d} bytes {size}")
    print(f"wheels {sorted(wheels)}")
    if unknown or bad or missing:
        return 1
    if args.summary_only or args.stage is None:
        return 0
    # The relocation table and the per-run manifests name internal absolute
    # paths: they go to <stage>/internal/, which is never packed.
    internal_dir = args.stage / "internal"
    internal_dir.mkdir(parents=True, exist_ok=True)
    for path in internal:
        shutil.copyfile(path, internal_dir / os.path.basename(path))
    relocation = {}
    problems: list[str] = []
    group_needed: dict[str, set[str]] = {}
    for name, items in sorted(groups.items()):
        root = args.stage / "assets" / name
        records: dict[str, dict] = {}
        verbatim_inner: set[str] = set()
        needed_here = group_needed.setdefault(name, set())
        for path, inner, _ in items:
            if inner in OWN_FILES:
                raise SystemExit(f"RESERVED_NAME {name}/{inner}")
            target = root / inner
            target.parent.mkdir(parents=True, exist_ok=True)
            data = bytearray(Path(path).read_bytes())
            if path in verbatim:
                # Consumers check these bytes against pinned digests: nothing
                # may be rewritten, so nothing may need masking either.
                if mask_internal_paths(bytearray(data)):
                    raise SystemExit(f"VERBATIM_NEEDS_MASK {path}")
                verbatim_inner.add(inner)
            edits: list[dict] = []
            if data[:4] == b"\x7fELF" and inner not in verbatim_inner:
                needed, runpath = elf_dynamic(path)
                needed_here.update(needed)
                if runpath is not None:
                    local = {os.path.basename(p) for p, i, _ in items if Path(i).parent == Path(inner).parent}
                    edit = rewrite_runpath(data, runpath, new_runpath(str(Path(inner).parent), name, needed, local), path)
                    edits += [edit] if edit else []
                    edits += force_rpath(data, path)
            if inner not in verbatim_inner:
                edits += mask_internal_paths(data)
            target.write_bytes(bytes(data))
            source_bytes = os.path.getsize(path)
            records[inner] = {"source_sha256": sha256(path), "sha256": hashlib.sha256(data).hexdigest(),
                              "source_bytes": source_bytes, "bytes": len(data), "edits": edits}
            relocation[path] = {"group": name, "path": inner}
        rewritten = relocate_manifests(root, records, verbatim_inner)
        problems += write_group_tables(root, records, rewritten, verbatim_inner)
        for path, inner, _ in items:
            r = records[inner]
            relocation[path].update(source_sha256=r["source_sha256"], sha256=r["sha256"], bytes=r["bytes"],
                                    masked_paths=sum(1 for e in r["edits"] if e["kind"] == "mask"),
                                    rewritten=inner in rewritten)
    (internal_dir / "RELOCATION.json").write_text(json.dumps(relocation, indent=1, sort_keys=True) + "\n")
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        return 1
    if args.specs is not None:
        unknown_groups = sorted(set(groups) - set(GROUP_META))
        if unknown_groups:
            raise SystemExit(f"NO_LICENSE_META {unknown_groups}")
        for name in sorted(groups):
            write_spec(args.specs, name, args.stage / "assets" / name, group_needed.get(name, set()))
    if args.lock is not None:
        for line in update_asset_libs(args.lock, args.stage / "assets"):
            print(line.rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
