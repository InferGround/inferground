#!/usr/bin/env python3
"""Check that the kernel files the DeepSeek-V4-Pro worker pins by content match the ones shipped.

The worker refuses at start a kernel file whose sha256 (or byte size) is not the pinned one.
The pins are the launch spec compiled into the binary (launch/r3u.json: every {kernels}/...
file with a sha256, and the D-4a tree manifest with its sha256 and byte sizes) and constants
in the engine source: the Q-LoRA RMSNorm cubin (pro_q_lora_norm.rs), the leading mHC cubins
of the B32 graph (pro_attention_b32_projection.rs) and of the M8192 prefill with the varlen
bucket sizes (pro_mhc_m8192.rs), the DeepGEMM plugin (pro_megamoe_runtime.rs), the FlashMLA
legacy ELF (pro_flashmla_v4_bridge.rs) and the frequency cache's producer and tables
(pro_rotary_cache.rs). Mock runs load none of these files, so a group rebuilt after the pins
were written only fails on the GPU. This reads the pins from the source and compares them on
the CPU with:

  --archives DIR   the release asset archives kernels.toml names (each archive's own sha256
                   is checked against kernels.toml too), or
  --kernels DIR    an installed kernel tree (the kernels directory next to the binary).

The runtime wheels (kernels.toml kind = "runtime", fetched by the user from PyPI with their
sha256 locked there) are not release assets: a pin under {kernels}/runtime is reported as
skipped with --archives and checked with --kernels. The frequency cache's config_sha256 is
compared with the engine's constant; the worker also compares it with the checkpoint's
config.json, which is not a kernel file and is not read here.

Prints PINS_OK, or PINS_FAIL with every mismatch, and exits 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
import tarfile
import tomllib
from pathlib import Path, PurePosixPath

HEX = r'"([0-9a-f]{64})"'
KERNELS = "{kernels}/"


class NotReleased(Exception):
    """A runtime wheel path: not a release asset."""


class ArchiveMissing(Exception):
    """A path in a group whose archive is missing (reported once for the group)."""


def fail(message: str):
    sys.exit(f"PINS_FAIL {message}")


def const(text: str, name: str, what: str, kind: str = "sha") -> str | int:
    """The value of `const NAME` in the engine source: a sha256 string or an integer."""
    if kind == "sha":
        m = re.search(rf"const {name}: &str =\s*" + HEX, text)
    else:
        m = re.search(rf"const {name}: (?:usize|u64) = ([0-9_]+);", text)
    if not m:
        fail(f"cannot find {name} in {what}")
    return m.group(1) if kind == "sha" else int(m.group(1).replace("_", ""))


def read_engine(src: Path) -> dict:
    real = src / "real"
    files = {
        "q_lora": "pro_q_lora_norm.rs", "b32": "pro_attention_b32_projection.rs", "mhc": "pro_mhc_m8192.rs",
        "megamoe": "pro_megamoe_runtime.rs", "flash": "pro_flashmla_v4_bridge.rs", "rotary": "pro_rotary_cache.rs",
    }
    text = {key: (real / name).read_text() for key, name in files.items()}
    e = {
        "q_lora_sha": const(text["q_lora"], "PRO_Q_LORA_CUBIN_SHA256", files["q_lora"]),
        "q_lora_bytes": const(text["q_lora"], "PRO_Q_LORA_CUBIN_BYTES", files["q_lora"], "int"),
        "b32_sha": const(text["b32"], "DG_SHA", files["b32"]),
        "b32_bytes": const(text["b32"], "DG_BYTES", files["b32"], "int"),
        "mhc_sha": const(text["mhc"], "MHC_PRIOR_SPLIT_ONE_CUBIN_SHA", files["mhc"]),
        "mhc_bytes": const(text["mhc"], "DG_BYTES", files["mhc"], "int"),
        "deep_gemm_sha": const(text["megamoe"], "DEEP_GEMM_SHA", files["megamoe"]),
        "legacy_sha": const(text["flash"], "LEGACY_SHA256", files["flash"]),
        "legacy_bytes": const(text["flash"], "LEGACY_BYTES", files["flash"], "int"),
        "rotary": {name: const(text["rotary"], name, files["rotary"]) for name in
                   ("PRODUCER_SHA", "CUDA_PRODUCER_SHA", "CUDA_PRO_CONFIG_SHA", "CUDA_MAIN_SHA", "CUDA_COMPRESSED_SHA")},
    }
    for name in ("CPU_PRODUCER", "CUDA_PRODUCER", "CUDA_UPSTREAM_HEAD"):
        m = re.search(rf'const {name}: &str = "([^"]+)";', text["rotary"])
        if not m:
            fail(f"cannot find {name} in {files['rotary']}")
        e["rotary"][name] = m.group(1)
    # The varlen buckets' DeepGEMM cubin sizes by row count (the bucket's own sha256 is in the spec).
    e["bucket_bytes"] = {int(r): int(b) for r, b in re.findall(
        r"MhcGeometry \{ rows: (\d+), splits: \d+, cubin_bytes: (\d+) \}", text["mhc"])}
    if not e["bucket_bytes"]:
        fail(f"cannot find the varlen mHC geometries in {files['mhc']}")
    return e


def spec_pins(spec: dict) -> list[tuple[str, str, str, int | None]]:
    """(where, {kernels} path, sha256, bytes or None) for every pinned file of the launch spec."""
    pins = []

    def walk(node, where):
        if isinstance(node, dict):
            if isinstance(node.get("path"), str) and "sha256" in node:
                pins.append((where, node["path"], node["sha256"], None))
            for key, value in node.items():
                walk(value, f"{where}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{where}[{i}]")

    for section in ("files", "go"):
        walk(spec[section], section)
    for tree_name, tree in spec.get("trees", {}).items():
        for group_name, group in tree["manifest"]["groups"].items():
            for rel, entry in group["files"].items():
                target = tree["links"].get(rel)
                if target is None:
                    fail(f"trees/{tree_name}: {rel} ({group_name}) has no link in the spec")
                pins.append((f"trees/{tree_name}/{rel}", target, entry["sha256"], entry.get("bytes")))
    bad = [p for p in pins if not p[1].startswith(KERNELS) or not re.fullmatch("[0-9a-f]{64}", p[2])]
    if len(pins) < 60 or bad:
        fail(f"launch spec pin extraction looks wrong: {len(pins)} pins, malformed {bad[:3]}")
    return pins


class Archives:
    """{kernels}/<dest>/<file> read out of the kernels.toml release archives."""

    def __init__(self, directory: Path, toml: dict):
        self.where = directory
        self.groups = []  # (dest, archive path, strip_components)
        self.missing = []  # dests of the archives not in DIR
        self.problems = []
        for a in toml["artifact"]:
            if a.get("kind") == "runtime":
                continue
            name = PurePosixPath(a["url"]).name
            path = directory / name
            if not path.is_file():
                self.problems.append(f"{a['name']}: {name} missing in {directory}")
                self.missing.append(a["dest"])
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != a["sha256"]:
                # Reported, and its files are still compared with the pins below.
                self.problems.append(f"{a['name']}: {name} sha256 {digest} is not kernels.toml's {a['sha256']}")
            else:
                print(f"archive {name} {digest[:12]} = kernels.toml")
            self.groups.append((a["dest"], path, a.get("strip_components", 0)))
        self.index: dict[Path, dict[str, tarfile.TarInfo]] = {}

    def members(self, path: Path, strip: int) -> dict[str, tarfile.TarInfo]:
        if path not in self.index:
            with tarfile.open(path) as tf:
                self.index[path] = {"/".join(m.name.split("/")[strip:]): m for m in tf.getmembers()}
        return self.index[path]

    def read(self, rel: str) -> bytes | None:
        """None when the archive of its group does not hold it."""
        if any(rel.startswith(dest + "/") for dest in self.missing):
            raise ArchiveMissing(rel)
        for dest, path, strip in self.groups:
            if rel.startswith(dest + "/"):
                inner = rel[len(dest) + 1:]
                members = self.members(path, strip)
                for _ in range(8):  # follow symbolic links inside the archive
                    m = members.get(inner)
                    if m is None:
                        return None
                    if m.issym():
                        inner = posixpath.normpath(posixpath.join(posixpath.dirname(inner), m.linkname))
                        continue
                    if not m.isfile():
                        return None
                    with tarfile.open(path) as tf:
                        return tf.extractfile(m).read()
                return None
        if rel.startswith("runtime/"):
            raise NotReleased(rel)
        return None

    def label(self, rel: str) -> str:
        for dest, path, _ in self.groups:
            if rel.startswith(dest + "/"):
                return path.name
        return "no kernels.toml release asset holds this path"


class Kernels:
    def __init__(self, directory: Path):
        self.where = directory
        self.problems = []

    def read(self, rel: str) -> bytes | None:
        p = self.where / rel
        return p.read_bytes() if p.is_file() else None

    def label(self, rel: str) -> str:
        return str(self.where)


def check(source, spec: dict, e: dict) -> tuple[list[str], list[str], int]:
    bad, skipped, ok, unread = list(source.problems), [], 0, 0
    cache: dict[str, bytes | None] = {}

    def body(rel: str) -> bytes | None:
        if rel not in cache:
            cache[rel] = source.read(rel)
        return cache[rel]

    def pin(where: str, path: str, sha: str, size: int | None = None) -> bytes | None:
        nonlocal ok, unread
        rel = path[len(KERNELS):]
        try:
            data = body(rel)
        except NotReleased:
            skipped.append(f"{where}: {path} (runtime wheel, not a release asset)")
            return None
        except ArchiveMissing:
            unread += 1
            return None
        if data is None:
            bad.append(f"{where}: {path} missing in {source.label(rel)}")
            return None
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            bad.append(f"{where}: {path} sha256 {got} is not the pinned {sha} ({source.label(rel)})")
        elif size is not None and len(data) != size:
            bad.append(f"{where}: {path} is {len(data)} bytes, the pin says {size}")
        else:
            ok += 1
        return data

    # 1. The launch spec (files, go, trees): sha256 and, for the D-4a tree, bytes.
    pins = spec_pins(spec)
    for where, path, sha, size in pins:
        pin(where, path, sha, size)

    # 2. Engine constants the spec entries must carry (the engine refuses another manifest sha256),
    #    and the byte sizes the engine requires.
    def must(where: str, got: str, want: str, what: str):
        if got != want:
            bad.append(f"{where}: the spec pins {got} but the engine requires {what} {want}")

    def size_of(path: str) -> int | None:
        try:
            data = body(path[len(KERNELS):])
        except (NotReleased, ArchiveMissing):
            return None
        return None if data is None else len(data)

    q_lora = [(w, p, s) for w, p, s, _ in pins if p.endswith("/q_lora_rmsnorm.cubin")]
    if not q_lora:
        bad.append("no q_lora_rmsnorm.cubin in the launch spec")
    for where, path, sha in q_lora:
        must(where, sha, e["q_lora_sha"], "PRO_Q_LORA_CUBIN_SHA256")
        if (n := size_of(path)) is not None and n != e["q_lora_bytes"]:
            bad.append(f"{where}: {path} is {n} bytes, the engine requires {e['q_lora_bytes']}")
    b32 = spec["go"]["assets"]["mhc_cubin"]
    must("go/assets/mhc_cubin", b32["sha256"], e["b32_sha"], "DG_SHA")
    if (n := size_of(b32["path"])) is not None and n != e["b32_bytes"]:
        bad.append(f"go/assets/mhc_cubin: {b32['path']} is {n} bytes, the engine requires {e['b32_bytes']}")
    prefill = spec["files"]["full-prefill-assets.json"]
    m8192 = prefill["mhc"]["deepgemm_cubin"]
    must("full-prefill mhc/deepgemm_cubin", m8192["sha256"], e["mhc_sha"], "MHC_PRIOR_SPLIT_ONE_CUBIN_SHA")
    if (n := size_of(m8192["path"])) is not None and n != e["mhc_bytes"]:
        bad.append(f"full-prefill mhc/deepgemm_cubin: {m8192['path']} is {n} bytes, the engine requires {e['mhc_bytes']}")
    for i, bucket in enumerate(prefill.get("varlen_mhc", {}).get("buckets", [])):
        want = e["bucket_bytes"].get(bucket["rows"])
        where = f"full-prefill varlen_mhc/buckets[{i}] (rows {bucket['rows']})"
        if want is None:
            bad.append(f"{where}: the engine has no mHC geometry for {bucket['rows']} rows")
        elif (n := size_of(bucket["deepgemm_cubin"]["path"])) is not None and n != want:
            bad.append(f"{where}: {bucket['deepgemm_cubin']['path']} is {n} bytes, the engine requires {want}")

    # 3. Engine constants on files the spec names without a sha256.
    package = spec["files"]["megamoe-assets.json"]["deep_gemm_package"]
    pin("megamoe deep_gemm_package/_C.so (DEEP_GEMM_SHA)", f"{package}/_C.so", e["deep_gemm_sha"])
    legacy = spec["files"]["packed-assets.json"]["flash_legacy_elf"]
    pin("packed flash_legacy_elf (LEGACY_SHA256)", legacy, e["legacy_sha"], e["legacy_bytes"])

    # 4. The frequency cache the worker loads (--frequency-cache): producer pins and both tables.
    args = spec["worker"]["args"]
    if "--frequency-cache" not in args:
        bad.append("worker.args has no --frequency-cache")
    else:
        root = args[args.index("--frequency-cache") + 1]
        r = e["rotary"]
        try:
            raw = body(f"{root}/manifest.json"[len(KERNELS):])
        except ArchiveMissing:
            raw, unread = b"", unread + 1
        if raw is None:
            bad.append(f"frequency cache: {root}/manifest.json missing")
        elif raw:
            meta = json.loads(raw)
            if meta.get("producer") == r["CUDA_PRODUCER"]:
                expect = {"producer_sha256": r["CUDA_PRODUCER_SHA"], "upstream_head": r["CUDA_UPSTREAM_HEAD"],
                          "config_sha256": r["CUDA_PRO_CONFIG_SHA"]}
                tables = {"main": r["CUDA_MAIN_SHA"], "compressed": r["CUDA_COMPRESSED_SHA"]}
            elif meta.get("producer") == r["CPU_PRODUCER"]:
                expect, tables = {"producer_sha256": r["PRODUCER_SHA"]}, {}
            else:
                expect, tables = {}, {}
                bad.append(f"frequency cache: producer {meta.get('producer')!r} is not one the engine accepts")
            for key, want in expect.items():
                if meta.get(key) != want:
                    bad.append(f"frequency cache: manifest {key} {meta.get(key)} is not the engine's {want}")
            for name in ("main", "compressed"):
                t = meta.get("tables", {}).get(name, {})
                if name in tables and t.get("sha256") != tables[name]:
                    bad.append(f"frequency cache: manifest table {name} sha256 {t.get('sha256')} is not the engine's {tables[name]}")
                if t.get("file") != f"{name}.bin":
                    bad.append(f"frequency cache: table {name} file {t.get('file')!r} is not {name}.bin")
                    continue
                size = meta.get("max_context", 0) * 256
                if t.get("bytes") != size:
                    bad.append(f"frequency cache: table {name} bytes {t.get('bytes')} is not max_context x 256 = {size}")
                pin(f"frequency cache {name}.bin", f"{root}/{name}.bin", t.get("sha256", ""), size)
    if unread:
        bad.append(f"{unread} pinned files are in the archives reported missing above")
    return bad, skipped, ok


def main() -> int:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-src", type=Path, default=here.parent / "ig-engine" / "src")
    ap.add_argument("--spec", type=Path, default=here / "launch" / "r3u.json")
    ap.add_argument("--kernels-toml", type=Path, default=here / "kernels.toml")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--archives", type=Path)
    where.add_argument("--kernels", type=Path)
    a = ap.parse_args()
    engine = read_engine(a.engine_src)
    spec = json.loads(a.spec.read_text())
    source = Archives(a.archives, tomllib.loads(a.kernels_toml.read_text())) if a.archives else Kernels(a.kernels)
    bad, skipped, ok = check(source, spec, engine)
    for s in skipped:
        print(f"skipped {s}")
    if bad:
        print("PINS_FAIL\n  " + "\n  ".join(bad))
        return 1
    print(f"PINS_OK {ok} pinned files match the launch spec and the engine constants ({len(skipped)} runtime pins skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
