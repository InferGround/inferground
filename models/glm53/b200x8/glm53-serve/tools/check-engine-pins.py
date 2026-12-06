#!/usr/bin/env python3
"""Check that the kernel files the GLM-5.3 engine pins by content match the ones shipped.

The engine refuses at worker start a leaf whose sha256 is not one of the builds pinned in its
source (capacity_forward.rs `leaf(...)`, serving_mla.rs, r5_native_mla/projection.rs,
serving_rope.rs) and an sdk group whose manifest identity is not pinned
(r5_native_mla/packed.rs). Mock runs do not load these files and the install check compares
the install with its own assembly, so a group rebuilt after the pins were written only fails
on the GPU. This reads the pins from the engine source and compares them on the CPU with:

  --archives DIR   the release asset archives (glm53-<group>-<version>.tar.gz), or
  --kernels DIR    an installed kernel tree (<install>/<kernels>/glm53).

Prints PINS_OK, or PINS_FAIL with every mismatch, and exits 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

HEX = r'"([0-9a-f]{64})"'


def shas(text: str) -> list[str]:
    return re.findall(HEX, text)


def block(src: str, start: str, what: str) -> str:
    """The text from START to the end of the bracketed list that follows it."""
    i = src.find(start)
    if i < 0:
        sys.exit(f"PINS_FAIL cannot find {what} ({start!r}) in the engine source")
    k = src.find("= [", i)  # past the array type, `[&str; 4]`
    if k < 0:
        sys.exit(f"PINS_FAIL {what} ({start!r}) is not an array literal")
    # The list ends at the first `];` (rows such as `(1_067_168, "...")` hold no brackets).
    return src[i:src.find("];", k) + 2]


def read_pins(engine_src: Path) -> tuple[dict[tuple[str, str], list[str]], list[str], list[str]]:
    """(group, file) -> accepted sha256s; sdk manifest shas; sdk identities."""
    cf = (engine_src / "capacity_forward.rs").read_text()
    pins: dict[tuple[str, str], list[str]] = {}
    mtp = shas(block(cf, "const MTP_LEAF_SHA", "the MTP leaf pins"))
    for m in re.finditer(r'leaf\(\s*&artifacts\.leaves,\s*"([^"]+)",\s*(?://[^\n]*\s*)*(&MTP_LEAF_SHA|&\[)', cf):
        name = m.group(1)
        if m.group(2) == "&MTP_LEAF_SHA":
            pins[("leaves", name)] = mtp
        else:
            pins[("leaves", name)] = shas(cf[m.end():cf.find("]", m.end())])
    mla = (engine_src / "serving_mla.rs").read_text()
    pins[("fp8", "libcapacity_fp8_main.so")] = shas(block(mla, "const QUALIFIED", "the FP8 main pins"))
    proj = (engine_src / "r5_native_mla" / "projection.rs").read_text()
    pins[("projection", "libcapacity_absorb.so")] = shas(block(proj, "const LIBRARY_SHA", "the projection pins"))
    rope = (engine_src / "serving_rope.rs").read_text()
    m = re.search(r"pub const CACHE_SHA256: &str = " + HEX, rope)
    if not m:
        sys.exit("PINS_FAIL cannot find CACHE_SHA256 in serving_rope.rs")
    pins[("rope", "rope-cache.bin")] = [m.group(1)]
    packed = (engine_src / "r5_native_mla" / "packed.rs").read_text()
    consts = dict(re.findall(r"const ([A-Z0-9_]+): &str = " + HEX, packed))
    manifests = [consts[k] for k in ("FP8_MANIFEST_SHA", "FP8_STATIC_SPARSE_MANIFEST_SHA") if k in consts]
    identities = [v for k, v in consts.items() if k.startswith("FP8_STATIC_SPARSE_") and k.endswith("IDENTITY")]
    empty = [f"{g}/{f}" for (g, f), v in pins.items() if not v]
    if empty or len([k for k in pins if k[0] == "leaves"]) < 6 or not identities:
        sys.exit(f"PINS_FAIL engine pin extraction looks wrong: empty {empty}, "
                 f"{len(pins)} files, {len(identities)} sdk identities")
    return pins, manifests, identities


def sdk_identity(cfg: dict) -> str | None:
    """packed.rs sdk_identity."""
    text = ""
    modules = cfg.get("modules")
    if not isinstance(modules, dict):
        return None
    for name in sorted(modules):
        row = modules[name]
        if "built" in row:
            digest = row.get("device_digest")
            if row.get("built") != "host" or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                return None
            text += f"module {name} built {digest}\n"
        else:
            text += f"module {name} {row['bytes']} {row['sha256']}\n"
    for row in sorted(cfg.get("cubins", []), key=lambda r: r["file"]):
        text += f"cubin {row['file']} {row['key']} {row['bytes']} {row['sha256']}\n"
    text += f"static_sparse_scheduler {'true' if cfg.get('static_sparse_scheduler', False) else 'false'}\n"
    return hashlib.sha256(text.encode()).hexdigest()


class Archives:
    def __init__(self, directory: Path):
        self.by_group: dict[str, Path] = {}
        for p in sorted(directory.glob("glm53-*.tar.gz")):
            m = re.fullmatch(r"glm53-(.+)-([0-9a-f]{12})\.tar\.gz", p.name)
            if m:
                if m.group(1) in self.by_group:
                    sys.exit(f"PINS_FAIL two archives of group {m.group(1)} in {directory}")
                self.by_group[m.group(1)] = p
        self.where = directory

    def read(self, group: str, name: str) -> bytes | None:
        p = self.by_group.get(group)
        if p is None:
            return None
        with tarfile.open(p) as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.split("/", 1)[-1] == name:
                    return tf.extractfile(member).read()
        return None

    def label(self, group: str) -> str:
        p = self.by_group.get(group)
        return p.name if p else f"(no glm53-{group}-*.tar.gz in {self.where})"


class Kernels:
    def __init__(self, directory: Path):
        self.where = directory

    def read(self, group: str, name: str) -> bytes | None:
        p = self.where / group / name
        if p.is_symlink() or not p.is_file():
            return None
        return p.read_bytes()

    def label(self, group: str) -> str:
        return str(self.where / group)


def check(source, pins, manifests, identities) -> list[str]:
    bad = []
    for (group, name), accepted in sorted(pins.items()):
        body = source.read(group, name)
        if body is None:
            bad.append(f"{group}/{name}: missing in {source.label(group)}")
            continue
        got = hashlib.sha256(body).hexdigest()
        if got not in accepted:
            bad.append(f"{group}/{name}: sha256 {got} is not one of the engine's {len(accepted)} pins "
                       f"({', '.join(a[:12] for a in accepted)}) in {source.label(group)}")
        else:
            print(f"pin {group}/{name} {got[:12]} OK")
    raw = source.read("sdk", "manifest.json")
    if raw is None:
        bad.append(f"sdk/manifest.json: missing in {source.label('sdk')}")
    else:
        digest = hashlib.sha256(raw).hexdigest()
        identity = sdk_identity(json.loads(raw))
        if digest in manifests:
            print(f"pin sdk/manifest.json {digest[:12]} OK")
        elif identity in identities:
            print(f"pin sdk identity {identity[:12]} OK")
        else:
            bad.append(f"sdk: manifest sha256 {digest} and identity {identity} are not pinned "
                       f"(packed.rs) in {source.label('sdk')}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-src", type=Path,
                    default=Path(__file__).resolve().parents[2] / "glm53-engine" / "src")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--archives", type=Path)
    where.add_argument("--kernels", type=Path)
    a = ap.parse_args()
    pins, manifests, identities = read_pins(a.engine_src)
    source = Archives(a.archives) if a.archives else Kernels(a.kernels)
    bad = check(source, pins, manifests, identities)
    if bad:
        print("PINS_FAIL\n  " + "\n  ".join(bad))
        return 1
    print(f"PINS_OK {len(pins)} files and the sdk identity match the engine pins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
