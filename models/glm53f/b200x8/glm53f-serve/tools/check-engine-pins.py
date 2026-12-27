#!/usr/bin/env python3
"""Check that the kernel files the GLM-5.3-Flash engine pins by content match the ones shipped.

The engine verifies its kernel bundles at worker start:
  - leaves/lib{packed_dsa,mqa_score,dsa_exact,mqa_paged,main_mla,mtp}.so against both
    capacity_forward.rs pins and leaves/manifest.json;
  - fp8/libcapacity_fp8_main.so against serving_mla.rs QUALIFIED and fp8/manifest.json;
  - projection/libcapacity_absorb.so against projection/manifest.json (as r5_native_mla/
    projection.rs enforces);
  - rope/manifest.json as the GLM-5.3-Flash NoPE stub (qk_rope_head_dim == 0; serving_rope.rs
    skips rope-cache.bin and validates config_sha256 against flash_contract::CONFIG_SHA);
  - moe/manifest.json and prefill/manifest.json normal_grouped_capacity against
    r5_native_moe_budget.rs (70144 for 36 local experts per rank);
  - sdk/manifest.json identity against r5_native_mla/packed.rs FP8_STATIC_SPARSE_*IDENTITY.

Mock runs do not load these files and the install check compares the install with its own
assembly, so a group rebuilt after the pins were written only fails on the GPU. This reads the
pins from the engine source and compares them on the CPU with:

  --archives DIR   the release asset archives (glm53f-<group>-<version>.tar.gz), or
  --kernels DIR    an installed kernel tree (<install>/<kernels>/glm53f).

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
    k = src.find("= [", i)
    if k < 0:
        sys.exit(f"PINS_FAIL {what} ({start!r}) is not an array literal")
    return src[i:src.find("];", k) + 2]


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def read_pins(engine_src: Path) -> tuple[dict[tuple[str, str], list[str]], list[str], list[str], str, int]:
    """(group, file) -> accepted sha256s; sdk manifest shas; sdk identities; config sha; normal_grouped_capacity."""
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

    fc = (engine_src / "flash_contract.rs").read_text()
    cm = re.search(r"pub const CONFIG_SHA: &str = " + HEX, fc)
    if not cm:
        sys.exit("PINS_FAIL cannot find CONFIG_SHA in flash_contract.rs")
    config_sha = cm.group(1)

    budget = (engine_src / "r5_native_moe_budget.rs").read_text()
    bm = re.search(r"pub(?:\([^)]*\))?\s+const NORMAL_GROUPED: usize\s*=\s*([^;]+);", budget)
    if not bm:
        sys.exit("PINS_FAIL cannot find NORMAL_GROUPED in r5_native_moe_budget.rs")
    lm = re.search(r"pub const LOCAL_EXPERTS: usize\s*=\s*ROUTED_EXPERTS\s*/\s*8;", fc)
    rm = re.search(r"pub const ROUTED_EXPERTS: usize\s*=\s*(\d+);", fc)
    tm = re.search(r"pub const TOP_K: usize\s*=\s*(\d+);", fc)
    if not (lm and rm and tm):
        sys.exit("PINS_FAIL cannot derive NORMAL_GROUPED from flash_contract.rs")
    local_experts = int(rm.group(1)) // 8
    top_k = int(tm.group(1))
    normal_grouped = ((8 * 1024 * top_k + local_experts * 127 + 127) // 128) * 128

    packed = (engine_src / "r5_native_mla" / "packed.rs").read_text()
    consts = dict(re.findall(r"const ([A-Z0-9_]+): &str = " + HEX, packed))
    manifests = [consts[k] for k in ("FP8_MANIFEST_SHA", "FP8_STATIC_SPARSE_MANIFEST_SHA") if k in consts]
    identities = [v for k, v in consts.items() if k.startswith("FP8_STATIC_SPARSE_") and k.endswith("IDENTITY")]
    empty = [f"{g}/{f}" for (g, f), v in pins.items() if not v]
    if empty or len([k for k in pins if k[0] == "leaves"]) < 6 or not identities:
        sys.exit(f"PINS_FAIL engine pin extraction looks wrong: empty {empty}, "
                 f"{len(pins)} files, {len(identities)} sdk identities")
    return pins, manifests, identities, config_sha, normal_grouped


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
        for p in sorted(directory.glob("glm53f-*.tar.gz")):
            m = re.fullmatch(r"glm53f-(.+)-([0-9a-f]{12})\.tar\.gz", p.name)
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
        return p.name if p else f"(no glm53f-{group}-*.tar.gz in {self.where})"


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


def check_manifest_module(source, group: str, name: str, body: bytes, bad: list[str]) -> None:
    raw = source.read(group, "manifest.json")
    if raw is None:
        bad.append(f"{group}/manifest.json: missing in {source.label(group)}")
        return
    mf = json.loads(raw)
    row = (mf.get("modules") or {}).get(name)
    if not isinstance(row, dict):
        bad.append(f"{group}/manifest.json: missing modules[{name!r}] in {source.label(group)}")
        return
    got_sha = hashlib.sha256(body).hexdigest()
    if (
        row.get("bytes") != len(body)
        or row.get("fnv1a64") != fnv1a64(body)
        or (row.get("sha256") is not None and row.get("sha256") != got_sha)
    ):
        bad.append(f"{group}/{name}: does not match {group}/manifest.json in {source.label(group)}")


def check(source, pins, manifests, identities, config_sha: str, normal_grouped: int) -> list[str]:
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
        check_manifest_module(source, group, name, body, bad)

    # projection/libcapacity_absorb.so is verified against projection/manifest.json by projection.rs.
    proj_body = source.read("projection", "libcapacity_absorb.so")
    if proj_body is None:
        bad.append(f"projection/libcapacity_absorb.so: missing in {source.label('projection')}")
    else:
        before = len(bad)
        check_manifest_module(source, "projection", "libcapacity_absorb.so", proj_body, bad)
        if len(bad) == before:
            print(f"pin projection/libcapacity_absorb.so {hashlib.sha256(proj_body).hexdigest()[:12]} OK (manifest)")

    # rope is a NoPE stub on GLM-5.3-Flash (serving_rope.rs skips rope-cache.bin when qk_rope_head_dim == 0).
    rope_raw = source.read("rope", "manifest.json")
    if rope_raw is None:
        bad.append(f"rope/manifest.json: missing in {source.label('rope')}")
    else:
        rope_mf = json.loads(rope_raw)
        if rope_mf.get("kind") != "GLM53F_NOPE_STUB" or rope_mf.get("config_sha256") != config_sha:
            bad.append(f"rope/manifest.json: expected GLM53F_NOPE_STUB with config_sha256 {config_sha[:12]}, "
                       f"got {rope_mf} in {source.label('rope')}")
        else:
            print(f"pin rope/manifest.json GLM53F_NOPE_STUB ({config_sha[:12]}) OK")

    # moe and prefill ordinary-transport grouped-row capacity must match r5_native_moe_budget::NORMAL_GROUPED.
    for grp in ("moe", "prefill"):
        raw = source.read(grp, "manifest.json")
        if raw is None:
            bad.append(f"{grp}/manifest.json: missing in {source.label(grp)}")
            continue
        mf = json.loads(raw)
        cap = mf.get("normal_grouped_capacity")
        if cap != normal_grouped:
            bad.append(f"{grp}/manifest.json: normal_grouped_capacity={cap}, engine requires {normal_grouped} "
                       f"in {source.label(grp)}")
        else:
            print(f"pin {grp}/manifest.json normal_grouped_capacity={cap} OK")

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
                    default=Path(__file__).resolve().parents[2] / "glm53f-engine" / "src")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--archives", type=Path)
    where.add_argument("--kernels", type=Path)
    a = ap.parse_args()
    pins, manifests, identities, config_sha, normal_grouped = read_pins(a.engine_src)
    source = Archives(a.archives) if a.archives else Kernels(a.kernels)
    bad = check(source, pins, manifests, identities, config_sha, normal_grouped)
    if bad:
        print("PINS_FAIL\n  " + "\n  ".join(bad))
        return 1
    print(f"PINS_OK {len(pins)} pinned files, projection manifest, NoPE rope stub, "
          f"moe/prefill capacity ({normal_grouped}) and sdk identity match the engine pins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
