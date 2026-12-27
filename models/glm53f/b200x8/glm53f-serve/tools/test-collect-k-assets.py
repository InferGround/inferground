#!/usr/bin/env python3
"""CPU self-test of collect-k-assets.py on synthetic data (no stage needed)."""
import importlib.util
import json
import struct
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("collect", Path(__file__).with_name("collect-k-assets.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def check(cond, what):
    if not cond:
        print(f"FAIL {what}")
        sys.exit(1)
    print(f"ok   {what}")


def elf(sections):
    """A minimal ELF64 LE file: sections = [(name, type, info, data)]; returns bytes."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, *_ in sections) + b".shstrtab\0"
    body, offs = bytearray(64), []
    for _, _, _, data in sections:
        offs.append(len(body))
        body += data
    stroff = len(body)
    body += names
    shoff = len(body)
    hdrs = [bytes(64)]
    pos = 1
    for (n, t, info, data), off in zip(sections, offs):
        hdrs.append(struct.pack("<IIQQQQIIQQ", pos, t, 0, 0, off, len(data), 0, info, 1, 0))
        pos += len(n) + 1
    hdrs.append(struct.pack("<IIQQQQIIQQ", pos, 3, 0, 0, stroff, len(names), 0, 0, 1, 0))
    body += b"".join(hdrs)
    body[0:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into("<Q", body, 0x28, shoff)
    struct.pack_into("<HHH", body, 0x3A, 64, len(hdrs), len(hdrs) - 1)
    return bytearray(body)


code = b"\x11" * 32
data = elf([(".text", 1, 0, code), (".debug_line", 1, 0, b"/home/x/triton/a.py\0"), (".rela.debug_line", 4, 2, b"\x22" * 24)])
before = bytes(data)
emptied = c.empty_sections(data, c.LINE_TABLES)
check(emptied == [".debug_line", ".rela.debug_line"], "line table and its relocation section are emptied")
check(len(data) == len(before) and data[64:96] == code, "file length and other sections unchanged")
check(not c.host_path(data), "no host path left")
for text, expected in [(b"/home/user/x", True), (b"-I/data/x", True), (b"=/data/x", True),
                       (b"site-packages/flashinfer/data/include", False), (b"sources/x/data/y", False)]:
    check(c.host_path(text) == expected, f"host_path({text!r}) is {expected}")

m = {"kind": "K", "deep_ep_root": "/home/a/deep_ep", "derived_from": {"directory": "/data/x"},
     "modules": {"a.so": {"sha256": "aa", "bytes": 1, "fnv1a64": 2}, "m.json": {"sha256": "ee"}}, "arch": "sm_100a"}
out = c.rehash(c.drop_entries(c.strip_paths(m), {"ee"}), {"aa": {"sha256": "bb", "bytes": 3, "fnv1a64": 4}})
check(out == {"kind": "K", "arch": "sm_100a", "modules": {"a.so": {"sha256": "bb", "bytes": 3, "fnv1a64": 4}}},
      "manifest: path keys and runtime roots dropped, excluded entries dropped, changed hashes updated")
check(c.fnv1a64(b"") == 0xCBF29CE484222325 and c.fnv1a64(b"a") == 0xAF63DC4C8601EC8C, "FNV-1a 64 reference values")
check(c.rule(c.REBUILD, "deepep", "cache/kernel.dispatch.123/kernel.cubin") is not None, "DeepEP dispatch cubins are rebuilt")
check(c.rule(c.EXCLUDE, "deepgemm", "cache/x.1/meta.json") is not None, "DeepGEMM meta.json is excluded")
# The groups the collector writes are the kernel groups kernels.toml pins (dest glm53f/<group>),
# except the FlashInfer cubin wheel, which comes from upstream.
import tempfile
import tomllib
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    (td / "moe").mkdir()
    (td / "moe" / "manifest.json").write_text(json.dumps({"deep_ep_root": str(td / "deep_ep")}))
    stage = {"artifacts": {"nn": {g: {"directory": str(td / g)} for g in ("dense", "norm", "head", "router", "moe", "prefill")},
                           **{g: str(td / g) for g in ("leaves", "fp8", "sdk", "projection", "rope")}},
             "deepgemm": {"path": str(td / "dg")}, "deepep": {"path": str(td / "ep")},
             "preloads": [{"path": str(td / "site" / "deep_gemm" / "_C.so")}]}
    collected = set(c.groups_of(stage))
with open(Path(__file__).resolve().parent.parent / "kernels.toml", "rb") as fh:
    pinned = {a["dest"].removeprefix("glm53f/") for a in tomllib.load(fh)["artifact"] if a.get("kind") == "kernel"}
check(collected == pinned - {"flashinfer-cubin"}, f"collector groups equal the pinned kernel groups ({sorted(collected ^ (pinned - {'flashinfer-cubin'}))})")
print("COLLECT_K_ASSETS_SELFTEST_OK")
