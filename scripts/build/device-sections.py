#!/usr/bin/env python3
"""Pin and check the device code of libraries built on the user's machine.

A model's native build (scripts/build/native-build.py) compiles a library on
the build host. Its host code may differ from one host compiler to another;
its device code, compiled by the pinned nvcc, must not. This tool names the
device code of a library with one string, the device_digest, computed from
the device ELFs cuobjdump extracts. The exact algorithm is in
device-sections.md next to this file; this file is its reference
implementation.

The manifest a model line pins in its own directory:

    {
      "schema": "inferground-native-device/2",
      "nvcc": "13.0.88",
      "files": {
        "libfoo.so": {
          "elf": { "1.sm_100a.cubin": "<elf digest>", ... },
          "ptx": { ... },
          "device_digest": "<sha256>"
        }
      }
    }

- `elf`: the digest of every device ELF, by the name cuobjdump gives it less
  the library's file-name stem (`libfoo.1.sm_100a.cubin` -> `1.sm_100a.cubin`).
- `ptx` (optional, `emit --ptx`): the same for the embedded PTX; checked only
  when present (an empty table: the library must embed none).
- `device_digest`: over the two tables; what a record, a model's sdk manifest
  or an engine's identity pins. A manifest must agree with itself.

Commands:

    device-sections.py digest [--cuobjdump BIN] [--ptx] [--lines] LIB
        one line, the 64-hex-digit device_digest of LIB (--lines: then the
        hashed text, each line indented by four spaces)
    device-sections.py emit   [--cuobjdump BIN] --nvcc 13.0.88 [--ptx] --out MANIFEST LIB...
    device-sections.py check  [--cuobjdump BIN] --manifest MANIFEST [--what TEXT] LIB...
        prints DEVICE_SECTIONS_OK, or the first difference and exits 1

native-build.py passes the cuobjdump next to the pinned nvcc. Standalone it
is --cuobjdump, else the first of $INFERGROUND_NATIVE_CUDA_HOME/bin,
$CUDA_HOME/bin, PATH, /usr/local/cuda/bin. It is a host tool: no GPU is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = "inferground-native-device/2"
ANON = re.compile(rb"(?:_GLOBAL__N__|_INTERNAL_)([0-9a-f]{8})_([0-9]+)_")
HEX = b"0123456789abcdef"
SHT_SYMTAB, SHT_STRTAB, SHT_NOBITS = 2, 3, 8


class Mismatch(Exception):
    """The library differs from the manifest (the message says how)."""


def normalise(data: bytes) -> bytes:
    """data with both hex fields of every `_GLOBAL__N__<8 hex>_<len>_<file>_cu_<8 hex>`
    and `_INTERNAL_<8 hex>_<len>_<file>_cu_<8 hex>` written as zeros (same length)."""
    out = bytearray(data)
    for m in ANON.finditer(data):
        tail = m.end() + int(m[2])
        h = data[tail + 1:tail + 9]
        if (int(m[2]) < 3 or data[tail - 3:tail] != b"_cu" or data[tail:tail + 1] != b"_"
                or len(h) != 8 or not all(c in HEX for c in h)):
            continue
        out[m.start(1):m.end(1)] = b"0" * 8
        out[tail + 1:tail + 9] = b"0" * 8
    return bytes(out)


def elf_digest(raw: bytes, what: str) -> str:
    """The digest of one device ELF (device-sections.md, "ELF digest")."""
    data = normalise(raw)
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise Mismatch(f"{what}: not a 64-bit little-endian ELF file")
    e_type, e_machine, e_version = struct.unpack_from("<HHI", data, 0x10)
    e_flags, = struct.unpack_from("<I", data, 0x30)
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    if shentsize != 64 or shnum == 0 or shoff + shnum * 64 > len(data):
        raise Mismatch(f"{what}: bad section header table")
    h = hashlib.sha256()
    h.update(b"ELF\0" + data[4:9] + struct.pack("<HHII", e_type, e_machine, e_version, e_flags))
    for i in range(shnum):
        _, typ, flags, _, off, size, link, info, align, entsize = struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * 64)
        if typ == SHT_STRTAB:
            continue
        if typ == SHT_NOBITS:
            body = bytearray()
        else:
            if off + size > len(data):
                raise Mismatch(f"{what}: section {i} lies outside the file")
            body = bytearray(data[off:off + size])
            if typ == SHT_SYMTAB:
                if entsize != 24 or size % 24:
                    raise Mismatch(f"{what}: section {i}: symbol table entries are not 24 bytes")
                for e in range(0, size, 24):
                    body[e:e + 4] = b"\0\0\0\0"  # st_name: an offset into a string table
        h.update(struct.pack("<IIQQIIQQ", i, typ, flags, size, link, info, align, entsize))
        h.update(hashlib.sha256(bytes(body)).digest())
    return h.hexdigest()


def find_cuobjdump(given: Path | None) -> Path:
    if given is not None:
        return given
    for home in (os.environ.get("INFERGROUND_NATIVE_CUDA_HOME"), os.environ.get("CUDA_HOME")):
        if home and (Path(home) / "bin" / "cuobjdump").is_file():
            return Path(home) / "bin" / "cuobjdump"
    found = shutil.which("cuobjdump")
    if found:
        return Path(found)
    if Path("/usr/local/cuda/bin/cuobjdump").is_file():
        return Path("/usr/local/cuda/bin/cuobjdump")
    raise ValueError("cuobjdump not found (pass --cuobjdump, or set CUDA_HOME)")


def extract(cuobjdump: Path, lib: Path, mode: str) -> dict[str, bytes]:
    """{name less the file-name stem: bytes} of what `cuobjdump --extract-<mode> all` writes."""
    with tempfile.TemporaryDirectory(prefix="device-sections-") as tmp:
        r = subprocess.run([str(cuobjdump), f"--extract-{mode}", "all", str(lib.resolve())],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            msg = (r.stderr or r.stdout).strip().splitlines()
            raise Mismatch(f"{lib.name}: cuobjdump --extract-{mode} failed"
                           f" ({msg[-1] if msg else f'exit {r.returncode}'})")
        stem = lib.name.split(".")[0] + "."
        return {p.name.removeprefix(stem): p.read_bytes() for p in sorted(Path(tmp).iterdir()) if p.is_file()}


def digest_lines(entry: dict) -> str:
    """The text device_digest() hashes (device-sections.md, "device_digest")."""
    lines = [f"elf {n} {entry['elf'][n]}\n" for n in sorted(entry["elf"], key=str.encode)]
    if "ptx" in entry:
        lines += [f"ptx {n} {entry['ptx'][n]}\n" for n in sorted(entry["ptx"], key=str.encode)]
    return "".join(lines)


def device_digest(entry: dict) -> str:
    return hashlib.sha256(digest_lines(entry).encode()).hexdigest()


def describe(cuobjdump: Path, lib: Path, ptx: bool) -> dict:
    entry: dict = {"elf": {n: elf_digest(b, f"{lib.name}: {n}") for n, b in extract(cuobjdump, lib, "elf").items()}}
    if not entry["elf"]:
        raise Mismatch(f"{lib.name}: no device ELF")
    if ptx:
        entry["ptx"] = {n: hashlib.sha256(normalise(b)).hexdigest() for n, b in extract(cuobjdump, lib, "ptx").items()}
    entry["device_digest"] = device_digest(entry)
    return entry


def load(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA!r}")
    if set(doc) - {"schema", "nvcc", "files"}:
        raise ValueError(f"{path}: unknown keys {sorted(set(doc) - {'schema', 'nvcc', 'files'})}")
    if not isinstance(doc.get("nvcc"), str) or not doc["nvcc"]:
        raise ValueError(f"{path}: `nvcc` (the release the hashes were made with) is required")
    files = doc.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{path}: `files` must be a non-empty table of library names")
    for name, e in files.items():
        if not isinstance(e, dict) or not isinstance(e.get("elf"), dict) or not e["elf"]:
            raise ValueError(f"{path}: files.{name}.elf must list at least one device ELF")
        if set(e) - {"elf", "ptx", "device_digest"}:
            raise ValueError(f"{path}: files.{name}: unknown keys {sorted(set(e) - {'elf', 'ptx', 'device_digest'})}")
        for k in ("elf", "ptx"):
            if k in e and not (isinstance(e[k], dict) and all(isinstance(v, str) and len(v) == 64 for v in e[k].values())):
                raise ValueError(f"{path}: files.{name}.{k} values must be sha256 hex digests")
        if e.get("device_digest") != device_digest(e):
            raise ValueError(f"{path}: files.{name}.device_digest does not match its elf / ptx hashes")
    return doc


def check_one(cuobjdump: Path, lib: Path, entry: dict, what: str, nvcc: str) -> str:
    got = describe(cuobjdump, lib, "ptx" in entry)
    for kind, label in (("elf", "device ELF"), ("ptx", "PTX")):
        if kind not in entry:
            continue
        want, have = entry[kind], got[kind]
        if set(want) != set(have):
            raise Mismatch(f"{what}: the {label}s of {lib.name} differ from the pinned build (nvcc {nvcc}):"
                           f" missing {sorted(set(want) - set(have))}, unexpected {sorted(set(have) - set(want))}")
        for n in sorted(want, key=str.encode):
            if want[n] != have[n]:
                raise Mismatch(f"{what}: the device code of {lib.name} differs from the pinned build (nvcc {nvcc}):"
                               f" {n} expected {want[n]}, got {have[n]}")
    return got["device_digest"]


def check(cuobjdump: Path, manifest: Path, libs: list[Path], what: str) -> dict[str, str]:
    """{file name: device_digest}; raises ValueError (bad manifest) or
    Mismatch. libs must be exactly the manifest's files."""
    doc = load(manifest)
    by_name = {p.name: p for p in libs}
    if len(by_name) != len(libs):
        raise ValueError(f"{what}: two libraries share a file name")
    if set(by_name) != set(doc["files"]):
        raise Mismatch(f"{what}: {manifest.name} pins {sorted(doc['files'])}, the build checks {sorted(by_name)}")
    return {n: check_one(cuobjdump, by_name[n], doc["files"][n], what, doc["nvcc"]) for n in sorted(by_name)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("digest", help="print the device_digest of a library (one line, 64 hex digits)")
    d.add_argument("--cuobjdump", type=Path)
    d.add_argument("--ptx", action="store_true", help="include the embedded PTX")
    d.add_argument("--lines", action="store_true", help="also print the hashed text, indented")
    d.add_argument("lib", type=Path)
    e = sub.add_parser("emit", help="write the manifest of the given libraries")
    e.add_argument("--cuobjdump", type=Path)
    e.add_argument("--nvcc", required=True, help="release of the nvcc that built them, e.g. 13.0.88")
    e.add_argument("--ptx", action="store_true", help="also pin the embedded PTX")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("libs", type=Path, nargs="+")
    c = sub.add_parser("check", help="compare libraries with a manifest")
    c.add_argument("--cuobjdump", type=Path)
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--what", default="device-sections", help="prefix of the error message")
    c.add_argument("libs", type=Path, nargs="+")
    args = ap.parse_args()
    try:
        cuobjdump = find_cuobjdump(args.cuobjdump)
        if args.cmd == "digest":
            entry = describe(cuobjdump, args.lib, args.ptx)
            print(entry["device_digest"])
            if args.lines:
                print("".join(f"    {l}" for l in digest_lines(entry).splitlines(keepends=True)), end="")
        elif args.cmd == "emit":
            doc = {"schema": SCHEMA, "nvcc": args.nvcc,
                   "files": {p.name: describe(cuobjdump, p, args.ptx) for p in args.libs}}
            args.out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
            print(f"wrote {args.out} ({len(args.libs)} libraries)")
        else:
            check(cuobjdump, args.manifest, args.libs, args.what)
            print("DEVICE_SECTIONS_OK")
    except (ValueError, Mismatch) as err:
        print(f"device-sections: error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
