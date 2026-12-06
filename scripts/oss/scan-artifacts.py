#!/usr/bin/env python3
"""Artifact scan gate: build outputs and release assets must not carry host paths.

Usage:
  scan-artifacts.py PATH ... [--private-rules FILE] [--json FILE]
                             [--max-hits N] [--strict-runtime]
  scan-artifacts.py --self-test

PATH may be a file, a directory (walked), a .tar/.tar.gz/.tgz archive or a
.whl/.zip archive (members are scanned in memory). Every file is scanned:
  * ELF files (executables, shared objects, cubins): printable strings of
    every section that has file contents, reported per section (for example
    .debug_line, .nv.merc.debug_line, .nv.global.init, .rodata);
  * anything else: printable strings of the whole file.

Rules (the privacy rules of scan-snapshot.py, applied to strings):
  home-path       /home/<name>, /Users/<name>
  host-path       /data/<x>, /srv/<x> (absolute paths of the build host)
  masked-path     a path whose leading segments were overwritten with underscores
                  of the same length but whose first real directory after the mask
                  (skipping .cache and further masked segments; the file name
                  itself does not count) still names a build-host directory:
                  one of MASKED_INTERNAL_DIRS, a name that starts like a model
                  work tree (MASKED_INTERNAL_RE), or one of the directory names
                  listed under [masked_path] dirs in --private-rules. Such a
                  mask hides the user but not the layout of the build host.
                  Fails in text files (JSON, TOML, headers, ...), which can be
                  rewritten when an asset is repacked. Inside binaries (ELF
                  sections, non-ELF binary data) it is report only: those strings
                  are __FILE__ and include paths that compilers and JITs embedded,
                  the published bytes are the ones measured on the GPU, and they
                  are not edited or rebuilt for this.
  private terms   with --private-rules (internal names, hosts, ports, paths)
  job-id          internal job ids (YYYYMMDD-HHMMSS-NNNN), report only: listed
                  under REPORT and in --json "report_only", never fail the gate

Archives inside archives (a wheel or tarball packed into a release asset) are
opened and scanned the same way. Inside an archive, a member without a known
extension is also opened when its content is a tar or gzip-compressed tar: the
layers of a container image saved with `docker save` or as an OCI layout
(`blobs/sha256/<digest>`) are scanned file by file. zstd-compressed layers are
not opened; save the image with gzip layers.

Everything under a directory named `runtime` inside `inferground-kernels/`
is third-party wheel content that InferGround does not redistribute; its hits
are listed separately and do not fail the gate unless --strict-runtime.

Exit 0 prints ARTIFACT_SCAN_OK; exit 1 prints ARTIFACT_SCAN_FAIL with the
artifact, the section and the offending string for each hit.
GPU code in a fatbin (the .nv_fatbin / __nv_relfatbin section of an ELF, or a
standalone .fatbin file) is often compressed, so its strings are not visible in
the raw bytes. Every fatbin is therefore also unpacked with `cuobjdump -xptx all`
and `cuobjdump -xelf all`, and each PTX file and cubin it holds is scanned like
any other file, reported as `<artifact>!fatbin/<file>`. Strings found there count
as strings inside a binary (a masked path is report only). cuobjdump is taken
from $CUOBJDUMP, the PATH, or /usr/local/cuda/bin. Without cuobjdump the
fatbins are counted as not unpacked and the scan still passes, unless
--require-fatbin; a fatbin that cuobjdump is present but cannot unpack always
fails the scan.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("scan_snapshot", HERE / "scan-snapshot.py")
_ss = importlib.util.module_from_spec(_spec)
sys.modules["scan_snapshot"] = _ss  # dataclasses resolve their module by name
_spec.loader.exec_module(_ss)

STR_RE = re.compile(rb"[\x20-\x7e]{4,}")
# Binary data files that are not ELF (weight tables, caches, graph dumps) produce short
# printable runs by chance ("5?Qz8"); only runs of at least this length are checked there.
BLOB_STR_RE = re.compile(rb"[\x20-\x7e]{12,}")
# ELF sections that hold machine code or (compressed) GPU code rather than strings get the
# same treatment: the fatbin sections of a binary, and the code sections.
FATBIN_SECTIONS = {".nv_fatbin", "__nv_relfatbin"}
FATBIN_MAGIC = b"\x50\xed\x55\xba"
BLOB_SECTIONS = {".nv_fatbin", "__nv_relfatbin", ".nvFatBinSegment", ".text", ".init", ".fini", ".plt", ".plt.got",
                 ".plt.sec"}
HOST_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:data|srv)/[A-Za-z0-9._-]+")
SHT_NOBITS = 8
# Not after "_", "/" or ".": a path inside a longer path. "-I/____/..." in a compiler command is a path.
MASKED_PATH_RE = re.compile(r"(?<![_/.])/_{3,}(?:/[A-Za-z0-9._+-]+)+")
# Generic build-host directory names; host-specific ones come from --private-rules.
MASKED_INTERNAL_DIRS = {"aot", "runs", "exchange", "benchmark", "raw", "bin", "assets", "scratch",
                        # the layout of a user's home directory (a Windows or WSL checkout under Documents)
                        "Documents", "Desktop", "Downloads", "OneDrive"}
MASKED_INTERNAL_RE = re.compile(r"(?:inferground|dsv4|dsv41f?|glm53|v41f|sglang|full)(?:[-_.][A-Za-z0-9._-]*)?$", re.I)


def masked_internal(path: str, extra_dirs: frozenset = frozenset()) -> str | None:
    """The build-host directory a masked path still names, or None (the file name is not checked)."""
    segs = [x for x in path.split("/") if x]
    for seg in segs[:-1]:
        if re.fullmatch(r"_+", seg) or seg == ".cache":
            continue
        return seg if seg in MASKED_INTERNAL_DIRS or seg in extra_dirs or MASKED_INTERNAL_RE.match(seg) else None
    return None


def load_masked_dirs(path: Path | None) -> frozenset:
    """[masked_path] dirs of a private rules file."""
    if path is None or not path.exists():
        return frozenset()
    import tomllib
    return frozenset(tomllib.loads(path.read_text(encoding="utf-8")).get("masked_path", {}).get("dirs", []))


def elf_sections(data: bytes):
    """Yield (section name, bytes) for an ELF64 little-endian image, else None."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if not shoff or shentsize < 64 or shoff + shnum * shentsize > len(data):
        return None
    hdrs = []
    for i in range(shnum):
        off = shoff + i * shentsize
        name, typ = struct.unpack_from("<II", data, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", data, off + 24)
        hdrs.append((name, typ, sh_offset, sh_size))
    if shstrndx >= len(hdrs):
        return None
    strtab_off, strtab_size = hdrs[shstrndx][2], hdrs[shstrndx][3]
    strtab = data[strtab_off:strtab_off + strtab_size]

    def nm(o: int) -> str:
        end = strtab.find(b"\x00", o)
        return strtab[o:end if end >= 0 else None].decode("ascii", "replace")

    out = []
    for name, typ, off, size in hdrs:
        if typ == SHT_NOBITS or size == 0 or off + size > len(data):
            continue
        out.append((nm(name) or "(unnamed)", data[off:off + size]))
    return out


def is_tar(data: bytes) -> bool:
    """A tar archive, plain or gzip-compressed (container image layers have no extension)."""
    if data[:2] == b"\x1f\x8b":
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                tf.next()
            return True
        except (tarfile.TarError, OSError, EOFError):
            return False
    return len(data) > 262 and data[257:262] == b"ustar"


def find_cuobjdump() -> str | None:
    env = os.environ.get("CUOBJDUMP")
    if env:
        return env
    return shutil.which("cuobjdump") or next(
        (c for c in ("/usr/local/cuda/bin/cuobjdump",) if os.access(c, os.X_OK)), None)


class ArtifactScan:
    def __init__(self, terms, max_hits: int, strict_runtime: bool, masked_dirs: frozenset = frozenset(),
                 cuobjdump: str | None = None, require_fatbin: bool = False):
        self.cuobjdump = cuobjdump
        self.require_fatbin = require_fatbin
        self.fatbins = 0          # fatbins seen
        self.fatbin_files = 0     # PTX files and cubins unpacked from them
        self.fatbin_skipped = []  # artifacts whose fatbin was not unpacked: no cuobjdump
        self.fatbin_failed = []   # (artifact, error): cuobjdump could not unpack
        self.terms = terms
        self.masked_dirs = masked_dirs
        self.max_hits = max_hits
        self.strict_runtime = strict_runtime
        # (artifact, section, rule) -> set of strings
        self.hits: dict = defaultdict(set)
        self.runtime_hits: dict = defaultdict(set)
        self.reports: dict = defaultdict(set)  # report-only rules, same key
        self.files = 0
        self.elf = 0

    def check_strings(self, artifact: str, section: str, blob: bytes, runtime: bool,
                      str_re: re.Pattern[bytes] = STR_RE, text: bool = False) -> None:
        target = self.runtime_hits if runtime else self.hits
        for m in str_re.finditer(blob):
            s = m.group(0).decode("ascii")
            for rx, rule in ((_ss.HOME_RE, "home-path"), (HOST_PATH_RE, "host-path")):
                for hm in rx.finditer(s):
                    target[(artifact, section, rule)].add(s[max(0, hm.start() - 40):hm.end() + 80])
            for mm in MASKED_PATH_RE.finditer(s):
                if masked_internal(mm.group(0), self.masked_dirs) and not runtime:
                    (target if text and "!fatbin/" not in artifact else self.reports)[(artifact, section, "masked-path")].add(
                        s[max(0, mm.start() - 40):mm.end() + 80])
            for t in self.terms:
                tm = t.regex.search(s)
                if tm:
                    target[(artifact, section, t.rule)].add(s[max(0, tm.start() - 40):tm.end() + 80])
            if not runtime:
                for jm in _ss.JOB_ID_RE.finditer(s):
                    self.reports[(artifact, section, "job-id")].add(s[max(0, jm.start() - 40):jm.end() + 80])

    def scan_bytes(self, artifact: str, data: bytes) -> None:
        name = artifact.lower()
        nested = "!" in artifact
        if nested and not name.endswith((".whl", ".zip")) and is_tar(data):
            name += ".tar"
        if name.endswith((".tar", ".tar.gz", ".tgz")) and nested:
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        self.scan_bytes(f"{artifact}!{m.name}", tf.extractfile(m).read())
            return
        if name.endswith((".whl", ".zip")) and "!" in artifact:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        self.scan_bytes(f"{artifact}!{info.filename}", zf.read(info))
            return
        self.files += 1
        runtime = "/inferground-kernels/runtime/" in "/" + artifact or artifact.startswith("inferground-kernels/runtime/")
        secs = elf_sections(data)
        if secs is None:
            head = data[:8192]
            text = b"\x00" not in head
            if text:
                try:
                    head.decode("utf-8")
                except UnicodeDecodeError as e:
                    text = e.start > len(head) - 4  # a multi-byte character cut at the boundary
            self.check_strings(artifact, "(file)", data, runtime, STR_RE if text else BLOB_STR_RE, text)
            if data[:4] == FATBIN_MAGIC:
                self.scan_fatbin(artifact, data)
            return
        self.elf += 1
        if any(n in FATBIN_SECTIONS for n, _ in secs):
            self.scan_fatbin(artifact, data)
        for name, blob in secs:
            if name in BLOB_SECTIONS or name.startswith(".text."):
                self.check_strings(artifact, name, blob, runtime, BLOB_STR_RE)
            else:
                self.check_strings(artifact, name, blob, runtime)

    def scan_fatbin(self, artifact: str, data: bytes) -> None:
        """Unpack the fatbin(s) of an ELF or a standalone fatbin with cuobjdump and scan every member."""
        if "!fatbin/" in artifact:
            return
        self.fatbins += 1
        if not self.cuobjdump:
            self.fatbin_skipped.append(artifact)
            return
        with tempfile.TemporaryDirectory() as td:
            # cuobjdump names what it extracts after its input: keep the artifact's own file name.
            src = Path(td) / (re.sub(r"[^A-Za-z0-9._+-]", "_", artifact.rsplit("/", 1)[-1].rsplit("!", 1)[-1])
                              or "input.bin")
            src.write_bytes(data)
            out = Path(td) / "x"
            out.mkdir()
            errs = []
            for flag in ("-xptx", "-xelf"):
                try:
                    r = subprocess.run([self.cuobjdump, flag, "all", str(src)], cwd=out, capture_output=True,
                                       text=True, timeout=600)
                except (OSError, subprocess.TimeoutExpired) as e:
                    errs.append(f"{flag}: {e}")
                    continue
                if r.returncode != 0:
                    errs.append(f"{flag}: rc={r.returncode} {(r.stderr or r.stdout).strip()[:200]}")
            members = sorted(f for f in out.iterdir() if f.is_file())
            if errs and not members:
                self.fatbin_failed.append((artifact, "; ".join(errs)))
                return
            for f in members:
                self.fatbin_files += 1
                self.scan_bytes(f"{artifact}!fatbin/{f.name}", f.read_bytes())

    def scan_path(self, p: Path, label: str | None = None) -> None:
        label = label or str(p)
        name = p.name.lower()
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for f in sorted(files):
                    fp = Path(root) / f
                    if fp.is_symlink():
                        continue
                    self.scan_path(fp, str(Path(label) / fp.relative_to(p)))
            return
        if name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(p) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        self.scan_bytes(f"{label}!{m.name}", tf.extractfile(m).read())
            return
        if name.endswith((".whl", ".zip")):
            with zipfile.ZipFile(p) as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        self.scan_bytes(f"{label}!{info.filename}", zf.read(info))
            return
        self.scan_bytes(label, p.read_bytes())

    def report(self, json_path: str | None) -> int:
        def rows(d):
            return sorted(((a, s, r, sorted(v)) for (a, s, r), v in d.items()), key=lambda x: (x[0], x[1], x[2]))

        main, rt = rows(self.hits), rows(self.runtime_hits)
        arts = {a for a, *_ in main}
        print(f"ARTIFACT_SCAN files={self.files} elf={self.elf} artifacts_with_hits={len(arts)} "
              f"findings={len(main)} runtime_findings={len(rt)} fatbins={self.fatbins} "
              f"fatbin_members={self.fatbin_files} fatbin_not_unpacked={len(self.fatbin_skipped)} "
              f"fatbin_failed={len(self.fatbin_failed)}")
        if self.fatbin_skipped:
            print(f"  NOTE {len(self.fatbin_skipped)} fatbin(s) not unpacked: cuobjdump not found"
                  + (" -- failing (--require-fatbin)" if self.require_fatbin else
                     " (set CUOBJDUMP or install the CUDA toolkit to scan their compressed contents)"))
        for a, e in self.fatbin_failed:
            print(f"  FATBIN_FAIL {a}: {e}")
        for a, s, r, strs in main:
            print(f"  HIT {a} [{s}] {r}: {len(strs)} string(s)")
            for x in strs[: self.max_hits]:
                print(f"      {x[:180]}")
        rep = rows(self.reports)
        for rule in sorted({r for _, _, r, _ in rep}):
            rr = [x for x in rep if x[2] == rule]
            print(f"  REPORT {rule} (does not fail the gate): {sum(len(v) for *_, v in rr)} string(s) "
                  f"in {len({a for a, *_ in rr})} file(s)")
            for a, s, r, strs in rr:
                print(f"    {a} [{s}]: {len(strs)}")
                for x in strs[: self.max_hits]:
                    print(f"      {x[:180]}")
        if rt:
            print(f"  third-party runtime content (not redistributed): {len({a for a, *_ in rt})} file(s) with hits"
                  + (" -- failing (--strict-runtime)" if self.strict_runtime else " -- informational"))
        if json_path:
            Path(json_path).write_text(json.dumps({
                "files": self.files, "elf": self.elf, "fatbins": self.fatbins,
                "fatbin_members": self.fatbin_files, "fatbin_not_unpacked": self.fatbin_skipped,
                "fatbin_failed": [{"artifact": a, "error": e} for a, e in self.fatbin_failed],
                "findings": [{"artifact": a, "section": s, "rule": r, "count": len(v), "sample": v[:20]}
                             for a, s, r, v in main],
                "runtime_findings": [{"artifact": a, "section": s, "rule": r, "count": len(v), "sample": v[:5]}
                                     for a, s, r, v in rt],
                "report_only": [{"artifact": a, "section": s, "rule": r, "count": len(v), "sample": v[:20]}
                                for a, s, r, v in rep],
            }, indent=2) + "\n")
        failed = (bool(main) or (self.strict_runtime and bool(rt)) or bool(self.fatbin_failed)
                  or (self.require_fatbin and bool(self.fatbin_skipped)))
        print("ARTIFACT_SCAN_FAIL" if failed else "ARTIFACT_SCAN_OK")
        return 1 if failed else 0


def make_elf(sections: list[tuple[str, bytes]]) -> bytes:
    """Minimal ELF64 LE image with the given sections (self-test only)."""
    names = b"\x00" + b"".join(n.encode() + b"\x00" for n, _ in sections) + b".shstrtab\x00"
    body = b""
    offs = []
    base = 64
    for _, d in sections:
        offs.append(base + len(body))
        body += d
    shstr_off = base + len(body)
    body += names
    shoff = base + len(body)
    hdr = bytearray(64)
    hdr[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", hdr, 0x28, shoff)
    struct.pack_into("<HHH", hdr, 0x3A, 64, len(sections) + 2, len(sections) + 1)
    shdrs = bytearray(64)  # null section
    pos = 1
    for (n, d), off in zip(sections, offs):
        sh = bytearray(64)
        struct.pack_into("<II", sh, 0, pos, 1)
        struct.pack_into("<QQ", sh, 24, off, len(d))
        shdrs += sh
        pos += len(n) + 1
    sh = bytearray(64)
    struct.pack_into("<II", sh, 0, pos, 3)
    struct.pack_into("<QQ", sh, 24, shstr_off, len(names))
    shdrs += sh
    return bytes(hdr) + body + bytes(shdrs)


def self_test() -> int:
    ok = True

    def check(label, cond):
        nonlocal ok
        print(f"  SELFTEST {'ok  ' if cond else 'FAIL'} {label}")
        ok &= cond

    home = "/ho" + "me/someone/.cargo/registry/src/x/lib.rs"
    host = "/da" + "ta/build/kernels/k.cu"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        out = td / "out" / "release"
        (out / "inferground-kernels" / "runtime" / "torch").mkdir(parents=True)
        (out / "inferground").write_bytes(make_elf([(".rodata", b"\x00panic at " + home.encode() + b"\x00"),
                                                  (".text", b"\x90" * 64)]))
        (out / "inferground-kernels" / "k.cubin").write_bytes(
            make_elf([(".nv.merc.debug_line", b"\x01\x02" + host.encode() + b"\x00")]))
        (out / "inferground-kernels" / "clean.cubin").write_bytes(make_elf([(".text", b"/usr/local/cuda/include\x00")]))
        (out / "inferground-kernels" / "runtime" / "torch" / "libtorch.so").write_bytes(
            make_elf([(".rodata", home.encode())]))
        asset = td / "glm53-x-abc1234.tar.gz"
        with tarfile.open(asset, "w:gz") as tf:
            data = make_elf([(".debug_line", host.encode())])
            info = tarfile.TarInfo("glm53-x-abc1234/k.cubin")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        jid = "2026" + "1123-085533-" + "5274"
        nested = td / "glm53-y-def5678.tar.gz"
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as zf:
            zf.writestr("pkg/lib.so", make_elf([(".comment", host.encode())]))
        with tarfile.open(nested, "w:gz") as tf:
            for nm_, data in (("glm53-y-def5678/inner.whl", inner.getvalue()),
                              ("glm53-y-def5678/MANIFEST.json", f'{{"job": "{jid}"}}'.encode())):
                info = tarfile.TarInfo(nm_)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        (out / "inferground-kernels" / "table.bin").write_bytes(b"\x00\x81" + b"5?Qz8" + b"\x00\x82"
                                                             + b"\x00" + host.encode() + b"\x00")
        terms = [_ss.Term("test-term", re.compile(r"(?<![A-Za-z0-9])qz8(?![0-9])", re.I), "test")]
        layer = io.BytesIO()
        with tarfile.open(fileobj=layer, mode="w:gz") as lt:
            data = make_elf([(".rodata", b"\x00" + host.encode() + b"/torch/include/c10/util/Exception.h\x00")])
            info = tarfile.TarInfo("opt/inferground/release/inferground")
            info.size = len(data)
            lt.addfile(info, io.BytesIO(data))
        image = td / "image.tar"
        with tarfile.open(image, "w") as it:
            for nm_, data in (("blobs/sha256/" + "ab" * 32, layer.getvalue()), ("index.json", b'{"layers": []}')):
                info = tarfile.TarInfo(nm_)
                info.size = len(data)
                it.addfile(info, io.BytesIO(data))
        sc = ArtifactScan(terms, 3, False)
        sc.scan_path(out, "release")
        sc.scan_path(image, "image.tar")
        sc.scan_path(asset)
        sc.scan_path(nested)
        keys = {(a.split("!")[-1].split("/")[-1], s, r) for (a, s, r) in sc.hits}
        check("panic path in the binary's .rodata", ("inferground", ".rodata", "home-path") in keys)
        check("host path in a cubin debug section", ("k.cubin", ".nv.merc.debug_line", "host-path") in keys)
        check("host path inside a release-asset archive", ("k.cubin", ".debug_line", "host-path") in keys)
        check("host path inside a wheel inside a release asset",
              (f"{nested}!glm53-y-def5678/inner.whl!pkg/lib.so", ".comment", "host-path") in sc.hits)
        check("job id reported, not counted as a hit",
              (f"{nested}!glm53-y-def5678/MANIFEST.json", "(file)", "job-id") in sc.reports
              and not any(r == "job-id" for (_, _, r) in sc.hits))
        check("binary data: short chance strings skipped, long ones checked",
              ("release/inferground-kernels/table.bin", "(file)", "host-path") in sc.hits
              and not any(r == "test-term" for (_, _, r) in sc.hits))
        check("container image: extensionless gzip layer opened, binary inside scanned",
              (f"image.tar!blobs/sha256/{'ab' * 32}!opt/inferground/release/inferground", ".rodata", "host-path")
              in sc.hits)
        masked = {
            "/" + "_" * 11 + "/hostdir-w/aot/megamoe/out-x/k.cu": True,
            "/" + "_" * 11 + "/runs/r3-shared-seed/jit/" + "_" * 9 + "/kernel.cu": True,
            "/" + "_" * 10 + "/" + "_" * 40 + "/dsv4_attn_metadata_kernels.py": False,
            "/" + "_" * 10 + "/.cache/" + "_" * 27 + "/raw/x/preparation-compiler": True,
            "/" + "_" * 16 + "/.cache/dsv4-r1-lower-buckets-6c/torch/include/c10/x.h": True,
            "/" + "_" * 10 + "/benchmark/x/venv/lib/x.h": True,
            "/" + "_" * 31 + "/csrc/jit_kernels/impls/x.hpp": False,
            "/" + "_" * 8 + "/include/cuda.h": False,
            "/" + "_" * 23 + "/Documents/" + "_" * 9 + "/ref/sglang/csrc/topk.cuh": True,
        }
        mx = td / "masked.json"
        mx.write_bytes(b"\n".join(json.dumps({"cmd": f"nvcc -I{m}"}).encode() for m in masked))
        scm = ArtifactScan([], 100, False, frozenset({"hostdir-w"}))
        scm.scan_path(mx, "masked.json")
        got = {x for v in scm.hits.values() for x in v}
        check("masked paths naming an internal workspace fail in text files; masked upstream trees do not",
              all(any(m in g for g in got) == want for m, want in masked.items())
              and set(r for (_, _, r) in scm.hits) == {"masked-path"})
        fat = td / "fat.so"
        fat.write_bytes(make_elf([("__nv_relfatbin", b"\x01\x9c#!Qz8\x00\x8f" + host.encode() + b"\x00"),
                                  (".rodata", b"\x00qz8-a\x00")]))
        scf = ArtifactScan(terms, 100, False)
        scf.scan_path(fat, "fat.so")
        check("fatbin section: short chance strings skipped, long ones checked; .rodata keeps short strings",
              ("fat.so", "__nv_relfatbin", "host-path") in scf.hits
              and ("fat.so", "__nv_relfatbin", "test-term") not in scf.hits
              and ("fat.so", ".rodata", "test-term") in scf.hits)
        mso = td / "masked.so"
        mso.write_bytes(make_elf([(".rodata", b"\x00" + next(iter(masked)).encode() + b"\x00")]))
        scb = ArtifactScan([], 100, False, frozenset({"hostdir-w"}))
        scb.scan_path(mso, "masked.so")
        check("masked paths inside a binary are report only",
              not scb.hits and ("masked.so", ".rodata", "masked-path") in scb.reports and scb.report(None) == 0)
        check("system paths are clean", not any(a.endswith("clean.cubin") for (a, _, _) in sc.hits))
        check("runtime wheel content is informational", len(sc.runtime_hits) == 1 and sc.report(None) == 1)
        sc2 = ArtifactScan([], 3, True)
        sc2.scan_path(out / "inferground-kernels" / "runtime", "inferground-kernels/runtime")
        check("--strict-runtime fails on runtime hits", sc2.report(None) == 1)
        sc3 = ArtifactScan([], 3, False)
        sc3.scan_path(out / "inferground-kernels" / "clean.cubin")
        check("clean artifact passes", sc3.report(None) == 0)
        # Fatbins: a fake cuobjdump stands in for the CUDA toolkit, so the test runs anywhere.
        masked_ptx = "/" + "_" * 23 + "/Documents/" + "_" * 9 + "/ref/csrc/topk.cuh"
        fake = td / "fake-cuobjdump"
        fake.write_text("#!/bin/sh\n"
                        "case \"$1\" in -xptx) printf '.version 9.0\\n.file 1 \"%s\"\\n.file 2 \"%s\"\\n' "
                        f"'{host}' '{masked_ptx}' > k.1.sm_100.ptx;; esac\n")
        fake.chmod(0o755)
        broken = td / "broken-cuobjdump"
        broken.write_text("#!/bin/sh\necho 'not a fatbin' >&2; exit 1\n")
        broken.chmod(0o755)
        zfat = td / "zfat.so"
        zfat.write_bytes(make_elf([(".nv_fatbin", b"\x50\xed\x55\xba" + bytes(range(256)) * 4),
                                   (".rodata", b"\x00clean\x00")]))
        scz = ArtifactScan([], 100, False, cuobjdump=str(fake))
        scz.scan_path(zfat, "zfat.so")
        check("a compressed fatbin is unpacked: a host path in its PTX fails, a masked home layout is reported",
              ("zfat.so!fatbin/k.1.sm_100.ptx", "(file)", "host-path") in scz.hits
              and ("zfat.so!fatbin/k.1.sm_100.ptx", "(file)", "masked-path") in scz.reports
              and scz.fatbins == 1 and scz.fatbin_files == 1 and scz.report(None) == 1)
        sfat = td / "k.fatbin"
        sfat.write_bytes(b"\x50\xed\x55\xba" + bytes(range(256)) * 4)
        scs = ArtifactScan([], 100, False, cuobjdump=str(fake))
        scs.scan_path(sfat, "k.fatbin")
        check("a standalone fatbin file is unpacked too",
              ("k.fatbin!fatbin/k.1.sm_100.ptx", "(file)", "host-path") in scs.hits)
        scx = ArtifactScan([], 100, False, cuobjdump=str(broken))
        scx.scan_path(zfat, "zfat.so")
        check("a fatbin that cuobjdump cannot unpack fails", len(scx.fatbin_failed) == 1 and scx.report(None) == 1)
        scn = ArtifactScan([], 100, False)
        scn.scan_path(zfat, "zfat.so")
        scr = ArtifactScan([], 100, False, require_fatbin=True)
        scr.scan_path(zfat, "zfat.so")
        check("without cuobjdump a fatbin is counted as not unpacked; --require-fatbin fails on it",
              scn.fatbin_skipped == ["zfat.so"] and scn.report(None) == 0 and scr.report(None) == 1)
    print("SELFTEST: OK" if ok else "SELFTEST: FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--private-rules", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--max-hits", type=int, default=3)
    ap.add_argument("--strict-runtime", action="store_true")
    ap.add_argument("--require-fatbin", action="store_true",
                    help="fail when a fatbin cannot be unpacked because cuobjdump is not found")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.paths:
        ap.error("at least one PATH is required")
    # A rule that waits for a tree (requires_path) has no tree to wait for here: artifacts skip it.
    terms = [t for t in (_ss.load_private_rules(Path(a.private_rules)) if a.private_rules else []) if not t.requires]
    masked_dirs = load_masked_dirs(Path(a.private_rules)) if a.private_rules else frozenset()
    sc = ArtifactScan(terms, a.max_hits, a.strict_runtime, masked_dirs, find_cuobjdump(), a.require_fatbin)
    for p in a.paths:
        sc.scan_path(Path(p))
    return sc.report(a.json)


if __name__ == "__main__":
    sys.exit(main())
