#!/usr/bin/env python3
"""Package pre-generated kernels as release assets and pin them in a lock file.

Some kernels are produced by Python toolchains (Triton, TileLang, tvm-ffi
exports) at a fixed upstream commit. They are not committed; they are
published as assets of a GitHub release of the public repository, and the
build downloads them by SHA-256 through scripts/oss/fetch-third-party.py.

Usage:
  release-assets.py pack SPEC --model M --stage DIR --out DIR [--tag assets] [--lock FILE]
  release-assets.py upload-plan --out DIR [--tag assets] --lock KERNELS_TOML ...
  release-assets.py check KERNELS_TOML ...
  release-assets.py self-test

Naming rule (one rule for every model; `check` enforces it on kernels.toml):
  * every asset lives on one fixed release, tag `assets`, whatever InferGround
    release first used it; versioned releases (v<year>.<month>.<day>) carry
    only notes, so an old version always downloads its own assets;
  * asset file: <scope>-<name>-<pin>.tar.gz, scope = glm53 | dsv4pro |
    dsv41f | common (shared by several models) | the key a model directory
    declares in models/<dir>/<dir>-serve/assets/SCOPE, name and pin in
    [a-z0-9._-] (pin = upstream commit, 7 to 40 hex, or a version);
  * every asset is produced by `pack`, so it carries LICENSES/, MANIFEST.json
    and a single top-level directory (strip_components = 1, unpack = "tar");
  * assets are immutable and only added: an uploaded file is never replaced
    or deleted (deleting one needs the user's approval). Changed content gets
    a new pin, so a new file name beside the old one.
    (Immutability starts with the first upload: before a file's first
    upload, its contents may still be replaced; the lock entry then carries
    the new sha256, and the pre-upload scan checks it.)

SPEC (TOML), one [[asset]] per archive:

  [[asset]]
  name       = "glm53-router-triton"          # archive base name
  version    = "933853a3"                      # upstream pin the files were generated from
  license    = "Apache-2.0"                    # SPDX of the generated files
  files      = ["router/*.cubin"]              # globs relative to --stage
  licenses   = ["LICENSES/sglang.LICENSE"]     # upstream LICENSE/NOTICE texts (repo-relative); required
  regenerate = "scripts/glm53/regen-router.sh" # script that rebuilds the files; required
  dest       = "router"                        # unpack destination under the kernel dir; required
  kind       = "kernel"                        # optional: "kernel" (default) or "source" for new entries
  toolchain  = { triton = "3.8.0", python = "3.12" }

pack writes <out>/<model>-<name>-<version>.tar.gz with a single top-level
directory of the same name. The archive is deterministic
(sorted members, zero mtimes and owners) and contains the files, the license
texts under LICENSES/, and MANIFEST.json (pins, toolchain, regenerate
command, per-file SHA-256). With --lock, the matching [[artifact]] entries
of the model's kernels.toml (read by scripts/build/fetch-artifacts.py
through build.sh) are created or updated, other entries are kept:

  [[artifact]]
  name = "<name>"
  kind = "kernel"
  version = "<upstream pin>"
  url = "https://github.com/InferGround/inferground/releases/download/<tag>/<model>-<name>-<pin>.tar.gz"
  sha256 = "<archive sha256>"
  dest = "<dir under inferground-kernels/>"
  unpack = "tar"
  strip_components = 1

upload-plan checks before it prints anything: every archive in DIR must match
SHA256SUMS and the [[artifact]] entry of the given lock files whose URL names
it under TAG (same sha256), every such entry must have its archive in DIR, and
every archive must pass the artifact scan and carry the license texts of what
its libraries link (pytorch.LICENSE for libtorch / c10, tvm-ffi.LICENSE and
tvm-ffi.NOTICE for libtvm_ffi, tvm.LICENSE and tvm.NOTICE with a bundled
libtvm_runtime.so; `pack` refuses an asset that misses them). Only then does
it print the upload command. Nothing here talks to GitHub;
the upload is a manual step after the user has created the repository and
approved the release.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

REPO_URL = "https://github.com/InferGround/inferground"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Release scopes: the public lines' keys and "common", plus the key a model directory declares in
# models/<dir>/<dir>-serve/assets/SCOPE. A line outside the public snapshot keeps its key in its own
# directory, which the snapshot excludes whole; releasing it later needs no change here.
PUBLIC_SCOPES = ("glm53", "dsv4pro", "dsv41f", "common")


# Where a model directory declares its scope; the self-test builds its fake tree from this same
# pattern (each "*" replaced by the model's name), so the two agree in any layout.
SCOPE_GLOB = "models/*/b200x8/*-serve/assets/SCOPE"


def declared_scopes(repo: Path) -> tuple:
    keys = []
    for f in sorted(repo.glob(SCOPE_GLOB)):
        key = f.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[a-z][a-z0-9]*", key) or key in PUBLIC_SCOPES or key in keys:
            sys.exit(f"{f}: a declared scope must be one new lowercase key, not {key!r}")
        keys.append(key)
    return tuple(keys)


SCOPES = PUBLIC_SCOPES + declared_scopes(REPO_ROOT)
ASSET_TAG = "assets"
ASSET_URL_RE = re.compile(
    re.escape(REPO_URL) + r"/releases/download/" + ASSET_TAG + r"/"
    r"(?P<scope>" + "|".join(SCOPES) + r")-(?P<rest>[a-z0-9._-]+)\.tar\.gz$")


def host_executable(data: bytes) -> bool:
    """A file the host runs: a script (#!) or an x86-64 / AArch64 ELF program
    (ET_EXEC, or a PT_INTERP header: PIE). Shared libraries and CUDA cubins
    (EM_CUDA ELF images) are not. Content decides, not the staged mode, so a
    wheel library staged as 0755 packs exactly as before."""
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


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_spec(path: Path) -> list[dict]:
    with open(path, "rb") as fh:
        assets = tomllib.load(fh).get("asset", [])
    pin_re = re.compile(r"[0-9a-f]{7,40}|[0-9][a-z0-9._-]*")
    for i, a in enumerate(assets):
        for key in ("name", "version", "license", "files", "licenses", "regenerate", "dest"):
            if not a.get(key):
                sys.exit(f"{path}: asset {i} misses '{key}' (license texts and a regenerate script are mandatory)")
        if not re.fullmatch(r"[a-z0-9._-]+", a["name"]) or not pin_re.fullmatch(a["version"]):
            sys.exit(f"{path}: asset {a['name']}: name must be [a-z0-9._-] and version a commit "
                     f"(7-40 hex) or a version starting with a digit")
    return assets


def elf_needed(data: bytes) -> list[str]:
    """DT_NEEDED entries of a 64-bit little-endian ELF image ([] for anything else)."""
    import struct
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    try:
        shoff, = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
        secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
        out = []
        for _name, typ, _fl, _addr, off, size, link, _info, _al, entsize in secs:
            if typ != 6:  # SHT_DYNAMIC
                continue
            stroff = secs[link][4]
            for k in range(0, size, entsize or 16):
                tag, val = struct.unpack_from("<qQ", data, off + k)
                if tag == 0:
                    break
                if tag == 1:  # DT_NEEDED
                    end = data.index(b"\0", stroff + val)
                    out.append(data[stroff + val:end].decode("utf-8", "replace"))
        return out
    except (struct.error, IndexError, ValueError):
        return []


# Third-party code compiled into a library through the headers of what it links
# (inline templates and the C++ ABI glue of PyTorch / c10 and tvm-ffi) is
# redistributed with the library, so its license text ships with it; a bundled
# TVM runtime brings the TVM texts. Same rule as the DeepSeek-V4-Pro collector.
LINKED_TEXTS = [
    (lambda n: n.startswith(("libtorch", "libc10")), ["pytorch.LICENSE"], "links libtorch / c10"),
    (lambda n: n == "libtvm_ffi.so", ["tvm-ffi.LICENSE", "tvm-ffi.NOTICE"], "links libtvm_ffi"),
]
TVM_RUNTIME_TEXTS = ["tvm.LICENSE", "tvm.NOTICE"]


def missing_linked_texts(members: dict[str, bytes], texts: set[str]) -> list[str]:
    """Why the license texts in TEXTS do not cover what the ELF members link."""
    bad = []
    for rel, data in sorted(members.items()):
        need = elf_needed(data)
        for match, want, why in LINKED_TEXTS:
            if any(match(n) for n in need):
                miss = [w for w in want if w not in texts]
                if miss:
                    bad.append(f"{rel} {why}: add {', '.join('LICENSES/' + m for m in miss)}")
        if rel.rsplit("/", 1)[-1] == "libtvm_runtime.so":
            miss = [w for w in TVM_RUNTIME_TEXTS if w not in texts]
            if miss:
                bad.append(f"{rel} is the TVM runtime: add {', '.join('LICENSES/' + m for m in miss)}")
    return bad


def deterministic_tar(entries: list[tuple[str, bytes]]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in sorted(entries):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            # Host executables keep their executable bit (the DeepGEMM runtime's
            # nvcc-readonly stub); every other member stays 0644, so an archive
            # without one is byte-identical to before.
            info.mode = 0o755 if host_executable(data) else 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tf.addfile(info, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    return out.getvalue()


def pack_one(a: dict, stage: Path, repo: Path, model: str) -> tuple[str, bytes]:
    files: list[Path] = []
    for pat in a["files"]:
        hits = sorted(p for p in stage.glob(pat) if p.is_file())
        if not hits:
            sys.exit(f"asset {a['name']}: pattern {pat!r} matches nothing under {stage}")
        files.extend(hits)
    prefix = f"{model}-{a['name']}-{a['version']}"
    entries: list[tuple[str, bytes]] = []
    per_file = {}
    for p in files:
        rel = str(p.relative_to(stage))
        data = p.read_bytes()
        per_file[rel] = sha256_bytes(data)
        entries.append((f"{prefix}/{rel}", data))
    seen: dict[str, str] = {}
    for lic in a["licenses"]:
        lp = repo / lic
        if not lp.is_file():
            sys.exit(f"asset {a['name']}: license text not found: {lic}")
        # Texts land under LICENSES/<basename>: two paths with one basename
        # would give the archive two members with the same name.
        if lp.name in seen:
            sys.exit(f"asset {a['name']}: license texts {seen[lp.name]} and {lic} share the name {lp.name}")
        seen[lp.name] = lic
        entries.append((f"{prefix}/LICENSES/{lp.name}", lp.read_bytes()))
    linked = missing_linked_texts({str(p.relative_to(stage)): p.read_bytes() for p in files}, set(seen))
    if linked:
        sys.exit(f"asset {a['name']}: license texts missing for linked code:\n  " + "\n  ".join(linked))
    if not (repo / a["regenerate"]).is_file():
        sys.exit(f"asset {a['name']}: regenerate script not found: {a['regenerate']}")
    manifest = {
        "name": a["name"], "version": a["version"], "license": a["license"],
        "regenerate": a["regenerate"], "toolchain": a.get("toolchain", {}),
        "licenses": [Path(x).name for x in a["licenses"]], "files": per_file,
    }
    executables = sorted(str(p.relative_to(stage)) for p in files if host_executable(p.read_bytes()))
    if executables:  # only archives with host executables gain the key
        manifest["executables"] = executables
    entries.append((f"{prefix}/MANIFEST.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()))
    return f"{prefix}.tar.gz", deterministic_tar(entries)


MANAGED = ("version", "url", "sha256", "dest", "unpack", "strip_components")


def toml_scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    return json.dumps(str(v))


def update_lock(lock: Path, records: list[dict]) -> None:
    """Create or update [[artifact]] entries; keys this tool does not manage
    (kind, env, env_subdir, ...) of an existing entry are kept as they are."""
    text = lock.read_text(encoding="utf-8") if lock.exists() else ""
    blocks = re.split(r"(?m)^(?=\[\[artifact\]\]\s*$)", text)
    head, inputs = (blocks[0], blocks[1:]) if blocks and not blocks[0].startswith("[[artifact]]") else ("", blocks)
    by_name: dict = {}
    for b in inputs:
        m = re.search(r'(?m)^name\s*=\s*"([^"]+)"', b)
        by_name[m.group(1) if m else id(b)] = b
    for r in records:
        old = {}
        if r["name"] in by_name:
            old = tomllib.loads(by_name[r["name"]]).get("artifact", [{}])[0]
        entry = {"name": r["name"], "kind": old.get("kind", r.get("kind", "kernel"))}
        entry.update({"version": r["version"], "url": r["url"], "sha256": r["sha256"], "dest": r["dest"],
                      "unpack": "tar", "strip_components": 1})
        for k, v in old.items():
            if k not in entry and k not in MANAGED:
                entry[k] = v
        lines = ["[[artifact]]", f"# license: {r['license']}; InferGround release asset, see MANIFEST.json inside"]
        lines += [f"{k} = {toml_scalar(v)}" for k, v in entry.items()]
        by_name[r["name"]] = "\n".join(lines) + "\n\n"
    lock.write_text(head + "".join(v if v.endswith("\n\n") else v + "\n" for v in by_name.values()), encoding="utf-8")


def cmd_pack(args: argparse.Namespace) -> int:
    if args.model not in SCOPES:
        sys.exit(f"--model must be one of {', '.join(SCOPES)}")
    if args.tag != ASSET_TAG:
        sys.exit(f"--tag must be the fixed asset release tag {ASSET_TAG!r}")
    assets = load_spec(Path(args.spec))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for a in assets:
        fname, blob = pack_one(a, Path(args.stage), Path(args.repo), args.model)
        with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
            refused = sorted(m.name for m in tf.getmembers() if m.isfile() and built_on_user_machine(m.name))
        if refused:
            sys.exit(f"asset {fname}: {', '.join(refused)} is built on the user's machine and never "
                     f"published; remove it from the asset spec")
        (out / fname).write_bytes(blob)
        if not args.allow_host_paths:
            # Release gate A1b: an asset must not carry build-host paths
            # (debug line tables, assert strings, __FILE__).
            r = subprocess.run([sys.executable, str(Path(__file__).with_name("scan-artifacts.py")),
                                str(out / fname)], capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout)
                sys.exit(f"asset {fname}: host paths found (see above); rebuild without -lineinfo or with "
                         f"remapped paths, or pass --allow-host-paths for a non-release dry run")
        sha = sha256_bytes(blob)
        url = f"{REPO_URL}/releases/download/{args.tag}/{fname}"
        records.append({"name": a["name"], "url": url, "sha256": sha, "license": a["license"],
                        "dest": a["dest"], "version": a["version"], "kind": a.get("kind", "kernel")})
        print(f"ASSET {fname} sha256={sha} bytes={len(blob)}")
    (out / "SHA256SUMS").write_text("".join(f"{r['sha256']}  {r['url'].rsplit('/', 1)[1]}\n" for r in records))
    if args.lock:
        update_lock(Path(args.lock), records)
        print(f"  lock updated: {args.lock}")
    return 0


def check_lock(path: Path) -> list[str]:
    """Problems of the release-asset entries of one kernels.toml."""
    with open(path, "rb") as fh:
        arts = tomllib.load(fh).get("artifact", [])
    bad = []
    for a in arts:
        url = a.get("url", "")
        if "/releases/download/" not in url or "InferGround/inferground" not in url:
            continue  # not one of our release assets
        n = a.get("name", "?")
        m = ASSET_URL_RE.match(url)
        if not m:
            bad.append(f"{path}: {n}: URL does not follow v<x.y.z>/<scope>-<name>-<pin>.tar.gz: {url}")
            continue
        if a.get("unpack") != "tar" or a.get("strip_components") != 1:
            bad.append(f"{path}: {n}: release assets need unpack = \"tar\" and strip_components = 1")
        if a.get("version") and not url.endswith(f"-{a['version']}.tar.gz"):
            bad.append(f"{path}: {n}: version {a['version']!r} is not the pin in the file name")
    return bad


def cmd_check(args: argparse.Namespace) -> int:
    bad = []
    for f in args.files:
        bad += check_lock(Path(f))
    for b in bad:
        print(f"  ASSET_NAME {b}")
    print("RELEASE_ASSETS_OK" if not bad else "RELEASE_ASSETS_FAIL")
    return 1 if bad else 0


# Libraries the build compiles on the user's machine from the user's FlashInfer download
# (decided 11-28): the trtllm-gen FMHA host module of GLM-5.3, Hy4, Hy4-Flash and GLM-5.3-Flash, and the
# vision libraries of Hy4 and Hy4-Flash. No release asset may carry them; `pack` refuses them and
# upload-plan blocks an archive that holds one.
BUILT_ON_USER_MACHINE = ("libfmha.so", "libhy4_vit.so", "libhy4f_vit.so")


def built_on_user_machine(member: str) -> bool:
    """A member that only the user's build may produce: the library (name or name.N...) or
    the record next to it (name.json, or stem.json such as libfmha.json)."""
    name = member.rsplit("/", 1)[-1]
    return any(name == n or name.startswith(n + ".") or name == n[:-len(".so")] + ".json"
               for n in BUILT_ON_USER_MACHINE)


def pre_upload_problems(out: Path, tag: str, locks: list[Path]) -> list[str]:
    """Why the archives in OUT must not be uploaded under TAG (empty: fine)."""
    bad = []
    archives = {p.name: p for p in sorted(out.glob("*.tar.gz"))}
    sums = {}
    sums_file = out / "SHA256SUMS"
    if sums_file.exists():
        for line in sums_file.read_text().splitlines():
            if line.strip():
                h, name = line.split(None, 1)
                sums[name.strip()] = h
    else:
        bad.append("SHA256SUMS missing")
    prefix = f"{REPO_URL}/releases/download/{tag}/"
    expected = {}
    for lock in locks:
        with open(lock, "rb") as fh:
            for a in tomllib.load(fh).get("artifact", []):
                url = a.get("url", "")
                if url.startswith(prefix):
                    expected[url[len(prefix):]] = (a.get("sha256"), str(lock))
    for name, p in archives.items():
        got = sha256_bytes(p.read_bytes())
        if sums.get(name) != got:
            bad.append(f"{name}: sha256 {got} does not match SHA256SUMS ({sums.get(name)})")
        if name not in expected:
            bad.append(f"{name}: no lock entry points at {prefix}{name}")
        elif expected[name][0] != got:
            bad.append(f"{name}: sha256 {got} differs from {expected[name][1]} ({expected[name][0]})")
        try:
            with tarfile.open(p) as tf:
                members = {m.name.split("/", 1)[1] if "/" in m.name else m.name: tf.extractfile(m).read()
                           for m in tf.getmembers() if m.isfile()}
        except (tarfile.TarError, OSError, EOFError):
            members = None
            bad.append(f"{name}: not a readable tar.gz archive")
        if members is not None:
            bad.extend(f"{name}: {k} is built on the user's machine and never published"
                       for k in sorted(members) if built_on_user_machine(k))
            texts = {k.split("/", 1)[1] for k in members if k.startswith("LICENSES/")}
            bad.extend(f"{name}: {x}" for x in missing_linked_texts(members, texts))
        r = subprocess.run([sys.executable, str(Path(__file__).with_name("scan-artifacts.py")), str(p)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{name}: artifact scan failed (host paths)")
    for name, (_, lock) in expected.items():
        if name not in archives:
            bad.append(f"{lock} points at {prefix}{name}, which is not in {out}")
    return bad


def cmd_upload_plan(args: argparse.Namespace) -> int:
    out = Path(args.out)
    bad = pre_upload_problems(out, args.tag, [Path(x) for x in args.lock])
    for b in bad:
        print(f"  UPLOAD_BLOCKED {b}")
    if bad:
        print("UPLOAD_PLAN_FAIL")
        return 1
    # SHA256SUMS stays local: the `assets` release only gains files, and the
    # sha256 pins in kernels.toml are what the build checks.
    files = sorted(str(p) for p in out.glob("*.tar.gz"))
    print(f"# Manual step, run by hand once the upload is cleared: {len(files)} file(s) to the release {args.tag!r}")
    print(f"# (upload only the names the release does not have yet; never replace one)")
    print(f"gh release upload {args.tag} --repo InferGround/inferground " + " ".join(files))
    print("UPLOAD_PLAN_OK")
    return 0


def fake_elf(needed: list[str]) -> bytes:
    """A minimal ELF64 image with a .dynstr and a .dynamic section (self-test only)."""
    import struct
    strtab = b"\0" + b"".join(n.encode() + b"\0" for n in needed)
    offs, o = [], 1
    for n in needed:
        offs.append(o)
        o += len(n) + 1
    dyn = b"".join(struct.pack("<qQ", 1, x) for x in offs) + struct.pack("<qQ", 0, 0)
    str_off = 64
    dyn_off = str_off + len(strtab)
    sh_off = dyn_off + len(dyn)
    head = bytearray(b"\x7fELF\x02\x01\x01" + b"\0" * 57)
    struct.pack_into("<Q", head, 0x28, sh_off)
    struct.pack_into("<HH", head, 0x3A, 64, 3)
    sh = (struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          + struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
          + struct.pack("<IIQQQQIIQQ", 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16))
    return bytes(head) + strtab + dyn + sh


def cmd_self_test(_args: argparse.Namespace) -> int:
    ok = True

    def check(label: str, cond: bool) -> None:
        nonlocal ok
        print(f"  SELFTEST {'ok  ' if cond else 'FAIL'} {label}")
        ok &= cond

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        repo, stage = td / "repo", td / "stage"
        (repo / "LICENSES").mkdir(parents=True)
        (repo / "LICENSES" / "up.LICENSE").write_text("MIT License\n")
        (repo / "regen.sh").write_text("#!/bin/sh\n")
        (stage / "k").mkdir(parents=True)
        (stage / "k" / "a.cubin").write_bytes(b"\x00a")
        (stage / "k" / "b.cubin").write_bytes(b"\x00b")
        spec = td / "spec.toml"
        spec.write_text('[[asset]]\nname = "kern"\nversion = "abc1234"\nlicense = "MIT"\nfiles = ["k/*.cubin"]\n'
                        'licenses = ["LICENSES/up.LICENSE"]\nregenerate = "regen.sh"\ndest = "kern"\n'
                        'toolchain = { triton = "3.8.0" }\n')
        lock = td / "kernels.toml"
        lock.write_text('# kernels\n\n[[artifact]]\nname = "other"\nkind = "runtime"\nversion = "1"\n'
                        'url = "https://x/y.whl"\nsha256 = "' + "1" * 64 + '"\ndest = "o"\nunpack = "wheel"\n\n')
        ns = argparse.Namespace(spec=str(spec), stage=str(stage), out=str(td / "o1"), tag="assets",
                                repo=str(repo), lock=str(lock), model="glm53", allow_host_paths=False)
        cmd_pack(ns)
        a1 = (td / "o1" / "glm53-kern-abc1234.tar.gz").read_bytes()
        ns.out = str(td / "o2")
        ns.lock = None
        cmd_pack(ns)
        a2 = (td / "o2" / "glm53-kern-abc1234.tar.gz").read_bytes()
        check("archive is reproducible", a1 == a2)
        with tarfile.open(fileobj=io.BytesIO(a1)) as tf:
            names = tf.getnames()
            man = json.loads(tf.extractfile("glm53-kern-abc1234/MANIFEST.json").read())
        check("files, license and manifest packed",
              {"glm53-kern-abc1234/k/a.cubin", "glm53-kern-abc1234/LICENSES/up.LICENSE",
               "glm53-kern-abc1234/MANIFEST.json"} <= set(names))
        check("single top-level directory", {n.split("/")[0] for n in names} == {"glm53-kern-abc1234"})
        check("manifest records pins and hashes", man["version"] == "abc1234" and len(man["files"]) == 2)
        with open(lock, "rb") as fh:
            entries = {e["name"]: e for e in tomllib.load(fh)["artifact"]}
        check("lock keeps other entries", "other" in entries)
        check("lock entry points at the release",
              entries["kern"]["url"] == f"{REPO_URL}/releases/download/assets/glm53-kern-abc1234.tar.gz"
              and entries["kern"]["sha256"] == sha256_bytes(a1) and entries["kern"]["dest"] == "kern"
              and entries["kern"]["kind"] == "kernel" and entries["kern"]["strip_components"] == 1)
        fetcher = REPO_ROOT / "scripts" / "build" / "fetch-artifacts.py"
        if fetcher.is_file():
            # Cross-check against the schema of the fetcher build.sh uses.
            import importlib.util
            spec_ = importlib.util.spec_from_file_location("fetch_artifacts", fetcher)
            mod = importlib.util.module_from_spec(spec_)
            spec_.loader.exec_module(mod)
            try:
                mod.load_manifest(lock)
                check("lock accepted by scripts/build/fetch-artifacts.py", True)
            except SystemExit as e:
                check(f"lock accepted by scripts/build/fetch-artifacts.py ({e})", False)
        check("written lock passes the naming check", check_lock(lock) == [])
        o1 = td / "o1"
        check("pre-upload check passes for a fresh pack",
              pre_upload_problems(o1, "assets", [lock]) == [])
        # Replacing an asset's contents before the first upload is allowed, but
        # the lock must carry the new sha256: a stale lock blocks the upload.
        (o1 / "glm53-kern-abc1234.tar.gz").write_bytes(b"replaced")
        probs = pre_upload_problems(o1, "assets", [lock])
        check("stale lock sha blocks the upload",
              any("differs from" in x for x in probs) and any("SHA256SUMS" in x for x in probs))
        # A library the build compiles on the user's machine: pack refuses it, upload-plan blocks it.
        check("built on the user's machine: libfmha.so, libhy4_vit.so, libhy4f_vit.so (.so.N, their .json record), nothing else",
              built_on_user_machine("glm53-sdk-x/libfmha.so") and built_on_user_machine("vit/libhy4_vit.so")
              and built_on_user_machine("hy4f/vit/libhy4f_vit.so") and built_on_user_machine("vit/libhy4f_vit.so.json")
              and built_on_user_machine("glm53f/sdk/libfmha.so") and built_on_user_machine("glm53f/sdk/libfmha.so.json")
              and built_on_user_machine("libfmha.so.1") and built_on_user_machine("vit/libhy4_vit.so.json")
              and built_on_user_machine("sdk/libfmha.json") and not built_on_user_machine("libframe.so")
              and not built_on_user_machine("manifest.json")
              and not built_on_user_machine("libfmha_notes.txt"))
        (stage / "k" / "libfmha.so").write_bytes(fake_elf([]))
        spec_b = td / "spec-b.toml"
        spec_b.write_text(spec.read_text().replace('files = ["k/*.cubin"]', 'files = ["k/*"]'))
        try:
            cmd_pack(argparse.Namespace(spec=str(spec_b), stage=str(stage), out=str(td / "ob"), tag="assets",
                                        repo=str(repo), lock=None, model="glm53", allow_host_paths=True))
            check("pack refuses libfmha.so", False)
        except SystemExit as e:
            check("pack refuses libfmha.so", "built on the user's machine" in str(e))
        (stage / "k" / "libfmha.so").unlink()
        ob = td / "ob2"
        ob.mkdir()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for n, data in (("glm53-kern-abc1234/libfmha.so", fake_elf([])),):
                ti = tarfile.TarInfo(n)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        (ob / "glm53-kern-abc1234.tar.gz").write_bytes(buf.getvalue())
        check("upload-plan blocks an archive holding libfmha.so",
              any("built on the user's machine" in x for x in pre_upload_problems(ob, "assets", [lock])))
        # A hand-edited kind/env must survive a re-pack.
        lt = lock.read_text().replace('kind = "kernel"', 'kind = "source"\nenv = "IG_X_DIR"\nenv_subdir = "include"', 1)
        lock.write_text(lt)
        ns.out = str(td / "o3")
        ns.lock = str(lock)
        cmd_pack(ns)
        with open(lock, "rb") as fh:
            k2 = {e["name"]: e for e in tomllib.load(fh)["artifact"]}["kern"]
        check("re-pack keeps kind, env and env_subdir",
              k2["kind"] == "source" and k2["env"] == "IG_X_DIR" and k2["env_subdir"] == "include"
              and k2["sha256"] == sha256_bytes(a1))
        odd = td / "odd.toml"
        odd.write_text('[[artifact]]\nname = "c"\nkind = "kernel"\nversion = "r11"\nurl = "'
                       f'{REPO_URL}/releases/download/kernels-dsv41f-r11/dsv41f-cubins-r11.tar"\n'
                       'sha256 = "' + "2" * 64 + '"\ndest = "c"\nunpack = "tar"\n')
        check("non-conforming release URL rejected", len(check_lock(odd)) == 1)
        bad = td / "bad.toml"
        bad.write_text('[[asset]]\nname = "x"\nversion = "1"\nlicense = "MIT"\nfiles = ["k/*"]\nlicenses = []\n'
                       'regenerate = "regen.sh"\ndest = "x"\n')
        try:
            load_spec(bad)
            check("asset without license texts rejected", False)
        except SystemExit:
            check("asset without license texts rejected", True)
        (repo / "other").mkdir()
        (repo / "other" / "up.LICENSE").write_text("BSD\n")
        dup = dict(load_spec(spec)[0], licenses=["LICENSES/up.LICENSE", "other/up.LICENSE"])
        try:
            pack_one(dup, stage, repo, "glm53")
            check("license texts with one basename rejected", False)
        except SystemExit as e:
            check("license texts with one basename rejected", "share the name" in str(e))
        # A library that links libtorch and libtvm_ffi needs their texts.
        so = fake_elf(["libc10.so", "libtvm_ffi.so", "libc.so.6"])
        check("DT_NEEDED read", elf_needed(so) == ["libc10.so", "libtvm_ffi.so", "libc.so.6"])
        (stage / "k" / "libk.so").write_bytes(so)
        try:
            pack_one(dict(load_spec(spec)[0], files=["k/*"]), stage, repo, "glm53")
            check("linked code without its license texts rejected", False)
        except SystemExit as e:
            check("linked code without its license texts rejected",
                  "pytorch.LICENSE" in str(e) and "tvm-ffi.NOTICE" in str(e))
        check("covered when the texts are there",
              not missing_linked_texts({"k/libk.so": so}, {"pytorch.LICENSE", "tvm-ffi.LICENSE", "tvm-ffi.NOTICE"}))
        check("TVM runtime needs the TVM texts",
              len(missing_linked_texts({"lib/libtvm_runtime.so": fake_elf([])}, set())) == 1)
        (stage / "k" / "libk.so").unlink()
        # Executable bit: a script member packs 0755 and is listed; cubins and the
        # rest stay 0644 and the archive without a script is unchanged (a1).
        check("cubin-like ELF is not a host executable", not host_executable(b"\x7fELF\x02" + b"\0" * 11 + b"\x02\x00\xbe\x00" + b"\0" * 44))
        check("shared library is not a host executable", not host_executable(fake_elf([])))
        def host_elf(e_type: int, interp: bool) -> bytes:
            img = bytearray(b"\x7fELF\x02\x01\x01" + b"\0" * 57 + b"\0" * 56)
            struct.pack_into("<HH", img, 16, e_type, 62)  # x86-64
            struct.pack_into("<Q", img, 32, 64)  # e_phoff
            struct.pack_into("<HH", img, 54, 56, 1)  # e_phentsize, e_phnum
            struct.pack_into("<I", img, 64, 3 if interp else 1)  # PT_INTERP or PT_LOAD
            return bytes(img)
        check("x86-64 ET_EXEC is a host executable", host_executable(host_elf(2, False)))
        check("x86-64 PIE (PT_INTERP) is a host executable", host_executable(host_elf(3, True)))
        check("x86-64 ET_DYN without PT_INTERP is not", not host_executable(host_elf(3, False)))
        check("big-endian ELF is not read as a host executable", not host_executable(b"\x7fELF\x02\x02" + b"\0" * 10 + b"\x00\x02\x00\x3e" + b"\0" * 44))
        (stage / "k" / "run.cubin").write_bytes(b"#!/bin/sh\nexit 77\n")
        ns.out, ns.lock = str(td / "o4"), None
        cmd_pack(ns)
        a4 = (td / "o4" / "glm53-kern-abc1234.tar.gz").read_bytes()
        with tarfile.open(fileobj=io.BytesIO(a4)) as tf:
            modes = {m.name.split("/", 1)[1]: m.mode for m in tf.getmembers()}
            listed = json.loads(tf.extractfile("glm53-kern-abc1234/MANIFEST.json").read()).get("executables")
        check("script packs 0755, cubins 0644", modes.get("k/run.cubin") == 0o755 and modes.get("k/a.cubin") == 0o644)
        check("MANIFEST lists the executable", listed == ["k/run.cubin"])
        (stage / "k" / "run.cubin").unlink()
        ns.out = str(td / "o5")
        cmd_pack(ns)
        check("archive without an executable unchanged", (td / "o5" / "glm53-kern-abc1234.tar.gz").read_bytes() == a1)
    # A model directory declares its scope; an invalid or a duplicated key is refused.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def scope_file(model: str) -> Path:
            return root / SCOPE_GLOB.replace("*", model)

        def declare(model: str, key: str) -> None:
            f = scope_file(model)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(key + "\n", encoding="utf-8")

        check("no declared scope in a tree without SCOPE files", declared_scopes(root) == ())
        declare("xm", "xm")
        check("a model directory's declared scope", declared_scopes(root) == ("xm",))
        for bad in ("glm53", "Xm2", "xm"):
            other = "ym" if bad == "xm" else "zm"
            declare(other, bad)
            try:
                declared_scopes(root)
                check(f"declared scope {bad!r} (a public key, invalid or repeated) refused", False)
            except SystemExit:
                check(f"declared scope {bad!r} (a public key, invalid or repeated) refused", True)
            scope_file(other).unlink()
    # Every scope a model directory of this tree declares can be packed, and the upload plan,
    # given the locks the release pipeline globs (models/*/b200x8/*/kernels.toml), takes its archives:
    # a newly released line's assets cannot be left out of the plan silently.
    for key in declared_scopes(REPO_ROOT):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            repo, stage = td / "repo", td / "stage"
            (repo / "LICENSES").mkdir(parents=True)
            (repo / "LICENSES" / "up.LICENSE").write_text("MIT License\n")
            (repo / "regen.sh").write_text("#!/bin/sh\n")
            (stage / "k").mkdir(parents=True)
            (stage / "k" / "a.cubin").write_bytes(b"\x00a")
            spec = td / "spec.toml"
            spec.write_text('[[asset]]\nname = "kern"\nversion = "abc1234"\nlicense = "MIT"\nfiles = ["k/*.cubin"]\n'
                            'licenses = ["LICENSES/up.LICENSE"]\nregenerate = "regen.sh"\ndest = "kern"\n')
            out = td / "out"
            cmd_pack(argparse.Namespace(spec=str(spec), stage=str(stage), out=str(out), tag="assets",
                                        repo=str(repo), lock=None, model=key, allow_host_paths=False))
            name = f"{key}-kern-abc1234.tar.gz"
            archive = out / name
            check(f"declared scope {key!r}: an asset packs under its key", archive.exists())
            url = f"{REPO_URL}/releases/download/assets/{name}"
            check(f"declared scope {key!r}: the asset URL follows the naming rule", bool(ASSET_URL_RE.match(url)))
            serve = td / "tree" / SCOPE_GLOB.replace("*", key)
            lock = serve.parent.parent / "kernels.toml"
            lock.parent.mkdir(parents=True)
            lock.write_text('[[artifact]]\nname = "kern"\nkind = "kernel"\nversion = "abc1234"\n'
                            f'url = "{url}"\nsha256 = "{sha256_bytes(archive.read_bytes()) if archive.exists() else ""}"\n'
                            'dest = "kern"\nunpack = "tar.gz"\n')
            locks = sorted((td / "tree").glob("models/*/b200x8/*/kernels.toml"))
            check(f"declared scope {key!r}: the pipeline's lock glob finds the model's kernels.toml", locks == [lock])
            check(f"declared scope {key!r}: the upload plan takes the asset",
                  archive.exists() and pre_upload_problems(out, "assets", locks) == [])
            check(f"declared scope {key!r}: without the model's lock the asset is blocked",
                  bool(pre_upload_problems(out, "assets", [])))
    print("SELFTEST: OK" if ok else "SELFTEST: FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("spec")
    p.add_argument("--stage", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default=ASSET_TAG)
    p.add_argument("--model", required=True, help="model key in the archive name, e.g. glm53")
    p.add_argument("--allow-host-paths", action="store_true",
                   help="skip the artifact scan (dry runs only; never for a release)")
    p.add_argument("--lock", default=None)
    p.add_argument("--repo", default=str(REPO_ROOT))
    p.set_defaults(func=cmd_pack)
    p = sub.add_parser("upload-plan")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default=ASSET_TAG)
    p.add_argument("--lock", nargs="+", required=True, help="kernels.toml files that reference the assets")
    p.set_defaults(func=cmd_upload_plan)
    p = sub.add_parser("check")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("self-test")
    p.set_defaults(func=cmd_self_test)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
