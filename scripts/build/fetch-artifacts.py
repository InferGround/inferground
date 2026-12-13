#!/usr/bin/env python3
"""Fetch, verify and unpack the pinned build artifacts of one model.

Input is the model's `kernels.toml` (owned by the model serve crate):

    [[artifact]]
    name = "torch"                 # unique name
    kind = "runtime"               # "runtime" -> inferground-kernels/runtime/<dest>
                                   # "kernel"  -> inferground-kernels/<dest>
    version = "2.14.1+cu130"       # recorded in runtime/MANIFEST.json
    url = "https://.../torch-2.14.1-cp312-linux_x86_64.whl"
    sha256 = "<64 hex>"
    dest = "torch"                 # relative path, no "..", no leading "/"
    unpack = "wheel"               # "wheel" | "zip" | "tar" | "none"
    strip_components = 0           # optional: drop N leading path components
                                   # (1 for release archives with a top dir)

    `url = "repo:<path>"` takes a directory of this repository (relative
    to its root, e.g. a vendored upstream tree) instead of a download; it
    needs `unpack = "none"` and is copied byte for byte, file modes and
    symlinks kept, `__pycache__` directories left out. Its `sha256` is the
    tree digest of that directory (print it with --tree-digest DIR): the
    build fails when the checkout's tree differs from the pinned one.

    kind = "source" entries are build inputs (e.g. upstream headers pinned
    to a commit), unpacked into <out>/inferground-sources/<dest> and never
    shipped. Any entry may carry `env = "VAR"` (and optional
    `env_subdir = "include"`): its installed path (<dest>/<env_subdir> under
    inferground-kernels/runtime, inferground-kernels or inferground-sources by
    kind) is written to <out>/inferground-sources/build.env as VAR=<path>;
    build.sh exports these before `cargo build`, so a model crate's build.rs
    finds them.

Build-time switches of the official binary (optional table). A switch is
preferably a cargo feature of the crate that reads it, turned on by the
model's serve crate; `env` is for a switch that cannot be made one:

    [build]
    env = { IG_FOO = "1" }         # fixed values exported before cargo
    repo_env = { IG_SRC = "models/x/vendor" }  # a directory of this repository
                                   # (relative to its root), exported as an
                                   # absolute path
    off = ["IG_BAR"]               # unset before cargo (the official build
                                   # leaves them unset)
    features = []                  # extra cargo features (only where a model
                                   # feature cannot imply them)
    [build.hw.b200x8]
    env = { IG_CUDA_ARCH = "100a" }  # values for one --hw only

The values of every manifest (--manifest and --extra-manifest) are merged:
the same variable with two values, a variable both set and listed in `off`,
or set both by [build] and by an artifact `env`, is an error. The merged
result goes to <out>/inferground-sources/: build.env (VAR=path lines: artifact
`env` and repo_env), build.switches (VAR=value lines: [build] env and the
--hw values), build.off and build.features (one name per line).
--build-env-only writes these files without fetching anything (the paths of
an install made earlier, e.g. `build.sh --no-fetch`).

Output layout (next to the inferground binary):

    <out>/inferground-kernels/
      STAMP                        # kernel stamp = sha256(kernels.toml)[:16]
      <kernel dests>/
      runtime/
        MANIFEST.json              # {"components": [{name, version, sha256, path}]}
        <runtime dests>/

Every download is checked against its sha256 before use. Files are cached
in --cache (default ~/.cache/inferground/downloads/<sha256>/<basename>), and
looked up in --mirror DIR (by basename, then by sha256) before the network,
which is how hosts without internet access build. Each destination is
unpacked into a temporary directory and renamed into place, so an
interrupted run never leaves a half-written artifact; rerunning skips every
artifact whose recorded sha256 already matches.

Other crates the build links (for example a model's device sampling crate)
carry their own kernels.toml; pass them with --extra-manifest. Entries are merged by name:
an identical entry listed twice is installed once, a conflicting one (same
name or same destination, different content) is an error. The kernel stamp
is computed from the model's --manifest only (the value the binary embeds).

Standard library only (Python >= 3.11 for tomllib).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import tomllib
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

KINDS = {"runtime", "kernel", "source"}
BUILD_KEYS = {"env", "repo_env", "off", "features", "hw"}
REQUIRED = ("name", "kind", "version", "url", "sha256", "dest", "unpack")
OPTIONAL = {"strip_components": int, "env": str, "env_subdir": str}
UNPACK = {"wheel", "zip", "tar", "none"}
STATE_FILE = ".inferground-artifact.json"
REPO_SCHEME = "repo:"
REPO_ROOT = Path(__file__).resolve().parents[2]
TREE_SKIP = {"__pycache__"}
# Recorded in the state file of zip / wheel installs; an install made by an
# older fetcher (no executable bits) is unpacked again from the cache.
ZIP_LAYOUT = 2


def die(msg: str) -> None:
    print(f"fetch-artifacts: error: {msg}", file=sys.stderr)
    sys.exit(1)


def log(msg: str) -> None:
    print(f"fetch-artifacts: {msg}", file=sys.stderr)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_files(root: Path) -> list[tuple[str, Path]]:
    """(relative POSIX path, path) of every file and symlink under root,
    sorted by the UTF-8 bytes of the relative path; directories named in
    TREE_SKIP are left out (empty directories carry no entry)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in TREE_SKIP]
        base = Path(dirpath)
        for name in filenames + [d for d in dirnames if (base / d).is_symlink()]:
            p = base / name
            out.append((p.relative_to(root).as_posix(), p))
    return sorted(out, key=lambda e: e[0].encode())


def tree_digest(root: Path) -> str:
    """sha256 over one line per entry of tree_files(root):
    `f <path> <x|-> <sha256 of the content>` for a regular file (x: owner
    executable), `l <path> <link target>` for a symlink; fields separated by
    NUL, lines ended by LF."""
    h = hashlib.sha256()
    for rel, p in tree_files(root):
        if p.is_symlink():
            h.update(b"l\0" + rel.encode() + b"\0" + os.readlink(p).encode() + b"\n")
        elif p.is_file():
            x = b"x" if os.stat(p).st_mode & 0o100 else b"-"
            h.update(b"f\0" + rel.encode() + b"\0" + x + b"\0" + sha256_file(p).encode() + b"\n")
        else:
            die(f"{root}: {rel} is neither a regular file nor a symlink")
    return h.hexdigest()


def repo_source(a: dict, repo_root: Path) -> Path:
    """The repository directory a `repo:` entry copies, checked against its tree digest."""
    rel = safe_rel(a["url"][len(REPO_SCHEME):], a["name"])
    src = repo_root / rel
    if not src.is_dir() or src.is_symlink():
        die(f"{a['name']}: {a['url']} is not a directory of this repository ({src})")
    for r, p in tree_files(src):
        if p.is_symlink():
            target = PurePosixPath(r).parent / os.readlink(p)
            if PurePosixPath(os.readlink(p)).is_absolute() or ".." in PurePosixPath(os.path.normpath(target)).parts:
                die(f"{a['name']}: link {r!r} -> {os.readlink(p)!r} escapes {a['url']}")
    got = tree_digest(src)
    if got != a["sha256"]:
        die(f"{a['name']}: {a['url']} has tree digest {got}, manifest says {a['sha256']} "
            f"(the checkout differs from the pinned tree; --tree-digest {src} prints it)")
    return src


def kernel_stamp(manifest_bytes: bytes) -> str:
    """Must match inferground_backend::prepare::kernel_stamp."""
    return hashlib.sha256(manifest_bytes).hexdigest()[:16]


def safe_rel(dest: str, what: str) -> PurePosixPath:
    p = PurePosixPath(dest)
    if not dest or p.is_absolute() or ".." in p.parts:
        die(f"{what}: dest {dest!r} must be a relative path without '..'")
    return p


def is_var(name: object) -> bool:
    return (isinstance(name, str) and bool(name) and (name[0].isalpha() or name[0] == "_")
            and all(c.isascii() and (c.isalnum() or c == "_") for c in name))


def check_env_table(env: object, what: str) -> None:
    if not isinstance(env, dict):
        die(f"{what}: env must be a table of VAR = \"value\"")
    for k, v in env.items():
        if not is_var(k):
            die(f"{what}: {k!r} is not a variable name")
        if not isinstance(v, str) or "\n" in v or "\0" in v:
            die(f"{what}: {k} must be a one-line string")


def check_build(b: object, path: Path) -> None:
    what = f"{path}: [build]"
    if not isinstance(b, dict):
        die(f"{what} must be a table")
    extra = set(b) - BUILD_KEYS
    if extra:
        die(f"{what}: unknown keys {sorted(extra)}")
    check_env_table(b.get("env", {}), what)
    check_env_table(b.get("repo_env", {}), what)
    for k, v in b.get("repo_env", {}).items():
        safe_rel(v, f"{what}: repo_env {k}")
    for key in ("off", "features"):
        v = b.get(key, [])
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) or len(set(v)) != len(v):
            die(f"{what}: {key} must be a list of distinct non-empty strings")
    if not all(is_var(x) for x in b.get("off", [])):
        die(f"{what}: off must list variable names")
    if not all(x.replace("-", "").replace("_", "").replace("/", "").isalnum() for x in b.get("features", [])):
        die(f"{what}: features must be cargo feature names (`feat` or `crate/feat`)")
    hw = b.get("hw", {})
    if not isinstance(hw, dict):
        die(f"{what}: hw must be a table of [build.hw.<hw>] tables")
    for h, t in hw.items():
        if not isinstance(t, dict) or set(t) - {"env"}:
            die(f"{what}: [build.hw.{h}] takes only env")
        check_env_table(t.get("env", {}), f"{path}: [build.hw.{h}]")


def build_section(path: Path) -> dict:
    return tomllib.loads(path.read_text("utf-8")).get("build", {})


def merge_build(sections: list[tuple[Path, dict]], hw: str | None, arts: list[dict],
                repo_root: Path) -> tuple[dict, dict, list[str], list[str]]:
    """Merged (switches, repo paths, off, features) of the manifests' [build] tables for this --hw."""
    env: dict[str, tuple[str, Path]] = {}
    repo_keys: set[str] = set()
    off: dict[str, Path] = {}
    features: list[str] = []
    for path, b in sections:
        tables = [b.get("env", {})]
        repo = {}
        for k, v in b.get("repo_env", {}).items():
            d = (repo_root / v).resolve()
            if not d.is_dir():
                die(f"{path}: repo_env {k}: {d} is not a directory of this repository")
            repo[k] = str(d)
            repo_keys.add(k)
        tables.append(repo)
        if hw is not None:
            tables.append(b.get("hw", {}).get(hw, {}).get("env", {}))
        for t in tables:
            for k, v in t.items():
                if k in env and env[k][0] != v:
                    die(f"{path}: build env {k}={v!r} conflicts with {k}={env[k][0]!r} of {env[k][1]}")
                env[k] = (v, path)
        for k in b.get("off", []):
            off[k] = path
        features += [f for f in b.get("features", []) if f not in features]
    for k, path in off.items():
        if k in env:
            die(f"{path}: {k} is listed in [build] off and set by [build] env of {env[k][1]}")
    for a in arts:
        if "env" in a and (a["env"] in env or a["env"] in off):
            die(f"artifact {a['name']!r}: env {a['env']} is also set or unset by a [build] table")
    switches = {k: v for k, (v, _) in env.items() if k not in repo_keys}
    paths = {k: v for k, (v, _) in env.items() if k in repo_keys}
    return switches, paths, sorted(off), features


def env_path(a: dict, root: Path) -> Path:
    base = {"runtime": root / "runtime", "kernel": root, "source": root.parent / "inferground-sources"}[a["kind"]]
    return (base / a["dest"] / a.get("env_subdir", "")).resolve()


def write_build_env(arts: list[dict], sections: list[tuple[Path, dict]], hw: str | None, root: Path,
                    allow_missing: bool, repo_root: Path) -> None:
    switches, paths, off, features = merge_build(sections, hw, arts, repo_root)
    lines = [f"{k}={v}" for k, v in paths.items()]
    seen: dict[str, str] = {}
    for a in arts:
        if "env" not in a:
            continue
        if a["env"] in seen:
            die(f"artifact {a['name']!r}: env {a['env']} is also set by artifact {seen[a['env']]!r}")
        seen[a["env"]] = a["name"]
        path = env_path(a, root)
        if not path.is_dir():
            if allow_missing:
                log(f"warning: {a['name']}: {path} (env {a['env']}) is not installed; {a['env']} left unset")
                continue
            die(f"{a['name']}: {path} (env {a['env']}) is not a directory (fetch the artifacts first)")
        lines.append(f"{a['env']}={path}")
    sources = root.parent / "inferground-sources"
    sources.mkdir(parents=True, exist_ok=True)
    write_atomic(sources / "build.env", "".join(l + "\n" for l in lines))
    write_atomic(sources / "build.switches", "".join(f"{k}={v}\n" for k, v in switches.items()))
    write_atomic(sources / "build.off", "".join(k + "\n" for k in off))
    write_atomic(sources / "build.features", "".join(f + "\n" for f in features))


def load_manifest(path: Path) -> tuple[bytes, list[dict]]:
    raw = path.read_bytes()
    try:
        doc = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        die(f"{path}: {e}")
    arts = doc.get("artifact", [])
    if not isinstance(arts, list):
        die(f"{path}: [[artifact]] must be an array of tables")
    unknown = set(doc) - {"artifact", "build"}
    if unknown:
        die(f"{path}: unknown top-level keys {sorted(unknown)}")
    check_build(doc.get("build", {}), path)
    names, dests = set(), set()
    for i, a in enumerate(arts):
        what = f"{path}: artifact #{i + 1}"
        for k in REQUIRED:
            if not isinstance(a.get(k), str):
                die(f"{what}: `{k}` (string) is required")
        extra = set(a) - set(REQUIRED) - set(OPTIONAL)
        if extra:
            die(f"{what}: unknown keys {sorted(extra)}")
        for k, t in OPTIONAL.items():
            if k in a and not isinstance(a[k], t):
                die(f"{what}: `{k}` must be a {t.__name__}")
        a.setdefault("strip_components", 0)
        if a["strip_components"] < 0 or (a["strip_components"] and a["unpack"] == "none"):
            die(f"{what}: strip_components must be >= 0 and needs an archive unpack mode")
        if "env_subdir" in a and "env" not in a:
            die(f"{what}: env_subdir needs env")
        if "env" in a and not is_var(a["env"]):
            die(f"{what}: env must be a variable name")
        if "env_subdir" in a:
            safe_rel(a["env_subdir"], what)
        if a["kind"] not in KINDS:
            die(f"{what}: kind must be one of {sorted(KINDS)}")
        if a["unpack"] not in UNPACK:
            die(f"{what}: unpack must be one of {sorted(UNPACK)}")
        if a["url"].startswith(REPO_SCHEME) and (a["unpack"] != "none" or a["strip_components"]):
            die(f"{what}: a {REPO_SCHEME} entry needs unpack = \"none\" and no strip_components")
        sha = a["sha256"].lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            die(f"{what}: sha256 must be 64 hex digits")
        a["sha256"] = sha
        safe_rel(a["dest"], what)
        if a["name"] in names:
            die(f"{what}: duplicate name {a['name']!r}")
        key = (a["kind"], a["dest"])
        if key in dests:
            die(f"{what}: duplicate dest {a['dest']!r}")
        names.add(a["name"])
        dests.add(key)
    return raw, arts


def merge_artifacts(arts: list[dict], more: list[dict], source: Path) -> list[dict]:
    """Append `more`, dropping exact duplicates; conflicts are errors."""
    out = list(arts)
    for a in more:
        same = [b for b in out if b["name"] == a["name"] or (b["kind"], b["dest"]) == (a["kind"], a["dest"])]
        if not same:
            out.append(a)
        elif any(b != a for b in same):
            die(f"{source}: artifact {a['name']!r} conflicts with an entry of the same name or destination")
    return out


def basename(url: str) -> str:
    """Decoded file name of a URL (`torch-2.14.1%2Bcu130-...whl` -> `torch-2.14.1+cu130-...whl`),
    so mirror and cache lookups use the name the file was saved under."""
    name = PurePosixPath(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    return name or "artifact"


def obtain(a: dict, cache: Path, mirror: Path | None, offline: bool) -> Path:
    """Return a local, sha-verified copy of the artifact file."""
    want, name = a["sha256"], basename(a["url"])
    cached = cache / want / name
    if cached.is_file() and sha256_file(cached) == want:
        return cached
    candidates: list[Path] = []
    if mirror is not None:
        candidates += [mirror / name, mirror / want, mirror / want / name]
    parsed = urllib.parse.urlparse(a["url"])
    if parsed.scheme == "file":
        candidates.append(Path(urllib.parse.unquote(parsed.path)))
    cached.parent.mkdir(parents=True, exist_ok=True)
    for c in candidates:
        if c.is_file():
            got = sha256_file(c)
            if got != want:
                die(f"{a['name']}: {c} has sha256 {got}, manifest says {want}")
            tmp = cached.with_name(cached.name + f".part-{os.getpid()}")
            shutil.copyfile(c, tmp)
            os.replace(tmp, cached)
            return cached
    if parsed.scheme == "file":
        die(f"{a['name']}: {a['url']} not found")
    if offline:
        die(f"{a['name']}: {name} not in the mirror or cache and --offline is set")
    log(f"downloading {a['name']} {a['version']} from {a['url']}")
    tmp = cached.with_name(cached.name + f".part-{os.getpid()}")
    h = hashlib.sha256()
    req = urllib.request.Request(a["url"], headers={"User-Agent": "inferground-build"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            for chunk in iter(lambda: r.read(4 << 20), b""):
                h.update(chunk)
                f.write(chunk)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        die(f"{a['name']}: download failed: {e} (use --mirror DIR on hosts without internet)")
    if h.hexdigest() != want:
        tmp.unlink(missing_ok=True)
        die(f"{a['name']}: downloaded sha256 {h.hexdigest()} != manifest {want}")
    os.replace(tmp, cached)
    return cached


def check_members(names: list[str], what: str) -> None:
    for n in names:
        p = PurePosixPath(n)
        if p.is_absolute() or ".." in p.parts:
            die(f"{what}: archive member {n!r} escapes the destination")


def strip_tree(tmp: Path, n: int, what: str) -> Path:
    """Return the directory reached by descending n single-entry levels."""
    cur = tmp
    for _ in range(n):
        entries = [e for e in cur.iterdir()]
        if len(entries) != 1 or not entries[0].is_dir() or entries[0].is_symlink():
            die(f"{what}: strip_components needs exactly one top-level directory per stripped level")
        cur = entries[0]
    return cur


def set_zip_modes(z: zipfile.ZipFile, dst: Path) -> None:
    """Give a member stored with any executable bit (Unix mode in
    external_attr) the executable bits, as pip does (zipfile extracts every
    file without them): mode 0o777 minus the umask, plus 0o111."""
    umask = os.umask(0)
    os.umask(umask)
    for info in z.infolist():
        if info.is_dir() or info.create_system != 3 or not (info.external_attr >> 16) & 0o111:
            continue
        p = dst / info.filename
        if p.is_file() and not p.is_symlink():
            os.chmod(p, (0o777 & ~umask) | 0o111)


def unpack(a: dict, src: Path, dst: Path) -> None:
    if a["strip_components"]:
        raw = dst.with_name(dst.name + ".raw")
        unpack_plain(a, src, raw)
        os.replace(strip_tree(raw, a["strip_components"], a["name"]), dst)
        shutil.rmtree(raw, ignore_errors=True)
    else:
        unpack_plain(a, src, dst)


def unpack_plain(a: dict, src: Path, dst: Path) -> None:
    mode = a["unpack"]
    if mode == "none":
        dst.mkdir(parents=True)
        shutil.copyfile(src, dst / basename(a["url"]))
    elif mode in ("wheel", "zip"):
        with zipfile.ZipFile(src) as z:
            check_members(z.namelist(), a["name"])
            z.extractall(dst)
            set_zip_modes(z, dst)
    else:
        with tarfile.open(src) as t:
            check_members(t.getnames(), a["name"])
            for m in t.getmembers():
                if m.issym() or m.islnk():
                    target = PurePosixPath(m.name).parent / m.linkname
                    if PurePosixPath(m.linkname).is_absolute() or ".." in PurePosixPath(os.path.normpath(target)).parts:
                        die(f"{a['name']}: link {m.name!r} -> {m.linkname!r} escapes the destination")
            t.extractall(dst, filter="data")


def install(a: dict, root: Path, cache: Path, mirror: Path | None, offline: bool, repo_root: Path) -> bool:
    base = {"runtime": root / "runtime", "kernel": root, "source": root.parent / "inferground-sources"}[a["kind"]]
    dst = base / a["dest"]
    # Checked on every run: a skipped copy must still match the checkout.
    repo = repo_source(a, repo_root) if a["url"].startswith(REPO_SCHEME) else None
    state = dst / STATE_FILE
    zipped = a["unpack"] in ("wheel", "zip")
    if state.is_file():
        try:
            st = json.loads(state.read_text())
            if st.get("sha256") == a["sha256"] and (not zipped or st.get("zip_layout") == ZIP_LAYOUT):
                return False
        except (OSError, json.JSONDecodeError):
            pass
    src = obtain(a, cache, mirror, offline) if repo is None else None
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".tmp-{a['name']}-", dir=dst.parent))
    try:
        if repo is None:
            unpack(a, src, tmp / "x")
        else:
            shutil.copytree(repo, tmp / "x", symlinks=True, ignore=shutil.ignore_patterns(*TREE_SKIP))
            if tree_digest(tmp / "x") != a["sha256"]:
                die(f"{a['name']}: the copy of {a['url']} does not reproduce its tree digest")
        record = {"name": a["name"], "version": a["version"], "sha256": a["sha256"], "url": a["url"]}
        if zipped:
            record["zip_layout"] = ZIP_LAYOUT
        (tmp / "x" / STATE_FILE).write_text(json.dumps(record, indent=1))
        old = None
        if dst.exists():
            old = dst.with_name(f".old-{dst.name}-{os.getpid()}")
            os.replace(dst, old)
        os.replace(tmp / "x", dst)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"installed {a['name']} {a['version']} -> {dst}")
    return True


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".part-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, help="the model's kernels.toml (omit for models without artifacts)")
    ap.add_argument("--extra-manifest", type=Path, action="append", default=[],
                    help="kernels.toml of a crate the build links (repeatable)")
    ap.add_argument("--out", type=Path, help="directory of the inferground binary (required unless --tree-digest)")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "inferground" / "downloads")
    ap.add_argument("--mirror", type=Path, default=os.environ.get("INFERGROUND_ARTIFACT_MIRROR") or None,
                    help="local directory searched before the network [env INFERGROUND_ARTIFACT_MIRROR]")
    ap.add_argument("--offline", action="store_true", help="never use the network")
    ap.add_argument("--print-stamp", action="store_true", help="print the kernel stamp and exit")
    ap.add_argument("--hw", help="hardware id whose [build.hw.<hw>] values apply (e.g. b200x8)")
    ap.add_argument("--build-env-only", action="store_true",
                    help="write build.env / build.off / build.features from an earlier install and exit")
    ap.add_argument("--allow-missing", action="store_true",
                    help="with --build-env-only: leave a path variable unset when its artifact is not installed")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT,
                    help="repository root that repo: entries are relative to (default: this script's checkout)")
    ap.add_argument("--tree-digest", type=Path, metavar="DIR",
                    help="print the tree digest of DIR (the sha256 of a repo: entry) and exit")
    args = ap.parse_args()
    if args.tree_digest is not None:
        if not args.tree_digest.is_dir():
            die(f"--tree-digest: {args.tree_digest} is not a directory")
        print(tree_digest(args.tree_digest))
        return

    if args.out is None:
        ap.error("--out is required")
    raw, arts = (b"", []) if args.manifest is None else load_manifest(args.manifest)
    stamp = kernel_stamp(raw) if args.manifest is not None else "none"
    for extra in args.extra_manifest:
        _, more = load_manifest(extra)
        arts = merge_artifacts(arts, more, extra)
    if args.print_stamp:
        print(stamp)
        return
    if args.allow_missing and not args.build_env_only:
        ap.error("--allow-missing needs --build-env-only")
    sections = [(m, build_section(m)) for m in ([args.manifest] if args.manifest else []) + args.extra_manifest]
    root = args.out / "inferground-kernels"
    if args.build_env_only:
        write_build_env(arts, sections, args.hw, root, args.allow_missing, args.repo_root)
        return
    root.mkdir(parents=True, exist_ok=True)
    changed = 0
    for a in arts:
        changed += install(a, root, args.cache, args.mirror, args.offline, args.repo_root)
    runtime = [a for a in arts if a["kind"] == "runtime"]
    if runtime:
        (root / "runtime").mkdir(exist_ok=True)
        doc = {"components": [{"name": a["name"], "version": a["version"], "sha256": a["sha256"], "path": a["dest"]} for a in runtime]}
        write_atomic(root / "runtime" / "MANIFEST.json", json.dumps(doc, indent=2) + "\n")
    write_build_env(arts, sections, args.hw, root, allow_missing=False, repo_root=args.repo_root)
    write_atomic(root / "STAMP", stamp + "\n")
    log(f"{len(arts)} artifacts ({changed} installed, {len(arts) - changed} up to date); stamp {stamp}; {root}")


if __name__ == "__main__":
    main()
