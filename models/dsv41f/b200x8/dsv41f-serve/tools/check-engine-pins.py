#!/usr/bin/env python3
"""Check the cubins the DeepSeek-V4.1-Flash engine pins by content against a kernel tree.

The V4.1-Flash engine (models/dsv41f/b200x8/ds41f-cli, plus the Engram ABI library) reads each pinned
cubin from `$DS41F_<...>_DIR/kernel.cubin` and refuses it at worker start unless its sha256 (and
for a few, its size) equals a constant in the source. The serve frontend points every
`DS41F_*_DIR` at `<exe dir>/inferground-kernels/<CUBIN_DIR>/<asset>/<ENV>/` for each asset in
CUBIN_ASSETS (dsv41f-serve/src/backend.rs export_cubin_dirs). MOCK builds never load these
files and `inferground info --check` only checks caps, the kernel stamp and group presence, so a
cubin rebuilt after its pin was written only fails on the GPU.

This reads every pin from the engine source (by default the repo tree this script sits in; --engine-src
names another tree, --git-ref a commit of it) and compares it on the CPU with the files of

  --kernels DIR    an installed kernel tree (<install>/inferground-kernels), or
  --archives DIR   a directory with the release asset archives named in kernels.toml.

Every 64-hex string literal in the scanned engine source must be understood (a pin, cubin
metadata such as a source digest or cache key, a test vector, or one of the few listed
exceptions); anything else stops the check (exit 2) instead of being skipped.

One line per pin: OK / MISMATCH / MISSING (and OPTIONAL-ABSENT for the pins whose loader skips an
unset variable and which the release does not ship). Exit 0 only when every pin is OK or
OPTIONAL-ABSENT (`PINS_OK`), 1 on any MISMATCH / MISSING / CONFLICT (`PINS_FAIL`), 2 when the
source is not understood (`PINS_FAIL source not understood`).

Run with: python3 -I check-engine-pins.py (--kernels DIR | --archives DIR) [--engine-src TREE] [--git-ref REF]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MODEL = "models/dsv41f/b200x8"
BACKEND = f"{MODEL}/dsv41f-serve/src/backend.rs"
KERNELS_TOML = f"{MODEL}/dsv41f-serve/kernels.toml"
SCAN_DIR = re.compile(rf"^{MODEL}/(ds41f-[^/]+|dsv41f-serve)/(src|csrc)/")
SCAN_SUFFIXES = (".rs", ".cpp", ".cc", ".cu", ".cuh", ".h", ".hpp")
ENV = r"DS41F_[A-Z0-9_]+_DIR"
HEX = r"[0-9a-f]{64}"
HEX_LIT = re.compile(rf'"({HEX})"')

# Pins whose loader skips the spec when its variable is unset and which the release does not ship
# (absent from the install that served on the GPU). A shipped copy is still checked. This list is kept
# by hand: a kernel that becomes optional (its loader skips an unset variable and the release stops
# shipping it) must be added here, or the check reports it MISSING.
OPTIONAL = {
    "DS41F_R10_NATIVE_HEAD_FULL_DIR": "native_head.rs NativeHead::load skips a spec with no variable",
    "DS41F_R10_NATIVE_QA_NORM_WIDTH8_DIR": "native_mhc_expand.rs NativeKernel::load returns None when unset",
    "DS41F_R10_NATIVE_QA_NORM_WIDTH32_DIR": "native_mhc_expand.rs NativeKernel::load returns None when unset",
}
# Struct-literal fields: the pin and the metadata a report prints.
PIN_FIELD = "cubin_sha256"
META_FIELDS = {"source_sha256", "cache_key"}
# Named hex constants that are not pins of a shipped file: (file name, constant) -> reason.
CONST_EXCEPTIONS = {
    ("historical_c8_probe.rs", "DENY_COMPILER_SHA256"): "probe subcommand (compiler deny digest)",
    ("native_prefill_projection.rs", "CUBIN_SHA"): "pin without a variable: NativePrefillProjection::load(directory) "
                                                   "has no caller (checked below)",
}
# Inline literals that are not pins: (file name, regex the text before the literal must end with).
INLINE_EXCEPTIONS = [
    ("rope_base_probe.rs", r"sha256_hex\(&reference\)\s*!=\s*$", "rope-base-probe --reference data"),
    ("rope_yarn_probe.rs", r"sha256_hex\(&reference\)\s*!=\s*$", "rope-yarn-probe --reference data"),
]
# A third string in an (env, sha, x) tuple: const name -> what it is.
TUPLE_THIRD = {"ORIGINAL_CA_IMAGES": "cache_key (printed by the original-CA report)"}


class Fail(Exception):
    pass


def die(msg: str) -> None:
    raise Fail(msg)


# ----------------------------------------------------------------------------- source access
class Source:
    def __init__(self, src: str, repo: Path):
        p = Path(src)
        if p.is_dir():
            if not (p / MODEL).is_dir():
                die(f"{p} has no {MODEL}")
            self.root, self.ref, self.label = p, None, str(p.resolve())
        else:
            r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"{src}^{{commit}}"],
                               capture_output=True, text=True)
            if r.returncode:
                die(f"--git-ref {src}: not a commit in {repo}")
            self.root, self.repo, self.ref = None, repo, r.stdout.strip()
            self.label = f"{src} = {self.ref[:12]} in {repo}"
        self._cache: dict[str, str] = {}

    def files(self) -> list[str]:
        if self.root:
            base = self.root / MODEL
            return sorted(str(q.relative_to(self.root)) for q in base.rglob("*") if q.is_file())
        out = subprocess.run(["git", "-C", str(self.repo), "ls-tree", "-r", "--name-only", self.ref, "--", MODEL],
                             check=True, capture_output=True, text=True).stdout
        return out.splitlines()

    def preload(self, paths: list[str]) -> None:
        if self.root or not paths:
            return
        proc = subprocess.run(["git", "-C", str(self.repo), "cat-file", "--batch"],
                              input="".join(f"{self.ref}:{p}\n" for p in paths).encode(),
                              check=True, capture_output=True)
        data, i = proc.stdout, 0
        for p in paths:
            nl = data.index(b"\n", i)
            header = data[i:nl].split()
            if header[-1] == b"missing":
                die(f"git cat-file: {p} missing")
            size = int(header[2])
            self._cache[p] = data[nl + 1:nl + 1 + size].decode("utf-8", "replace")
            i = nl + 1 + size + 1

    def read(self, path: str) -> str:
        if path not in self._cache:
            if self.root:
                self._cache[path] = (self.root / path).read_text("utf-8", "replace")
            else:
                self.preload([path])
        return self._cache[path]


# ----------------------------------------------------------------------------- lexing
def lex(text: str, cpp: bool) -> tuple[str, dict[int, int]]:
    """Comments blanked (same offsets) and the matching '}' of every code '{'."""
    out = list(text)
    pairs: dict[int, int] = {}
    stack: list[int] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif not cpp and c == "r" and re.match(r'r#*"', text[i:i + 8]) and not (i and (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = re.match(r'r(#*)"', text[i:])
            close = '"' + m.group(1)
            j = text.find(close, i + len(m.group(0)))
            i = n if j < 0 else j + len(close)
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
        elif c == "'":
            m = re.match(r"'(\\u\{[0-9a-fA-F]+\}|\\x[0-9a-fA-F]{2}|\\.|[^\\'\n])'", text[i:i + 12])
            i += len(m.group(0)) if m else 1
        elif c == "{":
            stack.append(i)
            i += 1
        elif c == "}":
            if stack:
                pairs[stack.pop()] = i
            i += 1
        else:
            i += 1
    return "".join(out), pairs


def test_regions(code: str, pairs: dict[int, int]) -> list[tuple[int, int]]:
    """Spans of `#[cfg(test)]` items and `#[test]` functions."""
    spans = []
    for m in re.finditer(r"#\[(cfg\(test\)|test)\]", code):
        j = m.end()
        brace, semi = code.find("{", j), code.find(";", j)
        if brace >= 0 and (semi < 0 or brace < semi) and brace in pairs:
            spans.append((m.start(), pairs[brace]))
        elif semi >= 0:
            spans.append((m.start(), semi))
    return spans


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def split_top(body: str) -> list[tuple[int, str]]:
    """Top-level comma-separated parts of a brace body, with their offsets."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(body):
        c = body[i]
        if c == '"':
            j = i + 1
            while j < len(body) and body[j] != '"':
                j += 2 if body[j] == "\\" else 1
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append((start, body[start:i]))
            start = i + 1
        i += 1
    parts.append((start, body[start:]))
    return [(o + len(p) - len(p.lstrip()), p.strip()) for o, p in parts if p.strip()]


# ----------------------------------------------------------------------------- extraction
@dataclass
class Pin:
    env: str
    sha: str
    size: int | None
    where: str
    how: str
    note: str = ""


@dataclass
class FileScan:
    path: str
    text: str
    code: str
    pairs: dict[int, int]
    tests: list[tuple[int, int]]
    literals: dict[int, str] = field(default_factory=dict)  # offset of the opening quote -> hex
    seen: dict[int, str] = field(default_factory=dict)       # offset -> classification

    def in_test(self, pos: int) -> bool:
        return any(a <= pos <= b for a, b in self.tests)

    def mark(self, pos: int, what: str) -> None:
        if pos not in self.literals:
            die(f"{self.path}:{line_of(self.text, pos)}: internal error, no literal at {pos}")
        self.seen.setdefault(pos, what)

    def loc(self, pos: int) -> str:
        return f"{self.path.removeprefix(MODEL + '/')}:{line_of(self.text, pos)}"


def scan_file(path: str, text: str) -> FileScan:
    code, pairs = lex(text, cpp=not path.endswith(".rs"))
    fs = FileScan(path, text, code, pairs, test_regions(code, pairs) if path.endswith(".rs") else [])
    for m in HEX_LIT.finditer(code):
        fs.literals[m.start()] = m.group(1)
    return fs


def struct_pins(fs: FileScan, pins: list[Pin]) -> None:
    """`Name { env: "...", cubin_sha256: "...", bytes: N, ..BASE }` literals (native_head, mHC)."""
    named: dict[str, dict] = {}
    blocks = []
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9_]*)\s*\{", fs.code):
        open_ = m.end() - 1
        close = fs.pairs.get(open_)
        if close is None:
            continue
        body = fs.code[open_ + 1:close]
        fields, base, hexes = {}, None, {}
        for off, part in split_top(body):
            if part.startswith(".."):
                base = part[2:].strip()
                continue
            fm = re.fullmatch(r"(\w+)\s*:\s*(.*)", part, re.S)
            if not fm:
                continue
            name, value = fm.group(1), fm.group(2).strip()
            fields[name] = value
            hm = re.fullmatch(rf'"({HEX})"', value)
            if hm:
                hexes[name] = open_ + 1 + off + part.index(value)
        if not hexes and not (base and "env" in fields):
            continue
        cm = re.search(r"const\s+([A-Z][A-Z0-9_]*)\s*:\s*\w+\s*=\s*$", fs.code[max(0, m.start() - 200):m.start()])
        rec = dict(fields=fields, base=base, hexes=hexes, pos=m.start(), name=cm.group(1) if cm else None)
        blocks.append(rec)
        if rec["name"]:
            named[rec["name"]] = rec
    for rec in blocks:
        for name, pos in rec["hexes"].items():
            if name == PIN_FIELD:
                continue
            if name not in META_FIELDS:
                die(f"{fs.loc(pos)}: struct field `{name}` holds a sha256 this checker does not know")
            fs.mark(pos, f"metadata ({name})")

        def resolve(r, key, depth=0):
            if key in r["fields"]:
                return r["fields"][key], r
            if r["base"] and depth < 4:
                if r["base"] not in named:
                    die(f"{fs.loc(r['pos'])}: struct update base {r['base']} not found in the file")
                return resolve(named[r["base"]], key, depth + 1)
            return None, None
        sha_v, sha_rec = resolve(rec, PIN_FIELD)
        env_v, _ = resolve(rec, "env")
        if sha_v is None:
            die(f"{fs.loc(rec['pos'])}: struct with a sha256 but no `{PIN_FIELD}`")
        em = re.fullmatch(rf'"({ENV})"', env_v or "")
        if not em:
            die(f"{fs.loc(rec['pos'])}: struct `{PIN_FIELD}` without a DS41F_*_DIR `env` field")
        sha = re.fullmatch(rf'"({HEX})"', sha_v).group(1)
        size_v, _ = resolve(rec, "bytes")
        size = int(size_v.replace("_", "")) if size_v and re.fullmatch(r"[0-9_]+", size_v) else None
        if size_v and size is None:
            die(f"{fs.loc(rec['pos'])}: struct `bytes` is not a literal: {size_v}")
        how = "struct" + (f" (..{rec['base']})" if PIN_FIELD not in rec["fields"] else "")
        if rec["name"]:
            how += f" {rec['name']}"
        if PIN_FIELD in rec["hexes"]:
            fs.mark(rec["hexes"][PIN_FIELD], "pin")
        if fs.in_test(rec["pos"]):
            continue
        pins.append(Pin(em.group(1), sha, size, fs.loc(rec["pos"]), how))


def pair_pins(fs: FileScan, pins: list[Pin]) -> None:
    """`"DS41F_..._DIR", "sha"` as consecutive literals: call arguments and tuples."""
    for m in re.finditer(rf'"({ENV})"\s*,\s*"({HEX})"', fs.code):
        pos = m.start(2) - 1
        fs.mark(pos, "pin")
        third = re.match(rf'\s*,\s*"({HEX})"', fs.code[m.end():])
        if third:
            cm = list(re.finditer(r"const\s+([A-Z][A-Z0-9_]*)\s*:", fs.code[:m.start()]))
            name = cm[-1].group(1) if cm else None
            if name not in TUPLE_THIRD:
                die(f"{fs.loc(pos)}: a third sha256 after an (env, sha) pair outside a known tuple table")
            fs.mark(m.end() + third.start(1) - 1, f"metadata ({TUPLE_THIRD[name]})")
        if fs.in_test(m.start()):
            continue
        pins.append(Pin(m.group(1), m.group(2), None, fs.loc(m.start()), "literal pair"))


def conditional_pins(fs: FileScan, pins: list[Pin]) -> None:
    """`if c { "ENV_A" } else { "ENV_B" }, if c { "SHA_A" } else { "SHA_B" }` (prefill kernels)."""
    rx = (rf'if\s+([^{{}};]+?)\s*\{{\s*"({ENV})"\s*\}}\s*else\s*\{{\s*"({ENV})"\s*\}}\s*,\s*'
          rf'if\s+([^{{}};]+?)\s*\{{\s*"({HEX})"\s*\}}\s*else\s*\{{\s*"({HEX})"\s*\}}')
    for m in re.finditer(rx, fs.code):
        if " ".join(m.group(1).split()) != " ".join(m.group(4).split()):
            die(f"{fs.loc(m.start())}: conditional env and sha use different conditions")
        cond = " ".join(m.group(1).split())
        for env_g, sha_g, note in ((2, 5, f"if {cond}"), (3, 6, f"if not ({cond})")):
            fs.mark(m.start(sha_g) - 1, "pin")
            if not fs.in_test(m.start()):
                pins.append(Pin(m.group(env_g), m.group(sha_g), None, fs.loc(m.start(sha_g)), "conditional", note))


def const_pins(fs: FileScan, pins: list[Pin]) -> None:
    """`const X_ENV: &str = "DS41F_..._DIR"; const X_SHA: &str = "sha";` passed together to a loader."""
    envs = dict(re.findall(rf'const\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:\'static\s+)?str\s*=\s*"({ENV})"\s*;', fs.code))
    hexes = {m.group(1): (m.group(2), m.start(2) - 1) for m in re.finditer(
        rf'const\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:\'static\s+)?str\s*=\s*"({HEX})"\s*;', fs.code)}
    sizes = {k: int(v.replace("_", "")) for k, v in re.findall(
        r"const\s+([A-Z][A-Z0-9_]*)\s*:\s*usize\s*=\s*([0-9][0-9_]*)\s*;", fs.code)}
    used = set()
    for m in re.finditer(r"([A-Za-z_][\w:]*)\s*\(([^()]*)\)", fs.code):
        callee, args = m.group(1), [x.strip() for x in m.group(2).split(",")]
        hits = [i for i in range(len(args) - 1) if args[i] in envs and args[i + 1] in hexes]
        loose = [x for x in args if x in hexes]
        if len(loose) != len(hits) and callee.endswith("load"):
            die(f"{fs.loc(m.start())}: loader call {m.group(0)!r} passes a sha256 constant without its env constant")
        for i in hits:
            env, sha = args[i], args[i + 1]
            used.add(sha)
            fs.mark(hexes[sha][1], "pin")
            size = None
            if callee.endswith("PinnedHeadGemm::load"):
                arg = args[i + 2] if i + 2 < len(args) else ""
                size = int(arg.replace("_", "")) if re.fullmatch(r"[0-9][0-9_]*", arg) else sizes.get(arg)
                if size is None:
                    die(f"{fs.loc(m.start())}: PinnedHeadGemm::load byte count {arg!r} is not a usize constant")
            if not fs.in_test(m.start()):
                pins.append(Pin(envs[env], hexes[sha][0], size, fs.loc(m.start()), f"const {callee}({env}, {sha})"))
    base = PurePosixPath(fs.path).name
    for name, (value, pos) in hexes.items():
        if name in used or pos in fs.seen:
            continue
        if fs.in_test(pos):
            fs.mark(pos, "test")
        elif (base, name) in CONST_EXCEPTIONS:
            fs.mark(pos, f"exception ({CONST_EXCEPTIONS[(base, name)]})")
        elif re.search(r"(^|_)(SOURCE|CACHE_KEY)(_|$)", name):
            fs.mark(pos, "metadata (source / cache key)")


def cpp_array_pins(fs: FileScan, pins: list[Pin]) -> None:
    """C++ `x_env[N] = {"A", "B"}` with `x_sha256[N] = {"a", "b"}` (Engram ABI fetch cubins)."""
    for m in re.finditer(r"(\w+)_env\s*\[\s*\d*\s*\]\s*=\s*\{([^}]*)\}", fs.code):
        s = re.search(rf"\b{m.group(1)}_sha256\s*\[\s*\d*\s*\]\s*=\s*\{{([^}}]*)\}}", fs.code)
        envs = re.findall(r'"([^"]*)"', m.group(2))
        if not s:
            continue
        shas = [(x.group(1), s.start(1) + x.start()) for x in HEX_LIT.finditer(s.group(1))]
        if len(envs) != len(shas) or not all(re.fullmatch(ENV, e) for e in envs):
            die(f"{fs.loc(m.start())}: C++ env / sha256 arrays do not pair up")
        for env, (sha, pos) in zip(envs, shas):
            fs.mark(pos, "pin")
            pins.append(Pin(env, sha, None, fs.loc(pos), f"C++ {m.group(1)}_env/_sha256"))


def inline_exceptions(fs: FileScan) -> None:
    base = PurePosixPath(fs.path).name
    for pos in fs.literals:
        if pos in fs.seen:
            continue
        if fs.in_test(pos):
            fs.mark(pos, "test")
            continue
        for name, before, reason in INLINE_EXCEPTIONS:
            if base == name and re.search(before, fs.code[max(0, pos - 200):pos]):
                fs.mark(pos, f"exception ({reason})")


def extract(src: Source) -> tuple[list[Pin], list[FileScan]]:
    paths = [p for p in src.files() if SCAN_DIR.match(p) and p.endswith(SCAN_SUFFIXES) and "/tests/" not in p]
    if len(paths) < 50:
        die(f"only {len(paths)} engine source files under {MODEL}: wrong tree?")
    src.preload(paths)
    pins: list[Pin] = []
    scans = []
    for p in paths:
        text = src.read(p)
        if not HEX_LIT.search(text):
            continue
        fs = scan_file(p, text)
        if not fs.literals:
            continue
        struct_pins(fs, pins)
        pair_pins(fs, pins)
        conditional_pins(fs, pins)
        const_pins(fs, pins)
        if not p.endswith(".rs"):
            cpp_array_pins(fs, pins)
        inline_exceptions(fs)
        scans.append(fs)
    unknown = [f"{fs.loc(pos)} \"{h[:16]}...\"" for fs in scans for pos, h in sorted(fs.literals.items())
               if pos not in fs.seen]
    if unknown:
        die("sha256 literals this checker does not understand (add a rule; do not skip):\n  " + "\n  ".join(unknown))
    # NativePrefillProjection's pin has no variable; it must stay unreachable for that to be fine.
    refs = [p for p in paths if "NativePrefillProjection" in src.read(p)]
    if any(not p.endswith("native_prefill_projection.rs") for p in refs):
        die(f"NativePrefillProjection is referenced from {refs}: its pin (no variable) now needs a mapping")
    if len(pins) < 40:
        die(f"only {len(pins)} pins extracted: the patterns no longer match the source")
    return pins, scans


def layout(src: Source) -> tuple[str, list[str]]:
    text = src.read(BACKEND)
    d = re.search(r'pub const CUBIN_DIR: &str = "([^"]+)";', text)
    a = re.search(r"pub const CUBIN_ASSETS: \[&str; (\d+)\] = \[([^\]]*)\];", text)
    if not d or not a:
        die(f"{BACKEND}: CUBIN_DIR / CUBIN_ASSETS not found")
    assets = re.findall(r'"([^"]+)"', a.group(2))
    if len(assets) != int(a.group(1)):
        die(f"{BACKEND}: CUBIN_ASSETS length mismatch")
    fn = re.search(r"fn export_cubin_dirs\(root: &Path\) -> usize \{(.*?)\n\}", text, re.S)
    if not fn or 'join("kernel.cubin")' not in fn.group(1) or 'starts_with("DS41F_")' not in fn.group(1):
        die(f"{BACKEND}: export_cubin_dirs no longer maps <root>/<DS41F_*_DIR>/kernel.cubin")
    return d.group(1), assets


# ----------------------------------------------------------------------------- kernel sources
class KernelTree:
    def __init__(self, root: Path, cubin_dir: str, assets: list[str]):
        self.root, self.cubin_dir, self.assets = root, cubin_dir, assets
        if not (root / cubin_dir).is_dir():
            die(f"{root} has no {cubin_dir}/ (pass the inferground-kernels directory)")
        self.label = str(root)

    def files(self) -> dict[str, list[tuple[str, Path]]]:
        found: dict[str, list[tuple[str, Path]]] = {}
        for asset in self.assets:
            base = self.root / self.cubin_dir / asset
            if not base.is_dir():
                continue
            for d in sorted(base.iterdir()):
                f = d / "kernel.cubin"
                if d.name.startswith("DS41F_") and d.name.endswith("_DIR") and f.is_file():
                    found.setdefault(d.name, []).append((f"{self.cubin_dir}/{asset}/{d.name}/kernel.cubin", f))
        return found

    def read(self, ref) -> bytes:
        return ref.read_bytes()


class Archives:
    def __init__(self, directory: Path, src: Source, cubin_dir: str, assets: list[str]):
        lock = tomllib.loads(src.read(KERNELS_TOML))
        self.members: dict[str, list[tuple[str, tuple[Path, str]]]] = {}
        self.used, self.label = [], str(directory)
        for art in lock.get("artifact", []):
            dest = art.get("dest", "")
            if not dest.startswith(cubin_dir + "/"):
                continue
            asset = dest.split("/", 1)[1]
            if asset not in assets:
                die(f"kernels.toml {art['name']}: dest {dest} is not one of CUBIN_ASSETS {assets}")
            name = art["url"].rsplit("/", 1)[-1]
            path = directory / name
            if not path.is_file():
                cands = sorted(directory.glob(f"*{art['name']}*.tar*"))
                if len(cands) != 1:
                    die(f"no archive {name} (nor a single *{art['name']}*.tar*) in {directory}")
                path = cands[0]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.used.append(f"{path.name} sha256 {digest[:16]} "
                             f"{'= kernels.toml lock' if digest == art['sha256'] else '!= kernels.toml lock ' + art['sha256'][:16]}")
            strip = int(art.get("strip_components", 0))
            with tarfile.open(path) as tf:
                for mem in tf.getmembers():
                    parts = PurePosixPath(mem.name).parts[strip:]
                    if mem.isfile() and len(parts) == 2 and parts[1] == "kernel.cubin" \
                            and re.fullmatch(ENV, parts[0]):
                        self.members.setdefault(parts[0], []).append(
                            (f"{path.name}:{mem.name} -> {dest}/{parts[0]}/kernel.cubin", (path, mem.name)))
        # Same order as the frontend's export (CUBIN_ASSETS order; the first wins).
        order = {f"{cubin_dir}/{a}": i for i, a in enumerate(assets)}
        for env in self.members:
            self.members[env].sort(key=lambda r: order.get(r[0].split(" -> ")[1].rsplit("/", 2)[0], 99))

    def files(self):
        return self.members

    def read(self, ref) -> bytes:
        path, name = ref
        with tarfile.open(path) as tf:
            return tf.extractfile(name).read()


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve()
    ap.add_argument("--engine-src", type=Path, default=here.parents[4],
                    help="the repo tree whose engine source holds the pins (default: the tree of this script)")
    ap.add_argument("--git-ref", help="read the engine source from this commit of --engine-src instead of its files")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--kernels", type=Path, help="installed inferground-kernels directory")
    where.add_argument("--archives", type=Path, help="directory with the release asset archives")
    where.add_argument("--list", action="store_true", help="only list the pins")
    ap.add_argument("--json", type=Path, help="write the per-pin records here")
    ap.add_argument("--explain", action="store_true", help="also print how every sha256 literal was classified")
    a = ap.parse_args()
    try:
        src = Source(a.git_ref, a.engine_src) if a.git_ref else Source(str(a.engine_src), a.engine_src)
        pins, scans = extract(src)
        cubin_dir, assets = layout(src)
    except Fail as e:
        print(f"PINS_FAIL source not understood: {e}")
        return 2
    print(f"source {src.label}: {len(pins)} pin sites, {sum(len(f.literals) for f in scans)} sha256 literals "
          f"classified in {len(scans)} files; layout {cubin_dir}/{{{','.join(assets)}}}/<ENV>/kernel.cubin")
    by_env: dict[str, list[Pin]] = {}
    for p in pins:
        by_env.setdefault(p.env, []).append(p)
    if a.explain:
        for fs in scans:
            for pos, h in sorted(fs.literals.items()):
                print(f"LITERAL {fs.loc(pos)} {h[:16]} {fs.seen[pos]}")
    if a.list:
        for env in sorted(by_env):
            for p in by_env[env]:
                print(f"PIN {env} {p.sha} size={p.size} {p.where} [{p.how}] {p.note}")
        return 0
    try:
        tree = KernelTree(a.kernels, cubin_dir, assets) if a.kernels else Archives(a.archives, src, cubin_dir, assets)
        files = tree.files()
    except Fail as e:
        print(f"PINS_FAIL {e}")
        return 1
    for line in getattr(tree, "used", []):
        print(f"archive {line}")
    bad, records, optional_absent = [], [], 0
    for env in sorted(by_env):
        sites = by_env[env]
        shas = sorted({p.sha for p in sites})
        sizes = sorted({p.size for p in sites if p.size is not None})
        where = ", ".join(sorted({p.where for p in sites}))
        rec = dict(env=env, sha256=shas, size=sizes, sites=[p.where for p in sites], note=OPTIONAL.get(env, ""))
        if len(shas) > 1 or len(sizes) > 1:
            status = "CONFLICT"
            detail = f"source pins disagree: {shas} sizes {sizes}"
        elif env not in files:
            status = "OPTIONAL-ABSENT" if env in OPTIONAL else "MISSING"
            detail = f"no {cubin_dir}/<asset>/{env}/kernel.cubin in {tree.label}"
        else:
            label, ref = files[env][0]
            body = tree.read(ref)
            got = hashlib.sha256(body).hexdigest()
            rec.update(file=label, got_sha256=got, got_size=len(body))
            if got != shas[0] or (sizes and len(body) != sizes[0]):
                status = "MISMATCH"
                detail = f"want {shas[0]}{f' / {sizes[0]} B' if sizes else ''} got {got} / {len(body)} B  {label}"
            else:
                status = "OK"
                detail = f"{got[:16]}{f' {len(body)} B' if sizes else ''}  {label}"
            if len(files[env]) > 1:
                detail += f"  (also in {', '.join(l for l, _ in files[env][1:])}; the first is exported)"
        rec["status"] = status
        records.append(rec)
        print(f"{status:<15} {env:<48} {detail}  [{where}]")
        if status == "OPTIONAL-ABSENT":
            optional_absent += 1
        elif status != "OK":
            bad.append(f"{status} {env}: {detail}")
    pinned = set(by_env)
    for env in sorted(set(files) - pinned):
        print(f"{'UNPINNED':<15} {env:<48} {files[env][0][0]} (shipped, no pin in the source; not checked)")
    if a.json:
        a.json.write_text(json.dumps(dict(source=src.label, kernels=tree.label, pins=records), indent=1) + "\n")
    if bad:
        print("PINS_FAIL\n  " + "\n  ".join(bad))
        return 1
    print(f"PINS_OK {len(by_env) - optional_absent} pinned cubins match ({optional_absent} optional pins not shipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
