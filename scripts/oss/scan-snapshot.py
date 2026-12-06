#!/usr/bin/env python3
"""Release scan gate: fail when a tree contains anything unfit for publication.

Usage:
  scan-snapshot.py DIR [--allowlist FILE] [--private-rules FILE]
                       [--authors-from REPO] [--json FILE] [--max-hits N]
  scan-snapshot.py --self-test

DIR is scanned file by file (".git" and "target" directories are skipped).
Exit 0 prints SCAN_OK; exit 1 prints SCAN_FAIL with every rule that fired.

Built-in rules (always on):
  secret          private keys and access tokens (GitHub, Hugging Face,
                  Anthropic, OpenAI, AWS, Slack, Google, GitLab)
  home-path       absolute home directories (/home/<name>, /Users/<name>)
  ip-address      IPv4 literals other than loopback and the unspecified address
  cjk-code        CJK characters in code files (same extension list as
                  scripts/check-code-english.sh)
  cjk-text        CJK characters in any other text file
  binary-large    binary files larger than 1 MiB
  binary-prebuilt prebuilt objects of any size (ELF, ar archives, cubins,
                  shared libraries, wheels, bytecode)
  license-meta    LICENSE missing or not Apache-2.0; a Cargo package whose
                  license or repository does not resolve to the release values
  dangling-include  a Rust include_str!/include_bytes! whose target file is
                  not in the tree (a compile-time dependency on something the
                  snapshot left out)
  unsupported-format  the name of a model file format InferGround does not
                  support (see UNSUPPORTED_FORMATS) anywhere in a code file,
                  or in any other text file (documentation that states the
                  format is unsupported goes in the allowlist with a reason)
  doc-ref         a reference to an internal document that is not in the
                  tree: a name such as CONTRACT-x, PLAN-x or NOTE-x (see
                  DOC_REF_RE) that no file name starts with, or a docs/<dir>
                  path whose directory does not exist
  section-ref     a section number of an internal document ("plan section 3",
                  "C2 section 3.2", a bare section sign with a number); docs/en,
                  LICENSES and THIRD_PARTY_NOTICES are not checked, nor lines
                  that name an external specification (PTX, ISA, RFC, ...)
  section-wide    with --section-wide CONFIG (the export passes it): every section number
                  whatever word precedes it, also wrapped over a line break,
                  unless it cites a public document of CONFIG
                  (section-public.toml)
  decision-ref    with --decision-ref (the export passes it): where an internal decision
                  came from (user / human / management / coordinator / parent
                  ruling or decision, often dated)

Report-only rules (listed in the output and in --json, never fail the scan):
  ruling-bare     a ruling with nobody named ("the FP8 KV ruling"), which
                  decision-ref does not take
  contract-ref    an internal serving contract C0-C7 cited as a document
                  ("C2 as amended", "(C2 `Finish`)", "OSS C3", "the C2 image hook")
  work-item       an internal work-item id (P6-W5, R11-5, R2 E-19b, D-3e, S-4)
  section-bare    a section number without the word "section" (such as 4b.4 or
                  H.5) right after a word that points at a document (see, per,
                  design note, card, contract, plan, ...); same skips as
                  section-ref; report only until its counts are judged
  job-id          an internal benchmark or batch job id (YYYYMMDD-HHMMSS-NNNN):
                  it names a run on internal infrastructure that readers of the
                  public tree cannot look up

Optional rules:
  --private-rules FILE   extra literal or regex terms (internal host names,
                         ports, organisation names, internal paths). The file
                         is kept out of the public snapshot on purpose.
  --authors-from REPO    every author and committer e-mail in REPO's history
                         becomes a forbidden term.
  --commits-from REPO    report-only rule commit-ref: every 7 to 40 digit
                         lower-case hex word that names a commit of REPO. The
                         public snapshot has no history, so such a reference
                         means nothing to its readers. Upstream pins (PIN files,
                         kernels.toml, upstream revisions, Hugging Face
                         revisions) do not resolve in REPO and are not reported;
                         a reference that is meant to stay goes in the allowlist
                         with rule "commit-ref". The rule never fails the scan.

Exceptions live in the allowlist (default scripts/oss/scan-allowlist.toml).
Each entry names a rule, a path glob, an optional regex on the matched text
and a mandatory reason. Unused entries are reported so the list stays tight.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from codelex import CODE_EXT as LEX_CODE_EXT, lex  # noqa: E402,F401

def glob_to_regex(pat: str) -> re.Pattern[str]:
    """Translate the manifest glob dialect into an anchored regex."""
    dir_prefix = pat.endswith("/")
    body = pat[:-1] if dir_prefix else pat
    out = []
    i = 0
    while i < len(body):
        c = body[i]
        if c == "*":
            if body[i : i + 2] == "**":
                # "**/" matches zero or more leading directories.
                if body[i : i + 3] == "**/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    rx = "".join(out)
    rx = rx + ("/.*" if dir_prefix else "")
    return re.compile("^" + rx + "$")


MIB = 1024 * 1024
RELEASE_LICENSE = "Apache-2.0"
RELEASE_REPOSITORY = "https://github.com/InferGround/inferground"

CODE_EXT = (".rs", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".py", ".sh",
            ".toml", ".mjs", ".js", ".ts")
PREBUILT_EXT = (".a", ".so", ".o", ".obj", ".cubin", ".fatbin", ".dll", ".dylib",
                ".lib", ".exe", ".whl", ".pyc", ".pyo", ".jar", ".class", ".nvfatbin")
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__"}

CJK = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")

SECRET_PATTERNS = [
    ("private-key", r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----"),
    ("github-token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b"),
    ("github-pat", r"\bgithub_pat_[A-Za-z0-9_]{60,}\b"),
    ("huggingface-token", r"\bhf_[A-Za-z0-9]{30,}\b"),
    ("anthropic-key", r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    ("openai-key", r"\bsk-(?:proj-)?[A-Za-z0-9]{40,}\b"),
    ("aws-access-key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("slack-token", r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    ("google-api-key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("gitlab-token", r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
]
SECRET_RE = re.compile("|".join(f"(?P<{n.replace('-', '_')}>{p})" for n, p in SECRET_PATTERNS))
SECRET_BYTES_RE = re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY")

INCLUDE_RE = re.compile(
    r'include_(?:str|bytes)!\s*\(\s*(?:concat!\s*\(\s*env!\s*\(\s*"CARGO_MANIFEST_DIR"\s*\)\s*,\s*)?"([^"]+)"',
    re.S)
# Formats InferGround deliberately does not support; their code must not ship.
# Spelled in two parts so that this file does not match itself.
UNSUPPORTED_FORMATS = ["gg" + "uf"]
UNSUPPORTED_RE = re.compile("|".join(UNSUPPORTED_FORMATS), re.IGNORECASE)
# Published testkit baselines record the run each value was measured in: these JSON key
# paths hold a job id as the whole value, a provenance record, not a reference in prose.
# The job-id rule skips exactly those values; ids anywhere else in the same files (a "note",
# "recorded_from") are reported as usual.
BASELINE_JOB_PATHS = ("provenance.job_ids[]", "provenance.jit_prewarm[].job", "provenance.readings[].job",
                      "provenance.excluded[].job", "replaces.job_ids[]")
BASELINE_JOB_FILES = re.compile(r"testkit/baselines/(?:.+/)?[^/]+\.json")
JOB_ID_RE = re.compile(r"(?<![0-9A-Za-z_])20[0-9]{6}-[0-9]{6}-[0-9]{4}(?![0-9A-Za-z_])")
COMMIT_RE = re.compile(r"(?<![0-9A-Za-z_])[0-9a-f]{7,40}(?![0-9A-Za-z_])")
# Internal design documents (contracts, plans, research notes) named by their
# file stem. They stay in the internal tree; a reference to one that is not in
# the snapshot points the reader at a file they cannot open.
# The name must start a word (not "X-CONTRACT-..." inside a log marker). The
# rarer prefixes also match with a space before the number ("PRO-SERVE 3.1").
DOC_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:(?:CONTRACT|PLAN|RES|NOTE|DES|TASK|PRO-SERVE|OSS-v41f|R12opt)-[A-Za-z0-9][A-Za-z0-9._-]*"
    r"|(?:CONTRACT|PRO-SERVE|OSS-v41f|R12opt) +[A-Z]?[0-9][A-Za-z0-9.-]*)")
# A docs/<dir> folder, alone or with a path below it (any other name scheme),
# that the snapshot does not ship.
DOC_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./-])docs/[A-Za-z0-9_-][A-Za-z0-9_.-]*(?:/[^\s\"'`)\]<>,;|]+)?")
# Section numbers of internal documents ("spec section 3.1", "C2 section 3.2",
# "K-1 card section 9", "the analysis' section 8", a bare "§4.3"). Nothing shipped outside docs/en has
# numbered sections, so in code and configuration these point at the internal
# document trees. External specifications on the same line (PTX ISA, an RFC)
# and license text are not reported. Vendored trees are scanned like the rest
# (they carry InferGround's own patch notes); upstream text that matches is
# allowlisted by exact path.
_SEC = r"(?:sections?|\u00a7)\s*[0-9]"
SECTION_REF_RE = re.compile(
    r"\b(?:spec(?:ification)?|card|contract|plan|design|report|doc(?:ument)?|note|ruling|census|verdict|decision"
    r"|analys[ei]s|study|memo)(?:'s?|\u2019s?)?\s+" + _SEC + r"|\bC[0-9]{1,2}\s+" + _SEC + r"|\b[A-Z]{1,3}-?[0-9]+[a-z]?\s+card\b|\bprovenance report\b"
    r"|(?<![A-Za-z0-9])\u00a7\s*[0-9]|\bsections?\s+[0-9]+(?:\.[0-9]+)+", re.I)
SECTION_EXTERNAL_RE = re.compile(r"\bPTX\b|\bISA\b|\bRFC\b|\bIEEE\b|\bISO\b|\bEULA\b|Programming Guide")
SECTION_SKIP = ("docs/en/", "LICENSES/", "THIRD_PARTY_NOTICES")
# section-bare (report only while its counts are judged): a section number written without the
# word "section" (numbers like 4b.4 or H.5 right after see, per, design note, card, contract ...). A
# bare dotted number is too often a version or a table number, so it is taken only after such a word.
# A number followed by a unit (a timing, a size, a ratio such as "plan 1.5 ms") is a measurement.
_SEC_BARE_UNIT = (r"(?!\s*(?:(?:ns|us|\u00b5s|ms|s|min|h|GiB|MiB|KiB|TiB|GB|MB|KB|TB|x|W|kW|GHz|MHz"
                  r"|tok/s|tokens?|steps?)(?![A-Za-z0-9_])|%|\u00d7))")
_SEC_BARE_NUM = (r"(?:[A-Z]{1,2}|[0-9]+[a-z]?)(?:\.[0-9]+[a-z]?)+(?![0-9A-Za-z_.]*[0-9A-Za-z_])"
                 r"(?<![0-9]x)" + _SEC_BARE_UNIT)
SECTION_BARE_RE = re.compile(
    r"(?:\b(?:see|per|cf\.?|design\s+note|note|card|contract|plan|doc(?:ument)?|spec(?:ification)?"
    r"|report|ruling)\s+(?:(?:item|step|part|point|row)\s+)?|(?:\u53c2\u89c1|\u89c1|\u6309)\s*)"
    + _SEC_BARE_NUM, re.I)
# A reference wrapped by a line break ("... card" at the end of one line, "18.20 ..." at the start of
# the next): the two lines are joined, with the next line's comment marker dropped, and a match is
# taken only when it crosses the join (each line on its own is matched as before).
WRAP_LEAD_RE = re.compile(r"^\s*(?:///?!?|#+|\*+|--+|;+|\"\"\"|\'\'\'|<!--|>)?\s*")
# section-wide (with --section-wide, which the export passes): every section number, whatever word comes before it
# ("section 7", "Sections 8-13", "sec. 4", a section sign), also wrapped over a line break. It passes
# only when it cites a public document listed in section-public.toml, named on its line or on a
# neighbouring line of the same comment block. A number followed by a size
# unit ("each section 16-byte aligned") is not a section number; neither is a list item after a
# line break ("... section." then "6. ...").
SECTION_WIDE_RE = re.compile(r"(?:\bsections?|\bsec\.|\u00a7{1,2})\s*([0-9]+)", re.I)
SECTION_WIDE_END_RE = re.compile(r"(?:\bsections?|\bsec\.|\u00a7{1,2})\s*$", re.I)
SECTION_WIDE_UNIT_RE = re.compile(r"(?:-|\s)?(?:bytes?|bits?|[KMGT]i?B)\b")
SECTION_WIDE_LIST_RE = re.compile(r"[0-9]+[.)]\s")
# decision-ref (with --decision-ref, which the export passes): where an internal decision came from (a user,
# human, management, coordinator or parent-session ruling or decision, often with its date). Plain
# speech about the program's user ("the user's request", "the user's choice") is not one.
_WHO = r"(?:user|human|management|coordinator|coordination|parent(?:[- ]session)?)"
_DAY = r"(?:20\d\d-)?\d{1,2}-\d{1,2}\b"
DECISION_REF_RE = re.compile(
    rf"\b{_WHO}(?:'s|\u2019s)?[- ](?:rulings?|decisions?|decided|signed|approved)\b"
    rf"|\b(?:management|coordinator|coordination)\b[,:]?\s*(?:on\s+)?{_DAY}"
    rf"|\(\s*(?:user|human|owner|maintainers?)\s*,?\s*{_DAY}"
    r"|\bper\s+the\s+(?:coordinator|management)\b|\bdecided\s+by\s+the\s+(?:user|coordinator|management)\b"
    r"|\bthe\s+user\s+rules\b"
    r"|\brulings?\s*(?:#\s*\d|[A-Z]-?\d+\b|\d+\b|\(\s*20\d\d-)|\b(?:Stage-\d+|standing|parent)\s+rulings?\b"
    r"|\brulings?\b[^.;]{0,30}\b20\d\d-\d\d-\d\d|\b20\d\d-\d\d-\d\d\b[^.;]{0,30}\brulings?\b", re.I)
# ruling-bare (report only): "the FP8 KV ruling", "standing ruling" with nobody named, which
# decision-ref does not take: the reader cannot see where it came from, though it names no one.
RULING_BARE_RE = re.compile(r"\brulings?\b(?!\s+out\b)", re.I)
# contract-ref (report only): the internal serving contracts C0-C7 cited as documents ("C2 as
# amended", "(C2 `Finish`)", "the C2 image hook", "OSS C3"). A C0..C7 that names a register, a
# matrix fragment, a layer type (DeepSeek-V4's C4 / C128 layers) or a constant is not one.
CONTRACT_REF_RE = re.compile(
    r"\bOSS\s+(?:contracts?\s+)?C[0-7]\b|\bcontracts?\s+C[0-7]\b|\bC[0-7]\s+as\s+amended\b"
    r"|\bC[0-7]\s+`[A-Za-z_-]|\bC[0-7]\s+(?:image\s+)?hook\b|\bC[0-7]\s+(?:feature|Capabilities|rules?|key)\b"
    r"|\bthe\s+C[0-7]\s+(?:`|[A-Z][a-z]+[A-Z]?\w*\b)"
    r"|\(C[0-7](?:\s+(?:\d+(?:\.\d+)*|class\s+[KW]\b[^)]*|[A-Z]\w+(?:::\w+)?))?\s*[),;:]"
    r"|\b(?:per|see|under)\s+C[0-7]\b(?![\w.])")
CONTRACT_NOT_RE = re.compile(r"\bC128\b|\bC4\s+(?:layers?|index|indexer|pages?|state|rows?|windows?|arena|overlap)\b"
                             r"|\bCachePool::|Compression::|\bP\d+\s+C[0-7]\b|\bitem\s+C[0-7]\b|\bC7\s+dump\b")
# work-item (report only): internal work-item ids, in the forms the model lines use: P6-W5, R11-5,
# R4-5a, R2 E-19b, D-3e, E-16, S-4, M-2. A feature marker or test string that carries one is
# allowlisted at its exact place.
# A single letter minus a number inside arithmetic ("0..S-1", "[M-1]", "(M-1) * H") is not an id.
WORK_ITEM_RE = re.compile(r"\bP\d+[a-z]?-W\d+[a-z]?\b|\bR\d+[a-z]?-\d+[a-z]?\b"
                          r"|(?<![.\[*+/\w])[DESM]-\d+[a-z]?\b(?!\s*[)\]*+/])")
# The reference engines' recorded outputs in testkit baselines: generated text, where "management
# decisions" or "Section 3" belong to an answer.
RECORDED_OUTPUT_RE = re.compile(r"testkit/baselines/[^/]+/[^/]+/artifacts/")
# ds-var: a DS_ environment variable named where users read or copy build and run settings (the
# README, the changelog, docs/en, the Dockerfile, CI, build.sh and scripts/build). The project's
# variables are IG_ since the prefix rename; a page that still names DS_X sends users to a variable
# the binary no longer reads, which is ignored without an error. The DeepSeek-V4.1-Flash names
# (DS41F_, D41F_) do not match; DS_B200_ is the job host's own variable and is not reported. Code
# outside these files is not scanned for it (C and CUDA constants keep the prefix there).
DS_VAR_RE = re.compile(r"(?<![A-Za-z0-9_])DS_(?!B200_)[A-Z0-9][A-Z0-9_]*")
DS_VAR_FILES = ("README.md", "CHANGELOG.md", "MODELS.md", "Dockerfile", "build.sh", "scripts/oss/print-toolchain.sh")
DS_VAR_DIRS = (".github/", "docs/en/", "scripts/build/")
REPORT_ONLY_RULES = {"commit-ref", "job-id", "section-bare", "ruling-bare", "contract-ref", "work-item"}
REPORT_TITLES = {"commit-ref": "reference(s) to internal commits",
                 "job-id": "internal job id(s)",
                 "section-bare": "section number(s) without the word section",
                 "ruling-bare": "ruling(s) with nobody named",
                 "contract-ref": "internal contract card(s) C0-C7 cited",
                 "work-item": "internal work-item id(s)"}
# /home/<name> and /Users/<name>, also as a Windows home seen through WSL (/mnt/c/Users/<name>) and
# as a Windows path (C:\Users\<name>, C:/Users/<name>): the look-behind alone let "/mnt/c/Users/..."
# through, because "/Users" there follows the drive letter.
HOME_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:home|Users)/[A-Za-z0-9_][A-Za-z0-9._-]*"
                     r"|(?<![A-Za-z0-9_.-])/mnt/[A-Za-z]/Users/[A-Za-z0-9_][A-Za-z0-9._ -]*"
                     r"|(?<![A-Za-z0-9_.-])[A-Za-z]:[\\/]Users[\\/][A-Za-z0-9_][A-Za-z0-9._-]*")
IPV4_RE = re.compile(r"(?<![\w.\-+\u00a7])((?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3})(?![\w.\-+])")
# Four-part version numbers ("version = \"13.1.1.3\"") are not addresses.
VERSION_LINE_RE = re.compile(r"version", re.IGNORECASE)
IPV4_ALLOWED = {"127.0.0.1", "0.0.0.0"}


@dataclass
class Hit:
    rule: str
    path: str
    line: int
    text: str


@dataclass
class Allow:
    rule: str
    path_glob: str
    path_re: re.Pattern[str]
    match_re: re.Pattern[str] | None
    reason: str
    used: int = 0


@dataclass
class Term:
    rule: str
    regex: re.Pattern[str]
    label: str
    # A tree scan applies the term only when this path exists under the scanned root (a private
    # rule's requires_path), so a rule can wait for the tree it is meant for.
    requires: str | None = None


@dataclass
class Scan:
    root: Path
    allows: list[Allow]
    terms: list[Term]
    max_hits: int
    hits: list[Hit] = field(default_factory=list)
    binary_globs: list = field(default_factory=list)
    commit_check: bool = False
    commit_candidates: list[Hit] = field(default_factory=list)
    doc_candidates: list[Hit] = field(default_factory=list)
    names: set[str] = field(default_factory=set)
    reports: list[Hit] = field(default_factory=list)
    section_public: SectionPublic | None = None
    decision_ref: bool = False

    def binary_attr(self, rel: str) -> bool:
        """True when .gitattributes marks the path binary (or -text)."""
        return any(rx.match(rel) for rx in self.binary_globs)
    suppressed: int = 0
    files: int = 0
    text_files: int = 0

    def report(self, rule: str, rel: str, line: int, text: str) -> None:
        for a in self.allows:
            if a.rule != rule or not a.path_re.match(rel):
                continue
            if a.match_re is not None and not a.match_re.search(text):
                continue
            a.used += 1
            self.suppressed += 1
            return
        (self.reports if rule in REPORT_ONLY_RULES else self.hits).append(Hit(rule, rel, line, text))


@dataclass
class SectionPublic:
    """section-public.toml: public documents cited by name; documents citing their own sections and
    recorded model outputs, by path. A path with a wildcard among own_sections (the license texts)
    lets a file through only when the license inventory lists it (license_text below)."""
    cited: list[tuple[str, re.Pattern]]
    own: list[re.Pattern]
    own_globbed: list[re.Pattern] = field(default_factory=list)
    inventory: tuple[set[str], set[str]] | None = None  # (listed paths, listed sha256), per scanned root


SOURCES_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|.*`([0-9a-f]{64})`\s*\|\s*$", re.M)


def license_inventory(root: Path) -> tuple[set[str], set[str]]:
    """Every license and notice text the snapshot's LICENSES/SOURCES.md tables list (the root one and
    each model line's): their paths, and the sha256 of each text, which also identifies a verbatim
    copy of a listed text kept next to the code it covers."""
    paths, shas = set(), set()
    for src in sorted(root.glob("**/LICENSES/SOURCES.md")):
        base = src.parent.relative_to(root).as_posix()
        for name, sha in SOURCES_ROW_RE.findall(src.read_text(encoding="utf-8", errors="replace")):
            paths.add(f"{base}/{name}")
            shas.add(sha)
    return paths, shas


def license_text(scan: Scan, rel: str) -> bool:
    pub = scan.section_public
    if pub.inventory is None:
        pub.inventory = license_inventory(scan.root)
    paths, shas = pub.inventory
    if rel in paths:
        return True
    try:
        return hashlib.sha256((scan.root / rel).read_bytes()).hexdigest() in shas
    except OSError:
        return False


def load_section_public(path: Path) -> SectionPublic:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    cited, own = [], []
    for kind in ("cited", "own_sections", "recorded_output"):
        for i, e in enumerate(data.get(kind, [])):
            if not e.get("reason", "").strip():
                sys.exit(f"{path}: {kind} entry {i} has no reason")
    for e in data.get("cited", []):
        cited.append((e["name"], re.compile(e["pattern"])))
    globbed = []
    for e in data.get("own_sections", []):
        (globbed if any(c in e["path"] for c in "*?[") else own).append(glob_to_regex(e["path"]))
    for e in data.get("recorded_output", []):
        own.append(glob_to_regex(e["path"]))
    return SectionPublic(cited, own, globbed)


# A block comment's opening line ("/* ...") and its continuation lines (" * ...") are one block.
COMMENT_MARK_RE = re.compile(r"^\s*(///?!?|/\*+|\*+|#+|--+|;+|\"\"\"|\'\'\'|<!--|>)")


def comment_marker(line: str) -> str:
    """The comment marker a line starts with ('//', '///', '#', '*', ...), '' for prose or code."""
    m = COMMENT_MARK_RE.match(line)
    if not m:
        return ""
    return "*" if m.group(1).startswith(("/*", "*")) else m.group(1)


def same_block(lines: list[str], ln: int) -> list[str]:
    """Line ln (1-based) and its neighbours that belong to the same comment block: non-blank, with
    the same comment marker (a code line next to a comment, or a blank line, ends the block)."""
    line = lines[ln - 1]
    mark = comment_marker(line)
    out = [line]
    for j in (ln - 2, ln):
        if 0 <= j < len(lines):
            other = lines[j]
            body = COMMENT_MARK_RE.sub("", other, count=1).strip()
            if body and comment_marker(other) == mark:
                out.append(other)
    return out


def scan_section_wide(scan: Scan, rel: str, lines: list[str], ln: int) -> None:
    """section-wide on line ln (1-based): its own section numbers, and one wrapped onto the next line."""
    pub = scan.section_public
    line = lines[ln - 1]
    following = lines[ln] if ln < len(lines) else ""
    found = None
    for m in SECTION_WIDE_RE.finditer(line):
        if not SECTION_WIDE_UNIT_RE.match(line, m.end(1)):
            found = (m.group(0), line.strip())
            break
    if found is None and SECTION_WIDE_END_RE.search(line.rstrip()):
        tail = WRAP_LEAD_RE.sub("", following, count=1)
        if tail[:1].isdigit() and not SECTION_WIDE_LIST_RE.match(tail):
            m = SECTION_WIDE_RE.search(line.rstrip() + " " + tail)
            if m and not SECTION_WIDE_UNIT_RE.match(line.rstrip() + " " + tail, m.end(1)):
                found = (m.group(0) + " (wrapped)", f"{line.strip()} / {tail.strip()}")
    if found is None:
        return
    if any(rx.match(rel) for rx in pub.own):
        scan.suppressed += 1
        return
    if any(rx.match(rel) for rx in pub.own_globbed):
        if license_text(scan, rel):
            scan.suppressed += 1
            return
        scan.report("section-wide", rel, ln, f"{found[0]}: {found[1]} (the path looks like a license text, "
                    "but LICENSES/SOURCES.md does not list it)")
        return
    if any(rx.search(t) for t in same_block(lines, ln) for _, rx in pub.cited):
        scan.suppressed += 1
        return
    scan.report("section-wide", rel, ln, f"{found[0]}: {found[1]}")


def load_allowlist(path: Path | None) -> list[Allow]:
    if path is None or not path.exists():
        return []
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    out = []
    for i, e in enumerate(data.get("allow", [])):
        if not e.get("reason", "").strip():
            sys.exit(f"allowlist {path}: entry {i} has no reason")
        m = e.get("match")
        out.append(Allow(e["rule"], e["path"], glob_to_regex(e["path"]),
                         re.compile(m) if m else None, e["reason"]))
    return out


def load_private_rules(path: Path | None) -> list[Term]:
    if path is None:
        return []
    if not path.exists():
        sys.exit(f"private rules file not found: {path}")
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    out = []
    for e in data.get("term", []):
        flags = re.IGNORECASE if e.get("ignore_case", True) else 0
        if "literal" in e:
            rx = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(e["literal"]) + r"(?![A-Za-z0-9_])", flags)
            label = e["literal"]
        else:
            rx = re.compile(e["regex"], flags)
            label = e["regex"]
        out.append(Term(e.get("rule", "private-term"), rx, label, e.get("requires_path")))
    return out


def author_terms(repo: Path) -> list[Term]:
    res = subprocess.run(["git", "-C", str(repo), "log", "--all", "--format=%ae%n%ce"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"git log failed in {repo}: {res.stderr.strip()}")
    emails = sorted({e.strip().lower() for e in res.stdout.splitlines() if "@" in e})
    return [Term("author-email",
                 re.compile(r"(?<![A-Za-z0-9_.+-])" + re.escape(e) + r"(?![A-Za-z0-9_-])", re.IGNORECASE),
                 e) for e in emails]


def is_binary(head: bytes) -> bool:
    return b"\x00" in head


def prebuilt_kind(rel: str, head: bytes) -> str | None:
    name = rel.rsplit("/", 1)[-1].lower()
    if head.startswith(b"\x7fELF"):
        return "ELF object"
    if head.startswith(b"!<arch>\n"):
        return "ar archive"
    if head.startswith(b"\xca\xfe\xba\xbe") or head[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe"):
        return "Mach-O/fat binary"
    if head.startswith(b"MZ") and name.endswith((".exe", ".dll")):
        return "PE binary"
    if name.endswith(PREBUILT_EXT) or re.search(r"\.so\.\d", name):
        return "prebuilt extension"
    return None


def mask(rule: str, text: str) -> str:
    if rule == "secret":
        return SECRET_RE.sub(lambda m: m.group(0)[:6] + "***", text)
    return text


def crate_dir(path: Path, root: Path) -> Path:
    d = path.parent
    while d != root and d != d.parent:
        if (d / "Cargo.toml").exists():
            return d
        d = d.parent
    return root


def scan_includes(scan: Scan, path: Path, rel: str, text: str) -> None:
    comments = [(a, b) for kind, a, b in lex(text, rel) if kind == "comment"]
    for m in INCLUDE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in comments):
            continue  # mentioned in a comment, not compiled
        target = m.group(1)
        if "CARGO_MANIFEST_DIR" in m.group(0):
            base = crate_dir(path, scan.root)
            resolved = (base / target.lstrip("/")).resolve()
        else:
            resolved = (path.parent / target).resolve()
        if "{" in target or "$" in target:
            continue  # formatted at build time (OUT_DIR etc.); not checkable here
        if not resolved.exists():
            line = text.count("\n", 0, m.start()) + 1
            scan.report("dangling-include", rel, line, target)


def json_string_values(text: str) -> list[tuple[int, str, str]]:
    """(line, key path, value) of every string value of a JSON document.

    The key path joins object keys with "." and marks a list element with "[]", e.g.
    entries[].provenance.job_ids[]. A document that does not parse yields []."""
    out: list[tuple[int, str, str]] = []
    stack: list[list] = []  # [kind, path, pending key]; kind "o" (object) or "a" (array)
    i, n, line = 0, len(text), 1

    def value_path() -> str:
        if not stack:
            return ""
        kind, path, key = stack[-1]
        if kind == "a":
            return path + "[]"
        return f"{path}.{key}" if path else key

    def read_string(j: int) -> tuple[str, int]:
        k = j + 1
        while k < n and text[k] != '"':
            k += 2 if text[k] == "\\" else 1
        return json.loads(text[j:k + 1]), k + 1

    try:
        while i < n:
            c = text[i]
            if c == "\n":
                line += 1
                i += 1
            elif c in " \t\r,:":
                i += 1
            elif c == "{":
                stack.append(["o", value_path(), None])
                i += 1
            elif c == "[":
                stack.append(["a", value_path(), None])
                i += 1
            elif c in "}]":
                stack.pop()
                if stack and stack[-1][0] == "o":
                    stack[-1][2] = None  # the closed container was this key's value
                i += 1
            elif c == '"':
                start = line
                val, i = read_string(i)
                top = stack[-1] if stack else None
                if top is not None and top[0] == "o" and top[2] is None:
                    top[2] = val
                else:
                    out.append((start, value_path(), val))
                    if top is not None and top[0] == "o":
                        top[2] = None
            else:
                j = i
                while j < n and text[j] not in ",}] \t\r\n":
                    j += 1
                if stack and stack[-1][0] == "o":
                    stack[-1][2] = None
                i = j
    except (ValueError, IndexError):
        return []
    return out


def baseline_job_lines(rel: str, text: str) -> set[tuple[int, str]]:
    """(line, job id) pairs of a testkit baseline that are provenance records."""
    if not BASELINE_JOB_FILES.fullmatch(rel):
        return set()
    return {(ln, v) for ln, path, v in json_string_values(text)
            if JOB_ID_RE.fullmatch(v) and ("." + path).endswith(tuple("." + p for p in BASELINE_JOB_PATHS))}


def scan_section_refs(scan: Scan, rel: str, ln: int, line: str, following: str) -> None:
    """section-ref, then section-bare, on one line; when the line has neither, on the line joined
    with the next one, taking only a match that crosses the join (reported on this line) and that
    the next line does not already report on its own."""
    if not SECTION_EXTERNAL_RE.search(line):
        for rule, regex in (("section-ref", SECTION_REF_RE), ("section-bare", SECTION_BARE_RE)):
            m = regex.search(line)
            if m:
                scan.report(rule, rel, ln, f"{m.group(0)}: {line.strip()}")
                return
    head = line.rstrip()
    tail = WRAP_LEAD_RE.sub("", following, count=1).rstrip()
    if not head or not tail:
        return
    joined = head + " " + tail
    if SECTION_EXTERNAL_RE.search(joined):
        return
    for rule, regex in (("section-ref", SECTION_REF_RE), ("section-bare", SECTION_BARE_RE)):
        if regex.search(tail):
            continue  # the next line reports it on its own
        for m in regex.finditer(joined):
            if m.start() < len(head) and m.end() > len(head) + 1:
                scan.report(rule, rel, ln, f"{m.group(0)} (wrapped): {head.strip()} / {tail.strip()}")
                return


def scan_text(scan: Scan, rel: str, text: str, check_cjk: bool = True) -> None:
    is_code = rel.endswith(CODE_EXT)
    provenance_jobs = baseline_job_lines(rel, text)
    cjk_rule = "cjk-code" if is_code else "cjk-text"
    lines = text.splitlines()
    for ln, line in enumerate(lines, 1):
        if SECRET_RE.search(line):
            scan.report("secret", rel, ln, line)
        for m in HOME_RE.finditer(line):
            scan.report("home-path", rel, ln, m.group(0))
        for m in IPV4_RE.finditer(line):
            if VERSION_LINE_RE.search(line):
                break
            if m.group(1) not in IPV4_ALLOWED:
                scan.report("ip-address", rel, ln, m.group(1))
        if check_cjk and CJK.search(line):
            scan.report(cjk_rule, rel, ln, line.strip())
        if UNSUPPORTED_RE.search(line):
            scan.report("unsupported-format", rel, ln, line.strip())
        for t in scan.terms:
            m = t.regex.search(line)
            if m:
                scan.report(t.rule, rel, ln, m.group(0))
        if not rel.startswith(SECTION_SKIP):
            scan_section_refs(scan, rel, ln, line, lines[ln] if ln < len(lines) else "")
        if scan.section_public is not None:
            scan_section_wide(scan, rel, lines, ln)
        if RECORDED_OUTPUT_RE.match(rel):
            pass  # recorded model output: generated text, not a reference anyone wrote
        else:
            m = DECISION_REF_RE.search(line)
            if m:
                if scan.decision_ref:
                    scan.report("decision-ref", rel, ln, f"{m.group(0)}: {line.strip()}")
            else:
                m = RULING_BARE_RE.search(line)
                if m:
                    scan.report("ruling-bare", rel, ln, f"{m.group(0)}: {line.strip()}")
        if not RECORDED_OUTPUT_RE.match(rel):
            if not CONTRACT_NOT_RE.search(line):
                m = CONTRACT_REF_RE.search(line)
                if m:
                    scan.report("contract-ref", rel, ln, f"{m.group(0)}: {line.strip()}")
            m = WORK_ITEM_RE.search(line)
            if m:
                scan.report("work-item", rel, ln, f"{m.group(0)}: {line.strip()}")
        if rel in DS_VAR_FILES or rel.startswith(DS_VAR_DIRS):
            for m in DS_VAR_RE.finditer(line):
                scan.report("ds-var", rel, ln, f"{m.group(0)}: {line.strip()}")
        for m in DOC_REF_RE.finditer(line):
            scan.doc_candidates.append(Hit("doc-ref", rel, ln, m.group(0).rstrip(".-") + "\t" + line.strip()))
        for m in DOC_PATH_RE.finditer(line):
            scan.doc_candidates.append(Hit("doc-ref", rel, ln, m.group(0).rstrip(".:/") + "\t" + line.strip()))
        for m in JOB_ID_RE.finditer(line):
            if (ln, m.group(0)) in provenance_jobs:
                scan.suppressed += 1
                continue
            scan.report("job-id", rel, ln, f"{m.group(0)}: {line.strip()}")
        if scan.commit_check:
            for m in COMMIT_RE.finditer(line):
                w = m.group(0)
                # A hex word without a letter is a plain number.
                if not w.isdigit():
                    scan.commit_candidates.append(Hit("commit-ref", rel, ln, w + "\t" + line.strip()))


def resolve_commits(repo: Path, words: set[str]) -> dict[str, str]:
    """Map each word that names a commit of repo (or an ambiguous prefix) to its full id."""
    if not words:
        return {}
    order = sorted(words)
    inp = "".join(f"{w}^{{commit}}\n" for w in order)
    out = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-check=%(objectname) %(objecttype)"],
                         input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
    found = {}
    for w, line in zip(order, out):
        if line.endswith(" ambiguous"):
            found[w] = "ambiguous"
        elif line.endswith(" commit"):
            found[w] = line.split()[0]
    return found


def check_commit_refs(scan: Scan, repo: Path) -> None:
    found = resolve_commits(repo, {h.text.split("\t", 1)[0] for h in scan.commit_candidates})
    for h in scan.commit_candidates:
        w, ctx = h.text.split("\t", 1)
        if w in found:
            scan.report("commit-ref", h.path, h.line, f"{w}: {ctx}")


def check_doc_refs(scan: Scan) -> None:
    """Report each document name that no file of the snapshot starts with."""
    seen = set()
    for h in scan.doc_candidates:
        stem, ctx = h.text.split("\t", 1)
        if stem.startswith("docs/"):
            # Only folders the snapshot does not ship at all (the internal
            # document trees); a broken link inside docs/en is another matter.
            missing = not (scan.root / "docs" / stem.split("/")[1]).exists()
        else:
            missing = not any(n.startswith(stem) for n in scan.names)
        # A line naming one document by path and by name is reported once.
        if missing and (h.path, h.line, Path(stem).name.split(".")[0][:12]) not in seen:
            seen.add((h.path, h.line, Path(stem).name.split(".")[0][:12]))
            scan.report("doc-ref", h.path, h.line, f"{stem}: {ctx}")


def scan_license_meta(scan: Scan) -> None:
    lic = scan.root / "LICENSE"
    if not lic.exists():
        scan.report("license-meta", "LICENSE", 0, "missing root LICENSE")
    else:
        body = lic.read_text(encoding="utf-8", errors="replace")
        if "Apache License" not in body or "Version 2.0" not in body:
            scan.report("license-meta", "LICENSE", 0, "root LICENSE is not the Apache-2.0 text")
    ws_cache: dict[Path, dict] = {}

    def ws_package(start: Path) -> dict:
        d = start.parent
        while True:
            cand = d / "Cargo.toml"
            if cand.exists() and cand != start:
                data = ws_cache.get(cand)
                if data is None:
                    with open(cand, "rb") as fh:
                        data = tomllib.load(fh)
                    ws_cache[cand] = data
                if "workspace" in data:
                    return data["workspace"].get("package", {})
            if d == scan.root or d.parent == d:
                return {}
            d = d.parent

    for p in sorted(scan.root.rglob("Cargo.toml")):
        if any(part in SKIP_DIRS for part in p.relative_to(scan.root).parts):
            continue
        rel = str(p.relative_to(scan.root))
        try:
            with open(p, "rb") as fh:
                data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as e:
            scan.report("license-meta", rel, 0, f"unparsable Cargo.toml: {e}")
            continue
        wsp = data.get("workspace", {}).get("package")
        if wsp is not None:
            for key, want in (("license", RELEASE_LICENSE), ("repository", RELEASE_REPOSITORY)):
                if wsp.get(key) != want:
                    scan.report("license-meta", rel, 0, f"workspace.package.{key} = {wsp.get(key)!r}")
        pkg = data.get("package")
        if pkg is None:
            continue
        for key, want in (("license", RELEASE_LICENSE), ("repository", RELEASE_REPOSITORY)):
            v = pkg.get(key)
            if isinstance(v, dict) and v.get("workspace") is True:
                v = (wsp if wsp is not None else ws_package(p)).get(key)
            if v != want:
                scan.report("license-meta", rel, 0, f"package {pkg.get('name')}: {key} resolves to {v!r}")


def load_binary_attrs(root: Path) -> list:
    """Patterns of the root .gitattributes that carry `binary` or `-text`."""
    ga = root / ".gitattributes"
    out = []
    if ga.exists():
        for line in ga.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and not parts[0].startswith("#") and ("binary" in parts[1:] or "-text" in parts[1:]):
                pat = parts[0] if "/" in parts[0] else "**/" + parts[0]
                out.append(glob_to_regex(pat.lstrip("/")))
    return out


GZIP_TEXT_LIMIT = 256 * MIB


def gzip_text(p: Path, rel: str) -> str | None:
    """The UTF-8 text inside a single-member .gz file, or None (not gzip, an
    archive of several files, binary content, or larger than the limit)."""
    if not rel.endswith(".gz") or rel.endswith(".tar.gz"):
        return None
    import gzip
    import zlib
    try:
        with gzip.open(p, "rb") as fh:
            data = fh.read(GZIP_TEXT_LIMIT + 1)
    except (OSError, EOFError, zlib.error):
        return None
    if len(data) > GZIP_TEXT_LIMIT or b"\x00" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def run_scan(root: Path, allows: list[Allow], terms: list[Term], max_hits: int,
             commits_from: Path | None = None, section_public: SectionPublic | None = None,
             decision_ref: bool = False) -> Scan:
    terms = [t for t in terms if not t.requires or (root / t.requires).exists()]
    scan = Scan(root, allows, terms, max_hits)
    scan.section_public = section_public
    scan.decision_ref = decision_ref
    scan.commit_check = commits_from is not None
    scan.binary_globs = load_binary_attrs(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = str(p.relative_to(root))
            if p.is_symlink():
                target = os.path.realpath(p)
                if not target.startswith(str(root.resolve()) + os.sep):
                    scan.report("binary-prebuilt", rel, 0, f"symlink leaves the tree: {os.readlink(p)}")
                continue
            scan.files += 1
            scan.names.add(fn)
            if UNSUPPORTED_RE.search(rel):
                scan.report("unsupported-format", rel, 0, "file path names an unsupported format")
            size = p.stat().st_size
            with open(p, "rb") as fh:
                head = fh.read(8192)
            kind = prebuilt_kind(rel, head)
            if kind:
                scan.report("binary-prebuilt", rel, 0, f"{kind}, {size} bytes")
            if is_binary(head) or scan.binary_attr(rel):
                if size > MIB:
                    scan.report("binary-large", rel, 0, f"{size} bytes")
                with open(p, "rb") as fh:
                    if SECRET_BYTES_RE.search(fh.read()):
                        scan.report("secret", rel, 0, "private key header inside a binary file")
                inner = gzip_text(p, rel)
                if inner is not None:
                    # A compressed text file (for example a published baseline
                    # artifact): the text rules apply to its content.
                    scan.text_files += 1
                    scan_text(scan, rel, inner)
                continue
            raw = p.read_bytes()
            try:
                text = raw.decode("utf-8")
                utf8 = True
            except UnicodeDecodeError:
                # Not UTF-8 and no NUL byte: raw data (e.g. pixel fixtures) or
                # legacy-encoded text. Privacy rules still apply on a latin-1
                # view; CJK rules do not, they would only see mojibake.
                text = raw.decode("latin-1")
                utf8 = False
            if not utf8 and rel.endswith(CODE_EXT):
                scan.report("cjk-code", rel, 0, "code file is not valid UTF-8")
            scan.text_files += 1
            scan_text(scan, rel, text, check_cjk=utf8)
            if rel.endswith(".rs") and "include_" in text:
                scan_includes(scan, p, rel, text)
    scan_license_meta(scan)
    check_doc_refs(scan)
    if commits_from is not None:
        check_commit_refs(scan, commits_from)
    return scan


def print_result(scan: Scan, json_path: str | None) -> int:
    by_rule: dict[str, list[Hit]] = {}
    for h in scan.hits:
        by_rule.setdefault(h.rule, []).append(h)
    print(f"SCAN root={scan.root} files={scan.files} text_files={scan.text_files} "
          f"hits={len(scan.hits)} allowlisted={scan.suppressed}")
    for rule in sorted(by_rule):
        hits = by_rule[rule]
        files = len({h.path for h in hits})
        print(f"  RULE {rule}: {len(hits)} hit(s) in {files} file(s)")
        for h in hits[: scan.max_hits]:
            print(f"    {h.path}:{h.line}: {mask(rule, h.text)[:160]}")
        if len(hits) > scan.max_hits:
            print(f"    ... {len(hits) - scan.max_hits} more")
    for rule in sorted(REPORT_ONLY_RULES):
        reports = [h for h in scan.reports if h.rule == rule]
        if not reports:
            continue
        files = len({h.path for h in reports})
        print(f"  REPORT {rule} (does not fail the scan): {len(reports)} {REPORT_TITLES[rule]} "
              f"in {files} file(s)")
        for h in reports[: scan.max_hits]:
            print(f"    {h.path}:{h.line}: {h.text[:160]}")
        if len(reports) > scan.max_hits:
            print(f"    ... {len(reports) - scan.max_hits} more (all of them in --json)")
    for a in scan.allows:
        if a.used == 0:
            print(f"  NOTE unused allowlist entry: rule={a.rule} path={a.path_glob}")
    if json_path:
        out = {
            "root": str(scan.root),
            "files": scan.files,
            "hits": len(scan.hits),
            "allowlisted": scan.suppressed,
            "rules": {
                r: {"hits": len(v), "files": sorted({h.path for h in v}),
                    "per_file": {f: sum(1 for h in v if h.path == f) for f in sorted({h.path for h in v})},
                    "sample": [{"path": h.path, "line": h.line, "text": mask(r, h.text)[:200]}
                               for h in v[:200]]}
                for r, v in by_rule.items()
            },
            "report_only": {
                rule: [{"path": h.path, "line": h.line, "text": h.text[:300]} for h in scan.reports if h.rule == rule]
                for rule in sorted(REPORT_ONLY_RULES)
            },
        }
        Path(json_path).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if scan.hits:
        print("SCAN_FAIL")
        return 1
    print("SCAN_OK")
    return 0


# ---------------------------------------------------------------- self-test

APACHE_STUB = "Apache License\nVersion 2.0, January 2004\n"


def print_quiet(scan: Scan) -> int:
    """print_result's exit code, without its output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return print_result(scan, None)


def self_test() -> int:
    ok = True

    def check(label: str, cond: bool) -> None:
        nonlocal ok
        print(f"  SELFTEST {'ok  ' if cond else 'FAIL'} {label}")
        ok &= cond

    def fixture(td: Path, files: dict[str, bytes | str]) -> Path:
        root = td / "tree"
        for rel, body in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(body, str):
                p.write_text(body, encoding="utf-8")
            else:
                p.write_bytes(body)
        return root

    good_cargo = ('[workspace]\nmembers = ["a"]\n[workspace.package]\n'
                  f'license = "{RELEASE_LICENSE}"\nrepository = "{RELEASE_REPOSITORY}"\n')
    good_pkg = '[package]\nname = "a"\nlicense.workspace = true\nrepository.workspace = true\n'
    clean = {"LICENSE": APACHE_STUB, "Cargo.toml": good_cargo, "a/Cargo.toml": good_pkg,
             "a/src/lib.rs": 'pub fn f() -> &\'static str { "listen on 127.0.0.1" }\n',
             "docs/en/x.md": "Use /path/to/weights.\n", "a/tiny.bin": b"\x00\x01\x02"}
    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), clean)
        s = run_scan(root, [], [], 5)
        check("clean tree passes", not s.hits)

    key_header = "-----BEGIN OPENSSH " + "PRIVATE KEY-----"
    fmt = UNSUPPORTED_FORMATS[0]
    negatives = {
        "unsupported-format": ("a/src/fmt.rs", f"mod {fmt}_loader;\n"),
        "secret": ("a/k.txt", key_header + "\n"),
        "home-path": ("a/src/p.rs", 'const P: &str = "/ho' + 'me/someone/w";\n'),
        "home-path (WSL)": ("a/src/w.rs", 'const W: &str = "/mnt/c/Us' + 'ers/someone/w";\n'),
        "home-path (Windows)": ("a/src/v.txt", "path C:" + chr(92) + "Us" + "ers" + chr(92) + "someone" + chr(92) + "w\n"),
        "ip-address": ("a/src/ip.rs", 'const H: &str = "10.1.2' + '.3";\n'),
        "cjk-code": ("a/src/c.rs", "// \u4e2d\u6587\n"),
        "cjk-text": ("docs/en/c.md", "\u4e2d\u6587\n"),
        "binary-large": ("a/big.bin", b"\x00" * (MIB + 1)),
        "binary-prebuilt": ("a/lib/libx.a", b"!<arch>\n"),
    }
    for rule, (rel, body) in negatives.items():
        with tempfile.TemporaryDirectory() as td:
            root = fixture(Path(td), {**clean, rel: body})
            s = run_scan(root, [], [], 5)
            check(f"negative {rule} caught", any(h.rule == rule.split(" (")[0] for h in s.hits))

    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), {**clean,
                                  "a/src/inc.rs": 'const A: &str = include_str!(\n    "../data/ok.txt");\n'
                                                  'const B: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), '
                                                  '"/data/ok.txt"));\n'
                                                  'const C: &str = include_str!("../../../scripts/gone.json");\n'
                                                  '/// `include_bytes!("../doc-only.toml")` in a doc comment\n',
                                  "a/data/ok.txt": "x\n"})
        s = run_scan(root, [], [], 5)
        hits = [h for h in s.hits if h.rule == "dangling-include"]
        check("dangling include caught, present ones accepted",
              len(hits) == 1 and hits[0].text.endswith("gone.json") and hits[0].line == 4)
    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), {**clean, "a/Cargo.toml": '[package]\nname = "a"\nlicense = "MIT"\n'})
        s = run_scan(root, [], [], 5)
        check("negative license-meta caught (MIT, no repository)",
              sum(h.rule == "license-meta" for h in s.hits) == 2)
    with tempfile.TemporaryDirectory() as td:
        files = dict(clean)
        files.pop("LICENSE")
        root = fixture(Path(td), files)
        s = run_scan(root, [], [], 5)
        check("negative missing LICENSE caught", any(h.rule == "license-meta" for h in s.hits))

    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), {**clean, "a/src/h.rs": "// built on hostx7 behind proxy :8123\n"})
        terms_file = Path(td) / "private.toml"
        terms_file.write_text('[[term]]\nrule = "hostname"\nliteral = "hostx7"\n'
                              '[[term]]\nrule = "proxy-port"\nregex = "(?<![0-9])8123(?![0-9])"\n')
        s = run_scan(root, [], load_private_rules(terms_file), 5)
        check("private literal caught", any(h.rule == "hostname" for h in s.hits))
        check("private regex caught", any(h.rule == "proxy-port" for h in s.hits))

    # A rule with requires_path waits for its tree: the old project name fails only in the renamed tree.
    with tempfile.TemporaryDirectory() as td:
        rules = Path(td) / "former.toml"
        rules.write_text('[[term]]\nrule = "former-name"\nregex = "oldn[a]me"\nrequires_path = "crates/newname"\n')
        before = fixture(Path(td) / "b", {**clean, "a/src/n.rs": "// oldname here\n"})
        after = fixture(Path(td) / "a", {**clean, "a/src/n.rs": "// oldname here\n", "crates/newname/x.rs": "\n"})
        check("requires_path: the term waits while the path is absent",
              not any(h.rule == "former-name" for h in run_scan(before, [], load_private_rules(rules), 5).hits))
        check("requires_path: the term applies once the path exists",
              any(h.rule == "former-name" for h in run_scan(after, [], load_private_rules(rules), 5).hits))

    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), {**clean, "vendor/x/t.c": 'char *h = "192.168.0' + '.1";\n'})
        al = Path(td) / "allow.toml"
        al.write_text('[[allow]]\nrule = "ip-address"\npath = "vendor/"\nmatch = "^192\\\\.168\\\\."\n'
                      'reason = "test"\n[[allow]]\nrule = "home-path"\npath = "nothing/"\nreason = "stale"\n')
        allows = load_allowlist(al)
        s = run_scan(root, allows, [], 5)
        check("allowlist suppresses matching hit", not s.hits and s.suppressed == 1)
        check("unused allowlist entry detected", allows[1].used == 0)

    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "r"
        repo.mkdir()
        run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
        run("init", "-q", ".")
        run("-c", "user.name=x", "-c", "user.email=person@corp.example", "commit", "-q",
            "--allow-empty", "-m", "x")
        root = fixture(Path(td), {**clean, "a/src/m.rs": "// contact person@corp.example\n"})
        s = run_scan(root, [], author_terms(repo), 5)
        check("author e-mail caught", any(h.rule == "author-email" for h in s.hits))

    with tempfile.TemporaryDirectory() as td:
        root = fixture(Path(td), {**clean, "a/k.toml": 'version = "13.1.1.3"\nurl = "x/nvidia_cublas-13.1.1.3-py3.whl"\n',
                                  "a/m.cuh": "// PTX ISA \u00a79.7.13.15\n"})
        s = run_scan(root, [], [], 5)
        check("version numbers and section references are not addresses",
              not any(h.rule == "ip-address" for h in s.hits))
    with tempfile.TemporaryDirectory() as td:
        # Raw pixel bytes: no NUL, not UTF-8, decode to CJK-looking mojibake.
        pixels = bytes(range(1, 256)) * 8 + "\u4e2d".encode("utf-8")[:2] * 50
        root = fixture(Path(td), {**clean, "a/tests/fixtures/img.src": pixels,
                                  "a/tests/fixtures/img.pil": "\u4e2d".encode("utf-16-le") * 40,
                                  "a/home.txt": ("x /ho" + "me/someone/y ").encode("latin-1") + b"\xe9\n",
                                  ".gitattributes": "*.pil binary\n"})
        s = run_scan(root, [], [], 5)
        check("non-UTF-8 and binary-attributed data are not CJK hits",
              not any(h.rule.startswith("cjk") for h in s.hits))
        check("privacy rules still apply to non-UTF-8 text",
              any(h.rule == "home-path" and h.path == "a/home.txt" for h in s.hits))
    with tempfile.TemporaryDirectory() as td:
        import gzip
        gz = gzip.compress(('{"out": "see /ho' + 'me/someone/x"}\n').encode())
        root = fixture(Path(td), {**clean, "a/base.json.gz": gz, "a/blob.gz": gzip.compress(b"\x00\x01" * 50)})
        s = run_scan(root, [], [], 5)
        check("text inside a .gz file is scanned",
              any(h.rule == "home-path" and h.path == "a/base.json.gz" for h in s.hits))
        check("binary content of a .gz file is not scanned as text",
              not any(h.path == "a/blob.gz" for h in s.hits))
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "r"
        repo.mkdir()
        run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
        run("init", "-q", ".")
        # Fixed dates make the commit id fixed: a random id whose 8- or 9-digit
        # prefix has no letter is a plain number to the scan, and the test failed.
        env = {**os.environ, "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z"}
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=x", "-c", "user.email=x@example.invalid",
                        "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"],
                       check=True, capture_output=True, text=True, env=env)
        head = run("rev-parse", "HEAD").stdout.strip()
        assert not head[:8].isdigit(), head
        other = "".join("0123456789abcdef"[(int(c, 16) + 1) % 16] for c in head)
        root = fixture(Path(td), {**clean,
                                  "docs/en/r.md": f"Fixed in {head[:9]}.\nUpstream pin {other}.\n",
                                  "a/src/r.rs": f"// see {head}\nconst N: u64 = 12345678;\n",
                                  "a/src/k.rs": f"// kept {head[:8]}\n"})
        al = Path(td) / "allow.toml"
        al.write_text('[[allow]]\nrule = "commit-ref"\npath = "a/src/k.rs"\nreason = "test"\n')
        s = run_scan(root, load_allowlist(al), [], 5, repo)
        check("internal commit references reported, upstream pins and numbers not",
              sorted((h.path, h.line) for h in s.reports) == [("a/src/r.rs", 1), ("docs/en/r.md", 1)])
        check("commit-ref is report-only and allowlistable", not s.hits and s.suppressed == 1)
        s = run_scan(root, [], [], 5)
        check("commit-ref is off without --commits-from", not s.reports)
    with tempfile.TemporaryDirectory() as td:
        # Names spelled in two parts so that this file does not report itself.
        c, pl = "CON" + "TRACT", "PL" + "AN"
        root = fixture(Path(td), {**clean,
                                  "a/src/d.rs": f"// see {c}-OSS-C5 section 2\n// {pl}-x-y.md.\n",
                                  f"docs/en/{c}-SHIPPED.md": "x\n",
                                  "a/src/e.rs": f"// format: {c}-SHIPPED\nlet RESULT-1 = 0;\n"
                                                f"log(\"MLA-{c}-VECTORS\");\n",
                                  "a/src/f.rs": f"// see {c} C1 section 2\n// {pl} 3 items\n",
                                  "a/src/g.rs": "// see docs/x/" + "DE" + "S-a.md and docs/en/" + c + "-SHIPPED.md\n"
                                                "// guide: docs/z/howto.md\n"
                                                "// (docs/w, round-6) and docs/en.\n"})
        s = run_scan(root, [], [], 5)
        got = sorted((h.path, h.line, h.text.split(":", 1)[0]) for h in s.hits if h.rule == "doc-ref")
        check("internal documents reported, shipped ones and other words not",
              got == [("a/src/d.rs", 1, f"{c}-OSS-C5"), ("a/src/d.rs", 2, f"{pl}-x-y.md"),
                      ("a/src/f.rs", 1, f"{c} C1"), ("a/src/g.rs", 1, "DE" + "S-a.md"),
                      ("a/src/g.rs", 2, "docs/z/howto.md"), ("a/src/g.rs", 3, "docs/w")])
        check("doc-ref fails the scan", not s.reports and print_quiet(s) == 1)
        al = Path(td) / "allow.toml"
        al.write_text('[[allow]]\nrule = "doc-ref"\npath = "a/src/*.rs"\nreason = "test"\n')
        s = run_scan(root, load_allowlist(al), [], 5)
        check("doc-ref hits can be allowlisted",
              not any(h.rule == "doc-ref" for h in s.hits) and s.suppressed == 6)
    with tempfile.TemporaryDirectory() as td:
        sec = "\u00a7"
        root = fixture(Path(td), {**clean,
                                  "a/src/s.rs": ("// spec section 3.1 table\n// (C2 section 3.2)\n// K-1 card A5b\n"
                                                 f"// census {sec}9.1\n// see sections 4.5 and 4.7\n"
                                                 f"// mbarrier (PTX ISA {sec}9.7.13)\n// section headers\nlet x = 3.1;\n"),
                                  "docs/en/g.md": "See section 2.1 below.\n",
                                  "LICENSES/x.txt": "under Section 1.3.1.\n"})
        s = run_scan(root, [], [], 5)
        got = sorted((h.path, h.line) for h in s.hits if h.rule == "section-ref")
        check("internal section numbers reported; external specs, docs/en, licenses not",
              got == [("a/src/s.rs", n) for n in (1, 2, 3, 4, 5)])
        check("section-ref fails the scan", not s.reports and print_quiet(s) == 1)
    with tempfile.TemporaryDirectory() as td:
        # Built from parts so that this file does not report itself.
        see, per, note, card = "se" + "e ", "pe" + "r ", "design no" + "te ", "car" + "d "
        root = fixture(Path(td), {**clean,
                                  "a/src/b.rs": (f"// {see}4b.4 for the layout\n// {per}H.5\n// {note}5.3 says\n"
                                                 f"// {card}18.19\n// flashinfer 0.7.4\n// table 2.1\n"
                                                 f"// {see}v1.2\n// {see}e.g. this\n"
                                                 f"// {per}1.5 ms / {note}11.6 us\n// {see}2.5 %, {card}1.3 GiB, {per}4.0x\n"
                                                 f"// {see}3.5 \u00b5s\n// {see}6.2 shows\n"),
                                  "docs/en/b.md": f"{see}4.2 below.\n"})
        s = run_scan(root, [], [], 5)
        got = sorted((h.path, h.line) for h in s.reports if h.rule == "section-bare")
        check("section numbers without the word section reported after a document word; versions and "
              "numbers with a unit (1.5 ms, 2.5 %, 1.3 GiB, 4.0x) not",
              got == [("a/src/b.rs", n) for n in (1, 2, 3, 4, 12)])
        check("section-bare does not fail the scan",
              not any(h.rule == "section-bare" for h in s.hits) and print_quiet(s) == 0)
    with tempfile.TemporaryDirectory() as td:
        # decision-ref, contract-ref, work-item. Built from parts so that this file does not report itself.
        rul, dec, mgt, co = "rul" + "ing", "deci" + "sion", "manage" + "ment", "coordi" + "nator"
        root = fixture(Path(td), {**clean,
                                  "a/src/d.rs": (f"// on by default (user {dec} 2026-11-22)\n"
                                                 f"// kept for P5 ({mgt} 2026-11-25): the MTP layer\n"
                                                 f"// off ({co} 11-28: the first release only queues)\n"
                                                 f"// Discipline (parent {rul} 2026-10-11): print it\n"
                                                 f"// the served default; the user's {rul} (a)\n"
                                                 f"// {rul.capitalize()} #2 fixed the shape\n"
                                                 f"// per the {co}, both sides\n"
                                                 f"// the user's request goes to the queue\n"
                                                 f"// any value is the user's choice: nothing is added\n"
                                                 f"// memory {mgt} of the pool\n"
                                                 f"// the request {co} thread hands it on\n"
                                                 f"// {rul} out a race\n"
                                                 f"// the FP8 KV {rul} keeps k_scale\n"),
                                  "testkit/baselines/m/hw/artifacts/e/o.json": f'{{"a": "{mgt} {dec}s matter"}}\n',
                                  "a/src/c.rs": ("/// How a request ended (C2 `Finish`).\n"
                                                 "//! with one-hot drafts (C2 as amended);\n"
                                                 "/// the C2 image hook decodes it\n"
                                                 "description = \"backend (OSS C2)\"\n"
                                                 "asm(\"mma ... {C0, C1, C2, C3}\");\n"
                                                 "// the C4 layers and C128 layers alternate\n"
                                                 "float C0 = acc[0] * C1;\n"
                                                 "static_assert(K % C0 == 0);\n"),
                                  "a/src/w.rs": ("// R2 E-19b: the command after a chained prefill\n"
                                                 "// R11-5 measured 12,463\n// P6-W4 restores the pre-P6 path\n"
                                                 "// tap K-1 = current token\n// FP8 E4M3 and 1e-5\n"
                                                 "// the walk 0..S-1 and (M-1) * H and t[M-1]\n"
                                                 "let m = \"logits_deferred=P6-W5\";\n")})
        al = Path(td) / "allow.toml"
        al.write_text('[[allow]]\nrule = "work-item"\npath = "a/src/w.rs"\nmatch = "logits_deferred=P6-W5"\n'
                      'reason = "the marker string"\n')
        s = run_scan(root, load_allowlist(al), [], 5, decision_ref=True)
        got = lambda rule: sorted((h.path, h.line) for h in s.hits + s.reports if h.rule == rule)
        check("decision-ref: a user, management, coordinator or parent ruling or decision is reported; "
              "the user's request or choice, memory management, a coordinator thread, ruling out, a "
              "recorded output are not",
              got("decision-ref") == [("a/src/d.rs", n) for n in range(1, 8)])
        check("decision-ref fails the scan", any(h.rule == "decision-ref" for h in s.hits))
        check("ruling-bare: a ruling with nobody named is reported only; ruling out is not",
              got("ruling-bare") == [("a/src/d.rs", 13)]
              and not any(h.rule == "ruling-bare" for h in s.hits))
        check("contract-ref: C0-C7 cited as a contract is reported; registers, fragments, layer types and "
              "constants are not",
              got("contract-ref") == [("a/src/c.rs", n) for n in (1, 2, 3, 4)])
        check("work-item: internal work-item ids reported; K-1, E4M3, 1e-5, arithmetic (0..S-1, M-1) and an "
              "allowlisted marker not",
              got("work-item") == [("a/src/w.rs", n) for n in (1, 2, 3)])
        check("contract-ref and work-item do not fail the scan",
              not any(h.rule in ("contract-ref", "work-item") for h in s.hits))
        s = run_scan(root, [], [], 5)
        check("decision-ref is off without --decision-ref", not any(h.rule == "decision-ref" for h in s.hits))
    with tempfile.TemporaryDirectory() as td:
        # ds-var. The prefix is built from parts so that a search of this file finds no variable.
        d = "D" + "S_"
        root = fixture(Path(td), {
            "docs/en/build.md": (f"Set `{d}NO_CUDA=1` to skip CUDA.\n"
                                 f"`IG_NO_CUDA=1` and `{d}B200_GPU_IDS` and `{d[:2]}41F_X` and `D41F_Y`.\n"
                                 f"export {d}NVCC=/usr/local/cuda/bin/nvcc ${{{d}CUDA_ARCH}}\n"),
            "Dockerfile": f"ARG {d}CUDA_ARCH\nARG IG_CUDA_ARCH\n",
            ".github/workflows/ci.yml": f"env:\n  {d}NO_CUDA: '1'\n",
            "scripts/build/check.py": f'os.environ.get("{d}KERNELS")\n',
            "models/a/src/k.h": f"#define {d}LT_OK 0\n",
            "crates/x/src/lib.rs": f'std::env::var("{d}OLD")\n',
        })
        s = run_scan(root, [], [], 5)
        got = sorted((h.path, h.line) for h in s.hits + s.reports if h.rule == "ds-var")
        check("ds-var: a DS_ variable in docs/en, the Dockerfile, CI and scripts/build is reported; IG_, "
              "DS_B200_, DS41F_, D41F_ and code outside those files are not",
              got == [(".github/workflows/ci.yml", 2), ("Dockerfile", 1), ("docs/en/build.md", 1),
                      ("docs/en/build.md", 3), ("docs/en/build.md", 3), ("scripts/build/check.py", 1)])
        check("ds-var: two variables on one line are two reports",
              sum(1 for h in s.hits if h.rule == "ds-var" and h.path == "docs/en/build.md" and h.line == 3) == 2)
        check("ds-var fails the scan", any(h.rule == "ds-var" for h in s.hits))
    with tempfile.TemporaryDirectory() as td:
        # section-wide. Built from parts so that this file does not report itself.
        sec, Sec, sign = "sect" + "ion", "Sect" + "ion", "\u00a7"
        lic_text = f"as defined by {Sec}s 1 through 9 of this document.\n"
        lic_sha = hashlib.sha256(lic_text.encode()).hexdigest()
        root = fixture(Path(td), {**clean,
                                  "a/src/x.rs": (f"// {Sec} 27 of the round-2 plan\n// (K3 {sec} 7)\n"
                                                 f"// audit {sec} 17 item 4\n// (split doc, {sec}\n// 6). More\n"
                                                 f"// sec. 4 of it\n// see {sign}2.1\n"
                                                 f"// each {sec} 16-byte aligned\n// in 4 {sec}s\n"
                                                 f"// mbarrier (PTX ISA {sign}9.7.13)\n"
                                                 f"// the Apache License 2.0,\n// {sec} 4(d)\n"),
                                  "a/doc.md": f"past the reasoning {sec}.\n6. **Over budget**\n",
                                  "a/README.md": (f"The Tencent Hy License 1.0 adds terms\n"
                                                  f"in {sec} 10 for model-as-a-service use.\n"),
                                  "LICENSES/x.LICENSE": lic_text,
                                  "LICENSES/SOURCES.md": f"| `x.LICENSE` | x | 1 | u | `{lic_sha}` |\n",
                                  "a/vendor/x/LICENSE": lic_text,
                                  "a/notes-LICENSE.md": f"see {sec} 4 of the plan\n",
                                  "a/src/y.rs": (f"// the Apache License 2.0,\nlet x = 1;\n// {sec} 4(d)\nlet y = 2;\n"
                                                 f"// the Apache License 2.0,\n\n// {sec} 4(d)\n\n"
                                                 f"/* the PTX ISA,\n * {sec} 9.7 */\n"),
                                  "testkit/baselines/m/hw/artifacts/e/out.json": f'{{"text": "{Sec} 3: The Spine"}}\n'})
        want_internal = ([("a/src/x.rs", n) for n in (1, 2, 3, 4, 6, 7)]
                         + [("a/src/y.rs", 3), ("a/src/y.rs", 7), ("a/notes-LICENSE.md", 1)])
        empty = Path(td) / "empty.toml"
        empty.write_text("")
        s = run_scan(root, [], [], 5, section_public=load_section_public(empty))
        red = sorted((h.path, h.line) for h in s.hits if h.rule == "section-wide")
        check("section-wide red: with no public documents every section number fails, also wrapped, "
              "except sizes and list items",
              red == sorted(want_internal + [("a/src/x.rs", 10), ("a/src/x.rs", 12), ("a/README.md", 2),
                                             ("LICENSES/x.LICENSE", 1), ("a/vendor/x/LICENSE", 1),
                                             ("a/src/y.rs", 10),
                                             ("testkit/baselines/m/hw/artifacts/e/out.json", 1)]) and print_quiet(s) == 1)
        s = run_scan(root, [], [], 5, section_public=load_section_public(HERE / "section-public.toml"))
        green = sorted((h.path, h.line) for h in s.hits if h.rule == "section-wide")
        check("section-wide green: the documents of section-public.toml pass (cited by name on the line "
              "or a neighbour of the same comment block, a listed license text or its verbatim copy citing its "
              "own sections, a recorded model output); internal ones, a neighbour across a code or blank line "
              "and an unlisted file named like a license still fail",
              green == sorted(want_internal))
        s = run_scan(root, [], [], 5)
        check("section-wide is off without --section-wide",
              not any(h.rule == "section-wide" for h in s.hits + s.reports))
    with tempfile.TemporaryDirectory() as td:
        # A reference wrapped by a line break. Built from parts so that this file does not report itself.
        see, card, plan, contract, sec = "se" + "e", "car" + "d", "pla" + "n", "contr" + "act", "sect" + "ion"
        root = fixture(Path(td), {**clean,
                                  "a/src/w.rs": (f"// the layout, {see}\n// 4b.4 for it\n"
                                                 f"// timing per {plan}\n// 1.5 ms later\n"
                                                 f"// a version\n// 1.2.3 here\n"
                                                 f"// something else\n// {see} 6.2 shows\n"
                                                 f"// a {card}\n// v1.2 build\n"
                                                 f"/// the last {card}\n\n// 3.1 x\n"),
                                  "a/w.py": (f'"""whose SASS differs: {card}\n18.20); and more\n"""\n'
                                             f"# as the {contract}\n# {sec} 9.2 says\n"
                                             f"# PTX ISA {sec}\n# 9.7.13 mbarrier\n# per the {contract}\n# {sec}s 9.3 and 9.4\n# the spe" + f"c\n# {sec} 3 table\n"
                                             f"# widths (the analysis' {sec}\n# 8 table): the delta\n")})
        s = run_scan(root, [], [], 5)
        got = sorted((h.path, h.line, h.rule) for h in s.hits + s.reports
                     if h.rule in ("section-ref", "section-bare"))
        check("a reference wrapped by a line break is reported on the lead word's line; units, versions, "
              "external specs and an unwrapped hit on the next line are not reported twice",
              got == [("a/src/w.rs", 1, "section-bare"), ("a/src/w.rs", 8, "section-bare"),
                      ("a/w.py", 1, "section-bare"), ("a/w.py", 5, "section-ref"),
                      ("a/w.py", 9, "section-ref"), ("a/w.py", 10, "section-ref"),
                      ("a/w.py", 12, "section-ref")])
    with tempfile.TemporaryDirectory() as td:
        # Built from parts so that this file does not report itself.
        jid = "2026" + "1123-085533-" + "5274"
        root = fixture(Path(td), {**clean,
                                  "a/src/j.rs": f"// measured in {jid}\n// 2026-11-23 08:55\n"
                                                f"// x{jid}\n// {jid}9\n",
                                  "a/src/k.rs": f"// kept {jid}\n"})
        al = Path(td) / "allow.toml"
        al.write_text('[[allow]]\nrule = "job-id"\npath = "a/src/k.rs"\nreason = "test"\n')
        s = run_scan(root, load_allowlist(al), [], 5)
        got = sorted((h.path, h.line) for h in s.reports if h.rule == "job-id")
        check("job ids reported, dates and longer words not", got == [("a/src/j.rs", 1)])
        check("job-id is report-only and allowlistable",
              s.suppressed == 1 and not s.hits and print_quiet(s) == 0)
        # Baseline provenance: the listed key paths are skipped, every other place is reported.
        # Each place gets its own id so that the expected lines follow from the text.
        ok_id, bad = jid[:-1] + "0", [jid[:-1] + d for d in "123"]
        base = {"entries": [{"provenance": {"job_ids": [ok_id], "jit_prewarm": [{"job": ok_id, "kernels": []}],
                                            "readings": [{"job": ok_id, "value": 1.5}],
                                            "note": f"two samples, see {bad[0]}", "recorded_from": bad[1]},
                             "replaces": {"job_ids": [ok_id]}, "job_ids": [bad[2]]}]}
        text = json.dumps(base, indent=1)
        root = fixture(Path(td) / "b", {**clean, "testkit/baselines/m/hw/perf.json": text,
                                        "testkit/other/perf.json": text})
        s = run_scan(root, [], [], 5)
        lines = text.splitlines()
        want = sorted(("testkit/baselines/m/hw/perf.json", n) for n, l in enumerate(lines, 1)
                      if any(b in l for b in bad))
        got = sorted((h.path, h.line) for h in s.reports
                     if h.rule == "job-id" and h.path.startswith("testkit/baselines/"))
        check("baseline provenance job ids skipped; prose fields and other key paths reported",
              got == want and len(want) == 3 and s.suppressed == 4)
        check("the same document outside testkit/baselines is reported in full",
              sum(h.path == "testkit/other/perf.json" for h in s.reports) == 7)
        check("json_string_values agrees with json.loads",
              [v for _, _, v in json_string_values(text)] == [ok_id, ok_id, ok_id, f"two samples, see {bad[0]}", bad[1], ok_id, bad[2]]
              and json_string_values("{bad") == [])
    check("secret masked in output", "***" in mask("secret", "token ghp_" + "a" * 36))
    print("SELFTEST: OK" if ok else "SELFTEST: FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--allowlist", default=str(HERE / "scan-allowlist.toml"))
    ap.add_argument("--private-rules", default=None)
    ap.add_argument("--authors-from", default=None)
    ap.add_argument("--commits-from", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--max-hits", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--section-wide", metavar="CONFIG", default=None,
                    help="also run the section-wide rule with this section-public.toml")
    ap.add_argument("--decision-ref", action="store_true",
                    help="also run the decision-ref rule (internal decision sources)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.dir:
        ap.error("DIR is required")
    root = Path(args.dir).resolve()
    if not root.is_dir():
        ap.error(f"not a directory: {root}")
    allows = load_allowlist(Path(args.allowlist) if args.allowlist else None)
    terms = load_private_rules(Path(args.private_rules) if args.private_rules else None)
    if args.authors_from:
        terms += author_terms(Path(args.authors_from))
    scan = run_scan(root, allows, terms, args.max_hits,
                    Path(args.commits_from) if args.commits_from else None,
                    load_section_public(Path(args.section_wide)) if args.section_wide else None,
                    args.decision_ref)
    return print_result(scan, args.json)


if __name__ == "__main__":
    sys.exit(main())
