#!/usr/bin/env bash
# scripts/check-code-english.sh -- enforce English-only CODE files (no CJK).
#
# Rule: every code file must be English-only.
# Comments, string literals and identifiers must not contain CJK characters.
# Documentation files (*.md, *.html) are exempt.
#
# Modes:
#   (default)      full scan; print backlog summary; exit 0
#   --strict       full scan; exit 1 if any CJK line exists
#   --diff [REF]   scan only ADDED lines vs REF (default origin/main) plus new
#                  untracked files; exit 1 on CJK
#   --list N       with full scan, print top N files (default 20)
#   --all          every file of the tree, not only code files, and kana and
#                  Hangul too: the rule for the public repository. Files that
#                  are not UTF-8 text are skipped (binary fixtures). Exempt by
#                  --exceptions FILE (default scripts/oss/english-exceptions.toml
#                  next to this script, if present): path globs with a reason,
#                  and blocks of a README between the lines
#                  <!-- non-english:begin --> and <!-- non-english:end -->.
#                  Exit 1 on any other non-English line.
#   --root DIR     tree to judge (default: this repository); with --all it need
#                  not be a git checkout (every file under DIR is read)
#   --self-check   prove in a throwaway repo that a new untracked CJK code file
#                  is rejected and the same fixture without CJK passes
#
# Exit codes: 0 = pass/report, 1 = violation (strict/diff/self-check), 2 = usage error.
set -uo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
MODE="report"
REF="origin/main"
TOPN=20
ROOT_ARG=""
EXCEPTIONS="$(cd "$(dirname "$0")" && pwd)/oss/english-exceptions.toml"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --strict) MODE="strict"; shift ;;
    --diff) MODE="diff"; if [[ $# -gt 1 && "$2" != -* ]]; then REF="$2"; shift; fi; shift ;;
    --list) TOPN="${2:-20}"; shift 2 ;;
    --self-check) MODE="selfcheck"; shift ;;
    --all) MODE="all"; shift ;;
    --root) ROOT_ARG="$2"; shift 2 ;;
    --exceptions) EXCEPTIONS="$2"; shift 2 ;;
    -h|--help) sed -n '1,27p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# Self-check: a constructive negative for the untracked-file blind spot. It runs
# this same script against a throwaway git repo in a temp directory, so the CJK
# fixtures live outside the judged tree and can never trip this repo's own gate.
if [[ "$MODE" == "selfcheck" ]]; then
  SELF_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  TMP_REPO="$(mktemp -d)"
  RC_ALL=0
  # run_case <label> <expected_rc> <expected_result_token> [expected_path]
  run_case() {
    local label="$1" want_rc="$2" want_tok="$3" want_path="${4:-}" out rc
    out="$(cd "$TMP_REPO" && bash "$SELF_PATH" --diff HEAD 2>&1)"; rc=$?
    if [ "$rc" -eq "$want_rc" ] \
       && printf '%s\n' "$out" | grep -q "result: $want_tok" \
       && { [ -z "$want_path" ] || printf '%s\n' "$out" | grep -q -- "$want_path"; }; then
      printf '  SELFCHECK ok   (%s)\n' "$label"
    else
      printf '  SELFCHECK FAIL (%s): rc=%s expected_rc=%s expected=%s\n' \
        "$label" "$rc" "$want_rc" "$want_tok"
      printf '%s\n' "$out" | sed 's/^/    /'
      RC_ALL=1
    fi
  }

  (
    cd "$TMP_REPO" || exit 1
    git init -q . || exit 1
    git config user.email selftest@example.invalid
    git config user.name selftest
    printf 'fn base() {}\n' > base.rs
    git add base.rs
    git -c core.hooksPath=/dev/null commit -q -m base
  ) || { echo "SELFCHECK FAIL (setup): temp repo init failed"; rm -rf "$TMP_REPO"; exit 1; }

  # Case 1: the fixed blind spot. A brand-new, still-untracked code file with a
  # CJK string must be rejected (the old script printed CODE_ENGLISH_OK here).
  printf 'fn main() { let s = "\xe4\xb8\xad\xe6\x96\x87"; }\n' > "$TMP_REPO/new_untracked.rs"
  run_case "untracked-new-file-with-cjk" 1 CODE_ENGLISH_FAIL "new_untracked.rs"
  # Case 2: the same fixture with the CJK removed must pass.
  printf 'fn main() { let s = "clean"; }\n' > "$TMP_REPO/new_untracked.rs"
  run_case "untracked-new-file-without-cjk" 0 CODE_ENGLISH_OK
  # Case 3: an untracked binary code file is skipped (NUL byte plus CJK bytes).
  printf '\x00\xe4\xb8\xad\xe6\x96\x87\n' > "$TMP_REPO/new_binary.rs"
  run_case "untracked-binary-skipped" 0 CODE_ENGLISH_OK
  # Case 4: an untracked path outside the judged extensions stays out of scope.
  printf '# \xe4\xb8\xad\xe6\x96\x87\n' > "$TMP_REPO/new_doc.md"
  run_case "untracked-non-code-skipped" 0 CODE_ENGLISH_OK
  # Case 5: a non-UTF8 untracked code file must not crash and has no CJK line.
  printf 'fn f() { let s = "\xff\xfe"; }\n' > "$TMP_REPO/non_utf8.rs"
  run_case "untracked-non-utf8-replaced" 0 CODE_ENGLISH_OK
  # Case 6: a tracked modified file with CJK is still rejected (no regression).
  printf 'fn base() {} // \xe4\xb8\xad\xe6\x96\x87\n' > "$TMP_REPO/base.rs"
  run_case "tracked-modified-with-cjk" 1 CODE_ENGLISH_FAIL
  # Case 7: a tracked modified file whose added line holds non-UTF8 bytes must
  # not crash the diff reader, and the CJK on a sibling added line still counts.
  printf 'fn base() {}\nfn g() { let s = "\xff\xfe"; }\n' > "$TMP_REPO/base.rs"
  run_case "tracked-non-utf8-diff" 0 CODE_ENGLISH_OK
  printf 'fn base() {}\nfn g() { let s = "\xff\xfe"; } // \xe4\xb8\xad\n' > "$TMP_REPO/base.rs"
  run_case "tracked-non-utf8-diff-with-cjk" 1 CODE_ENGLISH_FAIL "base.rs"
  # Case 8: revert the tracked line; the remaining untracked fixtures are all
  # clean or out of scope, so the tree passes as a whole.
  ( cd "$TMP_REPO" && git checkout -- base.rs )
  run_case "clean-tree-passes" 0 CODE_ENGLISH_OK
  # Case 9: a ref that does not exist (the default origin/main in a repo with
  # no remote) is a usage error with a message, not a crash.
  out="$(cd "$TMP_REPO" && bash "$SELF_PATH" --diff 2>&1)"; rc=$?
  if [ "$rc" -eq 2 ] && printf '%s\n' "$out" | grep -q "is not a commit here" \
     && ! printf '%s\n' "$out" | grep -q Traceback; then
    printf '  SELFCHECK ok   (missing-default-ref)\n'
  else
    printf '  SELFCHECK FAIL (missing-default-ref): rc=%s\n' "$rc"
    printf '%s\n' "$out" | sed 's/^/    /'
    RC_ALL=1
  fi

  rm -rf "$TMP_REPO"
  if [ "$RC_ALL" -ne 0 ]; then echo "SELFCHECK: FAIL"; exit 1; fi
  echo "SELFCHECK: OK"
  exit 0
fi

[ -z "$ROOT_ARG" ] || REPO_ROOT="$(cd "$ROOT_ARG" && pwd)"

if [[ "$MODE" == "all" ]]; then
python3 - "$REPO_ROOT" "$EXCEPTIONS" "$TOPN" <<'PY'
import fnmatch, os, re, sys, tomllib
root, exc_path, topn = sys.argv[1], sys.argv[2], int(sys.argv[3])
# CJK ideographs and punctuation, kana, Hangul, fullwidth forms.
NON_EN = re.compile("[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")
BEGIN, END = "<!-- non-english:begin -->", "<!-- non-english:end -->"
exc = []
if os.path.isfile(exc_path):
    with open(exc_path, "rb") as fh:
        exc = tomllib.load(fh).get("exempt", [])
for e in exc:
    if not e.get("reason"):
        print("check-code-english: exception %r has no reason" % e.get("path"), file=sys.stderr)
        sys.exit(2)

def glob_re(pat):
    out, i = "", 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out += "(?:.*/)?"; i += 3
        elif pat.startswith("**", i):
            out += ".*"; i += 2
        elif pat[i] == "*":
            out += "[^/]*"; i += 1
        elif pat[i] == "?":
            out += "[^/]"; i += 1
        else:
            out += re.escape(pat[i]); i += 1
    return re.compile(out + "$")

rules = [(glob_re(e["path"]), e) for e in exc]
used = [0] * len(rules)
per, tot, exempt_files, skipped = {}, 0, 0, 0
for dp, dn, fn in os.walk(root):
    dn[:] = [d for d in dn if d != ".git"]
    for f in fn:
        full = os.path.join(dp, f)
        rel = os.path.relpath(full, root)
        try:
            with open(full, "rb") as fh:
                data = fh.read()
            text = data.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            skipped += 1
            continue
        if "\x00" in text[:8192]:
            skipped += 1
            continue
        hit = next((k for k, (rx, _) in enumerate(rules) if rx.match(rel)), None)
        if hit is not None:
            if NON_EN.search(text):
                used[hit] += 1; exempt_files += 1
            continue
        n, block, lines = 0, False, []
        for ln, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if s == BEGIN:
                block = True; continue
            if s == END:
                block = False; continue
            if not block and NON_EN.search(line):
                n += 1; lines.append((ln, s[:120]))
        if n:
            per[rel] = lines; tot += n
print("CHECK-CODE-ENGLISH all files: files_with_non_english=%d lines=%d exempt_files=%d binary_skipped=%d"
      % (len(per), tot, exempt_files, skipped))
for rel, lines in sorted(per.items())[:topn]:
    for ln, s in lines[:3]:
        print("  HIT %s:%d: %s" % (rel, ln, s))
for k, (rx, e) in enumerate(rules):
    if not used[k]:
        print("  NOTE exception matches no non-English file: %s" % e["path"])
if tot:
    print("result: CODE_ENGLISH_FAIL")
    sys.exit(1)
print("result: CODE_ENGLISH_OK")
sys.exit(0)
PY
exit $?
fi

python3 - "$REPO_ROOT" "$MODE" "$REF" "$TOPN" <<'PY'
import os, re, subprocess, sys
root, mode, ref, topn = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
EXT = (".rs", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".py", ".sh", ".toml", ".mjs", ".js", ".ts")
CJK = re.compile("[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

def tracked_code_files():
    out = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True).stdout
    return [f for f in out.split() if f.endswith(EXT)]

if mode == "diff":
    # core.quotePath=false keeps non-ASCII paths unquoted; the parser below also
    # unquotes defensively (git still quotes paths containing special characters,
    # e.g. spaces), so a doc named in CJK can never be mistaken for a code file.
    # An unknown ref (no origin remote in a fresh checkout, a typo) must be a
    # usage error with a clear message, not a traceback or an empty "OK" diff.
    probe = subprocess.run(["git", "-C", root, "rev-parse", "--verify", "--quiet",
                            ref + "^{commit}"], capture_output=True)
    if probe.returncode != 0:
        print("check-code-english: --diff ref %r is not a commit here; pass one "
              "explicitly, e.g. --diff HEAD or --diff <integration head>" % ref,
              file=sys.stderr)
        sys.exit(2)
    # Read the diff as bytes: added lines may carry non-UTF8 bytes (fixtures,
    # Latin-1 sources), which a text-mode read turned into a UnicodeDecodeError.
    # Paths keep their exact bytes via surrogateescape; content uses "replace",
    # which leaves every valid UTF-8 CJK character detectable.
    r = subprocess.run(["git", "-C", root, "-c", "core.quotePath=false",
                        "diff", "--unified=0", "--no-color", ref],
                       capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        print("check-code-english: git diff %s failed (rc=%d)" % (ref, r.returncode),
              file=sys.stderr)
        sys.exit(2)
    cur = None; bad = []; added = 0
    for raw in r.stdout.split(b"\n"):
        line = (raw.decode("utf-8", "surrogateescape") if raw.startswith(b"+++ ")
                else raw.decode("utf-8", "replace"))
        if line.startswith("+++ "):
            p = line[4:].strip()
            if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
                p = p[1:-1]
            cur = p[2:] if p.startswith("b/") else p
        elif line.startswith("+") and not line.startswith("+++"):
            if cur and cur.endswith(EXT):
                added += 1
                if CJK.search(line[1:]):
                    bad.append((cur, line[1:].strip()[:160]))
    # `git diff` never lists untracked files, so a brand-new code file used to
    # be invisible here (observed 2026-09-30: a new test file with a CJK string
    # still printed CODE_ENGLISH_OK). Judge them with the same EXT filter as the
    # diff pass; --exclude-standard keeps gitignored trees (target/, .tmp-ref/
    # caches, vendored blobs) out of the judged set exactly as tracking does.
    others = subprocess.run(["git", "-C", root, "ls-files", "--others",
                             "--exclude-standard", "-z"],
                            capture_output=True).stdout
    for raw in others.split(b"\x00"):
        if not raw:
            continue
        f = raw.decode("utf-8", "surrogateescape")
        if not f.endswith(EXT):
            continue
        path = os.path.join(root, f)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as fh:
                # Same skip git applies in the diff pass: a NUL byte in the
                # first block means binary, and binary carries no source lines.
                if b"\x00" in fh.read(8192):
                    continue
            # Stream instead of read(): large files stay out of memory, and
            # errors="replace" mirrors the full-scan reader, so a non-UTF8 byte
            # can never raise.
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    added += 1
                    if CJK.search(line):
                        bad.append((f, line.strip()[:160]))
        except OSError:
            continue
    print("CHECK-CODE-ENGLISH diff ref=%s added_code_lines=%d cjk_hits=%d" % (ref, added, len(bad)))
    for f, l in bad[:50]:
        print("  HIT %s: %s" % (f, l))
    if bad:
        print("result: CODE_ENGLISH_FAIL")
        sys.exit(1)
    print("result: CODE_ENGLISH_OK")
    sys.exit(0)

per = {}
tot = 0
for f in tracked_code_files():
    try:
        txt = open(root + "/" + f, encoding="utf-8", errors="replace").read()
    except Exception:
        continue
    n = sum(1 for l in txt.splitlines() if CJK.search(l))
    if n:
        per[f] = n; tot += n
print("CHECK-CODE-ENGLISH full scan: files_with_cjk=%d cjk_lines=%d" % (len(per), tot))
for f, n in sorted(per.items(), key=lambda kv: -kv[1])[:topn]:
    print("  %6d  %s" % (n, f))
if mode == "strict":
    if tot:
        print("result: CODE_ENGLISH_FAIL (backlog=%d lines in %d files)" % (tot, len(per)))
        sys.exit(1)
    print("result: CODE_ENGLISH_OK")
    sys.exit(0)
print("result: CODE_ENGLISH_REPORT (backlog recorded; new/changed lines gated by --diff)")
sys.exit(0)
PY
