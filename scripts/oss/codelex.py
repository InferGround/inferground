#!/usr/bin/env python3
"""Minimal lexer that splits source text into code, comment and string spans.

Only what the CJK cleanup needs: find where each character sits (comment,
string literal or code) and rebuild a file's code with comments removed.
Languages: C-family (Rust, C, C++, CUDA, JavaScript, TypeScript), Python,
shell and TOML, chosen by file extension.

A span is (kind, start, end) over the original text, kind in
{"code", "comment", "string"}. Spans cover the text without gaps.
"""

from __future__ import annotations

import re

C_FAMILY = (".rs", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".js", ".mjs", ".ts")
HASH_FAMILY_PY = (".py",)
HASH_FAMILY_SH = (".sh",)
HASH_FAMILY_TOML = (".toml",)
CODE_EXT = C_FAMILY + HASH_FAMILY_PY + HASH_FAMILY_SH + HASH_FAMILY_TOML


def lang_of(path: str) -> str | None:
    if path.endswith(C_FAMILY):
        return "rust" if path.endswith(".rs") else "c"
    if path.endswith(HASH_FAMILY_PY):
        return "python"
    if path.endswith(HASH_FAMILY_SH):
        return "shell"
    if path.endswith(HASH_FAMILY_TOML):
        return "toml"
    return None


class _Spans:
    def __init__(self) -> None:
        self.out: list[tuple[str, int, int]] = []

    def add(self, kind: str, a: int, b: int) -> None:
        if b <= a:
            return
        if self.out and self.out[-1][0] == kind and self.out[-1][2] == a:
            self.out[-1] = (kind, self.out[-1][1], b)
        else:
            self.out.append((kind, a, b))


def _quoted_end(t: str, i: int, quote: str, escapes: bool) -> int:
    """Index just past the closing quote; i points after the opening quote."""
    n = len(t)
    while i < n:
        c = t[i]
        if escapes and c == "\\":
            i += 2
            continue
        if c == quote:
            return i + 1
        i += 1
    return n


def _lex_c(t: str, rust: bool) -> list[tuple[str, int, int]]:
    s = _Spans()
    i, n, code_start = 0, len(t), 0
    raw_rust = re.compile(r'b?r(#*)"')
    raw_cpp = re.compile(r'(?:u8|u|U|L)?R"([^ ()\\\t\n]{0,16})\(')
    while i < n:
        c = t[i]
        if t.startswith("//", i):
            s.add("code", code_start, i)
            j = t.find("\n", i)
            j = n if j < 0 else j
            s.add("comment", i, j)
            i = code_start = j
            continue
        if t.startswith("/*", i):
            s.add("code", code_start, i)
            depth, j = 1, i + 2
            while j < n and depth:
                if rust and t.startswith("/*", j):
                    depth += 1
                    j += 2
                elif t.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            s.add("comment", i, j)
            i = code_start = j
            continue
        prev_ident = i > 0 and (t[i - 1].isalnum() or t[i - 1] == "_")
        if rust and not prev_ident and c in "rb":
            m = raw_rust.match(t, i)
            if m:
                s.add("code", code_start, i)
                close = '"' + m.group(1)
                j = t.find(close, m.end())
                j = n if j < 0 else j + len(close)
                s.add("string", i, j)
                i = code_start = j
                continue
        if not rust and not prev_ident and c in "uULR":
            m = raw_cpp.match(t, i)
            if m:
                s.add("code", code_start, i)
                close = ")" + m.group(1) + '"'
                j = t.find(close, m.end())
                j = n if j < 0 else j + len(close)
                s.add("string", i, j)
                i = code_start = j
                continue
        if c == '"':
            s.add("code", code_start, i)
            j = _quoted_end(t, i + 1, '"', True)
            s.add("string", i, j)
            i = code_start = j
            continue
        if c == "'":
            # Character literal, or a Rust lifetime / label ('a) which is code.
            if i + 1 < n and t[i + 1] == "\\":
                j = _quoted_end(t, i + 1, "'", True)
            elif i + 2 < n and t[i + 2] == "'":
                j = i + 3
            elif not rust:
                j = _quoted_end(t, i + 1, "'", True)
            else:
                i += 1
                continue
            s.add("code", code_start, i)
            s.add("string", i, j)
            i = code_start = j
            continue
        i += 1
    s.add("code", code_start, n)
    return s.out


def _lex_python(t: str) -> list[tuple[str, int, int]]:
    s = _Spans()
    i, n, code_start = 0, len(t), 0
    prefix = re.compile(r"(?i)(?:rb|br|fr|rf|r|b|u|f)?('''|\"\"\"|'|\")")
    while i < n:
        c = t[i]
        if c == "#":
            s.add("code", code_start, i)
            j = t.find("\n", i)
            j = n if j < 0 else j
            s.add("comment", i, j)
            i = code_start = j
            continue
        prev_ident = i > 0 and (t[i - 1].isalnum() or t[i - 1] == "_")
        m = None if prev_ident else prefix.match(t, i)
        if m and (m.start(1) == i or t[i].lower() in "rbuf"):
            q = m.group(1)
            raw = "r" in t[i:m.start(1)].lower()
            s.add("code", code_start, i)
            j = m.end()
            if len(q) == 3:
                while j < n:
                    if t[j] == "\\":
                        j += 2
                        continue
                    if t.startswith(q, j):
                        j += 3
                        break
                    j += 1
                else:
                    j = n
            else:
                while j < n and t[j] != "\n":
                    if t[j] == "\\":
                        j += 2
                        continue
                    if t[j] == q:
                        j += 1
                        break
                    j += 1
            del raw
            s.add("string", i, j)
            i = code_start = min(j, n)
            continue
        i += 1
    s.add("code", code_start, n)
    return s.out


def _lex_shell(t: str) -> list[tuple[str, int, int]]:
    s = _Spans()
    i, n, code_start = 0, len(t), 0
    heredoc = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
    pending: list[str] = []
    while i < n:
        c = t[i]
        if c == "\n" and pending:
            # Heredoc bodies start on the next line and are string data.
            s.add("code", code_start, i + 1)
            j = i + 1
            for tag in pending:
                m = re.compile(r"^[ \t]*" + re.escape(tag) + r"[ \t]*$", re.M).search(t, j)
                end = n if m is None else m.start()
                s.add("string", j, end)
                j = n if m is None else m.end()
            pending = []
            i = code_start = j
            continue
        if c == "#" and (i == 0 or t[i - 1] in " \t\n;|&("):
            s.add("code", code_start, i)
            j = t.find("\n", i)
            j = n if j < 0 else j
            s.add("comment", i, j)
            i = code_start = j
            continue
        if c == "\\":
            i += 2
            continue
        if c == "<" and t.startswith("<<", i) and not t.startswith("<<<", i):
            m = heredoc.match(t, i)
            if m:
                pending.append(m.group(2))
                i = m.end()
                continue
        if c in "'\"":
            s.add("code", code_start, i)
            j = _quoted_end(t, i + 1, c, c == '"')
            s.add("string", i, j)
            i = code_start = j
            continue
        i += 1
    s.add("code", code_start, n)
    return s.out


def _lex_toml(t: str) -> list[tuple[str, int, int]]:
    s = _Spans()
    i, n, code_start = 0, len(t), 0
    while i < n:
        c = t[i]
        if c == "#":
            s.add("code", code_start, i)
            j = t.find("\n", i)
            j = n if j < 0 else j
            s.add("comment", i, j)
            i = code_start = j
            continue
        if c in "'\"":
            s.add("code", code_start, i)
            if t.startswith(c * 3, i):
                j = t.find(c * 3, i + 3)
                j = n if j < 0 else j + 3
            else:
                j = _quoted_end(t, i + 1, c, c == '"')
            s.add("string", i, j)
            i = code_start = j
            continue
        i += 1
    s.add("code", code_start, n)
    return s.out


def lex(text: str, path: str) -> list[tuple[str, int, int]]:
    lang = lang_of(path)
    if lang in ("rust", "c"):
        return _lex_c(text, lang == "rust")
    if lang == "python":
        return _lex_python(text)
    if lang == "shell":
        return _lex_shell(text)
    if lang == "toml":
        return _lex_toml(text)
    return [("code", 0, len(text))]


def strip_comments(text: str, path: str) -> tuple[list[str], list[str]]:
    """Return (code tokens with strings replaced by a placeholder, string literals)."""
    code_parts: list[str] = []
    strings: list[str] = []
    for kind, a, b in lex(text, path):
        if kind == "comment":
            code_parts.append(" ")
        elif kind == "string":
            code_parts.append(" \x00STR\x00 ")
            strings.append(text[a:b])
        else:
            code_parts.append(text[a:b])
    return "".join(code_parts).split(), strings


def self_test() -> int:
    cases = {
        "a.rs": ("fn f<'a>(x: &'a str) -> char { /* c /* nested */ */ let s = r#\"q\"x\"#; // tail\n 'z' }",
                 ['r#"q"x"#', "'z'"]),
        "a.cu": ('int x = 1; // \u4e2d\n const char* s = "a\\"b"; /* blk */ auto r = R"d(raw)d";',
                 ['"a\\"b"', 'R"d(raw)d"']),
        "a.py": ('x = 1  # c\ns = f"v{x}"\nd = """doc\n# not comment"""\nfor r in y: pass',
                 ['f"v{x}"', '"""doc\n# not comment"""']),
        "a.sh": ('echo "a # b" # real\ncat <<EOF\n\u4e2d $x\nEOF\nx=$#', ['"a # b"', "\u4e2d $x\n"]),
        "a.toml": ('k = "v" # c\nm = """x\ny"""', ['"v"', '"""x\ny"""']),
    }
    ok = True
    for path, (src, want) in cases.items():
        _, strs = strip_comments(src, path)
        good = strs == want
        ok &= good
        print(f"  SELFTEST {'ok  ' if good else 'FAIL'} {path} strings={strs!r}")
    # Comment text must not reach the code stream.
    code, _ = strip_comments("let a = 1; // \u4e2d\u6587\n/* \u4e2d */ let b = 2;", "x.rs")
    good = not any("\u4e2d" in tok for tok in code)
    ok &= good
    print(f"  SELFTEST {'ok  ' if good else 'FAIL'} comments removed from code stream")
    print("SELFTEST: OK" if ok else "SELFTEST: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(self_test())
