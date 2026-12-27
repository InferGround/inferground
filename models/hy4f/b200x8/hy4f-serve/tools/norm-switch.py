#!/usr/bin/env python3
"""Switch where Hy4f's norm kernel group (inferground-kernels/hy4f/norm) comes from (kernels.toml).

    prebuilt  the norm release asset hy4f-norm-e17601dbc345 (needs NVIDIA's permission to
              redistribute the CuTe DSL compiler's output in its libnormkernels.so);
    generate  the build generates the group with tools/norm-generate.py from the user's own
              copies of the compiler and of FlashInfer 0.7.1's sources, fetched from PyPI as
              `kind = "source"` entries (build inputs, never shipped), and [build] env
              IG_HY4F_NORM = "generate" tells build.sh to run the generator into
              inferground-kernels/hy4f/norm before cargo.

Both forms install byte-identical files (the generator refuses anything but the pinned files),
so the launch spec, the engine and every measurement are the same; only the kernel stamp
(sha256 of kernels.toml) differs.

The prebuilt form is kernels.toml as committed: the norm entry active, no markers. The generate
form keeps that entry as is, commented out between the "hy4f norm prebuilt" markers, followed by
the generation inputs between the "hy4f norm generate" markers; switching back restores the
committed bytes exactly (and with them the committed kernel stamp).

usage: norm-switch.py {prebuilt,generate,show,check} [--kernels-toml PATH]
  show   the active form and the kernel stamp
  check  the active form is complete and pinned: prebuilt has the single norm kernel entry with
         the pinned asset (PREBUILT below) and no generation inputs; generate has every wheel of
         norm-generate.py (name, URL and sha256), the [build] switch, the commented prebuilt
         entry (the pinned asset, so the switch back restores it) and no active norm entry.

Adapted from the DeepSeek-V4-Pro line's tools/cute-norm-switch.py (markers, comment prefix, the
[build] switch line, the generate block and the check), as of 2026-12-01; copied here under the
model isolation rule (record: the copy record of the Hy4f line). Changed for Hy4f: the prebuilt form
carries no markers (they are added by the switch and removed by the switch back), the pinned
prebuilt asset is checked in both forms, and the stamp is shown.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEGIN = {"prebuilt": "# >>> hy4f norm prebuilt", "generate": "# >>> hy4f norm generate"}
END = {"prebuilt": "# <<< hy4f norm prebuilt", "generate": "# <<< hy4f norm generate"}
SWITCH_LINE = 'env = { IG_HY4F_NORM = "generate" }'
NORM_DEST = "hy4f/norm"
WHEEL_DEST = "hy4f-norm-dsl"
COMMENT = "#~ "
# The prebuilt norm asset whose files the generator reproduces byte for byte.
PREBUILT = {"name": "norm", "kind": "kernel", "version": "e17601dbc345",
            "sha256": "c80a8345410c93873890c9f1f14ad3253c629ffd48ac3b8d4fb4a580affcf54e"}
# Download URLs of the pinned wheels (file name -> URL); names and sha256 come from
# norm-generate.py's WHEELS.
PYPI = "https://files.pythonhosted.org/packages/"
URLS = {
    "nvidia_cutlass_dsl-4.8.0-py3-none-any.whl":
        PYPI + "e4/f4/e96f452f7975dd2fd4d2a4af88c63205431dad7efbe63aff6e3a4b1ada17",
    "nvidia_cutlass_dsl_libs_base-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        PYPI + "12/1c/2f7a13626af1edfefb5ad69234d47e3b212064a42ad2e6db59351b5ae002",
    "nvidia_cutlass_dsl_libs_core-4.8.0-py3-none-any.whl":
        PYPI + "85/66/d05f0ae372b80fc757e59d5211d93483c6ff721f574cb68cad84ceb87157",
    "nvidia_cutlass_dsl_libs_cu13-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        PYPI + "df/75/6c52c58fc0fdab223feb9162886736390a6f902183d24df1508ac620a69d",
    "apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        PYPI + "4d/18/95569107ee83619d61a3bb0d28743a0599f85c5161981e3e098c82c2b185",
    "cuda_bindings-13.4.4-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        PYPI + "c2/f8/332443cf969734551891cdbd93657eaeaf747ac2b7dd73feb3422701b02b",
    "cuda_pathfinder-1.8.4-py3-none-any.whl": PYPI + "8e/93/f0904fa7d954ecc4c0db17c8d63d185d442dd59fc6757f1d1f448c59c256",
    "protobuf-6.33.6-cp39-abi3-manylinux2014_x86_64.whl": PYPI + "16/92/d1e32e3e0d894fe00b15ce28ad4944ab692713f2e7f0a99787405e43533a",
    "typing_extensions-4.16.0-py3-none-any.whl": PYPI + "49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80",
    "flashinfer_python-0.7.1-py3-none-any.whl": PYPI + "py3/f/flashinfer-python",
}


def fail(message: str) -> None:
    raise SystemExit(f"norm-switch: {message}")


def generator_wheels() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("hy4f_norm_generate", HERE / "norm-generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WHEELS


def wheel_entries() -> dict[str, dict]:
    """The generation inputs as kernels.toml entries (wheel file name -> entry)."""
    wheels = generator_wheels()
    if set(wheels) != set(URLS):
        fail("URLS and norm-generate.py's WHEELS name different wheels")
    out = {}
    for name, sha in wheels.items():
        dist, version = name.split("-")[:2]
        out[name] = {"name": f"norm-dsl-{dist.replace('_', '-')}", "kind": "source", "version": version,
                     "url": f"{URLS[name]}/{name}", "sha256": sha, "dest": f"{WHEEL_DEST}/{dist}", "unpack": "none"}
    return out


def generate_block() -> str:
    lines = [BEGIN["generate"],
             "# Build inputs of tools/norm-generate.py, fetched by the user from PyPI and never shipped."]
    for entry in wheel_entries().values():
        lines.append("[[artifact]]")
        lines += [f'{k} = "{v}"' for k, v in entry.items()]
        lines.append("")
    lines.append(END["generate"])
    return "\n".join(lines) + "\n"


def stamp(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def section(text: str, form: str) -> tuple[int, int] | None:
    """Span of a marked section, the end marker's line included."""
    begin, end = text.find(BEGIN[form] + "\n"), text.find(END[form] + "\n")
    if begin < 0 and end < 0:
        return None
    if begin < 0 or end < begin or text.count(BEGIN[form] + "\n") != 1 or text.count(END[form] + "\n") != 1:
        fail(f"broken {form} markers")
    return begin, end + len(END[form]) + 1


def norm_entry(text: str) -> tuple[int, int]:
    """Span of the active norm [[artifact]] entry: its [[artifact]] line to its last key line."""
    spans = []
    for m in re.finditer(r"(?m)^\[\[artifact\]\]\n", text):
        nxt = re.compile(r"(?m)^(\[|\s*$)").search(text, m.end())
        end = nxt.start() if nxt else len(text)
        if re.search(r'(?m)^name = "norm"$', text[m.start():end]):
            spans.append((m.start(), end))
    if len(spans) != 1:
        fail(f"expected one active norm entry, found {len(spans)}")
    return spans[0]


def comment(block: str) -> str:
    return "".join(COMMENT + line for line in block.splitlines(keepends=True))


def uncomment(block: str) -> str:
    lines = block.splitlines(keepends=True)
    if not all(line.startswith(COMMENT) for line in lines):
        fail("the commented prebuilt entry has a line without the comment prefix")
    return "".join(line[len(COMMENT):] for line in lines)


def active(text: str) -> str:
    return "generate" if re.search(r"(?m)^" + re.escape(SWITCH_LINE) + r"$", text) else "prebuilt"


def set_switch(text: str, on: bool) -> str:
    head = "\n[build]\n"
    if text.count(head) != 1:
        fail("kernels.toml has no single [build] table")
    start = text.index(head) + len(head)
    end = text.find("\n[", start)
    body = re.sub(r"(?m)^" + re.escape(SWITCH_LINE) + r"\n", "", text[start:end])
    if on:
        body = SWITCH_LINE + "\n" + body
    return text[:start] + body + text[end:]


def switch(text: str, form: str) -> str:
    if active(text) == form:
        return text
    if form == "generate":
        if section(text, "prebuilt") or section(text, "generate"):
            fail("the prebuilt form carries markers; restore the committed kernels.toml first")
        start, end = norm_entry(text)
        block = BEGIN["prebuilt"] + "\n" + comment(text[start:end]) + END["prebuilt"] + "\n\n" + generate_block()
        text = text[:start] + block + text[end:]
    else:
        pre, gen = section(text, "prebuilt"), section(text, "generate")
        if pre is None or gen is None:
            fail("the generate form lacks its prebuilt or generate section")
        if text[pre[1]:gen[0]] != "\n":
            fail("the generate section does not follow the prebuilt section")
        inner = text[pre[0] + len(BEGIN["prebuilt"]) + 1:pre[1] - len(END["prebuilt"]) - 1]
        text = text[:pre[0]] + uncomment(inner) + text[gen[1]:]
    return set_switch(text, form == "generate")


def check(text: str) -> list[str]:
    try:
        arts = tomllib.loads(text).get("artifact", [])
    except tomllib.TOMLDecodeError as e:
        return [f"kernels.toml does not parse: {e}"]
    form, problems = active(text), []
    norm = [a for a in arts if a.get("dest") == NORM_DEST]
    inputs = {a.get("url", "").rsplit("/", 1)[-1]: a for a in arts if a.get("dest", "").startswith(WHEEL_DEST + "/")}

    def pinned(entry: dict) -> bool:
        return all(entry.get(k) == v for k, v in PREBUILT.items())

    if form == "prebuilt":
        if len(norm) != 1 or not pinned(norm[0]):
            problems.append(f"prebuilt: no single norm kernel entry with asset {PREBUILT['version']} (sha256 {PREBUILT['sha256'][:16]})")
        if inputs:
            problems.append(f"prebuilt: generation inputs active: {sorted(inputs)}")
        for f in ("prebuilt", "generate"):
            if section(text, f):
                problems.append(f"prebuilt: {f} markers present")
    else:
        if norm:
            problems.append("generate: the norm kernel entry is active")
        want = wheel_entries()
        for name, entry in want.items():
            if inputs.get(name) != entry:
                problems.append(f"generate: wheel {name} missing or differs")
        extra = sorted(set(inputs) - set(want))
        if extra:
            problems.append(f"generate: unknown generation inputs {extra}")
        pre, gen = section(text, "prebuilt"), section(text, "generate")
        if pre is None or gen is None:
            problems.append("generate: the prebuilt or generate section is missing")
        else:
            inner = text[pre[0] + len(BEGIN["prebuilt"]) + 1:pre[1] - len(END["prebuilt"]) - 1]
            try:
                saved = tomllib.loads(uncomment(inner)).get("artifact", [])
            except (tomllib.TOMLDecodeError, SystemExit) as e:
                saved = []
                problems.append(f"generate: the commented prebuilt entry does not parse: {e}")
            if len(saved) != 1 or saved[0].get("dest") != NORM_DEST or not pinned(saved[0]):
                problems.append(f"generate: the commented prebuilt entry is not the pinned asset {PREBUILT['version']}")
            if not all(a in text[gen[0]:gen[1]] for a in (f'url = "{e["url"]}"' for e in want.values())):
                problems.append("generate: a generation input lies outside the generate section")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["prebuilt", "generate", "show", "check"])
    parser.add_argument("--kernels-toml", type=Path, default=HERE.parent / "kernels.toml")
    args = parser.parse_args()
    text = args.kernels_toml.read_bytes().decode("utf-8")
    if args.action == "show":
        print(f"{active(text)} stamp {stamp(text)}")
        return 0
    if args.action == "check":
        problems = check(text)
        for p in problems:
            print("HY4F_NORM_SWITCH_PROBLEM", p)
        print(f"HY4F_NORM_SWITCH_{'OK' if not problems else 'FAIL'} {active(text)} stamp {stamp(text)}")
        return 1 if problems else 0
    new = switch(text, args.action)
    problems = check(new)
    if problems:
        fail("result incomplete: " + "; ".join(problems))
    if new != text:
        args.kernels_toml.write_bytes(new.encode("utf-8"))
    print(f"hy4f norm: {args.action} stamp {stamp(new)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
