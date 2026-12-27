#!/usr/bin/env python3
"""Switch where GLM-5.3-Flash's norm kernel group comes from (kernels.toml).

    prebuilt  the norm release asset (needs NVIDIA's permission to redistribute the CuTe DSL
              compiler's output);
    generate  the build generates the group with tools/norm-generate.py from the user's own
              copies of the compiler, fetched from PyPI as `kind = "source"` entries (build
              inputs, never shipped), and of FlashInfer 0.7.4's sources (the flashinfer-python
              source entry); [build] env IG_GLM53F_NORM = "generate" tells build.sh to run the
              generator into inferground-kernels/glm53f/norm before cargo.

With GCC 13.3 (Ubuntu 24.04, the Docker build image) both forms install byte-identical
libnorm.so, libnormkernels.so and manifest.json, so the engine and every measurement are the
same; only the kernel stamp (sha256 of kernels.toml) differs. The generator refuses any CuTe
DSL object but the pinned ones.

The prebuilt entry is kept in kernels.toml as is while the generate form is active
(commented out between the markers), so switching back restores it unchanged.

usage: norm-switch.py {prebuilt,generate,show,check} [--kernels-toml PATH]
  check  the active form is complete: prebuilt has the norm kernel entry and no generation
         inputs; generate has every wheel of norm-generate.py (name and sha256), the
         flashinfer-python source entry, the [build] switch, and no active norm kernel entry.

Adapted from DeepSeek-V4-Pro's tools/cute-norm-switch.py, copied here under the model
isolation rule.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEGIN = {"prebuilt": "# >>> norm prebuilt", "generate": "# >>> norm generate"}
END = {"prebuilt": "# <<< norm prebuilt", "generate": "# <<< norm generate"}
SWITCH_LINE = 'env = { IG_GLM53F_NORM = "generate" }'
WHEEL_DEST = "glm53f-cute-dsl"
PYPI = "https://files.pythonhosted.org/packages/"
# PyPI paths of the pinned wheels (file name -> path below PYPI); names and sha256 come
# from norm-generate.py's WHEELS.
PYPI_PATHS = {
    "nvidia_cutlass_dsl-4.8.0-py3-none-any.whl": "e4/f4/e96f452f7975dd2fd4d2a4af88c63205431dad7efbe63aff6e3a4b1ada17",
    "nvidia_cutlass_dsl_libs_base-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        "12/1c/2f7a13626af1edfefb5ad69234d47e3b212064a42ad2e6db59351b5ae002",
    "nvidia_cutlass_dsl_libs_core-4.8.0-py3-none-any.whl": "85/66/d05f0ae372b80fc757e59d5211d93483c6ff721f574cb68cad84ceb87157",
    "nvidia_cutlass_dsl_libs_cu13-4.8.0-cp312-cp312-manylinux_2_28_x86_64.whl":
        "df/75/6c52c58fc0fdab223feb9162886736390a6f902183d24df1508ac620a69d",
    "apache_tvm_ffi-0.1.11-cp312-abi3-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "4d/18/95569107ee83619d61a3bb0d28743a0599f85c5161981e3e098c82c2b185",
    "cuda_bindings-13.4.4-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl":
        "c2/f8/332443cf969734551891cdbd93657eaeaf747ac2b7dd73feb3422701b02b",
    "cuda_pathfinder-1.8.4-py3-none-any.whl": "8e/93/f0904fa7d954ecc4c0db17c8d63d185d442dd59fc6757f1d1f448c59c256",
    "protobuf-6.33.6-cp39-abi3-manylinux2014_x86_64.whl": "16/92/d1e32e3e0d894fe00b15ce28ad4944ab692713f2e7f0a99787405e43533a",
    "typing_extensions-4.16.0-py3-none-any.whl": "49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80",
}


def generator_wheels() -> dict[str, str]:
    spec = importlib.util.spec_from_file_location("norm_generate", HERE / "norm-generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WHEELS


def generate_block() -> str:
    wheels = generator_wheels()
    if set(wheels) != set(PYPI_PATHS):
        raise SystemExit("norm-switch: PYPI_PATHS and norm-generate.py's WHEELS name different wheels")
    lines = [BEGIN["generate"],
             "# Build inputs of tools/norm-generate.py, fetched by the user from PyPI and never shipped."]
    for name, sha in wheels.items():
        dist, version = name.split("-")[:2]
        lines += ["[[artifact]]", f'name = "norm-{dist.replace("_", "-")}"', 'kind = "source"',
                  f'version = "{version}"', f'url = "{PYPI}{PYPI_PATHS[name]}/{name}"', f'sha256 = "{sha}"',
                  f'dest = "{WHEEL_DEST}/{dist}"', 'unpack = "none"', ""]
    lines.append(END["generate"])
    return "\n".join(lines) + "\n"


def section(text: str, form: str) -> tuple[int, int] | None:
    begin, end = text.find(BEGIN[form] + "\n"), text.find(END[form] + "\n")
    if begin < 0 and end < 0:
        return None
    if begin < 0 or end < begin:
        raise SystemExit(f"norm-switch: broken {form} markers")
    return begin, end + len(END[form]) + 1


def comment(block: str) -> str:
    return "".join(line if line.startswith(("# >>>", "# <<<")) or not line.strip() else "#~ " + line
                   for line in block.splitlines(keepends=True))


def uncomment(block: str) -> str:
    return "".join(line[3:] if line.startswith("#~ ") else line for line in block.splitlines(keepends=True))


def active(text: str) -> str:
    return "generate" if re.search(r"(?m)^" + re.escape(SWITCH_LINE) + r"$", text) else "prebuilt"


def set_switch(text: str, on: bool) -> str:
    start = text.index("\n[build]\n") + len("\n[build]\n")
    end = text.find("\n[", start)
    body = text[start:end]
    body = re.sub(r"(?m)^" + re.escape(SWITCH_LINE) + r"\n", "", body)
    if on:
        body = SWITCH_LINE + "\n" + body
    return text[:start] + body + text[end:]


def switch(text: str, form: str) -> str:
    other = "generate" if form == "prebuilt" else "prebuilt"
    if active(text) == form:
        return text
    want = section(text, form)
    have = section(text, other)
    if have is None:
        raise SystemExit(f"norm-switch: no {other} section to switch from")
    text = text[:have[0]] + comment(text[have[0]:have[1]]) + text[have[1]:]
    if form == "generate":
        block = generate_block()
        want = section(text, "generate")
        text = text[:want[0]] + block + text[want[1]:] if want else text.rstrip("\n") + "\n\n" + block
    else:
        if want is None:
            raise SystemExit("norm-switch: no prebuilt section to restore")
        text = text[:want[0]] + uncomment(text[want[0]:want[1]]) + text[want[1]:]
    return set_switch(text, form == "generate")


def check(text: str) -> list[str]:
    arts = tomllib.loads(text).get("artifact", [])
    form, problems = active(text), []
    norm = [a for a in arts if a.get("dest") == "glm53f/norm"]
    flashinfer = [a for a in arts if a.get("name") == "flashinfer-python" and a.get("kind") == "source"]
    inputs = {a["url"].rsplit("/", 1)[-1]: a for a in arts if a.get("dest", "").startswith(WHEEL_DEST + "/")}
    if form == "prebuilt":
        if len(norm) != 1 or norm[0].get("kind") != "kernel":
            problems.append("prebuilt: no single norm kernel entry")
        if inputs:
            problems.append(f"prebuilt: generation inputs active: {sorted(inputs)}")
    else:
        if norm:
            problems.append("generate: the norm kernel entry is active")
        if len(flashinfer) != 1 or flashinfer[0].get("version") != "0.7.4":
            problems.append("generate: no flashinfer-python 0.7.4 source entry")
        for name, sha in generator_wheels().items():
            a = inputs.get(name)
            if a is None or a["sha256"] != sha or a["kind"] != "source" or a["unpack"] != "none":
                problems.append(f"generate: wheel {name} missing or differs")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["prebuilt", "generate", "show", "check"])
    parser.add_argument("--kernels-toml", type=Path, default=HERE.parent / "kernels.toml")
    args = parser.parse_args()
    text = args.kernels_toml.read_text()
    if args.action == "show":
        print(active(text))
        return 0
    if args.action == "check":
        problems = check(text)
        for p in problems:
            print("NORM_SWITCH_PROBLEM", p)
        print(f"NORM_SWITCH_{'OK' if not problems else 'FAIL'} {active(text)}")
        return 1 if problems else 0
    new = switch(text, args.action)
    problems = check(new)
    if problems:
        raise SystemExit("norm-switch: result incomplete: " + "; ".join(problems))
    args.kernels_toml.write_text(new)
    print(f"norm: {args.action}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
