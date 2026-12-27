#!/usr/bin/env python3
"""Selftest of tools/norm-switch.py and tools/norm-generate.py (CPU only, no GPU, no network).

norm-switch.py, on copies of this line's kernels.toml:
  * the committed file is the prebuilt form and passes check;
  * generate passes check, is idempotent, and prebuilt restores the committed bytes exactly
    (so the committed kernel stamp too);
  * check fails on: a generation wheel with another sha256, an active norm entry in the generate
    form, a missing commented prebuilt entry, another prebuilt asset pin, markers in the
    prebuilt form; switching refuses a prebuilt form with markers and a generate form without
    its prebuilt section.

norm-generate.py's refusals:
  * a pinned wheel missing, or with another sha256 (before anything is compiled);
  * a repository input (norm.c) whose sha256 is not the pinned one;
  * with --wheels DIR (the ten pinned wheels; about 25 s of CPU): another host link (the same
    compiler with another build-id style: the objects match, the libraries do not; nothing is
    written to --out), an existing output file with other contents, and then a full run whose
    files equal the pins.

usage: norm-tools-selftest.py WORK [--wheels DIR]
  WORK  a new directory for the test files (created; left in place)
Prints NORM_TOOLS_SELFTEST OK cases=N, or NORM_TOOLS_SELFTEST_FAIL with each failing case.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "kernels.toml"


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refused(fn) -> str | None:
    """Run fn; return its message if it stopped with SystemExit (non-zero), else None."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        if e.code not in (0, None):
            return f"{e.code if isinstance(e.code, str) else ''}{err.getvalue()}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("--wheels", type=Path)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    sw = load("hy4f_norm_switch", "norm-switch.py")
    failures, cases = [], 0

    def case(name: str, ok: bool, detail: str = "") -> None:
        nonlocal cases
        cases += 1
        print(f"{'ok  ' if ok else 'FAIL'} {name}{(': ' + detail) if detail and not ok else ''}")
        if not ok:
            failures.append(name)

    # --- norm-switch.py --------------------------------------------------------------------
    committed = KERNELS.read_bytes().decode("utf-8")
    case("committed kernels.toml is the prebuilt form and checks", sw.active(committed) == "prebuilt"
         and sw.check(committed) == [], str(sw.check(committed)))
    gen = sw.switch(committed, "generate")
    case("generate checks", sw.active(gen) == "generate" and sw.check(gen) == [], str(sw.check(gen)))
    case("generate is idempotent", sw.switch(gen, "generate") == gen)
    case("generate keeps the [build] switch inside [build]",
         re.search(r"(?m)^\[build\]\n" + re.escape(sw.SWITCH_LINE) + r"\n", gen) is not None)
    back = sw.switch(gen, "prebuilt")
    case("prebuilt restores the committed bytes", back == committed)
    case("the stamp follows the form", sw.stamp(back) == sw.stamp(committed) != sw.stamp(gen))
    (a.work / "kernels-generate.toml").write_text(gen)

    sha = next(iter(sw.wheel_entries().values()))["sha256"]
    case("check: a wheel with another sha256", any("wheel" in p for p in sw.check(gen.replace(sha, "0" * 64, 1))))
    pre = sw.section(gen, "prebuilt")
    inner = gen[pre[0] + len(sw.BEGIN["prebuilt"]) + 1:pre[1] - len(sw.END["prebuilt"]) - 1]
    active_norm = gen[:pre[0]] + sw.uncomment(inner) + gen[pre[1]:]
    case("check: an active norm entry in the generate form",
         any("norm kernel entry is active" in p for p in sw.check(active_norm)))
    no_saved = gen[:pre[0]] + gen[pre[1]:]
    case("check: the generate form without the commented prebuilt entry",
         any("missing" in p for p in sw.check(no_saved)))
    case("switch back refuses a generate form without its prebuilt section",
         refused(lambda: sw.switch(no_saved, "prebuilt")) is not None)
    other_pin = committed.replace(f'version = "{sw.PREBUILT["version"]}"', 'version = "000000000000"', 1)
    case("check: another prebuilt asset pin", any("pinned" in p or "asset" in p for p in sw.check(other_pin)))
    marked = committed.replace("\n[[artifact]]\n", "\n" + sw.BEGIN["prebuilt"] + "\n" + sw.END["prebuilt"] + "\n[[artifact]]\n", 1)
    case("check: markers in the prebuilt form", any("markers" in p for p in sw.check(marked)))
    case("switch refuses a prebuilt form with markers", refused(lambda: sw.switch(marked, "generate")) is not None)

    # --- norm-generate.py: refusals before the compile --------------------------------------
    gen_mod = load("hy4f_norm_generate", "norm-generate.py")
    if set(gen_mod.WHEELS) != set(sw.URLS):
        case("the switch and the generator name the same wheels", False)

    def run_generator(module, wheels: Path, out: Path, work: Path, *extra: str) -> str | None:
        argv = sys.argv
        sys.argv = ["norm-generate.py", "--wheels", str(wheels), "--out", str(out), "--work", str(work), *extra]
        try:
            return refused(module.main)
        finally:
            sys.argv = argv

    empty = a.work / "wheels-none"
    empty.mkdir()
    msg = run_generator(gen_mod, empty, a.work / "out-none", a.work / "work-none")
    case("generate refuses a missing wheel", msg is not None and "missing wheel" in msg, str(msg))
    fake = a.work / "wheels-fake"
    fake.mkdir()
    for name in gen_mod.WHEELS:
        (fake / name).write_bytes(b"not the pinned wheel\n")
    msg = run_generator(gen_mod, fake, a.work / "out-fake", a.work / "work-fake")
    case("generate refuses a wheel with another sha256", msg is not None and "expected" in msg, str(msg))
    case("nothing is written after a refusal", not (a.work / "out-fake").exists())
    changed = load("hy4f_norm_generate_changed_source", "norm-generate.py")
    changed.NORM_C = (changed.NORM_C[0], "0" * 64)
    msg = run_generator(changed, fake, a.work / "out-src", a.work / "work-src")
    case("generate refuses a repository input with another sha256", msg is not None and "norm.c" in msg, str(msg))

    # --- norm-generate.py: the real compile ---------------------------------------------------
    if a.wheels is not None:
        # Another host toolchain, as the generator sees it: the same compiler with another build-id
        # style in every link, so the CuTe DSL objects are the pinned ones and the libraries are not.
        other_cc = a.work / "other-cc"
        other_cc.write_text('#!/bin/sh\nexec gcc "$@" -Wl,--build-id=md5\n')
        other_cc.chmod(0o755)
        msg = run_generator(gen_mod, a.wheels, a.work / "out-pin", a.work / "work-pin", "--cc", str(other_cc))
        case("generate refuses output bytes other than the pinned ones",
             msg is not None and "libnormkernels.so sha256" in msg and "objects are the pinned ones" in msg, str(msg))
        case("nothing is written after the pin refusal", not (a.work / "out-pin").exists())
        busy = a.work / "out-busy"
        busy.mkdir()
        (busy / "libnorm.so").write_bytes(b"other\n")
        msg = run_generator(gen_mod, a.wheels, busy, a.work / "work-busy")
        case("generate refuses to replace an output with other contents", msg is not None and "other contents" in msg, str(msg))
        good = a.work / "out-good"
        msg = run_generator(gen_mod, a.wheels, good, a.work / "work-good")
        files = {n: hashlib.sha256((good / n).read_bytes()).hexdigest() for n in gen_mod.LIBRARIES if (good / n).is_file()}
        case("a full run writes the pinned files", msg is None and files == {n: p[0] for n, p in gen_mod.LIBRARIES.items()}
             and hashlib.sha256((good / "manifest.json").read_bytes()).hexdigest() == gen_mod.MANIFEST[1], str(msg))
    else:
        print("skip the real compile (no --wheels)")

    if failures:
        print(f"NORM_TOOLS_SELFTEST_FAIL {len(failures)} of {cases}: {'; '.join(failures)}")
        return 1
    print(f"NORM_TOOLS_SELFTEST OK cases={cases}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
