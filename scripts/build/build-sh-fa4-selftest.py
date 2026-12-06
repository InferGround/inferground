#!/usr/bin/env python3
"""Self-test of build.sh's FA4 choice for DeepSeek-V4.1-Flash (no network, no compiler, no GPU).

DeepSeek-V4.1-Flash has no --fa4 default: FA4 downloads NVIDIA's CuTe DSL under the NVIDIA Software
License Agreement, so the build must stop until the user says --fa4 on or --fa4 off (or, for CI,
INFERGROUND_FA4=on|off). build.sh runs here with stub cargo / rustc / python3.12 / pip / curl / wget
on PATH that record every call, and a python3 wrapper that records and refuses
scripts/build/fetch-artifacts.py (exit 97): a run either stops at the choice (exit 2, nothing
called) or reaches its first artifact fetch, whose arguments show whether the FA4 wheels were asked
for. What each case checks:
  - no choice: exit 2, the message names the agreement, the two directories not to redistribute,
    the cost of each choice and both commands, and no tool or fetch ran;
  - --fa4 off and INFERGROUND_FA4=off: the fetch asks for no FA4 wheels and no FA4 notice is printed;
  - --fa4 on and INFERGROUND_FA4=on: the one-line notice comes before the first fetch, which asks for
    the FA4 wheels; --fa4 wins over the variable;
  - other models: the variable is ignored, --fa4 is refused; a bad value of either is refused.
Prints BUILD_SH_FA4_OK, or BUILD_SH_FA4_FAIL with the failed checks (exit 1).
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD = ROOT / "build.sh"
FA4_MANIFEST = "models/dsv41f/b200x8/ds41f-shim/fa4/fa4-wheels.toml"
AGREEMENT = "NVIDIA Software License Agreement"

STUB_RECORD = """#!/bin/bash
echo "$(basename "$0") $*" >> "$STUB_LOG"
"""
STUBS = {
    "cargo": STUB_RECORD + """case "$1" in
  metadata) printf '{"target_directory": "%s"}\\n' "$STUB_TARGET" ;;
  tree) ;;
esac
exit 0
""",
    "rustc": STUB_RECORD + 'echo "rustc 1.90.0 (stub)"\n',
    "python3.12": STUB_RECORD + "exit 98\n",
    "pip": STUB_RECORD + "exit 98\n",
    "pip3": STUB_RECORD + "exit 98\n",
    "curl": STUB_RECORD + "exit 98\n",
    "wget": STUB_RECORD + "exit 98\n",
    "python3": """#!/bin/bash
for a in "$@"; do
  if [ "$a" = scripts/build/fetch-artifacts.py ]; then
    echo "fetch $*" >> "$STUB_LOG"
    echo "STUB_FETCH $*" >&2
    exit 97
  fi
done
exec "$REAL_PYTHON3" "$@"
""",
}


def run(tmp, args, env_extra=None):
    log = tmp / "calls.log"
    log.write_text("")
    env = {"PATH": f"{tmp / 'bin'}:/usr/bin:/bin", "HOME": str(tmp / "home"), "XDG_CACHE_HOME": str(tmp / "xdg"),
           "IG_NO_CUDA": "1", "CUDA_VISIBLE_DEVICES": "", "STUB_LOG": str(log), "STUB_TARGET": str(tmp / "target"),
           "REAL_PYTHON3": sys.executable, "LANG": "C.UTF-8"}
    env.update(env_extra or {})
    p = subprocess.run(["bash", str(BUILD), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stderr + p.stdout, log.read_text().splitlines()


def main():
    failed = []

    def check(name, ok, detail=""):
        print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
        if not ok:
            failed.append(name)

    with tempfile.TemporaryDirectory(prefix="build-sh-fa4-") as t:
        tmp = pathlib.Path(t)
        (tmp / "bin").mkdir()
        (tmp / "home").mkdir()
        for name, body in STUBS.items():
            f = tmp / "bin" / name
            f.write_text(body)
            f.chmod(0o755)
        dsv41f = ["--model", "dsv41f", "--hw", "b200x8", "--profile", "dev"]

        rc, out, calls = run(tmp, dsv41f)
        check("no choice: exit 2", rc == 2, f"rc={rc}")
        check("no choice: nothing ran, nothing fetched", calls == [], calls[:3])
        for text in (AGREEMENT, "not under Apache-2.0", "pypi.org/project/nvidia-cutlass-dsl", "you accept that agreement",
                     "inferground-kernels/fa4/", "inferground-sources/fa4-wheels/", "must not be", "python3.12", "C++17",
                     "560 MiB", "12 times slower", "0.43", "Text-only", "INFERGROUND_FA4",
                     "./build.sh --model dsv41f --hw b200x8 --fa4 on", "./build.sh --model dsv41f --hw b200x8 --fa4 off"):
            check(f"no choice: message says {text!r}", text in out, out[-400:])

        for label, args, env in (("--fa4 off", dsv41f + ["--fa4", "off"], None),
                                 ("INFERGROUND_FA4=off", dsv41f, {"INFERGROUND_FA4": "off"}),
                                 ("--fa4 off over INFERGROUND_FA4=on", dsv41f + ["--fa4", "off"], {"INFERGROUND_FA4": "on"}),
                                 ("--fa4 off --no-fetch", dsv41f + ["--fa4", "off", "--no-fetch"], None)):
            rc, out, calls = run(tmp, args, env)
            fetches = [c for c in calls if c.startswith("fetch ")]
            check(f"{label}: goes on to the artifact step", rc == 97 and len(fetches) == 1, f"rc={rc} calls={calls[-3:]}")
            check(f"{label}: no FA4 wheels asked for", fetches and FA4_MANIFEST not in fetches[0], fetches)
            check(f"{label}: no FA4 notice", AGREEMENT not in out, out[-300:])
            check(f"{label}: no generator, pip or download tool ran",
                  not [c for c in calls if c.split()[0] in ("python3.12", "pip", "pip3", "curl", "wget")], calls)

        for label, args, env in (("--fa4 on", dsv41f + ["--fa4", "on"], None),
                                 ("INFERGROUND_FA4=on", dsv41f, {"INFERGROUND_FA4": "on"}),
                                 ("--fa4 on over INFERGROUND_FA4=off", dsv41f + ["--fa4", "on"], {"INFERGROUND_FA4": "off"})):
            rc, out, calls = run(tmp, args, env)
            fetches = [c for c in calls if c.startswith("fetch ")]
            check(f"{label}: goes on to the artifact step", rc == 97 and len(fetches) == 1, f"rc={rc} calls={calls[-3:]}")
            check(f"{label}: the FA4 wheels are asked for", fetches and FA4_MANIFEST in fetches[0], fetches)
            notice = [i for i, line in enumerate(out.splitlines()) if line.startswith("build.sh: --fa4 on:")]
            first_fetch = next((i for i, line in enumerate(out.splitlines()) if line.startswith("STUB_FETCH")), None)
            check(f"{label}: one notice line before the first fetch",
                  len(notice) == 1 and first_fetch is not None and notice[0] < first_fetch, out[-500:])
            line = out.splitlines()[notice[0]] if notice else ""
            for text in (AGREEMENT, "pypi.org/project/nvidia-cutlass-dsl", "inferground-kernels/fa4/",
                         "inferground-sources/fa4-wheels/", "redistributed", "--fa4 off"):
                check(f"{label}: the notice says {text!r}", text in line, line)

        glm = ["--model", "glm53", "--hw", "b200x8", "--profile", "dev"]
        rc, out, calls = run(tmp, glm, {"INFERGROUND_FA4": "on"})
        fetches = [c for c in calls if c.startswith("fetch ")]
        check("glm53 with INFERGROUND_FA4=on: not stopped, no FA4 wheels",
              rc == 97 and fetches and FA4_MANIFEST not in fetches[0] and AGREEMENT not in out, f"rc={rc} {fetches}")
        rc, out, calls = run(tmp, glm)
        check("glm53 without a choice: not stopped", rc == 97, f"rc={rc} {out[-300:]}")
        rc, out, calls = run(tmp, glm + ["--fa4", "on"])
        check("glm53 --fa4 on: refused", rc == 1 and "dsv41f" in out and calls == [], f"rc={rc} {out[-200:]}")
        rc, out, calls = run(tmp, dsv41f + ["--fa4", "maybe"])
        check("--fa4 maybe: refused", rc == 1 and "unknown --fa4 value" in out and calls == [], f"rc={rc} {out[-200:]}")
        rc, out, calls = run(tmp, dsv41f, {"INFERGROUND_FA4": "yes"})
        check("INFERGROUND_FA4=yes: refused", rc == 1 and "unknown INFERGROUND_FA4 value" in out and calls == [],
              f"rc={rc} {out[-200:]}")

    if failed:
        print(f"BUILD_SH_FA4_FAIL {len(failed)}: " + "; ".join(failed))
        return 1
    print("BUILD_SH_FA4_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
