#!/usr/bin/env python3
"""Self-test of scripts/build/check-binary.py: the LD_LIBRARY_PATH comparison
and the DT_RUNPATH rule, on small ELF files built with cc in a temporary
directory (CPU only; needs cc, readelf and ldd).

Prints CHECK_BINARY_SELFTEST_OK, or the failing cases and exits 1.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHECK = Path(__file__).resolve().with_name("check-binary.py")
# The temporary directory lies under /tmp; these files carry no paths, but keep
# the string scan out of the cases.
SPEC_HEAD = '[binary]\nresolve_under = "kern"\nforbid_strings = ["/check-binary-selftest-none/"]\n'


def cc(*args: str) -> None:
    r = subprocess.run(["cc", "-O1", *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"CHECK_BINARY_SELFTEST_FAIL (cc {' '.join(args)}):\n{r.stderr}")


def build(root: Path, exe_dtags: str, mid_dtags: str | None, mid_dir: str = "b") -> Path:
    """root/kern/a/libdep.so, root/kern/<mid_dir>/libmid.so (needs libdep), root/app (needs libmid).
    A DT_RUNPATH binary does not resolve libdep at all (RUNPATH covers only its own NEEDED)."""
    a, b = root / "kern" / "a", root / "kern" / mid_dir
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    src = root / "src"
    src.mkdir()
    (src / "dep.c").write_text("int dep(void) { return 1; }\n")
    (src / "mid.c").write_text("int dep(void);\nint mid(void) { return dep() + 1; }\n")
    (src / "app.c").write_text("int mid(void);\nint main(void) { return mid() == 2 ? 0 : 1; }\n")
    cc("-shared", "-fPIC", "-Wl,-soname,libdep.so", "-o", str(a / "libdep.so"), str(src / "dep.c"))
    mid = ["-shared", "-fPIC", "-Wl,-soname,libmid.so", "-o", str(b / "libmid.so"), str(src / "mid.c"),
           f"-L{a}", "-ldep"]
    if mid_dtags is not None:
        up = "/".join([".."] * len(mid_dir.split("/")))
        mid += [f"-Wl,{mid_dtags},-rpath,$ORIGIN/{up}/a"]
    cc(*mid)
    cc("-o", str(root / "app"), str(src / "app.c"), f"-L{b}", "-lmid", f"-Wl,-rpath-link,{a}",
       f"-Wl,{exe_dtags},-rpath,$ORIGIN/kern/{mid_dir}:$ORIGIN/kern/a")
    return root / "app"


def run(binary: Path, spec: str, *extra: str) -> subprocess.CompletedProcess:
    f = binary.parent / "build-check.toml"
    f.write_text(spec)
    return subprocess.run([sys.executable, "-I", str(CHECK), "--check", str(f), *extra, str(binary)],
                          capture_output=True, text=True)


def main() -> None:
    for tool in ("cc", "readelf", "ldd"):
        if shutil.which(tool) is None:
            sys.exit(f"CHECK_BINARY_SELFTEST_FAIL (no {tool} on PATH)")
    failures: list[str] = []

    def case(name: str, r: subprocess.CompletedProcess, ok: bool, needle: str = "") -> None:
        good = (r.returncode == 0) == ok and needle in r.stdout
        print(f"{'ok  ' if good else 'FAIL'} {name}")
        if not good:
            print("     " + r.stdout.strip().replace("\n", "\n     ") + r.stderr.strip())
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="check-binary-selftest-") as tmp:
        t = Path(tmp)
        # Every object in DT_RPATH form: LD_LIBRARY_PATH cannot win.
        good = build(t / "good", "--disable-new-dtags", None)
        case("rpath binary, plain libraries", run(good, SPEC_HEAD), True, "CHECK_BINARY_OK")
        # A shadow directory holding another libdep.so, given as --ld-library-path.
        shadow = t / "shadow"
        shadow.mkdir()
        shutil.copy(good.parent / "kern" / "a" / "libdep.so", shadow / "libdep.so")
        shutil.copy(good.parent / "kern" / "b" / "libmid.so", shadow / "libmid.so")
        case("rpath binary, extra LD_LIBRARY_PATH", run(good, SPEC_HEAD, "--ld-library-path", str(shadow)),
             True, "CHECK_BINARY_OK")

        # DT_RUNPATH on the binary: the decoy directory takes over.
        runpath_exe = build(t / "runpath-exe", "--enable-new-dtags", None)
        case("runpath binary is moved", run(runpath_exe, SPEC_HEAD), False, "the decoy directory")
        case("runpath binary, the shadow directory", run(runpath_exe, SPEC_HEAD, "--ld-library-path", str(shadow)),
             False, f"LD_LIBRARY_PATH={shadow}: libmid.so resolves to {shadow}/libmid.so")

        # A bundled library with DT_RUNPATH under resolve_under.
        runpath_lib = build(t / "runpath-lib", "--disable-new-dtags", "--enable-new-dtags")
        case("bundled library with RUNPATH", run(runpath_lib, SPEC_HEAD), False, "b/libmid.so carries DT_RUNPATH")
        ok_spec = SPEC_HEAD + '[[binary.runpath_ok]]\nglob = "b/*"\nreason = "selftest"\n'
        case("runpath_ok exempts it", run(runpath_lib, ok_spec), True, "CHECK_BINARY_OK")
        case("a stale runpath_ok entry", run(good, ok_spec), False, "matches no library")
        no_reason = SPEC_HEAD + '[[binary.runpath_ok]]\nglob = "b/*"\n'
        case("runpath_ok without a reason", run(runpath_lib, no_reason), False, "needs exactly a glob and a reason")
        # A pinned upstream wheel under runtime/ keeps its own RUNPATH; the rule
        # leaves it alone and the LD_LIBRARY_PATH run still has the last word
        # (here it moves libdep, which only libmid asks for).
        wheel = build(t / "wheel", "--disable-new-dtags", "--enable-new-dtags", "runtime/b")
        r = run(wheel, SPEC_HEAD)
        case("RUNPATH under runtime/ is left to the LD_LIBRARY_PATH run", r, False, "libdep.so resolves to")
        if "carries DT_RUNPATH" in r.stdout:
            print("FAIL the RUNPATH rule names a runtime/ library")
            failures.append("runtime/ exemption")
        # Same library with DT_RPATH instead: nothing to exempt.
        rpath_lib = build(t / "rpath-lib", "--disable-new-dtags", "--disable-new-dtags")
        case("bundled library with RPATH", run(rpath_lib, SPEC_HEAD), True, "CHECK_BINARY_OK")

    if failures:
        print(f"CHECK_BINARY_SELFTEST_FAIL ({len(failures)}: {', '.join(failures)})")
        sys.exit(1)
    print("CHECK_BINARY_SELFTEST_OK")


if __name__ == "__main__":
    main()
