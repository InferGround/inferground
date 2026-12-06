#!/usr/bin/env python3
"""Self-test of scripts/build/native-build.py and scripts/build/device-sections.py,
offline and without CUDA: a fake toolkit (an nvcc that only reports its
release, a cuobjdump that turns marked lines of a library into small ELF64
files, an nm that lists marked symbols), a fake model with one build input
and one build script, in a temporary directory. The device_digest algorithm
is also pinned on fixed ELF files (golden values: changing the algorithm
changes every pinned digest of every model), and, with DEVICE_SECTIONS_VECTORS
set, on real libraries (see device-sections.md).

Prints NATIVE_BUILD_SELFTEST_OK, or the failing cases and exits 1.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FETCH, NATIVE, DEVICE = HERE / "fetch-artifacts.py", HERE / "native-build.py", HERE / "device-sections.py"


def make_elf(text: bytes, names: bytes, extra_strtab: bytes = b"") -> bytes:
    """A small ELF64 little-endian file: null, .text (text), .symtab (one
    symbol named names), .strtab, .shstrtab (+ extra_strtab)."""
    shstr = b"\0.text\0.symtab\0.strtab\0.shstrtab\0" + extra_strtab
    strtab = b"\0" + names + b"\0"
    symtab = bytes(24) + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(text))
    body, offs = b"", []
    for part in (text, symtab, strtab, shstr):
        offs.append(64 + len(body))
        body += part + bytes((-len(part)) % 8)
    shoff = 64 + len(body)
    hdr = (b"\x7fELF" + bytes([2, 1, 1, 0x33, 7]) + bytes(7)
           + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, 0x5a0, 64, 0, 0, 64, 5, 4))
    sh = bytes(64)
    sh += struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, offs[0], len(text), 0, 0, 128, 0)
    sh += struct.pack("<IIQQQQIIQQ", 7, 2, 0, 0, offs[1], len(symtab), 3, 1, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", 15, 3, 0, 0, offs[2], len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", 23, 3, 0, 0, offs[3], len(shstr), 0, 0, 1, 0)
    return hdr + body + sh


NVCC = """#!/usr/bin/env bash
echo "nvcc: NVIDIA (R) Cuda compiler driver"
echo "Cuda compilation tools, release {mm}, V{rel}"
"""
# Every line `DEV:<text>|<names>` of a library is one device ELF (make_elf
# above, copied in); every `PTX:<bytes>` line one PTX file. No DEV line: no
# device code.
CUOBJDUMP = """#!/usr/bin/env python3
import struct, sys
from pathlib import Path
{make_elf}
mode, _, lib = sys.argv[1:4]
tag = {{"--extract-elf": b"DEV:", "--extract-ptx": b"PTX:"}}[mode]
lines = [l[4:] for l in Path(lib).read_bytes().split(b"\\n") if l.startswith(tag)]
if mode == "--extract-elf" and not lines:
    print(f"cuobjdump info    : File '{{lib}}' does not contain device code"); sys.exit(255)
stem = Path(lib).name.split(".")[0]
for i, l in enumerate(lines, 1):
    if mode == "--extract-elf":
        text, names = l.split(b"|")
        Path(f"{{stem}}.{{i}}.sm_100a.cubin").write_bytes(make_elf(text, names, names))
    else:
        Path(f"{{stem}}.{{i}}.sm_100a.ptx").write_bytes(l)
"""
NM = """#!/usr/bin/env python3
import sys
from pathlib import Path
for l in Path(sys.argv[-1]).read_bytes().split(b"\\n"):
    if l.startswith(b"SYM:"):
        print(l[4:].decode() + " T 0 0")
"""
CXX = """#!/usr/bin/env bash
if [ "$1" = -dumpfullversion ]; then echo 1.0; else echo "fake c++ 1.0"; fi
"""
# The model's build script: writes libx.so from the input's payload; the test
# mode comes from NB_MODE. Host bytes change on every build; the device ELFs
# carry anonymous-namespace names with fresh hex in .text and the string tables.
SCRIPT = """import os, subprocess, sys
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
for tool in (a["--nvcc"], a["--cxx"]):
    print(subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout)
print("jobs", a.get("--jobs", "-"))
mode = os.environ.get("NB_MODE", "ok")
if mode == "fail":
    print("compile error: something broke"); sys.exit(3)
if mode == "nooutput":
    sys.exit(0)
out = Path(a["--out"])
payload = (Path(a["--src"]) / "payload.txt").read_bytes()
rnd = lambda: os.urandom(4).hex().encode()
anon = b"_ZN40_GLOBAL__N__" + rnd() + b"_9_kernel_cu_" + rnd() + b"6ignoreE"
intl = b"_ZN36_INTERNAL_" + rnd() + b"_9_kernel_cu_0badf00d4cuda"
dev1 = b"DEV:" + payload + (b"!" if mode == "devdrift" else b"") + b"|" + anon
dev2 = b"DEV:code " + intl + b"|" + intl + (b"_longer" if mode == "namedrift" else b"")
syms = ([b"SYM:fmha_run"] if mode == "exports" else [b"SYM:fmha_run", b"SYM:fmha_init"]) + [b"SYM:_ZN6weak" + rnd()]
(out / "libx.so").write_bytes(b"\\x7fELF\\nHOST:" + rnd() + b"\\n" + dev1 + b"\\n" + dev2 + b"\\n" + b"\\n".join(syms) + b"\\n")
(out / "manifest.json").write_bytes(b"\\x7fELF\\nDEV:x|y\\n" if mode == "stray" else b"{}")
"""


def tarball(path: Path, files: dict[str, str]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"top/{name}")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    path.write_bytes(buf.getvalue())
    return hashlib.sha256(buf.getvalue()).hexdigest()


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def manifest(args: str | None = None, inputs: str = '["src"]', device: str = "models/x/x-serve/native/x.device.json",
             nvcc: str = "13.0.88", exports: str = "models/x/x-serve/native/x.exports", cxx_version: str = "13.3.0") -> str:
    args = args or ('["--src", "{input:src}", "--nvcc", "{nvcc}", "--cxx", "{cxx}", '
                    '"--cuda", "{cuda}", "--work", "{work}", "--out", "{out}", "--jobs", "{jobs}"]')
    return (f'schema = "inferground-native-build/1"\n[toolchain]\nnvcc = "{nvcc}"\ncxx = "any"\n'
            f'cxx_version = "{cxx_version}"\npython = ">=3.11"\n'
            f'[[build]]\nname = "x"\ninputs = {inputs}\nscript = "models/x/x-serve/native/build-x.py"\n'
            f'args = {args}\noutputs = [{{ from = "libx.so", to = "x/lib/libx.so", required_exports = "{exports}" }},'
            f' {{ from = "manifest.json", to = "x/lib/manifest.json" }}]\n'
            f'device_hashes = "{device}"\n')


def golden(check) -> None:
    """The algorithm on fixed inputs (device-sections.md)."""
    spec = importlib.util.spec_from_file_location("device_sections", DEVICE)
    ds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ds)
    a = make_elf(b"\x01\x02code", b"_ZN40_GLOBAL__N__1234abcd_9_kernel_cu_89abcdef6ignoreE")
    b = make_elf(b"\x01\x02code", b"_ZN40_GLOBAL__N__deadbeef_9_kernel_cu_0123cafe6ignoreE", b"other.names")
    c = make_elf(b"\x01\x03code", b"_ZN40_GLOBAL__N__1234abcd_9_kernel_cu_89abcdef6ignoreE")
    da, db, dc = (ds.elf_digest(x, "golden") for x in (a, b, c))
    check("golden: anonymous-namespace hex and string tables do not count", da == db, f"{da} {db}")
    check("golden: the ELF files themselves differ", a != b)
    check("golden: code counts", da != dc)
    check("golden: ELF digest value", da == GOLDEN_ELF, da)
    entry = {"elf": {"2.sm_100a.cubin": dc, "1.sm_100a.cubin": da, "10.sm_100a.cubin": db}}
    lines = ds.digest_lines(entry)
    check("golden: lines sorted by name bytes, LF-ended",
          lines == f"elf 1.sm_100a.cubin {da}\nelf 10.sm_100a.cubin {db}\nelf 2.sm_100a.cubin {dc}\n", lines)
    check("golden: device_digest value", ds.device_digest(entry) == GOLDEN_DEVICE, ds.device_digest(entry))
    entry["ptx"] = {}
    check("golden: an empty ptx table adds no line", ds.device_digest(entry) == GOLDEN_DEVICE)
    # <len> counts "<file>_cu"; a name whose length field does not land on "_cu_<8 hex>" is left alone.
    norm = ds.normalise(b"x_INTERNAL_0123abcd_4_a_cu_cafef00dy _GLOBAL__N__01234567_4_ab_cu_89abcdef")
    check("golden: normalise", norm == b"x_INTERNAL_00000000_4_a_cu_00000000y _GLOBAL__N__01234567_4_ab_cu_89abcdef", repr(norm))


GOLDEN_ELF = "652c0e45033e42ce6156cb95010ed35cc98e37d1682b3f81bc4f00f0c7db3f11"
GOLDEN_DEVICE = "676b415a32495539311d6ca45a27d9c56ed54837473022bbd4ef3e6fc233ff3a"


def jobs_cap(check, t: Path) -> None:
    """default_jobs and available_memory on fixed inputs."""
    spec = importlib.util.spec_from_file_location("native_build", NATIVE)
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    gib = 1 << 30
    per = nb.JOB_MEMORY_GIB * gib
    check("jobs: memory caps the CPUs", nb.default_jobs(16, 3 * per + gib)[0] == 3)
    check("jobs: CPUs cap the memory", nb.default_jobs(4, 100 * per)[0] == 4)
    check("jobs: at least one", nb.default_jobs(8, gib)[0] == 1)
    check("jobs: unknown memory leaves the CPUs", nb.default_jobs(6, None) == (6, "6 CPUs, available memory unknown"))
    meminfo, cg = t / "meminfo", t / "cgroup"
    cg.mkdir()
    meminfo.write_text("MemTotal:       16000000 kB\nMemAvailable:   12582912 kB\n")
    check("memory: MemAvailable", nb.available_memory(meminfo, cg) == 12 * gib)
    (cg / "memory.max").write_text("max\n")
    (cg / "memory.current").write_text(str(gib))
    check("memory: no cgroup limit", nb.available_memory(meminfo, cg) == 12 * gib)
    (cg / "memory.max").write_text(str(9 * gib) + "\n")
    check("memory: the cgroup limit lowers it", nb.available_memory(meminfo, cg) == 8 * gib)
    check("memory: nothing readable", nb.available_memory(t / "none", t / "none") is None)


def main() -> None:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
        if not ok:
            failures.append(name)

    golden(check)
    with tempfile.TemporaryDirectory(prefix="native-build-jobs-") as tmp:
        jobs_cap(check, Path(tmp))
    with tempfile.TemporaryDirectory(prefix="native-build-selftest-") as tmp:
        t = Path(tmp)
        good, bad = t / "cuda-good", t / "cuda-bad"
        import inspect
        src_make_elf = inspect.getsource(make_elf)
        for home, rel in ((good, "13.0.88"), (bad, "13.0.48")):
            executable(home / "bin" / "nvcc", NVCC.format(mm=rel.rsplit(".", 1)[0], rel=rel))
            executable(home / "bin" / "cuobjdump", CUOBJDUMP.format(make_elf=src_make_elf))
        tools = t / "tools"
        cxx = executable(tools / "c++", CXX)
        executable(tools / "nm", NM)
        repo = t / "repo"
        serve = repo / "models" / "x" / "x-serve"
        executable(serve / "native" / "build-x.py", SCRIPT)
        (serve / "native" / "x.exports").write_text("# exported by libx.so\nfmha_init\nfmha_run\n")
        sha = tarball(t / "src.tar.gz", {"payload.txt": "kernel-bytes"})
        (serve / "kernels.toml").write_text(
            f'[[artifact]]\nname = "src"\nkind = "source"\nversion = "1"\nurl = "file://{t / "src.tar.gz"}"\n'
            f'sha256 = "{sha}"\ndest = "x-src"\nunpack = "tar"\nstrip_components = 1\n')
        env = {k: v for k, v in os.environ.items() if k not in ("INFERGROUND_NATIVE_CUDA_HOME", "CUDA_HOME", "NB_MODE")}
        env["CXX"] = str(cxx)
        env["PATH"] = f"{tools}:{env.get('PATH', '')}"
        out = t / "out"

        def run(tool: Path, *args: str, mode: str = "ok", extra: dict | None = None) -> subprocess.CompletedProcess:
            e = dict(env, NB_MODE=mode, **(extra or {}))
            return subprocess.run([sys.executable, "-I", str(tool), *args], capture_output=True, text=True, env=e)

        def native(*more: str, mode: str = "ok", extra: dict | None = None, out_dir: Path = out,
                   search: tuple[Path, ...] = (good,)) -> subprocess.CompletedProcess:
            s = [a for c in search for a in ("--cuda-search", str(c))]
            return run(NATIVE, "--model", "x", "--manifest", str(serve / "native-build.toml"),
                       "--kernels-manifest", str(serve / "kernels.toml"), "--out", str(out_dir),
                       "--repo-root", str(repo), *s, *more, mode=mode, extra=extra)

        cuobj = str(good / "bin" / "cuobjdump")
        r = run(FETCH, "--manifest", str(serve / "kernels.toml"), "--out", str(out), "--offline",
                "--cache", str(t / "cache"), "--repo-root", str(repo))
        check("fetch the build input", r.returncode == 0, r.stderr)

        # The model line pins its device code: build once by hand, emit the manifest.
        pin = t / "pin"
        pin.mkdir()
        src = out / "inferground-sources" / "x-src"
        r = subprocess.run([sys.executable, "-I", str(serve / "native" / "build-x.py"), "--src", str(src),
                            "--nvcc", str(good / "bin" / "nvcc"), "--cxx", str(cxx), "--out", str(pin)],
                           capture_output=True, text=True, env=dict(env, NB_MODE="ok"))
        check("model script by hand", r.returncode == 0, r.stderr)
        dev = serve / "native" / "x.device.json"
        r = run(DEVICE, "emit", "--cuobjdump", cuobj, "--nvcc", "13.0.88", "--ptx", "--out", str(dev), str(pin / "libx.so"))
        check("emit the device manifest", r.returncode == 0, r.stderr)
        entry = json.loads(dev.read_text())["files"]["libx.so"] if dev.is_file() else {}
        check("manifest lists both ELFs without the file-name stem, no PTX, a device_digest",
              sorted(entry.get("elf", {})) == ["1.sm_100a.cubin", "2.sm_100a.cubin"] and entry.get("ptx") == {}
              and len(entry.get("device_digest", "")) == 64, json.dumps(entry)[:300])

        (serve / "native-build.toml").write_text(manifest())
        r = native("--check")
        check("--check accepts the manifest", r.returncode == 0 and "NATIVE_BUILD_MANIFEST_OK" in r.stdout, r.stderr)
        r = native()
        lib = out / "inferground-kernels" / "x" / "lib" / "libx.so"
        work = out / "inferground-build" / "native" / "x-x"
        check("build installs the outputs", r.returncode == 0 and lib.is_file()
              and (lib.parent / "manifest.json").is_file(), r.stderr)
        check("another host compiler version is a warning only", "warning: " in r.stderr
              and "version 1.0, the model was pinned with 13.3.0" in r.stderr, r.stderr)
        check("no .part file left", not list(lib.parent.glob("*.part")))
        rec = json.loads((work / "native-build.json").read_text()) if (work / "native-build.json").is_file() else {}
        check("record names nvcc, cxx, output hashes and the device_digest", rec.get("nvcc") == "13.0.88"
              and rec.get("cxx_version") == "fake c++ 1.0" and len(rec.get("outputs", [])) == 2
              and rec["outputs"][0].get("device_digest") == entry.get("device_digest")
              and "device_digest" not in rec["outputs"][1], str(rec))
        log = (work / "build.log").read_text() if (work / "build.log").is_file() else ""
        check("script ran the wrappers of the pinned tools", "V13.0.88" in log and "fake c++ 1.0" in log, log)
        r = run(DEVICE, "digest", "--cuobjdump", cuobj, str(lib))
        check("digest prints one line, the pinned device_digest", r.returncode == 0
              and r.stdout == entry.get("device_digest", "") + "\n", r.stdout + r.stderr)
        r = run(DEVICE, "digest", "--cuobjdump", cuobj, "--lines", str(lib))
        check("digest --lines adds the hashed text", r.returncode == 0 and r.stdout.splitlines()[1:]
              == [f"    elf {n} {entry['elf'][n]}" for n in ("1.sm_100a.cubin", "2.sm_100a.cubin")], r.stdout)
        r = native()
        check("unchanged KEY skips", r.returncode == 0 and "up to date" in r.stderr, r.stderr)
        check("default {jobs} reaches the script", r.returncode == 0
              and any(l.startswith("jobs ") and l[5:].isdigit() and int(l[5:]) >= 1 for l in log.splitlines()), log)
        r = run(NATIVE, "--print-jobs")
        check("--print-jobs prints a positive number", r.returncode == 0 and r.stdout.strip().isdigit()
              and int(r.stdout.strip()) >= 1 and "default jobs" in r.stderr, r.stdout + r.stderr)
        r = native("--jobs", "0")
        check("--jobs 0 is an error", r.returncode == 2 and "at least 1" in r.stderr, r.stderr)
        lib.unlink()
        r = native("--jobs", "3")
        log3 = (work / "build.log").read_text() if (work / "build.log").is_file() else ""
        check("--jobs reaches the script as {jobs}", r.returncode == 0 and "jobs 3" in log3.splitlines(), log3)
        r = native()
        check("--jobs is not part of the KEY", r.returncode == 0 and "up to date" in r.stderr, r.stderr)

        def rebuild(mode: str = "ok", **kw) -> subprocess.CompletedProcess:
            lib.unlink(missing_ok=True)
            return native(mode=mode, **kw)

        r = rebuild("ok")
        check("fresh host bytes, extra exports and anonymous-namespace hex still match", r.returncode == 0, r.stderr)
        r = rebuild("namedrift")
        check("a longer string table still matches (names are not hashed)", r.returncode == 0, r.stderr)
        r = rebuild("devdrift")
        check("changed device code fails", r.returncode == 1 and "the device code of libx.so differs from the pinned"
              " build (nvcc 13.0.88): 1.sm_100a.cubin expected" in r.stderr, r.stderr)
        check("a failed check installs nothing", not lib.exists())
        r = rebuild("exports")
        check("a missing required export fails", r.returncode == 1
              and "libx.so does not export ['fmha_init'] (listed in models/x/x-serve/native/x.exports)" in r.stderr, r.stderr)
        r = rebuild("stray")
        check("an unpinned ELF output fails", r.returncode == 1 and "['manifest.json'] are ELF files" in r.stderr
              and "does not pin" in r.stderr, r.stderr)
        r = rebuild("fail")
        check("script failure names the log", r.returncode == 1 and "the x native build 'x' failed" in r.stderr
              and "log: " in r.stderr and "compile error: something broke" in r.stderr, r.stderr)
        r = rebuild("nooutput")
        check("missing output fails", r.returncode == 1 and "did not produce libx.so" in r.stderr, r.stderr)

        # Toolchain resolution.
        r = rebuild(extra={"INFERGROUND_NATIVE_CUDA_HOME": str(bad)})
        check("explicit toolkit with the wrong nvcc fails", r.returncode == 1
              and "x needs CUDA 13.0 (nvcc V13.0.88) to build x: INFERGROUND_NATIVE_CUDA_HOME=" in r.stderr
              and "V13.0.48" in r.stderr, r.stderr)
        r = rebuild(extra={"INFERGROUND_NATIVE_CUDA_HOME": str(good)}, search=(bad,))
        check("explicit toolkit wins over the search", r.returncode == 0, r.stderr)
        r = rebuild(search=(bad, good))
        check("search skips a toolkit of another release", r.returncode == 0, r.stderr)
        r = rebuild(search=(bad,))
        check("no matching toolkit fails and lists what it found", r.returncode == 1
              and "set INFERGROUND_NATIVE_CUDA_HOME or CUDA_HOME" in r.stderr and "V13.0.48" in r.stderr, r.stderr)

        # Inputs.
        r = native(out_dir=t / "fresh")
        check("an input that was not fetched fails", r.returncode == 1 and "is not installed" in r.stderr, r.stderr)
        state = src / ".inferground-artifact.json"
        saved = state.read_text()
        state.write_text(saved.replace(sha, "0" * 64))
        r = rebuild()
        check("an input with another sha256 fails", r.returncode == 1 and "has sha256" in r.stderr, r.stderr)
        state.write_text(saved)

        # Manifest errors.
        for name, text, want in (
            ("unknown placeholder", manifest(args='["{gpu}"]'), "unknown placeholder {gpu}"),
            ("placeholder of an undeclared input", manifest(args='["{input:other}"]'), "names no entry of inputs"),
            ("input not in kernels.toml", manifest(inputs='["src", "nope"]'), "is not an [[artifact]]"),
            ("unbalanced brace", manifest(args='["{out"]'), "unbalanced brace"),
            ("device manifest of another nvcc", manifest(nvcc="13.0.48"), "was made with nvcc 13.0.88"),
            ("missing device manifest", manifest(device="models/x/x-serve/native/none.json"), "is not a file"),
            ("missing exports file", manifest(exports="models/x/x-serve/native/none.exports"), "is not a file"),
            ("path outside the repository", manifest(device="../x.json"), "without '..'"),
            ("bad cxx_version", manifest(cxx_version="gcc-13"), "cxx_version must read like"),
        ):
            (serve / "native-build.toml").write_text(text)
            r = native("--check")
            check(f"manifest: {name}", r.returncode == 1 and want in r.stderr, r.stderr)
        saved_dev = dev.read_text()
        doc = json.loads(saved_dev)
        doc["files"]["libx.so"]["device_digest"] = "0" * 64
        dev.write_text(json.dumps(doc))
        (serve / "native-build.toml").write_text(manifest())
        r = native("--check")
        check("manifest: device_digest disagreeing with the hashes", r.returncode == 1
              and "device_digest does not match" in r.stderr, r.stderr)
        dev.write_text(saved_dev)

        nodev = t / "libnodev.so"
        nodev.write_bytes(b"\x7fELF\nHOST:x\n")
        r = run(DEVICE, "digest", "--cuobjdump", cuobj, str(nodev))
        check("device-sections: no device code is an error", r.returncode == 1 and "does not contain device code" in r.stderr, r.stderr)

    # Real libraries (optional): DEVICE_SECTIONS_VECTORS names a JSON file
    # {"cuobjdump": "<path>", "vectors": {"<library path>": "<device_digest>"}}.
    vec_file = os.environ.get("DEVICE_SECTIONS_VECTORS")
    if vec_file:
        spec = json.loads(Path(vec_file).read_text())
        for lib, want in spec["vectors"].items():
            r = subprocess.run([sys.executable, "-I", str(DEVICE), "digest", "--cuobjdump", spec["cuobjdump"], lib],
                               capture_output=True, text=True)
            check(f"vector {Path(lib).name} ({want[:12]})", r.returncode == 0 and r.stdout.strip() == want,
                  r.stdout + r.stderr)

    if failures:
        print(f"{len(failures)} failing: {', '.join(failures)}")
        sys.exit(1)
    print("NATIVE_BUILD_SELFTEST_OK")


if __name__ == "__main__":
    main()
