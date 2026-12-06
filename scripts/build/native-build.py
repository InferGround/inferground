#!/usr/bin/env python3
"""Build a model's declared native libraries on the build host.

Some libraries may not be shipped in binary form (they compile code whose
licence forbids redistributing it), so `./build.sh` compiles them on the
user's machine from pinned inputs. A model declares them next to its
kernels.toml, in `models/<dir>/<model>-serve/native-build.toml`:

    schema = "inferground-native-build/1"

    [toolchain]
    nvcc = "13.0.88"          # `nvcc --version` must report exactly V13.0.88
    cxx = "any"               # host compiler: not pinned, recorded
    cxx_version = "13.3.0"    # optional: a warning when `$CXX -dumpfullversion` differs
    python = ">=3.11"         # optional; the scripts run with python3 -I

    [[build]]
    name = "fmha"                                  # unique; [a-z0-9_-]
    inputs = ["flashinfer-python"]                 # [[artifact]] names of kernels.toml
    script = "models/x/x-serve/native/build-fmha.py"   # repository-relative
    args = ["--wheel", "{input:flashinfer-python}", "--nvcc", "{nvcc}", "--cxx", "{cxx}",
            "--work", "{work}", "--out", "{out}"]
    outputs = [{ from = "libfmha.so", to = "x/sdk/libfmha.so",
                 required_exports = "models/x/x-serve/native/fmha.exports" }]  # optional
    device_hashes = "models/x/x-serve/native/fmha.device.json"

Inputs are artifacts of the model's kernels.toml that scripts/build/
fetch-artifacts.py has installed and sha-checked (a build input that is never
shipped is a `kind = "source"` artifact). Placeholders in `args`:

    {input:NAME}  the installed directory of artifact NAME
    {nvcc} {cxx}  the pinned nvcc and the host C++ compiler, through wrappers
                  that add the build's path maps (INFERGROUND_NVCC_PREFIX_MAP,
                  INFERGROUND_CC_PREFIX_MAP; see build.sh)
    {cuda}        the CUDA home of the pinned nvcc
    {work}        <out>/inferground-build/native/<model>-<name>/ (never shipped)
    {out}         {work}/out, emptied before the script runs
    {jobs}        how many compiler processes the script may run at once: --jobs
                  (build.sh passes its -j), else the CPUs this process may use,
                  capped by the memory available at JOB_MEMORY_GIB per job
                  (MemAvailable, and the cgroup limit inside a container); the
                  KEY does not include it

`--print-jobs` prints that default and exits (build.sh uses it when -j is not
given, for the cargo build too).

The pinned nvcc is the first of INFERGROUND_NATIVE_CUDA_HOME, CUDA_HOME,
/usr/local/cuda-<major.minor>, /usr/local/cuda whose nvcc reports exactly the
pinned release; INFERGROUND_NATIVE_CUDA_HOME, when set, must be that toolkit.
The host compiler is $CXX, else c++.

For each build: the inputs are checked, then a KEY over everything that can
change the result (input sha256s, the tree digest of the script's directory,
the device manifest, both compilers' versions, the path maps, this tool). An
unchanged KEY with every output installed skips the build. Otherwise the
script runs (`python3 -I` for a .py script, else executed directly; cwd
{work}, log {work}/build.log), every `from` must exist under {out}, the
device code of every output named in `device_hashes` must match it
(scripts/build/device-sections.py; host code is not pinned), and an ELF
output the manifest does not pin is an error. The outputs are then copied to
<out>/inferground-kernels/<to> (through a .part file), and
{work}/native-build.json records what was built, with the device_digest of
every pinned output. An output with `required_exports` (a repository file,
one symbol per line, `#` comments) must define at least those dynamic symbols
(`nm -D --defined-only`); other exports, such as the weak template instances
the host compiler chooses, are not checked.

These libraries go into the user's inferground-kernels/ only, never into a
release asset (scripts/oss/scan-release-assets.py).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

SCHEMA = "inferground-native-build/1"
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
STATE_FILE = ".inferground-artifact.json"
BUILD_KEYS = {"name", "inputs", "script", "args", "outputs", "device_hashes"}
TOOLCHAIN_KEYS = {"nvcc", "cxx", "cxx_version", "python"}
PLACEHOLDER = re.compile(r"\{([a-z]+)(?::([^{}]+))?\}")
SIMPLE = {"nvcc", "cxx", "cuda", "work", "out", "jobs"}
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
LOG_TAIL = 40
# Memory one compile job may take. Measured on the Hy4 build: the largest single processes are
# rustc (1.6 GiB) and cicc of a FlashInfer translation unit (1.5 GiB); four jobs at once peak at
# 2.7 GiB in all. The cap only matters on a machine with less than this per CPU, which would
# otherwise run out of memory and have its compilers killed.
JOB_MEMORY_GIB = 2


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fetch = _load("fetch-artifacts")
device = _load("device-sections")


def die(msg: str) -> None:
    print(f"native-build: error: {msg}", file=sys.stderr)
    sys.exit(1)


def log(msg: str) -> None:
    print(f"native-build: {msg}", file=sys.stderr)


def repo_file(rel: object, what: str, root: Path) -> Path:
    if not isinstance(rel, str):
        die(f"{what} must be a repository-relative path (string)")
    p = root / fetch.safe_rel(rel, what)
    if not p.is_file():
        die(f"{what}: {rel} is not a file of this repository")
    return p


def load_manifest(path: Path, artifacts: dict[str, dict], root: Path) -> tuple[dict, list[dict]]:
    try:
        doc = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        die(f"{path}: {e}")
    if doc.get("schema") != SCHEMA:
        die(f"{path}: schema must be {SCHEMA!r}")
    unknown = set(doc) - {"schema", "toolchain", "build"}
    if unknown:
        die(f"{path}: unknown top-level keys {sorted(unknown)}")
    tc = doc.get("toolchain")
    if not isinstance(tc, dict) or not isinstance(tc.get("nvcc"), str) or not re.fullmatch(r"\d+\.\d+\.\d+", tc["nvcc"]):
        die(f"{path}: [toolchain] nvcc = \"<major.minor.patch>\" is required")
    if set(tc) - TOOLCHAIN_KEYS:
        die(f"{path}: [toolchain]: unknown keys {sorted(set(tc) - TOOLCHAIN_KEYS)}")
    if "cxx_version" in tc and not (isinstance(tc["cxx_version"], str) and re.fullmatch(r"\d+(\.\d+)*", tc["cxx_version"])):
        die(f"{path}: [toolchain] cxx_version must read like \"13.3.0\"")
    if tc.get("cxx", "any") != "any":
        die(f"{path}: [toolchain] cxx: only \"any\" is supported (the host code is not pinned)")
    if "python" in tc:
        m = re.fullmatch(r">=(\d+)\.(\d+)", str(tc["python"]))
        if not m:
            die(f"{path}: [toolchain] python must read \">=MAJOR.MINOR\"")
        if sys.version_info[:2] < (int(m[1]), int(m[2])):
            die(f"{path}: python {tc['python']} is required, this is {sys.version.split()[0]}")
    builds = doc.get("build")
    if not isinstance(builds, list) or not builds:
        die(f"{path}: at least one [[build]] is required")
    names, dests = set(), set()
    for i, b in enumerate(builds):
        what = f"{path}: build #{i + 1}"
        if not isinstance(b, dict):
            die(f"{what} must be a table")
        if set(b) - BUILD_KEYS:
            die(f"{what}: unknown keys {sorted(set(b) - BUILD_KEYS)}")
        if not isinstance(b.get("name"), str) or not NAME.match(b["name"]) or b["name"] in names:
            die(f"{what}: `name` must be a unique name of [a-z0-9_-]")
        names.add(b["name"])
        what = f"{path}: build {b['name']!r}"
        inputs = b.get("inputs", [])
        if not isinstance(inputs, list) or not all(isinstance(n, str) for n in inputs):
            die(f"{what}: inputs must be a list of artifact names")
        for n in inputs:
            if n not in artifacts:
                die(f"{what}: input {n!r} is not an [[artifact]] of the model's kernels.toml")
        b["script_path"] = repo_file(b.get("script"), f"{what}: script", root)
        b["device_path"] = repo_file(b.get("device_hashes"), f"{what}: device_hashes", root)
        args = b.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            die(f"{what}: args must be a list of strings")
        for a in args:
            rest = PLACEHOLDER.sub("", a)
            if "{" in rest or "}" in rest:
                die(f"{what}: unbalanced brace in argument {a!r}")
            for m in PLACEHOLDER.finditer(a):
                if m[1] == "input":
                    if m[2] not in inputs:
                        die(f"{what}: {m[0]} names no entry of inputs")
                elif m[1] not in SIMPLE or m[2] is not None:
                    die(f"{what}: unknown placeholder {m[0]} (valid: {{input:NAME}}, "
                        + ", ".join(f"{{{s}}}" for s in sorted(SIMPLE)) + ")")
        outputs = b.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            die(f"{what}: outputs must list at least one {{ from, to }}")
        for o in outputs:
            if (not isinstance(o, dict) or not {"from", "to"} <= set(o) <= {"from", "to", "required_exports"}
                    or not all(isinstance(v, str) for v in o.values())):
                die(f"{what}: every output is {{ from = \"...\", to = \"...\" }} (optional required_exports = \"...\")")
            if "required_exports" in o:
                o["exports_path"] = repo_file(o["required_exports"], f"{what}: output required_exports", root)
            fetch.safe_rel(o["from"], f"{what}: output from")
            fetch.safe_rel(o["to"], f"{what}: output to")
            if o["to"] in dests:
                die(f"{what}: output to {o['to']!r} is written twice")
            dests.add(o["to"])
        try:
            dev = device.load(b["device_path"])
        except ValueError as e:
            die(f"{what}: {e}")
        if dev["nvcc"] != tc["nvcc"]:
            die(f"{what}: {b['device_hashes']} was made with nvcc {dev['nvcc']}, the toolchain pins {tc['nvcc']}")
        froms = {PurePosixPath(o["from"]).name: o for o in outputs}
        if len(froms) != len(outputs):
            die(f"{what}: two outputs share a file name")
        stray = set(dev["files"]) - set(froms)
        if stray:
            die(f"{what}: {b['device_hashes']} pins {sorted(stray)}, which are not outputs")
        b["pinned"] = set(dev["files"])
    return tc, builds


def nvcc_release(nvcc: Path) -> str | None:
    try:
        r = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"release \d+\.\d+, V(\d+\.\d+\.\d+)", r.stdout)
    return m[1] if r.returncode == 0 and m else None


def find_cuda(want: str, search: list[Path], model: str, build: str) -> Path:
    hint = "set INFERGROUND_NATIVE_CUDA_HOME or CUDA_HOME"
    mm = ".".join(want.split(".")[:2])
    explicit = os.environ.get("INFERGROUND_NATIVE_CUDA_HOME")
    if explicit:
        got = nvcc_release(Path(explicit) / "bin" / "nvcc")
        if got != want:
            die(f"{model} needs CUDA {mm} (nvcc V{want}) to build {build}: INFERGROUND_NATIVE_CUDA_HOME={explicit}"
                f" has {'nvcc V' + got if got else 'no working nvcc'}")
        return Path(explicit)
    seen = []
    for c in search:
        got = nvcc_release(c / "bin" / "nvcc")
        if got == want:
            return c
        if got:
            seen.append(f"{c} (V{got})")
    found = f" (found: {', '.join(seen)})" if seen else ""
    die(f"{model} needs CUDA {mm} (nvcc V{want}) to build {build}: {hint}{found}")
    raise AssertionError


def tool_version(cmd: Path) -> str:
    r = subprocess.run([str(cmd), "--version"], capture_output=True, text=True)
    return (r.stdout or r.stderr).strip()


def wrapper(path: Path, var: str, real: Path) -> None:
    """The compiler_wrapper of build.sh: runs REAL with the arguments in $VAR
    (separated by \\x1f, read when the wrapper runs) before its own."""
    real_q = "'" + str(real).replace("'", "'\\''") + "'"
    path.write_text("#!/usr/bin/env bash\n"
                    f"IFS=$'\\x1f' read -ra m <<<\"${{{var}:-}}\"\n"
                    f"exec {real_q} \"${{m[@]}}\" \"$@\"\n")
    path.chmod(0o755)


def installed_inputs(b: dict, artifacts: dict[str, dict], kernels: Path) -> dict[str, Path]:
    out = {}
    for n in b["inputs"]:
        a = artifacts[n]
        base = {"runtime": kernels / "runtime", "kernel": kernels, "source": kernels.parent / "inferground-sources"}[a["kind"]]
        d = base / a["dest"]
        try:
            st = json.loads((d / STATE_FILE).read_text())
        except (OSError, json.JSONDecodeError):
            die(f"native build {b['name']!r}: input {n!r} is not installed at {d} (fetch the artifacts first)")
        if st.get("sha256") != a["sha256"]:
            die(f"native build {b['name']!r}: input {n!r} at {d} has sha256 {st.get('sha256')},"
                f" kernels.toml says {a['sha256']} (fetch the artifacts again)")
        out[n] = d
    return out


def build_key(b: dict, tc: dict, artifacts: dict[str, dict], nvcc: Path, cxx: Path) -> str:
    h = hashlib.sha256()
    for line in (
        SCHEMA,
        json.dumps({k: b[k] for k in sorted(BUILD_KEYS) if k in b}, sort_keys=True, default=str),
        *(f"required-exports {o['required_exports']} {fetch.sha256_file(o['exports_path'])}" for o in b["outputs"] if "required_exports" in o),
        json.dumps(tc, sort_keys=True),
        *(f"input {n} {artifacts[n]['sha256']}" for n in b["inputs"]),
        f"script-dir {fetch.tree_digest(b['script_path'].parent)}",
        f"device {fetch.sha256_file(b['device_path'])}",
        f"nvcc {tool_version(nvcc)}",
        f"cxx {cxx} {tool_version(cxx)}",
        f"nvcc-map {os.environ.get('INFERGROUND_NVCC_PREFIX_MAP', '')}",
        f"cc-map {os.environ.get('INFERGROUND_CC_PREFIX_MAP', '')}",
        f"tools {fetch.sha256_file(Path(__file__))} {fetch.sha256_file(HERE / 'device-sections.py')}",
    ):
        h.update(line.encode() + b"\n")
    return h.hexdigest()


def check_exports(what: str, lib: Path, o: dict) -> None:
    want = {l.strip() for l in o["exports_path"].read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")}
    nm = shutil.which("nm")
    if nm is None:
        die(f"{what}: nm (binutils) is required to check the exports of {lib.name}")
    r = subprocess.run([nm, "-D", "--defined-only", "--format=posix", str(lib)], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"{what}: nm -D {lib.name} failed: {r.stderr.strip()}")
    got = {line.split()[0] for line in r.stdout.splitlines() if line.split()}
    missing = sorted(want - got)
    if missing:
        die(f"{what}: {lib.name} does not export {missing[:10]}{' ...' if len(missing) > 10 else ''}"
            f" (listed in {o['required_exports']})")


def cxx_warning(what: str, tc: dict, cxx: Path) -> None:
    if "cxx_version" not in tc:
        return
    r = subprocess.run([str(cxx), "-dumpfullversion"], capture_output=True, text=True)
    got = r.stdout.strip() if r.returncode == 0 else ""
    if got != tc["cxx_version"]:
        log(f"warning: {what}: {cxx} is version {got or 'unknown'}, the model was pinned with {tc['cxx_version']}"
            " (host code may differ; device code is checked)")


def is_elf(p: Path) -> bool:
    with open(p, "rb") as f:
        return f.read(4) == b"\x7fELF"


def available_memory(meminfo: Path = Path("/proc/meminfo"), cgroup: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Bytes this process can still use: MemAvailable, lowered to what is left under the cgroup
    v2 limit when there is one (inside a container). None when neither can be read."""
    avail = None
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        limit = (cgroup / "memory.max").read_text().strip()
        if limit != "max":
            room = max(0, int(limit) - int((cgroup / "memory.current").read_text()))
            avail = room if avail is None else min(avail, room)
    except (OSError, ValueError):
        pass
    return avail


def default_jobs(cpus: int | None = None, memory: int | None = -1) -> tuple[int, str]:
    """The CPUs this process may use, capped at one job per JOB_MEMORY_GIB of available memory
    (at least 1), and the reason in words."""
    cpus = cpus if cpus is not None else len(os.sched_getaffinity(0))
    memory = available_memory() if memory == -1 else memory
    if memory is None:
        return cpus, f"{cpus} CPUs, available memory unknown"
    jobs = max(1, min(cpus, memory // (JOB_MEMORY_GIB << 30)))
    return jobs, f"{cpus} CPUs, {memory / 2**30:.1f} GiB available, {JOB_MEMORY_GIB} GiB per job"


def run_build(model: str, b: dict, tc: dict, artifacts: dict[str, dict], out_dir: Path, search: list[Path],
              jobs: int) -> None:
    name, what = b["name"], f"{model} native build '{b['name']}'"
    kernels = out_dir / "inferground-kernels"
    inputs = installed_inputs(b, artifacts, kernels)
    cuda = find_cuda(tc["nvcc"], search, model, name)
    cxx_name = os.environ.get("CXX") or "c++"
    cxx_real = shutil.which(cxx_name)
    if cxx_real is None:
        die(f"{what} needs a C++ compiler: {cxx_name} not found (set CXX)")
    cxx_real = Path(cxx_real)
    work = out_dir / "inferground-build" / "native" / f"{model}-{name}"
    out = work / "out"
    key = build_key(b, tc, artifacts, cuda / "bin" / "nvcc", cxx_real)
    dests = [kernels / o["to"] for o in b["outputs"]]
    key_file = work / "KEY"
    if key_file.is_file() and key_file.read_text().strip() == key and all(d.is_file() for d in dests):
        log(f"{what}: up to date ({', '.join(o['to'] for o in b['outputs'])})")
        return

    bindir = work / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    key_file.unlink(missing_ok=True)
    wrapper(bindir / "nvcc", "INFERGROUND_NVCC_PREFIX_MAP", cuda / "bin" / "nvcc")
    wrapper(bindir / "cxx", "INFERGROUND_CC_PREFIX_MAP", cxx_real)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    values = {"nvcc": str(bindir / "nvcc"), "cxx": str(bindir / "cxx"), "cuda": str(cuda),
              "work": str(work), "out": str(out), "jobs": str(jobs)}

    def subst(m: re.Match) -> str:
        return str(inputs[m[2]]) if m[1] == "input" else values[m[1]]

    args = [PLACEHOLDER.sub(subst, a) for a in b["args"]]
    script = b["script_path"]
    cmd = [sys.executable, "-I", str(script), *args] if script.suffix == ".py" else [str(script), *args]
    env = dict(os.environ, CUDA_HOME=str(cuda), PATH=f"{bindir}:{cuda / 'bin'}:{os.environ.get('PATH', '')}")
    log_path = work / "build.log"
    log(f"{what}: {b['script']} (nvcc V{tc['nvcc']} at {cuda}, {cxx_real}); log {log_path}")
    cxx_warning(what, tc, cxx_real)
    with open(log_path, "w") as lf:
        rc = subprocess.run(cmd, cwd=work, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = log_path.read_text(errors="replace").splitlines()[-LOG_TAIL:]
        print("\n".join(tail), file=sys.stderr)
        die(f"the {model} native build '{name}' failed ({b['script']}, exit {rc}); log: {log_path}")

    built = {}
    for o in b["outputs"]:
        p = out / o["from"]
        if not p.is_file():
            die(f"{what} did not produce {o['from']}")
        built[PurePosixPath(o["from"]).name] = p
    for o in b["outputs"]:
        if "required_exports" in o:
            check_exports(what, out / o["from"], o)
    unpinned = sorted(n for n, p in built.items() if n not in b["pinned"] and is_elf(p))
    if unpinned:
        die(f"{what}: {unpinned} are ELF files that {b['device_hashes']} does not pin")
    try:
        digests = device.check(cuda / "bin" / "cuobjdump", b["device_path"], [built[n] for n in sorted(b["pinned"])], what)
    except (ValueError, device.Mismatch) as e:
        die(str(e))

    record = {"model": model, "build": name, "key": key, "nvcc": tc["nvcc"], "cuda": str(cuda),
              "cxx": str(cxx_real), "cxx_version": tool_version(cxx_real),
              "outputs": [{"from": o["from"], "to": o["to"], "sha256": fetch.sha256_file(out / o["from"]),
                           **({"device_digest": digests[n]} if (n := PurePosixPath(o["from"]).name) in digests else {})}
                          for o in b["outputs"]]}
    for o, d in zip(b["outputs"], dests):
        d.parent.mkdir(parents=True, exist_ok=True)
        part = d.with_name(d.name + ".part")
        shutil.copy2(out / o["from"], part)
        os.replace(part, d)
    fetch.write_atomic(work / "native-build.json", json.dumps(record, indent=1) + "\n")
    fetch.write_atomic(key_file, key + "\n")
    log(f"{what} -> " + ", ".join(str(d) for d in dests))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model")
    ap.add_argument("--manifest", type=Path, help="the model's native-build.toml")
    ap.add_argument("--kernels-manifest", type=Path, help="the model's kernels.toml")
    ap.add_argument("--out", type=Path, help="directory of the inferground binary")
    ap.add_argument("--jobs", type=int, help="compiler processes at once ({jobs}; default: --print-jobs)")
    ap.add_argument("--print-jobs", action="store_true",
                    help="print the default --jobs (CPUs, capped by available memory) and exit")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--cuda-search", type=Path, action="append",
                    help="CUDA homes tried after INFERGROUND_NATIVE_CUDA_HOME (default: CUDA_HOME,"
                         " /usr/local/cuda-<major.minor>, /usr/local/cuda)")
    ap.add_argument("--check", action="store_true", help="validate the manifests and exit")
    args = ap.parse_args()
    if args.print_jobs:
        jobs, why = default_jobs()
        log(f"default jobs {jobs} ({why})")
        print(jobs)
        return
    missing = [f"--{n.replace('_', '-')}" for n in ("model", "manifest", "kernels_manifest", "out") if getattr(args, n) is None]
    if missing:
        ap.error("the following arguments are required: " + ", ".join(missing))
    if args.jobs is not None and args.jobs < 1:
        ap.error("--jobs must be at least 1")
    _, arts = fetch.load_manifest(args.kernels_manifest)
    artifacts = {a["name"]: a for a in arts}
    tc, builds = load_manifest(args.manifest, artifacts, args.repo_root.resolve())
    if args.check:
        print(f"NATIVE_BUILD_MANIFEST_OK {args.manifest} ({len(builds)} builds)")
        return
    if args.cuda_search is not None:
        search = args.cuda_search
    else:
        mm = ".".join(tc["nvcc"].split(".")[:2])
        search = [Path(p) for p in (os.environ.get("CUDA_HOME"), f"/usr/local/cuda-{mm}", "/usr/local/cuda") if p]
    if args.jobs is None:
        jobs, why = default_jobs()
        log(f"jobs {jobs} ({why})")
    else:
        jobs = args.jobs
    for b in builds:
        run_build(args.model, b, tc, artifacts, args.out.resolve(), search, jobs)


if __name__ == "__main__":
    main()
