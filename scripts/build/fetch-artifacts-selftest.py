#!/usr/bin/env python3
"""Self-test of scripts/build/fetch-artifacts.py: the [build] table and the
`env` keys of every artifact kind (build.env / build.off / build.features),
offline, from file:// archives made in a temporary directory.

Prints FETCH_ARTIFACTS_SELFTEST_OK, or the first failing case and exits 1.
"""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

FETCH = Path(__file__).resolve().with_name("fetch-artifacts.py")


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


def run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(FETCH), *args], capture_output=True, text=True)


def entry(name: str, kind: str, url: Path, sha: str, dest: str, extra: str = "") -> str:
    return (f'[[artifact]]\nname = "{name}"\nkind = "{kind}"\nversion = "1"\nurl = "file://{url}"\n'
            f'sha256 = "{sha}"\ndest = "{dest}"\nunpack = "tar"\nstrip_components = 1\n{extra}\n')


def main() -> None:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail and not ok else ''}")
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="fetch-selftest-") as tmp:
        t = Path(tmp)
        (t / "repo" / "models" / "x" / "vendor").mkdir(parents=True)
        sha = tarball(t / "a.tar.gz", {"lib/liba.so": "a", "include/a.h": "a"})
        arts = (entry("rt", "runtime", t / "a.tar.gz", sha, "rt", 'env = "RT_DIR"\nenv_subdir = "lib"')
                + entry("k", "kernel", t / "a.tar.gz", sha, "m/k", 'env = "K_DIR"\nenv_subdir = "lib"')
                + entry("src", "source", t / "a.tar.gz", sha, "src", 'env = "SRC_INC"\nenv_subdir = "include"'))
        good = t / "good.toml"
        good.write_text(arts + '[build]\nenv = { IG_ON = "1" }\nrepo_env = { VENDOR = "models/x/vendor" }\n'
                        'off = ["IG_OFF", "IG_OFF_OUT"]\nfeatures = ["serve/engine"]\n'
                        '[build.hw.b200x8]\nenv = { IG_ARCH = "100a" }\n')
        out = t / "out"
        common = ["--cache", str(t / "cache"), "--offline", "--repo-root", str(t / "repo")]
        r = run(["--manifest", str(good), "--out", str(out), "--hw", "b200x8", *common])
        check("fetch with [build]", r.returncode == 0, r.stderr)
        src = out / "inferground-sources"
        env = {}
        if r.returncode == 0:
            for f in ("build.env", "build.switches"):
                env.update(l.split("=", 1) for l in (src / f).read_text().splitlines())
            check("switches apart from paths", (src / "build.switches").read_text().split() == ["IG_ON=1", "IG_ARCH=100a"])
        kroot = (out / "inferground-kernels").resolve()
        check("static env", env.get("IG_ON") == "1" and env.get("IG_ARCH") == "100a", str(env))
        check("repo_env", env.get("VENDOR") == str((t / "repo" / "models/x/vendor").resolve()), str(env))
        check("runtime env", env.get("RT_DIR") == str(kroot / "runtime/rt/lib"), str(env))
        check("kernel env", env.get("K_DIR") == str(kroot / "m/k/lib"), str(env))
        check("source env", env.get("SRC_INC") == str(src.resolve() / "src/include"), str(env))
        if r.returncode == 0:
            check("off", (src / "build.off").read_text().split() == ["IG_OFF", "IG_OFF_OUT"])
            check("features", (src / "build.features").read_text().split() == ["serve/engine"])

        r = run(["--manifest", str(good), "--out", str(out), *common])
        env2 = dict(l.split("=", 1) for l in (src / "build.switches").read_text().splitlines())
        check("no --hw: no hw values", r.returncode == 0 and "IG_ARCH" not in env2, r.stderr)

        empty = t / "empty"
        r = run(["--manifest", str(good), "--out", str(empty), "--hw", "b200x8", "--build-env-only", *common])
        check("--build-env-only needs the install", r.returncode != 0 and "not a directory" in r.stderr, r.stderr)
        r = run(["--manifest", str(good), "--out", str(empty), "--hw", "b200x8", "--build-env-only",
                 "--allow-missing", *common])
        env3 = {}
        if r.returncode == 0:
            for f in ("build.env", "build.switches"):
                env3.update(l.split("=", 1) for l in (empty / "inferground-sources" / f).read_text().splitlines())
        check("--allow-missing keeps the static values", env3.get("IG_ON") == "1" and "RT_DIR" not in env3, r.stderr)
        r = run(["--manifest", str(good), "--out", str(out), "--hw", "b200x8", "--build-env-only", *common])
        check("--build-env-only after an install", r.returncode == 0, r.stderr)

        def refused(name: str, text: str, needle: str, extra_manifest: str | None = None) -> None:
            m = t / f"{name.replace(' ', '-')}.toml"
            m.write_text(text)
            args = ["--manifest", str(m), "--out", str(t / "neg"), "--hw", "b200x8", *common]
            if extra_manifest is not None:
                e = t / f"{name.replace(' ', '-')}-extra.toml"
                e.write_text(extra_manifest)
                args += ["--extra-manifest", str(e)]
            r = run(args)
            check(f"refuses {name}", r.returncode != 0 and needle in r.stderr, r.stderr.strip())

        refused("set and off", '[build]\nenv = { A = "1" }\noff = ["A"]\n', "listed in [build] off")
        refused("hw value vs model value", '[build]\nenv = { A = "1" }\n[build.hw.b200x8]\nenv = { A = "2" }\n',
                "conflicts")
        refused("two manifests", '[build]\nenv = { A = "1" }\n', "conflicts", '[build]\nenv = { A = "2" }\n')
        refused("artifact env also in [build]",
                entry("k", "kernel", t / "a.tar.gz", sha, "k", 'env = "A"') + '[build]\noff = ["A"]\n',
                "also set or unset")
        refused("two artifacts, one env",
                entry("k", "kernel", t / "a.tar.gz", sha, "k", 'env = "A"')
                + entry("k2", "kernel", t / "a.tar.gz", sha, "k2", 'env = "A"'), "also set by artifact")
        refused("bad variable", '[build]\nenv = { "A-B" = "1" }\n', "not a variable name")
        refused("multi-line value", '[build]\nenv = { A = "1\\n2" }\n', "one-line string")
        refused("unknown [build] key", '[build]\nflags = []\n', "unknown keys")
        refused("repo_env outside", '[build]\nrepo_env = { A = "../x" }\n', "without '..'")
        refused("missing repo dir", '[build]\nrepo_env = { A = "models/none" }\n', "not a directory")
        refused("env_subdir without env",
                entry("k", "kernel", t / "a.tar.gz", sha, "k", 'env_subdir = "lib"'), "env_subdir needs env")

    if failures:
        print(f"FETCH_ARTIFACTS_SELFTEST_FAIL ({len(failures)}: {', '.join(failures)})")
        sys.exit(1)
    print("FETCH_ARTIFACTS_SELFTEST_OK")


if __name__ == "__main__":
    main()
