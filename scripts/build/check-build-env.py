#!/usr/bin/env python3
"""Every environment variable a build script of a model's binary reads is
declared by that model's kernels.toml (CPU, no compile).

For `--model M`, the build scripts are the build.rs files of the path
packages in `cargo tree -p inferground --features model-M,hw-HW,<[build]
features>`, exactly the feature set build.sh passes (a model in OWN_BINARY:
`cargo tree -p <its serve crate>` in its sub-workspace). Each variable they read
(`rerun-if-env-changed=NAME`, `env::var("NAME")`, `env::var_os("NAME")`,
`option_env!("NAME")`) must be one of:

  * set by the manifests: [build] env / repo_env / [build.hw.HW] env, or the
    `env` of an artifact (the model's kernels.toml and the extra manifests of
    the shared crates in the tree);
  * unset by them: [build] off;
  * a build-environment variable shared by every model
    (scripts/build/build-env-allowlist.txt: compilers, flags, toolchain
    locations, cargo's own variables).

Anything else is a switch the public build would silently leave at whatever
the caller's shell holds. Names built at run time (`format!` / loops) are not
seen; the allowlist documents the toolchain lists read that way.

  scripts/build/check-build-env.py --model dsv4pro [--hw b200x8]
  scripts/build/check-build-env.py --all        # models with a [build] table

Prints BUILD_ENV_OK / BUILD_ENV_FAIL (one line per undeclared variable).
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST = Path(__file__).resolve().with_name("build-env-allowlist.txt")
SERVE_DIRS = {
    "glm53": "models/glm53/b200x8/glm53-serve",
    "dsv4pro": "models/dsv4/b200x8/dsv4pro-serve",
    "dsv41f": "models/dsv41f/b200x8/dsv41f-serve",
    "hy4": "models/hy4/b200x8/hy4-serve",
    "hy4f": "models/hy4f/b200x8/hy4f-serve",
    "mxh3": "models/mxh3/b200x8/mxh3-serve",
    "mimo26f": "models/mimo26f/b200x8/mimo26f-serve",
    "glm53f": "models/glm53f/b200x8/glm53f-serve",
}
# Models whose inferground binary is built from their own sub-workspace:
# the sub-workspace, its serve crate, and the features build.sh passes.
OWN_BINARY = {
    "mxh3": ("models/mxh3/b200x8", "mxh3-serve", ["serve"]),
}
READS = [
    re.compile(r"rerun-if-env-changed=([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"env::var(?:_os)?\(\s*\"([A-Za-z_][A-Za-z0-9_]*)\"\s*\)"),
    re.compile(r"option_env!\(\s*\"([A-Za-z_][A-Za-z0-9_]*)\"\s*\)"),
]


def allowlist() -> list[str]:
    out = []
    for line in ALLOWLIST.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def manifest(path: Path) -> dict:
    return tomllib.loads(path.read_text("utf-8")) if path.is_file() else {}


def tree_packages(features: str, ws: str = ".", package: str = "inferground") -> list[Path]:
    r = subprocess.run(["cargo", "tree", "-q", "-p", package, "--features", features,
                        "-e", "normal,build", "--prefix", "none"],
                       cwd=ROOT / ws, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"check-build-env: cargo tree failed for --features {features}:\n{r.stderr}")
    dirs = set()
    for line in r.stdout.splitlines():
        m = re.search(r"\((/[^)]*)\)", line)
        if m:
            dirs.add(Path(m.group(1)))
    return sorted(dirs)


def reads_of(build_rs: Path) -> set[str]:
    text = build_rs.read_text("utf-8", errors="replace")
    names = set()
    for rx in READS:
        names.update(rx.findall(text))
    return names


def declared(docs: list[dict], hw: str) -> set[str]:
    out = set()
    for d in docs:
        b = d.get("build", {})
        out |= set(b.get("env", {})) | set(b.get("repo_env", {})) | set(b.get("off", []))
        out |= set(b.get("hw", {}).get(hw, {}).get("env", {}))
        out |= {a["env"] for a in d.get("artifact", []) if "env" in a}
    return out


def check(model: str, hw: str, allow: list[str], extra: list[str]) -> list[str]:
    serve = ROOT / SERVE_DIRS[model]
    doc = manifest(serve / "kernels.toml")
    more = [*doc.get("build", {}).get("features", []), *extra]
    if model in OWN_BINARY:
        ws, package, own = OWN_BINARY[model]
        pkgs = tree_packages(",".join([*own, *more]), ws, package)
    else:
        pkgs = tree_packages(",".join([f"model-{model}", f"hw-{hw}", *more]))
    docs = [doc] + [manifest(p / "kernels.toml") for p in pkgs if p.resolve() != serve.resolve()]
    ok = declared(docs, hw)
    problems = []
    for p in pkgs:
        rs = p / "build.rs"
        if not rs.is_file():
            continue
        for name in sorted(reads_of(rs)):
            if name in ok or any(fnmatch.fnmatchcase(name, pat) for pat in allow):
                continue
            problems.append(f"{model}: {rs.relative_to(ROOT)} reads {name}, which {SERVE_DIRS[model]}/kernels.toml "
                            f"neither sets nor lists in [build] off")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(SERVE_DIRS), action="append", default=[])
    ap.add_argument("--all", action="store_true", help="every model whose kernels.toml has a [build] table")
    ap.add_argument("--hw", default="b200x8")
    ap.add_argument("--features", default="", help="extra cargo features to resolve (probing only)")
    args = ap.parse_args()
    models = list(args.model)
    if args.all:
        for m, d in SERVE_DIRS.items():
            if "build" in manifest(ROOT / d / "kernels.toml"):
                models.append(m)
            else:
                print(f"BUILD_ENV_SKIP {m} (no [build] table in {d}/kernels.toml yet)")
    if not models and not args.all:
        ap.error("--model or --all is required")
    allow = allowlist()
    problems = []
    for m in dict.fromkeys(models):
        found = check(m, args.hw, allow, [f for f in args.features.split(",") if f])
        problems += found
        print(f"BUILD_ENV_{'OK' if not found else 'FAIL'} {m}")
    for p in problems:
        print(f"  {p}")
    print("BUILD_ENV_OK" if not problems else "BUILD_ENV_FAIL")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
