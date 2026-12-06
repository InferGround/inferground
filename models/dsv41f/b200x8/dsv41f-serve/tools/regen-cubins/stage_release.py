#!/usr/bin/env python3
"""Stage the harvested DSV41F cubins in the release-asset layout (CPU only, copies files only).

Reads the build_pins.py (base set) and build_pins_r11.py (DSpark set) output directories and writes
  <stage>/tilelang/<ENV>/kernel.cubin   (60 entries, regen_common.RELEASE_TILELANG)
  <stage>/deepgemm/<ENV>/kernel.cubin   (5 entries, regen_common.RELEASE_DEEPGEMM)
  <stage>/pins.tsv                      (env, sha256, bytes, pinned_in_rust, host_path_strings)
Release aliases (regen_common.RELEASE_ALIASES) are copies of their source directory's cubin.
Pass <stage>/tilelang and <stage>/deepgemm to scripts/oss/release-assets.py pack --stage.
With --reference DIR (a released dsv41f-cubins/ tree), also compares the SASS of every staged
cubin with the released one. With --rust-src DIR as well, it lists the cubins whose released
sha256 is pinned in the Rust sources (a `cubin_sha256` the engine checks at load) but whose
rebuilt sha256 differs: those pins must be updated before the rebuilt asset can ship.

Usage: stage_release.py --r10 DIR --r11 DIR --stage DIR [--reference DIR] [--rust-src DIR] [--nvcc PATH]
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regen_common as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r10", required=True, help="build_pins.py --out directory")
    ap.add_argument("--r11", required=True, help="build_pins_r11.py --out directory")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--reference", default=None, help="released dsv41f-cubins/ directory to compare SASS with")
    ap.add_argument("--rust-src", default=None, help="Rust sources whose pinned sha256 literals to check")
    ap.add_argument("--keep-reference-deepgemm", action="store_true",
                    help="stage the released DeepGEMM bytes when their SASS equals the rebuild and they hold no "
                         "host path (the public DeepGEMM cache yields other bytes for the same SASS, so this keeps "
                         "the Rust pins valid)")
    ap.add_argument("--nvcc", default=rc.default_nvcc(), help="cuobjdump is taken from the same directory")
    a = ap.parse_args()
    rust_pins = set()
    if a.rust_src:
        import re
        for root, _, files in os.walk(a.rust_src):
            for name in files:
                if name.endswith(".rs"):
                    rust_pins.update(re.findall(r'"([0-9a-f]{64})"', open(os.path.join(root, name), errors="replace").read()))
    manifests = {}
    for d in (a.r10, a.r11):
        p = os.path.join(d, "manifest.json")
        if os.path.exists(p):
            for env, e in json.load(open(p))["entries"].items():
                manifests[env] = (d, e)
    rows, problems = [], []
    cuobjdump = rc.cuobjdump_for(a.nvcc)
    for asset, envs in (("tilelang", rc.RELEASE_TILELANG), ("deepgemm", rc.RELEASE_DEEPGEMM)):
        for env in envs:
            src_env = rc.RELEASE_ALIASES.get(env, env)
            if src_env not in manifests or not manifests[src_env][1].get("new_cubin_sha256"):
                problems.append(f"{env}: not harvested ({src_env})")
                continue
            d, e = manifests[src_env]
            src = os.path.join(d, src_env, "kernel.cubin")
            ref_dg = os.path.join(a.reference, asset, env, "kernel.cubin") if a.reference else None
            if (asset == "deepgemm" and a.keep_reference_deepgemm and ref_dg and os.path.exists(ref_dg)
                    and not rc.host_path_strings(ref_dg)[1]
                    and rc.normalized_sass(ref_dg, cuobjdump) == rc.normalized_sass(src, cuobjdump)):
                src = ref_dg
            dest = os.path.join(a.stage, asset, env)
            os.makedirs(dest, exist_ok=True)
            shutil.copyfile(src, os.path.join(dest, "kernel.cubin"))
            hits, absolute = rc.host_path_strings(src)
            row = dict(asset=asset, env=env, sha256=rc.sha256_file(src), bytes=os.path.getsize(src),
                       pinned_in_rust=e.get("new_sha_pinned_in_rust"), host_path_strings=len(absolute))
            if src_env != env:
                row["alias_of"] = src_env
            if a.reference:
                ref = os.path.join(a.reference, asset, env, "kernel.cubin")
                if os.path.exists(ref):
                    row["reference_sha256"] = rc.sha256_file(ref)
                    row["reference_pinned_in_rust"] = row["reference_sha256"] in rust_pins if a.rust_src else None
                    row["sass_equal_to_reference"] = rc.normalized_sass(ref, cuobjdump) == \
                        rc.normalized_sass(src, cuobjdump)
                    if not row["sass_equal_to_reference"]:
                        problems.append(f"{env}: SASS differs from the reference image")
                else:
                    row["sass_equal_to_reference"] = None
            rows.append(row)
    with open(os.path.join(a.stage, "pins.tsv"), "w") as f:
        cols = ["asset", "env", "sha256", "bytes", "pinned_in_rust", "host_path_strings", "alias_of",
                "sass_equal_to_reference", "reference_sha256", "reference_pinned_in_rust"]
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    print(json.dumps(dict(staged=len(rows), not_pinned_in_rust=sum(1 for r in rows if not r["pinned_in_rust"]),
                          with_host_path_strings=[r["env"] for r in rows if r["host_path_strings"]],
                          needs_rust_pin_update=[r["env"] for r in rows if r.get("reference_pinned_in_rust")
                                                 and r["sha256"] != r.get("reference_sha256")],
                          problems=problems), indent=1))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
