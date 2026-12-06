#!/usr/bin/env python3
"""Rebuild released TileLang cubins without -lineinfo and prove SASS identity (CPU only).

For every <ENV>/kernel.cubin under --assets (the tilelang-cubins release asset or a staged copy):
  1. find its TileLang 0.1.15 kernel-cache source: the cubin sha256 is looked up in the kernel ->
     binary map (cubin_sha256 -> kernel key + nvcc options); entries in regen_common.DERIVED_SPECS
     are rebuilt from their base source with the recorded rewrite,
  2. recompile kernels/<key>/device_kernel.cu with the same nvcc options minus -lineinfo (TileLang
     include roots passed relative to --tilelang-src unless --absolute-includes),
  3. compare `cuobjdump -sass` (address comments and banners removed) with the released image,
  4. scan the rebuilt cubin's printable strings (strings -n 6) for /home/ and /data/ paths,
  5. for sources whose device_assert messages carry absolute paths, also build a variant with
     those locations made repository-relative and report how its SASS differs.
Writes <out>/cubins/<ENV>/kernel.cubin, <out>/assert-relative/<ENV>/kernel.cubin (variants) and
the report (default <out>/no-lineinfo-report.json). Nothing is executed on a GPU.

Usage:
  verify_no_lineinfo.py --assets DIR --jit-cache DIR --tilelang-src DIR --out DIR
                        [--map FILE] [--nvcc PATH] [--jobs N] [--only ENV ...]
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cuda_binary_key  # noqa: E402
import regen_common as rc  # noqa: E402

DEFAULT_MAP = os.path.join(HERE, "jit-cache-kernel-to-cubin.relative.json")


def load_map(path, jit_cache, tilelang_src):
    if path and os.path.exists(path):
        return json.load(open(path))
    return cuda_binary_key.build_map(jit_cache, tilelang_src, relative=True)


def index_by_cubin(binmap):
    out = {}
    for key, v in binmap.items():
        for b in v["binaries"]:
            out.setdefault(b["cubin_sha256"], []).append((key, b))
    return out


def verify_one(env, shipped, a, binmap, by_sha):
    shipped_sha = rc.sha256_file(shipped)
    rec = dict(env=env, shipped_sha256=shipped_sha)
    derived = rc.DERIVED_SPECS.get(env)
    hits = by_sha.get(shipped_sha, [])
    if hits:
        keys = sorted({k for k, _ in hits})
        key, b = hits[0]
        rec["source_key"] = key
        if len(keys) > 1:
            rec["other_source_keys_same_cubin"] = keys[1:]
        options = b["options"]
        rewrite = None
    elif derived:
        key = derived["base_key"]
        bins = binmap.get(key, {}).get("binaries", [])
        if len(bins) != 1:
            raise RuntimeError(f"{env}: base key {key[:16]} has {len(bins)} binary-cache entries")
        rec["source_key"] = key
        rec["derived_from_source"] = dict(base_source_sha256=derived["base_source_sha256"],
                                          rewrite=derived["rewrite"], note=derived["note"])
        options = bins[0]["options"]
        rewrite = derived["rewrite"]
    else:
        rec.update(error="shipped cubin sha256 not found in the kernel -> binary map")
        return rec
    src_path = os.path.join(a.jit_cache, "linux-x86_64", "kernels", key, "device_kernel.cu")
    code = open(src_path).read()
    src_sha = rc.sha256_bytes(code.encode())
    expected_src = binmap.get(key, {}).get("device_kernel_sha256")
    rec["device_kernel_sha256"] = src_sha
    rec["device_kernel_sha256_matches_map"] = src_sha == expected_src
    if rewrite:
        code = rc.apply_rewrite(code, rewrite)
        rec["derived_source_sha256"] = rc.sha256_bytes(code.encode())
    opts = rc.expand_options(options, a.tilelang_src)
    rec["nvcc_options"] = rc.relativize_options(opts, a.tilelang_src)
    work = os.path.join(a.work, env)
    shutil.rmtree(work, ignore_errors=True)
    rel_inc = None if a.absolute_includes else a.tilelang_src
    cubin, cmd = rc.compile_tilelang(code, opts, os.path.join(work, "nolineinfo"), a.nvcc, lineinfo=False,
                                     tilelang_src=rel_inc)
    rec["nvcc_command"] = [os.path.basename(cmd[0])] + rc.relativize_options(cmd[1:-3], a.tilelang_src) + \
        ["-o", "kernel.cubin", "tvm_kernels.cu"]
    rec["nvcc_cwd"] = "${TILELANG_SRC}" if rel_inc else "(scratch directory)"
    dest = os.path.join(a.out, "cubins", env)
    os.makedirs(dest, exist_ok=True)
    shutil.copyfile(cubin, os.path.join(dest, "kernel.cubin"))
    rec["rebuilt_sha256"] = rc.sha256_file(cubin)
    rec["rebuilt_bytes"] = os.path.getsize(cubin)
    rec["shipped_bytes"] = os.path.getsize(shipped)
    sass_shipped = rc.normalized_sass(shipped, a.cuobjdump)
    sass_new = rc.normalized_sass(cubin, a.cuobjdump)
    same, changed, _ = rc.sass_diff(sass_shipped, sass_new)
    rec["sass_lines"] = len(sass_shipped)
    rec["sass_identical"] = same
    if not same:
        rec["sass_changed_lines"] = changed
    hits_new, abs_new = rc.host_path_strings(cubin)
    hits_old, _ = rc.host_path_strings(shipped)
    rec["path_strings_left"] = len(hits_new)
    rec["abs_path_strings_left"] = len(abs_new)
    rec["shipped_path_strings"] = len(hits_old)
    if hits_new:
        rec["path_strings_left_examples"] = sorted(set(hits_new))[:4]
    # assert-message source locations: build the repository-relative variant
    rel_code, n = rc.relativize_assert_paths(code)
    if n:
        vcubin, _ = rc.compile_tilelang(rel_code, opts, os.path.join(work, "assert-relative"), a.nvcc,
                                        lineinfo=False, tilelang_src=rel_inc)
        vdest = os.path.join(a.out, "assert-relative", env)
        os.makedirs(vdest, exist_ok=True)
        shutil.copyfile(vcubin, os.path.join(vdest, "kernel.cubin"))
        with open(os.path.join(vdest, "device_kernel.cu"), "w") as f:
            f.write(rel_code)
        vsass = rc.normalized_sass(vcubin, a.cuobjdump)
        vsame, vchanged, vonly_imm = rc.sass_diff(sass_shipped, vsass)
        vhits, vabs = rc.host_path_strings(vcubin)
        rec["assert_relative_variant"] = dict(
            replacements=n, source_sha256=rc.sha256_bytes(rel_code.encode()),
            rebuilt_sha256=rc.sha256_file(vcubin), rebuilt_bytes=os.path.getsize(vcubin),
            sass_identical=vsame, sass_changed_lines=vchanged, sass_total_lines=len(vsass),
            sass_differs_only_in_immediates=vonly_imm,
            sass_diff_vs_nolineinfo_rebuild=rc.sass_diff(sass_new, vsass)[1],
            path_strings_left=len(vhits), abs_path_strings_left=len(vabs),
            assert_messages=[s for s in rc.printable_strings(open(vcubin, "rb").read()) if " at " in s][:4])
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--assets", required=True, help="directory with <ENV>/kernel.cubin (TileLang images)")
    ap.add_argument("--jit-cache", default=os.environ.get("TILELANG_JIT_CACHE"), required=False,
                    help="TileLang 0.1.15 JIT cache root of the DeepInfer run ($TILELANG_JIT_CACHE)")
    ap.add_argument("--tilelang-src", default=os.environ.get("TILELANG_SRC"),
                    help="TileLang 0.1.15 source root used by that run ($TILELANG_SRC)")
    ap.add_argument("--map", default=DEFAULT_MAP,
                    help="kernel -> binary map (relative form); recomputed from --jit-cache if missing")
    ap.add_argument("--nvcc", default=rc.default_nvcc())
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="scratch directory (default <out>/work)")
    ap.add_argument("--report", default=None, help="default <out>/no-lineinfo-report.json")
    ap.add_argument("--absolute-includes", action="store_true",
                    help="pass the TileLang -I roots as absolute paths (TileLang's own form); __FILE__ in "
                         "TileLang headers then embeds the absolute TileLang root")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    if not a.jit_cache or not a.tilelang_src:
        ap.error("--jit-cache and --tilelang-src are required (or $TILELANG_JIT_CACHE / $TILELANG_SRC)")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    a.cuobjdump = rc.cuobjdump_for(a.nvcc)
    a.work = a.work or os.path.join(a.out, "work")
    a.report = a.report or os.path.join(a.out, "no-lineinfo-report.json")
    os.makedirs(a.work, exist_ok=True)
    binmap = load_map(a.map, a.jit_cache, a.tilelang_src)
    by_sha = index_by_cubin(binmap)
    envs = sorted(d for d in os.listdir(a.assets) if os.path.isfile(os.path.join(a.assets, d, "kernel.cubin")))
    if a.only:
        envs = [e for e in envs if e in set(a.only)]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(verify_one, e, os.path.join(a.assets, e, "kernel.cubin"), a, binmap, by_sha): e
                for e in envs}
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            try:
                results[e] = fut.result()
            except Exception as exc:  # report and continue with the other kernels
                results[e] = dict(env=e, error=str(exc))
            r = results[e]
            print(f"{e:52} sass_identical={r.get('sass_identical')} path_strings_left={r.get('path_strings_left')}"
                  f"{' ERROR ' + r['error'] if 'error' in r else ''}", flush=True)
    rows = [results[e] for e in envs]
    summary = dict(
        kernels=len(rows),
        sass_identical=sum(1 for r in rows if r.get("sass_identical")),
        zero_path_strings=sum(1 for r in rows if r.get("path_strings_left") == 0),
        errors=sum(1 for r in rows if "error" in r),
        with_path_strings=[r["env"] for r in rows if r.get("path_strings_left")],
        assert_relative_variants={r["env"]: {k: r["assert_relative_variant"][k] for k in (
            "sass_identical", "sass_changed_lines", "sass_total_lines", "sass_differs_only_in_immediates",
            "path_strings_left")} for r in rows if "assert_relative_variant" in r},
    )
    nvcc_version = rc.run_tool([a.nvcc, "--version"], rc.tool_env(a.nvcc), nice=False).stdout.strip().splitlines()[-1]
    json.dump(dict(description="TileLang release cubins rebuilt without -lineinfo; SASS compared with the "
                               "released images (cuobjdump -sass, address comments removed)",
                   nvcc=nvcc_version, compile="nvcc -ccbin=/usr/bin/g++ --cubin -O3 -arch=sm_100a <options> "
                                              "(TileLang 0.1.15 command without -lineinfo)",
                   include_roots="absolute" if a.absolute_includes else "relative to ${TILELANG_SRC} (nvcc cwd)",
                   summary=summary, entries=rows), open(a.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "assert_relative_variants"}))
    print(json.dumps(summary["assert_relative_variants"], indent=1))


if __name__ == "__main__":
    main()
