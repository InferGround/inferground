#!/usr/bin/env python3
"""Harvest the pinned DSV41F device cubins (the base set) from DeepInfer's JIT caches (CPU only).

For every env var the Rust engine reads (<dir>/kernel.cubin), this script
  1. locates the DeepInfer kernel the Rust code expects (TileLang kernel-cache entry, or the
     DeepGEMM JIT cache entry for the vocabulary head),
  2. verifies its identity against what the Rust source records (source sha256 / cache key /
     byte length) and, where nothing is recorded, against the Rust launch contract
     (symbols, argument count/sizes, geometry constants in the device source, host launch),
  3. finds the cubin TileLang/DeepGEMM compiled from that exact source (binary-cache key
     recomputed from source + nvcc options), recompiles the same source with the same nvcc
     flags and compares SASS with it and with the image embedded in the kernel-cache
     executable.so,
  4. writes <out>/<ENV>/kernel.cubin, <out>/manifest.json and <out>/pins.tsv.

Release builds (the default, --no-lineinfo) deliver the recompiled cubin built without
-lineinfo and with the TileLang include roots passed relative to --tilelang-src: SASS is
identical to TileLang's own -lineinfo build, but no .debug_line / .nv.merc.debug_line (and so
no build-host path) is emitted. --lineinfo restores TileLang's exact command and delivers the
binary-cache cubin itself.

Every location is a command-line option (see --help); nothing defaults to a host-specific
path. The --previous-pins / --pinned-json options are for the internal reconciliation against
an earlier pin set only (see INTERNAL-ONLY.txt) and are not needed to regenerate the release.

Never touches a GPU: CUDA_VISIBLE_DEVICES is forced empty, nothing compiled is executed.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cubin_inspect  # noqa: E402
import cuda_binary_key  # noqa: E402
import extract_embedded_cubin  # noqa: E402
import host_launch  # noqa: E402
import regen_common as rc  # noqa: E402

# Placeholder for the root of an earlier pin set (internal reconciliation only, --previous-pins).
EX = "${PREVIOUS_PINS}"

# Set by configure() from the command line.
OUT = None          # --out
TMP = None          # --work
JIT = None          # --jit-cache (TileLang 0.1.15 JIT cache root)
KERNELS = None
BINARIES = None
TILELANG_SRC = None  # --tilelang-src (TileLang root the JIT cache was produced with)
KEY_ROOT = None     # --tilelang-key-root (that root's path in the binary-cache key, if the tree moved)
DG_CACHES = []      # --deepgemm-cache (searched in order)
RUST = os.path.normpath(os.path.join(HERE, "..", "..", "..", "ds41f-cli", "src"))  # --rust-src
PREVIOUS_PINS = None  # --previous-pins (internal)
NVCC = None         # --nvcc
LINEINFO = False    # --lineinfo / --no-lineinfo
RELATIVE_INCLUDES = True  # --absolute-includes clears it
RELATIVIZE_ASSERTS = False  # --relativize-assert-paths
ENV = {}


def add_common_args(ap):
    """Options shared by build_pins.py and build_pins_r11.py (environment variables give defaults)."""
    ev = os.environ.get
    ap.add_argument("--jit-cache", default=ev("TILELANG_JIT_CACHE"),
                    help="TileLang 0.1.15 JIT cache root of the DeepInfer run, the directory holding "
                         "linux-x86_64/kernels and cuda-binaries ($TILELANG_JIT_CACHE)")
    ap.add_argument("--tilelang-src", default=ev("TILELANG_SRC"),
                    help="TileLang 0.1.15 source root used by that run (holds 3rdparty/cutlass and src/); "
                         "must be the same absolute path, it is part of TileLang's binary-cache key ($TILELANG_SRC)")
    ap.add_argument("--tilelang-key-root", default=None,
                    help="the absolute TileLang root the JIT run used, when that tree now lives at --tilelang-src: "
                         "binary-cache keys are recomputed with this path, nvcc compiles from --tilelang-src "
                         "(default: --tilelang-src)")
    ap.add_argument("--deepgemm-cache", action="append", default=None,
                    help="DeepGEMM JIT cache directory holding sm100_bf16_gemm.<key>/ (repeatable, searched in "
                         "order; default $DEEPGEMM_CACHE, else <jit-cache>/../../deep_gemm/cache)")
    ap.add_argument("--rust-src", default=ev("DS41F_RUST_SRC", RUST),
                    help="ds41f-cli/src of the Rust engine (default: the one in this repository)")
    ap.add_argument("--out", default=ev("DS41F_REGEN_OUT"), help="output directory ($DS41F_REGEN_OUT)")
    ap.add_argument("--work", default=None, help="scratch directory (default <out>/.work)")
    ap.add_argument("--nvcc", default=rc.default_nvcc(),
                    help="nvcc of CUDA 13.2 (default $NVCC, else $CUDA_HOME/bin/nvcc, CUDA_HOME default "
                         "/usr/local/cuda); cuobjdump is taken from the same directory")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-lineinfo", dest="lineinfo", action="store_false", default=False,
                   help="(default) deliver the recompiled cubin built without -lineinfo")
    g.add_argument("--lineinfo", dest="lineinfo", action="store_true",
                   help="TileLang's exact command (-lineinfo); deliver the binary-cache cubin, which embeds "
                        "the build host's paths")
    ap.add_argument("--absolute-includes", action="store_true",
                    help="no-lineinfo builds: pass the TileLang -I roots as absolute paths (TileLang's form); "
                         "__FILE__ in TileLang headers then embeds the absolute TileLang root")
    ap.add_argument("--relativize-assert-paths", action="store_true",
                    help="no-lineinfo builds: rewrite absolute source locations in device_assert messages to "
                         "repository-relative ones before compiling (changes the device source text; SASS "
                         "unchanged, see README)")
    ap.add_argument("--previous-pins", default=None,
                    help="internal: root of an earlier pin set to compare SASS with (optional)")
    ap.add_argument("envs", nargs="*", help="only these env names")


def configure(a):
    global OUT, TMP, JIT, KERNELS, BINARIES, TILELANG_SRC, KEY_ROOT, DG_CACHES, RUST, PREVIOUS_PINS, NVCC, ENV
    global LINEINFO, RELATIVE_INCLUDES, RELATIVIZE_ASSERTS
    missing = [n for n in ("jit_cache", "tilelang_src", "out") if not getattr(a, n)]
    if missing:
        sys.exit("missing required option(s): " + ", ".join("--" + m.replace("_", "-") for m in missing))
    OUT = os.path.abspath(a.out)
    TMP = os.path.abspath(a.work or os.path.join(OUT, ".work"))
    JIT = os.path.abspath(a.jit_cache)
    KERNELS = os.path.join(JIT, "linux-x86_64", "kernels")
    BINARIES = os.path.join(JIT, "cuda-binaries")
    TILELANG_SRC = a.tilelang_src.rstrip("/")
    KEY_ROOT = (a.tilelang_key_root or TILELANG_SRC).rstrip("/")
    caches = a.deepgemm_cache or ([os.environ["DEEPGEMM_CACHE"]] if os.environ.get("DEEPGEMM_CACHE") else
                                  [os.path.normpath(os.path.join(JIT, "..", "..", "deep_gemm", "cache"))])
    DG_CACHES = [os.path.abspath(c) for c in caches]
    RUST = os.path.abspath(a.rust_src)
    PREVIOUS_PINS = os.path.abspath(a.previous_pins) if a.previous_pins else None
    NVCC = a.nvcc
    LINEINFO = a.lineinfo
    RELATIVE_INCLUDES = not a.lineinfo and not a.absolute_includes
    RELATIVIZE_ASSERTS = a.relativize_assert_paths and not a.lineinfo
    os.makedirs(TMP, exist_ok=True)
    ENV = rc.tool_env(NVCC, TMP)
    cubin_inspect.CUOBJDUMP = rc.cuobjdump_for(NVCC)


def binary_map(relative=False):
    """cuda_binary_key.build_map with the keys computed from --tilelang-key-root; the absolute
    options handed to the recompile name --tilelang-src, where the headers are now."""
    result = cuda_binary_key.build_map(JIT, KEY_ROOT, relative=relative)
    if not relative and KEY_ROOT != TILELANG_SRC:
        for entry in result.values():
            for b in entry["binaries"]:
                b["options"] = [o.replace(KEY_ROOT, TILELANG_SRC) for o in b["options"]]
    return result


def previous_path(path):
    """Resolve a ${PREVIOUS_PINS}/... spec path; None when no earlier pin set was given."""
    if path is None or not path.startswith(EX):
        return path
    if not PREVIOUS_PINS:
        return None
    return PREVIOUS_PINS + path[len(EX):]


def deepgemm_dir(entry):
    for c in DG_CACHES:
        d = os.path.join(c, entry)
        if os.path.exists(os.path.join(d, "kernel.cubin")):
            return d
    raise RuntimeError(f"DeepGEMM cache entry {entry} not found in {DG_CACHES}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fsha(path):
    with open(path, "rb") as f:
        return sha(f.read())


def mhc(env, key, src, symbol, args, cubin_old, old_dir, launch):
    return dict(env=env, kind="tilelang", rust="native_mhc_expand.rs", jit_key=key,
                recorded=dict(source_sha256=src, cache_key=key), symbols={symbol: args},
                old_pin=dict(sha256=cubin_old, path=f"{EX}/{old_dir}/candidate-exact.cubin"),
                rust_launch=launch)


SPECS = [
    # ---- mHC / RMSNorm family: Rust records source_sha256 + TileLang cache_key ----
    mhc("DS41F_R10_NATIVE_MHC_EXPAND_DIR", "e3f8be7f35a8cf0260af94bcc6e322d46f08c93a11e974f845a2d9747d9a99c6",
        "a4ba282d3f94230bf7251691b36f0049ca27164babc8d1942250b57e14647872", "expand_to_mhc_fwd_cuda_kernel",
        ["output", "input", "n"], "be461bf8df7e2b74d5b5c6196e658b3b0d1298e7aacfd2fbba98e75c316ba205",
        "dsv41f-r9-tilelang-expand-mhc-v1", "threads 128, smem 0, PDL"),
    mhc("DS41F_R10_NATIVE_MHC_APPLY_DIR", "fdf2e900028c8c5ab3ae564b5d19ae89830b13fd7b7a64da17e75d351f1d13c7",
        "3756abb4018d475fe4307105c69444fd68b953b2ea85c6d4078c771662272e28", "mhc_pre_apply_mix_fwd_cuda_kernel",
        ["mix", "output", "input", "n"], "75bc13cd821d8daefb5e2168b933d82fc250e89456610072a042adf9267ef3d5",
        "dsv41f-r9-tilelang-mhc-pre-apply-mix-fwd-cuda-3756abb4-v1", "threads 64, smem 8192, PDL"),
    mhc("DS41F_R10_NATIVE_MHC_POST_DIR", "4329d32b9def212c6a27c336ab16bedb649a0361ce2028c6bdfbc254f0227080",
        "2ac71b953676b8ac0a2f7afa1dd15422aaed0579f36946fda0a309221bfa0408", "mhc_post_fwd_cuda_kernel",
        ["comb", "trunk", "post", "input", "output", "n"], "0af2a8bae31df3c557faf1a81b90f6ed16e6f5ce43dc9d901b25ea4c6057adbe",
        "dsv41f-r9-tilelang-mhc-post-fwd-cuda-2ac71b95-v1", "threads 128, smem 20480, PDL"),
    mhc("DS41F_R10_NATIVE_MHC_REDUCE_DIR", "29a0adab7e4051d6cea47e08e74ed2ca7b7d2e240d8d386c057b352f442eebe7",
        "cef81ebb346d4c69089e82ac95581bc304e391d77ba8a2b3415a781e3af4411b",
        "mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel",
        ["out", "mul", "partial_mul", "sqrsum", "partial_sqrsum", "n"],
        "19f35722f6264fc354ec38c0e8cfd43bb371c457ccde6d9d156ac8245a4a6715",
        "dsv41f-r9-tilelang-mhc-reduce-partials-and-rmsnorm-fwd-cuda-cef81ebb-v1", "threads 32, smem 0, PDL"),
    mhc("DS41F_R10_NATIVE_MHC_SPLIT_DIR", "a9fd208fc38f0b85189670eea15a893888157d8627da3a6e7e78e10293a82a72",
        "b3b0b50958bf55c4ad51c645b372cf421eae79ba1208b2033c7a84437fe6fe70", "mhc_pre_split_mixes_fwd_cuda_kernel",
        ["comb_out", "mixes", "base", "scale", "post_out", "pre_out", "n"],
        "8f7094c65aa903fac398ccfedf406cde5c9fd9827a35cb9b6ba6ef152e5b8ffa",
        "dsv41f-r9-tilelang-mhc-pre-split-mixes-fwd-cuda-b3b0b509-v1", "threads 128, smem 0, PDL"),
    mhc("DS41F_R10_NATIVE_MHC_SINKHORN_DIR", "bb68b5256c80527612774347f6e98add5c9673609b06bd1dff1fe96f1ac226af",
        "4e9a7a5f05ff1c756be60ffe2704b9d9173c0040383bbe7be4f34e67b7742823", "mhc_sinkhorn_fwd_cuda_kernel",
        ["comb", "out", "n"], "0017f8f330ec54fb2ee5bfd7879fb684d31a8cd7399ac80c9d268fcf0bc8160e",
        "dsv41f-r9-tilelang-mhc-sinkhorn-fwd-cuda-4e9a7a5f-v1", "threads 128, smem 0, PDL"),
    mhc("DS41F_R10_NATIVE_TAIL_NORM_DIR", "16f427a395e3998811c8d6d0cc96afd797e62678a15dc9c7c91e2b81ded69c9e",
        "067cae6cb2e4177fc2ebd4bdc6fce7f99b0212a407880f6fc49b70ada2ee7379", "_norm_kernel",
        ["w", "x", "y", "batch", "n", "x_batch_stride", "y_batch_stride"],
        "ce6f60ca4ba461b86fdc99f3de73c3bb4af6dfd21551cfa1c335b16909b5610c",
        "dsv41f-r9-tilelang-norm-tl-067cae6c-v1", "threads 128, smem 512, PDL"),
    mhc("DS41F_R10_NATIVE_ATTN_NORM_DIR", "3800378d008ea351d4aaf5903172364fe6c80818e8ca149148b1fd7c595f0371",
        "3cf85c00f9b0f64148ac008c29dff99544f3400645b1b13f423b86c40431e0ac", "_norm_kernel",
        ["sf_ptr", "w", "x", "fp8_ptr", "bf16_ptr", "batch", "n", "x_stride", "bf16_stride", "fp8_stride"],
        "3d13d4f8880a6dd57373ddc61e5ad42885fd93b2cacdc6f39c453b6c65140af2",
        "dsv41f-r9-tilelang-norm-tl-3cf85c00-v1", "threads 128, smem 512, PDL"),
    mhc("DS41F_R10_NATIVE_QA_NORM_DIR", "ff0471c52a068ece21faa8d94097ffda40efbd58a285092d747f8aea9b4ddb15",
        "53ea1463bab963c571ad1ae633dcf307833c0cec5e49fb40834801c5523f31b8", "_norm_kernel",
        ["sf_ptr", "w", "x", "fp8_ptr", "batch", "n", "x_batch_stride", "fp8_batch_stride"],
        "dd59bab362a87d1a3c7c539b469d2192f0a1c0d792bb85137a4f67d2c358b58c",
        "dsv41f-r9-tilelang-norm-tl-53ea1463-v1", "threads 32, smem 0, grid [1,1,1], PDL"),
    mhc("DS41F_R10_NATIVE_QA_NORM_WIDTH8_DIR", "776812cd36074f98cb9213d5558b15643d3dc18599eb6352a45a4be50842402e",
        "41c044894b55fa639d565f973d3917ba2ae1fa0891d0732502b85baa79a61b8e", "_norm_kernel",
        ["sf_ptr", "w", "x", "fp8_ptr", "batch", "n", "x_batch_stride", "fp8_batch_stride"],
        "de565ac0bcca335209a4723af0de711b35c8ce64c199ba92269c3b005a6b82eb",
        "dsv41f-r9-tilelang-norm-tl-41c04489-v1", "threads 32, smem 0, grid [rows,1,1], input pitch 1792, PDL"),
    # ---- Original CA gathers: Rust records ORIGINAL_CA_SOURCE + per-page cache keys ----
    dict(env="DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_64_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="5fb1f9189f4642a70e0211669386a631a51d2b0b1150503809558044cf103adc",
         recorded=dict(source_sha256="76be5d7faa95fde3000e4d23e61a31d34d136a45828f5b5e72011ad68754983d",
                       cache_key="5fb1f9189f4642a70e0211669386a631a51d2b0b1150503809558044cf103adc"),
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count",
                                                  "scale_block_stride"]},
         rust_launch="grid [segments, page/32=2, 1], threads 256, smem 0, block stride ORIGINAL_CA_BLOCK_STRIDE=114048",
         note="new in this revision (no previous pin); same device source as the 128-row image"),
    dict(env="DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_128_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="125487fc1670fa5ba1b85aad91f8545840a819a20059a61f4a07feb69390fa8b",
         recorded=dict(source_sha256="76be5d7faa95fde3000e4d23e61a31d34d136a45828f5b5e72011ad68754983d",
                       cache_key="125487fc1670fa5ba1b85aad91f8545840a819a20059a61f4a07feb69390fa8b"),
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count",
                                                  "scale_block_stride"]},
         rust_launch="grid [segments, page/32=4, 1], threads 256, smem 0, block stride ORIGINAL_CA_BLOCK_STRIDE=114048",
         note="new in this revision (no previous pin); same device source as the 64-row image"),
    # ---- Engram hash: Rust records CUDA_SOURCE_SHA256 + NATIVE_CACHE_KEY ----
    dict(env="DS41F_R10_NATIVE_ENGRAM_HASH_DIR", kind="tilelang", rust="native_engram_hash.rs",
         jit_key="eb8bd5208a852df3d032895af148bdbf0d04974f96be6b4f118f93f1f1063011",
         recorded=dict(source_sha256="5644f23366597a39690619a6f7b9c246f8da371b88b9e17db80b40d957ecbd0d",
                       cache_key="eb8bd5208a852df3d032895af148bdbf0d04974f96be6b4f118f93f1f1063011"),
         symbols={"engram_hash_kernel_cuda_kernel": ["multipliers", "ngram_token_ids", "offsets", "output",
                                                     "vocab_sizes", "num_tokens"]},
         old_pin=dict(sha256="05f5877d81df44131fe8b4a4909b48cdb3c1e7c600eab7f969f13219d332ed42",
                      path=f"{EX}/dsv41f-r10-native-engram-hash-05f5877d81df44131fe8/kernel.cubin"),
         rust_launch="grid [ceil(tokens/32), 2, 1], threads 32, smem 0, PDL"),
    # ---- no identity recorded in Rust: identified via previous-revision pin + launch contract ----
    dict(env="DS41F_R10_NATIVE_DECODE_SWA_DIR", kind="tilelang", rust="decode_native_kv.rs",
         jit_key="305261478f76ddda53548f01ed53243d71f618e9b971cd63de6d87141c9badd9",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "quant", "sf", "cos", "positions", "sin", "slots", "weight", "x", "rope_stride", "rows",
             "block_count", "quant_stride", "sf_stride", "block_stride", "x_stride"]},
         checks=["fp8_e4_t* cache_quant", "(num_blocks * 129)", "(slot / 129)"],
         old_pin=dict(sha256="68e5103fad39a24b1470484e8b73186f2a41627a1050aaf3797b55dc92c46727",
                      path=f"{EX}/dsv41f-r10-native-decode-swa-68e5103fad39a24b1470/kernel.cubin"),
         rust_launch="grid ceil(n/4), threads 128, smem 512; 129-row FP8 ring, sf_stride 528, no pre-RoPE output",
         excluded="4 other 15-arg FP8 SWA variants in the cache differ only in ring rows (134/397/400/402)"),
    dict(env="DS41F_R10_NATIVE_DECODE_MAIN_R1_DIR", kind="tilelang", rust="decode_native_kv.rs",
         jit_key="2051307fa506925221a67233f51a4b4222406412ddc942d13db3edb34ba3bbc9",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "quant", "sf", "cos", "pre_rope", "positions", "sin", "slots", "weight", "x", "rope_stride", "rows",
             "block_count", "quant_stride", "sf_stride", "block_stride", "x_stride"]},
         checks=["fp4_e2_t* cache_quant", "bfloat16_t* out_bf16", "(num_blocks * 128)", "(slot >> 7)"],
         old_pin=dict(sha256="d6256218af9f90859066d6c9021d5710a212a7c7e0274d4abe7177760f888765",
                      path=f"{EX}/dsv41f-r10-native-decode-main_r1-d6256218af9f90859066/kernel.cubin"),
         rust_launch="grid ceil(n/4), threads 128, smem 512; C1 128-row FP4 pages with pre-RoPE BF16 output",
         excluded="R2 variant e2a92610 differs only in 64-row page constants"),
    dict(env="DS41F_R10_NATIVE_DECODE_MAIN_R2_DIR", kind="tilelang", rust="decode_native_kv.rs",
         jit_key="e2a926102939a6480fe6edc71a3bfb6e53515d0614eea352874d6592274923ef",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "quant", "sf", "cos", "pre_rope", "positions", "sin", "slots", "weight", "x", "rope_stride", "rows",
             "block_count", "quant_stride", "sf_stride", "block_stride", "x_stride"]},
         checks=["fp4_e2_t* cache_quant", "bfloat16_t* out_bf16", "(num_blocks * 64)", "(slot >> 6)"],
         old_pin=dict(sha256="71d906b538ddfc5acfee10a0af4ef818d4319f4a6ec46bafaef42a0a32b966bd",
                      path=f"{EX}/dsv41f-r10-native-decode-main_r2-71d906b538ddfc5acfee/kernel.cubin"),
         rust_launch="grid ceil(n/4), threads 128, smem 512; C2 64-row FP4 pages with pre-RoPE BF16 output",
         excluded="R1 variant 2051307f differs only in 128-row page constants"),
    dict(env="DS41F_R10_NATIVE_DECODE_COMPRESS_R2_DIR", kind="tilelang", rust="decode_native_kv.rs",
         jit_key="002cddaa1b54ae07c6dde9cee4b657a94b605c60e7c18ac902976618fd9188f0",
         symbols={"_compress_and_update_state_decode_kernel": [
             "lengths", "output", "latent", "score", "slots", "state", "latent_stride(i64)", "score_stride(i64)",
             "ring", "state_stride(i64)", "rows"],
             "_compress_and_update_state_decode_kernel_1": [
             "lengths", "output", "slots", "state", "ring", "state_stride(i64)", "rows"]},
         checks=["int64_t latent_stride0", "int64_t score_stride0"],
         old_pin=dict(sha256="b68f5ac9641c1710de10103afd0f3ba5d022b5c625f6ba9f35da9b969e6eec97",
                      path=f"{EX}/dsv41f-r10-native-decode-compress_r2-b68f5ac9641c1710de10/kernel.cubin"),
         rust_launch="store: grid [n], threads 32; reduce: grid [n], threads 128; smem 0",
         excluded="only decode compressor entry in the cache"),
    dict(env="DS41F_R10_NATIVE_FUSED_SAMPLER_DIR", kind="tilelang", rust="decode_native_sampler.rs",
         jit_key="ca071aac425e4e0420bb02f11cc679f319b1446636d12528029ed66d3c0d90c1",
         symbols={"_fused_sample_kernel": ["logits", "lse", "temperatures", "logits_stride", "temperature_stride",
                                           "count"],
                  "_fused_sample_kernel_1": [
             "token", "logits", "logprobs", "lse", "position", "seed", "temperatures", "top_k", "top_p",
             "top_k_stride", "logits_stride", "logprobs_stride", "top_p_stride", "seed_offset", "temperature_stride",
             "count"]},
         checks=["129280"],
         host_checks=["((int64_t)67584)", "((int64_t)38016)", "((int64_t)256)"],
         old_pin=dict(sha256="8fcba0ae6bf8e3cd0a065fb07a59337af3c2a7e3b81ff6e9ade018e555e2966f",
                      path=f"{EX}/dsv41f-r10-native-sampler-fused-8fcba0ae6bf8e3cd0a06/kernel.cubin",
                      source=f"{EX}/dsv41f-r9-sampler-cache-review-v1/candidate-compiler-input.cu",
                      source_sha256="ea83b1c1e878d2024c2a0fb2362f664fe3be6d99f8041dce6c7442dfa968f060",
                      sass_equal_expected=False),
         rust_launch="threads 256; LSE smem 67584, sample smem 38016; vocab 129280; 1-32 rows",
         excluded="490164fb (128 threads, 4144 B smem) and 8fa49dc3 (25-arg MTP verify) do not match",
         note=("TileLang emits scratch-buffer identifiers in nondeterministic order for this kernel: every DeepInfer "
               "process produced a different (semantically equivalent) CUDA text for the same native key ca071aac "
               "(8 distinct SASS variants in one binary cache). The exact variant behind the earlier pin is not "
               "recorded anywhere, so byte/SASS identity with that pin cannot be established.")),
    dict(env="DS41F_R10_NATIVE_ENGRAM_TEXT_GATE_DIR", kind="tilelang", rust="native_engram_gate.rs",
         jit_key="85e02b5e4d72d0654e3de4a4f2356f98745d02ee736b9ee0e4eebf722676ac56",
         symbols={"engram_gate_fwd_kernel_cuda_kernel": ["kv", "trunk", "weight", "num_tokens"]},
         checks=["(int64_t)5120"],
         host_checks=["((int64_t)592)", "((int64_t)14336)"],
         old_pin=dict(sha256="74faaf2897624c0212bd5a4207ad918f547fefc8361c03fa6bae7f27c7c35c98",
                      path=f"{EX}/dsv41f-r10-native-engram-text-gate-74faaf2897624c0212bd/kernel.cubin"),
         rust_launch="grid [4, 592, 1], threads 32, smem 14336, requires 148 SMs",
         excluded="10859529 is the image-mask (5-arg) gate, not the text-only gate"),
    dict(env="DS41F_R10_NATIVE_ENGRAM_FUSED_WEIGHT_DIR", kind="tilelang", rust="native_engram_gate.rs",
         jit_key="3bfbdebb684a05e1",
         symbols={"engram_fused_weight_kernel_cuda_kernel": ["weight_embed", "weight_fused", "weight_hidden"]},
         old_pin=dict(sha256="f6490ef64f797eca5966371a1efefb5deff7019387dc153005cf7947e3c546cf",
                      path=f"{EX}/dsv41f-r10-native-engram-fused-weight-f6490ef64f797eca5966/kernel.cubin"),
         rust_launch="grid [4, 20, 1], threads 32, smem 0",
         excluded="only fused-weight entry in the cache"),
    dict(env="DS41F_R10_NATIVE_TOKEN_EMBEDDING_DIR", kind="tilelang", rust="native_token_embedding.rs",
         jit_key="328055890181abe0",
         symbols={"_gather_kernel": ["index", "input", "output", "rows", "vocab"]},
         checks=["(int64_t)10240)"],
         old_pin=dict(sha256="46505ee492cf3d31521d53ded7eca6e6fb52188ce90a8d4945cbfdf49d54a10e",
                      path=f"{EX}/dsv41f-r10-native-token-embedding-46505ee492cf3d31521d/kernel.cubin"),
         rust_launch="grid [rows], threads 256, smem 0; BF16 rows of 5120 (10240 bytes), vocab 129280",
         excluded="6 other _gather_kernel entries use other row widths (1024/2048/4096/16384/40960 B)"),
    dict(env="DS41F_R10_NATIVE_PREFILL_COMPRESS_R2_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="ed6629dd5fbff265",
         symbols={"_compress_and_update_state_prefill_kernel": [
             "mapping", "cu_c", "cu_k", "cu_q", "output", "latent", "score", "state_slots", "state",
             "latent_stride(i64)", "score_stride(i64)", "ring", "state_stride(i64)", "total_c"],
             "_compress_and_update_state_prefill_kernel_1": [
             "cu_k", "cu_q", "latent", "score", "state_slots", "state", "latent_stride(i64)", "seqs",
             "score_stride(i64)", "ring", "state_stride(i64)", "total_q"]},
         old_pin=dict(sha256="f7652c6239680993ffb165d986d9f990e90943c08de5597d39f801eba1fabc60",
                      path=f"{EX}/dsv41f-r10-batch-prefill-compress-r2-f7652c6239680993ffb1/kernel.cubin"),
         rust_launch="main: grid [total_c], threads 64; tail: grid [seqs, min(32, ring, total_q)], threads 256",
         excluded="only prefill compressor entry in the cache"),
    dict(env="DS41F_R10_NATIVE_PREFILL_LOAD_SWA_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="dac524e336a8fb63",
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count", "row_stride",
                                                  "block_stride", "row_stride", "block_stride"]},
         checks=["fp8_e4_t* kv_cache_value", ") < 129) &&"],
         old_pin=dict(sha256="24c275c09b9837a29358f38253664db346371d288c11407bdf800ad8cf42d569",
                      path=f"{EX}/dsv41f-r10-batch-prefill-load-swa-24c275c09b9837a29358/kernel.cubin"),
         rust_launch="grid [segments, 5, 1], threads 256; 129-row ring, 528-byte records",
         excluded="0195d870/24517e3a/cdce0415/dfb8ab3d bound other ring sizes (397/201/25x8/67)"),
    dict(env="DS41F_R10_NATIVE_PREFILL_SWA_CAST_BACK_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="2804bc68cab11afd",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "cos", "out", "positions", "sin", "weight", "input", "rope_stride", "rows", "input_stride"]},
         checks=["bfloat16_t* out_bf16", "int x_stride_n"],
         old_pin=dict(sha256="461c6bf935a2dfa48bac81a19529b40c789b486dc69b3a570535337b0ef411e3",
                      path=f"{EX}/dsv41f-r10-batch-prefill-swa-cast-back-461c6bf935a2dfa48bac/kernel.cubin"),
         rust_launch="grid ceil(total_q/4), threads 128, smem 512; input stride 512 or 1792 (runtime arg)",
         excluded="only 9-arg (no-cache) norm/RoPE/cast-back entry in the cache"),
    dict(env="DS41F_R10_NATIVE_PREFILL_STORE_SWA_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="af84c76fba14d449",
         symbols={"_store_kv_cache_kernel": ["input", "scales", "values", "slots", "rows", "blocks", "row_stride",
                                             "block_stride", "row_stride", "block_stride"]},
         checks=["/ 129) + ((slot_idx", "fp8_e4_t* kv_cache_value"],
         old_pin=dict(sha256="cd01d1a4102be34ca8b25ca05081f03184adf6fb5e3eb55125c29d231c7bec6c",
                      path=f"{EX}/dsv41f-r10-batch-prefill-store-swa-cd01d1a4102be34ca8b2/kernel.cubin"),
         rust_launch="grid ceil(total_q/8), threads 64, smem 0; 129-row ring",
         excluded="09c76a51/751dca7f/8edff4bd/d0034e5e differ only in ring rows (400/134/402/397)"),
    dict(env="DS41F_R10_NATIVE_PREFILL_CAT_INDEX_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="1247cc8870644fd2",
         symbols={"_kv_index_cat_kernel": ["ca", "ca_out", "swa", "swa_out", "current", "history", "rows"]},
         checks=["640"],
         old_pin=dict(sha256="38683190340864a2cd218138120262a0b24f2e8a97a0b578e794ade17da42f80",
                      path=f"{EX}/dsv41f-r10-batch-prefill-cat-index-38683190340864a2cd21/kernel.cubin"),
         rust_launch="grid ceil(total_q/4), threads 128; output [total_q, 128+512] I32",
         excluded="only _kv_index_cat_kernel entry in the cache"),
    dict(env="DS41F_R10_NATIVE_PREFILL_EXPAND_SWA_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="9ce7768a6d185f9e",
         symbols={"_expand_swa_index_kernel": ["output", "pivots", "rows"]},
         old_pin=dict(sha256="848c47dd67349b6fc4f975271fa0b4659d99ae1a6d76dad40a4e912c470a8ce6",
                      path=f"{EX}/dsv41f-r10-batch-prefill-expand-swa-848c47dd67349b6fc4f9/kernel.cubin"),
         rust_launch="grid ceil(total_q/4), threads 128; output [total_q, 128] I32",
         excluded="only _expand_swa_index_kernel entry in the cache"),
    dict(env="DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_64_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="42c560132db9ed2b",
         symbols={"_load_paged_kv_cache_kernel": ["output_value", "cache_scale", "cache_value", "output_scale",
                                                  "segments", "count", "sf_stride", "sf_block_stride",
                                                  "value_stride", "value_block_stride"]},
         checks=["& 63)", "int* kv_sf"],
         old_pin=dict(sha256="3fdb50b0280c5c85a5896772f434dc7b7710836f1541c15894c543a46e283eb5",
                      path=f"{EX}/dsv41f-r10-batch-prefill-load-index-k-64-3fdb50b0280c5c85a589/kernel.cubin"),
         rust_launch="grid [segments, 1, 1], threads 256; 64-row index-K pages, page stride from the host",
         excluded="aa440aa7 is the 128-row variant"),
    dict(env="DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_128_DIR", kind="tilelang", rust="prefill_batch_kernels.rs",
         jit_key="aa440aa7dc3bd702",
         symbols={"_load_paged_kv_cache_kernel": ["output_value", "cache_scale", "cache_value", "output_scale",
                                                  "segments", "count", "sf_stride", "sf_block_stride",
                                                  "value_stride", "value_block_stride"]},
         checks=["& 127)", "int* kv_sf"],
         old_pin=dict(sha256="08ad47865731f1e56baea479cb257271a383cd4596f87f7a742326e35f4165c2",
                      path=f"{EX}/dsv41f-r10-batch-prefill-load-index-k-128-08ad47865731f1e56bae/kernel.cubin"),
         rust_launch="grid [segments, 1, 1], threads 256; 128-row index-K pages, page stride from the host",
         excluded="42c56013 is the 64-row variant"),
    dict(env="DS41F_R10_NATIVE_INDEX_K_DIR", kind="tilelang", rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp",
         jit_key="93c6d3ab54ec5919",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "cache", "cache+page*64", "cos", "positions", "cos+32", "slots", "norm", "projected", "64", "rows",
             "blocks", "128", "4", "page_stride", "128"]},
         single_kernel=True,
         checks=["fp4_e2_t* cache_quant", "(num_blocks * 64)", "(slot >> 6)"],
         old_pin=dict(sha256="52548fb32d50a95d65f9d394a4f397f319c6745dbe4a40c489198678af8c2729",
                      path=f"{EX}/dsv41f-r10-native-index-k-52548fb32d50a95d65f9/kernel.cubin"),
         rust_launch=("DeepJIT Kernel::load (cubin must hold exactly one kernel); grid ceil(rows/16), threads 128, "
                      "smem 2560, PDL; ratio-2 64-row pages"),
         excluded="94c5cef7 is the 128-row (C1) variant"),
    dict(env="DS41F_R10_NATIVE_INDEX_K_C1_DIR", kind="tilelang", rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp",
         jit_key="94c5cef7a535b012",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "cache", "cache+page*64", "cos", "positions", "cos+32", "slots", "norm", "projected", "64", "rows",
             "blocks", "128", "4", "page_stride", "128"]},
         single_kernel=True,
         checks=["fp4_e2_t* cache_quant", "(num_blocks * 128)", "(slot >> 7)"],
         old_pin=dict(sha256="a55fb7ec5ff7b9004e59d3a137f0ae4db034e8cbc0e8f6c12072dafd5c8bba6e",
                      path=f"{EX}/dsv41f-r10-native-index-k-a55fb7ec5ff7b9004e59/kernel.cubin"),
         rust_launch=("DeepJIT Kernel::load (cubin must hold exactly one kernel); grid ceil(rows/16), threads 128, "
                      "smem 2560, PDL; ratio-1 128-row pages"),
         excluded="93c6d3ab is the 64-row (C2) variant"),
    # ---- DeepGEMM vocabulary head: Rust records source_sha256, DeepGEMM cache key and byte length ----
    dict(env="DS41F_R10_NATIVE_HEAD_SMALL_DIR", kind="deepgemm", rust="native_head.rs",
         dg_entry="sm100_bf16_gemm.49da89cded24b95cc5408465102a01e2",
         recorded=dict(source_sha256="31019542fd0824a44a4bdd0f2d7d4bf0dfea91c78a1d8cb3cb34bfbd5441d12f",
                       cache_key="49da89cded24b95cc5408465102a01e2", bytes=42456),
         rust_launch="rows 1/2/4/8/16; single-kernel cubin loaded by d41f_native_head_load (148 SMs)"),
    dict(env="DS41F_R10_NATIVE_HEAD_WIDE_DIR", kind="deepgemm", rust="native_head.rs",
         dg_entry="sm100_bf16_gemm.67ce895a0b9a1ad4056cced68e4d4c13",
         dg_alt=[f"{EX}/dsv41f-r9-dg-cache-dec47230e422/jit/cache/sm100_bf16_gemm.67ce895a0b9a1ad4056cced68e4d4c13/kernel.cubin"],
         recorded=dict(source_sha256="dec47230e42290b3b0f777ccd04208473dc11aacf703760436f987fbd290efe2",
                       cache_key="67ce895a0b9a1ad4056cced68e4d4c13", bytes=43560),
         rust_launch="rows 24/32; single-kernel cubin loaded by d41f_native_head_load (148 SMs)"),
]


# ---- round 2: pins reached through model40::native_index_transform_folder (C++ DeepJIT loader) ----
# Every folder is consumed by ds41f-shim d41f_lib_vendor.cpp::load_native_index_transform, which reads
# only <folder>/kernel.cubin: without a symbol it requires exactly one kernel (DeepJIT Kernel::load,
# cuLibraryGetKernelCount == 1); with a symbol it resolves cuLibraryGetKernel(<symbol>).
SPECS2 = [
    dict(env="DS41F_R10_NATIVE_INDEX_Q_DIR", kind="tilelang", round=2, expected="b252749ce4a8a8cd3b39ead026ff7bd4adfa04df46f7f7b1551b97ef4f2cc56c",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="032d954afed0b6cf",
         symbols={"_fused_norm_rope_hadamard_cast_store_kvcache_kernel": [
             "cos", "packed", "scales", "positions", "cos+32", "projected", "64", "rows", "128", "row_stride(4096|36864)"]},
         single_kernel=True, checks=["fp4_e2_t* out_quant", "uchar* out_sf", "int x_stride_h"],
         host_checks=["((int64_t)(n * 2))", "((int64_t)2560)"],
         old_pin=dict(sha256="275a2376d21d6f8d7e41a3269cb5f48b3cbeb0630956d328a51ea432afd0c843",
                      path=f"{EX}/dsv41f-r9-tilelang-fused-norm-rope-hadamard-cast-store-kvcache-tl-b4a4ed5d-v1/candidate-exact.cubin",
                      note=("the previous Rust pin 2eac7b6c (dsv41f-r10-native-index-q-2eac7b6c.../kernel.cubin, 30200 B) is a "
                            "truncated prefix of this 30480-B r9 build of the same native key 032d954a; its program headers "
                            "are missing and cuobjdump cannot read it, so the complete r9 image is used for the SASS comparison")),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="d41f_r10_native_index_q_strided: grid rows*2, threads 128, smem 2560, PDL; row stride 4096 or 36864 (runtime arg)",
         excluded="7d91904f has the same 10-arg signature but grid n / smem 5120 (different head tiling)"),
    dict(env="DS41F_R10_NATIVE_SWA_INDEX_DIR", kind="tilelang", round=2, expected="c6d29fd0490ee5e97f9d2442a7f2acdc7152d5553fbe5f56ae5f8f49dc76ac7e",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="f6ec0aeb806e9cda",
         symbols={"_load_kv_index_kernel": ["indices", "offset_lengths", "batch"]},
         single_kernel=True, checks=["int broadcast_var_1 = 129;", "(offset / 129)"],
         old_pin=dict(sha256="c7f940e0d6941619a7464ce830c855fc24d6f082fb35a0a0fd1a694ed1c528fd",
                      path=f"{EX}/dsv41f-r9-tilelang-load-kv-index-tl-0d110674-v1/candidate-exact.cubin"),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="d41f_r10_native_swa_index = load_kv_index_tl(128, 129): grid batch, threads 128, smem 0",
         excluded="702e5d38/a7d4e839/c294c833/a09caad8 use rings 400/397/134/402"),
    dict(env="DS41F_R10_NATIVE_INDEX_CONVERT_64_DIR", kind="tilelang", round=2, expected="3f1542a456df4ddb0d5ed33c9cb2386fdaef6754f69ce2ecf687f8d6a7202183",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="4c3165fc13f9a741",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)128) + (((int64_t)x) >> (int64_t)6))] * 64) + (x & 63))"],
         old_pin=dict(sha256="48c129995715e9b56aab20650ec1502213b6a75edbbed28cc27d71bf9edecdf8",
                      path=f"{EX}/dsv41f-r10-native-index-convert-p64-48c129995715e9b56aab/kernel.cubin"),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 128, 64): grid (1, batch), threads 128, smem 0; table width 128",
         excluded="cc6cb4c9 is page 128; 0b721b6c/66753792/dea062cc/fd9034a0 use table widths 192/8256"),
    dict(env="DS41F_R10_NATIVE_INDEX_CONVERT_128_DIR", kind="tilelang", round=2, expected="dcf0c99c5bd937103bb500c678752431ded589875623186a3d9d3e03dd1949f0",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="cc6cb4c9db16e0e9",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)128) + (((int64_t)x) >> (int64_t)7))] * 128) + (x & 127))"],
         old_pin=dict(sha256="b47399683ac690ef99a25fb60954664d869d92967e35444b8653dd6e54c6befe",
                      path=f"{EX}/dsv41f-r10-native-index-convert-p128-b47399683ac690ef99a2/kernel.cubin"),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 128, 128): grid (1, batch), threads 128, smem 0; table width 128",
         excluded="4c3165fc is page 64; 0b721b6c/66753792/dea062cc/fd9034a0 use table widths 192/8256"),
    dict(env="DS41F_R10_NATIVE_PREFILL_BLOCKS_DIR", kind="tilelang", round=2, expected="ea933a9eb449eb87c139adb57e023c1bc5a9e6c0790371cb6590d0ddbd323d6c",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="084139e4a20dadc0",
         symbols={"_candidate_block_max_kernel": ["num_tasks", "task_ids", "valid_blocks", "lengths", "n", "padded_rows"],
                  "_candidate_block_max_kernel_1": ["block_scores", "logits", "num_tasks", "task_ids", "valid_blocks",
                                                    "logits_stride", "n", "2048", "padded_rows"]},
         checks=["min(((group_lens[i] + 7) >> 3), 2048)"],
         old_pin=dict(sha256="52ec78996553d3415e04013910714c73e8366d5275db9fd4af618f05ddc486c3",
                      path=f"{EX}/dsv41f-r10-prefill-candidate-blocks-52ec78996553d3415e04/kernel.cubin"),
         folder_contract="cuLibraryLoadFromFile(folder/kernel.cubin) + cuLibraryGetKernel for both symbols",
         rust_launch="prepare: grid ceil(n/256), threads 128, smem 512; reduce: grid 148, threads 1024, smem 0; 2048 blocks of 8 (16384 rows)",
         excluded="8e4c69d9/8d47bc26/175942f6/7c3fa2b4 cap the block count at 131074/2050/2050/2049"),
    dict(env="DS41F_R10_NATIVE_PREFILL_LENS_DIR", kind="tilelang", round=2, expected="27fb4280a47252f07417dd0a542eb0c8b435dc24055d6d4799f93806bec33df5",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="d6495d81e06377b1",
         symbols={"_get_candidate_compact_lens_kernel": ["blocks", "lens", "lengths", "blocks_stride", "n"]},
         single_kernel=True,
         old_pin=dict(sha256="7a3a8e0a72f2624c93afa406c51d465a7010e313761299c22e7a36e315b2758f",
                      path=f"{EX}/dsv41f-r10-prefill-candidate-lens-7a3a8e0a72f2624c93af/kernel.cubin"),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="get_candidate_compact_lens_tl(2048, 8): grid n, threads 32, smem 0",
         excluded="only compact-lens entry in the cache"),
    dict(env="DS41F_R10_NATIVE_PREFILL_RESTORE_DIR", kind="tilelang", round=2, expected="f6e396529300397b30c2f3559c8099461710e1b0f6082f00aec7c961b9244dcb",
         rust="model40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="24c404b2d699952e",
         symbols={"_restore_candidate_indices_inplace_kernel": ["blocks", "output", "starts", "2048", "out_stride", "n"]},
         single_kernel=True, checks=["const int* output_idx_offset", "* 8) + (compact_idx & 7))"],
         host_checks=["((int64_t)8192)"],
         old_pin=dict(sha256="51ad14f3b68ab05435c774b7cde66c295058e42cf77204e92eebed4c1ab28590",
                      path=f"{EX}/dsv41f-r10-prefill-candidate-restore-51ad14f3b68ab05435c7/kernel.cubin"),
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="restore_candidate_indices_tl(512, 2048, 8, has_offset=true): grid (1, n), threads 128, smem 8192",
         excluded="d9baba80 is the no-offset (decode) specialization"),
    dict(env="DS41F_R10_NATIVE_DECODE_RESTORE_DIR", kind="tilelang", round=2, expected="f83e5541e52249268a9eda145434e4d322956eece1c58d738227470525699922",
         rust="decode40.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="d9baba8008e86d2c",
         symbols={"_restore_candidate_indices_inplace_kernel": ["blocks", "output", "blocks_stride", "out_stride", "batch"]},
         checks=["* 8) + (compact_idx & 7))"], host_checks=["((int64_t)8192)"],
         old_pin=dict(sha256="2b3a3d2892570e669c1d9ad6708dcbf69fd6410ee4ab9a1b349b80440866403c",
                      path=f"{EX}/dsv41f-r10-decode-candidate-restore-2b3a3d2892570e669c1d/kernel.cubin",
                      not_pinned_by_previous_rust=True),
         folder_contract="cuLibraryLoadFromFile(folder/kernel.cubin) + cuLibraryGetKernel(_restore_candidate_indices_inplace_kernel)",
         rust_launch="restore_candidate_indices_tl(512, 2048, 8, has_offset=false): grid (1, batch), threads 128, smem 8192",
         excluded="24c404b2 is the with-offset (prefill) specialization"),
]



# ---- round 3: release entries TileLang does not compile verbatim (regen_common.DERIVED_SPECS) ----
SPECS3 = [
    dict(env="DS41F_R10_NATIVE_PREFILL_LOAD_CA_64_DIR", kind="derived", round=3, rust="prefill_batch_kernels.rs",
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count",
                                                  "scale_block_stride"]},
         rust_launch="compact CA (DS41F_R10_ORIGINAL_CA_STRIDE != 1): grid [segments, 2, 1], threads 256, smem 0",
         note="original-CA source 76be5d7f with the cache block stride 114048 -> 18432 (64 rows x 288 B)"),
    dict(env="DS41F_R10_NATIVE_PREFILL_LOAD_CA_128_DIR", kind="derived", round=3, rust="prefill_batch_kernels.rs",
         symbols={"_load_paged_kv_cache_kernel": ["output", "scales", "values", "segments", "count",
                                                  "scale_block_stride"]},
         rust_launch="compact CA (DS41F_R10_ORIGINAL_CA_STRIDE != 1): grid [segments, 4, 1], threads 256, smem 0",
         note="original-CA source 76be5d7f with the cache block stride 114048 -> 36864 (128 rows x 288 B)"),
]

def resolve_key(prefix):
    hits = [k for k in os.listdir(KERNELS) if k.startswith(prefix)]
    if len(hits) != 1:
        raise RuntimeError(f"kernel-cache key prefix {prefix}: {hits}")
    return hits[0]


SIG = re.compile(r'extern "C" __global__ void (?:__launch_bounds__\([^)]*\) )?(\w+)\(([^)]*)\)\s*\{')


def signatures(code):
    out = {}
    for name, params in SIG.findall(code):
        out[name] = [" ".join(p.split()) for p in params.split(",")]
    return out


def run(cmd, cwd=None, timeout=3600):
    p = subprocess.run(["nice", "-n", "19", *cmd], cwd=cwd, env=ENV, capture_output=True, text=True,
                       timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {p.stdout[-2000:]}{p.stderr[-2000:]}")
    return p


def fresh_tilelang_compile(code, options, workdir):
    """The command TileLang 0.1.15 tilelang/contrib/nvcc.py::compile_cuda builds for this target, with
    -lineinfo only under --lineinfo (release builds drop it; SASS is unchanged)."""
    return rc.compile_tilelang(code, options, workdir, NVCC, lineinfo=LINEINFO,
                               tilelang_src=TILELANG_SRC if RELATIVE_INCLUDES else None)


def entry_summary(info):
    return {k: dict(param_count=v["param_count"], param_sizes=v["param_sizes"], sass_sha256=v["sass_sha256"],
                    sass_instructions=v["sass_instructions"]) for k, v in info["entries"].items()}


def same_sass(a, b, names):
    return all(a["entries"].get(n, {}).get("sass_sha256") == b["entries"].get(n, {}).get("sass_sha256")
               and n in a["entries"] for n in names)


def param_sizes_from_signature(params):
    sizes = []
    for p in params:
        t = p.rsplit(" ", 1)[0]
        if "*" in t or "int64_t" in t or "uint64_t" in t:
            sizes.append(8)
        else:
            sizes.append(4)
    return sizes


def _host_paths(cubin):
    hits, absolute = rc.host_path_strings(cubin)
    rec = dict(home_or_data=len(hits), absolute=len(absolute))
    if absolute:
        rec["examples"] = sorted(set(absolute))[:4]
    return rec


def _compile_source(code, ev):
    """Source text actually compiled: the kernel-cache text, or with --relativize-assert-paths the
    text with device_assert source locations made repository-relative."""
    if not RELATIVIZE_ASSERTS:
        return code
    new, n = rc.relativize_assert_paths(code)
    if n:
        ev["assert_paths_relativized"] = dict(replacements=n, compiled_source_sha256=sha(new.encode()))
    return new


def _contract_checks(spec, info, sigs, failures):
    for name, rust_args in spec["symbols"].items():
        e = info["entries"].get(name)
        if e is None:
            failures.append(f"{name} not an entry in cubin")
            continue
        if e["param_count"] != len(rust_args):
            failures.append(f"{name}: cubin has {e['param_count']} params, Rust passes {len(rust_args)}")
        if name in sigs and e["param_sizes"] != param_sizes_from_signature(sigs[name]):
            failures.append(f"{name}: cubin param sizes {e['param_sizes']} != signature")
    if spec.get("single_kernel") and len(info["entries"]) != 1:
        failures.append("DeepJIT loader requires exactly one kernel")
    if info["arch"] != ["sm_100a"] or info["elf_sm"] != "100a":
        failures.append(f"unexpected arch {info['arch']} {info['elf_sm']}")


def build_tilelang(spec, expected, binmap):
    env = spec["env"]
    key = resolve_key(spec["jit_key"])
    kdir = os.path.join(KERNELS, key)
    code = open(os.path.join(kdir, "device_kernel.cu")).read()
    src_sha = sha(code.encode())
    ev = {}
    failures = []
    # kernel-cache manifest integrity (TileLang writes sha256 of every file)
    manifest = json.load(open(os.path.join(kdir, "manifest.json")))
    integrity = {name: fsha(os.path.join(kdir, name)) == meta["sha256"] for name, meta in manifest["files"].items()}
    ev["kernel_cache_manifest_integrity"] = integrity
    if not all(integrity.values()):
        failures.append("kernel-cache manifest mismatch")
    rec = spec.get("recorded")
    if rec:
        ev["recorded_source_sha256_match"] = src_sha == rec["source_sha256"]
        ev["recorded_cache_key_match"] = key == rec["cache_key"]
        if not (ev["recorded_source_sha256_match"] and ev["recorded_cache_key_match"]):
            failures.append("recorded identity mismatch")
    sigs = signatures(code)
    ev["device_signatures"] = {n: sigs.get(n) for n in spec["symbols"]}
    for name, rust_args in spec["symbols"].items():
        if name not in sigs:
            failures.append(f"symbol {name} missing from device source")
        elif len(sigs[name]) != len(rust_args):
            failures.append(f"{name}: source has {len(sigs[name])} params, Rust passes {len(rust_args)}")
    checks = {c: c in code for c in spec.get("checks", [])}
    if checks:
        ev["device_source_constant_checks"] = checks
        if not all(checks.values()):
            failures.append(f"device constant checks failed: {checks}")
    host = open(os.path.join(kdir, "host_kernel.cu")).read()
    calls = [c for c in host_launch.launches(host) if c["kernel"] in spec["symbols"]]
    ev["tilelang_host_launch"] = calls
    hchecks = {c: c in host for c in spec.get("host_checks", [])}
    if hchecks:
        ev["host_launch_constant_checks"] = hchecks
        if not all(hchecks.values()):
            failures.append(f"host launch checks failed: {hchecks}")
    # cubin TileLang compiled from this exact source (binary-cache key recomputed)
    bins = binmap.get(key, {}).get("binaries", [])
    if len(bins) != 1:
        failures.append(f"expected one cuda-binaries entry, found {len(bins)}")
        return None, ev, failures, key, src_sha, None
    b = bins[0]
    ev["binary_cache"] = dict(key=b["binary_key"], options=b["options"], fast_math=b["fast_math"],
                              register_usage_level=b["register_usage_level"], cubin=b["cubin"],
                              cubin_sha256=b["cubin_sha256"])
    cache_cubin = b["cubin"]
    info = cubin_inspect.inspect(cache_cubin)
    names = list(spec["symbols"])
    # fresh recompile with TileLang's own nvcc command (minus -lineinfo for release builds)
    work = os.path.join(TMP, env)
    compiled = _compile_source(code, ev)
    fresh, cmd = fresh_tilelang_compile(compiled, b["options"], os.path.join(work, "fresh"))
    finfo = cubin_inspect.inspect(fresh)
    ev["fresh_compile"] = dict(command=cmd, lineinfo=LINEINFO, relative_includes=RELATIVE_INCLUDES,
                               cubin_sha256=finfo["sha256"], bytes=finfo["bytes"],
                               sass_equal_to_binary_cache=same_sass(info, finfo, names))
    if not ev["fresh_compile"]["sass_equal_to_binary_cache"]:
        failures.append("fresh compile SASS differs from binary-cache cubin")
    delivered, dinfo = (cache_cubin, info) if LINEINFO else (fresh, finfo)
    ev["delivered"] = "binary-cache cubin (-lineinfo)" if LINEINFO else "fresh compile without -lineinfo"
    ev["delivered_host_path_strings"] = _host_paths(delivered)
    # image(s) embedded in the kernel-cache executable.so
    so = open(os.path.join(kdir, "executable.so"), "rb").read()
    emb_dir = os.path.join(work, "embedded")
    os.makedirs(emb_dir, exist_ok=True)
    embs = []
    for img in extract_embedded_cubin.images(so):
        p = os.path.join(emb_dir, sha(img) + ".cubin")
        open(p, "wb").write(img)
        einfo = cubin_inspect.inspect(p)
        embs.append(dict(sha256=einfo["sha256"], bytes=einfo["bytes"],
                         byte_identical_to_binary_cache=einfo["sha256"] == info["sha256"],
                         sass_equal_to_delivered=same_sass(dinfo, einfo, names)))
    ev["kernel_cache_executable_images"] = embs
    if not embs or not all(e["sass_equal_to_delivered"] for e in embs):
        failures.append("executable.so image SASS differs")
    # earlier pin of the same kernel (internal reconciliation, --previous-pins)
    old = spec.get("old_pin")
    old_path = previous_path(old["path"]) if old else None
    if old and old_path and os.path.exists(old_path):
        oinfo = cubin_inspect.inspect(old_path)
        ok_sha = oinfo["sha256"] == old["sha256"]
        rec_old = dict(path=old_path, sha256=oinfo["sha256"], matches_previous_rust_pin=ok_sha,
                       sass_equal_to_delivered=same_sass(dinfo, oinfo, names),
                       param_sizes_equal=all(oinfo["entries"].get(n, {}).get("param_sizes")
                                             == dinfo["entries"].get(n, {}).get("param_sizes") for n in names))
        old_src = previous_path(old.get("source"))
        if old_src:
            osrc = open(old_src).read()
            rec_old["previous_source_sha256"] = sha(osrc.encode())
            rec_old["previous_source_equal_to_current"] = osrc == code
        ev["previous_revision_pin"] = rec_old
        if not ok_sha:
            failures.append("previous pin file does not hash to the previous Rust constant")
        if old.get("note"):
            rec_old["note"] = old["note"]
        if old.get("not_pinned_by_previous_rust"):
            rec_old["note"] = "built for a later revision; not pinned by the e90b665e Rust tree"
        if old.get("sass_equal_expected", True) and not rec_old["sass_equal_to_delivered"]:
            failures.append("SASS differs from previous revision pin")
        if not rec_old["param_sizes_equal"]:
            failures.append("param sizes differ from previous revision pin")
    # cubin-level contract checks against the Rust launch
    _contract_checks(spec, dinfo, sigs, failures)
    ev["cubin"] = dict(entries=entry_summary(dinfo), global_functions=dinfo["global_functions"],
                       arch=dinfo["arch"], toolkit=dinfo["toolkit"])
    ev["_compiled_source"] = compiled
    return delivered, ev, failures, key, src_sha, dinfo


def build_derived(spec, binmap):
    """Release entry rebuilt from another kernel-cache source with a recorded rewrite
    (regen_common.DERIVED_SPECS); TileLang has no binary-cache cubin for it."""
    env = spec["env"]
    d = rc.DERIVED_SPECS[env]
    key = resolve_key(d["base_key"])
    kdir = os.path.join(KERNELS, key)
    base = open(os.path.join(kdir, "device_kernel.cu")).read()
    ev, failures = {}, []
    ev["base_source_sha256_match"] = sha(base.encode()) == d["base_source_sha256"]
    if not ev["base_source_sha256_match"]:
        failures.append("base source sha256 mismatch")
    code = rc.apply_rewrite(base, d["rewrite"])
    src_sha = sha(code.encode())
    ev["rewrite"] = d["rewrite"]
    ev["derived_source_sha256"] = src_sha
    sigs = signatures(code)
    ev["device_signatures"] = {n: sigs.get(n) for n in spec["symbols"]}
    for name, rust_args in spec["symbols"].items():
        if name not in sigs or len(sigs[name]) != len(rust_args):
            failures.append(f"{name}: signature does not match the Rust arguments")
    bins = binmap.get(key, {}).get("binaries", [])
    if len(bins) != 1:
        failures.append(f"expected one cuda-binaries entry for the base source, found {len(bins)}")
        return None, ev, failures, key, src_sha, None
    b = bins[0]
    names = list(spec["symbols"])
    binfo = cubin_inspect.inspect(b["cubin"])
    compiled = _compile_source(code, ev)
    fresh, cmd = fresh_tilelang_compile(compiled, b["options"], os.path.join(TMP, env, "fresh"))
    finfo = cubin_inspect.inspect(fresh)
    cuobjdump = cubin_inspect.CUOBJDUMP
    same, changed, only_imm = rc.sass_diff(rc.normalized_sass(b["cubin"], cuobjdump),
                                           rc.normalized_sass(fresh, cuobjdump))
    ev["fresh_compile"] = dict(command=cmd, lineinfo=LINEINFO, relative_includes=RELATIVE_INCLUDES,
                               cubin_sha256=finfo["sha256"], bytes=finfo["bytes"],
                               sass_lines_changed_vs_base=changed, only_immediates_changed=only_imm)
    if changed != len(d["rewrite"]) or not only_imm:
        failures.append(f"derived SASS differs from the base image in {changed} lines (expected "
                        f"{len(d['rewrite'])} immediate change(s))")
    ev["delivered"] = "fresh compile of the derived source"
    ev["delivered_host_path_strings"] = _host_paths(fresh)
    _contract_checks(spec, finfo, sigs, failures)
    ev["cubin"] = dict(entries=entry_summary(finfo), global_functions=finfo["global_functions"],
                       arch=finfo["arch"], toolkit=finfo["toolkit"])
    ev["base_binary_cache"] = dict(key=b["binary_key"], options=b["options"], cubin_sha256=b["cubin_sha256"],
                                   sass_sha256={n: binfo["entries"].get(n, {}).get("sass_sha256") for n in names})
    ev["_compiled_source"] = compiled
    return fresh, ev, failures, key, src_sha, finfo


def build_deepgemm(spec):
    env = spec["env"]
    d = deepgemm_dir(spec["dg_entry"])
    rec = spec["recorded"]
    ev, failures = {}, []
    ev["deepgemm_cache_dir"] = d
    src = open(os.path.join(d, "kernel.cu")).read()
    src_sha = sha(src.encode())
    meta = json.load(open(os.path.join(d, "meta.json")))
    key = os.path.basename(d).split(".", 1)[1]
    ev["recorded_source_sha256_match"] = src_sha == rec["source_sha256"]
    ev["recorded_cache_key_match"] = key == rec["cache_key"]
    cubin = os.path.join(d, "kernel.cubin")
    info = cubin_inspect.inspect(cubin)
    ev["recorded_bytes_match"] = info["bytes"] == rec["bytes"]
    for k in ("recorded_source_sha256_match", "recorded_cache_key_match", "recorded_bytes_match"):
        if not ev[k]:
            failures.append(k + " failed")
    if len(info["entries"]) != 1:
        failures.append("head cubin must contain exactly one kernel")
    ev["deepgemm_compile_command"] = meta["command"]
    ev["deepgemm_compiler_options"] = meta.get("compiler_options")
    ev["kernel_cu"] = src
    # recompile kernel.cu with DeepGEMM's recorded nvcc command (paths re-targeted to the work dir)
    work = os.path.join(TMP, env, "fresh")
    os.makedirs(work, exist_ok=True)
    fsrc = os.path.join(work, "kernel.cu")
    fout = os.path.join(work, "kernel.cubin")
    open(fsrc, "w").write(src)
    parts = meta["command"].split()
    parts[1] = fsrc
    parts[parts.index("--output-file") + 1] = fout
    run(parts, timeout=3600)
    finfo = cubin_inspect.inspect(fout)
    names = list(info["entries"])
    ev["fresh_compile"] = dict(command=parts, cubin_sha256=finfo["sha256"], bytes=finfo["bytes"],
                               bytes_equal_recorded=finfo["bytes"] == rec["bytes"],
                               sass_equal_to_delivered=same_sass(info, finfo, names))
    if not ev["fresh_compile"]["sass_equal_to_delivered"]:
        failures.append("fresh DeepGEMM compile SASS differs")
    alts = []
    for alt in spec.get("dg_alt", []):
        alt = previous_path(alt)
        if not alt or not os.path.exists(alt):
            continue
        ainfo = cubin_inspect.inspect(alt)
        alts.append(dict(path=alt, sha256=ainfo["sha256"], sass_equal_to_delivered=same_sass(info, ainfo, names)))
    if alts:
        ev["other_local_builds_same_source"] = alts
    ev["delivered_host_path_strings"] = _host_paths(cubin)
    ev["cubin"] = dict(entries=entry_summary(info), global_functions=info["global_functions"],
                       arch=info["arch"], toolkit=info["toolkit"], elf_sm=info["elf_sm"])
    return cubin, ev, failures, key, src_sha, info


def harvest(spec, binmap):
    if spec["kind"] == "derived":
        return build_derived(spec, binmap)
    if spec["kind"] == "tilelang":
        return build_tilelang(spec, None, binmap)
    return build_deepgemm(spec)


def write_kernel(spec, dest, cubin, ev, key, src_sha):
    """Copy the delivered cubin and its source next to it; return the manifest kernel record."""
    os.makedirs(dest, exist_ok=True)
    shutil.copyfile(cubin, os.path.join(dest, "kernel.cubin"))
    if spec["kind"] in ("tilelang", "derived"):
        with open(os.path.join(dest, "device_kernel.cu"), "w") as f:
            f.write(ev.pop("_compiled_source"))
        kind = "TileLang 0.1.15 (DeepInfer / tile_kernels)"
        if spec["kind"] == "derived":
            kind += ", derived from another kernel-cache source"
        return dict(kind=kind, kernel_cache_key=key, device_source_sha256=src_sha,
                    kernel_cache_dir=os.path.join(KERNELS, key))
    open(os.path.join(dest, "kernel.cu"), "w").write(ev.pop("kernel_cu"))
    return dict(kind="DeepGEMM JIT sm100_bf16_gemm (DeepInfer)", deepgemm_cache_key=key,
                kernel_cu_sha256=src_sha, deepgemm_cache_dir=ev.get("deepgemm_cache_dir"))


def build_settings():
    nvcc_version = subprocess.run([NVCC, "--version"], capture_output=True, text=True,
                                  env=ENV).stdout.strip().splitlines()[-1]
    return dict(nvcc=nvcc_version, lineinfo=LINEINFO, relative_includes=RELATIVE_INCLUDES,
                relativize_assert_paths=RELATIVIZE_ASSERTS, tilelang_jit_cache=JIT, tilelang_src=TILELANG_SRC,
                tilelang_key_root=KEY_ROOT,
                deepgemm_caches=DG_CACHES)


def write_pins_tsv(path, manifest):
    with open(path, "w") as g:
        g.write("env\tsha256\tbytes\tconfidence\tpinned_in_rust\thost_path_strings\n")
        for env, e in sorted(manifest.items()):
            hp = (e.get("identity_evidence") or {}).get("delivered_host_path_strings", {})
            g.write(f"{env}\t{e.get('new_cubin_sha256') or 'MISSING'}\t{e.get('new_cubin_bytes')}\t"
                    f"{e['confidence']}\t{e.get('new_sha_pinned_in_rust')}\t{hp.get('absolute')}\n")



# Long-context tiers: the three TileLang instances whose geometry depends on DeepInfer's
# runtime length L = max_model_len + 16 (nextn 5, zero-overhead scheduling). 32K: L = 32784,
# block-table row width round_up(ceil(L / 128), 64) = 320 pages, candidate blocks ceil(L / 8) = 4098.
SPECS_P3 = [
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_64_32K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="7d6ede7a",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)320) + (((int64_t)x) >> (int64_t)6))] * 64) + (x & 63))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 320, 64): grid (1, batch), threads 128, smem 0; table width 320",
         excluded="0df803ff is page 128; 4c3165fc/cc6cb4c9/66753792/0b721b6c/dea062cc/fd9034a0 use table widths 128/192/8256"),
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_128_32K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="0df803ff",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)320) + (((int64_t)x) >> (int64_t)7))] * 128) + (x & 127))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 320, 128): grid (1, batch), threads 128, smem 0; table width 320",
         excluded="7d6ede7a is page 64; 4c3165fc/cc6cb4c9/66753792/0b721b6c/dea062cc/fd9034a0 use table widths 128/192/8256"),
    dict(env="DS41F_P3_NATIVE_PREFILL_BLOCKS_32K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="03df3fd6",
         symbols={"_candidate_block_max_kernel": ["num_tasks", "task_ids", "valid_blocks", "lengths", "n", "padded_rows"],
                  "_candidate_block_max_kernel_1": ["block_scores", "logits", "num_tasks", "task_ids", "valid_blocks",
                                                    "logits_stride", "n", "score_stride", "padded_rows"]},
         checks=["min(((group_lens[i] + 7) >> 3), 4098)", "(((num_rows + 1) >> 1) * 3)"],
         folder_contract="cuLibraryLoadFromFile(folder/kernel.cubin) + cuLibraryGetKernel for both symbols",
         rust_launch="prepare: grid ceil(n/256), threads 128, smem 512; reduce: grid 148, threads 1024, smem 0; "
                     "candidate_block_max_tl(32784, 8): 4098 blocks of 8, 3 tasks of 16384 columns per row pair",
         excluded="084139e4/8d47bc26/175942f6/7c3fa2b4/8e4c69d9/ff2461b8 cap the block count at 2048/2050/2050/2049/131074/131074"),
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_64_128K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="eb72f039",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)1088) + (((int64_t)x) >> (int64_t)6))] * 64) + (x & 63))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 1088, 64): grid (1, batch), threads 128, smem 0; table width 1088",
         excluded="b06be63f is page 128; the 16K / 32K / 1M instances use table widths 128/192/320/8256"),
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_128_128K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="b06be63f",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)1088) + (((int64_t)x) >> (int64_t)7))] * 128) + (x & 127))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 1088, 128): grid (1, batch), threads 128, smem 0; table width 1088",
         excluded="eb72f039 is page 64; the 16K / 32K / 1M instances use table widths 128/192/320/8256"),
    dict(env="DS41F_P3_NATIVE_PREFILL_BLOCKS_128K_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="7ebbbf28",
         symbols={"_candidate_block_max_kernel": ["num_tasks", "task_ids", "valid_blocks", "lengths", "n", "padded_rows"],
                  "_candidate_block_max_kernel_1": ["block_scores", "logits", "num_tasks", "task_ids", "valid_blocks",
                                                    "logits_stride", "n", "score_stride", "padded_rows"]},
         checks=["min(((group_lens[i] + 7) >> 3), 16386)", "(((num_rows + 1) >> 1) * 9)"],
         folder_contract="cuLibraryLoadFromFile(folder/kernel.cubin) + cuLibraryGetKernel for both symbols",
         rust_launch="prepare: grid ceil(n/256), threads 128, smem 512; reduce: grid 148, threads 1024, smem 0; "
                     "candidate_block_max_tl(131088, 8): 16386 blocks of 8, 9 tasks of 16384 columns per row pair",
         excluded="the 16K / 32K / 1M instances cap the block count at 2048/4098/131074"),
    # 1M: L = 1048592, block-table rows of 8256 pages, 131074 candidate blocks (65 tasks per row
    # pair). Cache entries of the current DeepInfer codegen (the 11-17 8e4c69d9 is an older one).
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_64_1M_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="dea062cc",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)8256) + (((int64_t)x) >> (int64_t)6))] * 64) + (x & 63))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 8256, 64): grid (1, batch), threads 128, smem 0; table width 8256",
         excluded="fd9034a0 is page 128; the 16K / 32K / 128K instances use table widths 128/192/320/1088"),
    dict(env="DS41F_P3_NATIVE_INDEX_CONVERT_128_1M_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="fd9034a0",
         symbols={"_convert_kv_index_kernel": ["table", "lengths", "topk", "batch"]},
         single_kernel=True, checks=["* (int64_t)8256) + (((int64_t)x) >> (int64_t)7))] * 128) + (x & 127))"],
         folder_contract="Kernel::load(folder) -> folder/kernel.cubin with exactly one kernel",
         rust_launch="convert_kv_index_tl(1, 512, 8256, 128): grid (1, batch), threads 128, smem 0; table width 8256",
         excluded="dea062cc is page 64; the 16K / 32K / 128K instances use table widths 128/192/320/1088"),
    dict(env="DS41F_P3_NATIVE_PREFILL_BLOCKS_1M_DIR", kind="tilelang", round=2, expected=None,
         rust="layer0.rs + ds41f-shim d41f_lib_vendor.cpp", jit_key="ff2461b8",
         symbols={"_candidate_block_max_kernel": ["num_tasks", "task_ids", "valid_blocks", "lengths", "n", "padded_rows"],
                  "_candidate_block_max_kernel_1": ["block_scores", "logits", "num_tasks", "task_ids", "valid_blocks",
                                                    "logits_stride", "n", "score_stride", "padded_rows"]},
         checks=["min(((group_lens[i] + 7) >> 3), 131074)", "(((num_rows + 1) >> 1) * 65)", "scores_frag[4]"],
         folder_contract="cuLibraryLoadFromFile(folder/kernel.cubin) + cuLibraryGetKernel for both symbols",
         rust_launch="prepare: grid ceil(n/256), threads 128, smem 512; reduce: grid 148, threads 1024, smem 0; "
                     "candidate_block_max_tl(1048592, 8): 131074 blocks of 8, 65 tasks of 16384 columns per row pair",
         excluded="8e4c69d9 has the same cap from an older DeepInfer codegen (scores_frag[16]); "
                  "the 16K / 32K / 128K instances cap the block count at 2048/4098/16386"),
]

def main():
    ap = argparse.ArgumentParser(description="Harvest the base set of DSV41F pinned cubins (CPU only)")
    add_common_args(ap)
    ap.add_argument("--pinned-json", default=None,
                    help="internal: earlier pin recipe (expected/missing) to reconcile against; writes "
                         "pin-replacements*.txt")
    a = ap.parse_args()
    configure(a)
    os.makedirs(OUT, exist_ok=True)
    reconcile = bool(a.pinned_json)
    if reconcile:
        pinned = json.load(open(a.pinned_json))
        expected = {k: v[0] for k, v in pinned["expected"].items()}
        missing = set(pinned["missing"])
    binmap = binary_map()
    json.dump(binary_map(relative=True),
              open(os.path.join(OUT, "jit-cache-kernel-to-cubin.json"), "w"), indent=1)
    # Pins are looked up in every Rust source, not only the file a spec names: the engine moves
    # pin tables between files (e.g. the 16K context-tier pins into layer0.rs CONTEXT_TIERS).
    rust_text = {os.path.join(RUST, f): open(os.path.join(RUST, f)).read()
                 for f in sorted(os.listdir(RUST)) if f.endswith(".rs")}

    def pinned_in(sha):
        return next((path for path, text in rust_text.items() if sha in text), None)
    only = set(a.envs)
    manifest = {}
    old_manifest_path = os.path.join(OUT, "manifest.json")
    if only and os.path.exists(old_manifest_path):
        manifest = json.load(open(old_manifest_path))["entries"]
    for spec in SPECS + SPECS2 + SPECS3 + SPECS_P3:
        env = spec["env"]
        if only and env not in only:
            continue
        exp = None
        if reconcile and spec["kind"] != "derived":
            if spec.get("round", 1) == 1:
                exp = expected[env]
                assert env in missing, env
            else:
                exp = spec["expected"]
        files = [f for f in spec["rust"].replace(" + ", ",").split(",")]
        print(f"== {env}", flush=True)
        cubin, ev, failures, key, src_sha, info = harvest(spec, binmap)
        found_in = pinned_in(exp) if exp else None
        if exp and not found_in:
            failures.append("expected sha not found in Rust source")
        dest = os.path.join(OUT, env)
        entry = dict(expected_sha_in_rust=exp, expected_sha_found_in=found_in,
                     dir=dest, rust_source=spec["rust"], rust_symbols=list(spec.get("symbols", {}) or
                                                                         (info["entries"] if info else [])),
                     rust_arguments=spec.get("symbols"), rust_launch=spec.get("rust_launch"),
                     round=spec.get("round", 1))
        if spec.get("folder_contract"):
            entry["folder_contract"] = spec["folder_contract"]
        if cubin is None or failures:
            ev.pop("_compiled_source", None)
            ev.pop("kernel_cu", None)
            entry.update(new_cubin_sha256=None, confidence="missing", failures=failures, identity_evidence=ev)
            print("   FAIL", failures, flush=True)
        else:
            kernel = write_kernel(spec, dest, cubin, ev, key, src_sha)
            new_sha = fsha(os.path.join(dest, "kernel.cubin"))
            recorded = bool(spec.get("recorded"))
            sampler = env == "DS41F_R10_NATIVE_FUSED_SAMPLER_DIR"
            confidence = "proven" if recorded else ("derived" if spec["kind"] == "derived" else "strong")
            entry.update(new_cubin_sha256=new_sha, new_cubin_bytes=os.path.getsize(os.path.join(dest, "kernel.cubin")),
                         new_sha_pinned_in_rust=pinned_in(new_sha) is not None,
                         source_cubin=cubin, deepinfer_kernel=kernel,
                         parameters=dict(symbols=spec.get("symbols"),
                                         device_signatures=ev.get("device_signatures"),
                                         binary_cache_options=ev.get("binary_cache", {}).get("options"),
                                         deepgemm_options=ev.get("deepgemm_compiler_options")),
                         confidence=confidence, identity_evidence=ev,
                         excluded_alternatives=spec.get("excluded"), note=spec.get("note"))
            if sampler:
                entry["confidence_reason"] = ("native TileLang key/TIR identity; the scratch-naming variant behind "
                                              "the earlier pin is unrecoverable")
            hp = ev.get("delivered_host_path_strings", {})
            print(f"   OK {confidence} {new_sha}"
                  f"{'' if entry['new_sha_pinned_in_rust'] else ' (sha not pinned in the Rust source)'}"
                  f"{' host-path strings: ' + str(hp.get('absolute')) if hp.get('absolute') else ''}", flush=True)
        manifest[env] = entry
    out = dict(
        description=("Pinned DSV41F device cubins harvested from DeepInfer's TileLang / DeepGEMM JIT caches: "
                     "round 1 = Module::load/native_head pins, round 2 = native_index_transform_folder pins, "
                     "round 3 = release entries derived from another kernel-cache source. Built CPU-only; nothing "
                     "was executed on a GPU."),
        generator="models/dsv41f/b200x8/dsv41f-serve/tools/regen-cubins/build_pins.py",
        build=build_settings(),
        counts=dict(total=len(manifest), **{c: sum(1 for e in manifest.values() if e["confidence"] == c)
                                            for c in ("proven", "strong", "derived", "weak", "missing")}),
        entries=dict(sorted(manifest.items())),
    )
    json.dump(out, open(old_manifest_path, "w"), indent=1)
    write_pins_tsv(os.path.join(OUT, "pins.tsv"), manifest)
    if reconcile:
        # one line per env: "<old_sha_in_rust> <new_sha>", sorted by env; round 1 -> pin-replacements.txt,
        # round 2 (native_index_transform_folder pins) -> pin-replacements-2.txt; env names in the *.tsv files
        for rnd, name in ((1, "pin-replacements"), (2, "pin-replacements-2")):
            rows = [(env, e) for env, e in sorted(manifest.items())
                    if e.get("round", 1) == rnd and e.get("expected_sha_in_rust")]
            if not rows:
                continue
            with open(os.path.join(OUT, name + ".txt"), "w") as f, \
                    open(os.path.join(OUT, name + "-by-env.tsv"), "w") as g:
                g.write("env\told_sha_in_rust\tnew_sha\tnew_bytes\tconfidence\n")
                for env, e in rows:
                    new = e.get("new_cubin_sha256") or "MISSING"
                    f.write(f"{e['expected_sha_in_rust']} {new}\n")
                    g.write(f"{env}\t{e['expected_sha_in_rust']}\t{new}\t{e.get('new_cubin_bytes')}\t{e['confidence']}\n")
    print(json.dumps(out["counts"]))
    if any(e["confidence"] == "missing" for e in manifest.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
