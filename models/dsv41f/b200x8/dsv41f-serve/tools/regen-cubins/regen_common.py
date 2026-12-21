#!/usr/bin/env python3
"""Shared helpers for the DSV41F cubin regeneration tools (CPU only, standard library only).

- Tool locations: nvcc / cuobjdump from --nvcc, $NVCC, or $CUDA_HOME/bin (default /usr/local/cuda).
- The TileLang 0.1.15 nvcc command (tilelang/contrib/nvcc.py::compile_cuda) with or without
  -lineinfo. Release builds use no -lineinfo: SASS is unchanged, but .debug_line /
  .nv.merc.debug_line (which carry the absolute paths of the build host) are not emitted.
- SASS normalisation for comparisons, host-path string scans, and the optional rewrite of
  absolute source locations that TileLang bakes into device_assert messages.
- Release entries that TileLang does not compile as-is (DERIVED_SPECS) and release aliases.
"""
import hashlib
import os
import re
import subprocess

TILELANG_SRC_PLACEHOLDER = "${TILELANG_SRC}"


def cuda_home():
    return os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"


def default_nvcc():
    return os.environ.get("NVCC") or os.path.join(cuda_home(), "bin", "nvcc")


def cuobjdump_for(nvcc):
    """cuobjdump next to the given nvcc (same toolkit), else $CUOBJDUMP."""
    if os.environ.get("CUOBJDUMP"):
        return os.environ["CUOBJDUMP"]
    return os.path.join(os.path.dirname(os.path.abspath(nvcc)), "cuobjdump")


def tool_env(nvcc, tmpdir=None, home=None):
    """Minimal environment for nvcc/cuobjdump: no GPU visible, toolkit bin first on PATH."""
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": os.path.dirname(os.path.abspath(nvcc)) + ":/usr/bin:/bin",
           "LANG": "C", "LC_ALL": "C"}
    if tmpdir:
        env["TMPDIR"] = tmpdir
    env["HOME"] = home or tmpdir or "/tmp"
    return env


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def tilelang_include_options(tilelang_src):
    """The two -I options TileLang 0.1.15 passes (part of its binary-cache key, so the absolute
    TileLang root must be the one the JIT cache was produced with)."""
    root = tilelang_src.rstrip("/")
    return ["-I" + root + "/3rdparty/../src", "-I" + root + "/3rdparty/cutlass/include"]


def expand_options(options, tilelang_src):
    return [o.replace(TILELANG_SRC_PLACEHOLDER, tilelang_src.rstrip("/")) for o in options]


def relativize_options(options, tilelang_src):
    root = tilelang_src.rstrip("/")
    return [o.replace(root, TILELANG_SRC_PLACEHOLDER) for o in options]


def tilelang_nvcc_command(nvcc, options, src, out, lineinfo=False, ccbin="/usr/bin/g++"):
    """Command TileLang 0.1.15 builds for sm_100a cubins; lineinfo=False drops -lineinfo only."""
    cmd = [nvcc, "-ccbin=" + ccbin, "--cubin", "-O3"]
    if lineinfo:
        cmd.append("-lineinfo")
    return cmd + ["-arch=sm_100a", *options, "-o", out, src]


def run_tool(cmd, env, cwd=None, timeout=3600, nice=True):
    full = (["nice", "-n", "19"] if nice else []) + list(cmd)
    p = subprocess.run(full, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {p.stdout[-2000:]}{p.stderr[-2000:]}")
    return p


def compile_tilelang(code, options, workdir, nvcc, lineinfo=False, ccbin="/usr/bin/g++", tilelang_src=None):
    """Write code to <workdir>/tvm_kernels.cu (TileLang's file name) and compile it to a cubin.

    With tilelang_src set (relative includes), nvcc runs from the TileLang root and the TileLang
    -I options are passed relative to it ("-I3rdparty/../src", ...). The preprocessed text is the
    same; only __FILE__ inside TileLang headers (e.g. assert(0) in tl_templates/cuda/debug.h)
    expands to a relative path instead of the build host's absolute TileLang root."""
    os.makedirs(workdir, exist_ok=True)
    src = os.path.abspath(os.path.join(workdir, "tvm_kernels.cu"))
    out = os.path.abspath(os.path.join(workdir, "tvm_kernels.cubin"))
    with open(src, "w") as f:
        f.write(code)
    cwd = workdir
    if tilelang_src:
        root = tilelang_src.rstrip("/")
        options = [("-I" + o[len("-I" + root) + 1:]) if o.startswith("-I" + root + "/") else o for o in options]
        cwd = root
    cmd = tilelang_nvcc_command(nvcc, options, src, out, lineinfo=lineinfo, ccbin=ccbin)
    tmp = os.path.abspath(os.path.join(workdir, "tmp"))
    os.makedirs(tmp, exist_ok=True)
    run_tool(cmd, tool_env(nvcc, tmp), cwd=cwd)
    return out, cmd


_ADDR = re.compile(r"/\*[0-9a-f]{4,}\*/")


def normalized_sass(cubin, cuobjdump):
    """`cuobjdump -sass` text with address comments and header/banner lines removed."""
    text = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True, check=True,
                          env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}).stdout
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("Fatbin", "code for", "arch =", "code version", "host =", "compile_size",
                                  "producer", "identifier", ".....")):
            continue
        s = _ADDR.sub("", s).strip()
        if s:
            lines.append(" ".join(s.split()))
    return lines


def sass_diff(a, b):
    """Return (identical, changed_line_count, only_immediates) for two normalised SASS listings.
    only_immediates is True when every differing line pair has the same opcode and register operands
    and differs only in hexadecimal immediates / constant-bank offsets / encodings."""
    if a == b:
        return True, 0, True
    import difflib
    changed = 0
    only_imm = True
    hexnum = re.compile(r"0x[0-9a-fA-F]+")
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
        if tag != "replace" or (i2 - i1) != (j2 - j1):
            only_imm = False
            continue
        for x, y in zip(a[i1:i2], b[j1:j2]):
            if hexnum.sub("#", x) != hexnum.sub("#", y):
                only_imm = False
    return False, changed, only_imm


_PATH_HIT = re.compile(r"/(home|data)/")
_ABS_PATH = re.compile(r"(?:^|[^\w.])/(?:home|data|tmp|root|usr|opt|mnt|srv|scratch|nfs|var)/")


def printable_strings(blob, min_len=6):
    """Equivalent of `strings -n min_len` over the whole file (ASCII runs)."""
    return [m.decode("ascii") for m in re.findall(rb"[\x20-\x7e\t]{%d,}" % min_len, blob)]


def host_path_strings(path_or_blob, min_len=6):
    """(hits for /home/ or /data/, hits for any absolute host path) among printable strings."""
    blob = path_or_blob
    if isinstance(path_or_blob, str):
        with open(path_or_blob, "rb") as f:
            blob = f.read()
    strs = printable_strings(blob, min_len)
    return [s for s in strs if _PATH_HIT.search(s)], [s for s in strs if _ABS_PATH.search(s)]


# TileLang stores Python source locations ("at /abs/path/.../src/deepinfer/....py:N in fn") inside
# device_assert message literals, with '/' escaped as '\/'. Rewriting strips everything up to and
# including the first /src/ or /overlay/ component, so the message reads deepinfer/... or tilelang/...
_ASSERT_LOC = re.compile(r"(?<= at )(?:\\/|/)[^\s\"]*?(?:\\/|/)(?:src|overlay)(?:\\/|/)")


def relativize_assert_paths(code):
    """Return (new_code, replacements) with absolute source locations in assert strings made
    repository-relative. Only text inside device_assert*/printf message literals is touched."""
    count = 0

    def fix_literal(m):
        nonlocal count
        new, n = _ASSERT_LOC.subn("", m.group(0))
        count += n
        return new

    out = re.sub(r'"(?:[^"\\\n]|\\.)*"', fix_literal, code)
    return out, count


# ---- release entries not compiled verbatim by TileLang ------------------------------------------
# The compact-CA gathers (DS41F_R10_NATIVE_PREFILL_LOAD_CA_{64,128}_DIR, used when
# DS41F_R10_ORIGINAL_CA_STRIDE != 1) are DeepInfer's load_paged_kv_cache_tl for the original CA
# layout (kernel-cache source 76be5d7f, keys 125487fc / 5fb1f918) with the cache block stride
# 114048 bytes replaced by the compact page size: 64 rows x 288 B = 18432, 128 rows x 288 B = 36864.
# The released images are SASS-identical to that source compiled with the original-CA options;
# the only SASS difference to the original-CA image is the IMAD.WIDE stride immediate.
DERIVED_SPECS = {
    "DS41F_R10_NATIVE_PREFILL_LOAD_CA_64_DIR": dict(
        base_key="125487fc1670fa5ba1b85aad91f8545840a819a20059a61f4a07feb69390fa8b",
        base_source_sha256="76be5d7faa95fde3000e4d23e61a31d34d136a45828f5b5e72011ad68754983d",
        rewrite=[("((int64_t)src_block_id) * (int64_t)114048)", "((int64_t)src_block_id) * (int64_t)18432)")],
        note="compact CA, 64-row pages: block stride 114048 -> 18432"),
    "DS41F_R10_NATIVE_PREFILL_LOAD_CA_128_DIR": dict(
        base_key="125487fc1670fa5ba1b85aad91f8545840a819a20059a61f4a07feb69390fa8b",
        base_source_sha256="76be5d7faa95fde3000e4d23e61a31d34d136a45828f5b5e72011ad68754983d",
        rewrite=[("((int64_t)src_block_id) * (int64_t)114048)", "((int64_t)src_block_id) * (int64_t)36864)")],
        note="compact CA, 128-row pages: block stride 114048 -> 36864"),
}

# Release asset directories that reuse another harvested image (the engine pins the same sha:
# QA_NORM_STRIDED and QA_NORM_WIDTH32 inherit QA_NORM_WIDTH8's cubin in native_mhc_expand.rs).
RELEASE_ALIASES = {
    "DS41F_R10_NATIVE_QA_NORM_STRIDED_DIR": "DS41F_R10_NATIVE_QA_NORM_WIDTH8_DIR",
}

# Content of the two release assets (<ENV>/kernel.cubin each): tilelang-cubins (61) and
# deepgemm-cubins (5). Harvested directories not listed here are not shipped.
RELEASE_TILELANG = [
    "DS41F_R10_NATIVE_ATTN_NORM_DIR", "DS41F_R10_NATIVE_DECODE_COMPRESS_R2_DIR",
    "DS41F_R10_NATIVE_DECODE_MAIN_R1_DIR", "DS41F_R10_NATIVE_DECODE_MAIN_R2_DIR",
    "DS41F_R10_NATIVE_DECODE_RESTORE_DIR", "DS41F_R10_NATIVE_DECODE_SWA_DIR",
    "DS41F_R10_NATIVE_ENGRAM_FUSED_WEIGHT_DIR", "DS41F_R10_NATIVE_ENGRAM_HASH_DIR",
    "DS41F_R10_NATIVE_ENGRAM_TEXT_GATE_DIR", "DS41F_R10_NATIVE_FUSED_SAMPLER_DIR",
    "DS41F_R10_NATIVE_INDEX_CONVERT_128_DIR", "DS41F_R10_NATIVE_INDEX_CONVERT_64_DIR",
    "DS41F_R10_NATIVE_INDEX_K_C1_DIR", "DS41F_R10_NATIVE_INDEX_K_DIR", "DS41F_R10_NATIVE_INDEX_Q_DIR",
    "DS41F_R10_NATIVE_MHC_APPLY_DIR", "DS41F_R10_NATIVE_MHC_EXPAND_DIR", "DS41F_R10_NATIVE_MHC_POST_DIR",
    "DS41F_R10_NATIVE_MHC_REDUCE_DIR", "DS41F_R10_NATIVE_MHC_SINKHORN_DIR", "DS41F_R10_NATIVE_MHC_SPLIT_DIR",
    "DS41F_R10_NATIVE_PREFILL_BLOCKS_DIR", "DS41F_R10_NATIVE_PREFILL_CAT_INDEX_DIR",
    "DS41F_R10_NATIVE_PREFILL_COMPRESS_R2_DIR", "DS41F_R10_NATIVE_PREFILL_EXPAND_SWA_DIR",
    "DS41F_R10_NATIVE_PREFILL_LENS_DIR", "DS41F_R10_NATIVE_PREFILL_LOAD_CA_128_DIR",
    "DS41F_R10_NATIVE_PREFILL_LOAD_CA_64_DIR", "DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_128_DIR",
    "DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_64_DIR", "DS41F_R10_NATIVE_PREFILL_LOAD_SWA_DIR",
    "DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_128_DIR", "DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_64_DIR",
    "DS41F_R10_NATIVE_PREFILL_RESTORE_DIR", "DS41F_R10_NATIVE_PREFILL_STORE_SWA_DIR",
    "DS41F_R10_NATIVE_PREFILL_SWA_CAST_BACK_DIR", "DS41F_R10_NATIVE_QA_NORM_DIR",
    "DS41F_R10_NATIVE_QA_NORM_STRIDED_DIR", "DS41F_R10_NATIVE_SWA_INDEX_DIR", "DS41F_R10_NATIVE_TAIL_NORM_DIR",
    "DS41F_R10_NATIVE_TOKEN_EMBEDDING_DIR", "DS41F_R11_NATIVE_CAST_15360_DIR",
    "DS41F_R11_NATIVE_CAST_15360_LARGE_DIR",
    "DS41F_R11_NATIVE_DECODE_SWA_R134_DIR", "DS41F_R11_NATIVE_DFLASH_GET_INPUT_DIR",
    "DS41F_R11_NATIVE_DFLASH_INPUT_STORE_DIR", "DS41F_R11_NATIVE_GATHER_512B_DIR",
    "DS41F_R11_NATIVE_PREFILL_LOAD_SWA_R134_DIR", "DS41F_R11_NATIVE_PREFILL_STORE_SWA_R134_DIR",
    "DS41F_R11_NATIVE_SWA_INDEX_R134_DIR",
    # 32K context tier (read only when the model length exceeds 16384).
    "DS41F_P3_NATIVE_INDEX_CONVERT_128_32K_DIR", "DS41F_P3_NATIVE_INDEX_CONVERT_64_32K_DIR",
    "DS41F_P3_NATIVE_PREFILL_BLOCKS_32K_DIR",
    # 128K context tier (read only when the model length exceeds 32768).
    "DS41F_P3_NATIVE_INDEX_CONVERT_128_128K_DIR", "DS41F_P3_NATIVE_INDEX_CONVERT_64_128K_DIR",
    "DS41F_P3_NATIVE_PREFILL_BLOCKS_128K_DIR",
    # 1M context tier (read only when the model length exceeds 131072).
    "DS41F_P3_NATIVE_INDEX_CONVERT_128_1M_DIR", "DS41F_P3_NATIVE_INDEX_CONVERT_64_1M_DIR",
    "DS41F_P3_NATIVE_PREFILL_BLOCKS_1M_DIR",
    # Structured output: the token bitmask (read only when a request carries a grammar).
    "DS41F_R11_NATIVE_GRAMMAR_BITMASK_DIR",
    # DSpark rejection sampling: verify launches with a sampled request (`dspark_reject_sampling`).
    "DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR",
]
# The base set's vocabulary heads HEAD_SMALL (1-16 rows) and HEAD_WIDE (17-32 rows) are loaded by the
# adopted configuration on every run (narrow decode steps, e.g. one request per rank = 6 verify
# rows, and the tail block of prefill sampling); NativeHead::launch fails without them.
# HEAD_FULL (256/512/1024 rows) and QA_NORM_WIDTH8/32 under their own names are not loaded: not
# shipped.
RELEASE_DEEPGEMM = [
    "DS41F_R11_NATIVE_HEAD_160_DIR", "DS41F_R11_NATIVE_HEAD_192_DIR", "DS41F_R11_NATIVE_MARKOV_32_DIR",
    "DS41F_R10_NATIVE_HEAD_SMALL_DIR", "DS41F_R10_NATIVE_HEAD_WIDE_DIR",
]


def apply_rewrite(code, rewrite):
    for old, new in rewrite:
        if code.count(old) != 1:
            raise RuntimeError(f"derived source rewrite expects exactly one occurrence of {old!r}, "
                               f"found {code.count(old)}")
        code = code.replace(old, new)
    return code
