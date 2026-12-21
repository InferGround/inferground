#!/bin/bash
# Regenerate the DSV41F pinned device kernels (release assets tilelang-cubins and
# deepgemm-cubins). CPU only; nothing compiled is executed.
#
# Usage:
#   regen.sh --out DIR --jit-cache DIR --tilelang-src DIR [--deepgemm-cache DIR ...]
#            [--nvcc PATH] [--rust-src DIR] [--reference DIR] [--lineinfo]
#            [--keep-assert-paths] [ENV ...]
#   Release builds rewrite the absolute source paths in device_assert messages to
#   repo-relative ones (--relativize-assert-paths of build_pins.py; SASS unchanged,
#   verified for the fused sampler); --keep-assert-paths or --lineinfo turns it off.
#   Every option also has an environment default: TILELANG_JIT_CACHE, TILELANG_SRC,
#   DEEPGEMM_CACHE, NVCC (or CUDA_HOME), DS41F_REGEN_OUT. See README.md.
#
# 1. Run DeepInfer 774ce244 once with the official DSV41F configuration (and once
#    with nextn 5 for the DSpark kernels, with requests at temperature 1 for the
#    reject-sampling sampler) so TileLang 0.1.15 and DeepGEMM 1fc9c669 JIT the
#    kernels into their caches (--jit-cache, --deepgemm-cache).
# 2. Harvest and verify them: build_pins.py (base set, <out>/r10) and build_pins_r11.py
#    (DSpark set, <out>/r11) recompute each binary-cache key from source and nvcc options,
#    recompile with the same flags (without -lineinfo unless --lineinfo), compare SASS,
#    and check the launch contract the Rust code expects.
# 3. stage_release.py lays the 61 + 5 cubins out as <out>/stage/{tilelang,deepgemm}/<ENV>/
#    kernel.cubin (with --reference DIR it also compares SASS with a released tree); then
#    run scripts/oss/release-assets.py pack on <out>/stage.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${DS41F_REGEN_OUT:-}"
reference=""
rust_src=""
nvcc=""
pass=()
relativize=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) out="$2"; shift 2 ;;
    --out=*) out="${1#--out=}"; shift ;;
    --reference) reference="$2"; shift 2 ;;
    --reference=*) reference="${1#--reference=}"; shift ;;
    --rust-src) rust_src="$2"; pass+=("$1" "$2"); shift 2 ;;
    --nvcc) nvcc="$2"; pass+=("$1" "$2"); shift 2 ;;
    --nvcc=*) nvcc="${1#--nvcc=}"; pass+=("$1"); shift ;;
    --keep-assert-paths) relativize=0; shift ;;
    --lineinfo) relativize=0; pass+=("$1"); shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) pass+=("$1"); shift ;;
  esac
done
if [[ -z "$out" ]]; then
  echo "regen.sh: --out DIR (or DS41F_REGEN_OUT) is required" >&2
  exit 2
fi
r10_only=()
[[ $relativize -eq 1 ]] && r10_only+=(--relativize-assert-paths)  # only the base set has asserts
export CUDA_VISIBLE_DEVICES=""
# nvcc and cuobjdump write large temporaries; keep them next to the output
# (DS41F_REGEN_TMPDIR overrides) rather than on the system /tmp.
export TMPDIR="${DS41F_REGEN_TMPDIR:-$out/.tmp}"
mkdir -p "$TMPDIR"
python3 "$here/build_pins.py" --out "$out/r10" "${pass[@]}" ${r10_only[@]+"${r10_only[@]}"}
python3 "$here/build_pins_r11.py" --out "$out/r11" "${pass[@]}"
stage=(--r10 "$out/r10" --r11 "$out/r11" --stage "$out/stage" --keep-reference-deepgemm)
[[ -n "$reference" ]] && stage+=(--reference "$reference")
[[ -n "$rust_src" ]] && stage+=(--rust-src "$rust_src")
[[ -n "$nvcc" ]] && stage+=(--nvcc "$nvcc")
python3 "$here/stage_release.py" "${stage[@]}"
