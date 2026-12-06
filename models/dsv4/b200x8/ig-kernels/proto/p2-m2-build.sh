#!/usr/bin/env bash
# Build the P2-M2 trtllm-gen BMM ABI probe (host-only TU, no device code).
#
# The vendored trtllm-gen headers expect the flashinfer include layout
#   <root>/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/*.h
#   <root>/flashinfer/trtllm/batched_gemm/flashinferMetaInfo.h   (quoted include)
# while the vendor tree keeps flashinferMetaInfo.h one level up, so we build a
# symlink shim instead of copying 15 MB. Nothing is written outside $BUILD.
#
# Usage: ./p2-m2-build.sh [--clean]
# Env: VENDOR (default: the pinned 0.6.16.post3/100a tree), BUILD (default ./.build)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../../.." && pwd)"
VENDOR="${VENDOR:-$REPO/models/dsv4/ig-kernels/vendor/flashinfer/0.6.16.post3/100a}"
ARTIFACT="5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a"
INC="$VENDOR/cubins/$ARTIFACT/include"
BUILD="${BUILD:-$HERE/.build}"
OUT="$BUILD/p2-m2-trtllm-bmm-abi"

[[ -d "$INC/trtllmGen_bmm_export" ]] || { echo "missing vendor headers: $INC" >&2; exit 1; }
[[ -f "$INC/flashinferMetaInfo.h" ]] || { echo "missing flashinferMetaInfo.h: $INC" >&2; exit 1; }

if [[ "${1:-}" == "--clean" ]]; then rm -rf "$BUILD"; fi
mkdir -p "$BUILD/inc/flashinfer/trtllm/batched_gemm"
ln -sfn "$INC/trtllmGen_bmm_export" "$BUILD/inc/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export"
ln -sfn "$INC/flashinferMetaInfo.h" "$BUILD/inc/flashinfer/trtllm/batched_gemm/flashinferMetaInfo.h"

# TLLM_GEN_GEMM_CUBIN_PATH is the compile-time artifact prefix flashinfer bakes
# into fused_moe_trtllm_sm100.so (vendor build/build.ninja:76); the loader joins
# it with "<FunctionName>.cubin" and hands the result to getCubin().
DEFS=(
  -DTLLM_GEN_EXPORT_INTERFACE
  -DTLLM_GEN_EXPORT_FLASHINFER
  -DTLLM_ENABLE_CUDA
  -DTLLM_GEN_GEMM_CUBIN_PATH="\"$ARTIFACT/\""
)
FLAGS=(-std=c++17 -O0 -I "$BUILD/inc" -I "$INC" -I /usr/local/cuda/include)

compile_with() {
  local cc="$1"
  if [[ "$(basename "$cc")" == nvcc* ]]; then
    "$cc" "${FLAGS[@]}" "${DEFS[@]}" -x cu "$HERE/p2-m2-trtllm-bmm-abi.cu" -o "$OUT" \
      -L /usr/local/cuda/lib64 -lcuda -lcudart
  else
    "$cc" "${FLAGS[@]}" "${DEFS[@]}" -x c++ "$HERE/p2-m2-trtllm-bmm-abi.cu" -o "$OUT" \
      -L /usr/local/cuda/lib64 -lcuda -lcudart
  fi
}

# This is a host-only translation unit (no device code, no __global__), so both
# nvcc and g++ build it. nvcc is the reference compiler on the B200 host; the
# sandbox CUDA 12.8 nvcc cannot parse the local libstdc++ 9 <string>, so we fall
# back to g++ there instead of pinning a toolchain the target host does not have.
if [[ -n "${CXX:-}" ]]; then
  echo "CC=$CXX (forced)"; compile_with "$CXX"
elif command -v nvcc >/dev/null 2>&1 && compile_with nvcc; then
  echo "CC=nvcc"
else
  echo "CC=g++ (nvcc unavailable or unusable here; same TU builds with nvcc on the B200 host)"
  compile_with g++
fi

echo "built $OUT"
echo
echo "dry run (no GPU, no CUDA driver call):"
P2M2_CUBIN_ROOT="$VENDOR/cubins" "$OUT" --dry-run
