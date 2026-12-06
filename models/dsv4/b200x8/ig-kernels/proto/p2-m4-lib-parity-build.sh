#!/usr/bin/env bash
# Build the standalone SHIPPED-library parity harness (no prototype involved).
# usage: p2-m4-lib-parity-build.sh [out-dir]
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
DSK="$(cd "$HERE/.." && pwd)"
OUT="${1:-$DSK/../../target/p2-m4-lib-parity}"
mkdir -p "$OUT"
NVCC="${NVCC:-nvcc}"
ARCH="${IG_CUDA_ARCH:-100a}"
CUBIN_DIR="${DG_TRTLLM_FP4_CUBIN_DIR:-$DSK/vendor/flashinfer/0.6.16.post3/100a/cubins}"

# The include shim: the vendored headers live inside the cubin bundle, and the
# public names are `flashinfer/trtllm/batched_gemm/...`, so create the shim from the
# vendored tree when the caller has not supplied one. This is the same closure
# `build.rs` builds for the crate.
INC_SHIM="${DG_TRTLLM_FP4_INCLUDE:-$OUT/include}"
if [ ! -e "$INC_SHIM/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export" ]; then
  EXPORT_DIR="$(dirname "$(find "$CUBIN_DIR" -type d -name trtllmGen_bmm_export | head -1)")"
  META_H="$(find "$CUBIN_DIR" -name flashinferMetaInfo.h | head -1)"
  if [ -z "$EXPORT_DIR" ] || [ -z "$META_H" ]; then
    echo "P2M4_LIB_PARITY_BUILD_FAIL reason=no_vendored_headers cubin_dir=$CUBIN_DIR" >&2
    exit 1
  fi
  mkdir -p "$INC_SHIM/flashinfer/trtllm/batched_gemm"
  ln -sfn "$EXPORT_DIR/trtllmGen_bmm_export" "$INC_SHIM/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export"
  cp -f "$META_H" "$INC_SHIM/"
  echo "-- include shim built at $INC_SHIM"
fi
# The link that works on the host: the harness TU alone against the crate's own
# archive (which already carries dg_trtllm_fp4.o and the device TU), plus -lcuda for
# cuModuleGetFunction / cuFuncSetAttribute / cuLaunchKernelEx_ptsz. Linking the TUs
# directly instead of the archive leaves buildNdTmaDescriptor unresolved, because the
# archive is built with the crate's defines.
ARCHIVE="${DG_TRTLLM_FP4_ARCHIVE:-$(find "$DSK/../../target" -name libdg_trtllm_fp4.a 2>/dev/null | head -1)}"
if [ -z "$ARCHIVE" ] || [ ! -f "$ARCHIVE" ]; then
  echo "P2M4_LIB_PARITY_BUILD_FAIL reason=no_archive (build the crate with IG_TRTLLM_FP4=1 first, or set DG_TRTLLM_FP4_ARCHIVE)" >&2
  exit 1
fi
echo "-- archive: $ARCHIVE"
"$NVCC" -std=c++17 -O2 --default-stream=per-thread --diag-suppress=177 \
  -gencode "arch=compute_${ARCH},code=sm_${ARCH}" \
  -I "$DSK/cuda" -I "$INC_SHIM" -I "$INC_SHIM/flashinfer/trtllm/batched_gemm" \
  -DDG_TRTLLM_FP4_CUBIN_DIR_BUILD="\"$CUBIN_DIR\"" \
  -DTLLM_GEN_EXPORT_INTERFACE -DTLLM_FMHA_TRTLLM_COMPAT -DTLLM_ENABLE_CUDA \
  "$DSK/tests/p2-m4-lib-parity.cu" "$ARCHIVE" \
  -o "$OUT/p2-m4-lib-parity" -L /usr/local/cuda/lib64 -lcudart -lcuda
echo "P2M4_LIB_PARITY_BUILD_OK $OUT/p2-m4-lib-parity"
