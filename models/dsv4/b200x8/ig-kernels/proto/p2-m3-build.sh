#!/usr/bin/env bash
# Build and run the P2-M3 numeric-layer gate (block-32 MX quantizer + CPU twin,
# Linear/R8c4/R128c4 scale emitters, the linear [T, K/32] contract).
#
# CPU-only by default: the unit test is built with g++ and needs no driver and no
# device. It compares the shared quantizer/emitter arithmetic against the
# engine's own scale rule (dg_expert_moe_common.h) and against CUDA's host
# conversion functions (cuda_fp8.h), bit for bit.
#
# Usage: ./p2-m3-build.sh [--exhaustive] [--device] [--skip-proto] [--clean]
#   --exhaustive  selftest sweeps all 2^31 positive f32 (scale rule) and all
#                 2^32 f32 bit patterns (E4M3 conversion); about 2 minutes.
#   --device      build the selftest with nvcc and, if a GPU is visible, also
#                 run the device quantizer and memcmp it with the CPU twin.
#                 Needs no lease for the build; the run needs a device.
#   --skip-proto  do not rebuild/run the trtllm-gen prototype dry-run.
#   --clean       remove $BUILD first.
#
# Env: BUILD (default ./.build), CUDA_INC (default /usr/local/cuda/include),
#      CXX (host compiler, default g++), NVCC (default nvcc),
#      CUDA_ARCH (default sm_100a, the engine's build.rs arch; the device build
#      must target the real arch, otherwise the CUDA header takes its software
#      fallback for the FP8 conversion instead of cvt.rn.satfinite).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${BUILD:-$HERE/.build}"
CUDA_INC="${CUDA_INC:-/usr/local/cuda/include}"
CXX="${CXX:-g++}"
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_100a}"
OUT="$BUILD/p2-m3-mx-quant-selftest"

EXHAUSTIVE=0
DEVICE=0
SKIP_PROTO=0
for arg in "$@"; do
  case "$arg" in
    --exhaustive) EXHAUSTIVE=1 ;;
    --device) DEVICE=1 ;;
    --skip-proto) SKIP_PROTO=1 ;;
    --clean) rm -rf "$BUILD" ;;
    -h|--help) sed -n '1,25p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$BUILD"

if [[ "$DEVICE" == 1 ]]; then
  echo "CC=$NVCC arch=$CUDA_ARCH (device parity build)"
  "$NVCC" -std=c++17 -O2 "-arch=$CUDA_ARCH" -I "$HERE" -I "$CUDA_INC" -x cu \
    "$HERE/p2-m3-mx-quant-selftest.cpp" -o "$OUT" -L /usr/local/cuda/lib64 -lcudart
else
  echo "CC=$CXX (host-only build)"
  "$CXX" -std=c++17 -O2 -Wall -Wextra -I "$HERE" -I "$CUDA_INC" \
    -x c++ "$HERE/p2-m3-mx-quant-selftest.cpp" -o "$OUT"
fi

ARGS=()
[[ "$EXHAUSTIVE" == 1 ]] && ARGS+=(--exhaustive)
[[ "$DEVICE" == 1 ]] && ARGS+=(--device)
echo
"$OUT" "${ARGS[@]}"

if [[ "$SKIP_PROTO" == 0 ]]; then
  echo
  echo "== prototype dry-run (includes the same numeric self-check) =="
  # p2-m2-build.sh builds the shim + the host TU and runs --dry-run itself.
  "$HERE/p2-m2-build.sh" | tail -3
fi
