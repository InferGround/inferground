#!/usr/bin/env bash
# Build enumerate (CPU only) against the vendored DeepGEMM / DeepJIT host headers, the CUTLASS
# headers and libtorch of a fetched inferground-kernels tree, and a CUDA toolkit's headers.
#   build.sh KERNELS_DIR CUDA_HOME OUT
set -euo pipefail
K=$1; CUDA=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
V=$HERE/../../../vendor
T=$K/runtime/torch/torch
CCCL=$CUDA/targets/x86_64-linux/include/cccl
g++ -std=c++20 -O1 -D_GLIBCXX_USE_CXX11_ABI=1 -DD41F_WITH_VENDOR -DD41F_NO_PYBIND \
  -I"$V/DeepGEMM/csrc" -I"$V/DeepGEMM/deep_gemm/include" -I"$V/DeepJIT/include" \
  -I"$K/dsv41f-deps/cutlass/include" -I"$T/include" -I"$T/include/torch/csrc/api/include" \
  -I"$CUDA/include" -I"$CCCL" -I/usr/include/python3.12 \
  "$HERE/enumerate.cpp" -o "$OUT" \
  -L"$T/lib" -ltorch_cpu -lc10 -lpython3.12 -L"$CUDA/lib64" -lcudart -lcuda -lcublasLt -lcublas \
  -Wl,-rpath,"$T/lib" -Wl,-rpath,"$CUDA/lib64"
