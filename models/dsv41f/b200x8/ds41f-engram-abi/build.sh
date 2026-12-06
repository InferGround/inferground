#!/usr/bin/env bash
# Build libd41f_engram_r11.so, the Engram C ABI the DSV41F engine loads through
# DS41F_R10_NATIVE_ENGRAM_ABI, from the sources in this directory and the pinned vendor
# trees (vendor/DeepEP 93eb6eb2, vendor/DeepJIT-deepep cba802df). See README.md.
#
# Usage: build.sh [OUT_DIR]          (default: ./build next to this script)
#
# Inputs (environment):
#   DS41F_TORCH_DIR    libtorch root with include/ and lib/ (the engine's pinned torch)
#   DS41F_NCCL_DIR     unpacked nvidia-nccl-cu13 2.32.3 wheel's nvidia/nccl (include/, lib/),
#                      the version kernels.toml pins (byte-identical to the reference's copy)
#   DS41F_CUDA_HOME    CUDA toolkit root (default /usr/local/cuda)
#   DS41F_PY_INCLUDE   Python 3.12 headers (DeepEP's context.cpp takes the NCCL unique id
#                      through pybind11 and DeepJIT's gil.hpp includes Python.h; see README)
#   CXX, NVCC          compilers (defaults g++ and $DS41F_CUDA_HOME/bin/nvcc)
#
# The output library's exported d41f_engram_* entry set is printed at the end.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
vendor=$(cd "$here/../vendor" && pwd)
out=${1:-$here/build}
: "${DS41F_TORCH_DIR:?set DS41F_TORCH_DIR to the libtorch root}"
: "${DS41F_NCCL_DIR:?set DS41F_NCCL_DIR to the unpacked nvidia-nccl-cu13 2.32.3 nvidia/nccl directory}"
: "${DS41F_PY_INCLUDE:?set DS41F_PY_INCLUDE to the Python 3.12 include directory}"
cuda=${DS41F_CUDA_HOME:-/usr/local/cuda}
cxx=${CXX:-g++}
nvcc=${NVCC:-$cuda/bin/nvcc}
torch=$DS41F_TORCH_DIR
nccl=$DS41F_NCCL_DIR
mkdir -p "$out"

for path in "$vendor/DeepEP/csrc/kernels/comm/context.cpp" "$vendor/DeepEP/csrc/kernels/driver/driver.cpp" \
            "$vendor/DeepJIT-deepep/include" "$nccl/include/nccl.h" "$nccl/lib/libnccl.so.2" \
            "$torch/include" "$DS41F_PY_INCLUDE/Python.h"; do
    [ -e "$path" ] || { echo "build.sh: missing $path" >&2; exit 2; }
done

includes=(
    -I"$here/src"
    -I"$vendor/DeepEP" -I"$vendor/DeepEP/deep_ep/include"
    -I"$vendor/DeepJIT-deepep/include"
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include"
    -I"$cuda/include" -I"$nccl/include" -I"$DS41F_PY_INCLUDE"
)
cxxflags=(-std=c++20 -O2 -fPIC)

"$nvcc" -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Xcompiler -fPIC \
    -c "$here/src/gather.cu" -o "$out/gather.o"
"$cxx" "${cxxflags[@]}" -c "$vendor/DeepEP/csrc/kernels/comm/context.cpp" -o "$out/context.o" "${includes[@]}"
"$cxx" "${cxxflags[@]}" -c "$vendor/DeepEP/csrc/kernels/driver/driver.cpp" -o "$out/driver.o" "${includes[@]}"
"$cxx" "${cxxflags[@]}" -c "$here/src/probe_r11.cpp" -o "$out/probe_r11.o" "${includes[@]}"
"$cxx" -shared -o "$out/libd41f_engram_r11.so" \
    "$out/probe_r11.o" "$out/gather.o" "$out/context.o" "$out/driver.o" \
    -L"$torch/lib" -ltorch_cuda -ltorch_cpu -lc10 -lc10_cuda \
    -L"$cuda/lib64" -lcudart -lcuda \
    -L"$nccl/lib" -l:libnccl.so.2 \
    -lpython3.12 -Wl,--no-undefined

nm -D --defined-only "$out/libd41f_engram_r11.so" | awk '$2 == "T" && $3 ~ /^d41f_engram_/ {print $3}' | sort
sha256sum "$out/libd41f_engram_r11.so"
