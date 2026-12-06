/* bf16_to_f32_cuda.cu - the device body of d41f_bf16_to_f32.
 *
 * Contract and semantics: csrc/d41f_abi_bf16cast.h. This file is the ONLY
 * definition of `d41f_bf16_to_f32` and `d41f_bf16_to_f32_dispatch_kind` in a
 * build that compiles it; build.rs passes `-DD41F_BF16CAST_DEVICE=1` to the C++
 * translation units when it does, and csrc/bf16_to_f32_ops.cpp then defines
 * neither.
 *
 * Why it exists
 * -------------
 * The compressor's two projections write bf16 rows and the compressor entry
 * takes f32, so the port read each row back, widened it on the host and
 * uploaded the f32 copy. In a captured decode step that read-back cannot exist
 * (the host cannot observe the bytes until the graph has run); this kernel makes
 * the widening a graph node instead. The widening is `bits << 16`, exact for
 * every bf16 value, so the output is byte-identical to the host oracle's.
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_bf16cast.h"
#include "d41f_internal.h"

namespace {

constexpr int kThreads = 256;

__global__ void bf16_to_f32_kernel(const uint16_t *source, uint32_t *target, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        target[i] = static_cast<uint32_t>(source[i]) << 16;
    }
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "bf16_to_f32: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_bf16_to_f32_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_bf16_to_f32(const d41f_tensor *in, d41f_tensor *out, void *stream) {
    int64_t n = 0;
    // The shared gate runs first, so every descriptor rejection is named the same
    // way on both bodies and nothing is written before it passes.
    const int32_t status = d41f_int_bf16_to_f32_validate(in, out, &n);
    if (status != D41F_OK) {
        return status;
    }
    if (n == 0) {
        d41f_internal_set_error("");
        return D41F_OK;
    }
    const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    bf16_to_f32_kernel<<<blocks, kThreads, 0, stream_handle>>>(
        static_cast<const uint16_t *>(in->data), static_cast<uint32_t *>(out->data), n);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
