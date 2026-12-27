// SPDX-License-Identifier: Apache-2.0
// BF16 tensor handoff follows SGLang's routed/shared output ownership.
// Arithmetic is the qualified native FMA and BF16 roundtrip.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
__global__ void merge_contribution(const __nv_bfloat16* routed,
                                   const __nv_bfloat16* shared,
                                   __nv_bfloat16* output, std::size_t count, float scale) {
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float sum = __fmaf_rn(__bfloat162float(routed[index]), scale,
                                   __bfloat162float(shared[index]));
        const __nv_bfloat16 rounded = __float2bfloat16_rn(sum);
        output[index] = __float2bfloat16_rn(__bfloat162float(rounded));
    }
}

bool aligned(const void* pointer) {
    return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 32 == 0;
}

bool overlaps(const void* first, const void* second, std::size_t bytes) {
    const auto a = reinterpret_cast<std::uintptr_t>(first);
    const auto b = reinterpret_cast<std::uintptr_t>(second);
    return a > UINTPTR_MAX - bytes || b > UINTPTR_MAX - bytes
        || (a < b + bytes && b < a + bytes);
}
}

extern "C" int r6_mlp_output_preload(int rank) {
    int device = -1;
    const auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    if (rank < 0 || rank >= 8 || device != rank) return cudaErrorInvalidDevice;
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, merge_contribution);
}

extern "C" int r6_mlp_output_merge(cudaStream_t stream, const void* routed,
                                  const void* shared, void* output,
                                  std::size_t count, float scale) {
    if (!stream || !aligned(routed) || !aligned(shared) || !aligned(output)
        || !count || count > 4096 * 4096 || count % 4096 || !(scale > 0.0f)
        || overlaps(output, routed, count * 2) || overlaps(output, shared, count * 2)) {
        return cudaErrorInvalidValue;
    }
    const cudaLaunchConfig_t config{
        .gridDim = dim3((count + 255) / 256),
        .blockDim = dim3(256),
        .dynamicSmemBytes = 0,
        .stream = stream,
        .attrs = nullptr,
        .numAttrs = 0,
    };
    return cudaLaunchKernelEx(&config, merge_contribution,
        static_cast<const __nv_bfloat16*>(routed), static_cast<const __nv_bfloat16*>(shared),
        static_cast<__nv_bfloat16*>(output), count, scale);
}
