
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 64
#endif
extern "C" int r5_router_capacity_rows(void) { return IG_MIMO26F_CAPACITY_ROWS; }
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include "tiny_gemm.cuh"

namespace {
using Router = sglang::TinyNGemmKernel<256, 6144, 16, 2, float, true>;

__global__ void merge_shared(float* routed, const float* shared, size_t count, float scale) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float sum = __fmaf_rn(routed[index], scale, shared[index]);
        routed[index] = __bfloat162float(__float2bfloat16_rn(sum));
    }
}

bool aligned(const void* ptr) {
    return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 32 == 0;
}
}

extern "C" int r5_tiny_router_preload(int rank) {
    int device = -1;
    const cudaError_t current = cudaGetDevice(&device);
    if (current != cudaSuccess) return current;
    if (rank < 0 || rank >= 8 || device != rank) return cudaErrorInvalidDevice;
    for (int rows = 1; rows <= 16; ++rows) {
        cudaFuncAttributes attributes{};
        const auto result = cudaFuncGetAttributes(
            &attributes, reinterpret_cast<const void*>(Router::kTable[rows]));
        if (result != cudaSuccess) return result;
    }
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, merge_shared);
}

extern "C" int r5_tiny_router_run(cudaStream_t stream, const void* weight, const void* input,
                                  void* logits, int rows, int input_stride) {
    if (!stream || !aligned(weight) || !aligned(input) || !aligned(logits) ||
        rows < 1 || rows > 16 || input_stride < 6144 || input_stride % 16)
        return cudaErrorInvalidValue;

    const sglang::TinyGEMMParams params{
        .out = logits,
        .x = static_cast<const sglang::bf16_t*>(input),
        .w = static_cast<const sglang::bf16_t*>(weight),
        .stride_x = input_stride,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{
        .gridDim = dim3(Router::Trait::kNumBlocks),
        .blockDim = dim3(Router::Trait::kBlockSize),
        .dynamicSmemBytes = 0,
        .stream = stream,
        .attrs = &pdl,
        .numAttrs = 1,
    };
    return cudaLaunchKernelEx(&config, Router::kTable[rows], params);
}



extern "C" int r5_router_merge(cudaStream_t stream, float* routed, const float* shared,
                               size_t count, float scale) {
    if (!stream || !aligned(routed) || !aligned(shared) || !count ||
        count > IG_MIMO26F_CAPACITY_ROWS * 6144 || count % 6144 || scale != 2.5f)
        return cudaErrorInvalidValue;
    constexpr unsigned threads = 256;
    const cudaLaunchConfig_t config{
        .gridDim = dim3((count + threads - 1) / threads),
        .blockDim = dim3(threads),
        .dynamicSmemBytes = 0,
        .stream = stream,
        .attrs = nullptr,
        .numAttrs = 0,
    };
    return cudaLaunchKernelEx(&config, merge_shared, routed, shared, count, scale);
}
