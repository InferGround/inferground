#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "indexer_k.cuh"

namespace {
constexpr int projected = 160;
constexpr int page_bits = 6;
constexpr float epsilon = 1.0e-6f;

constexpr auto store = sglang::fused_k_indexer_norm_rope_store<sglang::bf16_t, int64_t, true, page_bits>;

bool aligned(const void* pointer) {
    return pointer && reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}
}

extern "C" int r5_dsa_k_preload(int rank) {
    int current = -1;
    const cudaError_t status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (rank < 0 || rank >= 8 || rank != current) return cudaErrorInvalidDevice;
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(store));
}

extern "C" int r5_dsa_k_store(cudaStream_t stream, const void* projection, void* cache,
                             const void* positions, const float* gamma, const float* beta,
                             const float* rope, int rows) {
    if (!stream || !aligned(projection) || !aligned(cache) || !positions || !aligned(gamma)
        || !aligned(beta) || !aligned(rope) || rows < 1 || rows > 64) return -1001;
    // This rank-private 128-token cache uses an identity slot map over two 64-token pages.
    const sglang::FusedKIndexerNormRopeStoreParams params{
        .k_input = projection,
        .cache = cache,
        .indices = positions,
        .weight = gamma,
        .bias = beta,
        .cos_sin_cache = rope,
        .positions = positions,
        .k_input_stride_batch = projected,
        .batch_size = static_cast<uint32_t>(rows),
        .eps = epsilon,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{
        .gridDim = dim3((rows + 3) / 4),
        .blockDim = dim3(sglang::kFusedKIndexerBlockSize),
        .dynamicSmemBytes = 0,
        .stream = stream,
        .attrs = &pdl,
        .numAttrs = 1,
    };
    return cudaLaunchKernelEx(&config, store, params);
}
