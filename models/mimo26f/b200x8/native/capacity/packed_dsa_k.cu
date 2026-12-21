// Instantiate the pinned SGLang fused K template without changing arithmetic.
// Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (wide build: 4,096).
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include "packed_dsa.h"
#include <cuda_runtime.h>
#include "indexer_k.cuh"

namespace {
constexpr auto kernel = sglang::fused_k_indexer_norm_rope_store<sglang::bf16_t, int64_t, true, 6>;
}

extern "C" int mimo26f_capacity_dsa_k_preload(int rank) {
    if (rank < 0 || rank >= 8) return IG_MIMO26F_DSA_GEOMETRY;
    int current = -1;
    cudaError_t status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (current != rank) return cudaErrorInvalidDevice;
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel));
}

extern "C" int mimo26f_capacity_dsa_k(const Mimo26fDsaK *a) {
    if (!a) return IG_MIMO26F_DSA_GEOMETRY;
    if (a->rows == 0) return 0;
    if (!a->stream || a->rows > IG_MIMO26F_CAPACITY_ROWS || a->model_context == 0 || a->model_context > 1048576
        || a->cache_tokens == 0 || a->cache_tokens > 16 * 1048576
        || a->cache_tokens % 64 || a->rows > a->cache_tokens || a->reserved)
        return IG_MIMO26F_DSA_GEOMETRY;
    const Mimo26fDsaBuffer inputs[] = {a->projection, a->locations, a->positions, a->gamma, a->beta, a->rope};
    const uint64_t required[] = {((uint64_t(a->rows) - 1) * 160 + 128) * 2,
        uint64_t(a->rows) * 8, uint64_t(a->rows) * 8, 128 * 4, 128 * 4,
        uint64_t(a->model_context) * 64 * 4};
    const uint64_t alignment[] = {16, 8, 8, 16, 16, 16};
    if (!mimo26f_dsa_extent(a->cache, uint64_t(a->cache_tokens) * 132, 16)) return IG_MIMO26F_DSA_EXTENT;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        if (!mimo26f_dsa_extent(inputs[i], required[i], alignment[i])) return IG_MIMO26F_DSA_EXTENT;
        if (mimo26f_dsa_overlap(a->cache, inputs[i])) return IG_MIMO26F_DSA_ALIAS;
    }
    const sglang::FusedKIndexerNormRopeStoreParams params{
        .k_input = a->projection.data, .cache = a->cache.data, .indices = a->locations.data,
        .weight = static_cast<const float*>(a->gamma.data), .bias = static_cast<const float*>(a->beta.data),
        .cos_sin_cache = static_cast<const float*>(a->rope.data), .positions = a->positions.data,
        .k_input_stride_batch = 160, .batch_size = a->rows, .eps = 1.0e-6f,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{.gridDim = dim3((a->rows + 3) / 4), .blockDim = dim3(sglang::kFusedKIndexerBlockSize),
        .dynamicSmemBytes = 0, .stream = static_cast<cudaStream_t>(a->stream), .attrs = &pdl, .numAttrs = 1};
    return cudaLaunchKernelEx(&config, kernel, params);
}
