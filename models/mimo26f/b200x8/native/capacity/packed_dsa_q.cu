// Instantiate the pinned SGLang rope-first, no-Hadamard fused Q template.
// Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (4,096 in the capacity build).
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include "packed_dsa.h"
#include <cuda_runtime.h>
#include "main_norm_rope.cuh"

namespace {
constexpr auto kernel = sglang::fused_q_indexer_rope_hadamard_quant<sglang::bf16_t, int64_t, true, true, false>;
}

extern "C" int mimo26f_capacity_dsa_q_preload(int rank) {
    if (rank < 0 || rank >= 8) return IG_MIMO26F_DSA_GEOMETRY;
    int current = -1;
    cudaError_t status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (current != rank) return cudaErrorInvalidDevice;
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel));
}

extern "C" int mimo26f_capacity_dsa_q(const Mimo26fDsaQ *a) {
    if (!a) return IG_MIMO26F_DSA_GEOMETRY;
    if (a->rows == 0) return 0;
    if (!a->stream || a->rows > IG_MIMO26F_CAPACITY_ROWS || a->model_context == 0 || a->model_context > 1048576)
        return IG_MIMO26F_DSA_GEOMETRY;
    const Mimo26fDsaBuffer inputs[] = {a->query, a->gates, a->positions, a->rope};
    const uint64_t required[] = {uint64_t(a->rows) * 32 * 128 * 2,
        ((uint64_t(a->rows) - 1) * 160 + 32) * 2, uint64_t(a->rows) * 8,
        uint64_t(a->model_context) * 64 * 4};
    const uint64_t alignment[] = {16, 16, 8, 16};
    if (!mimo26f_dsa_extent(a->query_fp8, uint64_t(a->rows) * 32 * 128, 16)
        || !mimo26f_dsa_extent(a->weights_f32, uint64_t(a->rows) * 32 * 4, 4)) return IG_MIMO26F_DSA_EXTENT;
    if (mimo26f_dsa_overlap(a->query_fp8, a->weights_f32)) return IG_MIMO26F_DSA_ALIAS;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        if (!mimo26f_dsa_extent(inputs[i], required[i], alignment[i])) return IG_MIMO26F_DSA_EXTENT;
        if (mimo26f_dsa_overlap(a->query_fp8, inputs[i]) || mimo26f_dsa_overlap(a->weights_f32, inputs[i]))
            return IG_MIMO26F_DSA_ALIAS;
    }
    const sglang::FusedQIndexerRopeHadamardQuantParams params{
        .q_input = a->query.data, .q_fp8 = a->query_fp8.data, .weight = a->gates.data,
        .weights_out = static_cast<float*>(a->weights_f32.data), .weight_scale = 1.0f / 64.0f,
        .rope_cache = static_cast<const float*>(a->rope.data), .positions = a->positions.data,
        .weight_stride_batch = 160, .batch_size = a->rows, .num_heads = 32,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t config{.gridDim = dim3((a->rows * 32 + sglang::kFusedQNumWarps - 1) / sglang::kFusedQNumWarps),
        .blockDim = dim3(sglang::kFusedQBlockSize), .dynamicSmemBytes = 0,
        .stream = static_cast<cudaStream_t>(a->stream), .attrs = &pdl, .numAttrs = 1};
    return cudaLaunchKernelEx(&config, kernel, params);
}
