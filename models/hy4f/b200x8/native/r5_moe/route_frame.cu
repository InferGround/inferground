#ifndef HY4F_CAPACITY_INPUT_TOKENS
#define HY4F_CAPACITY_INPUT_TOKENS 128
#endif
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>

namespace {
constexpr unsigned hidden = 1536;
constexpr unsigned topk = 16;
constexpr unsigned experts = 512;
constexpr unsigned threads = 256;
constexpr unsigned vec_threads = 64;

// The original route validation is shared by both explicit input formats.
__device__ __forceinline__ void prepare_selection(unsigned index, unsigned rows,
    const uint32_t* source_ids, const float* source_weights,
    int64_t* ids, float* weights, uint32_t* invalid) {
    if (index >= rows * topk) return;
    const uint32_t id = source_ids[index];
    const float weight = source_weights[index];
    if (id >= experts || !isfinite(weight) || weight < 0.0f) {
        ids[index] = -1;
        weights[index] = 0.0f;
        atomicExch(invalid, 1);
    } else {
        ids[index] = static_cast<int64_t>(id);
        weights[index] = weight;
    }

}

__global__ void prepare_route(const float *input, const uint32_t *source_ids,
    const float *source_weights, __nv_bfloat16 *bf16, int64_t *ids,
    float *weights, uint32_t *invalid, unsigned rows) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    bf16[index] = __float2bfloat16_rn(input[index]);
    prepare_selection(index, rows, source_ids, source_weights, ids, weights, invalid);
}

// SGLang-style BF16 activation handoff. Preserve the old roundtrip even for NaNs.
__global__ void prepare_bf16_route(const __nv_bfloat16 *input, const uint32_t *source_ids,
    const float *source_weights, __nv_bfloat16 *bf16, int64_t *ids,
    float *weights, uint32_t *invalid, unsigned rows) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    bf16[index] = __float2bfloat16_rn(__bfloat162float(input[index]));
    prepare_selection(index, rows, source_ids, source_weights, ids, weights, invalid);
}
// Vectorized: the same handoff with 16-byte accesses, one thread per 8 elements, each element
// still taking the bf16 -> f32 -> bf16 roundtrip. `short_copy` (negative control only) leaves
// the last 8 columns of every row unwritten.
constexpr unsigned lanes = 8;
__global__ void prepare_bf16_route_vec(const uint4 *input, const uint32_t *source_ids,
    const float *source_weights, uint4 *bf16, int64_t *ids,
    float *weights, uint32_t *invalid, unsigned rows, bool short_copy) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (!short_copy || (index + 1) % (hidden / lanes) != 0) {
        uint4 value = input[index];
        auto *element = reinterpret_cast<__nv_bfloat16 *>(&value);
#pragma unroll
        for (unsigned i = 0; i < lanes; ++i)
            element[i] = __float2bfloat16_rn(__bfloat162float(element[i]));
        bf16[index] = value;
    }
    prepare_selection(index, rows, source_ids, source_weights, ids, weights, invalid);
}
__global__ void prepare_ids(const uint32_t *source_ids, const float *source_weights,
    int64_t *ids, float *weights, uint32_t *invalid, unsigned rows) {
    prepare_selection(blockIdx.x * blockDim.x + threadIdx.x, rows, source_ids, source_weights,
                      ids, weights, invalid);
}
bool debug_short_copy() {
    static const bool enabled = [] {
        const char *value = std::getenv("HY4F_DEBUG_ROUTE_COPY_SHORT");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}
__global__ void prepare_bf16_route_status(const __nv_bfloat16 *input, const uint32_t *source_ids,
    const float *source_weights, __nv_bfloat16 *bf16, int64_t *ids,
    float *weights, uint32_t *invalid, unsigned rows, uint32_t *overflow) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0) *overflow = 0;
    bf16[index] = __float2bfloat16_rn(__bfloat162float(input[index]));
    prepare_selection(index, rows, source_ids, source_weights, ids, weights, invalid);
}
}  // namespace

extern "C" cudaError_t r5_moe_prepare_route_rows(cudaStream_t stream,
    const float *input, const uint32_t *source_ids, const float *source_weights,
    __nv_bfloat16 *bf16, int64_t *ids, float *weights, uint32_t *invalid, unsigned rows) {
    if (!stream || !input || !source_ids || !source_weights || !bf16 || !ids || !weights || !invalid || !rows || rows > HY4F_CAPACITY_INPUT_TOKENS) {
        return cudaErrorInvalidValue;
    }
    prepare_route<<<rows * (hidden / threads), threads, 0, stream>>>(
        input, source_ids, source_weights, bf16, ids, weights, invalid, rows);
    return cudaGetLastError();
}

extern "C" cudaError_t r5_moe_prepare_route(cudaStream_t stream,
    const float *input, const uint32_t *source_ids, const float *source_weights,
    __nv_bfloat16 *bf16, int64_t *ids, float *weights, uint32_t *invalid) {
    return r5_moe_prepare_route_rows(stream, input, source_ids, source_weights,
                                     bf16, ids, weights, invalid, 1);
}

extern "C" cudaError_t r6_moe_prepare_bf16_route_rows(cudaStream_t stream,
    const __nv_bfloat16 *input, const uint32_t *source_ids, const float *source_weights,
    __nv_bfloat16 *bf16, int64_t *ids, float *weights, uint32_t *invalid, unsigned rows) {
    if (!stream || !input || !source_ids || !source_weights || !bf16 || !ids || !weights || !invalid || !rows || rows > HY4F_CAPACITY_INPUT_TOKENS) {
        return cudaErrorInvalidValue;
    }
    const bool aligned = reinterpret_cast<uintptr_t>(input) % sizeof(uint4) == 0
                         && reinterpret_cast<uintptr_t>(bf16) % sizeof(uint4) == 0;
    if (aligned) {
        static_assert(hidden % (lanes * vec_threads) == 0 && topk <= hidden / lanes);
        prepare_bf16_route_vec<<<rows * (hidden / lanes / vec_threads), vec_threads, 0, stream>>>(
            reinterpret_cast<const uint4 *>(input), source_ids, source_weights,
            reinterpret_cast<uint4 *>(bf16), ids, weights, invalid, rows, debug_short_copy());
    } else {
        prepare_bf16_route<<<rows * (hidden / threads), threads, 0, stream>>>(
            input, source_ids, source_weights, bf16, ids, weights, invalid, rows);
    }
    return cudaGetLastError();
}

// Quantized input: route ids and weights only; the caller already quantized the input rows into
// the transport frame, so the BF16 rows are not staged.
extern "C" cudaError_t r10_moe_prepare_route_ids_rows(cudaStream_t stream,
    const uint32_t *source_ids, const float *source_weights, int64_t *ids, float *weights,
    uint32_t *invalid, unsigned rows) {
    if (!stream || !source_ids || !source_weights || !ids || !weights || !invalid || !rows
        || rows > HY4F_CAPACITY_INPUT_TOKENS) {
        return cudaErrorInvalidValue;
    }
    prepare_ids<<<(rows * topk + threads - 1) / threads, threads, 0, stream>>>(
        source_ids, source_weights, ids, weights, invalid, rows);
    return cudaGetLastError();
}

// Only the active decode caller uses this producer; idle keeps its original reset.
extern "C" cudaError_t r7_moe_prepare_bf16_route_status(cudaStream_t stream,
    const __nv_bfloat16 *input, const uint32_t *source_ids, const float *source_weights,
    __nv_bfloat16 *bf16, int64_t *ids, float *weights, uint32_t *invalid,
    unsigned rows, uint32_t *overflow) {
    if (!stream || !input || !source_ids || !source_weights || !bf16 || !ids || !weights
        || !invalid || !overflow || rows != 1) return cudaErrorInvalidValue;
    prepare_bf16_route_status<<<rows * (hidden / threads), threads, 0, stream>>>(
        input, source_ids, source_weights, bf16, ids, weights, invalid, rows, overflow);
    return cudaGetLastError();
}

extern "C" cudaError_t r7_moe_prepare_route_status() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes,
        reinterpret_cast<const void *>(prepare_bf16_route_status));
}

extern "C" int r5_route_token_capacity(void) { return HY4F_CAPACITY_INPUT_TOKENS; }
