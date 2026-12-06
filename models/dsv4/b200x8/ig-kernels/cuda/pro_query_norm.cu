// SPDX-License-Identifier: Apache-2.0
// Pro-only specialization of SGLang fused_q_norm_rope's warp/head norm.
// Upstream: sgl-project/sglang 00c3b143c081b9edf5b8c30b23641f91ce9dfe8b,
// python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh.
// Adaptations: standalone 128x512 query norm; no framework, PDL or RoPE;
// explicit BF16 square/mean/eps/rsqrt boundaries from official model.py.
// Warp reduction uses the equivalent TRT-LLM XOR pattern at bc80cae520.
// All buffers belong to the checked caller; launches use its per-thread stream.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {
__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__global__ void pro_query_norm(const __nv_bfloat16* input, __nv_bfloat16* output,
                              int* invalid, int rows, float eps) {
    constexpr int kHead = 512;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= rows) return;
    const auto* src = input + static_cast<long long>(row) * kHead;
    auto* dst = output + static_cast<long long>(row) * kHead;
    float values[16];
    float square_sum = 0.0f;
    bool bad = false;
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tile * 8 + j;
            const int col = tile * 256 + lane * 8 + j;
            const float x = __bfloat162float(src[col]);
            values[i] = x;
            bad |= !isfinite(x);
            square_sum = __fadd_rn(square_sum, bf16_round(__fmul_rn(x, x)));
        }
    }
    const bool invalid_input = __any_sync(0xffffffffu, bad);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        square_sum = __fadd_rn(square_sum, __shfl_xor_sync(0xffffffffu, square_sum, mask));
    const float mean = bf16_round(__fmul_rn(square_sum, 1.0f / kHead));
    const float with_eps = bf16_round(__fadd_rn(mean, eps));
    const float scale = bf16_round(rsqrtf(with_eps));
    const bool invalid_math = !isfinite(square_sum) || !isfinite(scale) || !(with_eps > 0.0f);
    if (invalid_input || invalid_math) {
        if (lane == 0) atomicOr(invalid, invalid_input ? 1 : 2);
    }
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = tile * 8 + j;
            const int col = tile * 256 + lane * 8 + j;
            const float y = invalid_input || invalid_math ? 0.0f : __fmul_rn(values[i], scale);
            if (!isfinite(y)) atomicOr(invalid, 4);
            dst[col] = __float2bfloat16_rn(y);
        }
    }
}
} // namespace

extern "C" int ig_pro_query_norm(const void* input, void* output, int* invalid,
                                  int tokens, float eps) {
    if (!input || !output || !invalid || tokens < 1 || (tokens > 128 && tokens != 256 && tokens != 512 && tokens != 1024) ||
        !std::isfinite(eps) || !(eps > 0.0f)) return static_cast<int>(cudaErrorInvalidValue);
    auto status = cudaMemsetAsync(invalid, 0, sizeof(int), cudaStreamPerThread);
    if (status != cudaSuccess) return static_cast<int>(status);
    const int rows = tokens * 128;
    pro_query_norm<<<(rows + 7) / 8, 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), invalid, rows, eps);
    return static_cast<int>(cudaGetLastError());
}
