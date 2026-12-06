// SPDX-License-Identifier: Apache-2.0
// BF16 boundaries mirror SGLang 00c3b143c081b9edf5b8c30b23641f91ce9dfe8b,
// kernels/ops/attention/dsv4/fp4_indexer.py::_fp4_index_logits_tile.
// The existing cuBLASLt BF16 ABI supplies the dot; this closure explicitly
// rounds dot, weighted product, and final score to BF16. SG warp reduction
// replaces Triton tl.sum. QAT inputs are already BF16, not packed cache rows.
// Top-k calls the K0-selected vendored TRT implementation without changing it;
// adaptations are the per-thread stream, checked prefix, and pool offset.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "tensorrt_llm/kernels/IndexerTopK.h"
#include "tensorrt_llm/kernels/IndexerTopKLaunchGuard.h"

namespace {
constexpr unsigned kFull = 0xffffffffu;
__device__ __forceinline__ float boundary(float x, int* invalid) {
    const float y = __bfloat162float(__float2bfloat16_rn(x));
    if (!isfinite(x) || !isfinite(y)) atomicOr(invalid, 2);
    return y;
}
__global__ void finite_inputs(const __nv_bfloat16* q, const __nv_bfloat16* k,
                              const __nv_bfloat16* w, int* invalid,
                              int nq, int nk, int nw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((i < nq && !isfinite(__bfloat162float(q[i]))) ||
        (i < nk && !isfinite(__bfloat162float(k[i]))) ||
        (i < nw && !isfinite(__bfloat162float(w[i])))) atomicOr(invalid, 1);
}
__global__ void scale_weights(const __nv_bfloat16* input, __nv_bfloat16* output,
                              int count, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // Official head_dim**-0.5 * n_heads**-0.5, represented as F32.
    constexpr float scale = 0.011048543456039806f;
    const float x = __bfloat162float(input[i]);
    if (!isfinite(x)) atomicOr(invalid, 1);
    output[i] = __float2bfloat16_rn(boundary(__fmul_rn(x, scale), invalid));
}
__global__ void finish_score(const float* dots, const __nv_bfloat16* weights,
                             float* scores, int cap, int live, int* invalid) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    if (col >= cap) return;
    if (col >= live) {
        if (lane == 0) scores[col] = -INFINITY;
        return;
    }
    float values[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int h = lane + 32 * i;
        const float dot = boundary(dots[static_cast<long long>(h) * cap + col], invalid);
        values[i] = boundary(__fmul_rn(fmaxf(dot, 0.0f), __bfloat162float(weights[h])), invalid);
    }
    float sum = __fadd_rn(values[0], values[1]);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, mask));
    if (lane == 0) scores[col] = boundary(sum, invalid);
}
__global__ void store_live(int* dst, int live) { *dst = live; }
__global__ void check_score_row(const float* scores, int cap, int live, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap && ((i < live && !isfinite(scores[i])) ||
                    (i >= live && scores[i] != -INFINITY))) atomicOr(invalid, 1);
}
__global__ void remap_indices(int* indices, const float* scores, int requested,
                              int selected, int live, int offset, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= requested) return;
    const int idx = indices[i];
    if (i >= selected) { indices[i] = -1; return; }
    if (idx < 0 || idx >= live || !isfinite(scores[idx])) {
        atomicOr(invalid, 4);
        indices[i] = -1;
    } else indices[i] = idx + offset;
}
} // namespace

extern "C" int ig_pro_index_clear(int* invalid) {
    if (!invalid) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaMemsetAsync(invalid, 0, 4, cudaStreamPerThread));
}
extern "C" int ig_pro_index_check_scores(const float* scores, int cap, int live, int* invalid) {
    if (!scores || !invalid || cap < 128 || cap > 262144 || cap % 128 || live < 0 || live > cap)
        return static_cast<int>(cudaErrorInvalidValue);
    check_score_row<<<(cap+255)/256,256,0,cudaStreamPerThread>>>(scores, cap, live, invalid);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_index_validate(const void* q, const void* k, const void* w,
                                      int* invalid, int m, int cap) {
    if (!q || !k || !w || !invalid || m < 1 || m > 128 || cap < 128 || cap > 262144 || cap % 128)
        return static_cast<int>(cudaErrorInvalidValue);
    int status = static_cast<int>(cudaMemsetAsync(invalid, 0, 4, cudaStreamPerThread));
    if (status) return status;
    const int nq = m * 64 * 128, nk = cap * 128, nw = m * 64;
    finite_inputs<<<(std::max(nq, nk)+255)/256,256,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(w), invalid, nq, nk, nw);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int ig_pro_index_scale(const void* input, void* output, int m, int* invalid) {
    if (!input || !output || !invalid || m < 1 || m > 128) return static_cast<int>(cudaErrorInvalidValue);
    int status = static_cast<int>(cudaMemsetAsync(invalid, 0, 4, cudaStreamPerThread));
    if (status) return status;
    scale_weights<<<(m*64+255)/256,256,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), m*64, invalid);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int ig_pro_index_finish(const float* dots, const void* weights, float* scores,
                                    int cap, int live, int* invalid) {
    if (!dots || !weights || !scores || !invalid || cap < 128 || cap > 262144 ||
        cap % 128 || live < 0 || live > cap) return static_cast<int>(cudaErrorInvalidValue);
    finish_score<<<(cap+3)/4,128,0,cudaStreamPerThread>>>(
        dots, static_cast<const __nv_bfloat16*>(weights), scores, cap, live, invalid);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int ig_pro_index_select_fits(int cap, int requested, int live) {
    if (cap < 128 || cap > 262144 || cap % 128 || requested < 1 || requested > 1024 ||
        requested > cap || live < 0 || live > cap) return 0;
    int device = 0, major = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major < 9)
        return 0;
    if (live == 0) return 1;
    return tensorrt_llm::kernels::indexerTopKDecodeLaunchFits(1, cap, std::min(requested,live), 0);
}
extern "C" int ig_pro_index_select(int* indices, const float* scores, int* seq_len,
                                    float* aux_logits, int* aux_indices, int cap,
                                    int requested, int live, int offset, int* invalid) {
    if (!indices || !scores || !seq_len || !aux_logits || !aux_indices || !invalid ||
        offset < 0 || offset > INT32_MAX-cap || !ig_pro_index_select_fits(cap, requested, live))
        return static_cast<int>(cudaErrorInvalidValue);
    int status = static_cast<int>(cudaMemsetAsync(indices, 0xff, requested*4, cudaStreamPerThread));
    if (status || live == 0) return status;
    const int selected = std::min(requested, live);
    store_live<<<1,1,0,cudaStreamPerThread>>>(seq_len, live);
    status = static_cast<int>(cudaGetLastError());
    if (status) return status;
    tensorrt_llm::kernels::invokeIndexerTopKDecode(scores, seq_len, indices, aux_logits, aux_indices,
        0, 1, cap, cap, 1, 1, selected, 1, cudaStreamPerThread);
    status = static_cast<int>(cudaGetLastError());
    if (status) return status;
    remap_indices<<<(requested+255)/256,256,0,cudaStreamPerThread>>>(
        indices, scores, requested, selected, live, offset, invalid);
    return static_cast<int>(cudaGetLastError());
}
