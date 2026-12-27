// SPDX-License-Identifier: Apache-2.0
// Original SGLang main RoPE and absorbed-Q concatenation, thin ABI only.
// Copyright 2023-2026 SGLang Team. Source identity is frozen in the contract.
// Rows of one call: 1,024, or the build's -DHY4_CAPACITY_ROWS (4,096 in the large-step build).
#ifndef HY4F_CAPACITY_ROWS
#define HY4F_CAPACITY_ROWS 1024
#endif
#include "main_mla.h"
#include <cuda_runtime.h>
#include "rope.cuh"
#include "concat_mla.cuh"
namespace {
constexpr auto rope_kernel = sglang::fused_rope_kernel<false, 64, true,
    sglang::bf16_t, sglang::bf16_t, int64_t, 8>;
constexpr auto concat_kernel = sglang::concat_mla_absorb_q_kernel<true>;
thread_local int max_rope_blocks = 0;
int separate(const Hy4fDsaBuffer *b, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (hy4f_dsa_overlap(b[i], b[j])) return HY4F_MAIN_ALIAS;
    return 0;
}
cudaLaunchConfig_t config(uint32_t blocks, uint32_t threads, void *stream,
                          cudaLaunchAttribute *pdl) {
    *pdl = {}; pdl->id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl->val.programmaticStreamSerializationAllowed = 1;
    return {.gridDim = dim3(blocks), .blockDim = dim3(threads), .dynamicSmemBytes = 0,
        .stream = static_cast<cudaStream_t>(stream), .attrs = pdl, .numAttrs = 1};
}
}
extern "C" int hy4f_capacity_main_math_preload(int rank) {
    max_rope_blocks = 0;
    if (rank < 0 || rank >= 8) return HY4F_MAIN_GEOMETRY;
    int current = -1, sm = 0, occupancy = 0;
    auto s = cudaGetDevice(&current); if (s != cudaSuccess) return s;
    if (current != rank) return cudaErrorInvalidDevice;
    s = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, rank);
    if (s != cudaSuccess) return s;
    s = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, rope_kernel, 128, 0);
    if (s != cudaSuccess) return s;
    cudaFuncAttributes a{}; s = cudaFuncGetAttributes(&a, concat_kernel);
    if (s != cudaSuccess) return s;
    if (sm <= 0 || occupancy <= 0) return HY4F_MAIN_NOT_READY;
    max_rope_blocks = sm * occupancy; return 0;
}
extern "C" int hy4f_capacity_main_rope_heads(const Hy4fMainRope *a, uint32_t heads) {
    if (!a || (heads != 32 && heads != 64)) return HY4F_MAIN_GEOMETRY;
    if (!a->rows) return 0;
    if (!a->stream || a->rows > HY4F_CAPACITY_ROWS || !a->model_context || a->model_context > 1048576)
        return HY4F_MAIN_GEOMETRY;
    const Hy4fDsaBuffer b[] = {a->query, a->kv_projection, a->positions, a->rope};
    const uint64_t h = heads;
    const uint64_t bytes[] = {uint64_t(a->rows)*h*256*2, uint64_t(a->rows)*576*2,
        uint64_t(a->rows)*8, uint64_t(a->model_context)*64*4};
    for (unsigned i = 0; i < 4; ++i)
        if (!hy4f_dsa_extent(b[i], bytes[i], i == 2 ? 8 : 16)) return HY4F_MAIN_EXTENT;
    const auto v = separate(b, 4); if (v) return v;
    if (!max_rope_blocks) return HY4F_MAIN_NOT_READY;
    // The original host subtracts the Q-head offset from K before launch.
    const sglang::FusedRopeParams p{
        .q_ptr = static_cast<uint16_t*>(a->query.data) + 192,
        .k_ptr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(a->kv_projection.data)
            + 512*2 - h*256*2),
        .cos_sin_cache_ptr = a->rope.data, .positions = a->positions.data,
        .q_stride_bytes = h*256*2, .k_stride_bytes = 576*2,
        .head_stride_bytes = 256*2, .num_qo_heads = heads, .num_kv_heads = 1,
        .num_tokens = a->rows};
    cudaLaunchAttribute pdl{};
    const auto cfg = config(std::min(uint32_t(max_rope_blocks), ((heads+1)*a->rows+15)/16),128,a->stream,&pdl);
    return cudaLaunchKernelEx(&cfg, rope_kernel, p);
}
extern "C" int hy4f_capacity_main_rope(const Hy4fMainRope *a) {
    return hy4f_capacity_main_rope_heads(a, 64);
}
extern "C" int hy4f_capacity_main_concat_heads(const Hy4fMainConcat *a, uint32_t heads) {
    if (!a || (heads != 32 && heads != 64)) return HY4F_MAIN_GEOMETRY;
    if (!a->rows) return 0;
    if (!a->stream || a->rows > HY4F_CAPACITY_ROWS || a->reserved) return HY4F_MAIN_GEOMETRY;
    const uint64_t h = heads;
    const Hy4fDsaBuffer b[] = {a->absorbed, a->query, a->output};
    const uint64_t bytes[] = {uint64_t(a->rows)*h*512*2,
        uint64_t(a->rows)*h*256*2, uint64_t(a->rows)*h*576*2};
    for (unsigned i=0;i<3;++i)
        if (!hy4f_dsa_extent(b[i],bytes[i],16)) return HY4F_MAIN_EXTENT;
    const auto v = separate(b,3); if (v) return v;
    if (!max_rope_blocks) return HY4F_MAIN_NOT_READY;
    cudaLaunchAttribute pdl{}; const auto cfg=config((a->rows*heads+31)/32,1024,a->stream,&pdl);
    return cudaLaunchKernelEx(&cfg,concat_kernel,
        static_cast<const sglang::bf16_t*>(a->absorbed.data),
        static_cast<const sglang::bf16_t*>(a->query.data)+192,
        static_cast<sglang::bf16_t*>(a->output.data),int(a->rows*heads),64,
        int64_t(512),int(a->rows*512),int64_t(h*256),256,int64_t(h*576),576);
}
extern "C" int hy4f_capacity_main_concat(const Hy4fMainConcat *a) {
    return hy4f_capacity_main_concat_heads(a, 64);
}
