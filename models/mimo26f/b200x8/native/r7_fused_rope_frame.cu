// Mechanism reference: SGLang fused Q/K rotation and cache storage at 933853a3.
// Retain MIMO26F separated-RN FTZ arithmetic and original live-frame error predicates.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include "r7_fused_rope_frame.h"

static_assert(sizeof(mimo26f_r7_fused_frame) == 120, "fused frame ABI size");
static_assert(offsetof(mimo26f_r7_fused_frame, invalid) == 96, "fused frame pointer ABI");
static_assert(offsetof(mimo26f_r7_fused_frame, stride) == 104, "fused frame scalar ABI");
namespace {
__device__ void rotate(const __nv_bfloat16 *x, __nv_bfloat16 *out, float c, float s) {
    const float a = __fmul_rn(__bfloat162float(x[0]), c);
    const float b = __fmul_rn(__bfloat162float(x[1]), s);
    const float d = __fmul_rn(__bfloat162float(x[0]), s);
    const float e = __fmul_rn(__bfloat162float(x[1]), c);
    out[0] = __float2bfloat16_rn(__fsub_rn(a, b));
    out[1] = __float2bfloat16_rn(__fadd_rn(d, e));
}
__device__ uint32_t slot(const mimo26f_r7_fused_frame &f, uint32_t request, uint32_t pos) {
    const uint32_t physical = static_cast<const uint32_t *>(f.table)[
        static_cast<uint64_t>(request) * f.stride + pos / f.block_tokens];
    return physical < f.blocks ? physical * f.block_tokens + pos % f.block_tokens : UINT32_MAX;
}
__global__ void fused_rope_frame(mimo26f_r7_fused_frame f) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto *live = static_cast<const uint32_t *>(f.live);
    const uint32_t request = live[0], pos = live[1], length = live[2];
    const bool rotate_ok = pos < f.capacity && length == pos + 1;
    const bool admitted = request < f.stride && rotate_ok;
    const uint32_t current = admitted ? slot(f, request, pos) : UINT32_MAX;
    auto *indices = static_cast<int32_t *>(f.indices);
    indices[i] = -1;
    bool bad = !admitted || current == UINT32_MAX;
    if (admitted && i < length) {
        const uint32_t logical = static_cast<const uint32_t *>(f.logical)[i];
        const uint32_t mapped = logical < length ? slot(f, request, logical) : UINT32_MAX;
        if (mapped == UINT32_MAX) bad = true;
        else indices[i] = static_cast<int32_t>(mapped);
    }
    // All checked logical entries (<=128) and uniform current-slot checks are in block 0.
    // Other blocks NEVER write invalid: no cross-block clear/atomic race is possible.
    if (blockIdx.x == 0) {
        __shared__ unsigned errors[8];
        const unsigned any = __ballot_sync(0xffffffffu, bad);
        if (threadIdx.x % 32 == 0) errors[threadIdx.x / 32] = any;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned value = 0;
            for (unsigned w = 0; w < 8; ++w) value |= errors[w];
            *static_cast<int32_t *>(f.invalid) = value != 0;
            *static_cast<int32_t *>(f.length) = admitted ? static_cast<int32_t>(length) : 0;
        }
    }
    const unsigned pair = i % 32;
    const auto *cosine = static_cast<const float *>(f.cosine);
    const auto *sine = static_cast<const float *>(f.sine);
    if (rotate_ok) {
        auto *q = static_cast<__nv_bfloat16 *>(f.query) + (i / 32) * 256 + 192 + pair * 2;
        rotate(q, q, cosine[pos * 64 + pair * 2], sine[pos * 64 + pair * 2]);
    }
    if (i < 32) {
        const auto *key = static_cast<const __nv_bfloat16 *>(f.packed) + 2560 + i * 2;
        __nv_bfloat16 values[2];
        if (rotate_ok) rotate(key, values, cosine[pos * 64 + i * 2], sine[pos * 64 + i * 2]);
        else { values[0] = key[0]; values[1] = key[1]; }
        auto *rot = static_cast<__nv_bfloat16 *>(f.rot) + i * 2;
        rot[0] = values[0]; rot[1] = values[1];
        if (admitted && current != UINT32_MAX) {
            auto *cache = static_cast<__nv_bfloat16 *>(f.cache) + static_cast<uint64_t>(current) * 576 + 512 + i * 2;
            cache[0] = values[0]; cache[1] = values[1];
        }
    }
    if (i < 512 && admitted && current != UINT32_MAX) {
        static_cast<__nv_bfloat16 *>(f.cache)[static_cast<uint64_t>(current) * 576 + i] =
            static_cast<const __nv_bfloat16 *>(f.latent)[i];
    }
}
}
extern "C" cudaError_t mimo26f_r7_fused_rope_frame(cudaStream_t stream, const mimo26f_r7_fused_frame *f) {
    if (!stream || !f || !f->query || !f->packed || !f->latent || !f->cosine || !f->sine
        || !f->live || !f->table || !f->logical || !f->rot || !f->cache || !f->indices
        || !f->length || !f->invalid || !f->stride || !f->blocks || !f->capacity || f->capacity > 128
        || (f->block_tokens != 32 && f->block_tokens != 64 && f->block_tokens != 128)
        || f->blocks > INT32_MAX / f->block_tokens || (f->capacity - 1) / f->block_tokens >= f->stride)
        return cudaErrorInvalidValue;
    fused_rope_frame<<<8, 256, 0, stream>>>(*f);
    return cudaPeekAtLastError();
}
extern "C" cudaError_t mimo26f_r7_fused_rope_frame_prepare() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void *>(fused_rope_frame));
}
