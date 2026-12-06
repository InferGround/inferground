// SPDX-License-Identifier: Apache-2.0
// C4 indexer cache layout and finite-input arithmetic follow SGLang
// 297e54fd105e974cdf401e5b4d20253a22c16f90, deepseek_v4/store.cuh
// SHA256 70e40c3765e8f2d602781f4418f88ff78cee18a994f96956de3d503a10a68ac1.
// This port adds deferred status and treats inactive rows as predicated writes.
#include "pro_c4_index_cache.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <limits>

// DS_PRO_C4_LONG=1 builds the long-geometry instance: arenas up to 65536 pages
// (65536 * 8448 bytes and 65536 * 64 slots stay within the 32-bit arithmetic below).
#ifndef DS_PRO_C4_LONG
#define DS_PRO_C4_LONG 0
#endif

namespace {
constexpr uint32_t kPageTokens = DS_PRO_C4_INDEX_PAGE_TOKENS;
constexpr uint32_t kDim = DS_PRO_C4_INDEX_HEAD_DIM;
constexpr uint32_t kPageBytes = DS_PRO_C4_INDEX_PAGE_BYTES;
constexpr uint32_t kThreads = 128;
constexpr uint32_t kMaxRows = 32;
#if DS_PRO_C4_LONG
constexpr uint32_t kMaxPages = 65536;
static_assert(uint64_t{kMaxPages} * kPageBytes < (uint64_t{1} << 32) &&
              uint64_t{kMaxPages} * kPageTokens <= uint64_t{INT32_MAX});
#else
constexpr uint32_t kMaxPages = 2048;
#endif
constexpr unsigned kAllLanes = 0xffffffff;

bool admit(void* cache, const void* input, const int32_t* slots, int32_t* status,
           uint32_t rows, uint32_t pages, void* stream) {
    if (!rows || rows > kMaxRows || !pages || pages > kMaxPages ||
        reinterpret_cast<uintptr_t>(stream) <= 1)
        return false;
    struct Range { uintptr_t base, bytes, align; };
    const std::array<Range, 4> ranges{{
        {reinterpret_cast<uintptr_t>(cache), pages * kPageBytes, 16},
        {reinterpret_cast<uintptr_t>(input), rows * kDim * sizeof(__nv_bfloat16), 16},
        {reinterpret_cast<uintptr_t>(slots), rows * sizeof(int32_t), 4},
        {reinterpret_cast<uintptr_t>(status), rows * sizeof(int32_t), 4},
    }};
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto& a = ranges[i];
        if (!a.base || a.base % a.align || a.bytes > std::numeric_limits<uintptr_t>::max() - a.base)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto& b = ranges[j];
            if (a.base < b.base + b.bytes && b.base < a.base + a.bytes) return false;
        }
    }
    return true;
}

__global__ void store(unsigned char* cache, const __nv_bfloat16* bf16, const int32_t* slots,
                      int32_t* status, uint32_t rows, uint32_t capacity) {
    const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = thread / warpSize;
    const uint32_t lane = thread % warpSize;
    if (row >= rows) return;
    const int32_t slot = slots[row];
    if (slot < 0 || uint32_t(slot) >= capacity) {
        if (lane == 0) status[row] = slot == -1 ? 0 : DS_PRO_C4_INDEX_BAD_SLOT;
        return;
    }

    const bool duplicate = lane < rows && lane != row && slots[lane] == slot;
    if (__any_sync(kAllLanes, duplicate)) {
        if (lane == 0) status[row] = DS_PRO_C4_INDEX_DUPLICATE;
        return;
    }
    const auto* input = bf16 + row * kDim + lane * 4;
    const float x0 = __bfloat162float(input[0]);
    const float x1 = __bfloat162float(input[1]);
    const float x2 = __bfloat162float(input[2]);
    const float x3 = __bfloat162float(input[3]);
    if (__any_sync(kAllLanes, !(isfinite(x0) && isfinite(x1) && isfinite(x2) && isfinite(x3)))) {
        if (lane == 0) status[row] = DS_PRO_C4_INDEX_NONFINITE;
        return;
    }
    float maximum = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(kAllLanes, maximum, delta));
    const float scale = fmaxf(1e-4f, maximum) / 448.0f;
    const float inv = 1.0f / scale;
    const auto first = __nv_cvt_float2_to_fp8x2(make_float2(x0 * inv, x1 * inv), __NV_SATFINITE, __NV_E4M3);
    const auto second = __nv_cvt_float2_to_fp8x2(make_float2(x2 * inv, x3 * inv), __NV_SATFINITE, __NV_E4M3);
    auto* page = cache + (uint32_t(slot) / kPageTokens) * kPageBytes;
    const uint32_t offset = uint32_t(slot) % kPageTokens;
    auto* output = reinterpret_cast<__nv_fp8x2_storage_t*>(page + offset * kDim);
    output[lane * 2] = first;
    output[lane * 2 + 1] = second;
    if (lane == 0) {
        reinterpret_cast<float*>(page + kPageTokens * kDim)[offset] = scale;
        status[row] = 0;
    }
}
}  // namespace

#if DS_PRO_C4_LONG
extern "C" int ds_pro_c4_index_store_limits(uint32_t* pages) {
    if (!pages) return cudaErrorInvalidValue;
    *pages = kMaxPages;
    return cudaSuccess;
}

#endif
extern "C" int ds_pro_c4_index_store_on_stream(void* cache, const void* bf16, const int32_t* slots,
                                               int32_t* status, uint32_t rows, uint32_t pages,
                                               void* stream) {
    if (!admit(cache, bf16, slots, status, rows, pages, stream))
        return cudaErrorInvalidValue;
    store<<<(rows * 32 + kThreads - 1) / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<unsigned char*>(cache), static_cast<const __nv_bfloat16*>(bf16),
        slots, status, rows, pages * kPageTokens);
    return cudaGetLastError();
}
