// SPDX-License-Identifier: Apache-2.0
// Bind the frozen SGLang C4 indexer cache producer to compact native plans.
#include "pro_c4_index_k.h"
#include "pro_c4_index_cache.h"

#include <deepseek_v4/fused_norm_rope_v2.cuh>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

// DS_PRO_C4_LONG=1 builds the long-geometry instance: arenas up to 65536 pages and rotary
// tables up to the 1,048,576 positions of pro_geometry.rs LONG_MAX_CONTEXT.
#ifndef DS_PRO_C4_LONG
#define DS_PRO_C4_LONG 0
#endif

namespace {
constexpr uint32_t kHeadsDim = DS_PRO_C4_INDEX_HEAD_DIM;
constexpr uint32_t kPageTokens = DS_PRO_C4_INDEX_PAGE_TOKENS;
constexpr uint32_t kPageBytes = DS_PRO_C4_INDEX_PAGE_BYTES;
constexpr uint32_t kMaxRows = 32;
#if DS_PRO_C4_LONG
constexpr uint32_t kMaxPages = 65536;
constexpr uint32_t kMaxContext = 1u << 20;
#else
constexpr uint32_t kMaxPages = 2048;
constexpr uint32_t kMaxContext = 16384;
#endif
constexpr uint32_t kRatio = 4;
constexpr uint32_t kRopeDim = 64;

using Shape = DsProC4IndexKShape;
using Buffers = DsProC4IndexKBuffers;
using Plan = sglang::PlanC;
static_assert(sizeof(Plan) == 16 && alignof(Plan) == 16);
static_assert(offsetof(Plan, seq_len) == 0 && offsetof(Plan, ragged_id) == 4);
static_assert(kPageTokens == 1u << 6 && kPageBytes == kPageTokens * (kHeadsDim + 4));

bool valid_shape(const Shape& shape) {
    return shape.rows >= 1 && shape.rows <= kMaxRows &&
           shape.rotary_rows >= kRatio && shape.rotary_rows <= kMaxContext &&
           shape.pages >= 1 && shape.pages <= kMaxPages &&
           (shape.element_bytes == 2 || shape.element_bytes == 4) &&
           std::isfinite(shape.epsilon) && shape.epsilon > 0.0f;
}

bool valid_buffers(const Shape& s, const Buffers& b) {
    struct Span { const void* pointer; size_t bytes; size_t align; };
    const std::array<Span, 6> spans{{
        {b.pooled, s.rows * kHeadsDim * s.element_bytes, 4 * s.element_bytes},
        {b.norm, kHeadsDim * s.element_bytes, 4 * s.element_bytes},
        {b.rotary_f32, s.rotary_rows * kRopeDim * sizeof(float), 16},
        {b.plan, s.rows * sizeof(Plan), alignof(Plan)},
        {b.slots, s.rows * sizeof(int64_t), alignof(int64_t)},
        {b.cache, s.pages * kPageBytes, 16},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto p = reinterpret_cast<uintptr_t>(spans[i].pointer);
        if (!p || p % spans[i].align || spans[i].bytes > std::numeric_limits<uintptr_t>::max() - p)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto q = reinterpret_cast<uintptr_t>(spans[j].pointer);
            if (p < q + spans[j].bytes && q < p + spans[i].bytes) return false;
        }
    }
    return true;
}

template <typename T>
int enqueue(const Shape& s, const Buffers& b, cudaStream_t stream) {
    using namespace sglang;
    const FusedNormRopeStoreParams params{
        .input = const_cast<void*>(b.pooled),
        .handle = b.plan,
        .weight = b.norm,
        .freqs_cis = b.rotary_f32,
        .out_loc = b.slots,
        .kvcache = b.cache,
        .eps = s.epsilon,
        .compress_ratio = kRatio,
        .num_tokens = s.rows,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t launch{};
    launch.gridDim = dim3((s.rows + kNumWarps - 1) / kNumWarps);
    launch.blockDim = dim3(kBlockSize);
    launch.stream = stream;
    launch.attrs = &pdl;
    launch.numAttrs = 1;
    return cudaLaunchKernelEx(&launch,
        fused_norm_rope_indexer<T, ForwardMode::CompressExtend, 6, true, 0>, params);
}
} // namespace

extern "C" int ds_pro_c4_index_k_plan(const Shape* shape, const uint32_t* starts,
                                        const int64_t* slots, void* plan, size_t bytes) {
    if (!shape || !valid_shape(*shape) || !starts || !slots || !plan ||
        bytes != shape->rows * sizeof(Plan))
        return cudaErrorInvalidValue;

    std::array<Plan, kMaxRows> prepared{};
    for (uint32_t row = 0; row < shape->rows; ++row) {
        if (slots[row] == -1) {
            prepared[row] = Plan::invalid();
            continue;
        }
        if (slots[row] < 0 || slots[row] >= int64_t{shape->pages} * kPageTokens ||
            starts[row] > shape->rotary_rows - kRatio || starts[row] % kRatio != 0)
            return cudaErrorInvalidValue;
        for (uint32_t previous = 0; previous < row; ++previous) {
            if (slots[row] == slots[previous]) return cudaErrorInvalidValue;
        }
        prepared[row] = Plan{starts[row] + kRatio, static_cast<uint16_t>(row), 0, -1, -1};
    }
    std::memcpy(plan, prepared.data(), bytes);
    return cudaSuccess;
}

extern "C" int ds_pro_c4_index_k_validate(const Shape* shape, const Buffers* buffers) {
    return shape && buffers && valid_shape(*shape) && valid_buffers(*shape, *buffers)
        ? cudaSuccess : cudaErrorInvalidValue;
}

#if DS_PRO_C4_LONG
extern "C" int ds_pro_c4_index_k_limits(uint32_t* pages, uint32_t* rotary_rows) {
    if (!pages || !rotary_rows) return cudaErrorInvalidValue;
    *pages = kMaxPages;
    *rotary_rows = kMaxContext;
    return cudaSuccess;
}

#endif
extern "C" int ds_pro_c4_index_k_on_stream(const Shape* shape, const Buffers* buffers, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1 ||
        ds_pro_c4_index_k_validate(shape, buffers) != cudaSuccess)
        return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (shape->element_bytes == 4) return enqueue<float>(*shape, *buffers, cuda_stream);
    return enqueue<sglang::bf16_t>(*shape, *buffers, cuda_stream);
}
