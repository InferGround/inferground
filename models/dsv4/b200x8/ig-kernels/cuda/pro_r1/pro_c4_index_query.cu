// SPDX-License-Identifier: Apache-2.0
// Directly instantiate the frozen SGLang fused query with caller-owned buffers.
#include "pro_c4_index_query.h"
#include <deepseek_v4/main_norm_rope.cuh>

#include <array>
#include <limits>

// DS_PRO_C4_LONG=1 builds the long-geometry instance: rotary tables up to the 1,048,576
// positions of pro_geometry.rs LONG_MAX_CONTEXT.
#ifndef DS_PRO_C4_LONG
#define DS_PRO_C4_LONG 0
#endif

namespace {
constexpr uint32_t kHeads = 64;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kMaxRows = 32;
constexpr uint32_t kPrefillRows = 8192;
// One long-geometry prefill call's query rows (a varlen block's rows of one request): the kernel
// is row-parallel, so one launch covers them all instead of B32 pieces.
constexpr uint32_t kLongCallRows = 8192;
#if DS_PRO_C4_LONG
constexpr uint32_t kMaxContext = 1u << 20;
#else
constexpr uint32_t kMaxContext = 16384;
#endif
// 1 / sqrt(128) / sqrt(64), rounded to the upstream F32 parameter.
constexpr float kWeightScale = 0x1.6a09e6p-7f;

bool admit(const DsProC4IndexQueryShape& s, const DsProC4IndexQueryBuffers& b, bool full_prefill,
           uint32_t max_rows = kMaxRows) {
    if ((full_prefill ? (s.rows != kPrefillRows || s.rotary_rows < kPrefillRows)
                      : (!s.rows || s.rows > max_rows)) ||
        !s.rotary_rows || s.rotary_rows > kMaxContext ||
        s.weight_stride_bf16 < kHeads || s.weight_stride_bf16 > 65536 ||
        (s.position_bytes != sizeof(int32_t) && s.position_bytes != sizeof(int64_t))) return false;
    struct Range { uintptr_t base, bytes, alignment; };
    const uint64_t weights = uint64_t{s.rows - 1} * s.weight_stride_bf16 + kHeads;
    const std::array<Range, 6> spans{{
        {reinterpret_cast<uintptr_t>(b.query_bf16), s.rows * kHeads * kHeadDim * 2, 8},
        {reinterpret_cast<uintptr_t>(b.weight_bf16), weights * 2, 2},
        {reinterpret_cast<uintptr_t>(b.rotary_f32), s.rotary_rows * kRopeDim * 4, 16},
        {reinterpret_cast<uintptr_t>(b.positions), s.rows * s.position_bytes, s.position_bytes},
        {reinterpret_cast<uintptr_t>(b.query_fp8), s.rows * kHeads * kHeadDim, 4},
        {reinterpret_cast<uintptr_t>(b.weight_f32), s.rows * kHeads * 4, 4},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& a = spans[i];
        if (!a.base || a.base % a.alignment || a.bytes > std::numeric_limits<uintptr_t>::max() - a.base)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto& b = spans[j];
            if (a.base < b.base + b.bytes && b.base < a.base + a.bytes) return false;
        }
    }
    return true;
}

template <typename Position>
int enqueue(const DsProC4IndexQueryShape& s, const DsProC4IndexQueryBuffers& b, cudaStream_t stream) {
    using namespace sglang;
    const FusedQIndexerRopeHadamardQuantParams params{
        b.query_bf16, b.query_fp8, b.weight_bf16, b.weight_f32, kWeightScale,
        b.rotary_f32, b.positions, s.weight_stride_bf16, s.rows, kHeads,
    };
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(s.rows * kHeads / kFusedQNumWarps);
    config.blockDim = dim3(kFusedQBlockSize);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config,
        fused_q_indexer_rope_hadamard_quant<bf16_t, Position, true, false, true>, params);
}
}  // namespace

extern "C" int ds_pro_c4_index_query_on_stream(const DsProC4IndexQueryShape* shape,
                                               const DsProC4IndexQueryBuffers* buffers,
                                               void* stream) {
    if (!shape || !buffers || reinterpret_cast<uintptr_t>(stream) <= 1 || !admit(*shape, *buffers, false))
        return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    return shape->position_bytes == sizeof(int32_t) ? enqueue<int32_t>(*shape, *buffers, cuda_stream)
                                                    : enqueue<int64_t>(*shape, *buffers, cuda_stream);
}

#if DS_PRO_C4_LONG
extern "C" int ds_pro_c4_index_query_limits(uint32_t* rotary_rows) {
    if (!rotary_rows) return cudaErrorInvalidValue;
    *rotary_rows = kMaxContext;
    return cudaSuccess;
}

extern "C" int ds_pro_c4_index_query_call_on_stream(const DsProC4IndexQueryShape* shape,
                                                    const DsProC4IndexQueryBuffers* buffers,
                                                    void* stream) {
    if (!shape || !buffers || reinterpret_cast<uintptr_t>(stream) <= 1
        || !admit(*shape, *buffers, false, kLongCallRows))
        return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    return shape->position_bytes == sizeof(int32_t) ? enqueue<int32_t>(*shape, *buffers, cuda_stream)
                                                    : enqueue<int64_t>(*shape, *buffers, cuda_stream);
}

extern "C" int ds_pro_c4_index_query_call_rows(uint32_t* rows) {
    if (!rows) return cudaErrorInvalidValue;
    *rows = kLongCallRows;
    return cudaSuccess;
}

#endif
extern "C" int ds_pro_c4_index_query_m8192_validate(const DsProC4IndexQueryShape* shape,
                                                    const DsProC4IndexQueryBuffers* buffers) {
    return shape && buffers && admit(*shape, *buffers, true) ? cudaSuccess : cudaErrorInvalidValue;
}

extern "C" int ds_pro_c4_index_query_m8192_on_stream(const DsProC4IndexQueryShape* shape,
                                                     const DsProC4IndexQueryBuffers* buffers,
                                                     void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1 ||
        ds_pro_c4_index_query_m8192_validate(shape, buffers) != cudaSuccess)
        return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    return shape->position_bytes == sizeof(int32_t) ? enqueue<int32_t>(*shape, *buffers, cuda_stream)
                                                    : enqueue<int64_t>(*shape, *buffers, cuda_stream);
}
