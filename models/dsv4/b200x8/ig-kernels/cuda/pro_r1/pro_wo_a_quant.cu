// SPDX-License-Identifier: Apache-2.0
// Use the frozen upstream quantizer without changing its device arithmetic.
#include "pro_wo_a_quant.h"
#include <deepseek_v4/fp8_wo_a_group_major_quant.cuh>

#include <array>
#include <limits>

namespace {
constexpr uint32_t kGroups = 16;
constexpr uint32_t kHidden = 4096;
constexpr uint32_t kInputCols = kGroups * kHidden;
constexpr uint32_t kHiddenTiles = kHidden / 128;
constexpr uint32_t kScaleWords = kHiddenTiles / 4;

uint32_t aligned_rows(uint32_t rows) {
    return (rows + 3) / 4 * 4;
}

bool admit(const DsProWoAQuantShape& s, const DsProWoAQuantBuffers& b) {
#if defined(DS_PRO_WOA_M8192)
    if (s.rows != 8192 || s.input_row_stride_bf16 != kInputCols)
        return false;
#else
    constexpr uint32_t kMaxRows = 1024;
    if (!s.rows || s.rows > kMaxRows || s.input_row_stride_bf16 < kInputCols ||
        s.input_row_stride_bf16 > 2 * kInputCols || s.input_row_stride_bf16 % 8)
        return false;
#endif
    struct Span { uintptr_t address, bytes; };
    const uint64_t input_cols = uint64_t{s.rows - 1} * s.input_row_stride_bf16 + kInputCols;
    const std::array<Span, 3> spans{{
        {reinterpret_cast<uintptr_t>(b.input_bf16), input_cols * 2},
        {reinterpret_cast<uintptr_t>(b.codes_fp8), s.rows * kInputCols},
        {reinterpret_cast<uintptr_t>(b.scales), kGroups * kScaleWords * aligned_rows(s.rows) * 4},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& a = spans[i];
        if (!a.address || a.address % 16 || a.bytes > std::numeric_limits<uintptr_t>::max() - a.address)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto& b = spans[j];
            if (a.address < b.address + b.bytes && b.address < a.address + a.bytes)
                return false;
        }
    }
    return true;
}
}  // namespace

extern "C" int ds_pro_wo_a_quant_on_stream(const DsProWoAQuantShape* shape,
                                             const DsProWoAQuantBuffers* buffers, void* stream) {
    if (!shape || !buffers || reinterpret_cast<uintptr_t>(stream) <= 1 || !admit(*shape, *buffers))
        return cudaErrorInvalidValue;
    using namespace sglang;
    const int64_t total_tiles = int64_t{shape->rows} * kGroups * kHiddenTiles;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((total_tiles + SUBWARPS_PER_BLOCK - 1) / SUBWARPS_PER_BLOCK);
    config.blockDim = dim3(SUBWARPS_PER_BLOCK * THREADS_PER_GROUP);
    config.stream = static_cast<cudaStream_t>(stream);
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, fp8_wo_a_group_major_quant_ue8m0_kernel<bf16_t, true>,
        static_cast<const bf16_t*>(buffers->input_bf16), static_cast<fp8_e4m3_t*>(buffers->codes_fp8),
        buffers->scales, total_tiles, static_cast<int>(kHiddenTiles), static_cast<int>(kScaleWords),
        static_cast<int>(kGroups), static_cast<int64_t>(aligned_rows(shape->rows)),
        static_cast<int64_t>(shape->input_row_stride_bf16));
}
