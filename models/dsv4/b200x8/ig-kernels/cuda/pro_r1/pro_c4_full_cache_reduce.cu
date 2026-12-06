// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_full_cache.h"

#include <deepseek_v4/c4_v2.cuh>

namespace {
using sglang::PlanC;
static_assert(sizeof(PlanC) == 16 && alignof(PlanC) == 16);
static_assert(offsetof(PlanC, ragged_id) == 4 && offsetof(PlanC, buffer_len) == 6);
static_assert(offsetof(PlanC, read_page_0) == 8 && offsetof(PlanC, read_page_1) == 12);

template <size_t Head>
int reduce(const DsC4FullBuffers& b, cudaStream_t stream) {
    using Reduce = sglang::FlashCompress4Kernel<Head, float, float, float, true>;
    const sglang::Compress4PrefillParams params{
        .kv_buffer = b.dummy_ring_f32.data,
        .kv_input = b.joined_f32.data,
        .kv_output = b.pooled_f32.data,
        .score_bias = b.ape_f32.data,
        .plan_c = static_cast<const PlanC*>(b.plan_c_u8.data),
        .plan_w = nullptr,
        .num_compress = DS_C4_FULL_COMPRESSED,
        .num_write = 0,
    };
    constexpr auto warps_per_block = Reduce::kBlockSize / 32;
    constexpr auto warps = DS_C4_FULL_COMPRESSED * Reduce::kNumSplit;
    static_assert(warps % warps_per_block == 0);
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(warps / warps_per_block);
    config.blockDim = dim3(Reduce::kBlockSize);
    config.stream = stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Reduce::prefill_c_kernel, params);
}
}  // namespace

__attribute__((visibility("hidden")))
int ig_pro_c4_full_reduce(uint32_t head, const DsC4FullBuffers& buffers, cudaStream_t stream) {
    return head == 128 ? reduce<128>(buffers, stream) : reduce<512>(buffers, stream);
}
