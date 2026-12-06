// SPDX-License-Identifier: Apache-2.0
#include "pro_c128_full_prefill.h"

#include <deepseek_v4/c128_v2.cuh>

namespace {
constexpr auto kCompressed = DS_PRO_C128_FULL_COMPLETIONS;
using Reduce = sglang::FlashCompress128Kernel<DS_PRO_C128_FULL_HEAD_DIM, float, float, float, true>;
static_assert(sizeof(sglang::PlanC) == 16 && alignof(sglang::PlanC) == 16);
static_assert(offsetof(sglang::PlanC, seq_len) == 0 && offsetof(sglang::PlanC, ragged_id) == 4);
static_assert(offsetof(sglang::PlanC, buffer_len) == 6 && offsetof(sglang::PlanC, read_page_1) == 12);
static_assert(Reduce::Trait::kNumSplit == 8 && Reduce::Trait::kBlockSize == 512);
}  // namespace

__attribute__((visibility("hidden")))
int ig_pro_c128_full_reduce(const DsProC128FullBuffers& b, cudaStream_t cuda_stream) {
    const auto* plan = static_cast<const sglang::PlanC*>(b.plan_c_u8.data);
    const sglang::Compress128PrefillParams reduce{
        .kv_buffer = b.ring_f32.data,
        .kv_input = b.joined_f32.data,
        .kv_output = b.pooled_f32.data,
        .score_bias = b.ape_f32.data,
        .plan_c = plan,
        .plan_w = nullptr,
        .num_compress = kCompressed,
        .num_write = 0,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kCompressed * Reduce::Trait::kNumSplit);
    config.blockDim = dim3(Reduce::Trait::kBlockSize);
    config.stream = cuda_stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Reduce::prefill_c_kernel, reduce);
}
