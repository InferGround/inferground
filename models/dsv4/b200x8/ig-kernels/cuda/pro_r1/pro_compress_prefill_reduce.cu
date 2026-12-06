// SPDX-License-Identifier: Apache-2.0
// Host launches of the pinned SGLang c4_v2 / c128_v2 prefill reducers (the
// same instantiations the decode units already compile), with the launch
// geometry of their upstream run_prefill.
#include "pro_compress_prefill.h"

#include <deepseek_v4/c4_v2.cuh>
#undef WRITE_KERNEL
#include <deepseek_v4/c128_v2.cuh>

namespace {
using sglang::PlanC;
using sglang::PlanW;
static_assert(sizeof(PlanC) == 16 && alignof(PlanC) == 16);
static_assert(offsetof(PlanC, seq_len) == 0 && offsetof(PlanC, ragged_id) == 4);
static_assert(offsetof(PlanC, buffer_len) == 6 && offsetof(PlanC, read_page_0) == 8);
static_assert(offsetof(PlanC, read_page_1) == 12);
static_assert(sizeof(PlanW) == 8 && alignof(PlanW) == 8);
static_assert(offsetof(PlanW, ragged_id) == 0 && offsetof(PlanW, write_loc) == 4);

template <typename Kernel, typename Params>
int launch(uint32_t grid, uint32_t threads, cudaStream_t stream, Kernel kernel, Params params) {
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(threads);
    config.stream = stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, params);
}

template <size_t Head>
int c4(uint32_t num_c, uint32_t num_w, const DsProCompressPrefill& b, cudaStream_t stream) {
    using Reduce = sglang::FlashCompress4Kernel<Head, float, float, float, true>;
    const sglang::Compress4PrefillParams params{
        .kv_buffer = b.raw_state_f32, .kv_input = b.kv_input_f32, .kv_output = b.pooled_f32,
        .score_bias = b.ape_f32, .plan_c = static_cast<const PlanC*>(b.plan_c),
        .plan_w = static_cast<const PlanW*>(b.plan_w), .num_compress = num_c, .num_write = num_w,
    };
    const auto blocks = [](uint32_t plans) {
        return (plans * Reduce::kNumSplit + Reduce::kWarpsPerBlock - 1) / Reduce::kWarpsPerBlock;
    };
    if (num_c != 0) {
        if (const int status = launch(blocks(num_c), Reduce::kBlockSize, stream, Reduce::prefill_c_kernel, params);
            status != cudaSuccess)
            return status;
    }
    if (num_w != 0) return launch(blocks(num_w), Reduce::kBlockSize, stream, Reduce::prefill_w_kernel, params);
    return cudaSuccess;
}

int c128(uint32_t num_c, uint32_t num_w, const DsProCompressPrefill& b, cudaStream_t stream) {
    using Reduce = sglang::FlashCompress128Kernel<512, float, float, float, true>;
    using Trait = typename Reduce::Trait;
    const sglang::Compress128PrefillParams params{
        .kv_buffer = b.raw_state_f32, .kv_input = b.kv_input_f32, .kv_output = b.pooled_f32,
        .score_bias = b.ape_f32, .plan_c = static_cast<const PlanC*>(b.plan_c),
        .plan_w = static_cast<const PlanW*>(b.plan_w), .num_compress = num_c, .num_write = num_w,
    };
    if (num_c != 0) {
        if (const int status = launch(num_c * Trait::kNumSplit, Trait::kBlockSize, stream,
                                      Reduce::prefill_c_kernel, params);
            status != cudaSuccess)
            return status;
    }
    if (num_w != 0) {
        const uint32_t blocks = (num_w * Trait::kNumSplit + Trait::kNumWriteWarps - 1) / Trait::kNumWriteWarps;
        return launch(blocks, Trait::kWriteBlockSize, stream, Reduce::prefill_w_kernel, params);
    }
    return cudaSuccess;
}
}  // namespace

extern "C" int ds_pro_compress_prefill(uint32_t ratio, uint32_t head, uint32_t num_q, uint32_t num_c,
                                       uint32_t num_w, const DsProCompressPrefill* b, void* raw_stream) {
    const bool supported = (ratio == 4 && (head == 128 || head == 512)) || (ratio == 128 && head == 512);
    // Upstream run_prefill: every write plan names a distinct ragged row.
    if (!supported || !raw_stream || !b || num_w > num_q || num_c > num_q || num_q > 65536
        || ((num_c != 0 || num_w != 0) && (!b->kv_input_f32 || !b->raw_state_f32 || !b->ape_f32))
        || (num_c != 0 && (!b->pooled_f32 || !b->plan_c || reinterpret_cast<uintptr_t>(b->plan_c) % 16 != 0))
        || (num_w != 0 && (!b->plan_w || reinterpret_cast<uintptr_t>(b->plan_w) % 8 != 0)))
        return cudaErrorInvalidValue;
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    if (ratio == 128) return c128(num_c, num_w, *b, stream);
    if (head == 128) return c4<128>(num_c, num_w, *b, stream);
    return c4<512>(num_c, num_w, *b, stream);
}
