// SPDX-License-Identifier: Apache-2.0
#include "pro_compress_b32_decode.h"

#include <deepseek_v4/c4_v2.cuh>
#undef WRITE_KERNEL
#include <deepseek_v4/c128_v2.cuh>

namespace {
using sglang::PlanD;
static_assert(sizeof(PlanD) == 16 && alignof(PlanD) == 16);
static_assert(offsetof(PlanD, seq_len) == 0 && offsetof(PlanD, write_loc) == 4);
static_assert(offsetof(PlanD, read_page_0) == 8 && offsetof(PlanD, read_page_1) == 12);

template <typename Kernel, typename Params>
int launch_reduce(uint32_t grid, uint32_t threads, cudaStream_t stream, Kernel kernel, Params params) {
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
int c4(uint32_t rows, const DsProCompressB32Decode& b, cudaStream_t stream) {
    using Reduce = sglang::FlashCompress4Kernel<Head, float, float, float, true>;
    constexpr auto warps = Reduce::kBlockSize / 32;
    const auto blocks = (rows * Reduce::kNumSplit + warps - 1) / warps;
    const sglang::Compress4DecodeParams params{
        .kv_buffer = b.raw_state_f32, .kv_input = b.joined_f32, .kv_output = b.pooled_f32,
        .score_bias = b.ape_f32, .plan_d = static_cast<const PlanD*>(b.decode_plan),
        .batch_size = rows,
    };
    return launch_reduce(blocks, Reduce::kBlockSize, stream, Reduce::decode_kernel, params);
}

int c128(uint32_t rows, const DsProCompressB32Decode& b, cudaStream_t stream) {
    using Reduce = sglang::FlashCompress128Kernel<512, float, float, float, true>;
    const sglang::Compress128DecodeParams params{
        .kv_buffer = b.raw_state_f32, .kv_input = b.joined_f32, .kv_output = b.pooled_f32,
        .score_bias = b.ape_f32, .plan_d = static_cast<const PlanD*>(b.decode_plan),
        .batch_size = rows,
    };
    return launch_reduce(rows * Reduce::Trait::kNumSplit, Reduce::Trait::kBlockSize,
                         stream, Reduce::decode_kernel, params);
}
}  // namespace

__attribute__((visibility("hidden")))
int ig_pro_compress_decode_reduce(uint32_t rows, uint32_t ratio, uint32_t head,
                              const DsProCompressB32Decode& buffers, cudaStream_t stream) {
    if (ratio == 128) return c128(rows, buffers, stream);
    if (head == 128) return c4<128>(rows, buffers, stream);
    return c4<512>(rows, buffers, stream);
}
