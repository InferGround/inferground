// SPDX-License-Identifier: Apache-2.0
#include "pro_compress_b32_decode.h"

#include <deepseek_v4/fused_norm_rope_v2.cuh>
#include <cmath>

__attribute__((visibility("hidden")))
int ig_pro_compress_decode_reduce(uint32_t rows, uint32_t ratio, uint32_t head,
                              const DsProCompressB32Decode& buffers, cudaStream_t stream);

namespace {
template <size_t Head, size_t PageSlots, uint32_t Ratio>
int store(uint32_t rows, const DsProCompressB32Decode& b, float epsilon, cudaStream_t stream) {
    using namespace sglang;
    using Store = FusedNormRopeKernel<float, Head, 64, PageSlots, 0, false,
                                     deepseek_v4::KVLayout::V4, true>;
    static_assert(Store::kPageBytes == (Head == 128 ? 8448 : (Ratio == 4 ? 37440 : 1728)));
    const FusedNormRopeStoreParams params{
        .input = b.pooled_f32, .handle = b.decode_plan, .weight = b.norm_f32,
        .freqs_cis = b.rotary_f32, .out_loc = b.out_loc_i64, .kvcache = b.pages_u8,
        .eps = epsilon, .compress_ratio = Ratio, .num_tokens = rows,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Head == 128 ? (rows + kNumWarps - 1) / kNumWarps : rows);
    config.blockDim = dim3(kBlockSize);
    config.stream = stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Store::template select_kernel<ForwardMode::CompressDecode>(), params);
}
}  // namespace

extern "C" int ds_pro_compress_decode_bucket(uint32_t rows, uint32_t ratio, uint32_t head,
                                              float epsilon, const DsProCompressB32Decode* b, void* raw_stream) {
    const bool supported = (ratio == 4 && (head == 128 || head == 512))
                        || (ratio == 128 && head == 512);
    if (rows < 1 || rows > 32 || !supported || !std::isfinite(epsilon) || epsilon <= 0 || !raw_stream || !b
        || !b->joined_f32 || !b->raw_state_f32 || !b->pooled_f32 || !b->ape_f32
        || !b->decode_plan || !b->norm_f32 || !b->rotary_f32 || !b->out_loc_i64 || !b->pages_u8
        || reinterpret_cast<uintptr_t>(b->decode_plan) % 16 != 0)
        return cudaErrorInvalidValue;
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    if (const int status = ig_pro_compress_decode_reduce(rows, ratio, head, *b, stream); status != cudaSuccess)
        return status;
    if (ratio == 128) return store<512, 2, 128>(rows, *b, epsilon, stream);
    if (head == 128) return store<128, 64, 4>(rows, *b, epsilon, stream);
    return store<512, 64, 4>(rows, *b, epsilon, stream);
}

extern "C" int ds_pro_compress_b32_decode(uint32_t ratio, uint32_t head, float epsilon,
                                         const DsProCompressB32Decode* b, void* stream) {
    return ds_pro_compress_decode_bucket(32, ratio, head, epsilon, b, stream);
}
