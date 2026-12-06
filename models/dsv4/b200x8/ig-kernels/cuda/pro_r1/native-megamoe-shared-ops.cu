// SPDX-License-Identifier: Apache-2.0
// Device arithmetic is provided by the pinned SGLang JIT kernel sources.
#include <deepseek_v4/silu_and_mul_masked_post_quant.cuh>
#include <gemm/per_token_group_quant.cuh>

namespace {
using namespace sglang;

cudaLaunchConfig_t config(uint32_t blocks, uint32_t threads, void* stream, cudaLaunchAttribute& attr) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t out{};
    out.gridDim = dim3(blocks);
    out.blockDim = dim3(threads);
    out.stream = static_cast<cudaStream_t>(stream);
    out.attrs = &attr;
    out.numAttrs = 1;
    return out;
}

bool admit_rows(uint32_t rows, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1) return false;
    switch (rows) {
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32:
        case 64: case 128: case 1024: case 8192: return true;
        default: return false;
    }
}

bool aligned(const void* ptr) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}
}  // namespace

extern "C" int ds_mm_shared_clamp(const void* input, void* output, uint32_t rows, void* stream) {
    if (!admit_rows(rows, stream) || !aligned(input) || !aligned(output))
        return cudaErrorInvalidValue;
    constexpr uint32_t vectors_per_row = 3072 / (16 / sizeof(sglang::bf16_t));
    const sglang::SiluAndMulClampParams params{input, output, 10.0f, vectors_per_row, 1};
    cudaLaunchAttribute attr{};
    const auto launch = config(rows, vectors_per_row, stream, attr);
    return cudaLaunchKernelEx(&launch, sglang::silu_mul_clamp_kernel<sglang::bf16_t, true>, params);
}

extern "C" int ds_mm_shared_quant(const void* input, void* codes, void* scales,
                                    uint32_t rows, uint32_t columns, void* stream) {
    if (!admit_rows(rows, stream) || (columns != 7168 && columns != 3072)
        || !aligned(input) || !aligned(codes) || !aligned(scales))
        return cudaErrorInvalidValue;
    using namespace sglang;
    using Trait = QuantTrait<bf16_t, fp8_e4m3_t, 128, true, false, true, false>;
    const uint32_t groups = columns / 128;
    const uint32_t row_pitch = (rows + 3) / 4 * 4;
    const QuantKernelParams params{
        {const_cast<void*>(input), 0, columns},
        {codes, 0, columns},
        {scales, 0, 4, row_pitch * 4, groups},
        rows, columns,
    };
    const uint32_t threads = rows * groups * Trait::kNumLanes;
    cudaLaunchAttribute attr{};
    const auto launch = config((threads + Trait::kBlockSize - 1) / Trait::kBlockSize,
                               Trait::kBlockSize, stream, attr);
    return cudaLaunchKernelEx(&launch, per_token_group_quant_flat_kernel<Trait, true>, params);
}
