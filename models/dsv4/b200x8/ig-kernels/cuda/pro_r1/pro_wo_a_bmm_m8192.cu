// SPDX-License-Identifier: MIT
// Keep the pinned DeepGEMM SGLang Batched kernel instantiations in one cubin.
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

template <int BlockM, int BlockN, int Stages, bool SwapAB>
static auto woa_kernel() {
    using namespace deep_gemm;
    using Major = cute::UMMA::Major;
    return &sm100_fp8_fp4_gemm_1d1d_impl<
        Major::K, Major::K, 128, 128, 128,
        0, 1024, 4096,
        BlockM, BlockN, 128,
        16, 128, 128, 128, Stages, 2, 128, 128, 2, SwapAB, 148,
        SwapAB, true, GemmType::Batched, false,
        cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        epilogue::transform::EpilogueIdentity, true>;
}

[[maybe_unused]] static const auto woa8192 = woa_kernel<240, 128, 6, true>();
