
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        1024,
        5120, 2304,
        384, 1,
        6, 64, 128,
        128, 16,
        16, 128,
        128,
        9600,
        153600,
        9,
        5120,
        128, 128, 256,
        148, 8,
        0x1.4p+3f,
        true,
        cutlass::detail::float_e2m1_unpacksmem_t
    >);
};
