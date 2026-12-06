// SPDX-License-Identifier: Apache-2.0
// R3-2b: extern "C" entry of the inverse RoPE + WoA FP8 quant fusion
// (pro_r3_rope_woa.cuh). Codes and scales are byte-identical to the pinned
// upstream rope (inverse) followed by fp8_wo_a_group_major_quant_ue8m0.
#include <cuda_runtime.h>
#include <stdint.h>

#include "pro_r3_rope_woa.cuh"

extern "C" int ig_pro_r3_rope_woa_quant(const void* input, int64_t input_stride, void* codes, void* scales,
                                        const void* rotary, const void* positions, uint32_t rows, int pdl,
                                        void* stream) {
    using namespace pro_r3_rope_woa;
    const cudaError_t status = launch_rope_woa_quant<4>(
        static_cast<const __nv_bfloat16*>(input), static_cast<uint8_t*>(codes), static_cast<uint32_t*>(scales),
        static_cast<const float*>(rotary), static_cast<const int64_t*>(positions), static_cast<int>(rows),
        input_stride, pdl != 0, static_cast<cudaStream_t>(stream));
    return static_cast<int>(status);
}
