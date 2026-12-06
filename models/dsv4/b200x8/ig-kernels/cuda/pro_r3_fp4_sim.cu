// SPDX-License-Identifier: Apache-2.0
// R3 FP4 accuracy simulation for activations (measurement only, default off).
//
// Rewrites FP8 activations (E4M3 codes, one UE8M0 scale per row and 128-column
// block, MN-major packed words: byte block % 4 of scales[(block / 4) * tma_rows
// + row]) in place to the values a FP4 x FP4 GEMM would see: per row and 32
// columns, UE8M0 scale = ceil(max(amax, 1e-4) / 6) and E2M1 codes with
// DeepGEMM's rounding (per_token_cast_to_fp4); the FP4 values are stored back
// as E4M3 with the block scale set to the block's largest per-32 exponent
// minus 6. Values that are not exactly an E4M3 code at that scale (a 32-column
// chunk more than 8 octaves below the block's largest) become 0, as in the
// host reference (ig-engine pro_r3_fp4_sim::simulate).
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float e4m3_value(uint8_t code) {
    const int e = (code >> 3) & 0xf;
    const float m = (float)(code & 7);
    const float magnitude = e == 0 ? m * 0.001953125f /* 2^-9 */ : (8.0f + m) * __uint_as_float((uint32_t)(e - 10 + 127) << 23);
    return (code & 0x80) ? -magnitude : magnitude;
}

__device__ __forceinline__ int ue8m0_exponent(float amax) {
    const uint32_t bits = __float_as_uint(fmaxf(amax, 1e-4f) / 6.0f);
    const int e = (int)((bits >> 23) & 0xffu) + (int)((bits & 0x7fffffu) != 0);
    return min(max(e, 1), 254);
}

__device__ __forceinline__ int e2m1_index(float ax) {
    return (int)(ax > 0.25f) + (int)(ax >= 0.75f) + (int)(ax > 1.25f) + (int)(ax >= 1.75f) + (int)(ax > 2.5f)
         + (int)(ax >= 3.5f) + (int)(ax > 5.0f);
}

// Positive E4M3 code of `target` if exactly representable, else 0.
__device__ __forceinline__ uint8_t e4m3_exact(float target) {
    if (target == 0.0f) return 0;
    const uint32_t bits = __float_as_uint(target);
    const int exponent = (int)((bits >> 23) & 0xffu) - 127;
    const uint32_t mantissa = bits & 0x7fffffu;
    if (exponent >= -6) {
        if (exponent > 8 || (mantissa & 0xfffffu) != 0) return 0;
        const uint8_t code = (uint8_t)(((exponent + 7) << 3) | (mantissa >> 20));
        return code == 0x7f ? 0 : code;
    }
    // Subnormal: multiples of 2^-9 below 2^-6.
    const float scaled = target * 512.0f;
    const int steps = (int)scaled;
    return ((float)steps == scaled && steps >= 1 && steps <= 7) ? (uint8_t)steps : 0;
}

__global__ void fp4_sim_kernel(uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, int rows, int cols,
                               int64_t tma_rows) {
    const int blocks = cols / 128;
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (int64_t)rows * blocks) return;
    const int row = (int)(index / blocks), block = (int)(index % blocks);
    uint8_t* c = codes + (int64_t)row * cols + (int64_t)block * 128;
    uint8_t* scale_byte = scales + (((int64_t)(block / 4)) * tma_rows + row) * 4 + block % 4;
    const float s = __uint_as_float((uint32_t)(*scale_byte) << 23);
    const float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int exps[4];
    for (int chunk = 0; chunk < 4; ++chunk) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(e4m3_value(c[chunk * 32 + i]) * s));
        exps[chunk] = ue8m0_exponent(amax);
    }
    const int block_exp = max(max(max(exps[0], exps[1]), max(exps[2], exps[3])) - 6, 1);
    for (int chunk = 0; chunk < 4; ++chunk) {
        const float s32 = __uint_as_float((uint32_t)exps[chunk] << 23);
        const int shift = exps[chunk] - block_exp;
        for (int i = 0; i < 32; ++i) {
            const float v = e4m3_value(c[chunk * 32 + i]) * s;
            const int g = e2m1_index(fabsf(v / s32));
            uint8_t code = 0;
            if (g != 0 && shift >= -14 && shift <= 6) {
                code = e4m3_exact(grid[g] * __uint_as_float((uint32_t)(shift + 127) << 23));
            }
            c[chunk * 32 + i] = (code != 0 && v < 0.0f) ? (uint8_t)(code | 0x80) : code;
        }
    }
    *scale_byte = (uint8_t)block_exp;
}

}  // namespace

extern "C" int ig_pro_r3_fp4_sim_rows(void* codes, void* scales, uint32_t rows, uint32_t cols, uint32_t tma_rows,
                                      void* stream) {
    if (!codes || !scales || rows == 0 || cols == 0 || cols % 128 || tma_rows < rows) return (int)cudaErrorInvalidValue;
    const int64_t total = (int64_t)rows * (cols / 128);
    fp4_sim_kernel<<<(unsigned)((total + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(codes), static_cast<uint8_t*>(scales), (int)rows, (int)cols, (int64_t)tma_rows);
    return (int)cudaGetLastError();
}
