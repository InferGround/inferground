// SPDX-License-Identifier: Apache-2.0
// R3 FP4 stage A: BF16 activations -> packed MXFP4 for DeepGEMM E2M1 x E2M1.
//
// Per row and 32 columns: UE8M0 scale = ceil(max(amax, 1e-4) / 6) (a power of
// two), E2M1 codes of x / scale with DeepGEMM's per_token_cast_to_fp4 rounding
// (boundaries 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0; ties to the even code).
// Codes: [rows, cols / 2] bytes, two per byte, low nibble first. Scales: one
// byte per (row, 32 columns), packed four per int32 as MN-major words
// scales[(chunk / 4) * tma_rows + row], byte chunk % 4 (DeepGEMM's
// TMA-aligned layout; tma_rows = rows rounded up to 4).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ uint32_t e2m1(float x, float inverse_scale) {
    const float ax = fabsf(x) * inverse_scale;
    const uint32_t code = (uint32_t)(ax > 0.25f) + (uint32_t)(ax >= 0.75f) + (uint32_t)(ax > 1.25f)
                        + (uint32_t)(ax >= 1.75f) + (uint32_t)(ax > 2.5f) + (uint32_t)(ax >= 3.5f)
                        + (uint32_t)(ax > 5.0f);
    return code | ((x < 0.0f && code != 0) ? 8u : 0u);
}

// One thread per (row, 32-column chunk): 64 input bytes, 16 output bytes.
__global__ void __launch_bounds__(256) fp4_quant_kernel(const uint4* __restrict__ input, uint4* __restrict__ codes,
                                                        uint8_t* __restrict__ scales, int rows, int chunks,
                                                        int64_t input_stride_vectors, int64_t tma_rows) {
    const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (int64_t)rows * chunks) return;
    const int row = (int)(index / chunks), chunk = (int)(index % chunks);
    const uint4* in = input + (int64_t)row * input_stride_vectors + (int64_t)chunk * 4;
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 v = in[i];
        w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fmaxf(fabsf(bf_lo(w[i])), fabsf(bf_hi(w[i]))));
    const uint32_t bits = __float_as_uint(fmaxf(amax, 1e-4f) / 6.0f);
    int exponent = (int)((bits >> 23) & 0xffu) + (int)((bits & 0x7fffffu) != 0);
    exponent = min(max(exponent, 1), 254);
    const float inverse = __uint_as_float((uint32_t)(254 - exponent) << 23);
    uint32_t out[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t pair = w[4 * q + j];
            const uint32_t byte = e2m1(bf_lo(pair), inverse) | (e2m1(bf_hi(pair), inverse) << 4);
            word |= byte << (8 * j);
        }
        out[q] = word;
    }
    codes[(int64_t)row * chunks + chunk] = make_uint4(out[0], out[1], out[2], out[3]);
    scales[(((int64_t)(chunk / 4)) * tma_rows + row) * 4 + chunk % 4] = (uint8_t)exponent;
}

}  // namespace

extern "C" int ig_pro_r3_fp4_quant(const void* input, void* codes, void* scales, uint32_t rows, uint32_t cols,
                                   uint32_t tma_rows, void* stream) {
    if (!input || !codes || !scales || rows == 0 || cols == 0 || cols % 128 || tma_rows < rows
        || (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(codes)) % 16) {
        return (int)cudaErrorInvalidValue;
    }
    const int chunks = (int)(cols / 32);
    const int64_t total = (int64_t)rows * chunks;
    fp4_quant_kernel<<<(unsigned)((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(codes), static_cast<uint8_t*>(scales), (int)rows, chunks,
        (int64_t)cols / 8, (int64_t)tma_rows);
    return (int)cudaGetLastError();
}
