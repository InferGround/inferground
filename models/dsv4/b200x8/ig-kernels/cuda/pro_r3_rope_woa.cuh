// SPDX-License-Identifier: Apache-2.0
// R3-2b: DeepSeek-V4-Pro attention output inverse RoPE folded into the WoA
// FP8 activation quant.
//
// The unfused path runs SGLang's deepseek_rope_kernel<inverse> in place on the
// last 64 (rope) dims of every 512-dim head of the attention output O, then
// fp8_wo_a_group_major_quant_ue8m0 over all of O. Here the quant subwarp that
// owns a head's last 128-column group rotates its rope half in registers
// (same FP32 complex product, rounded to BF16 as the in-place write would)
// before the absmax and the cast, so O is read once and never rewritten.
//
// O: [rows, kGroups, kGroupHidden] BF16 with a row stride in elements.
// Codes: contiguous [rows, kGroups, kGroupHidden] E4M3.
// Scales: four UE8M0 bytes per int32, stored [kGroups][kGroupHidden / 512][aligned_rows].
// Rotary: FP32 [rotary_rows][32][cos, sin]; positions: int64 [rows].
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace pro_r3_rope_woa {

constexpr int kGroups = 16;
constexpr int kGroupHidden = 4096;
constexpr int kInputCols = kGroups * kGroupHidden;
constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;
constexpr int kTile = 128;                            // quant group
constexpr int kTilesPerGroup = kGroupHidden / kTile;  // 32
constexpr int kPacks = kTilesPerGroup / 4;            // 8
constexpr int kLanesPerTile = 8;                      // 16 BF16 (32 B) per lane
constexpr int kThreads = 128;
constexpr int kSubwarps = kThreads / kLanesPerTile;
static_assert(kHeadDim % kTile == 0 && kRopeDim * 2 == kTile, "rope must be the second half of a head's last tile");

// PDL exists from sm_90 on; the multi-architecture builds (strategy-ep8-b200 gate leg) also
// compile this for older targets, where both are no-ops (as in idx-topk/indexerTopK.cu).
__device__ __forceinline__ void grid_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void grid_release() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// Each subwarp quantizes TPS consecutive 128-column tiles of one (row, group).
template <int TPS>
__global__ void __launch_bounds__(kThreads) rope_woa_quant_kernel(
    const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ codes, uint32_t* __restrict__ scales,
    const float* __restrict__ rotary, const int64_t* __restrict__ positions, int rows, int64_t input_stride,
    int aligned_rows) {
    static_assert(kTilesPerGroup % TPS == 0, "tiles per subwarp must divide a group");
    constexpr int kChunks = kTilesPerGroup / TPS;
    const int lane = threadIdx.x % kLanesPerTile;
    const int64_t chunk = (int64_t)blockIdx.x * kSubwarps + threadIdx.x / kLanesPerTile;
    const int64_t total = (int64_t)rows * kGroups * kChunks;
    grid_wait();
    if (chunk < total) {
        const int tile0 = (int)(chunk % kChunks) * TPS;
        const int64_t row_group = chunk / kChunks;
        const int group = (int)(row_group % kGroups);
        const int64_t row = row_group / kGroups;
        const __nv_bfloat16* src = input + row * input_stride + (int64_t)group * kGroupHidden;
        uint4 raw[TPS][2];
#pragma unroll
        for (int i = 0; i < TPS; ++i) {
            const uint4* p = reinterpret_cast<const uint4*>(src + (tile0 + i) * kTile + lane * 16);
            raw[i][0] = p[0];
            raw[i][1] = p[1];
        }
        const float2* freq = nullptr;
        if (lane >= 4) {
            freq = reinterpret_cast<const float2*>(rotary + positions[row] * kRopeDim) + (lane - 4) * 8;
        }
#pragma unroll
        for (int i = 0; i < TPS; ++i) {
            const int tile = tile0 + i;
            uint32_t w[8] = {raw[i][0].x, raw[i][0].y, raw[i][0].z, raw[i][0].w,
                             raw[i][1].x, raw[i][1].y, raw[i][1].z, raw[i][1].w};
            if ((tile % (kHeadDim / kTile)) == kHeadDim / kTile - 1 && lane >= 4) {
                // Inverse RoPE on pairs (x_real, x_imag), exactly as deepseek_rope_kernel<inverse>.
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float x_real = bf_lo(w[q]);
                    const float x_imag = bf_hi(w[q]);
                    const float2 f = freq[q];
                    const float f_real = f.x;
                    const float f_imag = f.y;
                    const float o_real = x_real * f_real + x_imag * f_imag;
                    const float o_imag = x_imag * f_real - x_real * f_imag;
                    __nv_bfloat162 r = __float22bfloat162_rn(make_float2(o_real, o_imag));
                    w[q] = *reinterpret_cast<uint32_t*>(&r);
                }
            }
            float v[16];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                v[2 * q] = bf_lo(w[q]);
                v[2 * q + 1] = bf_hi(w[q]);
            }
            float amax = 1e-10f;
#pragma unroll
            for (int e = 0; e < 16; ++e) amax = fmaxf(amax, fabsf(v[e]));
#pragma unroll
            for (int o = kLanesPerTile / 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
            const int exponent = (int)((bits >> 23) & 0xffu) + (int)((bits & 0x7fffffu) != 0);
            const float y_scale = __uint_as_float((uint32_t)(127 + 127 - exponent) << 23);
            uint32_t out[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float a = fmaxf(fminf(v[4 * q] * y_scale, 448.0f), -448.0f);
                const float b = fmaxf(fminf(v[4 * q + 1] * y_scale, 448.0f), -448.0f);
                const float c = fmaxf(fminf(v[4 * q + 2] * y_scale, 448.0f), -448.0f);
                const float d = fmaxf(fminf(v[4 * q + 3] * y_scale, 448.0f), -448.0f);
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
                out[q] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *reinterpret_cast<uint4*>(codes + (row * kGroups + group) * kGroupHidden + tile * kTile + lane * 16) =
                make_uint4(out[0], out[1], out[2], out[3]);
            if (lane == 0) {
                const int64_t word = ((int64_t)group * kPacks + tile / 4) * aligned_rows + row;
                reinterpret_cast<uint8_t*>(scales)[word * 4 + tile % 4] = (uint8_t)exponent;
            }
        }
    }
    grid_release();
}

inline int aligned_rows(int rows) { return (rows + 3) / 4 * 4; }

template <int TPS>
inline cudaError_t launch_rope_woa_quant(const __nv_bfloat16* input, uint8_t* codes, uint32_t* scales,
                                         const float* rotary, const int64_t* positions, int rows,
                                         int64_t input_stride, bool pdl, cudaStream_t stream) {
    if (rows <= 0 || input_stride < kInputCols || input_stride % 8) return cudaErrorInvalidValue;
    const int64_t total = (int64_t)rows * kGroups * (kTilesPerGroup / TPS);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((unsigned)((total + kSubwarps - 1) / kSubwarps), 1, 1);
    cfg.blockDim = dim3(kThreads, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, rope_woa_quant_kernel<TPS>, input, codes, scales, rotary, positions, rows,
                              input_stride, aligned_rows(rows));
}

}  // namespace pro_r3_rope_woa
