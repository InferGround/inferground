// SPDX-License-Identifier: Apache-2.0
// Pro BF16 preparation closures from SGLang at
// 00c3b143c081b9edf5b8c30b23641f91ce9dfe8b:
//   jit/csrc/deepseek_v4/rope.cuh (adjacent-pair forward/inverse rotation),
//   jit/include/sgl_kernel/dsa/indexer_rope.cuh (hadamard_128),
//   jit/include/sgl_kernel/deepseek_v4/fp4_utils.cuh and fp8_utils.cuh.
// Adaptations: independent resident outputs; preselected coefficient rows;
// explicit BF16 boundaries; contiguous K32/K64 QAT groups and diagnostic SF;
// finite flags and the CUDA per-thread stream. Framework/PDL wrappers omitted.
// E2M1 decoding uses its exact eight-value table instead of a half2 roundtrip.
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr unsigned kFull = 0xffffffffu;
__device__ __forceinline__ int ue8_exponent(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<int>((u >> 23) & 255) + ((u & 0x7fffff) != 0);
}
__device__ __forceinline__ float power_scale(int e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ float inverse_scale(int e) {
    // BF16 QAT admits at most e=253 for FP4, e=247 for FP8, so the
    // selected upstream reciprocal expression never reaches its e=254 edge.
    return __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
}
__device__ __forceinline__ float e2m1_value(unsigned code) {
    const float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float x = grid[code & 7];
    return (code & 8) ? -x : x;
}
__device__ __forceinline__ __nv_bfloat16 checked_bf16(float x, int* invalid) {
    const auto out = __float2bfloat16_rn(x);
    if (!isfinite(x) || !isfinite(__bfloat162float(out))) atomicOr(invalid, 4);
    return out;
}

template<bool Inverse>
__global__ void rope_bf16(const __nv_bfloat16* input, __nv_bfloat16* output,
                          const float* coeff, int* invalid, int tokens, int heads, int dim) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= tokens * heads) return;
    const int token = row / heads;
    const auto* src = input + static_cast<long long>(row) * dim;
    auto* dst = output + static_cast<long long>(row) * dim;
    bool bad = false;
    for (int c = lane; c < dim; c += 32) {
        const auto v = src[c];
        bad |= !isfinite(__bfloat162float(v));
        if (c < dim - 64) dst[c] = v;
    }
    const float real = coeff[token * 64 + 2 * lane];
    const float imag = coeff[token * 64 + 2 * lane + 1];
    bad |= !isfinite(real) || !isfinite(imag);
    bad = __any_sync(kFull, bad);
    if (bad && lane == 0) atomicOr(invalid, 1);
    const float x = __bfloat162float(src[dim - 64 + 2 * lane]);
    const float y = __bfloat162float(src[dim - 64 + 2 * lane + 1]);
    float a, b;
    // The two expressions are the selected standalone SGLang closure.
    if constexpr (Inverse) {
        a = x * real + y * imag;
        b = y * real - x * imag;
    } else {
        a = x * real - y * imag;
        b = x * imag + y * real;
    }
    dst[dim - 64 + 2 * lane] = checked_bf16(bad ? 0.0f : a, invalid);
    dst[dim - 64 + 2 * lane + 1] = checked_bf16(bad ? 0.0f : b, invalid);
}

__global__ void hadamard_bf16(const __nv_bfloat16* input, __nv_bfloat16* output,
                             int* invalid, int rows) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const auto* src = input + static_cast<long long>(row) * 128;
    auto* dst = output + static_cast<long long>(row) * 128;
    float data[4];
    bool bad = false;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        data[i] = __bfloat162float(src[lane * 4 + i]);
        bad |= !isfinite(data[i]);
    }
    bad = __any_sync(kFull, bad);
    if (bad && lane == 0) atomicOr(invalid, 1);
    if (bad) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) data[i] = 0.0f;
    }
    {
        const float a0=data[0], a1=data[1], a2=data[2], a3=data[3];
        data[0]=a0+a1; data[1]=a0-a1; data[2]=a2+a3; data[3]=a2-a3;
    }
    {
        const float a0=data[0], a1=data[1], a2=data[2], a3=data[3];
        data[0]=a0+a2; data[1]=a1+a3; data[2]=a0-a2; data[3]=a1-a3;
    }
    #pragma unroll
    for (unsigned mask = 1; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(kFull, data[i], mask);
            data[i] = (lane & mask) ? (other - data[i]) : (data[i] + other);
        }
    }
    // Explicit F32 representation of the official Python 128**-0.5.
    constexpr float scale = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        dst[lane * 4 + i] = checked_bf16(__fmul_rn(data[i], scale), invalid);
}

template<bool Fp4>
__global__ void qat_bf16(const __nv_bfloat16* input, __nv_bfloat16* output,
                        uint8_t* scales, int* invalid, int rows) {
    constexpr int groups_per_row = Fp4 ? 4 : 7;
    constexpr int dim = Fp4 ? 128 : 512;
    constexpr int group_width = Fp4 ? 32 : 64;
    const int lane = threadIdx.x % 32;
    const int group = blockIdx.x * 8 + threadIdx.x / 32;
    if (group >= rows * groups_per_row) return;
    const int row = group / groups_per_row;
    const int local = group % groups_per_row;
    const auto offset = static_cast<long long>(row) * dim + local * group_width;
    const float x = __bfloat162float(input[offset + lane]);
    float y = 0.0f;
    if constexpr (!Fp4) y = __bfloat162float(input[offset + lane + 32]);
    bool bad = !isfinite(x) || !isfinite(y);
    if constexpr (!Fp4) {
        if (local == 0) {
            const auto a = input[static_cast<long long>(row) * dim + 448 + lane];
            const auto b = input[static_cast<long long>(row) * dim + 480 + lane];
            bad |= !isfinite(__bfloat162float(a)) || !isfinite(__bfloat162float(b));
            output[static_cast<long long>(row) * dim + 448 + lane] = a;
            output[static_cast<long long>(row) * dim + 480 + lane] = b;
        }
    }
    bad = __any_sync(kFull, bad);
    if (bad && lane == 0) atomicOr(invalid, 1);
    float amax = fmaxf(fabsf(x), fabsf(y));
    #pragma unroll
    for (int mask=16; mask>0; mask>>=1)
        amax = fmaxf(amax, __shfl_xor_sync(kFull, amax, mask));
    constexpr float floor = Fp4 ? 6.0f * 1.1754943508222875e-38f : 1.0e-4f;
    constexpr float reciprocal = Fp4 ? 1.0f / 6.0f : 1.0f / 448.0f;
    int e = ue8_exponent(__fmul_rn(fmaxf(amax, floor), reciprocal));
    if (e < 1 || e > (Fp4 ? 253 : 247)) {
        if (lane == 0) atomicOr(invalid, 2);
        e = 127;
        bad = true;
    }
    if (lane == 0) scales[group] = static_cast<uint8_t>(e);
    const float scale = power_scale(e), inv = inverse_scale(e);
    if constexpr (Fp4) {
        // Selected SG fake_quant_x2 scaling clears an original signed zero.
        const float z = bad ? 0.0f : __fmaf_rn(x, inv, 0.0f);
        const auto packed = __nv_cvt_float2_to_fp4x2(make_float2(z, 0.0f), __NV_E2M1, cudaRoundNearest);
        output[offset + lane] = checked_bf16(__fmul_rn(e2m1_value(packed & 15), scale), invalid);
    } else {
        const float values[2] = {x, y};
        #pragma unroll
        for (int i=0; i<2; ++i) {
            const float z = bad ? 0.0f : __fmul_rn(values[i], inv);
            __nv_fp8_e4m3 q;
            q.__x = __nv_cvt_float_to_fp8(z, __NV_SATFINITE, __NV_E4M3);
            output[offset + lane + 32*i] = checked_bf16(__fmul_rn(static_cast<float>(q), scale), invalid);
        }
    }
}
int clear_flag(int* flag) {
    return static_cast<int>(cudaMemsetAsync(flag, 0, sizeof(int), cudaStreamPerThread));
}
} // namespace

extern "C" int ig_pro_rope(const void* input, void* output, const float* coeff, int* invalid,
                            int tokens, int heads, int dim, int inverse) {
    const bool geometry = (dim == 512 && (heads == 1 || heads == 128)) ||
                          (dim == 128 && (heads == 1 || heads == 64));
    const bool wide = ((tokens == 256 || tokens == 512 || tokens == 1024) && heads == 128 && dim == 512) ||
                      (tokens == 256 && heads == 1 && inverse == 0);
    if (!input || !output || !coeff || !invalid || tokens < 1 || (tokens > 128 && !wide) ||
        !geometry || (inverse != 0 && inverse != 1)) return static_cast<int>(cudaErrorInvalidValue);
    const int status = clear_flag(invalid);
    if (status != 0) return status;
    const int blocks = (tokens * heads + 3) / 4;
    if (inverse) rope_bf16<true><<<blocks,128,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), coeff, invalid, tokens, heads, dim);
    else rope_bf16<false><<<blocks,128,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), coeff, invalid, tokens, heads, dim);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_hadamard(const void* input, void* output, int* invalid, int tokens, int heads) {
    const bool wide = tokens == 256 && heads == 1;
    if (!input || !output || !invalid || tokens < 1 || (tokens > 128 && !wide) ||
        (heads != 1 && heads != 64))
        return static_cast<int>(cudaErrorInvalidValue);
    const int status = clear_flag(invalid);
    if (status != 0) return status;
    hadamard_bf16<<<(tokens*heads+3)/4,128,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), invalid, tokens*heads);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_qat(const void* input, void* output, uint8_t* scales, int* invalid,
                           int tokens, int heads, int fp4) {
    const bool geometry = (fp4 == 0 && heads == 1) || (fp4 == 1 && (heads == 1 || heads == 64));
    const bool wide = tokens == 256 && heads == 1 && fp4 == 1;
    if (!input || !output || !scales || !invalid || tokens < 1 || (tokens > 128 && !wide) || !geometry)
        return static_cast<int>(cudaErrorInvalidValue);
    const int status = clear_flag(invalid);
    if (status != 0) return status;
    if (fp4) qat_bf16<true><<<(tokens*heads*4+7)/8,256,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), scales, invalid, tokens*heads);
    else qat_bf16<false><<<(tokens*7+7)/8,256,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<__nv_bfloat16*>(output), scales, invalid, tokens);
    return static_cast<int>(cudaGetLastError());
}
