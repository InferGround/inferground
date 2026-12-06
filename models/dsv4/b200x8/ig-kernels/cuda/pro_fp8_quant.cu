/* Pro BF16 -> E4M3 + packed UE8M0 producer.
 *
 * Per-row lane/reduction/packing port of this project's validated
 * ig_fp8_act_quant.cu per_row branch (S1 W-E, including the lane-major fix).
 * Pro semantics follow pinned DeepGEMM 057ca5964 utils/math.py and the
 * checkpoint inference/kernel.py: amax floor 1e-4, block K=128, BF16 input.
 * Differences: Pro-only typed entry, full [G,M,K] rows (no CSR gather),
 * explicit nonfinite flag, and official FP32 reciprocal multiply for scale.
 * The legacy producer is unchanged. No computation is delegated to Torch.
 *
 * DeepGEMM semantic source license:
 * MIT License
 * Copyright (c) 2025 DeepSeek
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {
constexpr int kBlock = 128;

__global__ void pro_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ output,
    uint32_t* __restrict__ scales, uint32_t* __restrict__ invalid,
    int rows, int cols, int tma_m, int packed_sf_k) {
    const int group = blockIdx.z;
    const int r0 = blockIdx.x * kBlock;
    const int c0 = blockIdx.y * kBlock;
    const int nrows = min(kBlock, rows-r0);
    const int tid = threadIdx.x;
    const int lane = tid % 2;
    const int local_row = tid / 2;
    __shared__ float partial[256];
    __shared__ uint8_t exponents[kBlock];
    float amax = 0.0f;
    if (local_row < nrows) {
        for (int column = lane; column < kBlock; column += 2) {
            const size_t offset = ((size_t)group*rows+r0+local_row)*cols+c0+column;
            const float value = __bfloat162float(input[offset]);
            if ((__float_as_uint(value)&0x7f800000u)==0x7f800000u) atomicOr(invalid,1u);
            amax = fmaxf(amax,fabsf(value));
        }
    }
    // Preserve the validated lane-major layout: row r reads r and 128+r.
    partial[lane*kBlock+local_row]=amax;
    __syncthreads();
    if (tid < kBlock) {
        const float maximum=fmaxf(fmaxf(partial[tid],partial[kBlock+tid]),1e-4f);
        const float target=__fmul_rn(maximum,1.0f/448.0f);
        const uint32_t bits=__float_as_uint(target);
        const int exponent=(int)((bits>>23)&255u)+(int)((bits&0x7fffffu)!=0);
        exponents[tid]=(uint8_t)max(1,min(254,exponent));
    }
    __syncthreads();
    for (int index=tid;index<nrows*kBlock;index+=256) {
        const int row=index/kBlock;
        const int column=index%kBlock;
        const size_t offset=((size_t)group*rows+r0+row)*cols+c0+column;
        const float scale=__uint_as_float((uint32_t)exponents[row]<<23);
        const float value=__fdiv_rn(__bfloat162float(input[offset]),scale);
        output[offset]=(uint8_t)__nv_cvt_float_to_fp8(value,__NV_SATFINITE,__NV_E4M3);
    }
    if (tid==0) {
        const int tile=blockIdx.y;
        for (int row=0;row<nrows;++row) {
            const size_t offset=((size_t)group*packed_sf_k+(tile>>2))*tma_m+r0+row;
            atomicOr(&scales[offset],(uint32_t)exponents[row]<<((tile&3)*8));
        }
    }
}
}

namespace {
// R2 E: for exponent e <= 253, x / 2^(e-127) equals x * 2^(127-e) (a normal
// float) bit for bit, including flushed denormals: both round the same exact
// value. e = 254 (only an infinite amax) would need the subnormal 2^-127,
// which FTZ flushes to zero (inf * 0 = NaN), so that group divides.
__device__ __forceinline__ uint32_t encode4(const float* values, int exponent) {
    float scaled[4];
    if (exponent == 254) {
        const float scale = __uint_as_float((uint32_t)exponent << 23);
        for (int i = 0; i < 4; ++i) scaled[i] = __fdiv_rn(values[i], scale);
    } else {
        const float inverse = __uint_as_float((uint32_t)(254 - exponent) << 23);
        for (int i = 0; i < 4; ++i) scaled[i] = __fmul_rn(values[i], inverse);
    }
    const __nv_fp8x2_storage_t low = __nv_cvt_float2_to_fp8x2(
        make_float2(scaled[0], scaled[1]), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t high = __nv_cvt_float2_to_fp8x2(
        make_float2(scaled[2], scaled[3]), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)low | ((uint32_t)high << 16);
}

// R2 E: decode buckets (rows <= 32). One CTA quantizes one row's four
// 128-column groups (one packed UE8M0 word), a warp per group with 8-byte
// loads. Bit-identical to pro_fp8_quant_kernel, whose amax ignores NaN and
// whose scale words are written whole here instead of memset + atomicOr.
// Rows in [rows, tma_m) write zero words, as the memset did.
__global__ void pro_fp8_quant_decode_kernel(
    const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ output,
    uint32_t* __restrict__ scales, uint32_t* __restrict__ invalid,
    int rows, int cols, int tma_m) {
    const int word = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= rows) {
        if (threadIdx.x == 0) scales[(size_t)word * tma_m + row] = 0u;
        return;
    }
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t offset = (size_t)row * cols + (size_t)(word * 4 + warp) * kBlock + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(input + offset);
    const uint32_t halves[2] = {raw.x, raw.y};
    float values[4];
    bool nonfinite = false;
    float amax = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const uint16_t bits = (uint16_t)(halves[i / 2] >> ((i % 2) * 16));
        values[i] = __uint_as_float((uint32_t)bits << 16);
        nonfinite |= (__float_as_uint(values[i]) & 0x7f800000u) == 0x7f800000u;
        amax = fmaxf(amax, fabsf(values[i]));
    }
    if (__any_sync(0xffffffffu, nonfinite) && lane == 0) atomicOr(invalid, 1u);
    for (int step = 16; step > 0; step /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
    const float maximum = fmaxf(amax, 1e-4f);
    const float target = __fmul_rn(maximum, 1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(target);
    const int exponent = max(1, min(254, (int)((bits >> 23) & 255u) + (int)((bits & 0x7fffffu) != 0)));
    *reinterpret_cast<uint32_t*>(output + offset) = encode4(values, exponent);
    __shared__ uint32_t exponents[4];
    if (lane == 0) exponents[warp] = (uint32_t)exponent;
    __syncthreads();
    if (threadIdx.x == 0) {
        scales[(size_t)word * tma_m + row] =
            exponents[0] | (exponents[1] << 8) | (exponents[2] << 16) | (exponents[3] << 24);
    }
}

// R2 E: prefill rows. As pro_fp8_quant_decode_kernel, with each warp covering
// kRowsPerCta rows of its 128-column group so every lane keeps that many
// 8-byte loads in flight. Rows in [rows, tma_m) write zero scale words.
constexpr int kRowsPerCta = 8;

__global__ void pro_fp8_quant_rows_kernel(
    const __nv_bfloat16* __restrict__ input, uint8_t* __restrict__ output,
    uint32_t* __restrict__ scales, uint32_t* __restrict__ invalid,
    int rows, int cols, int tma_m) {
    const int word = blockIdx.x;
    const int first = blockIdx.y * kRowsPerCta;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t column = (size_t)(word * 4 + warp) * kBlock + lane * 4;
    uint2 raw[kRowsPerCta];
#pragma unroll
    for (int r = 0; r < kRowsPerCta; ++r) {
        if (first + r < rows)
            raw[r] = *reinterpret_cast<const uint2*>(input + (size_t)(first + r) * cols + column);
    }
    __shared__ uint32_t exponents[kRowsPerCta][4];
    bool nonfinite = false;
#pragma unroll
    for (int r = 0; r < kRowsPerCta; ++r) {
        if (first + r >= rows) break;
        const uint32_t halves[2] = {raw[r].x, raw[r].y};
        float values[4];
        float amax = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uint16_t bits = (uint16_t)(halves[i / 2] >> ((i % 2) * 16));
            values[i] = __uint_as_float((uint32_t)bits << 16);
            nonfinite |= (__float_as_uint(values[i]) & 0x7f800000u) == 0x7f800000u;
            amax = fmaxf(amax, fabsf(values[i]));
        }
        for (int step = 16; step > 0; step /= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
        const float target = __fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(target);
        const int exponent = max(1, min(254, (int)((bits >> 23) & 255u) + (int)((bits & 0x7fffffu) != 0)));
        *reinterpret_cast<uint32_t*>(output + (size_t)(first + r) * cols + column) =
            encode4(values, exponent);
        if (lane == 0) exponents[r][warp] = (uint32_t)exponent;
    }
    if (__any_sync(0xffffffffu, nonfinite) && lane == 0) atomicOr(invalid, 1u);
    __syncthreads();
    if (threadIdx.x < kRowsPerCta) {
        const int row = first + threadIdx.x;
        if (row < tma_m) {
            const uint32_t* e = exponents[threadIdx.x];
            scales[(size_t)word * tma_m + row] =
                row < rows ? e[0] | (e[1] << 8) | (e[2] << 16) | (e[3] << 24) : 0u;
        }
    }
}

__forceinline__ int enqueue_rows(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t rows, uint32_t cols, cudaStream_t stream) {
    const uint32_t tma_m = (rows + 3) / 4 * 4;
    cudaError_t status = cudaMemsetAsync(invalid, 0, 4, stream);
    if (status != cudaSuccess) return (int)status;
    pro_fp8_quant_rows_kernel<<<dim3(cols / 512, (tma_m + kRowsPerCta - 1) / kRowsPerCta), 128, 0, stream>>>(
        (const __nv_bfloat16*)input, (uint8_t*)output, (uint32_t*)scales, (uint32_t*)invalid,
        (int)rows, (int)cols, (int)tma_m);
    return (int)cudaGetLastError();
}

__forceinline__ int enqueue_quant(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t groups, uint32_t rows, uint32_t cols, cudaStream_t stream) {
const uint32_t tma_m=(rows+3)/4*4;
    const uint32_t packed_sf_k=(cols/128+3)/4;
    cudaError_t status=cudaMemsetAsync(scales,0,(size_t)groups*tma_m*packed_sf_k*4,stream);
    if (status!=cudaSuccess) return (int)status;
    status=cudaMemsetAsync(invalid,0,4,stream);
    if (status!=cudaSuccess) return (int)status;
    pro_fp8_quant_kernel<<<dim3((rows+127)/128,cols/128,groups),256,0,stream>>>(
        (const __nv_bfloat16*)input,(uint8_t*)output,(uint32_t*)scales,(uint32_t*)invalid,
        (int)rows,(int)cols,(int)tma_m,(int)packed_sf_k);
    return (int)cudaGetLastError();
}
}

extern "C" int ig_pro_fp8_quant_bf16(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t groups, uint32_t rows, uint32_t cols) {
    if (!output||!scales||!input||!invalid||groups==0||groups>48||rows==0||(rows>128&&(groups!=1||(rows!=256&&rows!=512&&rows!=1024)))
        ||cols==0||cols>16384||cols%128!=0) return (int)cudaErrorInvalidValue;
    return enqueue_quant(output, scales, input, invalid, groups, rows, cols, cudaStreamPerThread);
}

extern "C" int ig_pro_fp8_quant_m8192(
    void* output, void* scales, const void* input, void* invalid, uint32_t cols) {
    if (!output || !scales || !input || !invalid ||
        (cols != 1536 && cols != 7168 && cols != 16384))
        return (int)cudaErrorInvalidValue;
    // R2 E: the rows kernel, byte-identical to the general producer.
    return enqueue_rows(output, scales, input, invalid, 8192, cols, cudaStreamPerThread);
}

extern "C" int ig_pro_fp8_quant_decode_on_stream(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t rows, uint32_t cols, cudaStream_t stream) {
    switch (rows) {
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: break;
        default: return (int)cudaErrorInvalidValue;
    }
    if (!output || !scales || !input || !invalid || !stream ||
        (cols != 1536 && cols != 7168 && cols != 16384))
        return (int)cudaErrorInvalidValue;
    const uint32_t tma_m = (rows + 3) / 4 * 4;
    cudaError_t status = cudaMemsetAsync(invalid, 0, 4, stream);
    if (status != cudaSuccess) return (int)status;
    pro_fp8_quant_decode_kernel<<<dim3(cols / 512, tma_m), 128, 0, stream>>>(
        (const __nv_bfloat16*)input, (uint8_t*)output, (uint32_t*)scales, (uint32_t*)invalid,
        (int)rows, (int)cols, (int)tma_m);
    return (int)cudaGetLastError();
}

// R2 E: the single-pass kernel for any row count (prefill rows included).
extern "C" int ig_pro_fp8_quant_rows_on_stream(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (!output || !scales || !input || !invalid || rows == 0 || rows > 65532 ||
        (cols != 1536 && cols != 7168 && cols != 16384))
        return (int)cudaErrorInvalidValue;
    return enqueue_rows(output, scales, input, invalid, rows, cols, stream);
}

// Parity reference for the rows kernel: the general producer on `stream`.
extern "C" int ig_pro_fp8_quant_general_on_stream(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (!output || !scales || !input || !invalid || !stream || rows == 0 || rows > 8192 ||
        (cols != 1536 && cols != 7168 && cols != 16384))
        return (int)cudaErrorInvalidValue;
    return enqueue_quant(output, scales, input, invalid, 1, rows, cols, stream);
}

// Parity reference for the decode kernel: the general producer on `stream`.
extern "C" int ig_pro_fp8_quant_decode_reference_on_stream(
    void* output, void* scales, const void* input, void* invalid,
    uint32_t rows, uint32_t cols, cudaStream_t stream) {
    if (!output || !scales || !input || !invalid || !stream || rows == 0 || rows > 32 ||
        (cols != 1536 && cols != 7168 && cols != 16384))
        return (int)cudaErrorInvalidValue;
    return enqueue_quant(output, scales, input, invalid, 1, rows, cols, stream);
}

extern "C" int ig_pro_fp8_quant_wo_b_b32_on_stream(
    void* output, void* scales, const void* input, void* invalid, cudaStream_t stream) {
    return ig_pro_fp8_quant_decode_on_stream(output, scales, input, invalid, 32, 16384, stream);
}

extern "C" int ig_pro_fp8_quant_attention_b32_on_stream(
    void* output, void* scales, const void* input, void* invalid, uint32_t cols, cudaStream_t stream) {
    if (cols != 7168 && cols != 1536) return (int)cudaErrorInvalidValue;
    return ig_pro_fp8_quant_decode_on_stream(output, scales, input, invalid, 32, cols, stream);
}
