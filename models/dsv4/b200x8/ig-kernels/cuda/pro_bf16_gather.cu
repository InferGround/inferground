/*
 * Adapted from llama.cpp ggml/src/ggml-cuda/getrows.cu, k_get_rows_float
 * at fd27b2034905f8dadd8bd6d2cc44595f4929d391.
 * Changes: contiguous 2-D BF16/F32 specialization, no GGML/PDL dependency,
 * explicit invalid-ID flag, per-thread stream and CUDA status propagation.
 *
 * MIT License
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include <cuda_runtime.h>
#include <cstdint>

template <typename Destination>
static __global__ void pro_get_rows_bf16(
        const uint16_t* __restrict__ weight,
        const int32_t* __restrict__ tokens,
        Destination* __restrict__ output,
        uint32_t* invalid,
        uint32_t hidden,
        uint32_t vocab) {
    const uint32_t row = blockIdx.x;
    const int32_t token = tokens[row];
    if (token < 0 || static_cast<uint32_t>(token) >= vocab) {
        if (threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const uint16_t* source = weight + static_cast<uint64_t>(token) * hidden;
    Destination* destination = output + static_cast<uint64_t>(row) * hidden;
    for (uint32_t column = blockIdx.y * blockDim.x + threadIdx.x;
         column < hidden; column += gridDim.y * blockDim.x) {
        // Exact BF16 widening; integer transport also preserves signed zero,
        // subnormal and NaN payload bits without an arithmetic instruction.
        if constexpr (sizeof(Destination) == sizeof(uint16_t)) {
            destination[column] = source[column];
        } else {
            destination[column] = __uint_as_float(static_cast<uint32_t>(source[column]) << 16);
        }
    }
}

extern "C" int ig_pro_get_rows_bf16(
        void* output, const void* weight, const void* tokens, void* invalid,
        uint32_t hidden, uint32_t vocab, uint32_t count) {
    if (count == 0) return static_cast<int>(cudaSuccess);
    if (!output || !weight || !tokens || !invalid || hidden == 0 || vocab == 0
            || hidden > 65535u * 256u || count > 2147483647u) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaError_t status = cudaMemsetAsync(invalid, 0, sizeof(uint32_t), cudaStreamPerThread);
    if (status != cudaSuccess) return static_cast<int>(status);
    const dim3 grid(count, (hidden + 255u) / 256u, 1);
    pro_get_rows_bf16<float><<<grid, 256, 0, cudaStreamPerThread>>>(
        static_cast<const uint16_t*>(weight), static_cast<const int32_t*>(tokens),
        static_cast<float*>(output), static_cast<uint32_t*>(invalid), hidden, vocab);
    return static_cast<int>(cudaGetLastError());
}


// SGLang's hc_broadcast at 297e54fd105e974cdf401e5b4d20253a22c16f90,
// python/sglang/kernels/ops/layernorm/mhc.py:1869. CUDA specialization
// for contiguous Pro BF16 hidden7168 with exactly four residual channels.
static __global__ void pro_hc4_broadcast(
        uint16_t* __restrict__ output, const uint16_t* __restrict__ input) {
    constexpr uint32_t hidden = 7168;
    const uint32_t row = blockIdx.x;
    const uint32_t column = blockIdx.y * blockDim.x + threadIdx.x;
    const uint16_t value = input[row * hidden + column];
    uint16_t* row_out = output + row * (4 * hidden) + column;
    #pragma unroll
    for (uint32_t lane = 0; lane < 4; ++lane) {
        row_out[lane * hidden] = value;
    }
}

static int hc4_broadcast(void* output, const void* input, uint32_t rows, cudaStream_t stream) {
    constexpr uint32_t hidden = 7168;
    constexpr uint32_t threads = 256;
    static_assert(hidden % threads == 0);
    if (!output || !input || rows == 0 || rows > 8192) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    pro_hc4_broadcast<<<dim3(rows, hidden / threads), threads, 0, stream>>>(
        static_cast<uint16_t*>(output), static_cast<const uint16_t*>(input));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_hc4_broadcast(void* output, const void* input, uint32_t rows) {
    return hc4_broadcast(output, input, rows, cudaStreamPerThread);
}

extern "C" int ig_pro_decode_embedding_hc4(
        void* output, void* bf16, const void* weight, const void* tokens,
        void* invalid, uint32_t rows, void* raw_stream) {
    switch (rows) {
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr uint32_t hidden = 7168, vocab = 129280, threads = 256;
    static_assert(hidden % threads == 0);
    if (!output || !bf16 || !weight || !tokens || !invalid || !raw_stream) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto stream = static_cast<cudaStream_t>(raw_stream);
    cudaError_t status = cudaMemsetAsync(invalid, 0, sizeof(uint32_t), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    pro_get_rows_bf16<uint16_t><<<dim3(rows, hidden / threads), threads, 0, stream>>>(
        static_cast<const uint16_t*>(weight), static_cast<const int32_t*>(tokens),
        static_cast<uint16_t*>(bf16), static_cast<uint32_t*>(invalid), hidden, vocab);
    status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    return hc4_broadcast(output, bf16, rows, stream);
}

extern "C" int ig_pro_b32_embedding_hc4(
        void* output, void* bf16, const void* weight, const void* tokens,
        void* invalid, void* stream) {
    return ig_pro_decode_embedding_hc4(output, bf16, weight, tokens, invalid, 32, stream);
}
