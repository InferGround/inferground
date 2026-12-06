/* top2_cuda.cu - the device body of d41f_top2_row.
 *
 * Contract and semantics: csrc/d41f_abi_top2.h. This file is the ONLY definition
 * of `d41f_top2_row` and `d41f_top2_row_dispatch_kind` in a build that compiles
 * it; build.rs passes `-DD41F_TOP2_DEVICE=1` to the C++ translation units when it
 * does, and csrc/top2_ops.cpp then defines neither.
 *
 * What it replaces
 * ----------------
 * The decode step read the lm_head row back every step (258560 B: bf16
 * [1, 129280]) and widened and scanned it on the host. This launcher is one block
 * over that row: two passes over the same bytes, one reduction each, and five
 * scalar words written on the device. The host reads 20 bytes.
 *
 * The arithmetic is the host oracle's, not an approximation of it:
 *   * the widening is `bits << 16` (bf16 is the top half of an f32), so every
 *     comparison sees exactly the value the host sees;
 *   * pass 1 is a strictly-greater ascending scan initialised at
 *     (index 0, -inf). Each thread scans a strided subsequence under the same
 *     rule, and the block reduce keeps the larger value, preferring the lower
 *     index on an exact tie - which is what an ascending strict-`>` scan over the
 *     whole row produces. A row where nothing beats -inf keeps (index 0, -inf),
 *     the host's answer for an all-NaN or all--inf row;
 *   * pass 2 repeats the scan with top1's index skipped and maps "nothing beats
 *     -inf" to D41F_TOP2_ABSENT / -inf, matching `Top2 { top2: None }`.
 *
 * Why one block: the row is a single vector and the outputs are scalars. The
 * reduction is over 256 lanes and eight shared-memory steps; the cost is the two
 * passes over 258 KB of L2/DRAM, not the reduction.
 */

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_top2.h"
#include "d41f_internal.h"

namespace {

constexpr int kThreads = 256;
/* Larger than any real index, so a lane that saw no candidate loses every
 * comparison and the survivor can be recognised as "no candidate". */
constexpr int kNoIndex = 0x7fffffff;

/* The host body's comparison, as a combine rule: a larger value wins, and an
 * exact tie goes to the lower index (the ascending scan's lowest-id rule). */
__device__ __forceinline__ bool takes(float value, int index, float best, int best_index) {
    return value > best || (value == best && index < best_index);
}

/* `!isfinite` without the libm call: bf16 keeps the f32 exponent field, so the
 * widened value is non-finite exactly when all eight exponent bits are set. */
__device__ __forceinline__ bool nonfinite(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x7f800000u) == 0x7f800000u;
}

__device__ __forceinline__ float widen(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

/* In-place (value, index) max over the block, in shared memory. All threads call
 * it, so every `__syncthreads()` in it is uniform. */
__device__ void block_max(float *s_value, int *s_index) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (takes(s_value[tid + stride], s_index[tid + stride], s_value[tid], s_index[tid])) {
                s_value[tid] = s_value[tid + stride];
                s_index[tid] = s_index[tid + stride];
            }
        }
        __syncthreads();
    }
}

// Input-format adaptation only; the existing two-pass reduction is unchanged.
__device__ __forceinline__ float widen(float value) { return value; }

template <typename T>
__global__ void top2_row_kernel(const T *row, int64_t n, int32_t *top1_index,
                                int32_t *top2_index, float *top1_value, float *top2_value,
                                int32_t *nonfinite_out) {
    __shared__ float s_value[kThreads];
    __shared__ int s_index[kThreads];
    using CountReduction = cub::BlockReduce<int, kThreads>;
    __shared__ typename CountReduction::TempStorage count_storage;
    const int tid = static_cast<int>(threadIdx.x);

    // Pass 1: the row's maximum under the host's strictly-greater scan. A lane
    // that never sees a value greater than -inf keeps the sentinel index, so it
    // can not win the reduce against a real candidate.
    float best = -INFINITY;
    int best_index = kNoIndex;
    int nf = 0;
    for (int64_t i = tid; i < n; i += blockDim.x) {
        const float value = widen(row[i]);
        if (nonfinite(value)) {
            ++nf;
        }
        if (value > best) {
            best = value;
            best_index = static_cast<int>(i);
        }
    }
    s_value[tid] = best;
    s_index[tid] = best_index;
    __syncthreads();
    block_max(s_value, s_index);
    // The whole row is NaN or -inf: the host's scan keeps its initial candidate.
    if (tid == 0 && s_index[0] == kNoIndex) {
        s_index[0] = 0;
    }
    __syncthreads();
    const int winner = s_index[0];
    const float winner_value = s_value[0];
    // Every lane has the winner before pass 2 reuses the shared arrays.
    __syncthreads();

    // Pass 2: the same comparison with the winner skipped. The sentinel survives
    // when no value beats -inf, which is the host's `top2: None`.
    float second = -INFINITY;
    int second_index = kNoIndex;
    for (int64_t i = tid; i < n; i += blockDim.x) {
        if (i == winner) {
            continue;
        }
        const float value = widen(row[i]);
        if (value > second) {
            second = value;
            second_index = static_cast<int>(i);
        }
    }
    s_value[tid] = second;
    s_index[tid] = second_index;
    __syncthreads();
    block_max(s_value, s_index);
    const int total_nonfinite = CountReduction(count_storage).Sum(nf);
    if (tid == 0) {
        *top1_index = winner;
        *top1_value = winner_value;
        *top2_index = s_index[0] == kNoIndex ? D41F_TOP2_ABSENT : s_index[0];
        *top2_value = s_value[0];
        *nonfinite_out = total_nonfinite;
    }
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "top2 row: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_top2_row_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_top2_row(const d41f_tensor *logits, d41f_tensor *top1_index,
                                 d41f_tensor *top2_index, d41f_tensor *top1_value,
                                 d41f_tensor *top2_value, d41f_tensor *nonfinite, void *stream) {
    int64_t n = 0;
    // The shared gate runs first, so every descriptor rejection is named the same
    // way on both bodies and nothing is written before it passes.
    const int32_t status = d41f_int_top2_row_validate(logits, top1_index, top2_index, top1_value,
                                                     top2_value, nonfinite, &n);
    if (status != D41F_OK) {
        return status;
    }
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    if (logits->dtype == D41F_DTYPE_F32) {
        top2_row_kernel<float><<<1, kThreads, 0, stream_handle>>>(
            static_cast<const float *>(logits->data), n, static_cast<int32_t *>(top1_index->data),
            static_cast<int32_t *>(top2_index->data), static_cast<float *>(top1_value->data),
            static_cast<float *>(top2_value->data), static_cast<int32_t *>(nonfinite->data));
    } else {
        top2_row_kernel<uint16_t><<<1, kThreads, 0, stream_handle>>>(
            static_cast<const uint16_t *>(logits->data), n, static_cast<int32_t *>(top1_index->data),
            static_cast<int32_t *>(top2_index->data), static_cast<float *>(top1_value->data),
            static_cast<float *>(top2_value->data), static_cast<int32_t *>(nonfinite->data));
    }
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
