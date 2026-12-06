/* w5v_attn_cuda.cu - device path for d41f_vision_attn_varlen.
 *
 * What this is
 * ------------
 * The vision tower's attention: `flash_attn_varlen_func` over 16 heads x 64 dims bf16,
 * `cu_seqlens` varlen, non-causal, `softmax_scale = 64^-0.5`, `num_splits=1`
 * (`vit.py:107-122`). flash-attn-4 `4.0.0b34` is not vendored
 * and is a large dependency for one fixed shape, so this is a from-source
 * implementation of the same standard operation, not a re-export. There is no
 * upstream dump for this attention in this tree, so the numbers here are verified against
 * `d41f_vision_attn_varlen_ref` (csrc/vision_attn_ops.cpp: fp64, same
 * segmentation, same mask, same scale) with a derived tolerance - reference
 * verified, not dump verified. `parity_tolerance` (src/w5v_attn.rs) derives the bound.
 *
 * Why this shape of kernel, and why it is not tuned
 * -------------------------------------------------
 * The requirement is correctness at this size, not throughput: sequences are a
 * few thousand patches, the entry is called 32 times per image (once per ViT
 * block), and the tower is not the throughput bottleneck. So the kernel is the
 * simplest thing that is exactly describable:
 *
 *   - one block per (sequence, head, tile of D41F_VISION_ATTN_QUERIES_PER_BLOCK
 *     query rows); a block never spans two sequences, so `cu_seqlens`
 *     segmentation cannot leak between sequences;
 *   - one thread per query row, holding the whole 64-wide accumulator in
 *     registers and the 64-wide q row in shared memory;
 *   - k and v rows are read from global memory by every thread in the block and
 *     landed in L1 (64 threads x 128 bytes, the same 128 bytes per row), so no
 *     barriers beyond the single one after the q load;
 *   - two passes over the key range: pass 1 finds the row max, pass 2 builds the
 *     denominator and the weighted sum. A single-pass online softmax (the way
 *     flash-attn does it) would add the rescaling roundings to the error budget
 *     for no benefit at this size, and it would make the fp64 reference harder
 *     to state. Two passes, dense softmax, one division at the end.
 *
 * The accumulation order is therefore fixed and written down: scores sum d = 0
 * .. 63 with one fused rounding per term, the weighted sum accumulates j = 0 ..
 * len-1 in ascending order, and the only bf16 rounding is the output store. That
 * is what makes the parity bound (`parity_tolerance`) a derived number rather than
 * a guess.
 *
 * Precision: bf16 in, fp32 accumulate (scores, softmax, weighted sum), bf16 out
 * (RNE). The reference is fp64, so bit equality is not claimed and not needed;
 * the doc's bound is the acceptance criterion.
 *
 * Host/device split: this launcher never dereferences cu_seqlens. The grid is
 * sized from `total` alone (blockIdx.z tiles the packed rows) and blocks whose
 * tile lies past a sequence's end return immediately, so a launch cannot read
 * device memory from the host (the rule quoted in
 * csrc/cuda/w4c_fused2_cuda.cu:64-67). The kernel itself reads cu_seqlens on the
 * device, where reading it is ordinary work, and clamps defensively so a
 * malformed packing cannot fault outside the tensors - a malformed packing is
 * still a caller error, and the oracle rejects it before computing anything.
 *
 * Build: DS41F_WITH_CUDA_OPS=1 compiles every csrc/cuda/*.cu with nvcc and
 * `-gencode arch=compute_100a,code=sm_100a` (build.rs). This file includes no
 * TileLang export, so it needs no manifest and no CUTLASS include.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_vision_attn.h"
#include "d41f_internal.h"

namespace {

constexpr int kHeadDim = D41F_VISION_ATTN_HEAD_DIM;
constexpr int kHeads = D41F_VISION_ATTN_NUM_HEADS;
constexpr int kQueriesPerBlock = D41F_VISION_ATTN_QUERIES_PER_BLOCK;
/* 65535 is the blockIdx.z limit; a packing above this many rows cannot be tiled
 * with one block per 64 rows. */
constexpr int64_t kMaxTiledRows = static_cast<int64_t>(65535) * kQueriesPerBlock;

/* --- error channel, same shape as the other launchers ------------------- */

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int32_t launch_error(const char *variant) {
    const cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) {
        return D41F_OK;
    }
    return failf(D41F_ERR_BACKEND, "vision_attn_varlen: %s launch failed: %s", variant,
                 cudaGetErrorString(error));
}

/* --- conversions --------------------------------------------------------
 * The same bit-level helpers the other kernels use, so a byte in equals the
 * same float everywhere in the tree, and the output rounding is the same RNE
 * rule as the host reference's bf16_from_f64 (different input precision, same
 * rounding). */

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

/* --- one query row's scores over one key row ----------------------------
 * Ascending d, one fused rounding per term, fixed so the reduction order in the
 * parity bound is a written fact. */
__device__ __forceinline__ float score_row(const float *q_row, const uint16_t *k_row) {
    float dot = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        dot = __fmaf_rn(q_row[d], bf16_to_f32(__ldg(k_row + d)), dot);
    }
    return dot;
}

/* --- kernel -------------------------------------------------------------
 * grid = (batch, kHeads, ceil(total / kQueriesPerBlock)); block = one tile of
 * query rows for one (sequence, head). Rows past the sequence's end return after
 * the single barrier. */
__global__ __launch_bounds__(kQueriesPerBlock) void vision_attn_varlen_kernel(
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ k,
    const uint16_t *__restrict__ v, const int32_t *__restrict__ cu, uint16_t *__restrict__ out,
    int64_t total, int64_t q_row_stride, int64_t k_row_stride, int64_t v_row_stride,
    int64_t out_row_stride, float scale, int causal) {
    const int seq = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int begin = cu[seq];
    const int end = cu[seq + 1];
    // Defensive clamp: a malformed packing must not read outside the tensors.
    if (begin < 0 || static_cast<int64_t>(end) > total || begin >= end) {
        return;
    }
    const int len = end - begin;
    const int64_t tile = static_cast<int64_t>(blockIdx.z) * kQueriesPerBlock;
    if (tile >= len) {
        return;
    }

    __shared__ float q_tile[kQueriesPerBlock][kHeadDim];

    const int lane = static_cast<int>(threadIdx.x);
    const int query = static_cast<int>(tile) + lane;
    const int64_t head_offset = static_cast<int64_t>(begin) * q_row_stride + head * kHeadDim;
    if (query < len) {
        const uint16_t *src = q + head_offset + static_cast<int64_t>(query) * q_row_stride;
        for (int d = 0; d < kHeadDim; ++d) {
            q_tile[lane][d] = bf16_to_f32(src[d]);
        }
    }
    __syncthreads();
    if (query >= len) {
        return;
    }

    // Non-causal is the tower's mask (`causal=False`); causal = 1 exists only so
    // the test can show that turning the mask on moves this row.
    const int hi = causal ? (query + 1) : len;
    const float *q_row = q_tile[lane];

    float peak = -INFINITY;
    for (int j = 0; j < hi; ++j) {
        const uint16_t *k_row =
            k + static_cast<int64_t>(begin + j) * k_row_stride + head * kHeadDim;
        const float dot = score_row(q_row, k_row);
        peak = fmaxf(peak, dot);
    }

    float acc[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) {
        acc[d] = 0.0f;
    }
    float denominator = 0.0f;
    for (int j = 0; j < hi; ++j) {
        const uint16_t *k_row =
            k + static_cast<int64_t>(begin + j) * k_row_stride + head * kHeadDim;
        const float dot = score_row(q_row, k_row);
        const float weight = expf(scale * (dot - peak));
        denominator += weight;
        const uint16_t *v_row =
            v + static_cast<int64_t>(begin + j) * v_row_stride + head * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
            acc[d] = __fmaf_rn(weight, bf16_to_f32(__ldg(v_row + d)), acc[d]);
        }
    }

    uint16_t *dst = out + static_cast<int64_t>(begin) * out_row_stride + head * kHeadDim +
                    static_cast<int64_t>(query) * out_row_stride;
    for (int d = 0; d < kHeadDim; ++d) {
        dst[d] = f32_to_bf16(acc[d] / denominator);
    }
}

}  // namespace

int32_t d41f_vision_attn_varlen(const d41f_vision_attn_varlen_args *args, void *stream) {
    d41f_vision_attn_plan plan{};
    int32_t rc = d41f_int_vision_attn_validate(args, 0, &plan);
    if (rc != D41F_OK) {
        return rc;
    }
    // No d41f_int_vision_attn_check_packing here: that reads cu_seqlens, which is
    // device memory in this build. The descriptor gate already bounds `total`, and
    // the kernel clamps.
    if (plan.total > kMaxTiledRows) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "vision_attn_varlen: %lld packed rows exceed the %lld this tiling covers",
                     static_cast<long long>(plan.total), static_cast<long long>(kMaxTiledRows));
    }
    const uint16_t *q = static_cast<const uint16_t *>(args->q->data);
    const uint16_t *k = static_cast<const uint16_t *>(args->k->data);
    const uint16_t *v = static_cast<const uint16_t *>(args->v->data);
    const int32_t *cu = static_cast<const int32_t *>(args->cu_seqlens->data);
    uint16_t *out = static_cast<uint16_t *>(args->out->data);

    const dim3 grid(static_cast<unsigned>(plan.batch), static_cast<unsigned>(kHeads),
                    static_cast<unsigned>((plan.total + kQueriesPerBlock - 1) / kQueriesPerBlock));
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    vision_attn_varlen_kernel<<<grid, kQueriesPerBlock, 0, cuda_stream>>>(
        q, k, v, cu, out, plan.total, plan.q_row_stride, plan.k_row_stride, plan.v_row_stride,
        plan.out_row_stride, plan.softmax_scale, plan.causal);
    return launch_error("vision_attn_varlen");
}

int32_t d41f_vision_attn_varlen_device_active(void) { return 1; }
