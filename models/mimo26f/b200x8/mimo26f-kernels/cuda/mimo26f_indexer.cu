/* GLM-5.3 DSA indexer device primitives.
 *
 * Three pieces, each mirroring a host function that is already oracle-checked:
 *
 *   1. `mimo26f_causal_mask`          -- key_pos <= query_pos + offset, as 0/1;
 *   2. `mimo26f_indexer_prepare`      -- q = q_resid @ wq_b^T ([S*32,128]) and
 *                                      k = LayerNorm(hidden @ wk^T) ([T,128]), into
 *                                      scratch. Two-stage on purpose: the obvious
 *                                      per-(s,t) formulation recomputes the k projection
 *                                      and LayerNorm for every pair and is
 *                                      O(S*T*128*hidden_dim) with hidden_dim = 6144;
 *   3. `mimo26f_indexer_scores`       -- per (s,t): sum_h w_h * relu((q_h . k)/sqrt(128))
 *                                      with w = weights_proj(x)/sqrt(32).
 *
 * RoPE is NOT re-implemented here: the indexer rotates the first 64 dims of each
 * 128-wide row, which is exactly `mimo26f_rope_interleaved` with rope_offset = 0 (already
 * validated on hardware), so the caller applies that kernel to the q and k scratch.
 *
 * The top-k selection kernel lives in mimo26f_topk.cu and transcribes the host
 * `topk_indices_threshold_host` prototype.
 *
 * Every multiply/add uses the non-contracting intrinsics: FMA contraction cost a
 * hardware cycle in the RoPE kernel (1 ulp), and the selection threshold is sensitive to score
 * ordering.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int kIndexHeadDim = 128;
constexpr int kIndexNHeads = 32;
constexpr float kKNormEps = 1.0e-6f;
}  // namespace

__global__ void mimo26f_causal_mask_kernel(uint8_t* __restrict__ mask, uint32_t seq_len,
                                         uint32_t key_len, uint32_t query_offset) {
    const size_t n = (size_t)seq_len * key_len;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t q = (uint32_t)(i / key_len);
        const uint32_t k = (uint32_t)(i % key_len);
        mask[i] = ((uint64_t)k <= (uint64_t)q + query_offset) ? 1u : 0u;
    }
}

extern "C" int mimo26f_causal_mask(cudaStream_t stream, uint8_t* mask, uint32_t seq_len,
                                 uint32_t key_len, uint32_t query_offset) {
    if (mask == nullptr || seq_len == 0u || key_len == 0u) {
        return 0;
    }
    const size_t n = (size_t)seq_len * key_len;
    const int threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_causal_mask_kernel<<<(unsigned)blocks, threads, 0, stream>>>(mask, seq_len, key_len,
                                                                      query_offset);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

/* q scratch: [seq_len * 32, 128]; k scratch: [key_len, 128]. */
__global__ void mimo26f_indexer_prepare_kernel(const float* __restrict__ hidden,
                                             const float* __restrict__ q_resid,
                                             const float* __restrict__ wq_b,
                                             const float* __restrict__ wk,
                                             const float* __restrict__ k_norm_w,
                                             const float* __restrict__ k_norm_b,
                                             float* __restrict__ q_scratch,
                                             float* __restrict__ k_scratch, uint32_t seq_len,
                                             uint32_t key_len, uint32_t hidden_dim,
                                             uint32_t q_lora) {
    /* one thread per (row, dim) of both projections; the row space is
     * seq_len*32 for q and key_len for k, so index them in one grid */
    const uint32_t q_rows = seq_len * (uint32_t)kIndexNHeads;
    for (uint32_t row = blockIdx.y; row < q_rows; row += gridDim.y) {
        const uint32_t s = row / (uint32_t)kIndexNHeads;
        const uint32_t h = row % (uint32_t)kIndexNHeads;
        for (int d = threadIdx.x; d < kIndexHeadDim; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < q_lora; ++c) {
                acc = __fadd_rn(acc, __fmul_rn(q_resid[(size_t)s * q_lora + c],
                                               wq_b[(size_t)(h * kIndexHeadDim + d) * q_lora + c]));
            }
            q_scratch[(size_t)row * kIndexHeadDim + d] = acc;
        }
    }
    for (uint32_t t = blockIdx.x; t < key_len; t += gridDim.x) {
        /* projection, then LayerNorm over the 128 dims (mean/var in f32 like the host) */
        __shared__ float row[kIndexHeadDim];
        for (int d = threadIdx.x; d < kIndexHeadDim; d += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < hidden_dim; ++c) {
                acc = __fadd_rn(acc, __fmul_rn(hidden[(size_t)t * hidden_dim + c],
                                               wk[(size_t)d * hidden_dim + c]));
            }
            row[d] = acc;
        }
        __syncthreads();
        __shared__ float red[kIndexHeadDim];
        const int tid = threadIdx.x;
        red[tid] = 0.0f;
        const int stride = blockDim.x;
        for (int d = tid; d < kIndexHeadDim; d += stride) {
            red[tid] = __fadd_rn(red[tid], row[d]);
        }
        __syncthreads();
        for (int off = stride / 2; off > 0; off >>= 1) {
            if (tid < off) {
                red[tid] = __fadd_rn(red[tid], red[tid + off]);
            }
            __syncthreads();
        }
        __shared__ float mean;
        if (tid == 0) {
            mean = red[0] / (float)kIndexHeadDim;
        }
        __syncthreads();
        red[tid] = 0.0f;
        for (int d = tid; d < kIndexHeadDim; d += stride) {
            const float diff = row[d] - mean;
            red[tid] = __fadd_rn(red[tid], __fmul_rn(diff, diff));
        }
        __syncthreads();
        for (int off = stride / 2; off > 0; off >>= 1) {
            if (tid < off) {
                red[tid] = __fadd_rn(red[tid], red[tid + off]);
            }
            __syncthreads();
        }
        __shared__ float inv;
        if (tid == 0) {
            const float var = red[0] / (float)kIndexHeadDim;
            inv = 1.0f / sqrtf(var + kKNormEps);
        }
        __syncthreads();
        for (int d = tid; d < kIndexHeadDim; d += stride) {
            k_scratch[(size_t)t * kIndexHeadDim + d] =
                __fadd_rn(__fmul_rn((row[d] - mean) * inv, k_norm_w[d]), k_norm_b[d]);
        }
        __syncthreads();
    }
}

extern "C" int mimo26f_indexer_prepare(cudaStream_t stream, const float* hidden,
                                     const float* q_resid, const float* wq_b, const float* wk,
                                     const float* k_norm_w, const float* k_norm_b,
                                     float* q_scratch, float* k_scratch, uint32_t seq_len,
                                     uint32_t key_len, uint32_t hidden_dim, uint32_t q_lora) {
    if (hidden == nullptr || q_resid == nullptr || wq_b == nullptr || wk == nullptr ||
        k_norm_w == nullptr || k_norm_b == nullptr || q_scratch == nullptr ||
        k_scratch == nullptr) {
        return 0;
    }
    if (seq_len == 0u || key_len == 0u || hidden_dim == 0u || q_lora == 0u) {
        return 0;
    }
    dim3 grid((unsigned)key_len, 1u, 1u);
    if (grid.x > 65535u) {
        grid.x = 65535u;
    }
    grid.y = seq_len * (uint32_t)kIndexNHeads;
    if (grid.y > 65535u) {
        grid.y = 65535u;
    }
    mimo26f_indexer_prepare_kernel<<<grid, kIndexHeadDim, 0, stream>>>(
        hidden, q_resid, wq_b, wk, k_norm_w, k_norm_b, q_scratch, k_scratch, seq_len, key_len,
        hidden_dim, q_lora);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

/* One block per (query row); 128 threads. */
__global__ void mimo26f_indexer_scores_kernel(const float* __restrict__ hidden,
                                            const float* __restrict__ weights_proj,
                                            const float* __restrict__ q_scratch,
                                            const float* __restrict__ k_scratch,
                                            float* __restrict__ scores, uint32_t seq_len,
                                            uint32_t key_len, uint32_t hidden_dim) {
    const uint32_t s = blockIdx.x;
    if (s >= seq_len) {
        return;
    }
    __shared__ float head_w[kIndexNHeads];
    for (int h = threadIdx.x; h < kIndexNHeads; h += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < hidden_dim; ++c) {
            acc = __fadd_rn(acc, __fmul_rn(hidden[(size_t)s * hidden_dim + c],
                                           weights_proj[(size_t)h * hidden_dim + c]));
        }
        head_w[h] = acc * (1.0f / sqrtf((float)kIndexNHeads));
    }
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)kIndexHeadDim);
    for (uint32_t t = threadIdx.x; t < key_len; t += blockDim.x) {
        float total = 0.0f;
        for (int h = 0; h < kIndexNHeads; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < kIndexHeadDim; ++d) {
                dot = __fadd_rn(
                    dot, __fmul_rn(q_scratch[(size_t)(s * kIndexNHeads + h) * kIndexHeadDim + d],
                                   k_scratch[(size_t)t * kIndexHeadDim + d]));
            }
            const float raw = fmaxf(dot * scale, 0.0f);
            total = __fadd_rn(total, __fmul_rn(head_w[h], raw));
        }
        scores[(size_t)s * key_len + t] = total;
    }
}

extern "C" int mimo26f_indexer_scores(cudaStream_t stream, const float* hidden,
                                    const float* weights_proj, const float* q_scratch,
                                    const float* k_scratch, float* scores, uint32_t seq_len,
                                    uint32_t key_len, uint32_t hidden_dim) {
    if (hidden == nullptr || weights_proj == nullptr || q_scratch == nullptr ||
        k_scratch == nullptr || scores == nullptr || seq_len == 0u || key_len == 0u ||
        hidden_dim == 0u) {
        return 0;
    }
    mimo26f_indexer_scores_kernel<<<seq_len, kIndexHeadDim, 0, stream>>>(
        hidden, weights_proj, q_scratch, k_scratch, scores, seq_len, key_len, hidden_dim);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// The original kernel's Q loop has zero rows. Its K arithmetic is unchanged.
// A single y block computes each K row once instead of repeating it per Q head.
extern "C" int mimo26f_r4_indexer_prepare_k(cudaStream_t stream, const float* hidden,
                                          const float* wk, const float* k_norm_w,
                                          const float* k_norm_b, float* k_scratch,
                                          uint32_t rows, uint32_t hidden_dim) {
    if (stream == nullptr || hidden == nullptr || wk == nullptr || k_norm_w == nullptr ||
        k_norm_b == nullptr || k_scratch == nullptr || (rows != 1u && rows != 3u) ||
        hidden_dim != 6144u) {
        return 0;
    }
    mimo26f_indexer_prepare_kernel<<<dim3(rows, 1u, 1u), kIndexHeadDim, 0, stream>>>(
        hidden, nullptr, nullptr, wk, k_norm_w, k_norm_b, nullptr, k_scratch,
        0u, rows, hidden_dim, 1u);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_r4_indexer_prepare_k_batch(cudaStream_t stream, const float* hidden,
                                          const float* wk, const float* k_norm_w,
                                          const float* k_norm_b, float* k_scratch,
                                          uint32_t rows, uint32_t hidden_dim) {
    if (stream == nullptr || hidden == nullptr || wk == nullptr || k_norm_w == nullptr ||
        k_norm_b == nullptr || k_scratch == nullptr || (rows != 32u && rows != 64u) ||
        hidden_dim != 6144u) {
        return 0;
    }
    mimo26f_indexer_prepare_kernel<<<dim3(rows, 1u, 1u), kIndexHeadDim, 0, stream>>>(
        hidden, nullptr, nullptr, wk, k_norm_w, k_norm_b, nullptr, k_scratch,
        0u, rows, hidden_dim, 1u);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
