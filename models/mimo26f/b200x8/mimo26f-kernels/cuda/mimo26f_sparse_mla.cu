/* GLM-5.3 sparse MLA attention.
 *
 * Softmax over the selected index set only -- no dense fallback: at 1M context
 * the dense path is both far slower and numerically divergent.
 *
 * One block per (query row, head). `allowed` is the fixed-width [seq_len, k] index set
 * from mimo26f_topk and `valid[r]` is how many of row r's entries are real selections;
 * entries past that are masked padding and are never read (the top-k kernel fills them
 * with masked positions, whose score is -inf).
 *
 * Arithmetic mirrors the host twin `sparse_mla_attention_host`: f32 accumulate with the
 * non-contracting intrinsics, expf for the softmax (the host uses f64 -- this path is
 * judged by the drift gate, not bit-exactly).
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 128;
}  // namespace

__global__ void mimo26f_sparse_mla_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const uint32_t* __restrict__ allowed,
                                        const uint32_t* __restrict__ valid,
                                        float* __restrict__ out, uint32_t seq_len,
                                        uint32_t key_len, uint32_t topk, uint32_t n_heads,
                                        uint32_t head_dim, uint32_t v_dim) {
    const uint32_t row = blockIdx.x / n_heads;
    const uint32_t head = blockIdx.x % n_heads;
    if (row >= seq_len) {
        return;
    }
    const uint32_t k_width = topk < key_len ? topk : key_len;
    const uint32_t count = valid[row];
    if (count == 0u || count > k_width) {
        return;
    }
    extern __shared__ float sh[]; /* count scores */
    const float scale = 1.0f / sqrtf((float)head_dim);

    float local_max = -1.0e30f;
    for (uint32_t j = threadIdx.x; j < count; j += blockDim.x) {
        const uint32_t key = allowed[(size_t)row * k_width + j];
        float dot = 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) {
            dot = __fadd_rn(dot, __fmul_rn(q[((size_t)row * n_heads + head) * head_dim + d],
                                           k[((size_t)key * n_heads + head) * head_dim + d]));
        }
        const float sc = dot * scale;
        sh[j] = sc;
        local_max = fmaxf(local_max, sc);
    }
    /* block max */
    __shared__ float red[kThreads];
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) {
            red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
        }
        __syncthreads();
    }
    const float bmax = red[0];
    float local_sum = 0.0f;
    for (uint32_t j = threadIdx.x; j < count; j += blockDim.x) {
        const float e = expf(sh[j] - bmax);
        sh[j] = e;
        local_sum += e;
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) {
            red[threadIdx.x] += red[threadIdx.x + off];
        }
        __syncthreads();
    }
    const float denom = red[0];
    if (denom <= 0.0f) {
        return;
    }
    for (uint32_t d = threadIdx.x; d < v_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t key = allowed[(size_t)row * k_width + j];
            acc = __fadd_rn(
                acc, __fmul_rn(sh[j] / denom,
                               v[((size_t)key * n_heads + head) * v_dim + d]));
        }
        out[((size_t)row * n_heads + head) * v_dim + d] = acc;
    }
}

extern "C" int mimo26f_sparse_mla(cudaStream_t stream, const float* q, const float* k,
                                const float* v, const uint32_t* allowed, const uint32_t* valid,
                                float* out, uint32_t seq_len, uint32_t key_len, uint32_t topk,
                                uint32_t n_heads, uint32_t head_dim, uint32_t v_dim) {
    if (q == nullptr || k == nullptr || v == nullptr || allowed == nullptr || valid == nullptr ||
        out == nullptr || seq_len == 0u || key_len == 0u || n_heads == 0u || head_dim == 0u ||
        v_dim == 0u) {
        return 0;
    }
    const uint32_t k_width = topk < key_len ? topk : key_len;
    if (k_width == 0u) {
        return 0;
    }
    const size_t shmem = (size_t)k_width * sizeof(float);
    mimo26f_sparse_mla_kernel<<<seq_len * n_heads, kThreads, shmem, stream>>>(
        q, k, v, allowed, valid, out, seq_len, key_len, topk, n_heads, head_dim, v_dim);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
