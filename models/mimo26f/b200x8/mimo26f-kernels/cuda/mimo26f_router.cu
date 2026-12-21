/* GLM-5.3 MoE router.
 *
 * One block per token. The 256 expert logits are computed into shared memory, then a
 * single thread performs the selection, because the contract is a *stable* order with a
 * lowest-index tie-break and a deterministic slot order that pairs with the weights:
 *
 *   scores  = sigmoid(hidden @ gate_w^T)
 *   choice  = scores + e_score_correction_bias      (selection)
 *   weights = scores[selected]                      (unbiased!)  -> normalise -> x2.5
 *
 * The selection pass is O(256^2/2) worst case per token on one thread; correctness first,
 * a parallel selection is a later optimization and must preserve the same order.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int kMaxExperts = 256;
constexpr int kThreads = 256;
}  // namespace

__global__ void mimo26f_router_kernel(const float* __restrict__ hidden,
                                    const float* __restrict__ gate_w,
                                    const float* __restrict__ bias, float* __restrict__ weights,
                                    uint32_t* __restrict__ indices, uint32_t rows,
                                    uint32_t hidden_size, uint32_t num_experts, uint32_t top_k,
                                    uint32_t norm_topk_prob, float routed_scaling) {
    const uint32_t row = blockIdx.x;
    if (row >= rows || num_experts > kMaxExperts) {
        return;
    }
    __shared__ float scores[kMaxExperts];
    __shared__ float choice[kMaxExperts];
    /* each thread accumulates a strided subset of the experts */
    for (uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < hidden_size; ++c) {
            acc = __fadd_rn(acc, __fmul_rn(hidden[(size_t)row * hidden_size + c],
                                           gate_w[(size_t)e * hidden_size + c]));
        }
        /* Exact arithmetic. This TU is built without --use_fast_math (build.rs),
         * so `expf` is the CUDA libm call; the divide is round-to-nearest (`div.rn`),
         * never reciprocal-multiply. */
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-acc)));
        scores[e] = s;
        choice[e] = s + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    /* stable selection: repeatedly take the best not-yet-taken expert, ties by lowest index */
    float sum = 0.0f;
    for (uint32_t slot = 0; slot < top_k; ++slot) {
        uint32_t best = num_experts;
        for (uint32_t e = 0; e < num_experts; ++e) {
            bool taken = false;
            for (uint32_t s = 0; s < slot; ++s) {
                if (indices[(size_t)row * top_k + s] == e) {
                    taken = true;
                    break;
                }
            }
            if (taken) {
                continue;
            }
            if (best == num_experts || choice[e] > choice[best]) {
                best = e;
            }
        }
        indices[(size_t)row * top_k + slot] = best;
        const float w = scores[best];
        weights[(size_t)row * top_k + slot] = w;
        sum += w;
    }
    if (norm_topk_prob != 0u) {
        /* Round-to-nearest add for the divide-by-zero guard (same addition, same
         * operand order) and a real `div.rn` for the normalisation. */
        const float denom = __fadd_rn(sum, 1e-20f);
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            weights[(size_t)row * top_k + slot] = __fmul_rn(
                __fdiv_rn(weights[(size_t)row * top_k + slot], denom), routed_scaling);
        }
    } else {
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            weights[(size_t)row * top_k + slot] =
                __fmul_rn(weights[(size_t)row * top_k + slot], routed_scaling);
        }
    }
}

extern "C" int mimo26f_router(cudaStream_t stream, const float* hidden, const float* gate_w,
                            const float* bias, float* weights, uint32_t* indices, uint32_t rows,
                            uint32_t hidden_size, uint32_t num_experts, uint32_t top_k,
                            uint32_t norm_topk_prob, float routed_scaling) {
    if (hidden == nullptr || gate_w == nullptr || bias == nullptr || weights == nullptr ||
        indices == nullptr || rows == 0u || hidden_size == 0u || num_experts == 0u ||
        num_experts > (uint32_t)kMaxExperts || top_k == 0u || top_k > num_experts) {
        return 0;
    }
    mimo26f_router_kernel<<<rows, kThreads, 0, stream>>>(hidden, gate_w, bias, weights, indices,
                                                      rows, hidden_size, num_experts, top_k,
                                                      norm_topk_prob, routed_scaling);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
