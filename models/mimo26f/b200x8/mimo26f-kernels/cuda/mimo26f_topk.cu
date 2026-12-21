/* GLM-5.3 DSA top-k selection.
 *
 * A direct transcription of the host prototype `topk_indices_threshold_host`, which the
 * fixture proves against the oracle's stable sort:
 *
 *   * monotone unsigned key for the f32 score (unsigned order == float order);
 *   * 32-iteration binary search for the largest threshold whose `count(key >= thr)`
 *     is still >= k;
 *   * entries with `key > thr` are all selected (a parallel pass with an atomic slot
 *     counter -- a set, so insertion order is irrelevant);
 *   * entries with `key == thr` are taken by **ascending index** by a single thread, so
 *     the tie choice is deterministic and matches the reference;
 *   * rows with fewer than k visible keys are padded with the masked positions in
 *     ascending index order, exactly like the oracle.
 *
 * The output is a fixed-width [seq_len, k] **set**: the order inside a row is not part
 * of the contract (the oracle's ascending order comes from its final `np.sort`), so the
 * lane compares both sides after sorting. That is a deliberate relaxation made
 * by design -- it removes a 2048-wide bitonic sort from the kernel without weakening
 * the judgement.
 *
 * The serial tie pass is O(key_len) per row in the worst case; correctness first, a
 * parallel prefix-sum version is a later optimization and does not change the set.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ uint32_t mimo26f_mono_key(float x) {
    const uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint32_t mimo26f_key_at(const float* scores, const uint8_t* mask,
                                                 uint32_t row, uint32_t key_len, uint32_t t) {
    const size_t i = (size_t)row * key_len + t;
    return mask[i] != 0u ? mimo26f_mono_key(scores[i]) : 0u;
}

}  // namespace

__global__ void mimo26f_topk_kernel(const float* __restrict__ scores,
                                  const uint8_t* __restrict__ mask, uint32_t* __restrict__ out,
                                  uint32_t seq_len, uint32_t key_len, uint32_t topk) {
    const uint32_t row = blockIdx.x;
    if (row >= seq_len) {
        return;
    }
    const uint32_t k = topk < key_len ? topk : key_len;
    __shared__ uint32_t s_mid;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_slot;

    uint32_t lo = 0u;
    uint32_t hi = 0xFFFFFFFFu;
    for (int it = 0; it < 32; ++it) {
        if (threadIdx.x == 0) {
            s_mid = lo + (hi - lo) / 2u + 1u;
            s_count = 0u;
        }
        __syncthreads();
        const uint32_t mid = s_mid;
        if (lo >= hi) {
            break;
        }
        uint32_t local = 0u;
        for (uint32_t t = threadIdx.x; t < key_len; t += blockDim.x) {
            if (mimo26f_key_at(scores, mask, row, key_len, t) >= mid) {
                ++local;
            }
        }
        atomicAdd(&s_count, local);
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_count >= k) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
            s_mid = lo;
        }
        __syncthreads();
        lo = s_mid; /* broadcast the updated bound */
        (void)mid;
    }
    const uint32_t threshold = lo;

    if (threadIdx.x == 0) {
        s_slot = 0u;
    }
    __syncthreads();
    /* all entries strictly above the threshold */
    for (uint32_t t = threadIdx.x; t < key_len; t += blockDim.x) {
        if (mimo26f_key_at(scores, mask, row, key_len, t) > threshold) {
            const uint32_t slot = atomicAdd(&s_slot, 1u);
            if (slot < k) {
                out[(size_t)row * k + slot] = t;
            }
        }
    }
    __syncthreads();
    /* deterministic tie fill / masked padding, ascending index, single thread */
    if (threadIdx.x == 0) {
        uint32_t slot = s_slot < k ? s_slot : k;
        if (slot < k && threshold != 0u) {
            for (uint32_t t = 0; t < key_len && slot < k; ++t) {
                if (mimo26f_key_at(scores, mask, row, key_len, t) == threshold) {
                    out[(size_t)row * k + slot++] = t;
                }
            }
        }
        if (slot < k) {
            for (uint32_t t = 0; t < key_len && slot < k; ++t) {
                if (mimo26f_key_at(scores, mask, row, key_len, t) == 0u) {
                    out[(size_t)row * k + slot++] = t;
                }
            }
        }
        s_slot = slot;
    }
}

// All-selected fixed-slot range adapted from SGLang naive_topk_cuda, commit
// 933853a3f2632b10e0bf10d7ffd2f6f853f574fa (Apache-2.0 repository LICENSE).
// Upstream topk.cu attributes adaptation from tile-ai/tilelang. License:
// LICENSES/sglang.LICENSE (see THIRD_PARTY_NOTICES).
__global__ void mimo26f_topk_all_selected(uint32_t* out, uint32_t width) {
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        out[(size_t)blockIdx.x * width + i] = i;
    }
}

extern "C" int mimo26f_topk(cudaStream_t stream, const float* scores, const uint8_t* mask,
                          uint32_t* out_indices, uint32_t seq_len, uint32_t key_len,
                          uint32_t topk) {
    if (scores == nullptr || mask == nullptr || out_indices == nullptr || seq_len == 0u ||
        key_len == 0u || topk == 0u) {
        return 0;
    }
    mimo26f_topk_kernel<<<seq_len, 256, 0, stream>>>(scores, mask, out_indices, seq_len, key_len,
                                                   topk);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_topk_ascending(cudaStream_t stream, const float* scores,
                                    const uint8_t* mask, uint32_t* out_indices,
                                    uint32_t seq_len, uint32_t key_len, uint32_t topk) {
    if (scores == nullptr || mask == nullptr || out_indices == nullptr || seq_len == 0u ||
        key_len == 0u || topk == 0u) {
        return 0;
    }
    if (key_len <= topk) {
        mimo26f_topk_all_selected<<<seq_len, 256, 0, stream>>>(out_indices, key_len);
        return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
    }
    return mimo26f_topk(stream, scores, mask, out_indices, seq_len, key_len, topk);
}

/* ---------------------------------------------------------------------------
 * Capture-safe variant (for decode graph capture): the visible length comes from the device
 * parameter slot instead of a launch argument, so one captured graph serves a whole bucket.
 *
 *   `stride` = the bucket candidate width (fixed at capture time): the row length of
 *              `scores`/`mask` and the width of the output row;
 *   `params[2]` = `valid_len` (device): keys at `t >= valid_len` count as masked;
 *   `topk` = the real selection width (2048). The row's first `min(topk, valid_len)` slots
 *            hold the selection exactly as the non-capture kernel computes it; the remaining slots
 *            are filled with 0xFFFFFFFF, so a replay can never expose a previous step's
 *            stale tail.
 * --------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t mimo26f_key_at_window(const float* scores, const uint8_t* mask,
                                                        uint32_t row, uint32_t stride,
                                                        uint32_t limit, uint32_t t) {
    if (t >= limit) {
        return 0u;
    }
    const size_t i = (size_t)row * stride + t;
    return mask[i] != 0u ? mimo26f_mono_key(scores[i]) : 0u;
}

template<bool Ascending>
__global__ void mimo26f_topk_params_kernel(const float* __restrict__ scores,
                                         const uint8_t* __restrict__ mask,
                                         const uint32_t* __restrict__ params,
                                         uint32_t* __restrict__ out, uint32_t seq_len,
                                         uint32_t stride, uint32_t topk) {
    const uint32_t row = blockIdx.x;
    if (row >= seq_len || params == nullptr) {
        return;
    }
    const uint32_t limit = params[2] < stride ? params[2] : stride;
    const uint32_t k = topk < limit ? topk : limit;
    if constexpr (Ascending) {
        if (limit <= topk) {
            // Fixed output slots avoid warp-arrival ordering. Masked positions
            // retain their indices, preserving the full selected set.
            for (uint32_t i = threadIdx.x; i < topk; i += blockDim.x) {
                out[(size_t)row * topk + i] = i < limit ? i : 0xFFFFFFFFu;
            }
            return;
        }
    }
    __shared__ uint32_t s_mid;
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_slot;

    uint32_t lo = 0u;
    uint32_t hi = 0xFFFFFFFFu;
    for (int it = 0; it < 32; ++it) {
        if (threadIdx.x == 0) {
            s_mid = lo + (hi - lo) / 2u + 1u;
            s_count = 0u;
        }
        __syncthreads();
        const uint32_t mid = s_mid;
        if (lo >= hi) {
            break;
        }
        uint32_t local = 0u;
        for (uint32_t t = threadIdx.x; t < stride; t += blockDim.x) {
            if (mimo26f_key_at_window(scores, mask, row, stride, limit, t) >= mid) {
                ++local;
            }
        }
        atomicAdd(&s_count, local);
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_count >= k) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
            s_mid = lo;
        }
        __syncthreads();
        lo = s_mid;
        (void)mid;
    }
    const uint32_t threshold = lo;

    if (threadIdx.x == 0) {
        s_slot = 0u;
    }
    __syncthreads();
    for (uint32_t t = threadIdx.x; t < stride; t += blockDim.x) {
        if (mimo26f_key_at_window(scores, mask, row, stride, limit, t) > threshold) {
            const uint32_t slot = atomicAdd(&s_slot, 1u);
            if (slot < k) {
                out[(size_t)row * topk + slot] = t;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t slot = s_slot < k ? s_slot : k;
        if (slot < k && threshold != 0u) {
            for (uint32_t t = 0; t < stride && slot < k; ++t) {
                if (mimo26f_key_at_window(scores, mask, row, stride, limit, t) == threshold) {
                    out[(size_t)row * topk + slot++] = t;
                }
            }
        }
        if (slot < k) {
            for (uint32_t t = 0; t < stride && slot < k; ++t) {
                if (mimo26f_key_at_window(scores, mask, row, stride, limit, t) == 0u) {
                    out[(size_t)row * topk + slot++] = t;
                }
            }
        }
        for (uint32_t tail = k; tail < topk; ++tail) {
            out[(size_t)row * topk + tail] = 0xFFFFFFFFu;
        }
    }
}

extern "C" int mimo26f_topk_params(cudaStream_t stream, const float* scores, const uint8_t* mask,
                                 const uint32_t* params, uint32_t* out_indices, uint32_t seq_len,
                                 uint32_t stride, uint32_t topk) {
    if (scores == nullptr || mask == nullptr || params == nullptr || out_indices == nullptr ||
        seq_len == 0u || stride == 0u || topk == 0u) {
        return 0;
    }
    mimo26f_topk_params_kernel<false><<<seq_len, 256, 0, stream>>>(scores, mask, params, out_indices,
                                                          seq_len, stride, topk);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_topk_params_ascending(cudaStream_t stream, const float* scores, const uint8_t* mask,
                                 const uint32_t* params, uint32_t* out_indices, uint32_t seq_len,
                                 uint32_t stride, uint32_t topk) {
    if (scores == nullptr || mask == nullptr || params == nullptr || out_indices == nullptr ||
        seq_len == 0u || stride == 0u || topk == 0u) {
        return 0;
    }
    mimo26f_topk_params_kernel<true><<<seq_len, 256, 0, stream>>>(scores, mask, params, out_indices,
                                                          seq_len, stride, topk);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
