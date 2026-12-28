// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash Compressed Indexer (kpool=4, NO RoPE, 32 heads x 128 dim, always_select_tail=true).
//
// Exact Glm5NextTextIndexer + vLLM kpool_compress.py contract:
//   1. k_norm: FP32 LayerNorm(128, weight, bias, eps=1e-6) on wk(x) (mean + variance, NOT RMSNorm).
//   2. Query FWHT-128 + pow2 UE8M0 FP8 quant + weight scaling (1/sqrt(32) * 1/sqrt(128) * scale_q).
//   3. 4-token pool compression: softmax_r(gate[r,d] + ape[r,d]) weighted sum of k_tok[r,d] ->
//      BF16 round -> FWHT-128 -> BF16 round -> UE8M0 pow2 FP8 -> dense 4x paged cache (64 groups/page).
//   4. Top-512 groups (ascending for batch invariance) -> 4x expand (2048) + unconditional
//      incomplete tail (0..3 tokens) -> padded with -1 to 2176.
//
// Compiled WITHOUT --use_fast_math for exact FP32 LayerNorm, softmax, FWHT, and UE8M0 scaling.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kIndexDim = 128;
constexpr int kIndexHeads = 32;
constexpr int kPoolSize = 4;
constexpr int kTopkGroups = 512;       // 2048 / 4
constexpr int kTopkBufWidth = 2176;    // round_up(2048 + 3, 128)
constexpr float kInvSqrt128 = 0.08838834764831844f;   // 1 / sqrt(128)
constexpr float kInvSqrt32 = 0.1767766952966369f;     // 1 / sqrt(32)
constexpr float kWeightScaleConst = kInvSqrt128 * kInvSqrt32;  // 1 / 64 = 0.015625f
constexpr float kFp8Max = 448.0f;
constexpr float kAmaxFloor = 1e-4f;

__device__ __forceinline__ float ceil_pow2_scale(float amax) {
    const float clamped = fmaxf(amax, kAmaxFloor);
    const float raw = clamped / kFp8Max;
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xffu;
    if (bits & 0x7fffffu) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ void fwht_128_smem(float* smem, int tid) {
    for (int stride = 1; stride < kIndexDim; stride <<= 1) {
        const int pair = tid ^ stride;
        const float a = smem[tid];
        const float b = smem[pair];
        __syncthreads();
        smem[tid] = (tid < pair) ? (a + b) : (b - a);
        __syncthreads();
    }
    smem[tid] *= kInvSqrt128;
    __syncthreads();
}

// 1. FP32 LayerNorm(128, weight, bias, eps=1e-6) on indexer keys `wk(x)`.
__global__ void kpool_layernorm_128_kernel(const __nv_bfloat16* __restrict__ in_k,
                                           const __nv_bfloat16* __restrict__ weight,
                                           const __nv_bfloat16* __restrict__ bias,
                                           __nv_bfloat16* __restrict__ out_k,
                                           int num_tokens,
                                           float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float s_buf[kIndexDim];

    const float x = __bfloat162float(in_k[static_cast<size_t>(tok) * kIndexDim + tid]);
    s_buf[tid] = x;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_buf[tid] += s_buf[tid + off];
        __syncthreads();
    }
    const float mean = s_buf[0] / static_cast<float>(kIndexDim);
    __syncthreads();

    const float diff = x - mean;
    s_buf[tid] = diff * diff;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_buf[tid] += s_buf[tid + off];
        __syncthreads();
    }
    const float rstd = rsqrtf(s_buf[0] / static_cast<float>(kIndexDim) + eps);
    const float w = __bfloat162float(weight[tid]);
    const float b = __bfloat162float(bias[tid]);
    out_k[static_cast<size_t>(tok) * kIndexDim + tid] = __float2bfloat16_rn(diff * rstd * w + b);
}

// 2. Query FWHT-128 + UE8M0 FP8 quant + head weight folding.
// Grid: (num_tokens, 32), Block: 128 threads.
__global__ void kpool_q_fwht_fp8_kernel(const __nv_bfloat16* __restrict__ q_in,   // [T, 32, 128]
                                        const float* __restrict__ w_fp32,          // [T, 32]
                                        __nv_fp8_e4m3* __restrict__ q_fp8,         // [T, 32, 128]
                                        float* __restrict__ w_scaled,              // [T, 32]
                                        int num_tokens) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    if (tok >= num_tokens || head >= kIndexHeads) return;
    const int tid = threadIdx.x;

    __shared__ float s_vec[kIndexDim];
    __shared__ float s_max[kIndexDim];

    const size_t base = (static_cast<size_t>(tok) * kIndexHeads + head) * kIndexDim;
    s_vec[tid] = __bfloat162float(q_in[base + tid]);
    __syncthreads();

    fwht_128_smem(s_vec, tid);

    // Match vLLM fwht128_quant_fp8 BF16 round before absmax quantization.
    const float val = __bfloat162float(__float2bfloat16_rn(s_vec[tid]));
    s_max[tid] = fabsf(val);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_max[0]);
    const float qv = fminf(fmaxf(val / scale, -kFp8Max), kFp8Max);
    q_fp8[base + tid] = __nv_fp8_e4m3(qv);
    if (tid == 0) {
        const size_t wi = static_cast<size_t>(tok) * kIndexHeads + head;
        w_scaled[wi] = w_fp32[wi] * scale * kWeightScaleConst;
    }
}

// 3. 4-token pool compression + FWHT-128 + UE8M0 FP8 quant + paged cache write.
// Grid: num_groups, Block: 128 threads (tid = dim d in 0..127).
// `group_k`:    [num_groups, 4, 128] BF16 (already k_norm'd)
// `group_gate`: [num_groups, 4, 128] BF16 (x @ index_kpool_compress_gate^T)
// `ape`:        [4, 128] F32 (index_kpool_compress_ape)
// `dst_slots`:  [num_groups] int32 (flat group slot; <0 skips write)
// `k_cache_fp8`:   [num_pages, 64, 128] FP8 E4M3 (flat [slot, 128])
// `k_cache_scale`: [num_pages, 64] F32 (flat [slot])
__global__ void kpool_compress_write_kernel(const __nv_bfloat16* __restrict__ group_k,
                                            const __nv_bfloat16* __restrict__ group_gate,
                                            const float* __restrict__ ape,
                                            const int32_t* __restrict__ dst_slots,
                                            __nv_fp8_e4m3* __restrict__ k_cache_fp8,
                                            float* __restrict__ k_cache_scale,
                                            int num_groups) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int32_t slot = dst_slots[g];
    if (slot < 0) return;
    const int tid = threadIdx.x;

    __shared__ float s_vec[kIndexDim];
    __shared__ float s_max[kIndexDim];

    const size_t g_base = static_cast<size_t>(g) * kPoolSize * kIndexDim;
    float sc[kPoolSize];
    float kv[kPoolSize];
    float smax = -1e30f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        sc[r] = __bfloat162float(group_gate[g_base + r * kIndexDim + tid]) + ape[r * kIndexDim + tid];
        kv[r] = __bfloat162float(group_k[g_base + r * kIndexDim + tid]);
        smax = fmaxf(smax, sc[r]);
    }
    float denom = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        const float p = expf(sc[r] - smax);
        denom += p;
        acc = fmaf(p, kv[r], acc);
    }
    const float pooled = __bfloat162float(__float2bfloat16_rn(acc / denom));
    s_vec[tid] = pooled;
    __syncthreads();

    fwht_128_smem(s_vec, tid);

    const float val = __bfloat162float(__float2bfloat16_rn(s_vec[tid]));
    s_max[tid] = fabsf(val);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_max[0]);
    const float qv = fminf(fmaxf(val / scale, -kFp8Max), kFp8Max);
    k_cache_fp8[static_cast<size_t>(slot) * kIndexDim + tid] = __nv_fp8_e4m3(qv);
    if (tid == 0) {
        k_cache_scale[slot] = scale;
    }
}

// 3b. Same 4-token pool compression writing into interleaved 64-group paged layout [num_pages, 8448]
//     matching `native/capacity/mqa_paged.cu` (64*128 FP8 bytes followed by 64 F32 scales per page).
__global__ void kpool_compress_write_paged_kernel(const __nv_bfloat16* __restrict__ group_k,
                                                  const __nv_bfloat16* __restrict__ group_gate,
                                                  const float* __restrict__ ape,
                                                  const int32_t* __restrict__ dst_slots,
                                                  uint8_t* __restrict__ paged_cache,
                                                  int num_groups) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int32_t slot = dst_slots[g];
    if (slot < 0) return;
    const int tid = threadIdx.x;

    __shared__ float s_vec[kIndexDim];
    __shared__ float s_max[kIndexDim];

    const size_t g_base = static_cast<size_t>(g) * kPoolSize * kIndexDim;
    float sc[kPoolSize];
    float kv[kPoolSize];
    float smax = -1e30f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        sc[r] = __bfloat162float(group_gate[g_base + r * kIndexDim + tid]) + ape[r * kIndexDim + tid];
        kv[r] = __bfloat162float(group_k[g_base + r * kIndexDim + tid]);
        smax = fmaxf(smax, sc[r]);
    }
    float denom = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        const float p = expf(sc[r] - smax);
        denom += p;
        acc = fmaf(p, kv[r], acc);
    }
    const float pooled = __bfloat162float(__float2bfloat16_rn(acc / denom));
    s_vec[tid] = pooled;
    __syncthreads();

    fwht_128_smem(s_vec, tid);

    const float val = __bfloat162float(__float2bfloat16_rn(s_vec[tid]));
    s_max[tid] = fabsf(val);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_max[0]);
    const float qv = fminf(fmaxf(val / scale, -kFp8Max), kFp8Max);
    const size_t page = static_cast<size_t>(slot) / 64;
    const size_t off = static_cast<size_t>(slot) % 64;
    uint8_t* page_ptr = paged_cache + page * 8448;
    const __nv_fp8_e4m3 q_byte = __nv_fp8_e4m3(qv);
    reinterpret_cast<__nv_fp8_e4m3*>(page_ptr + off * kIndexDim)[tid] = q_byte;
    if (tid == 0) {
        reinterpret_cast<float*>(page_ptr + 64 * kIndexDim)[off] = scale;
    }
}

// 4. Expand Top-512 selected group IDs + unconditional incomplete tail (0..3 tokens) into
//    physical KV indices of width 2176 (`-1` padded).
//    When `seq_len <= 2048`, fills all `0..seq_len` directly (ignoring `top_groups`).
// Grid: num_queries, Block: 256 threads.
__global__ void kpool_expand_topk_kernel(
    const int32_t* __restrict__ top_groups,     // [Q, 512] logical group IDs (sorted ascending, or -1)
    const int32_t* __restrict__ query_seqlens,  // [Q] causal visible length = pos + 1
    const int32_t* __restrict__ row_to_seq,     // optional [Q] sequence index (nullptr -> identity q)
    const int32_t* __restrict__ page_table,     // [S, max_pages] physical page IDs
    int max_pages,
    int page_size,
    int32_t* __restrict__ out_indices,          // [Q, 2176] physical token slots (-1 for invalid)
    int num_queries) {
    const int q = blockIdx.x;
    if (q >= num_queries) return;
    const int tid = threadIdx.x;
    const int seq_len = query_seqlens[q];
    const int seq = row_to_seq ? row_to_seq[q] : q;
    const int32_t* pt = page_table + static_cast<size_t>(seq) * max_pages;
    int32_t* dst = out_indices + static_cast<size_t>(q) * kTopkBufWidth;

    auto logical_to_phys = [&](int logical_tok) -> int32_t {
        if (logical_tok < 0 || logical_tok >= seq_len) return -1;
        const int pg = logical_tok / page_size;
        const int off = logical_tok % page_size;
        if (pg >= max_pages) return -1;
        const int32_t phys_pg = pt[pg];
        return (phys_pg < 0) ? -1 : (phys_pg * page_size + off);
    };

    if (seq_len <= kTopkGroups * kPoolSize) {
        // Short-sequence fast path: attend all causal tokens [0..seq_len).
        for (int i = tid; i < kTopkBufWidth; i += blockDim.x) {
            dst[i] = (i < seq_len) ? logical_to_phys(i) : -1;
        }
        return;
    }

    const int complete_groups = seq_len / kPoolSize;
    const int tail_start = complete_groups * kPoolSize;
    const int tail_len = seq_len - tail_start;  // 0..3
    const int32_t* g_row = top_groups + static_cast<size_t>(q) * kTopkGroups;

    // Expand 512 groups -> 2048 slots, then append tail_len (0..3) slots, pad -1 to 2176.
    for (int i = tid; i < kTopkBufWidth; i += blockDim.x) {
        if (i < kTopkGroups * kPoolSize) {
            const int g_idx = i / kPoolSize;
            const int r = i % kPoolSize;
            const int32_t g_id = g_row[g_idx];
            dst[i] = (g_id >= 0 && g_id < complete_groups)
                         ? logical_to_phys(g_id * kPoolSize + r)
                         : -1;
        } else if (i < kTopkGroups * kPoolSize + tail_len) {
            const int r = i - kTopkGroups * kPoolSize;
            dst[i] = logical_to_phys(tail_start + r);
        } else {
            dst[i] = -1;
        }
    }
}

}  // namespace

extern "C" int glm53f_kpool_knorm(cudaStream_t stream,
                                  const void* in_k_bf16,
                                  const void* weight_bf16,
                                  const void* bias_bf16,
                                  void* out_k_bf16,
                                  int num_tokens,
                                  float eps) {
    if (!in_k_bf16 || !weight_bf16 || !bias_bf16 || !out_k_bf16 || num_tokens <= 0) return 0;
    kpool_layernorm_128_kernel<<<static_cast<unsigned>(num_tokens), kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_k_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16),
        static_cast<__nv_bfloat16*>(out_k_bf16),
        num_tokens,
        eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_q_fwht_fp8(cudaStream_t stream,
                                       const void* q_in_bf16,
                                       const float* w_fp32,
                                       void* q_fp8,
                                       float* w_scaled,
                                       int num_tokens) {
    if (!q_in_bf16 || !w_fp32 || !q_fp8 || !w_scaled || num_tokens <= 0) return 0;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kIndexHeads), 1);
    kpool_q_fwht_fp8_kernel<<<grid, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_in_bf16),
        w_fp32,
        static_cast<__nv_fp8_e4m3*>(q_fp8),
        w_scaled,
        num_tokens);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_compress_write(cudaStream_t stream,
                                           const void* group_k_bf16,
                                           const void* group_gate_bf16,
                                           const float* ape_f32,
                                           const int32_t* dst_slots,
                                           void* k_cache_fp8,
                                           float* k_cache_scale,
                                           int num_groups) {
    if (!group_k_bf16 || !group_gate_bf16 || !ape_f32 || !dst_slots ||
        !k_cache_fp8 || !k_cache_scale || num_groups <= 0) {
        return 0;
    }
    kpool_compress_write_kernel<<<static_cast<unsigned>(num_groups), kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(group_k_bf16),
        static_cast<const __nv_bfloat16*>(group_gate_bf16),
        ape_f32,
        dst_slots,
        static_cast<__nv_fp8_e4m3*>(k_cache_fp8),
        k_cache_scale,
        num_groups);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// 4b. Exact IEEE-754 Top-512 group selector over FP32 MQA scores [Q, score_stride].
//     Uses 2-pass radix histogram (11-bit MSB -> 2048 buckets in 8 KiB smem, then 11-bit mid)
//     to find the exact 512th largest score and emits strictly-greater + ascending-index ties.
__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__global__ void kpool_select_top512_kernel(const float* __restrict__ scores,
                                           const int32_t* __restrict__ group_counts,
                                           const int32_t* __restrict__ row_starts,
                                           int score_stride,
                                           int32_t* __restrict__ top_groups,
                                           int num_queries) {
    const int q = blockIdx.x;
    if (q >= num_queries) return;
    const int tid = threadIdx.x;
    const int n_groups = group_counts[q];
    int32_t* dst = top_groups + static_cast<size_t>(q) * kTopkGroups;
    if (n_groups <= kTopkGroups) {
        for (int i = tid; i < kTopkGroups; i += blockDim.x) {
            dst[i] = (i < n_groups) ? i : -1;
        }
        return;
    }

    const int col_off = row_starts ? row_starts[q] : 0;
    const float* row = scores + static_cast<size_t>(q) * score_stride + col_off;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix_key;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_write_idx;

    if (tid == 0) {
        s_prefix_key = 0;
        s_remaining = kTopkGroups;
        s_write_idx = 0;
    }
    __syncthreads();

    // 3 passes: 11 bits (31..21), 11 bits (20..10), 10 bits (9..0) -> exact 32-bit ordered key!
    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    constexpr uint32_t kBins[3] = {2048u, 2048u, 1024u};
    constexpr uint32_t kPrefixMasks[3] = {0x0u, 0xffe00000u, 0xfffffc00u};

    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t bins = kBins[pass];
        for (uint32_t b = tid; b < bins; b += blockDim.x) s_hist[b] = 0;
        __syncthreads();

        const uint32_t pmask = kPrefixMasks[pass];
        const uint32_t pval = s_prefix_key;
        const int shift = kShifts[pass];
        const uint32_t mask = kMasks[pass];

        for (int g = tid; g < n_groups; g += blockDim.x) {
            const uint32_t key = float_to_ordered_u32(row[g]);
            if ((key & pmask) == pval) {
                atomicAdd(&s_hist[(key >> shift) & mask], 1u);
            }
        }
        __syncthreads();

        // Parallel 8-warp scan from bin (bins-1) down to 0 (replaces 5,120 serial tid==0 iterations).
        __shared__ uint32_t s_wsum[8];
        const int lane_h = tid & 31;
        const int warp_h = tid >> 5;
        const uint32_t per_t = bins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
        const int seg_hi = static_cast<int>(bins) - 1 - tid * static_cast<int>(per_t);
        uint32_t t_sum = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            if (k < per_t) t_sum += s_hist[seg_hi - static_cast<int>(k)];
        }
        uint32_t w_incl = t_sum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xffffffffu, w_incl, off);
            if (lane_h >= off) w_incl += prev;
        }
        if (lane_h == 31) s_wsum[warp_h] = w_incl;
        __syncthreads();

        uint32_t w_base = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_h) w_base += s_wsum[w];
        }
        const uint32_t rem = s_remaining;
        // Every thread reads the count before the one that finds the bin lowers it: a thread that saw the
        // lowered count could take a higher bin too, and the row would keep too few groups.
        __syncthreads();
        const uint32_t t_end = w_base + w_incl;
        const uint32_t t_start = t_end - t_sum;
        if (t_start < rem && t_end >= rem) {
            uint32_t acc = t_start;
            uint32_t chosen = 0;
            for (uint32_t k = 0; k < per_t; ++k) {
                const int b = seg_hi - static_cast<int>(k);
                const uint32_t c = s_hist[b];
                if (acc + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    s_remaining = rem - acc;
                    break;
                }
                acc += c;
            }
            s_prefix_key = pval | (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix_key;
    __shared__ int32_t s_top[kTopkGroups];
    // Collect all elements strictly greater than threshold into shared memory.
    for (int g = tid; g < n_groups; g += blockDim.x) {
        const uint32_t key = float_to_ordered_u32(row[g]);
        if (key > thresh) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < kTopkGroups) s_top[pos] = g;
        }
    }
    __syncthreads();
    // Deterministic ascending tie-break for elements equal to threshold,
    // scanned 256 elements at a time in coalesced parallel chunks.
    __shared__ uint32_t s_warp_cnt[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int base = 0; base < n_groups; base += 256) {
        const uint32_t cur_pos = s_write_idx;
        if (cur_pos >= kTopkGroups) break;
        const int g = base + tid;
        const bool is_tie = (g < n_groups) && (float_to_ordered_u32(row[g]) == thresh);
        const uint32_t mask = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();
        uint32_t warp_off = 0;
        for (int w = 0; w < warp; ++w) warp_off += s_warp_cnt[w];
        const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));
        if (is_tie) {
            const uint32_t dst_idx = cur_pos + warp_off + lane_off;
            if (dst_idx < kTopkGroups) s_top[dst_idx] = g;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_warp_cnt[w];
            const uint32_t next = cur_pos + tot;
            s_write_idx = (next < kTopkGroups) ? next : kTopkGroups;
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t pos = s_write_idx;
        while (pos < kTopkGroups) s_top[pos++] = 0x7fffffff;
    }
    __syncthreads();
    // Deterministic ascending bitonic sort over 512 elements (256 threads).
    for (int size = 2; size <= kTopkGroups; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pair_idx = tid;
            const int i = ((pair_idx / stride) * (stride << 1)) + (pair_idx % stride);
            const int j = i + stride;
            const bool asc = ((i & size) == 0);
            const int32_t a = s_top[i];
            const int32_t b = s_top[j];
            if ((asc && a > b) || (!asc && a < b)) {
                s_top[i] = b;
                s_top[j] = a;
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < kTopkGroups; i += blockDim.x) {
        const int32_t v = s_top[i];
        dst[i] = (v == 0x7fffffff) ? -1 : v;
    }
}

// 3c. Indexed 4-token pool compression reading each constituent token from either the current step
//     (`src_idx >= 0`) or the per-layer circular tail ring (`src_idx < 0`, decoded as `-src_idx - 1`),
//     writing directly into interleaved 64-group paged layout `[num_pages, 8448]`.
__global__ void kpool_compress_indexed_paged_kernel(
    const __nv_bfloat16* __restrict__ step_k,
    const __nv_bfloat16* __restrict__ step_gate,
    const __nv_bfloat16* __restrict__ tail_k,
    const __nv_bfloat16* __restrict__ tail_gate,
    const float* __restrict__ ape,
    const int32_t* __restrict__ group_srcs,
    const int32_t* __restrict__ dst_slots,
    uint8_t* __restrict__ paged_cache,
    const int32_t* __restrict__ mirror_slots,
    uint8_t* __restrict__ block_kpool,
    int num_groups) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int32_t slot = dst_slots[g];
    if (slot < 0) return;
    const int tid = threadIdx.x;

    __shared__ float s_vec[kIndexDim];
    __shared__ float s_max[kIndexDim];

    float sc[kPoolSize];
    float kv[kPoolSize];
    float smax = -1e30f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        const int32_t src = group_srcs[static_cast<size_t>(g) * kPoolSize + r];
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* g_ptr;
        if (src >= 0) {
            k_ptr = step_k + static_cast<size_t>(src) * kIndexDim;
            g_ptr = step_gate + static_cast<size_t>(src) * kIndexDim;
        } else {
            const size_t t_idx = static_cast<size_t>(-src - 1);
            k_ptr = tail_k + t_idx * kIndexDim;
            g_ptr = tail_gate + t_idx * kIndexDim;
        }
        sc[r] = __bfloat162float(g_ptr[tid]) + ape[r * kIndexDim + tid];
        kv[r] = __bfloat162float(k_ptr[tid]);
        smax = fmaxf(smax, sc[r]);
    }
    float denom = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < kPoolSize; ++r) {
        const float p = expf(sc[r] - smax);
        denom += p;
        acc = fmaf(p, kv[r], acc);
    }
    const float pooled = __bfloat162float(__float2bfloat16_rn(acc / denom));
    s_vec[tid] = pooled;
    __syncthreads();

    fwht_128_smem(s_vec, tid);

    const float val = __bfloat162float(__float2bfloat16_rn(s_vec[tid]));
    s_max[tid] = fabsf(val);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_max[0]);
    const float qv = fminf(fmaxf(val / scale, -kFp8Max), kFp8Max);
    const size_t page = static_cast<size_t>(slot) / 64;
    const size_t off = static_cast<size_t>(slot) % 64;
    uint8_t* page_ptr = paged_cache + page * 8448;
    const __nv_fp8_e4m3 q_byte = __nv_fp8_e4m3(qv);
    reinterpret_cast<__nv_fp8_e4m3*>(page_ptr + off * kIndexDim)[tid] = q_byte;
    if (tid == 0) {
        reinterpret_cast<float*>(page_ptr + 64 * kIndexDim)[off] = scale;
    }
    if (mirror_slots && block_kpool) {
        const int32_t m_slot = mirror_slots[g];
        if (m_slot >= 0) {
            // Arena block mirror: 32 groups per 128-token block = 32*128 FP8 + 32*4 F32 = 4224 B.
            const size_t blk = static_cast<size_t>(m_slot) / 32;
            const size_t boff = static_cast<size_t>(m_slot) % 32;
            uint8_t* blk_ptr = block_kpool + blk * 4224;
            reinterpret_cast<__nv_fp8_e4m3*>(blk_ptr + boff * kIndexDim)[tid] = q_byte;
            if (tid == 0) {
                reinterpret_cast<float*>(blk_ptr + 32 * kIndexDim)[boff] = scale;
            }
        }
    }
}

// 3c-restore. Restore cached 128-token arena blocks (32 groups each) into a sequence's
//             64-group interleaved `paged_cache` pages on prefix-cache admission.
// Grid: num_blocks, Block: 128 threads.
__global__ void kpool_restore_from_blocks_kernel(const uint8_t* __restrict__ block_kpool,
                                                 const int32_t* __restrict__ src_blocks,
                                                 const int32_t* __restrict__ dst_seq_pages,
                                                 uint8_t* __restrict__ paged_cache,
                                                 int num_blocks) {
    const int b_idx = blockIdx.x;
    if (b_idx >= num_blocks) return;
    const int32_t arena_blk = src_blocks[b_idx];
    const int32_t dst_page = dst_seq_pages[b_idx / 2];
    if (arena_blk < 0 || dst_page < 0) return;
    const int half = b_idx & 1;
    const int tid = threadIdx.x;
    const uint8_t* src_ptr = block_kpool + static_cast<size_t>(arena_blk) * 4224;
    uint8_t* dst_ptr = paged_cache + static_cast<size_t>(dst_page) * 8448;
    const int dst_g0 = half * 32;
#pragma unroll 4
    for (int g = 0; g < 32; ++g) {
        dst_ptr[static_cast<size_t>(dst_g0 + g) * kIndexDim + tid] =
            src_ptr[static_cast<size_t>(g) * kIndexDim + tid];
    }
    if (tid < 32) {
        reinterpret_cast<float*>(dst_ptr + 64 * kIndexDim)[dst_g0 + tid] =
            reinterpret_cast<const float*>(src_ptr + 32 * kIndexDim)[tid];
    }
}

// 3d. Save uncommitted tail tokens `(src_row -> dst_tail_slot)` into per-layer tail ring.
__global__ void kpool_save_tail_kernel(const __nv_bfloat16* __restrict__ step_k,
                                       const __nv_bfloat16* __restrict__ step_gate,
                                       const int32_t* __restrict__ src_rows,
                                       const int32_t* __restrict__ dst_tail_slots,
                                       __nv_bfloat16* __restrict__ tail_k,
                                       __nv_bfloat16* __restrict__ tail_gate,
                                       int num_copies) {
    const int i = blockIdx.x;
    if (i >= num_copies) return;
    const int tid = threadIdx.x;
    const int32_t src = src_rows[i];
    const int32_t dst = dst_tail_slots[i];
    if (src < 0 || dst < 0) return;
    tail_k[static_cast<size_t>(dst) * kIndexDim + tid] =
        step_k[static_cast<size_t>(src) * kIndexDim + tid];
    tail_gate[static_cast<size_t>(dst) * kIndexDim + tid] =
        step_gate[static_cast<size_t>(src) * kIndexDim + tid];
}

extern "C" int glm53f_kpool_compress_indexed_paged(cudaStream_t stream,
                                                   const void* step_k_bf16,
                                                   const void* step_gate_bf16,
                                                   const void* tail_k_bf16,
                                                   const void* tail_gate_bf16,
                                                   const float* ape_f32,
                                                   const int32_t* group_srcs,
                                                   const int32_t* dst_slots,
                                                   void* paged_cache,
                                                   const int32_t* mirror_slots,
                                                   void* block_kpool,
                                                   int num_groups) {
    if (!step_k_bf16 || !step_gate_bf16 || !tail_k_bf16 || !tail_gate_bf16 || !ape_f32 ||
        !group_srcs || !dst_slots || !paged_cache || num_groups <= 0) {
        return 0;
    }
    kpool_compress_indexed_paged_kernel<<<static_cast<unsigned>(num_groups), kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(step_k_bf16),
        static_cast<const __nv_bfloat16*>(step_gate_bf16),
        static_cast<const __nv_bfloat16*>(tail_k_bf16),
        static_cast<const __nv_bfloat16*>(tail_gate_bf16),
        ape_f32,
        group_srcs,
        dst_slots,
        static_cast<uint8_t*>(paged_cache),
        mirror_slots,
        static_cast<uint8_t*>(block_kpool),
        num_groups);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_restore_from_blocks(cudaStream_t stream,
                                                const void* block_kpool,
                                                const int32_t* src_blocks,
                                                const int32_t* dst_seq_pages,
                                                void* paged_cache,
                                                int num_blocks) {
    if (!block_kpool || !src_blocks || !dst_seq_pages || !paged_cache || num_blocks <= 0) {
        return 0;
    }
    kpool_restore_from_blocks_kernel<<<static_cast<unsigned>(num_blocks), kIndexDim, 0, stream>>>(
        static_cast<const uint8_t*>(block_kpool),
        src_blocks,
        dst_seq_pages,
        static_cast<uint8_t*>(paged_cache),
        num_blocks);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_save_tail(cudaStream_t stream,
                                      const void* step_k_bf16,
                                      const void* step_gate_bf16,
                                      const int32_t* src_rows,
                                      const int32_t* dst_tail_slots,
                                      void* tail_k_bf16,
                                      void* tail_gate_bf16,
                                      int num_copies) {
    if (!step_k_bf16 || !step_gate_bf16 || !src_rows || !dst_tail_slots ||
        !tail_k_bf16 || !tail_gate_bf16 || num_copies <= 0) {
        return 0;
    }
    kpool_save_tail_kernel<<<static_cast<unsigned>(num_copies), kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(step_k_bf16),
        static_cast<const __nv_bfloat16*>(step_gate_bf16),
        src_rows,
        dst_tail_slots,
        static_cast<__nv_bfloat16*>(tail_k_bf16),
        static_cast<__nv_bfloat16*>(tail_gate_bf16),
        num_copies);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// 3e. Expand per-sequence group page table `[S, stride]` into per-row `[Q, stride]` for `mqa_paged`.
__global__ void kpool_gather_row_pages_kernel(const int32_t* __restrict__ seq_pages,
                                              const int32_t* __restrict__ row_to_seq,
                                              int32_t* __restrict__ out_row_pages,
                                              int num_rows,
                                              int stride) {
    const int q = blockIdx.x;
    if (q >= num_rows) return;
    const int seq = row_to_seq[q];
    const int32_t* src = seq_pages + static_cast<size_t>(seq) * stride;
    int32_t* dst = out_row_pages + static_cast<size_t>(q) * stride;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        dst[i] = src[i];
    }
}

extern "C" int glm53f_kpool_gather_row_pages(cudaStream_t stream,
                                             const int32_t* seq_pages,
                                             const int32_t* row_to_seq,
                                             int32_t* out_row_pages,
                                             int num_rows,
                                             int stride) {
    if (!seq_pages || !row_to_seq || !out_row_pages || num_rows <= 0 || stride <= 0) {
        return 0;
    }
    kpool_gather_row_pages_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        seq_pages, row_to_seq, out_row_pages, num_rows, stride);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_select_top512_offset(cudaStream_t stream,
                                                 const float* scores,
                                                 const int32_t* group_counts,
                                                 const int32_t* row_starts,
                                                 int score_stride,
                                                 int32_t* top_groups,
                                                 int num_queries) {
    if (!scores || !group_counts || !top_groups || num_queries <= 0 || score_stride <= 0) {
        return 0;
    }
    kpool_select_top512_kernel<<<static_cast<unsigned>(num_queries), 256, 0, stream>>>(
        scores, group_counts, row_starts, score_stride, top_groups, num_queries);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_select_top512(cudaStream_t stream,
                                          const float* scores,
                                          const int32_t* group_counts,
                                          int score_stride,
                                          int32_t* top_groups,
                                          int num_queries) {
    return glm53f_kpool_select_top512_offset(
        stream, scores, group_counts, nullptr, score_stride, top_groups, num_queries);
}

extern "C" int glm53f_kpool_compress_write_paged(cudaStream_t stream,
                                                 const void* group_k_bf16,
                                                 const void* group_gate_bf16,
                                                 const float* ape_f32,
                                                 const int32_t* dst_slots,
                                                 void* paged_cache,
                                                 int num_groups) {
    if (!group_k_bf16 || !group_gate_bf16 || !ape_f32 || !dst_slots || !paged_cache || num_groups <= 0) {
        return 0;
    }
    kpool_compress_write_paged_kernel<<<static_cast<unsigned>(num_groups), kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(group_k_bf16),
        static_cast<const __nv_bfloat16*>(group_gate_bf16),
        ape_f32,
        dst_slots,
        static_cast<uint8_t*>(paged_cache),
        num_groups);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_expand_topk_seq(cudaStream_t stream,
                                            const int32_t* top_groups,
                                            const int32_t* query_seqlens,
                                            const int32_t* row_to_seq,
                                            const int32_t* page_table,
                                            int max_pages,
                                            int page_size,
                                            int32_t* out_indices,
                                            int num_queries) {
    if (!query_seqlens || !page_table || !out_indices || num_queries <= 0 || max_pages <= 0 || page_size <= 0) {
        return 0;
    }
    kpool_expand_topk_kernel<<<static_cast<unsigned>(num_queries), 256, 0, stream>>>(
        top_groups, query_seqlens, row_to_seq, page_table, max_pages, page_size, out_indices, num_queries);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_expand_topk(cudaStream_t stream,
                                        const int32_t* top_groups,
                                        const int32_t* query_seqlens,
                                        const int32_t* page_table,
                                        int max_pages,
                                        int page_size,
                                        int32_t* out_indices,
                                        int num_queries) {
    return glm53f_kpool_expand_topk_seq(
        stream, top_groups, query_seqlens, nullptr, page_table, max_pages, page_size, out_indices, num_queries);
}
