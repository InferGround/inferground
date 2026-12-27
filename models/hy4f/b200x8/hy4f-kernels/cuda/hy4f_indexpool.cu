// SPDX-License-Identifier: Apache-2.0
// Hy4f Compressed Indexer (IndexPool) CUDA kernels:
//   1. token_key RMSNorm (128-dim BF16)
//   2. FP32 4x gated pooling -> BF16 round -> trailing-64 GPT-J RoPE (pos[4g])
//      -> deinterleave -> normalized FWHT-128 -> pow2 FP8 E4M3 -> 4x dense paged cache
//   3. Query trailing-64 GPT-J RoPE -> deinterleave -> FWHT-128 -> pow2 FP8 (padded 16->32H)
//      + head-weight scaling 1/(32*sqrt(2)) * scale_q
//   4. Strictly-prior Top-511 group selection (ascending) + 4x expand + own-group causal tail -> 2048
//
// Compiled without --use_fast_math for exact FP32 softmax, RoPE, FWHT, and UE8M0 scaling.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kIndexDim = 128;
constexpr int kIndexHeads = 16;
constexpr int kDeepGemmHeads = 32;
constexpr int kGroupSize = 4;
constexpr int kMaxPriorGroups = 511;
constexpr int kTopkTokens = 2048;
constexpr float kInvSqrt128 = 0.08838834764831844f;   // 1 / sqrt(128)
constexpr float kHeadWeightScale = 0.02209708691207961f;  // 1 / (32 * sqrt(2))
constexpr float kFp8Max = 448.0f;
constexpr float kAmaxFloor = 1e-4f;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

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

// 128-point normalized Walsh-Hadamard transform over 128 threads in shared memory.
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

// Apply trailing-64 GPT-J (interleaved) RoPE in FP32, round to BF16, then deinterleave to
// [nope(64), rot_even(32), rot_odd(32)] in `smem[128]`.
// `cos_sin_row` holds 64 floats: cos[0..31], sin[0..31] (standard 32-pair table for rope_dim=64).
__device__ __forceinline__ void apply_trailing64_rope_and_deinterleave(
    float* smem, const float* cos_sin_row, int tid) {
    float val = smem[tid];
    // Round pre-RoPE input to BF16 (already BF16 for Q; rounds pooled K to BF16 as required).
    val = bf16_to_f32(f32_to_bf16(val));
    smem[tid] = val;
    __syncthreads();

    float out = val;
    if (tid >= 64) {
        const int local = tid - 64;
        const int pair_idx = local >> 1;
        const float c = cos_sin_row[pair_idx];
        const float s = cos_sin_row[32 + pair_idx];
        const float x0 = smem[64 + 2 * pair_idx];
        const float x1 = smem[64 + 2 * pair_idx + 1];
        const float r = (local & 1) == 0 ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        out = bf16_to_f32(f32_to_bf16(r));
    }
    __syncthreads();
    // Deinterleave trailing 64 dims: [0..63] stays [0..63], even -> [64..95], odd -> [96..127].
    if (tid < 64) {
        smem[tid] = out;
    } else {
        const int local = tid - 64;
        const int dst = (local & 1) == 0 ? (64 + (local >> 1)) : (96 + (local >> 1));
        smem[dst] = out;
    }
    __syncthreads();
}

__global__ void token_key_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ in_tk,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_tk,
    int num_tokens,
    float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float s_sq[kIndexDim];
    const float x = bf16_to_f32(in_tk[static_cast<size_t>(tok) * kIndexDim + tid]);
    s_sq[tid] = x * x;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_sq[tid] += s_sq[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] / float(kIndexDim) + eps);
    const float w = bf16_to_f32(weight[tid]);
    out_tk[static_cast<size_t>(tok) * kIndexDim + tid] = f32_to_bf16(x * inv_rms * w);
}

// One block (128 threads) per complete 4-token group.
// `group_tk`: [num_groups, 4, 128] BF16 (already token_key_norm'd).
// `w_val`, `w_gate`: [128, 128] F32 (row-major [out, in]).
// `ape`: [4, 128] F32; `key_norm_w`: [128] F32.
// `group_first_pos`: [num_groups] int32 (position of token 4g in the sequence; indexes `cos_sin_table`).
// `cos_sin_table`: [max_pos, 64] F32.
// `dst_group_slots`: [num_groups] int32 (flat physical group slot = page_id * 64 + offset_in_page).
// `k_cache_fp8`: [num_pages, 64, 128] FP8 E4M3 (indexed as slot * 128).
// `k_cache_scale`: [num_pages, 64] F32 (indexed as slot).
__global__ void pool_rope_fwht_fp8_kernel(
    const __nv_bfloat16* __restrict__ group_tk,
    const float* __restrict__ w_val,
    const float* __restrict__ w_gate,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm_w,
    const int32_t* __restrict__ group_first_pos,
    const float* __restrict__ cos_sin_table,
    const int32_t* __restrict__ dst_group_slots,
    __nv_fp8_e4m3* __restrict__ k_cache_fp8,
    float* __restrict__ k_cache_scale,
    int num_groups,
    float eps) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int32_t slot = dst_group_slots[g];
    if (slot < 0) return;
    const int tid = threadIdx.x;  // output channel d in 0..127

    __shared__ float s_tk[kGroupSize][kIndexDim];
    __shared__ float s_vec[kIndexDim];
    __shared__ float s_red[kIndexDim];

    // Load 4 x 128 token keys in FP32.
    const __nv_bfloat16* g_ptr = group_tk + static_cast<size_t>(g) * kGroupSize * kIndexDim;
    for (int r = 0; r < kGroupSize; ++r) {
        s_tk[r][tid] = bf16_to_f32(g_ptr[r * kIndexDim + tid]);
    }
    __syncthreads();

    // Compute V[0..3, tid] and Gate[0..3, tid] in FP32.
    const float* wv_row = w_val + static_cast<size_t>(tid) * kIndexDim;
    const float* wg_row = w_gate + static_cast<size_t>(tid) * kIndexDim;
    float v[kGroupSize] = {0.f, 0.f, 0.f, 0.f};
    float gate[kGroupSize] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kIndexDim; ++k) {
        const float wvk = wv_row[k];
        const float wgk = wg_row[k];
        #pragma unroll
        for (int r = 0; r < kGroupSize; ++r) {
            const float x = s_tk[r][k];
            v[r] = fmaf(x, wvk, v[r]);
            gate[r] = fmaf(x, wgk, gate[r]);
        }
    }
    float max_g = -INFINITY;
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        gate[r] += ape[r * kIndexDim + tid];
        max_g = fmaxf(max_g, gate[r]);
    }
    float sum_e = 0.f;
    float prob[kGroupSize];
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        prob[r] = expf(gate[r] - max_g);
        sum_e += prob[r];
    }
    float pooled = 0.f;
    const float inv_sum = 1.f / sum_e;
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        pooled = fmaf(v[r], prob[r] * inv_sum, pooled);
    }

    // FP32 RMSNorm with key_norm.weight.
    s_red[tid] = pooled * pooled;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / float(kIndexDim) + eps);
    s_vec[tid] = pooled * inv_rms * key_norm_w[tid];
    __syncthreads();

    // Round to BF16, apply trailing-64 GPT-J RoPE at group's first token pos, deinterleave.
    const int32_t pos0 = group_first_pos[g];
    const float* cs = cos_sin_table + static_cast<size_t>(pos0) * 64;
    apply_trailing64_rope_and_deinterleave(s_vec, cs, tid);

    // Normalized FWHT-128.
    fwht_128_smem(s_vec, tid);

    // Row-wise pow2 FP8 E4M3 quantization.
    s_red[tid] = fabsf(s_vec[tid]);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_red[0]);
    const float q_val = fminf(fmaxf(s_vec[tid] / scale, -kFp8Max), kFp8Max);
    {
        k_cache_fp8[static_cast<size_t>(slot) * kIndexDim + tid] = __nv_fp8_e4m3(q_val);
        if (tid == 0) k_cache_scale[slot] = scale;
    }
}

// One block (128 threads) per (token, head) for h in 0..31.
// Heads 0..15: RoPE + deinterleave + FWHT-128 + pow2 FP8 + scaled weight hw * (1/(32*sqrt(2))) * scale_q.
// Heads 16..31: zero-padded for DeepGEMM sm100_paged_mqa_logits (H=32).
__global__ void q_rope_fwht_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,      // [T, 16, 128]
    const __nv_bfloat16* __restrict__ hw_bf16,     // [T, 16]
    const int32_t* __restrict__ positions,          // [T]
    const float* __restrict__ cos_sin_table,        // [max_pos, 64]
    __nv_fp8_e4m3* __restrict__ q_fp8_out,          // [T, 32, 128]
    float* __restrict__ weights_out,                // [T, 32]
    int num_tokens) {
    const int tok = blockIdx.y;
    const int h = blockIdx.x;
    if (tok >= num_tokens || h >= kDeepGemmHeads) return;
    const int tid = threadIdx.x;
    const size_t dst_row = static_cast<size_t>(tok) * kDeepGemmHeads + h;

    if (h >= kIndexHeads) {
        q_fp8_out[dst_row * kIndexDim + tid] = __nv_fp8_e4m3(0.0f);
        if (tid == 0) weights_out[dst_row] = 0.0f;
        return;
    }

    __shared__ float s_vec[kIndexDim];
    __shared__ float s_red[kIndexDim];
    const size_t src_row = static_cast<size_t>(tok) * kIndexHeads + h;
    s_vec[tid] = bf16_to_f32(q_bf16[src_row * kIndexDim + tid]);
    __syncthreads();

    const int32_t pos = positions[tok];
    const float* cs = cos_sin_table + static_cast<size_t>(pos) * 64;
    apply_trailing64_rope_and_deinterleave(s_vec, cs, tid);
    fwht_128_smem(s_vec, tid);

    s_red[tid] = fabsf(s_vec[tid]);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_red[0]);
    const float q_val = fminf(fmaxf(s_vec[tid] / scale, -kFp8Max), kFp8Max);
    q_fp8_out[dst_row * kIndexDim + tid] = __nv_fp8_e4m3(q_val);
    if (tid == 0) {
        const float hw = bf16_to_f32(hw_bf16[src_row]);
        weights_out[dst_row] = hw * kHeadWeightScale * scale;
    }
}

// Helper: map logical token position `p` through per-request KV page table (`page_size = 64`).
__device__ __forceinline__ int32_t map_kv_slot(
    const int32_t* __restrict__ page_table, int page_table_stride, int req_idx, int32_t logical_pos) {
    const int32_t page = logical_pos >> 6;
    const int32_t off = logical_pos & 63;
    return page_table[static_cast<size_t>(req_idx) * page_table_stride + page] * 64 + off;
}

// Deterministic Top-511 strictly-prior group selection + ascending sort + 4x expand + own-group
// causal tail -> [num_tokens, 2048] physical KV slot indices (unused slots = -1).
// One block of 512 threads per query token.
// Uses radix/bitonic-exact deterministic tie-breaking (higher score wins; lower group_id wins tie).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (isnan(f)) f = -INFINITY;
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f to +0.0f for exact equality tie-breaking
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__global__ void select_expand_2048_kernel(
    const float* __restrict__ group_scores,     // [T, score_stride]
    const int32_t* __restrict__ positions,      // [T]
    const int32_t* __restrict__ req_indices,    // [T]
    const int32_t* __restrict__ page_table,     // [num_reqs, page_table_stride]
    int32_t* __restrict__ out_indices,          // [T, 2048]
    int num_tokens,
    int score_stride,
    int page_table_stride) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;  // 0..511
    const int32_t pos = positions[tok];
    const int32_t req = req_indices[tok];
    int32_t* dst = out_indices + static_cast<size_t>(tok) * kTopkTokens;

    // Fast path: full causal prefix fits inside 2048 tokens (pos < 2048).
    if (pos < kTopkTokens) {
        for (int i = tid; i < kTopkTokens; i += 512) {
            dst[i] = (i <= pos) ? map_kv_slot(page_table, page_table_stride, req, i) : -1;
        }
        return;
    }

    const int32_t upper = pos >> 2;  // strictly prior groups: 0 <= g < upper (>= 512 here)
    const float* row = group_scores + static_cast<size_t>(tok) * score_stride;

    // Exact 4-pass 8-bit MSB radix-select over ordered FP32 keys: O(upper) with O(1) barriers
    // regardless of context length (8K..1M), bitwise-identical tie-breaking by (score, -group_id).
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_id[512];
    __shared__ uint32_t s_warp_sums[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_tie_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = kMaxPriorGroups;
        s_gt_cnt = 0u;
        s_tie_cnt = 0u;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t cur_prefix = s_prefix;
        for (int g = tid; g < upper; g += 512) {
            const uint32_t key = float_to_ordered_u32(row[g]);
            if ((key & mask) == cur_prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const uint32_t rem = s_remaining;
            uint32_t acc = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= rem) {
                    s_remaining = rem - acc;
                    s_prefix = cur_prefix | (static_cast<uint32_t>(b) << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const uint32_t ties_needed = s_remaining;
    const uint32_t expected_gt = kMaxPriorGroups - ties_needed;

    // Pass A: collect all strictly-greater groups (unordered; final ascending sort canonicalizes).
    if (expected_gt > 0u) {
        for (int g = tid; g < upper; g += 512) {
            if (float_to_ordered_u32(row[g]) > threshold) {
                const uint32_t slot = atomicAdd(&s_gt_cnt, 1u);
                if (slot < expected_gt) s_id[slot] = g;
            }
        }
    }
    __syncthreads();

    // Pass B: collect the first `ties_needed` lowest group IDs with key == threshold.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int base = 0; base < upper && s_tie_cnt < ties_needed; base += 512) {
        const int g = base + tid;
        const uint32_t is_tie = (g < upper && float_to_ordered_u32(row[g]) == threshold) ? 1u : 0u;
        uint32_t w_inc = is_tie;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += v;
        }
        if (lane == 31) s_warp_sums[warp] = w_inc;
        __syncthreads();

        if (warp == 0) {
            uint32_t b_inc = (lane < 16) ? s_warp_sums[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, b_inc, off);
                if (lane >= off) b_inc += v;
            }
            if (lane < 16) s_warp_sums[lane] = b_inc;
        }
        __syncthreads();

        const uint32_t warp_excl = (warp == 0) ? 0u : s_warp_sums[warp - 1];
        const uint32_t cur_base_ties = s_tie_cnt;
        if (is_tie) {
            const uint32_t tie_idx = cur_base_ties + warp_excl + (w_inc - 1u);
            if (tie_idx < ties_needed) {
                s_id[expected_gt + tie_idx] = g;
            }
        }
        __syncthreads();
        if (tid == 0) s_tie_cnt = cur_base_ties + s_warp_sums[15];
        __syncthreads();
    }

    // Slot 511 is discarded; sort the winning 511 group IDs ascending (slot 511 = INT32_MAX).
    if (tid == kMaxPriorGroups) s_id[tid] = INT32_MAX;
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool asc = ((tid & k) == 0);
                const int32_t a = s_id[tid];
                const int32_t b = s_id[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    s_id[tid] = b;
                    s_id[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    // Expand top-511 prior groups (2044 slots) + unconditional own-group causal tail (1..4 slots).
    if (tid < kMaxPriorGroups) {
        const int32_t g = s_id[tid];
        const int out_base = tid * 4;
        if (g < upper) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                dst[out_base + r] = map_kv_slot(page_table, page_table_stride, req, g * 4 + r);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) dst[out_base + r] = -1;
        }
    } else if (tid == kMaxPriorGroups) {
        const int32_t tail_base = upper * 4;
        const int tail_len = (pos - tail_base) + 1;  // 1..4
        for (int r = 0; r < 4; ++r) {
            dst[kMaxPriorGroups * 4 + r] =
                (r < tail_len) ? map_kv_slot(page_table, page_table_stride, req, tail_base + r) : -1;
        }
    }
}

constexpr size_t kPage32Bytes = 32 * kIndexDim + 32 * sizeof(float);  // 4224 bytes per 128-token arena page
constexpr size_t kPage32ScaleOffset = 32 * kIndexDim;                  // 4096

// Pool 4-token groups reading each member from either current step `norm_tk[idx]` (idx >= 0) or
// persistent circular `tail_ring[-(idx+1)]` (idx < 0), and write directly into DeepGEMM's
// page32 layout: page = dst_slot >> 5, off = dst_slot & 31, 4224 B/page (32x128 FP8 | 32 F32).
__global__ void pool_ring_to_page32_fp8_kernel(
    const __nv_bfloat16* __restrict__ norm_tk,
    const __nv_bfloat16* __restrict__ tail_ring,
    const int32_t* __restrict__ group_src_idx,
    const float* __restrict__ w_val,
    const float* __restrict__ w_gate,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm_w,
    const int32_t* __restrict__ group_first_pos,
    const float* __restrict__ cos_sin_table,
    const int32_t* __restrict__ dst_group_slots,
    uint8_t* __restrict__ k_cache_page32,
    int num_groups,
    float eps) {
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int32_t slot = dst_group_slots[g];
    if (slot < 0) return;
    const int tid = threadIdx.x;

    __shared__ float s_tk[kGroupSize][kIndexDim];
    __shared__ float s_vec[kIndexDim];
    __shared__ float s_red[kIndexDim];

    const int32_t* idx4 = group_src_idx + static_cast<size_t>(g) * kGroupSize;
    for (int r = 0; r < kGroupSize; ++r) {
        const int32_t idx = idx4[r];
        const __nv_bfloat16* src = (idx >= 0)
            ? (norm_tk + static_cast<size_t>(idx) * kIndexDim)
            : (tail_ring + static_cast<size_t>(-(idx + 1)) * kIndexDim);
        s_tk[r][tid] = bf16_to_f32(src[tid]);
    }
    __syncthreads();

    const float* wv_row = w_val + static_cast<size_t>(tid) * kIndexDim;
    const float* wg_row = w_gate + static_cast<size_t>(tid) * kIndexDim;
    float v[kGroupSize] = {0.f, 0.f, 0.f, 0.f};
    float gate[kGroupSize] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < kIndexDim; ++k) {
        const float wvk = wv_row[k];
        const float wgk = wg_row[k];
        #pragma unroll
        for (int r = 0; r < kGroupSize; ++r) {
            const float x = s_tk[r][k];
            v[r] = fmaf(x, wvk, v[r]);
            gate[r] = fmaf(x, wgk, gate[r]);
        }
    }
    float max_g = -INFINITY;
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        gate[r] += ape[r * kIndexDim + tid];
        max_g = fmaxf(max_g, gate[r]);
    }
    float sum_e = 0.f;
    float prob[kGroupSize];
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        prob[r] = expf(gate[r] - max_g);
        sum_e += prob[r];
    }
    float pooled = 0.f;
    const float inv_sum = 1.f / sum_e;
    #pragma unroll
    for (int r = 0; r < kGroupSize; ++r) {
        pooled = fmaf(v[r], prob[r] * inv_sum, pooled);
    }

    s_red[tid] = pooled * pooled;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / float(kIndexDim) + eps);
    s_vec[tid] = pooled * inv_rms * key_norm_w[tid];
    __syncthreads();

    const int32_t pos0 = group_first_pos[g];
    const float* cs = cos_sin_table + static_cast<size_t>(pos0) * 64;
    apply_trailing64_rope_and_deinterleave(s_vec, cs, tid);
    fwht_128_smem(s_vec, tid);

    s_red[tid] = fabsf(s_vec[tid]);
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float scale = ceil_pow2_scale(s_red[0]);
    const float q_val = fminf(fmaxf(s_vec[tid] / scale, -kFp8Max), kFp8Max);
    {
        const size_t page = static_cast<size_t>(slot >> 5);
        const size_t off = static_cast<size_t>(slot & 31);
        uint8_t* page_ptr = k_cache_page32 + page * kPage32Bytes;
        auto* fp8_dst = reinterpret_cast<__nv_fp8_e4m3*>(page_ptr + off * kIndexDim);
        fp8_dst[tid] = __nv_fp8_e4m3(q_val);
        if (tid == 0) {
            auto* scale_dst = reinterpret_cast<float*>(page_ptr + kPage32ScaleOffset);
            scale_dst[off] = scale;
        }
    }
}

__global__ void scatter_tail_bf16_kernel(
    const __nv_bfloat16* __restrict__ norm_tk,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_ring_slots,
    __nv_bfloat16* __restrict__ tail_ring,
    int num_tail) {
    const int i = blockIdx.x;
    if (i >= num_tail) return;
    const int tid = threadIdx.x;
    const int32_t src = src_rows[i];
    const int32_t dst = dst_ring_slots[i];
    if (src >= 0 && dst >= 0) {
        tail_ring[static_cast<size_t>(dst) * kIndexDim + tid] =
            norm_tk[static_cast<size_t>(src) * kIndexDim + tid];
    }
}

__global__ void gather_page_table_kernel(
    const int32_t* __restrict__ seq_pages,
    const int32_t* __restrict__ row_to_seq,
    int32_t* __restrict__ row_pages,
    int num_rows,
    int stride) {
    const int r = blockIdx.x;
    if (r >= num_rows) return;
    const int32_t seq = row_to_seq[r];
    const int32_t* src = seq_pages + static_cast<size_t>(seq) * stride;
    int32_t* dst = row_pages + static_cast<size_t>(r) * stride;
    for (int j = threadIdx.x; j < stride; j += blockDim.x) {
        dst[j] = src[j];
    }
}

}  // namespace

extern "C" int hy4f_indexpool_token_key_norm_bf16(
    const void* in_tk,
    const void* weight,
    void* out_tk,
    int num_tokens,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    token_key_rmsnorm_kernel<<<num_tokens, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_tk),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(out_tk),
        num_tokens,
        eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_pool_rope_fwht_fp8(
    const void* group_tk,
    const float* w_val,
    const float* w_gate,
    const float* ape,
    const float* key_norm_w,
    const int32_t* group_first_pos,
    const float* cos_sin_table,
    const int32_t* dst_group_slots,
    void* k_cache_fp8,
    float* k_cache_scale,
    int num_groups,
    float eps,
    cudaStream_t stream) {
    if (num_groups <= 0) return 0;
    pool_rope_fwht_fp8_kernel<<<num_groups, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(group_tk),
        w_val,
        w_gate,
        ape,
        key_norm_w,
        group_first_pos,
        cos_sin_table,
        dst_group_slots,
        static_cast<__nv_fp8_e4m3*>(k_cache_fp8),
        k_cache_scale,
        num_groups,
        eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_q_rope_fwht_fp8(
    const void* q_bf16,
    const void* hw_bf16,
    const int32_t* positions,
    const float* cos_sin_table,
    void* q_fp8_out,
    float* weights_out,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    dim3 grid(kDeepGemmHeads, static_cast<unsigned>(num_tokens));
    q_rope_fwht_fp8_kernel<<<grid, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(hw_bf16),
        positions,
        cos_sin_table,
        static_cast<__nv_fp8_e4m3*>(q_fp8_out),
        weights_out,
        num_tokens);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_select_expand_2048(
    const float* group_scores,
    const int32_t* positions,
    const int32_t* req_indices,
    const int32_t* page_table,
    int32_t* out_indices,
    int num_tokens,
    int score_stride,
    int page_table_stride,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    select_expand_2048_kernel<<<num_tokens, 512, 0, stream>>>(
        group_scores,
        positions,
        req_indices,
        page_table,
        out_indices,
        num_tokens,
        score_stride,
        page_table_stride);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_pool_ring_to_page32_fp8(
    const void* norm_tk,
    const void* tail_ring,
    const int32_t* group_src_idx,
    const float* w_val,
    const float* w_gate,
    const float* ape,
    const float* key_norm_w,
    const int32_t* group_first_pos,
    const float* cos_sin_table,
    const int32_t* dst_group_slots,
    void* k_cache_page32,
    int num_groups,
    float eps,
    cudaStream_t stream) {
    if (num_groups <= 0) return 0;
    pool_ring_to_page32_fp8_kernel<<<num_groups, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(norm_tk),
        static_cast<const __nv_bfloat16*>(tail_ring),
        group_src_idx,
        w_val,
        w_gate,
        ape,
        key_norm_w,
        group_first_pos,
        cos_sin_table,
        dst_group_slots,
        static_cast<uint8_t*>(k_cache_page32),
        num_groups,
        eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_scatter_tail_bf16(
    const void* norm_tk,
    const int32_t* src_rows,
    const int32_t* dst_ring_slots,
    void* tail_ring,
    int num_tail,
    cudaStream_t stream) {
    if (num_tail <= 0) return 0;
    scatter_tail_bf16_kernel<<<num_tail, kIndexDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(norm_tk),
        src_rows,
        dst_ring_slots,
        static_cast<__nv_bfloat16*>(tail_ring),
        num_tail);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_indexpool_gather_page_table(
    const int32_t* seq_pages,
    const int32_t* row_to_seq,
    int32_t* row_pages,
    int num_rows,
    int stride,
    cudaStream_t stream) {
    if (num_rows <= 0 || stride <= 0) return 0;
    gather_page_table_kernel<<<num_rows, 256, 0, stream>>>(
        seq_pages,
        row_to_seq,
        row_pages,
        num_rows,
        stride);
    return static_cast<int>(cudaGetLastError());
}
