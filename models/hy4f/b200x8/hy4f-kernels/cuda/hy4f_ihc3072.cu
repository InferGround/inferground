// SPDX-License-Identifier: Apache-2.0
// Hy4f iHC (hidden=3072, mult=4, HC_DIM=12288) pre/post/head kernels, sandwich RMSNorm,
// vectorized attention-gate sigmoid-mul, and GPU SWA window builder.
//
// Exact Hy4-flash math (compiled without --use_fast_math for deterministic FP32 reductions):
//   inv_rms = rsqrt(mean(H_flat^2) + 1e-5)           over 12288 elements
//   pre_w[c]  = sigmoid((dot(H_flat, fn[c]) * inv_rms) * hc_scale[0] + hc_base[c]) + 1e-6
//   post_w[c] = 2.0 * sigmoid((dot(H_flat, fn[4+c]) * inv_rms) * hc_scale[1] + hc_base[4+c]) + 1e-6
//   x_in[d]   = BF16(sum_{c=0..3} pre_w[c] * H[c, d])
//   H'[c, d]  = BF16(H[c, d] + post_w[c] * branch_out[d])
//
// Two-stage fixed split-K (24 slices x 128 dims x 4 channels = 12288):
//   Stage 1 loads each slice's 16 KB [4, 8, 128] hc_fn tile once into shared memory and loops
//   over TILE_M independent tokens with identical per-token reduction order across all batch sizes,
//   guaranteeing bitwise batch invariance while saturating all 148 B200 SMs at small M and
//   cutting redundant L2 hc_fn reads by 16x at large M.
//   Stage 2 deterministically reduces the 24 partial sums and writes vectorized uint4 BF16 outputs.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHidden = 3072;
constexpr int kMult = 4;
constexpr int kHcDim = kHidden * kMult;  // 12288
constexpr int kSlices = 24;
constexpr int kSliceDim = kHidden / kSlices;  // 128
constexpr int kStage1Threads = 128;           // 4 warps
constexpr int kStage2Threads = 384;           // 12 warps (384 * 8 = 3072)
constexpr int kThreads = 256;
constexpr float kRmsEps = 1e-5f;
constexpr float kHcEps = 1e-6f;
constexpr float kHcMag = 2.0f;

struct alignas(16) Bf16Vec8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Deterministic 128-thread (4-warp) inverse RMS over one [3072] BF16 row using 3 uint4 loads/thread.
// Exact same reduction order in both standalone Launch 0 and inline small-M Stage 1.
__device__ __forceinline__ float compute_row_inv_rms_128(
    const __nv_bfloat16* __restrict__ row,
    int tid,
    float* s_warps,
    float eps) {
    const uint4* vrow = reinterpret_cast<const uint4*>(row);
    float sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const uint4 raw = vrow[u * kStage1Threads + tid];
        Bf16Vec8 vec;
        *reinterpret_cast<uint4*>(&vec) = raw;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x = bf16_to_f32(vec.v[j]);
            sq = fmaf(x, x, sq);
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    sq = warp_sum(sq);
    if (lane == 0) s_warps[warp] = sq;
    __syncthreads();
    const float sum = s_warps[0] + s_warps[1] + s_warps[2] + s_warps[3];
    return rsqrtf(sum / float(kHidden) + eps);
}

// Launch 0 for large-M post_pre_norm with sandwich RMSNorm: computes inv_rms[tok] once per token.
__global__ void ihc3072_row_inv_rms_kernel(
    const __nv_bfloat16* __restrict__ branch_out,
    float* __restrict__ inv_rms_out,
    int num_tokens) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float s_warps[4];
    const float inv = compute_row_inv_rms_128(
        branch_out + static_cast<size_t>(tok) * kHidden, tid, s_warps, kRmsEps);
    if (tid == 0) {
        inv_rms_out[tok] = inv;
    }
}

// Stage 1: fixed 24-slice split-K dot product (and optional fused post + sandwich norm update).
// grid = (24, ceil(num_tokens / kTileM)), block = 128 threads.
// Writes partial sums [num_tokens, 24, 9] F32: slot 0 = sum_sq, slots 1..kRowsFn = dot[0..kRowsFn-1].
template <int kTileM, bool kHasBranch, bool kHasSandwich, bool kUsePrecomputedInvRms, int kRowsFn>
__global__ void ihc3072_stage1_kernel(
    __nv_bfloat16* __restrict__ h_streams,           // [T, 4, 3072] BF16 (read-only if !kHasBranch)
    const __nv_bfloat16* __restrict__ branch_out,    // [T, 3072] BF16 or nullptr
    const float* __restrict__ post_w_prev,           // [T, 4] F32 or nullptr
    const __nv_bfloat16* __restrict__ sandwich_w,    // [3072] BF16 or nullptr
    const float* __restrict__ inv_rms_buf,           // [T] F32 or nullptr
    const float* __restrict__ hc_fn,                 // [kRowsFn, 12288] F32
    float* __restrict__ part_buf,                    // [T, 24, 9] F32
    int num_tokens) {
    const int s = blockIdx.x;
    const int tok0 = blockIdx.y * kTileM;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = s * kSliceDim + tid;

    __shared__ float s_fn[kMult][kRowsFn][kSliceDim];
    __shared__ float s_warps[1 + kRowsFn][4];
    __shared__ float s_rms_warps[4];

    // Cooperative float4 load: warp c (0..3) loads channel c across all kRowsFn rows (32 float4 = 128 floats).
    #pragma unroll
    for (int r = 0; r < kRowsFn; ++r) {
        const float4* src4 = reinterpret_cast<const float4*>(
            hc_fn + (static_cast<size_t>(r) * kHcDim + static_cast<size_t>(warp) * kHidden +
                     static_cast<size_t>(s) * kSliceDim));
        float4* dst4 = reinterpret_cast<float4*>(&s_fn[warp][r][0]);
        dst4[lane] = src4[lane];
    }
    float sw = 1.0f;
    if constexpr (kHasSandwich) {
        sw = bf16_to_f32(sandwich_w[d]);
    }
    __syncthreads();

    for (int m = 0; m < kTileM; ++m) {
        const int tok = tok0 + m;
        if (tok >= num_tokens) break;

        float bv = 0.0f;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        if constexpr (kHasBranch) {
            const __nv_bfloat16* b_row = branch_out + static_cast<size_t>(tok) * kHidden;
            bv = bf16_to_f32(b_row[d]);
            if constexpr (kHasSandwich) {
                float b_inv;
                if constexpr (kUsePrecomputedInvRms) {
                    b_inv = inv_rms_buf[tok];
                } else {
                    b_inv = compute_row_inv_rms_128(b_row, tid, s_rms_warps, kRmsEps);
                }
                bv = bf16_to_f32(f32_to_bf16(bv * b_inv * sw));
            }
            const float* pw = post_w_prev + static_cast<size_t>(tok) * kMult;
            p0 = pw[0];
            p1 = pw[1];
            p2 = pw[2];
            p3 = pw[3];
        }

        __nv_bfloat16* h_base = h_streams + static_cast<size_t>(tok) * kHcDim + d;
        float sq = 0.0f;
        float dot[kRowsFn];
        #pragma unroll
        for (int r = 0; r < kRowsFn; ++r) dot[r] = 0.0f;

        const float pw_arr[4] = {p0, p1, p2, p3};
        #pragma unroll
        for (int c = 0; c < kMult; ++c) {
            __nv_bfloat16* hp = h_base + static_cast<size_t>(c) * kHidden;
            float x;
            if constexpr (kHasBranch) {
                const __nv_bfloat16 updated = f32_to_bf16(fmaf(pw_arr[c], bv, bf16_to_f32(*hp)));
                *hp = updated;
                x = bf16_to_f32(updated);
            } else {
                x = bf16_to_f32(*hp);
            }
            sq = fmaf(x, x, sq);
            #pragma unroll
            for (int r = 0; r < kRowsFn; ++r) {
                dot[r] = fmaf(x, s_fn[c][r][tid], dot[r]);
            }
        }

        sq = warp_sum(sq);
        if (lane == 0) s_warps[0][warp] = sq;
        #pragma unroll
        for (int r = 0; r < kRowsFn; ++r) {
            const float dv = warp_sum(dot[r]);
            if (lane == 0) s_warps[1 + r][warp] = dv;
        }
        __syncthreads();

        if (tid < 1 + kRowsFn) {
            const float sum = s_warps[tid][0] + s_warps[tid][1] + s_warps[tid][2] + s_warps[tid][3];
            part_buf[(static_cast<size_t>(tok) * kSlices + static_cast<size_t>(s)) * 9 + tid] = sum;
        }
        if constexpr (kTileM > 1) {
            if (m + 1 < kTileM) {
                __syncthreads();
            }
        }
    }
}

// Stage 2: deterministic reduction over the 24 slices -> pre/post weights -> vectorized uint4
// 4-stream collapse (and optional fused layer RMSNorm).
// grid = num_tokens, block = 384 threads (12 warps, 8 BF16 elements per thread = 3072).
template <bool kApplyLn, bool kHeadOnly>
__global__ void ihc3072_stage2_kernel(
    const __nv_bfloat16* __restrict__ h_streams,     // [T, 4, 3072] BF16
    const float* __restrict__ part_buf,              // [T, 24, 9] F32
    const float* __restrict__ hc_scale,              // [2] (or [1] for head)
    const float* __restrict__ hc_base,               // [8] (or [4] for head)
    const __nv_bfloat16* __restrict__ ln_w,          // [3072] BF16 or nullptr
    __nv_bfloat16* __restrict__ out_buf,             // [T, 3072] BF16
    float* __restrict__ next_post_w_out,             // [T, 4] F32 or nullptr
    int num_tokens,
    float ln_eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    constexpr int kVals = kHeadOnly ? 5 : 9;

    __shared__ float s_sum[9];
    __shared__ float s_pre[kMult];
    __shared__ float s_ln_warps[12];

    if (tid < kVals) {
        const float* pbase = part_buf + static_cast<size_t>(tok) * kSlices * 9 + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < kSlices; ++s) {
            acc += pbase[s * 9];
        }
        s_sum[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float h_inv_rms = rsqrtf(s_sum[0] / float(kHcDim) + kRmsEps);
        const float s0 = hc_scale[0];
        #pragma unroll
        for (int r = 0; r < kMult; ++r) {
            s_pre[r] = sigmoid_f32((s_sum[1 + r] * h_inv_rms) * s0 + hc_base[r]) + kHcEps;
        }
        if constexpr (!kHeadOnly) {
            const float s1 = hc_scale[1];
            float* pout = next_post_w_out + static_cast<size_t>(tok) * kMult;
            #pragma unroll
            for (int r = 0; r < kMult; ++r) {
                pout[r] = kHcMag * sigmoid_f32((s_sum[5 + r] * h_inv_rms) * s1 + hc_base[4 + r]) + kHcEps;
            }
        }
    }
    __syncthreads();

    const float pw0 = s_pre[0];
    const float pw1 = s_pre[1];
    const float pw2 = s_pre[2];
    const float pw3 = s_pre[3];

    const uint4* h0_v = reinterpret_cast<const uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 0) * kHidden);
    const uint4* h1_v = reinterpret_cast<const uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 1) * kHidden);
    const uint4* h2_v = reinterpret_cast<const uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 2) * kHidden);
    const uint4* h3_v = reinterpret_cast<const uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 3) * kHidden);

    Bf16Vec8 v0, v1, v2, v3, outv;
    *reinterpret_cast<uint4*>(&v0) = h0_v[tid];
    *reinterpret_cast<uint4*>(&v1) = h1_v[tid];
    *reinterpret_cast<uint4*>(&v2) = h2_v[tid];
    *reinterpret_cast<uint4*>(&v3) = h3_v[tid];

    if constexpr (!kApplyLn) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = pw0 * bf16_to_f32(v0.v[j]);
            acc = fmaf(pw1, bf16_to_f32(v1.v[j]), acc);
            acc = fmaf(pw2, bf16_to_f32(v2.v[j]), acc);
            acc = fmaf(pw3, bf16_to_f32(v3.v[j]), acc);
            outv.v[j] = f32_to_bf16(acc);
        }
        uint4* dst_v = reinterpret_cast<uint4*>(out_buf + static_cast<size_t>(tok) * kHidden);
        dst_v[tid] = *reinterpret_cast<const uint4*>(&outv);
    } else {
        float cv[8];
        float c_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = pw0 * bf16_to_f32(v0.v[j]);
            acc = fmaf(pw1, bf16_to_f32(v1.v[j]), acc);
            acc = fmaf(pw2, bf16_to_f32(v2.v[j]), acc);
            acc = fmaf(pw3, bf16_to_f32(v3.v[j]), acc);
            const float c_round = bf16_to_f32(f32_to_bf16(acc));
            cv[j] = c_round;
            c_sq = fmaf(c_round, c_round, c_sq);
        }
        const int lane = tid & 31;
        const int warp = tid >> 5;
        c_sq = warp_sum(c_sq);
        if (lane == 0) s_ln_warps[warp] = c_sq;
        __syncthreads();
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) total_sq += s_ln_warps[w];
        const float ln_inv_rms = rsqrtf(total_sq / float(kHidden) + ln_eps);

        Bf16Vec8 lw;
        *reinterpret_cast<uint4*>(&lw) = reinterpret_cast<const uint4*>(ln_w)[tid];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            outv.v[j] = f32_to_bf16(cv[j] * ln_inv_rms * bf16_to_f32(lw.v[j]));
        }
        uint4* dst_v = reinterpret_cast<uint4*>(out_buf + static_cast<size_t>(tok) * kHidden);
        dst_v[tid] = *reinterpret_cast<const uint4*>(&outv);
    }
}

// Vectorized in-place residual update: H[t, c, d] = BF16(H[t, c, d] + post_w[t, c] * branch_out[t, d]).
// Uses 128 threads (4 warps) x 3 uint4 loads/thread = 3072 elements.
__global__ void ihc3072_post_kernel(
    __nv_bfloat16* __restrict__ h_streams,
    const __nv_bfloat16* __restrict__ branch_out,
    const float* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ sandwich_norm_w,
    int num_tokens) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;

    __shared__ float s_warps[4];
    const __nv_bfloat16* b_row = branch_out + static_cast<size_t>(tok) * kHidden;
    const uint4* bv_row = reinterpret_cast<const uint4*>(b_row);

    float inv_rms = 1.0f;
    if (sandwich_norm_w != nullptr) {
        inv_rms = compute_row_inv_rms_128(b_row, tid, s_warps, kRmsEps);
    }

    const float p0 = post_w[static_cast<size_t>(tok) * kMult + 0];
    const float p1 = post_w[static_cast<size_t>(tok) * kMult + 1];
    const float p2 = post_w[static_cast<size_t>(tok) * kMult + 2];
    const float p3 = post_w[static_cast<size_t>(tok) * kMult + 3];

    uint4* h0_v = reinterpret_cast<uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 0) * kHidden);
    uint4* h1_v = reinterpret_cast<uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 1) * kHidden);
    uint4* h2_v = reinterpret_cast<uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 2) * kHidden);
    uint4* h3_v = reinterpret_cast<uint4*>(h_streams + (static_cast<size_t>(tok) * kMult + 3) * kHidden);
    const uint4* sw_v = reinterpret_cast<const uint4*>(sandwich_norm_w);

    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int vidx = u * kStage1Threads + tid;
        Bf16Vec8 bvec, swvec, hv0, hv1, hv2, hv3;
        *reinterpret_cast<uint4*>(&bvec) = bv_row[vidx];
        if (sandwich_norm_w != nullptr) {
            *reinterpret_cast<uint4*>(&swvec) = sw_v[vidx];
        }
        *reinterpret_cast<uint4*>(&hv0) = h0_v[vidx];
        *reinterpret_cast<uint4*>(&hv1) = h1_v[vidx];
        *reinterpret_cast<uint4*>(&hv2) = h2_v[vidx];
        *reinterpret_cast<uint4*>(&hv3) = h3_v[vidx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float bv = bf16_to_f32(bvec.v[j]);
            if (sandwich_norm_w != nullptr) {
                bv = bf16_to_f32(f32_to_bf16(bv * inv_rms * bf16_to_f32(swvec.v[j])));
            }
            hv0.v[j] = f32_to_bf16(fmaf(p0, bv, bf16_to_f32(hv0.v[j])));
            hv1.v[j] = f32_to_bf16(fmaf(p1, bv, bf16_to_f32(hv1.v[j])));
            hv2.v[j] = f32_to_bf16(fmaf(p2, bv, bf16_to_f32(hv2.v[j])));
            hv3.v[j] = f32_to_bf16(fmaf(p3, bv, bf16_to_f32(hv3.v[j])));
        }
        h0_v[vidx] = *reinterpret_cast<const uint4*>(&hv0);
        h1_v[vidx] = *reinterpret_cast<const uint4*>(&hv1);
        h2_v[vidx] = *reinterpret_cast<const uint4*>(&hv2);
        h3_v[vidx] = *reinterpret_cast<const uint4*>(&hv3);
    }
}

// Vectorized standalone sandwich RMSNorm [T, 3072] BF16 -> [T, 3072] BF16 (128 threads, 3 uint4/thread).
__global__ void rmsnorm3072_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_x,
    int num_tokens,
    float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    __shared__ float s_warps[4];
    const __nv_bfloat16* src = in_x + static_cast<size_t>(tok) * kHidden;
    const float inv_rms = compute_row_inv_rms_128(src, tid, s_warps, eps);
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    uint4* dst_v = reinterpret_cast<uint4*>(out_x + static_cast<size_t>(tok) * kHidden);
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int vidx = u * kStage1Threads + tid;
        Bf16Vec8 xv, wv, ov;
        *reinterpret_cast<uint4*>(&xv) = src_v[vidx];
        *reinterpret_cast<uint4*>(&wv) = w_v[vidx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ov.v[j] = f32_to_bf16(bf16_to_f32(xv.v[j]) * inv_rms * bf16_to_f32(wv.v[j]));
        }
        dst_v[vidx] = *reinterpret_cast<const uint4*>(&ov);
    }
}

// Vectorized (uint4, 8 BF16 elements/thread) attention output gate:
// out[i] = BF16(float(x[i]) * sigmoid(float(gate[i]))).
__global__ void sigmoid_mul_bf16_vec8_kernel(
    uint4* __restrict__ out,
    const uint4* __restrict__ x,
    const uint4* __restrict__ gate,
    size_t vec_count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec_count) return;
    Bf16Vec8 xv, gv, ov;
    *reinterpret_cast<uint4*>(&xv) = x[idx];
    *reinterpret_cast<uint4*>(&gv) = gate[idx];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ov.v[j] = f32_to_bf16(bf16_to_f32(xv.v[j]) * sigmoid_f32(bf16_to_f32(gv.v[j])));
    }
    out[idx] = *reinterpret_cast<const uint4*>(&ov);
}

// Scalar fallback for unaligned or non-multiple-of-8 counts.
__global__ void sigmoid_mul_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float xv = bf16_to_f32(x[idx]);
    const float gv = bf16_to_f32(gate[idx]);
    out[idx] = f32_to_bf16(xv * sigmoid_f32(gv));
}

// Build [num_tokens, 512] SWA physical slot indices and [num_tokens] lengths on GPU.
__global__ void build_swa_window_kernel(
    const int32_t* __restrict__ row_desc,
    const uint32_t* __restrict__ flat_blocks,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_lengths,
    int num_tokens) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;  // 0..255
    const int causal = row_desc[tok * 4 + 0];
    const int block_off = row_desc[tok * 4 + 1];
    const int local_loc = row_desc[tok * 4 + 2];
    const int base_page = row_desc[tok * 4 + 3];
    const int win = causal < 512 ? causal : 512;
    const int start = causal - win;
    if (tid == 0) {
        out_lengths[tok] = win;
    }
    int32_t* dst = out_indices + static_cast<size_t>(tok) * 512;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int j = tid + step * 256;
        int32_t phys = -1;
        if (j < win) {
            const int pos = start + j;
            if (block_off >= 0) {
                const uint32_t blk = flat_blocks[block_off + ((pos >> 7) - base_page)];
                phys = static_cast<int32_t>((blk << 7) | static_cast<uint32_t>(pos & 127));
            } else {
                phys = local_loc - (win - 1 - j);
            }
        }
        dst[j] = phys;
    }
}

template <bool kHasBranch, bool kHasSandwich, int kRowsFn>
void launch_stage1_dispatch(
    __nv_bfloat16* h_streams,
    const __nv_bfloat16* branch_out,
    const float* post_w_prev,
    const __nv_bfloat16* sandwich_w,
    float* inv_rms_buf,
    const float* hc_fn,
    float* part_buf,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 32) {
        dim3 grid(kSlices, static_cast<unsigned>(num_tokens));
        ihc3072_stage1_kernel<1, kHasBranch, kHasSandwich, false, kRowsFn>
            <<<grid, kStage1Threads, 0, stream>>>(
                h_streams, branch_out, post_w_prev, sandwich_w, nullptr, hc_fn, part_buf, num_tokens);
    } else if (num_tokens <= 256) {
        if constexpr (kHasBranch && kHasSandwich) {
            ihc3072_row_inv_rms_kernel<<<num_tokens, kStage1Threads, 0, stream>>>(
                branch_out, inv_rms_buf, num_tokens);
        }
        dim3 grid(kSlices, static_cast<unsigned>((num_tokens + 3) / 4));
        ihc3072_stage1_kernel<4, kHasBranch, kHasSandwich, true, kRowsFn>
            <<<grid, kStage1Threads, 0, stream>>>(
                h_streams, branch_out, post_w_prev, sandwich_w, inv_rms_buf, hc_fn, part_buf, num_tokens);
    } else {
        if constexpr (kHasBranch && kHasSandwich) {
            ihc3072_row_inv_rms_kernel<<<num_tokens, kStage1Threads, 0, stream>>>(
                branch_out, inv_rms_buf, num_tokens);
        }
        dim3 grid(kSlices, static_cast<unsigned>((num_tokens + 15) / 16));
        ihc3072_stage1_kernel<16, kHasBranch, kHasSandwich, true, kRowsFn>
            <<<grid, kStage1Threads, 0, stream>>>(
                h_streams, branch_out, post_w_prev, sandwich_w, inv_rms_buf, hc_fn, part_buf, num_tokens);
    }
}

}  // namespace

extern "C" int hy4f_ihc3072_pre(
    const void* h_streams,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    void* x_in,
    float* post_w_out,
    float* part_buf,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    launch_stage1_dispatch<false, false, 8>(
        const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(h_streams)),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        hc_fn,
        part_buf,
        num_tokens,
        stream);
    ihc3072_stage2_kernel<false, false><<<num_tokens, kStage2Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h_streams),
        part_buf,
        hc_scale,
        hc_base,
        nullptr,
        static_cast<__nv_bfloat16*>(x_in),
        post_w_out,
        num_tokens,
        0.0f);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_ihc3072_post(
    void* h_streams,
    const void* branch_out,
    const float* post_w,
    const void* sandwich_norm_w,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    ihc3072_post_kernel<<<num_tokens, kStage1Threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(h_streams),
        static_cast<const __nv_bfloat16*>(branch_out),
        post_w,
        static_cast<const __nv_bfloat16*>(sandwich_norm_w),
        num_tokens);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_ihc3072_head(
    const void* h_streams,
    const float* hc_head_fn,
    const float* hc_head_scale,
    const float* hc_head_base,
    void* out_hidden,
    float* part_buf,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    launch_stage1_dispatch<false, false, 4>(
        const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(h_streams)),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        hc_head_fn,
        part_buf,
        num_tokens,
        stream);
    ihc3072_stage2_kernel<false, true><<<num_tokens, kStage2Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h_streams),
        part_buf,
        hc_head_scale,
        hc_head_base,
        nullptr,
        static_cast<__nv_bfloat16*>(out_hidden),
        nullptr,
        num_tokens,
        0.0f);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_rmsnorm3072_bf16(
    const void* in_x,
    const void* weight,
    void* out_x,
    int num_tokens,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    rmsnorm3072_bf16_kernel<<<num_tokens, kStage1Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_x),
        static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(out_x),
        num_tokens,
        eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_sigmoid_mul_bf16(
    void* out,
    const void* x,
    const void* gate,
    size_t count,
    cudaStream_t stream) {
    if (count == 0) return 0;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gate);
    if ((count & 7u) == 0 && (align_mask & 15u) == 0) {
        const size_t vec_count = count >> 3;
        const unsigned blocks = static_cast<unsigned>((vec_count + kThreads - 1) / kThreads);
        sigmoid_mul_bf16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<uint4*>(out),
            static_cast<const uint4*>(x),
            static_cast<const uint4*>(gate),
            vec_count);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
        sigmoid_mul_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(out),
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const __nv_bfloat16*>(gate),
            count);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_ihc3072_post_pre_norm(
    void* h_streams,
    const void* branch_out,
    const float* post_w_prev,
    const void* sandwich_w,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    const void* ln_w,
    void* out_norm,
    float* next_post_w_out,
    float* part_buf,
    float* inv_rms_buf,
    int num_tokens,
    float ln_eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    if (sandwich_w != nullptr) {
        launch_stage1_dispatch<true, true, 8>(
            static_cast<__nv_bfloat16*>(h_streams),
            static_cast<const __nv_bfloat16*>(branch_out),
            post_w_prev,
            static_cast<const __nv_bfloat16*>(sandwich_w),
            inv_rms_buf,
            next_hc_fn,
            part_buf,
            num_tokens,
            stream);
    } else {
        launch_stage1_dispatch<true, false, 8>(
            static_cast<__nv_bfloat16*>(h_streams),
            static_cast<const __nv_bfloat16*>(branch_out),
            post_w_prev,
            nullptr,
            inv_rms_buf,
            next_hc_fn,
            part_buf,
            num_tokens,
            stream);
    }
    ihc3072_stage2_kernel<true, false><<<num_tokens, kStage2Threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h_streams),
        part_buf,
        next_hc_scale,
        next_hc_base,
        static_cast<const __nv_bfloat16*>(ln_w),
        static_cast<__nv_bfloat16*>(out_norm),
        next_post_w_out,
        num_tokens,
        ln_eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_build_swa_window(
    const int32_t* row_desc,
    const uint32_t* flat_blocks,
    int32_t* out_indices,
    int32_t* out_lengths,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    build_swa_window_kernel<<<num_tokens, kThreads, 0, stream>>>(
        row_desc,
        flat_blocks,
        out_indices,
        out_lengths,
        num_tokens);
    return static_cast<int>(cudaGetLastError());
}
