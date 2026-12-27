// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash 4-stream Manifold-Constrained Hyper-Connections (mHC, hidden=4096).
//
// Ported from FlashInfer mhc_pre_big_fuse.cu & mhc_post.cu with a clean C ABI.
// Compiled WITHOUT --use_fast_math for exact FP32 Sinkhorn-Knopp (20 iterations) and rstd.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHc4 = 4;
constexpr int kMixHc4 = kHc4 * (2 + kHc4);  // 24
constexpr int kWarpThreads = 32;
constexpr int kVecWidth = 8;
constexpr float kMhcPostMult = 2.0f;

struct Bf16x8 {
    uint4 raw;
};

__device__ __forceinline__ Bf16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    Bf16x8 v;
    v.raw = *reinterpret_cast<const uint4*>(ptr);
    return v;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const Bf16x8& v) {
    *reinterpret_cast<uint4*>(ptr) = v.raw;
}

__device__ __forceinline__ __nv_bfloat162 bf16x8_get_pair(const Bf16x8& v, int i) {
    const uint32_t bits = (i == 0) ? v.raw.x : ((i == 1) ? v.raw.y : ((i == 2) ? v.raw.z : v.raw.w));
    __nv_bfloat162 out;
    *reinterpret_cast<uint32_t*>(&out) = bits;
    return out;
}

__device__ __forceinline__ void bf16x8_set_pair(Bf16x8& v, int i, __nv_bfloat162 pair) {
    const uint32_t bits = *reinterpret_cast<uint32_t*>(&pair);
    if (i == 0) v.raw.x = bits;
    else if (i == 1) v.raw.y = bits;
    else if (i == 2) v.raw.z = bits;
    else v.raw.w = bits;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int kBlockSize>
__device__ __forceinline__ float block_sum(float v, float* shared) {
    constexpr int kWarps = kBlockSize / kWarpThreads;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = (threadIdx.x < kWarps) ? shared[lane] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float res = shared[0];
    __syncthreads();
    return res;
}

__global__ void hc_expand_4_kernel(const __nv_bfloat16* __restrict__ in_h,
                                   __nv_bfloat16* __restrict__ out_streams,
                                   int num_tokens,
                                   int hidden_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int vec_h = hidden_size / kVecWidth;
    const __nv_bfloat16* src = in_h + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst_base = out_streams + static_cast<size_t>(tok) * kHc4 * hidden_size;
    for (int idx = threadIdx.x; idx < vec_h; idx += blockDim.x) {
        const Bf16x8 v = load_bf16x8(src + idx * kVecWidth);
#pragma unroll
        for (int s = 0; s < kHc4; ++s) {
            store_bf16x8(dst_base + static_cast<size_t>(s) * hidden_size + idx * kVecWidth, v);
        }
    }
}

__global__ void hc_mean_4_kernel(const __nv_bfloat16* __restrict__ in_streams,
                                 __nv_bfloat16* __restrict__ out_h,
                                 int num_tokens,
                                 int hidden_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int vec_h = hidden_size / kVecWidth;
    const __nv_bfloat16* s0 = in_streams + static_cast<size_t>(tok) * kHc4 * hidden_size;
    const __nv_bfloat16* s1 = s0 + hidden_size;
    const __nv_bfloat16* s2 = s1 + hidden_size;
    const __nv_bfloat16* s3 = s2 + hidden_size;
    __nv_bfloat16* dst = out_h + static_cast<size_t>(tok) * hidden_size;

    for (int idx = threadIdx.x; idx < vec_h; idx += blockDim.x) {
        const int off = idx * kVecWidth;
        const Bf16x8 v0 = load_bf16x8(s0 + off);
        const Bf16x8 v1 = load_bf16x8(s1 + off);
        const Bf16x8 v2 = load_bf16x8(s2 + off);
        const Bf16x8 v3 = load_bf16x8(s3 + off);
        Bf16x8 out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(bf16x8_get_pair(v0, p));
            const float2 f1 = __bfloat1622float2(bf16x8_get_pair(v1, p));
            const float2 f2 = __bfloat1622float2(bf16x8_get_pair(v2, p));
            const float2 f3 = __bfloat1622float2(bf16x8_get_pair(v3, p));
            const float2 avg = make_float2(
                0.25f * (f0.x + f1.x + f2.x + f3.x),
                0.25f * (f0.y + f1.y + f2.y + f3.y));
            bf16x8_set_pair(out, p, __float22bfloat162_rn(avg));
        }
        store_bf16x8(dst + off, out);
    }
}

template <int kBlockSize>
__global__ __launch_bounds__(kBlockSize) void mhc_pre_4096_kernel(
    const float* __restrict__ dot_mix,       // [T, 24] F32 = streams_flat @ fn^T
    const __nv_bfloat16* __restrict__ streams, // [T, 4, H] BF16
    const float* __restrict__ hc_scale,      // [3] F32
    const float* __restrict__ hc_base,       // [24] F32
    float* __restrict__ post_mix,            // [T, 4] F32
    float* __restrict__ comb_mix,            // [T, 16] F32
    __nv_bfloat16* __restrict__ collapsed,   // [T, H] BF16
    int num_tokens,
    int hidden_size,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K = kHc4 * hidden_size;
    const __nv_bfloat16* res_tok = streams + static_cast<size_t>(tok) * K;

    __shared__ float s_partials[kBlockSize / kWarpThreads];
    __shared__ float s_pre[kHc4];

    // 1. Exact FP32 sum of squares over flattened 4*H stream vector.
    //    For the standard H=4096, kBlockSize=256 fast path, cache all 8 Bf16x8 vectors
    //    (2 slices x 4 streams) in registers to eliminate the second HBM pass in step 3
    //    while preserving the exact bitwise FP32 summation order.
    const bool reg_cached = (hidden_size == 4096 && kBlockSize == 256);
    Bf16x8 cache0[kHc4];
    Bf16x8 cache1[kHc4];
    float sq = 0.0f;
    if (reg_cached) {
        const int h0 = tid * kVecWidth;
        const int h1 = h0 + 2048;
#pragma unroll
        for (int s = 0; s < kHc4; ++s) {
            const Bf16x8 v0 = load_bf16x8(res_tok + static_cast<size_t>(s) * 4096 + h0);
            const Bf16x8 v1 = load_bf16x8(res_tok + static_cast<size_t>(s) * 4096 + h1);
            cache0[s] = v0;
            cache1[s] = v1;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bf16x8_get_pair(v0, p));
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bf16x8_get_pair(v1, p));
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
        }
    } else {
        for (int idx = tid * kVecWidth; idx < K; idx += kBlockSize * kVecWidth) {
            const Bf16x8 raw = load_bf16x8(res_tok + idx);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = __bfloat1622float2(bf16x8_get_pair(raw, p));
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
        }
    }
    const float sq_total = block_sum<kBlockSize>(sq, s_partials);

    // 2. Warp 0, lanes 0..3 compute pre, post, and 20-iter Sinkhorn-Knopp comb matrix.
    if (warp == 0 && lane < kHc4) {
        const float rstd = rsqrtf(sq_total / static_cast<float>(K) + rms_eps);
        const float* y_row = dot_mix + static_cast<size_t>(tok) * kMixHc4;
        const float s_pre_val = hc_scale[0];
        const float s_post_val = hc_scale[1];
        const float s_comb_val = hc_scale[2];

        const float pre_logit = y_row[lane] * rstd * s_pre_val + hc_base[lane];
        s_pre[lane] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;

        const float post_logit = y_row[kHc4 + lane] * rstd * s_post_val + hc_base[kHc4 + lane];
        post_mix[static_cast<size_t>(tok) * kHc4 + lane] =
            (1.0f / (1.0f + expf(-post_logit))) * kMhcPostMult;

        float cm[kHc4];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            cm[k] = y_row[2 * kHc4 + lane * kHc4 + k] * rstd * s_comb_val +
                    hc_base[2 * kHc4 + lane * kHc4 + k];
        }
        constexpr unsigned kMask = 0xfu;
        const float rmax = fmaxf(fmaxf(cm[0], cm[1]), fmaxf(cm[2], cm[3]));
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = expf(cm[k] - rmax);
        float rsum = cm[0] + cm[1] + cm[2] + cm[3];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = cm[k] / rsum + hc_eps;

        // First column normalization after softmax+eps.
#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            float csum = cm[k];
            csum += __shfl_xor_sync(kMask, csum, 1);
            csum += __shfl_xor_sync(kMask, csum, 2);
            cm[k] /= (csum + hc_eps);
        }
        // Remaining (sinkhorn_iters - 1) full row + column normalizations.
        for (int it = 1; it < sinkhorn_iters; ++it) {
            const float inv_rsum = 1.0f / (cm[0] + cm[1] + cm[2] + cm[3] + hc_eps);
#pragma unroll
            for (int k = 0; k < kHc4; ++k) cm[k] *= inv_rsum;
#pragma unroll
            for (int k = 0; k < kHc4; ++k) {
                float csum = cm[k];
                csum += __shfl_xor_sync(kMask, csum, 1);
                csum += __shfl_xor_sync(kMask, csum, 2);
                cm[k] /= (csum + hc_eps);
            }
        }
        float* c_dst = comb_mix + static_cast<size_t>(tok) * kHc4 * kHc4;
#pragma unroll
        for (int k = 0; k < kHc4; ++k) c_dst[lane * kHc4 + k] = cm[k];
    }
    __syncthreads();

    // 3. Collapse 4 streams into [T, H] BF16 using s_pre[0..3].
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    __nv_bfloat16* out_tok = collapsed + static_cast<size_t>(tok) * hidden_size;
    auto emit_collapsed = [&](int h, const Bf16x8& r0, const Bf16x8& r1, const Bf16x8& r2, const Bf16x8& r3) {
        Bf16x8 out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(bf16x8_get_pair(r0, p));
            const float2 f1 = __bfloat1622float2(bf16x8_get_pair(r1, p));
            const float2 f2 = __bfloat1622float2(bf16x8_get_pair(r2, p));
            const float2 f3 = __bfloat1622float2(bf16x8_get_pair(r3, p));
            float2 acc;
            acc.x = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
            acc.y = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
            bf16x8_set_pair(out, p, __float22bfloat162_rn(acc));
        }
        store_bf16x8(out_tok + h, out);
    };
    if (reg_cached) {
        const int h0 = tid * kVecWidth;
        emit_collapsed(h0, cache0[0], cache0[1], cache0[2], cache0[3]);
        emit_collapsed(h0 + 2048, cache1[0], cache1[1], cache1[2], cache1[3]);
    } else {
        for (int h = tid * kVecWidth; h < hidden_size; h += kBlockSize * kVecWidth) {
            emit_collapsed(
                h,
                load_bf16x8(res_tok + 0 * hidden_size + h),
                load_bf16x8(res_tok + 1 * hidden_size + h),
                load_bf16x8(res_tok + 2 * hidden_size + h),
                load_bf16x8(res_tok + 3 * hidden_size + h));
        }
    }
}

// Fused mHC pre-sublayer for decode/verify (H=4096, rows <= 128):
// Computes dot_mix[24] = streams @ hc_fn^T, RMS norm, 20-iter Sinkhorn-Knopp, and collapsed [T, 4096]
// in ONE launch from a single register-cached read of streams (eliminates 90 tiny GEMM launches/step).
__global__ __launch_bounds__(256) void mhc_pre_fused_4096_kernel(
    const __nv_bfloat16* __restrict__ hc_fn,     // [24, 16384] BF16
    const __nv_bfloat16* __restrict__ streams,   // [T, 4, 4096] BF16
    const float* __restrict__ hc_scale,          // [3] F32
    const float* __restrict__ hc_base,           // [24] F32
    float* __restrict__ post_mix,                // [T, 4] F32
    float* __restrict__ comb_mix,                // [T, 16] F32
    __nv_bfloat16* __restrict__ collapsed,       // [T, 4096] BF16
    int num_tokens,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kHidden = 4096;
    constexpr int kFlat = kHc4 * kHidden;  // 16384
    const __nv_bfloat16* res_tok = streams + static_cast<size_t>(tok) * kFlat;

    __shared__ float s_partials[8];
    __shared__ float s_dot_warps[kMixHc4][8];
    __shared__ float s_dot[kMixHc4];
    __shared__ float s_pre[kHc4];

    // 1. Single coalesced read of streams[tok] into registers + exact FP32 sum of squares.
    const int h0 = tid * kVecWidth;
    const int h1 = h0 + 2048;
    Bf16x8 cache0[kHc4];
    Bf16x8 cache1[kHc4];
    float sq = 0.0f;
#pragma unroll
    for (int s = 0; s < kHc4; ++s) {
        const Bf16x8 v0 = load_bf16x8(res_tok + static_cast<size_t>(s) * kHidden + h0);
        const Bf16x8 v1 = load_bf16x8(res_tok + static_cast<size_t>(s) * kHidden + h1);
        cache0[s] = v0;
        cache1[s] = v1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bf16x8_get_pair(v0, p));
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bf16x8_get_pair(v1, p));
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    const float sq_warp = warp_sum(sq);
    if (lane == 0) s_partials[warp] = sq_warp;

    // 2. Compute dot_mix[0..23] = streams[tok] @ hc_fn^T against register-cached streams (4 rows at a time).
    for (int jb = 0; jb < kMixHc4; jb += 4) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const __nv_bfloat16* w0 = hc_fn + static_cast<size_t>(jb + 0) * kFlat;
        const __nv_bfloat16* w1 = hc_fn + static_cast<size_t>(jb + 1) * kFlat;
        const __nv_bfloat16* w2 = hc_fn + static_cast<size_t>(jb + 2) * kFlat;
        const __nv_bfloat16* w3 = hc_fn + static_cast<size_t>(jb + 3) * kFlat;
#pragma unroll
        for (int s = 0; s < kHc4; ++s) {
            const size_t base0 = static_cast<size_t>(s) * kHidden + h0;
            const size_t base1 = static_cast<size_t>(s) * kHidden + h1;
            const Bf16x8 x0 = cache0[s];
            const Bf16x8 x1 = cache1[s];
            auto dot_vec = [](const Bf16x8& x, const Bf16x8& w, float& acc) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 fx = __bfloat1622float2(bf16x8_get_pair(x, p));
                    const float2 fw = __bfloat1622float2(bf16x8_get_pair(w, p));
                    acc = fmaf(fx.x, fw.x, acc);
                    acc = fmaf(fx.y, fw.y, acc);
                }
            };
            dot_vec(x0, load_bf16x8(w0 + base0), acc0);
            dot_vec(x1, load_bf16x8(w0 + base1), acc0);
            dot_vec(x0, load_bf16x8(w1 + base0), acc1);
            dot_vec(x1, load_bf16x8(w1 + base1), acc1);
            dot_vec(x0, load_bf16x8(w2 + base0), acc2);
            dot_vec(x1, load_bf16x8(w2 + base1), acc2);
            dot_vec(x0, load_bf16x8(w3 + base0), acc3);
            dot_vec(x1, load_bf16x8(w3 + base1), acc3);
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        acc2 = warp_sum(acc2);
        acc3 = warp_sum(acc3);
        if (lane == 0) {
            s_dot_warps[jb + 0][warp] = acc0;
            s_dot_warps[jb + 1][warp] = acc1;
            s_dot_warps[jb + 2][warp] = acc2;
            s_dot_warps[jb + 3][warp] = acc3;
        }
    }
    __syncthreads();

    // Reduce 8 warp partials for sq_total (tid=24) and s_dot[0..23] (tid=0..23) in warp 0.
    if (warp == 0) {
        if (lane < kMixHc4) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_dot_warps[lane][w];
            s_dot[lane] = sum;
        } else if (lane == kMixHc4) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_partials[w];
            s_partials[0] = sum;
        }
    }
    __syncthreads();

    // 3. Warp 0, lanes 0..3 compute pre, post, and 20-iter Sinkhorn-Knopp comb matrix.
    if (warp == 0 && lane < kHc4) {
        const float rstd = rsqrtf(s_partials[0] / static_cast<float>(kFlat) + rms_eps);
        const float s_pre_val = hc_scale[0];
        const float s_post_val = hc_scale[1];
        const float s_comb_val = hc_scale[2];

        const float pre_logit = s_dot[lane] * rstd * s_pre_val + hc_base[lane];
        s_pre[lane] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;

        const float post_logit = s_dot[kHc4 + lane] * rstd * s_post_val + hc_base[kHc4 + lane];
        post_mix[static_cast<size_t>(tok) * kHc4 + lane] =
            (1.0f / (1.0f + expf(-post_logit))) * kMhcPostMult;

        float cm[kHc4];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            cm[k] = s_dot[2 * kHc4 + lane * kHc4 + k] * rstd * s_comb_val +
                    hc_base[2 * kHc4 + lane * kHc4 + k];
        }
        constexpr unsigned kMask = 0xfu;
        const float rmax = fmaxf(fmaxf(cm[0], cm[1]), fmaxf(cm[2], cm[3]));
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = expf(cm[k] - rmax);
        float rsum = cm[0] + cm[1] + cm[2] + cm[3];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = cm[k] / rsum + hc_eps;

#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            float csum = cm[k];
            csum += __shfl_xor_sync(kMask, csum, 1);
            csum += __shfl_xor_sync(kMask, csum, 2);
            cm[k] /= (csum + hc_eps);
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            const float inv_rsum = 1.0f / (cm[0] + cm[1] + cm[2] + cm[3] + hc_eps);
#pragma unroll
            for (int k = 0; k < kHc4; ++k) cm[k] *= inv_rsum;
#pragma unroll
            for (int k = 0; k < kHc4; ++k) {
                float csum = cm[k];
                csum += __shfl_xor_sync(kMask, csum, 1);
                csum += __shfl_xor_sync(kMask, csum, 2);
                cm[k] /= (csum + hc_eps);
            }
        }
        float* c_dst = comb_mix + static_cast<size_t>(tok) * kHc4 * kHc4;
#pragma unroll
        for (int k = 0; k < kHc4; ++k) c_dst[lane * kHc4 + k] = cm[k];
    }
    __syncthreads();

    // 4. Collapse 4 streams into [T, 4096] BF16 using s_pre[0..3] from registers.
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    __nv_bfloat16* out_tok = collapsed + static_cast<size_t>(tok) * kHidden;
    auto emit_collapsed = [&](int h, const Bf16x8& r0, const Bf16x8& r1, const Bf16x8& r2, const Bf16x8& r3) {
        Bf16x8 out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(bf16x8_get_pair(r0, p));
            const float2 f1 = __bfloat1622float2(bf16x8_get_pair(r1, p));
            const float2 f2 = __bfloat1622float2(bf16x8_get_pair(r2, p));
            const float2 f3 = __bfloat1622float2(bf16x8_get_pair(r3, p));
            float2 acc;
            acc.x = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
            acc.y = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
            bf16x8_set_pair(out, p, __float22bfloat162_rn(acc));
        }
        store_bf16x8(out_tok + h, out);
    };
    emit_collapsed(h0, cache0[0], cache0[1], cache0[2], cache0[3]);
    emit_collapsed(h1, cache1[0], cache1[1], cache1[2], cache1[3]);
}

__global__ __launch_bounds__(256) void mhc_post_4096_kernel(
    const __nv_bfloat16* __restrict__ block_out,   // [T, H] BF16
    const __nv_bfloat16* __restrict__ in_streams,  // [T, 4, H] BF16
    const float* __restrict__ post_mix,            // [T, 4] F32
    const float* __restrict__ comb_mix,            // [T, 16] F32
    __nv_bfloat16* __restrict__ out_streams,       // [T, 4, H] BF16 (may alias in_streams)
    int num_tokens,
    int hidden_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int slice_id = blockIdx.y;
    const int num_slices = gridDim.y;
    const int slice_elems = hidden_size / num_slices;
    const int h_start = slice_id * slice_elems;
    const int h_end = h_start + slice_elems;

    const float* pm = post_mix + static_cast<size_t>(tok) * kHc4;
    const float* cm = comb_mix + static_cast<size_t>(tok) * kHc4 * kHc4;
    const float post0 = pm[0], post1 = pm[1], post2 = pm[2], post3 = pm[3];
    // comb[j, i] maps input stream j -> output stream i (matches comb.T @ x).
    const float c00 = cm[0], c01 = cm[1], c02 = cm[2], c03 = cm[3];
    const float c10 = cm[4], c11 = cm[5], c12 = cm[6], c13 = cm[7];
    const float c20 = cm[8], c21 = cm[9], c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    const __nv_bfloat16* x_tok = block_out + static_cast<size_t>(tok) * hidden_size;
    const __nv_bfloat16* r_tok = in_streams + static_cast<size_t>(tok) * kHc4 * hidden_size;
    __nv_bfloat16* o_tok = out_streams + static_cast<size_t>(tok) * kHc4 * hidden_size;

    for (int h = h_start + threadIdx.x * kVecWidth; h < h_end; h += blockDim.x * kVecWidth) {
        const Bf16x8 xv = load_bf16x8(x_tok + h);
        const Bf16x8 r0 = load_bf16x8(r_tok + 0 * hidden_size + h);
        const Bf16x8 r1 = load_bf16x8(r_tok + 1 * hidden_size + h);
        const Bf16x8 r2 = load_bf16x8(r_tok + 2 * hidden_size + h);
        const Bf16x8 r3 = load_bf16x8(r_tok + 3 * hidden_size + h);

        Bf16x8 y0, y1, y2, y3;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf = __bfloat1622float2(bf16x8_get_pair(xv, p));
            const float2 f0 = __bfloat1622float2(bf16x8_get_pair(r0, p));
            const float2 f1 = __bfloat1622float2(bf16x8_get_pair(r1, p));
            const float2 f2 = __bfloat1622float2(bf16x8_get_pair(r2, p));
            const float2 f3 = __bfloat1622float2(bf16x8_get_pair(r3, p));

            auto mix_pair = [&](float post, float m0, float m1, float m2, float m3) -> __nv_bfloat162 {
                float ax = fmaf(f3.x, m3, fmaf(f2.x, m2, fmaf(f1.x, m1, fmaf(f0.x, m0, xf.x * post))));
                float ay = fmaf(f3.y, m3, fmaf(f2.y, m2, fmaf(f1.y, m1, fmaf(f0.y, m0, xf.y * post))));
                return __float22bfloat162_rn(make_float2(ax, ay));
            };
            bf16x8_set_pair(y0, p, mix_pair(post0, c00, c10, c20, c30));
            bf16x8_set_pair(y1, p, mix_pair(post1, c01, c11, c21, c31));
            bf16x8_set_pair(y2, p, mix_pair(post2, c02, c12, c22, c32));
            bf16x8_set_pair(y3, p, mix_pair(post3, c03, c13, c23, c33));
        }
        store_bf16x8(o_tok + 0 * hidden_size + h, y0);
        store_bf16x8(o_tok + 1 * hidden_size + h, y1);
        store_bf16x8(o_tok + 2 * hidden_size + h, y2);
        store_bf16x8(o_tok + 3 * hidden_size + h, y3);
    }
}

// Fused mHC pre-sublayer + RMSNorm (H=4096): eliminates collapsed [T, 4096] HBM round-trip
// and 90 separate RMSNorm kernel launches per forward pass while preserving exact per-token numerics.
__global__ __launch_bounds__(256) void mhc_pre_rmsnorm_4096_kernel(
    const float* __restrict__ dot_mix,         // [T, 24] F32 = streams_flat @ fn^T
    const __nv_bfloat16* __restrict__ streams, // [T, 4, 4096] BF16
    const float* __restrict__ hc_scale,        // [3] F32
    const float* __restrict__ hc_base,         // [24] F32
    const __nv_bfloat16* __restrict__ norm_w,  // [4096] BF16
    float* __restrict__ post_mix,              // [T, 4] F32
    float* __restrict__ comb_mix,              // [T, 16] F32
    __nv_bfloat16* __restrict__ normed,        // [T, 4096] BF16
    int num_tokens,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kHidden = 4096;
    constexpr int kFlat = kHc4 * kHidden;
    const __nv_bfloat16* res_tok = streams + static_cast<size_t>(tok) * kFlat;

    __shared__ float s_partials[8];
    __shared__ float s_pre[kHc4];

    const int h0 = tid * kVecWidth;
    const int h1 = h0 + 2048;
    Bf16x8 cache0[kHc4];
    Bf16x8 cache1[kHc4];
    float sq = 0.0f;
#pragma unroll
    for (int s = 0; s < kHc4; ++s) {
        const Bf16x8 v0 = load_bf16x8(res_tok + static_cast<size_t>(s) * kHidden + h0);
        const Bf16x8 v1 = load_bf16x8(res_tok + static_cast<size_t>(s) * kHidden + h1);
        cache0[s] = v0;
        cache1[s] = v1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bf16x8_get_pair(v0, p));
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bf16x8_get_pair(v1, p));
            sq = fmaf(f.x, f.x, sq);
            sq = fmaf(f.y, f.y, sq);
        }
    }
    const float sq_total = block_sum<256>(sq, s_partials);

    if (warp == 0 && lane < kHc4) {
        const float rstd = rsqrtf(sq_total / static_cast<float>(kFlat) + rms_eps);
        const float* y_row = dot_mix + static_cast<size_t>(tok) * kMixHc4;
        const float s_pre_val = hc_scale[0];
        const float s_post_val = hc_scale[1];
        const float s_comb_val = hc_scale[2];

        const float pre_logit = y_row[lane] * rstd * s_pre_val + hc_base[lane];
        s_pre[lane] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;

        const float post_logit = y_row[kHc4 + lane] * rstd * s_post_val + hc_base[kHc4 + lane];
        post_mix[static_cast<size_t>(tok) * kHc4 + lane] =
            (1.0f / (1.0f + expf(-post_logit))) * kMhcPostMult;

        float cm[kHc4];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            cm[k] = y_row[2 * kHc4 + lane * kHc4 + k] * rstd * s_comb_val +
                    hc_base[2 * kHc4 + lane * kHc4 + k];
        }
        constexpr unsigned kMask = 0xfu;
        const float rmax = fmaxf(fmaxf(cm[0], cm[1]), fmaxf(cm[2], cm[3]));
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = expf(cm[k] - rmax);
        float rsum = cm[0] + cm[1] + cm[2] + cm[3];
#pragma unroll
        for (int k = 0; k < kHc4; ++k) cm[k] = cm[k] / rsum + hc_eps;
#pragma unroll
        for (int k = 0; k < kHc4; ++k) {
            float csum = cm[k];
            csum += __shfl_xor_sync(kMask, csum, 1);
            csum += __shfl_xor_sync(kMask, csum, 2);
            cm[k] /= (csum + hc_eps);
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            const float inv_rsum = 1.0f / (cm[0] + cm[1] + cm[2] + cm[3] + hc_eps);
#pragma unroll
            for (int k = 0; k < kHc4; ++k) cm[k] *= inv_rsum;
#pragma unroll
            for (int k = 0; k < kHc4; ++k) {
                float csum = cm[k];
                csum += __shfl_xor_sync(kMask, csum, 1);
                csum += __shfl_xor_sync(kMask, csum, 2);
                cm[k] /= (csum + hc_eps);
            }
        }
        float* c_dst = comb_mix + static_cast<size_t>(tok) * kHc4 * kHc4;
#pragma unroll
        for (int k = 0; k < kHc4; ++k) c_dst[lane * kHc4 + k] = cm[k];
    }
    __syncthreads();

    // 3. Collapse 4 streams in registers (reusing cache0[0]/cache1[0] to keep REG <= 80 -> 3 CTAs/SM!) + exact RMSNorm.
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    Bf16x8 col0_p, col1_p;
    float sq_c = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f0 = __bfloat1622float2(bf16x8_get_pair(cache0[0], p));
        const float2 f1 = __bfloat1622float2(bf16x8_get_pair(cache0[1], p));
        const float2 f2 = __bfloat1622float2(bf16x8_get_pair(cache0[2], p));
        const float2 f3 = __bfloat1622float2(bf16x8_get_pair(cache0[3], p));
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(
            fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x))),
            fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)))));
        bf16x8_set_pair(col0_p, p, h);
        const float2 acc = __bfloat1622float2(h);
        sq_c = fmaf(acc.x, acc.x, sq_c);
        sq_c = fmaf(acc.y, acc.y, sq_c);
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f0 = __bfloat1622float2(bf16x8_get_pair(cache1[0], p));
        const float2 f1 = __bfloat1622float2(bf16x8_get_pair(cache1[1], p));
        const float2 f2 = __bfloat1622float2(bf16x8_get_pair(cache1[2], p));
        const float2 f3 = __bfloat1622float2(bf16x8_get_pair(cache1[3], p));
        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(
            fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x))),
            fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)))));
        bf16x8_set_pair(col1_p, p, h);
        const float2 acc = __bfloat1622float2(h);
        sq_c = fmaf(acc.x, acc.x, sq_c);
        sq_c = fmaf(acc.y, acc.y, sq_c);
    }
    const float rstd_c = rsqrtf(block_sum<256>(sq_c, s_partials) / static_cast<float>(kHidden) + rms_eps);

    const Bf16x8 nw0 = load_bf16x8(norm_w + h0);
    const Bf16x8 nw1 = load_bf16x8(norm_w + h1);
    Bf16x8 out0, out1;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 c = __bfloat1622float2(bf16x8_get_pair(col0_p, p));
        const float2 w = __bfloat1622float2(bf16x8_get_pair(nw0, p));
        bf16x8_set_pair(out0, p, __float22bfloat162_rn(make_float2(c.x * rstd_c * w.x, c.y * rstd_c * w.y)));
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 c = __bfloat1622float2(bf16x8_get_pair(col1_p, p));
        const float2 w = __bfloat1622float2(bf16x8_get_pair(nw1, p));
        bf16x8_set_pair(out1, p, __float22bfloat162_rn(make_float2(c.x * rstd_c * w.x, c.y * rstd_c * w.y)));
    }
    __nv_bfloat16* dst_tok = normed + static_cast<size_t>(tok) * kHidden;
    store_bf16x8(dst_tok + h0, out0);
    store_bf16x8(dst_tok + h1, out1);
}

__device__ __forceinline__ void mhc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM100 Tensor-Core Split-K mHC dot_mix[T, 24] + sq_total (col 24) for ALL T (1..5760).
// kSplitK = 64 (T <= 16, 64 hidden/CTA), 32 (16 < T <= 128, 128 hidden/CTA), 8 (T > 128, 512 hidden/CTA).
// Writes dot_partial[(tok * 25 + m) * kSplitK + k_slice] where m=0..23 is dot_mix and m=24 is sum(x^2).
constexpr int kMixSqCols = kMixHc4 + 1;  // 25

template <int kSplitK>
__global__ __launch_bounds__(256) void mhc_dot_sq_tc_4096_kernel(
    const __nv_bfloat16* __restrict__ hc_fn,    // [24, 4, 4096] BF16
    const __nv_bfloat16* __restrict__ streams,  // [T, 4, 4096] BF16
    float* __restrict__ dot_partial,            // [T, 25, kSplitK] F32
    int num_tokens) {
    constexpr int kHidden = 4096;
    constexpr int kFlat = kHc4 * kHidden;
    constexpr int kSliceH = kHidden / kSplitK;  // 64, 128, or 512
    constexpr int kSubIters = (kSliceH >= 128) ? (kSliceH / 128) : 1;
    constexpr int kTileH = (kSliceH >= 128) ? 128 : 64;
    constexpr int kTilePairs = kTileH / 2;      // 64 or 32
    constexpr int kRowStride = kHc4 * kTilePairs + 4;  // 260 or 132

    const int t_base = static_cast<int>(blockIdx.x) * 16;
    const int k_slice = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ union {
        uint32_t a[16][kRowStride];
        float c[8][16][kMixHc4];
    } smem;

    const int s_w = warp >> 1;
    const int h_off = (warp & 1) * (kTileH / 2);
    const int pair_base = s_w * kTilePairs + (warp & 1) * (kTilePairs / 2);
    constexpr int kKSteps = (kTileH / 2) / 16;  // 4 for kTileH=128, 2 for kTileH=64

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float sq_acc = 0.0f;

    const int threads_per_tok = kTileH / kVecWidth;  // 16 for 128, 8 for 64
    const int active_ld = 16 * threads_per_tok;      // 256 for 128, 128 for 64
    const int t_local = tid / threads_per_tok;
    const int h_lane = tid - t_local * threads_per_tok;
    const int h8 = h_lane * kVecWidth;
    const int pair4 = h_lane * 4;

    for (int sub = 0; sub < kSubIters; ++sub) {
        const int h_base = k_slice * kSliceH + sub * kTileH;
        if (tid < active_ld) {
            const int t = t_base + t_local;
            if (t < num_tokens) {
                const __nv_bfloat16* s_tok = streams + static_cast<size_t>(t) * kFlat + h_base + h8;
#pragma unroll
                for (int s = 0; s < kHc4; ++s) {
                    const Bf16x8 v = load_bf16x8(s_tok + static_cast<size_t>(s) * kHidden);
                    smem.a[t_local][s * kTilePairs + pair4 + 0] = v.raw.x;
                    smem.a[t_local][s * kTilePairs + pair4 + 1] = v.raw.y;
                    smem.a[t_local][s * kTilePairs + pair4 + 2] = v.raw.z;
                    smem.a[t_local][s * kTilePairs + pair4 + 3] = v.raw.w;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f = __bfloat1622float2(bf16x8_get_pair(v, p));
                        sq_acc = fmaf(f.x, f.x, sq_acc);
                        sq_acc = fmaf(f.y, f.y, sq_acc);
                    }
                }
            } else {
#pragma unroll
                for (int s = 0; s < kHc4; ++s) {
                    smem.a[t_local][s * kTilePairs + pair4 + 0] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 1] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 2] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 3] = 0u;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const int kp = pair_base + kk * 8 + t4;
            const uint32_t a0 = smem.a[grp][kp];
            const uint32_t a1 = smem.a[grp + 8][kp];
            const uint32_t a2 = smem.a[grp][kp + 4];
            const uint32_t a3 = smem.a[grp + 8][kp + 4];
            const size_t w_off = static_cast<size_t>(s_w) * kHidden + h_base + h_off + kk * 16;
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(hc_fn + static_cast<size_t>(0 + grp) * kFlat + w_off);
            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(hc_fn + static_cast<size_t>(8 + grp) * kFlat + w_off);
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(hc_fn + static_cast<size_t>(16 + grp) * kFlat + w_off);
            mhc_mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, w0[t4], w0[t4 + 4]);
            mhc_mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, w1[t4], w1[t4 + 4]);
            mhc_mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, w2[t4], w2[t4 + 4]);
        }
        __syncthreads();
    }

    // Reduce per-token sq_acc within threads_per_tok lanes (8 or 16) and write col 24.
    if (tid < active_ld) {
        if constexpr (threads_per_tok == 16) {
            sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 8);
        }
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
        if (h_lane == 0) {
            const int tok = t_base + t_local;
            if (tok < num_tokens) {
                dot_partial[(static_cast<size_t>(tok) * kMixSqCols + kMixHc4) * kSplitK + k_slice] = sq_acc;
            }
        }
    }

    const int col0 = t4 * 2;
    smem.c[warp][grp][col0] = d00;          smem.c[warp][grp][col0 + 1] = d01;
    smem.c[warp][grp + 8][col0] = d02;      smem.c[warp][grp + 8][col0 + 1] = d03;
    smem.c[warp][grp][8 + col0] = d10;      smem.c[warp][grp][8 + col0 + 1] = d11;
    smem.c[warp][grp + 8][8 + col0] = d12;  smem.c[warp][grp + 8][8 + col0 + 1] = d13;
    smem.c[warp][grp][16 + col0] = d20;     smem.c[warp][grp][16 + col0 + 1] = d21;
    smem.c[warp][grp + 8][16 + col0] = d22; smem.c[warp][grp + 8][16 + col0 + 1] = d23;
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = tid + step * 256;
        if (idx < 16 * kMixHc4) {
            const int rl = idx / kMixHc4;
            const int m = idx - rl * kMixHc4;
            const int tok = t_base + rl;
            if (tok < num_tokens) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += smem.c[w][rl][m];
                dot_partial[(static_cast<size_t>(tok) * kMixSqCols + m) * kSplitK + k_slice] = sum;
            }
        }
    }
}

// Fused mHC Post + SM100 Tensor-Core Split-K next dot_mix[T, 24] + sq_total (col 24) for ALL T (1..5760)!
// Eliminates cuBLAS and its [T, 4, 4096] HBM read on ALL 89 transitions (including 4K prefill!).
template <int kSplitK>
__global__ __launch_bounds__(256) void mhc_post_dot_sq_tc_4096_kernel(
    const __nv_bfloat16* __restrict__ block_out,   // [T, 4096] BF16
    const __nv_bfloat16* __restrict__ in_streams,  // [T, 4, 4096] BF16
    const float* __restrict__ cur_post_mix,        // [T, 4] F32
    const float* __restrict__ cur_comb_mix,        // [T, 16] F32
    __nv_bfloat16* __restrict__ out_streams,       // [T, 4, 4096] BF16
    const __nv_bfloat16* __restrict__ next_hc_fn,  // [24, 4, 4096] BF16
    float* __restrict__ dot_partial,               // [T, 25, kSplitK] F32
    int num_tokens) {
    constexpr int kHidden = 4096;
    constexpr int kFlat = kHc4 * kHidden;
    constexpr int kSliceH = kHidden / kSplitK;
    constexpr int kSubIters = (kSliceH >= 128) ? (kSliceH / 128) : 1;
    constexpr int kTileH = (kSliceH >= 128) ? 128 : 64;
    constexpr int kTilePairs = kTileH / 2;
    constexpr int kRowStride = kHc4 * kTilePairs + 4;

    const int t_base = static_cast<int>(blockIdx.x) * 16;
    const int k_slice = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ float s_post[16][4];
    __shared__ float s_comb[16][16];
    __shared__ union {
        uint32_t a[16][kRowStride];
        float c[8][16][kMixHc4];
    } smem;

    if (tid < 64) {
        const int rl = tid >> 2;
        const int c = tid & 3;
        const int tok = t_base + rl;
        s_post[rl][c] = (tok < num_tokens) ? cur_post_mix[static_cast<size_t>(tok) * kHc4 + c] : 0.0f;
    }
    {
        const int rl = tid >> 4;
        const int k = tid & 15;
        const int tok = t_base + rl;
        s_comb[rl][k] = (tok < num_tokens) ? cur_comb_mix[static_cast<size_t>(tok) * 16 + k] : 0.0f;
    }
    __syncthreads();

    const int threads_per_tok = kTileH / kVecWidth;
    const int active_ld = 16 * threads_per_tok;
    const int t_local = tid / threads_per_tok;
    const int h_lane = tid - t_local * threads_per_tok;
    const int h8 = h_lane * kVecWidth;
    const int pair4 = h_lane * 4;

    const int s_w = warp >> 1;
    const int h_off = (warp & 1) * (kTileH / 2);
    const int pair_base = s_w * kTilePairs + (warp & 1) * (kTilePairs / 2);
    constexpr int kKSteps = (kTileH / 2) / 16;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float sq_acc = 0.0f;

    // Cache current token's post/comb in registers across kSubIters (no repeated SMEM loads).
    float post0 = 0.0f, post1 = 0.0f, post2 = 0.0f, post3 = 0.0f;
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
    const int t = t_base + t_local;
    if (tid < active_ld && t < num_tokens) {
        post0 = s_post[t_local][0]; post1 = s_post[t_local][1];
        post2 = s_post[t_local][2]; post3 = s_post[t_local][3];
        c00 = s_comb[t_local][0];  c01 = s_comb[t_local][1];  c02 = s_comb[t_local][2];  c03 = s_comb[t_local][3];
        c10 = s_comb[t_local][4];  c11 = s_comb[t_local][5];  c12 = s_comb[t_local][6];  c13 = s_comb[t_local][7];
        c20 = s_comb[t_local][8];  c21 = s_comb[t_local][9];  c22 = s_comb[t_local][10]; c23 = s_comb[t_local][11];
        c30 = s_comb[t_local][12]; c31 = s_comb[t_local][13]; c32 = s_comb[t_local][14]; c33 = s_comb[t_local][15];
    }

    for (int sub = 0; sub < kSubIters; ++sub) {
        const int h_base = k_slice * kSliceH + sub * kTileH;
        if (tid < active_ld) {
            if (t < num_tokens) {
                const Bf16x8 xv = load_bf16x8(block_out + static_cast<size_t>(t) * kHidden + h_base + h8);
                const __nv_bfloat16* r_tok = in_streams + static_cast<size_t>(t) * kFlat + h_base + h8;
                const Bf16x8 r0 = load_bf16x8(r_tok + 0 * kHidden);
                const Bf16x8 r1 = load_bf16x8(r_tok + 1 * kHidden);
                const Bf16x8 r2 = load_bf16x8(r_tok + 2 * kHidden);
                const Bf16x8 r3 = load_bf16x8(r_tok + 3 * kHidden);
                Bf16x8 out_arr[kHc4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 xf = __bfloat1622float2(bf16x8_get_pair(xv, p));
                    const float2 f0 = __bfloat1622float2(bf16x8_get_pair(r0, p));
                    const float2 f1 = __bfloat1622float2(bf16x8_get_pair(r1, p));
                    const float2 f2 = __bfloat1622float2(bf16x8_get_pair(r2, p));
                    const float2 f3 = __bfloat1622float2(bf16x8_get_pair(r3, p));
                    auto mix_pair = [&](float post, float m0, float m1, float m2, float m3) -> __nv_bfloat162 {
                        float ax = fmaf(f3.x, m3, fmaf(f2.x, m2, fmaf(f1.x, m1, fmaf(f0.x, m0, xf.x * post))));
                        float ay = fmaf(f3.y, m3, fmaf(f2.y, m2, fmaf(f1.y, m1, fmaf(f0.y, m0, xf.y * post))));
                        const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(ax, ay));
                        const float2 hf = __bfloat1622float2(h);
                        sq_acc = fmaf(hf.x, hf.x, sq_acc);
                        sq_acc = fmaf(hf.y, hf.y, sq_acc);
                        return h;
                    };
                    bf16x8_set_pair(out_arr[0], p, mix_pair(post0, c00, c10, c20, c30));
                    bf16x8_set_pair(out_arr[1], p, mix_pair(post1, c01, c11, c21, c31));
                    bf16x8_set_pair(out_arr[2], p, mix_pair(post2, c02, c12, c22, c32));
                    bf16x8_set_pair(out_arr[3], p, mix_pair(post3, c03, c13, c23, c33));
                }
                __nv_bfloat16* o_tok = out_streams + static_cast<size_t>(t) * kFlat + h_base + h8;
#pragma unroll
                for (int s = 0; s < kHc4; ++s) {
                    store_bf16x8(o_tok + static_cast<size_t>(s) * kHidden, out_arr[s]);
                    smem.a[t_local][s * kTilePairs + pair4 + 0] = out_arr[s].raw.x;
                    smem.a[t_local][s * kTilePairs + pair4 + 1] = out_arr[s].raw.y;
                    smem.a[t_local][s * kTilePairs + pair4 + 2] = out_arr[s].raw.z;
                    smem.a[t_local][s * kTilePairs + pair4 + 3] = out_arr[s].raw.w;
                }
            } else {
#pragma unroll
                for (int s = 0; s < kHc4; ++s) {
                    smem.a[t_local][s * kTilePairs + pair4 + 0] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 1] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 2] = 0u;
                    smem.a[t_local][s * kTilePairs + pair4 + 3] = 0u;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < kKSteps; ++kk) {
            const int kp = pair_base + kk * 8 + t4;
            const uint32_t a0 = smem.a[grp][kp];
            const uint32_t a1 = smem.a[grp + 8][kp];
            const uint32_t a2 = smem.a[grp][kp + 4];
            const uint32_t a3 = smem.a[grp + 8][kp + 4];
            const size_t w_off = static_cast<size_t>(s_w) * kHidden + h_base + h_off + kk * 16;
            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(next_hc_fn + static_cast<size_t>(0 + grp) * kFlat + w_off);
            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(next_hc_fn + static_cast<size_t>(8 + grp) * kFlat + w_off);
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(next_hc_fn + static_cast<size_t>(16 + grp) * kFlat + w_off);
            mhc_mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, w0[t4], w0[t4 + 4]);
            mhc_mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, w1[t4], w1[t4 + 4]);
            mhc_mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, w2[t4], w2[t4 + 4]);
        }
        __syncthreads();
    }

    if (tid < active_ld) {
        if constexpr (threads_per_tok == 16) {
            sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 8);
        }
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 4);
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 2);
        sq_acc += __shfl_xor_sync(0xffffffffu, sq_acc, 1);
        if (h_lane == 0 && t < num_tokens) {
            dot_partial[(static_cast<size_t>(t) * kMixSqCols + kMixHc4) * kSplitK + k_slice] = sq_acc;
        }
    }

    const int col0 = t4 * 2;
    smem.c[warp][grp][col0] = d00;          smem.c[warp][grp][col0 + 1] = d01;
    smem.c[warp][grp + 8][col0] = d02;      smem.c[warp][grp + 8][col0 + 1] = d03;
    smem.c[warp][grp][8 + col0] = d10;      smem.c[warp][grp][8 + col0 + 1] = d11;
    smem.c[warp][grp + 8][8 + col0] = d12;  smem.c[warp][grp + 8][8 + col0 + 1] = d13;
    smem.c[warp][grp][16 + col0] = d20;     smem.c[warp][grp][16 + col0 + 1] = d21;
    smem.c[warp][grp + 8][16 + col0] = d22; smem.c[warp][grp + 8][16 + col0 + 1] = d23;
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = tid + step * 256;
        if (idx < 16 * kMixHc4) {
            const int rl = idx / kMixHc4;
            const int m = idx - rl * kMixHc4;
            const int tok = t_base + rl;
            if (tok < num_tokens) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += smem.c[w][rl][m];
                dot_partial[(static_cast<size_t>(tok) * kMixSqCols + m) * kSplitK + k_slice] = sum;
            }
        }
    }
}

// Low-register high-occupancy mHC pre + RMSNorm consuming pre-computed sq_total (col 24) & dot_partial[T, 25, kSplitK].
// Runs Sinkhorn FIRST (zero stream caching registers!), then streams 1-pass collapse + RMSNorm (~50 regs -> 5 CTAs/SM!).
template <int kSplitK>
__global__ __launch_bounds__(256, 4) void mhc_pre_rmsnorm_presq_4096_kernel(
    const float* __restrict__ dot_partial,     // [T, 25, kSplitK] F32
    const __nv_bfloat16* __restrict__ streams, // [T, 4, 4096] BF16
    const float* __restrict__ hc_scale,        // [3] F32
    const float* __restrict__ hc_base,         // [24] F32
    const __nv_bfloat16* __restrict__ norm_w,  // [4096] BF16
    float* __restrict__ post_mix,              // [T, 4] F32
    float* __restrict__ comb_mix,              // [T, 16] F32
    __nv_bfloat16* __restrict__ normed,        // [T, 4096] BF16
    int num_tokens,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int kHidden = 4096;
    constexpr int kFlat = kHc4 * kHidden;

    __shared__ float s_partials[8];
    __shared__ float s_dot[kMixSqCols];
    __shared__ float s_pre[kHc4];

    // 1. Reduce all 25 columns (24 dot_mix + 1 sq_total) across kSplitK slices.
    const float* tok_dp = dot_partial + static_cast<size_t>(tok) * kMixSqCols * kSplitK;
    if constexpr (kSplitK == 8) {
        // Use 7 full warps (224 threads) so __shfl_xor_sync(0xffffffffu, ...) never runs on a partial warp!
        if (tid < 224) {
            const int m = tid >> 3;
            const int s = tid & 7;
            float v = (m < kMixSqCols) ? tok_dp[m * 8 + s] : 0.0f;
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (s == 0 && m < kMixSqCols) s_dot[m] = v;
        }
    } else if constexpr (kSplitK == 32) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int m = warp + step * 8;
            if (m < kMixSqCols) {
                const float v = tok_dp[m * 32 + lane];
                const float sum = warp_sum(v);
                if (lane == 0) s_dot[m] = sum;
            }
        }
    } else {
        // kSplitK == 64
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int m = warp + step * 8;
            if (m < kMixSqCols) {
                const float v = tok_dp[m * 64 + lane] + tok_dp[m * 64 + lane + 32];
                const float sum = warp_sum(v);
                if (lane == 0) s_dot[m] = sum;
            }
        }
    }
    __syncthreads();

    // 2. Warp 0 lanes 0..3 compute pre, post, and 20-iter Sinkhorn-Knopp comb_mix FIRST (no stream regs held!).
    if (warp == 0 && lane < kHc4) {
        const float rstd = rsqrtf(s_dot[kMixHc4] / static_cast<float>(kFlat) + rms_eps);
        const float s_pre_val = hc_scale[0];
        const float s_post_val = hc_scale[1];
        const float s_comb_val = hc_scale[2];

        const float pre_logit = s_dot[lane] * rstd * s_pre_val + hc_base[lane];
        s_pre[lane] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;

        const float post_logit = s_dot[kHc4 + lane] * rstd * s_post_val + hc_base[kHc4 + lane];
        post_mix[static_cast<size_t>(tok) * kHc4 + lane] =
            (1.0f / (1.0f + expf(-post_logit))) * kMhcPostMult;

        float cm0 = s_dot[2 * kHc4 + lane * kHc4 + 0] * rstd * s_comb_val + hc_base[2 * kHc4 + lane * kHc4 + 0];
        float cm1 = s_dot[2 * kHc4 + lane * kHc4 + 1] * rstd * s_comb_val + hc_base[2 * kHc4 + lane * kHc4 + 1];
        float cm2 = s_dot[2 * kHc4 + lane * kHc4 + 2] * rstd * s_comb_val + hc_base[2 * kHc4 + lane * kHc4 + 2];
        float cm3 = s_dot[2 * kHc4 + lane * kHc4 + 3] * rstd * s_comb_val + hc_base[2 * kHc4 + lane * kHc4 + 3];
        constexpr unsigned kMask = 0xfu;
        const float rmax = fmaxf(fmaxf(cm0, cm1), fmaxf(cm2, cm3));
        cm0 = expf(cm0 - rmax); cm1 = expf(cm1 - rmax); cm2 = expf(cm2 - rmax); cm3 = expf(cm3 - rmax);
        float inv_rsum = 1.0f / (cm0 + cm1 + cm2 + cm3);
        cm0 = cm0 * inv_rsum + hc_eps; cm1 = cm1 * inv_rsum + hc_eps;
        cm2 = cm2 * inv_rsum + hc_eps; cm3 = cm3 * inv_rsum + hc_eps;
        auto col_norm = [&](float& v) {
            float csum = v;
            csum += __shfl_xor_sync(kMask, csum, 1);
            csum += __shfl_xor_sync(kMask, csum, 2);
            v /= (csum + hc_eps);
        };
        col_norm(cm0); col_norm(cm1); col_norm(cm2); col_norm(cm3);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            inv_rsum = 1.0f / (cm0 + cm1 + cm2 + cm3 + hc_eps);
            cm0 *= inv_rsum; cm1 *= inv_rsum; cm2 *= inv_rsum; cm3 *= inv_rsum;
            col_norm(cm0); col_norm(cm1); col_norm(cm2); col_norm(cm3);
        }
        float* c_dst = comb_mix + static_cast<size_t>(tok) * kHc4 * kHc4 + lane * kHc4;
        c_dst[0] = cm0; c_dst[1] = cm1; c_dst[2] = cm2; c_dst[3] = cm3;
    }
    __syncthreads();

    // 3. Single-pass stream collapse + exact RMSNorm (low register pressure, 1 block_sum!).
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const __nv_bfloat16* res_tok = streams + static_cast<size_t>(tok) * kFlat;
    const int h0 = tid * kVecWidth;
    const int h1 = h0 + 2048;

    auto collapse_slice = [&](int h_off, Bf16x8& col_p, float& sq_c) {
        const Bf16x8 r0 = load_bf16x8(res_tok + 0 * kHidden + h_off);
        const Bf16x8 r1 = load_bf16x8(res_tok + 1 * kHidden + h_off);
        const Bf16x8 r2 = load_bf16x8(res_tok + 2 * kHidden + h_off);
        const Bf16x8 r3 = load_bf16x8(res_tok + 3 * kHidden + h_off);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f0 = __bfloat1622float2(bf16x8_get_pair(r0, p));
            const float2 f1 = __bfloat1622float2(bf16x8_get_pair(r1, p));
            const float2 f2 = __bfloat1622float2(bf16x8_get_pair(r2, p));
            const float2 f3 = __bfloat1622float2(bf16x8_get_pair(r3, p));
            const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(
                fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x))),
                fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)))));
            bf16x8_set_pair(col_p, p, h);
            const float2 acc = __bfloat1622float2(h);
            sq_c = fmaf(acc.x, acc.x, sq_c);
            sq_c = fmaf(acc.y, acc.y, sq_c);
        }
    };

    Bf16x8 col0_p, col1_p;
    float sq_c = 0.0f;
    collapse_slice(h0, col0_p, sq_c);
    collapse_slice(h1, col1_p, sq_c);

    // 1-barrier block sum (all threads read s_partials[0..7]).
    const float sq_w = warp_sum(sq_c);
    if (lane == 0) s_partials[warp] = sq_w;
    __syncthreads();
    const float sq_tot = ((s_partials[0] + s_partials[1]) + (s_partials[2] + s_partials[3])) +
                         ((s_partials[4] + s_partials[5]) + (s_partials[6] + s_partials[7]));
    const float rstd_c = rsqrtf(sq_tot / static_cast<float>(kHidden) + rms_eps);

    const Bf16x8 nw0 = load_bf16x8(norm_w + h0);
    const Bf16x8 nw1 = load_bf16x8(norm_w + h1);
    Bf16x8 out0, out1;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 c = __bfloat1622float2(bf16x8_get_pair(col0_p, p));
        const float2 w = __bfloat1622float2(bf16x8_get_pair(nw0, p));
        bf16x8_set_pair(out0, p, __float22bfloat162_rn(make_float2(c.x * rstd_c * w.x, c.y * rstd_c * w.y)));
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 c = __bfloat1622float2(bf16x8_get_pair(col1_p, p));
        const float2 w = __bfloat1622float2(bf16x8_get_pair(nw1, p));
        bf16x8_set_pair(out1, p, __float22bfloat162_rn(make_float2(c.x * rstd_c * w.x, c.y * rstd_c * w.y)));
    }
    __nv_bfloat16* dst_tok = normed + static_cast<size_t>(tok) * kHidden;
    store_bf16x8(dst_tok + h0, out0);
    store_bf16x8(dst_tok + h1, out1);
}

}  // namespace

extern "C" int glm53f_hc_expand_4(cudaStream_t stream,
                                  const void* in_h,
                                  void* out_streams,
                                  int num_tokens,
                                  int hidden_size) {
    if (!in_h || !out_streams || num_tokens <= 0 || hidden_size <= 0 || (hidden_size % kVecWidth) != 0) {
        return 0;
    }
    hc_expand_4_kernel<<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_h),
        static_cast<__nv_bfloat16*>(out_streams),
        num_tokens,
        hidden_size);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_hc_mean_4(cudaStream_t stream,
                                const void* in_streams,
                                void* out_h,
                                int num_tokens,
                                int hidden_size) {
    if (!in_streams || !out_h || num_tokens <= 0 || hidden_size <= 0 || (hidden_size % kVecWidth) != 0) {
        return 0;
    }
    hc_mean_4_kernel<<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_streams),
        static_cast<__nv_bfloat16*>(out_h),
        num_tokens,
        hidden_size);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_pre_4096(cudaStream_t stream,
                                   const float* dot_mix,
                                   const void* streams,
                                   const float* hc_scale,
                                   const float* hc_base,
                                   float* post_mix,
                                   float* comb_mix,
                                   void* collapsed,
                                   int num_tokens,
                                   int hidden_size,
                                   float rms_eps,
                                   float hc_eps,
                                   int sinkhorn_iters) {
    if (!dot_mix || !streams || !hc_scale || !hc_base || !post_mix || !comb_mix || !collapsed ||
        num_tokens <= 0 || hidden_size <= 0 || (hidden_size % kVecWidth) != 0 || sinkhorn_iters <= 0) {
        return 0;
    }
    mhc_pre_4096_kernel<256><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        dot_mix,
        static_cast<const __nv_bfloat16*>(streams),
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        static_cast<__nv_bfloat16*>(collapsed),
        num_tokens,
        hidden_size,
        rms_eps,
        hc_eps,
        sinkhorn_iters);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_pre_fused_4096(cudaStream_t stream,
                                         const void* hc_fn,
                                         const void* streams,
                                         const float* hc_scale,
                                         const float* hc_base,
                                         float* post_mix,
                                         float* comb_mix,
                                         void* collapsed,
                                         int num_tokens,
                                         float rms_eps,
                                         float hc_eps,
                                         int sinkhorn_iters) {
    if (!hc_fn || !streams || !hc_scale || !hc_base || !post_mix || !comb_mix || !collapsed ||
        num_tokens <= 0 || sinkhorn_iters <= 0) {
        return 0;
    }
    mhc_pre_fused_4096_kernel<<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hc_fn),
        static_cast<const __nv_bfloat16*>(streams),
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        static_cast<__nv_bfloat16*>(collapsed),
        num_tokens,
        rms_eps,
        hc_eps,
        sinkhorn_iters);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_pre_rmsnorm_4096(cudaStream_t stream,
                                           const float* dot_mix,
                                           const void* streams,
                                           const float* hc_scale,
                                           const float* hc_base,
                                           const void* norm_w,
                                           float* post_mix,
                                           float* comb_mix,
                                           void* normed,
                                           int num_tokens,
                                           float rms_eps,
                                           float hc_eps,
                                           int sinkhorn_iters) {
    if (!dot_mix || !streams || !hc_scale || !hc_base || !norm_w ||
        !post_mix || !comb_mix || !normed || num_tokens <= 0 || sinkhorn_iters <= 0) {
        return 0;
    }
    mhc_pre_rmsnorm_4096_kernel<<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        dot_mix,
        static_cast<const __nv_bfloat16*>(streams),
        hc_scale,
        hc_base,
        static_cast<const __nv_bfloat16*>(norm_w),
        post_mix,
        comb_mix,
        static_cast<__nv_bfloat16*>(normed),
        num_tokens,
        rms_eps,
        hc_eps,
        sinkhorn_iters);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_post_4096(cudaStream_t stream,
                                    const void* block_out,
                                    const void* in_streams,
                                    const float* post_mix,
                                    const float* comb_mix,
                                    void* out_streams,
                                    int num_tokens,
                                    int hidden_size) {
    if (!block_out || !in_streams || !post_mix || !comb_mix || !out_streams ||
        num_tokens <= 0 || hidden_size <= 0 || (hidden_size % kVecWidth) != 0) {
        return 0;
    }
    const unsigned slices = (num_tokens <= 32 && (hidden_size % (4 * kVecWidth)) == 0) ? 4u : 1u;
    const unsigned threads = (slices == 4u) ? 128u : 256u;
    const dim3 grid(static_cast<unsigned>(num_tokens), slices, 1);
    mhc_post_4096_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(block_out),
        static_cast<const __nv_bfloat16*>(in_streams),
        post_mix,
        comb_mix,
        static_cast<__nv_bfloat16*>(out_streams),
        num_tokens,
        hidden_size);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_pre_rmsnorm_fused_4096(cudaStream_t stream,
                                                 const void* hc_fn,
                                                 const void* streams,
                                                 float* dot_partial_scratch,
                                                 const float* hc_scale,
                                                 const float* hc_base,
                                                 const void* norm_w,
                                                 float* post_mix,
                                                 float* comb_mix,
                                                 void* normed,
                                                 int num_tokens,
                                                 float rms_eps,
                                                 float hc_eps,
                                                 int sinkhorn_iters) {
    if (!hc_fn || !streams || !dot_partial_scratch || !hc_scale || !hc_base || !norm_w ||
        !post_mix || !comb_mix || !normed || num_tokens <= 0 || sinkhorn_iters <= 0) {
        return 0;
    }
    const unsigned t_blks = static_cast<unsigned>((num_tokens + 15) / 16);
    if (num_tokens <= 16) {
        mhc_dot_sq_tc_4096_kernel<64><<<dim3(t_blks, 64u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hc_fn),
            static_cast<const __nv_bfloat16*>(streams),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<64><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(streams),
            hc_scale,
            hc_base,
            static_cast<const __nv_bfloat16*>(norm_w),
            post_mix,
            comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    } else if (num_tokens <= 128) {
        mhc_dot_sq_tc_4096_kernel<32><<<dim3(t_blks, 32u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hc_fn),
            static_cast<const __nv_bfloat16*>(streams),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<32><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(streams),
            hc_scale,
            hc_base,
            static_cast<const __nv_bfloat16*>(norm_w),
            post_mix,
            comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    } else {
        mhc_dot_sq_tc_4096_kernel<8><<<dim3(t_blks, 8u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hc_fn),
            static_cast<const __nv_bfloat16*>(streams),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<8><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(streams),
            hc_scale,
            hc_base,
            static_cast<const __nv_bfloat16*>(norm_w),
            post_mix,
            comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mhc_post_pre_rmsnorm_fused_4096(cudaStream_t stream,
                                                      const void* block_out,
                                                      const void* in_streams,
                                                      const float* cur_post_mix,
                                                      const float* cur_comb_mix,
                                                      void* out_streams,
                                                      const void* next_hc_fn,
                                                      float* dot_partial_scratch,
                                                      const float* next_hc_scale,
                                                      const float* next_hc_base,
                                                      const void* next_norm_w,
                                                      float* next_post_mix,
                                                      float* next_comb_mix,
                                                      void* normed,
                                                      int num_tokens,
                                                      float rms_eps,
                                                      float hc_eps,
                                                      int sinkhorn_iters) {
    if (!block_out || !in_streams || !cur_post_mix || !cur_comb_mix || !out_streams ||
        !next_hc_fn || !dot_partial_scratch || !next_hc_scale || !next_hc_base || !next_norm_w ||
        !next_post_mix || !next_comb_mix || !normed || num_tokens <= 0 || sinkhorn_iters <= 0) {
        return 0;
    }
    const unsigned t_blks = static_cast<unsigned>((num_tokens + 15) / 16);
    if (num_tokens <= 16) {
        mhc_post_dot_sq_tc_4096_kernel<64><<<dim3(t_blks, 64u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(block_out),
            static_cast<const __nv_bfloat16*>(in_streams),
            cur_post_mix,
            cur_comb_mix,
            static_cast<__nv_bfloat16*>(out_streams),
            static_cast<const __nv_bfloat16*>(next_hc_fn),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<64><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(out_streams),
            next_hc_scale,
            next_hc_base,
            static_cast<const __nv_bfloat16*>(next_norm_w),
            next_post_mix,
            next_comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    } else if (num_tokens <= 128) {
        mhc_post_dot_sq_tc_4096_kernel<32><<<dim3(t_blks, 32u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(block_out),
            static_cast<const __nv_bfloat16*>(in_streams),
            cur_post_mix,
            cur_comb_mix,
            static_cast<__nv_bfloat16*>(out_streams),
            static_cast<const __nv_bfloat16*>(next_hc_fn),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<32><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(out_streams),
            next_hc_scale,
            next_hc_base,
            static_cast<const __nv_bfloat16*>(next_norm_w),
            next_post_mix,
            next_comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    } else {
        mhc_post_dot_sq_tc_4096_kernel<8><<<dim3(t_blks, 8u, 1u), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(block_out),
            static_cast<const __nv_bfloat16*>(in_streams),
            cur_post_mix,
            cur_comb_mix,
            static_cast<__nv_bfloat16*>(out_streams),
            static_cast<const __nv_bfloat16*>(next_hc_fn),
            dot_partial_scratch,
            num_tokens);
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        mhc_pre_rmsnorm_presq_4096_kernel<8><<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
            dot_partial_scratch,
            static_cast<const __nv_bfloat16*>(out_streams),
            next_hc_scale,
            next_hc_base,
            static_cast<const __nv_bfloat16*>(next_norm_w),
            next_post_mix,
            next_comb_mix,
            static_cast<__nv_bfloat16*>(normed),
            num_tokens,
            rms_eps,
            hc_eps,
            sinkhorn_iters);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
