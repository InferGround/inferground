// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash 24-layer Glm5NextVisionModel CUDA kernels.
//
// Compiled WITHOUT --use_fast_math for exact FP32 RMSNorm, LayerNorm, GELU,
// 2D axial RoPE, bidirectional FlashAttention (head_dim=64), and clamped SwiGLU.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kVitHidden = 1024;
constexpr int kVitHeads = 16;
constexpr int kVitHeadDim = 64;
constexpr int kVitPatch = 14;
constexpr int kVitTemporal = 2;
constexpr int kVitMerge = 2;
constexpr int kVitPatchDim = 3 * kVitTemporal * kVitPatch * kVitPatch;  // 1176
constexpr float kVitAttnScale = 0.125f;  // 1 / sqrt(64)
constexpr float kInvSqrt2 = 0.7071067811865475f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block256_sum(float v, float* s_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) s_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_warps[lane] : 0.0f;
        t += __shfl_down_sync(0xffu, t, 4);
        t += __shfl_down_sync(0xffu, t, 2);
        t += __shfl_down_sync(0xffu, t, 1);
        if (lane == 0) s_warps[0] = t;
    }
    __syncthreads();
    const float res = s_warps[0];
    __syncthreads();
    return res;
}

// 1. Patchify [H, W, 3] u8 RGB directly into block-major [N_patches, 1176] BF16.
//    Grid: num_patches, Block: 256 threads.
__global__ void vit_patchify_bf16_kernel(const uint8_t* __restrict__ rgb,
                                         __nv_bfloat16* __restrict__ out,
                                         int height,
                                         int width,
                                         float rescale,
                                         float m0,
                                         float m1,
                                         float m2,
                                         float s0,
                                         float s1,
                                         float s2) {
    const int p = blockIdx.x;
    const int gh = height / kVitPatch;
    const int gw = width / kVitPatch;
    const int total = gh * gw;
    if (p >= total) return;

    const int mw = gw / kVitMerge;
    const int blk = p / (kVitMerge * kVitMerge);
    const int sub = p % (kVitMerge * kVitMerge);
    const int bh = blk / mw;
    const int bw = blk % mw;
    const int sh = sub / kVitMerge;
    const int sw = sub % kVitMerge;
    const int y0 = (bh * kVitMerge + sh) * kVitPatch;
    const int x0 = (bw * kVitMerge + sw) * kVitPatch;

    const float mean[3] = {m0, m1, m2};
    const float inv_std[3] = {1.0f / s0, 1.0f / s1, 1.0f / s2};
    __nv_bfloat16* dst = out + static_cast<size_t>(p) * kVitPatchDim;

    constexpr int kPlane = kVitPatch * kVitPatch;  // 196
    constexpr int kChan = kVitTemporal * kPlane;   // 392
    for (int idx = threadIdx.x; idx < kVitPatchDim; idx += blockDim.x) {
        const int c = idx / kChan;
        const int rem = idx % kPlane;
        const int py = rem / kVitPatch;
        const int px = rem % kVitPatch;
        const uint8_t pix = rgb[(static_cast<size_t>(y0 + py) * width + (x0 + px)) * 3 + c];
        const float v = (static_cast<float>(pix) * rescale - mean[c]) * inv_std[c];
        dst[idx] = __float2bfloat16_rn(v);
    }
}

// 2. Build 2D axial RoPE cos/sin [N_patches, 64] FP32 in block-major order (merge_size=2).
//    Grid: num_patches, Block: 64 threads.
__global__ void vit_build_rope_2d_kernel(float* __restrict__ cos_out,
                                         float* __restrict__ sin_out,
                                         int gh,
                                         int gw,
                                         float rope_theta) {
    const int p = blockIdx.x;
    if (p >= gh * gw) return;
    const int d = threadIdx.x;  // 0..63
    const int mw = gw / kVitMerge;
    const int blk = p / (kVitMerge * kVitMerge);
    const int sub = p % (kVitMerge * kVitMerge);
    const int bh = blk / mw;
    const int bw = blk % mw;
    const int h_pos = bh * kVitMerge + (sub / kVitMerge);
    const int w_pos = bw * kVitMerge + (sub % kVitMerge);

    const int half = d & 31;           // [0..31] repeated into [32..63]
    const bool is_w = (half >= 16);
    const int freq_idx = half & 15;    // 0..15 for spatial_dim=32
    const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2 * freq_idx) / 32.0f);
    const float angle = static_cast<float>(is_w ? w_pos : h_pos) * inv_freq;
    const size_t off = static_cast<size_t>(p) * kVitHeadDim + d;
    cos_out[off] = cosf(angle);
    sin_out[off] = sinf(angle);
}

// 3. Exact FP32 RMSNorm (matching Glm5NextRMSNorm: weight * bf16(x * rstd)).
//    Grid: rows, Block: 256 threads.
__global__ void vit_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        __nv_bfloat16* __restrict__ out,
                                        int rows,
                                        int dim,
                                        float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
    __shared__ float s_warps[8];

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        sq = fmaf(v, v, sq);
    }
    const float total = block256_sum(sq, s_warps);
    const float rstd = rsqrtf(total / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16_rn(__bfloat162float(xr[i]) * rstd));
        yr[i] = __float2bfloat16_rn(xn * __bfloat162float(w[i]));
    }
}

// 4. Broadcast bias add: x[r, c] += bias[c] (BF16).
__global__ void vit_bias_add_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ bias,
                                         int rows,
                                         int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % cols);
        x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
    }
}

// 5. Fused QKV bias + Q/K per-head RMSNorm(64) + 2D axial RoPE -> separate Q, K, V [N, 16, 64] BF16.
//    Grid: (N, 16), Block: 64 threads (1 thread per head_dim).
__global__ void vit_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,       // [N, 3072]
                                         const __nv_bfloat16* __restrict__ qkv_bias,  // [3072]
                                         const __nv_bfloat16* __restrict__ q_norm_w,  // [64]
                                         const __nv_bfloat16* __restrict__ k_norm_w,  // [64]
                                         const float* __restrict__ rope_cos,          // [N, 64]
                                         const float* __restrict__ rope_sin,          // [N, 64]
                                         __nv_bfloat16* __restrict__ q_out,           // [N, 16, 64]
                                         __nv_bfloat16* __restrict__ k_out,           // [N, 16, 64]
                                         __nv_bfloat16* __restrict__ v_out,           // [N, 16, 64]
                                         int num_tokens,
                                         float eps) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    if (tok >= num_tokens || head >= kVitHeads) return;
    const int d = threadIdx.x;  // 0..63

    const int h_off = head * kVitHeadDim + d;
    const size_t qkv_base = static_cast<size_t>(tok) * (3 * kVitHidden);
    const size_t out_off = (static_cast<size_t>(tok) * kVitHeads + head) * kVitHeadDim + d;

    const float q0 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[qkv_base + h_off]) + __bfloat162float(qkv_bias[h_off])));
    const float k0 = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(qkv[qkv_base + kVitHidden + h_off]) +
        __bfloat162float(qkv_bias[kVitHidden + h_off])));
    const __nv_bfloat16 v0 = __float2bfloat16_rn(
        __bfloat162float(qkv[qkv_base + 2 * kVitHidden + h_off]) +
        __bfloat162float(qkv_bias[2 * kVitHidden + h_off]));
    v_out[out_off] = v0;

    __shared__ float s_q[64];
    __shared__ float s_k[64];
    __shared__ float s_wq[2];
    __shared__ float s_wk[2];

    const int lane = d & 31;
    const int warp = d >> 5;
    float qsq = warp_sum(q0 * q0);
    float ksq = warp_sum(k0 * k0);
    if (lane == 0) {
        s_wq[warp] = qsq;
        s_wk[warp] = ksq;
    }
    __syncthreads();
    const float q_rstd = rsqrtf((s_wq[0] + s_wq[1]) / 64.0f + eps);
    const float k_rstd = rsqrtf((s_wk[0] + s_wk[1]) / 64.0f + eps);
    const float qn = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(__float2bfloat16_rn(q0 * q_rstd)) * __bfloat162float(q_norm_w[d])));
    const float kn = __bfloat162float(__float2bfloat16_rn(
        __bfloat162float(__float2bfloat16_rn(k0 * k_rstd)) * __bfloat162float(k_norm_w[d])));
    s_q[d] = qn;
    s_k[d] = kn;
    __syncthreads();

    const float c = rope_cos[static_cast<size_t>(tok) * kVitHeadDim + d];
    const float s = rope_sin[static_cast<size_t>(tok) * kVitHeadDim + d];
    const float q_rot = (d < 32) ? -s_q[d + 32] : s_q[d - 32];
    const float k_rot = (d < 32) ? -s_k[d + 32] : s_k[d - 32];
    q_out[out_off] = __float2bfloat16_rn(fmaf(qn, c, q_rot * s));
    k_out[out_off] = __float2bfloat16_rn(fmaf(kn, c, k_rot * s));
}

// 6. Bidirectional FlashAttention-2 online-softmax kernel for head_dim=64, num_heads=16.
//    Grid: (ceil(N / 4), 16), Block: 128 threads (4 warps; 1 warp per query token).
//    Each lane l in 0..31 owns dimensions (l, l + 32).
__global__ __launch_bounds__(128) void vit_attn_fwd_kernel(const __nv_bfloat16* __restrict__ q,
                                                           const __nv_bfloat16* __restrict__ k,
                                                           const __nv_bfloat16* __restrict__ v,
                                                           __nv_bfloat16* __restrict__ out,
                                                           int num_tokens) {
    constexpr int kWarps = 4;
    constexpr int kTileN = 32;
    const int head = blockIdx.y;
    if (head >= kVitHeads) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_idx = blockIdx.x * kWarps + warp;
    const bool q_valid = (q_idx < num_tokens);

    float q0 = 0.0f, q1 = 0.0f;
    if (q_valid) {
        const size_t q_base = (static_cast<size_t>(q_idx) * kVitHeads + head) * kVitHeadDim;
        q0 = __bfloat162float(q[q_base + lane]) * kVitAttnScale;
        q1 = __bfloat162float(q[q_base + lane + 32]) * kVitAttnScale;
    }

    __shared__ __nv_bfloat16 s_k[kTileN][kVitHeadDim];
    __shared__ __nv_bfloat16 s_v[kTileN][kVitHeadDim];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int kv_start = 0; kv_start < num_tokens; kv_start += kTileN) {
        const int kv_len = min(kTileN, num_tokens - kv_start);
        // Cooperative load of kTileN x 64 K and V into shared memory (128 threads x 16 elems).
        for (int idx = threadIdx.x; idx < kTileN * kVitHeadDim; idx += blockDim.x) {
            const int r = idx / kVitHeadDim;
            const int d = idx % kVitHeadDim;
            if (r < kv_len) {
                const size_t kv_off =
                    (static_cast<size_t>(kv_start + r) * kVitHeads + head) * kVitHeadDim + d;
                s_k[r][d] = k[kv_off];
                s_v[r][d] = v[kv_off];
            }
        }
        __syncthreads();

        if (q_valid) {
            // Compute 32 QK dot products in this tile, one per kv row.
            float scores[kTileN];
            float tile_max = -1e30f;
            for (int r = 0; r < kv_len; ++r) {
                float dot = q0 * __bfloat162float(s_k[r][lane]) +
                            q1 * __bfloat162float(s_k[r][lane + 32]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                scores[r] = dot;
                tile_max = fmaxf(tile_max, dot);
            }
            const float new_max = fmaxf(m_max, tile_max);
            const float rescale = expf(m_max - new_max);
            o0 *= rescale;
            o1 *= rescale;
            l_sum *= rescale;
            for (int r = 0; r < kv_len; ++r) {
                const float p = expf(scores[r] - new_max);
                l_sum += p;
                o0 = fmaf(p, __bfloat162float(s_v[r][lane]), o0);
                o1 = fmaf(p, __bfloat162float(s_v[r][lane + 32]), o1);
            }
            m_max = new_max;
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = 1.0f / l_sum;
        const size_t o_base = (static_cast<size_t>(q_idx) * kVitHeads + head) * kVitHeadDim;
        out[o_base + lane] = __float2bfloat16_rn(o0 * inv_l);
        out[o_base + lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

// 7. Residual add: dst[i] = bf16(f32(dst[i]) + f32(src[i])).
__global__ void vit_residual_add_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                             const __nv_bfloat16* __restrict__ src,
                                             size_t total) {
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    }
}

// 8. Clamped SwiGLU with optional bias on separate gate [rows, d] and up [rows, d] BF16 buffers.
__global__ void vit_clamped_swiglu_bf16_kernel(const __nv_bfloat16* gate,
                                               const __nv_bfloat16* __restrict__ bias_g,
                                               const __nv_bfloat16* __restrict__ up,
                                               const __nv_bfloat16* __restrict__ bias_u,
                                               __nv_bfloat16* out,
                                               int rows,
                                               int dim,
                                               float limit) {
    const size_t total = static_cast<size_t>(rows) * dim;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(idx % dim);
        float g = __bfloat162float(gate[idx]);
        float u = __bfloat162float(up[idx]);
        if (bias_g) g = __bfloat162float(__float2bfloat16_rn(g + __bfloat162float(bias_g[c])));
        if (bias_u) u = __bfloat162float(__float2bfloat16_rn(u + __bfloat162float(bias_u[c])));
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        const float silu_g = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn(silu_g * u);
    }
}

// 9. Exact FP32 LayerNorm (eps=1e-5) + exact erf GELU (merger post_projection_norm -> GELU).
//    Grid: rows, Block: 256 threads.
__global__ void vit_layernorm_gelu_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ w,
                                               const __nv_bfloat16* __restrict__ b,
                                               __nv_bfloat16* __restrict__ out,
                                               int rows,
                                               int dim,
                                               float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * dim;
    __nv_bfloat16* yr = out + static_cast<size_t>(r) * dim;
    __shared__ float s_warps[8];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += __bfloat162float(xr[i]);
    }
    const float mean = block256_sum(sum, s_warps) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float d = __bfloat162float(xr[i]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float rstd = rsqrtf(block256_sum(var_sum, s_warps) / static_cast<float>(dim) + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float ln = __bfloat162float(__float2bfloat16_rn(
            (__bfloat162float(xr[i]) - mean) * rstd * __bfloat162float(w[i]) + __bfloat162float(b[i])));
        const float gelu = 0.5f * ln * (1.0f + erff(ln * kInvSqrt2));
        yr[i] = __float2bfloat16_rn(gelu);
    }
}

}  // namespace

extern "C" int glm53f_vit_patchify_bf16(cudaStream_t stream,
                                        const void* rgb_u8,
                                        void* out_bf16,
                                        int height,
                                        int width,
                                        float rescale,
                                        float m0,
                                        float m1,
                                        float m2,
                                        float s0,
                                        float s1,
                                        float s2) {
    if (!rgb_u8 || !out_bf16 || height <= 0 || width <= 0 ||
        (height % (kVitPatch * kVitMerge)) != 0 || (width % (kVitPatch * kVitMerge)) != 0) {
        return 0;
    }
    const int num_patches = (height / kVitPatch) * (width / kVitPatch);
    vit_patchify_bf16_kernel<<<static_cast<unsigned>(num_patches), 256, 0, stream>>>(
        static_cast<const uint8_t*>(rgb_u8),
        static_cast<__nv_bfloat16*>(out_bf16),
        height,
        width,
        rescale,
        m0,
        m1,
        m2,
        s0,
        s1,
        s2);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_build_rope_2d(cudaStream_t stream,
                                        float* cos_out,
                                        float* sin_out,
                                        int gh,
                                        int gw,
                                        float rope_theta) {
    if (!cos_out || !sin_out || gh <= 0 || gw <= 0 || (gh % kVitMerge) != 0 || (gw % kVitMerge) != 0) {
        return 0;
    }
    vit_build_rope_2d_kernel<<<static_cast<unsigned>(gh * gw), kVitHeadDim, 0, stream>>>(
        cos_out, sin_out, gh, gw, rope_theta);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_rmsnorm_bf16(cudaStream_t stream,
                                       const void* x,
                                       const void* w,
                                       void* out,
                                       int rows,
                                       int dim,
                                       float eps) {
    if (!x || !w || !out || rows <= 0 || dim <= 0) return 0;
    vit_rmsnorm_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_bias_add_bf16(cudaStream_t stream,
                                        void* x,
                                        const void* bias,
                                        int rows,
                                        int cols) {
    if (!x || !bias || rows <= 0 || cols <= 0) return 0;
    const size_t total = static_cast<size_t>(rows) * cols;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vit_bias_add_bf16_kernel<<<blocks > 65535u ? 65535u : blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(bias),
        rows,
        cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_qkv_norm_rope(cudaStream_t stream,
                                        const void* qkv,
                                        const void* qkv_bias,
                                        const void* q_norm_w,
                                        const void* k_norm_w,
                                        const float* rope_cos,
                                        const float* rope_sin,
                                        void* q_out,
                                        void* k_out,
                                        void* v_out,
                                        int num_tokens,
                                        float eps) {
    if (!qkv || !qkv_bias || !q_norm_w || !k_norm_w || !rope_cos || !rope_sin ||
        !q_out || !k_out || !v_out || num_tokens <= 0) {
        return 0;
    }
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kVitHeads), 1);
    vit_qkv_norm_rope_kernel<<<grid, kVitHeadDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv),
        static_cast<const __nv_bfloat16*>(qkv_bias),
        static_cast<const __nv_bfloat16*>(q_norm_w),
        static_cast<const __nv_bfloat16*>(k_norm_w),
        rope_cos,
        rope_sin,
        static_cast<__nv_bfloat16*>(q_out),
        static_cast<__nv_bfloat16*>(k_out),
        static_cast<__nv_bfloat16*>(v_out),
        num_tokens,
        eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_attn_fwd(cudaStream_t stream,
                                   const void* q,
                                   const void* k,
                                   const void* v,
                                   void* out,
                                   int num_tokens) {
    if (!q || !k || !v || !out || num_tokens <= 0) return 0;
    const unsigned q_blocks = static_cast<unsigned>((num_tokens + 3) / 4);
    const dim3 grid(q_blocks, static_cast<unsigned>(kVitHeads), 1);
    vit_attn_fwd_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<__nv_bfloat16*>(out),
        num_tokens);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_residual_add_bf16(cudaStream_t stream,
                                            void* dst,
                                            const void* src,
                                            size_t count) {
    if (!dst || !src || count == 0) return 0;
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    vit_residual_add_bf16_kernel<<<blocks > 65535u ? 65535u : blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst),
        static_cast<const __nv_bfloat16*>(src),
        count);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_clamped_swiglu_bf16(cudaStream_t stream,
                                              const void* gate,
                                              const void* bias_g,
                                              const void* up,
                                              const void* bias_u,
                                              void* out,
                                              int rows,
                                              int dim,
                                              float limit) {
    if (!gate || !up || !out || rows <= 0 || dim <= 0) return 0;
    const size_t total = static_cast<size_t>(rows) * dim;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vit_clamped_swiglu_bf16_kernel<<<blocks > 65535u ? 65535u : blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(bias_g),
        static_cast<const __nv_bfloat16*>(up),
        static_cast<const __nv_bfloat16*>(bias_u),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        limit);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_vit_layernorm_gelu_bf16(cudaStream_t stream,
                                              const void* x,
                                              const void* w,
                                              const void* b,
                                              void* out,
                                              int rows,
                                              int dim,
                                              float eps) {
    if (!x || !w || !b || !out || rows <= 0 || dim <= 0) return 0;
    vit_layernorm_gelu_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(b),
        static_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
