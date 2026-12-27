// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash NoPE MLA glue, Clamped SwiGLU (limit=10.0), 288-expert Top-8 router,
// and MTP Layer 45 fused eh_norm (with position-0 embed zeroing).
//
// Compiled WITHOUT --use_fast_math for exact FP32 sigmoid, expf, and RMSNorm.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kMlaLatent = 512;
constexpr int kMlaRaw576 = 576;
constexpr int kFp8PadBytes = 64;
constexpr float kFp8Max = 448.0f;

// Zero-pad [rows, 512] BF16 -> [rows, 576] FP8 E4M3 with static inv_scale (or 1.0).
// Trailing 64 bytes are exact zeros so raw576 trtllm-gen sparse MLA computes exact NoPE dot products.
__global__ void pad_512_to_576_fp8_kernel(const __nv_bfloat16* __restrict__ src,
                                          __nv_fp8_e4m3* __restrict__ dst,
                                          int num_rows,
                                          float inv_scale) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    const int tid = threadIdx.x;  // 0..255 -> 2 elements each for 512, plus 64 zero bytes.
    const __nv_bfloat16* s_row = src + static_cast<size_t>(row) * kMlaLatent;
    __nv_fp8_e4m3* d_row = dst + static_cast<size_t>(row) * kMlaRaw576;

    if (tid < 256) {
        const float v0 = fminf(fmaxf(__bfloat162float(s_row[2 * tid]) * inv_scale, -kFp8Max), kFp8Max);
        const float v1 = fminf(fmaxf(__bfloat162float(s_row[2 * tid + 1]) * inv_scale, -kFp8Max), kFp8Max);
        d_row[2 * tid] = __nv_fp8_e4m3(v0);
        d_row[2 * tid + 1] = __nv_fp8_e4m3(v1);
    }
    if (tid < kFp8PadBytes) {
        d_row[kMlaLatent + tid] = __nv_fp8_e4m3(0.0f);
    }
}

// Transpose head-major absorbed Q [num_heads, num_rows, 512] BF16 -> row-major
// [num_rows, num_heads, 576] FP8 E4M3 with 64 trailing zero bytes per head.
__global__ void transpose_pad_q_512_to_576_fp8_kernel(const __nv_bfloat16* __restrict__ src,
                                                      __nv_fp8_e4m3* __restrict__ dst,
                                                      int num_rows,
                                                      int num_heads,
                                                      float inv_scale) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= num_rows || head >= num_heads) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* s_row =
        src + (static_cast<size_t>(head) * num_rows + row) * kMlaLatent;
    __nv_fp8_e4m3* d_row =
        dst + (static_cast<size_t>(row) * num_heads + head) * kMlaRaw576;

    if (tid < 256) {
        const float v0 = fminf(fmaxf(__bfloat162float(s_row[2 * tid]) * inv_scale, -kFp8Max), kFp8Max);
        const float v1 = fminf(fmaxf(__bfloat162float(s_row[2 * tid + 1]) * inv_scale, -kFp8Max), kFp8Max);
        d_row[2 * tid] = __nv_fp8_e4m3(v0);
        d_row[2 * tid + 1] = __nv_fp8_e4m3(v1);
    }
    if (tid < kFp8PadBytes) {
        d_row[kMlaLatent + tid] = __nv_fp8_e4m3(0.0f);
    }
}

// Scatter [rows, 512] BF16 into paged raw576 FP8 KV cache at `locations[row]`, zeroing [512..576).
__global__ void scatter_nope_kv_fp8_kernel(const __nv_bfloat16* __restrict__ src,
                                           const int32_t* __restrict__ locations,
                                           __nv_fp8_e4m3* __restrict__ kv_cache,
                                           int num_rows,
                                           float inv_scale) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    const int32_t slot = locations[row];
    if (slot < 0) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* s_row = src + static_cast<size_t>(row) * kMlaLatent;
    __nv_fp8_e4m3* d_row = kv_cache + static_cast<size_t>(slot) * kMlaRaw576;

    if (tid < 256) {
        const float v0 = fminf(fmaxf(__bfloat162float(s_row[2 * tid]) * inv_scale, -kFp8Max), kFp8Max);
        const float v1 = fminf(fmaxf(__bfloat162float(s_row[2 * tid + 1]) * inv_scale, -kFp8Max), kFp8Max);
        d_row[2 * tid] = __nv_fp8_e4m3(v0);
        d_row[2 * tid + 1] = __nv_fp8_e4m3(v1);
    }
    if (tid < kFp8PadBytes) {
        d_row[kMlaLatent + tid] = __nv_fp8_e4m3(0.0f);
    }
}

// Clamped SwiGLU on BF16 gate|up [rows, 2*width] -> [rows, width] BF16.
// Exact Glm5NextTextMLP formula: gate = min(gate, limit), up = clamp(up, -limit, limit),
// out = silu(gate) * up.
__global__ void swiglu_clamped_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                           __nv_bfloat16* __restrict__ out,
                                           int num_rows,
                                           int width,
                                           float limit) {
    const size_t total = static_cast<size_t>(num_rows) * width;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = idx / width;
        const size_t c = idx % width;
        const __nv_bfloat16* row = gate_up + r * (2 * static_cast<size_t>(width));
        float g = __bfloat162float(row[c]);
        float u = __bfloat162float(row[width + c]);
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        const float s = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn(s * u);
    }
}

// Clamped SwiGLU for Mega MoE interleaved layout (gate and up interleaved in runs of 8):
//   block = c / 8, rem = c % 8 -> gate at block*16 + rem, up at block*16 + 8 + rem.
__global__ void swiglu_clamped_interleaved_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up,
                                                       __nv_bfloat16* __restrict__ out,
                                                       int num_rows,
                                                       int width,
                                                       float limit) {
    const size_t total = static_cast<size_t>(num_rows) * width;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = idx / width;
        const size_t c = idx % width;
        const size_t blk = c >> 3;
        const size_t rem = c & 7;
        const __nv_bfloat16* row = gate_up + r * (2 * static_cast<size_t>(width));
        float g = __bfloat162float(row[blk * 16 + rem]);
        float u = __bfloat162float(row[blk * 16 + 8 + rem]);
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
        const float s = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16_rn(s * u);
    }
}

// 288-expert Top-8 router (n_group=1, sigmoid + e_score_correction_bias, norm_topk_prob=true).
// Grid: num_tokens blocks of 32 threads (1 warp per token).
__global__ void router_288_top8_kernel(const float* __restrict__ logits,  // [T, 288] F32
                                       const float* __restrict__ bias,    // [288] F32
                                       int32_t* __restrict__ topk_ids,    // [T, 8] I32
                                       float* __restrict__ topk_weights,  // [T, 8] F32
                                       int num_tokens,
                                       int num_experts,
                                       float routed_scaling_factor) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int lane = threadIdx.x;
    if (lane >= 32) return;

    __shared__ float s_prob[288];
    __shared__ float s_score[288];

    const float* row = logits + static_cast<size_t>(tok) * num_experts;
    for (int e = lane; e < num_experts; e += 32) {
        const float p = 1.0f / (1.0f + expf(-row[e]));
        s_prob[e] = p;
        s_score[e] = p + bias[e];
    }
    __syncwarp();

    if (lane == 0) {
        int sel_id[8];
        float sel_prob[8];
        float sum_prob = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < num_experts; ++e) {
                const float sc = s_score[e];
                if (sc > best_s) {
                    best_s = sc;
                    best_e = e;
                }
            }
            sel_id[k] = best_e;
            sel_prob[k] = s_prob[best_e];
            sum_prob += sel_prob[k];
            s_score[best_e] = -1e38f;
        }
        const float denom = sum_prob + 1e-20f;
        int32_t* id_out = topk_ids + static_cast<size_t>(tok) * 8;
        float* w_out = topk_weights + static_cast<size_t>(tok) * 8;
        for (int k = 0; k < 8; ++k) {
            id_out[k] = sel_id[k];
            w_out[k] = (sel_prob[k] / denom) * routed_scaling_factor;
        }
    }
}

// Padded 288-expert Top-8 router for DeepGEMM Mega MoE (reads live row count on device for CUDA graph safety).
__global__ void router_288_top8_padded_kernel(const float* __restrict__ logits,
                                              const float* __restrict__ bias,
                                              const int32_t* __restrict__ live_rows,
                                              int32_t* __restrict__ topk_ids,
                                              float* __restrict__ topk_weights,
                                              int padded_rows,
                                              int num_experts,
                                              float routed_scaling_factor) {
    const int tok = blockIdx.x;
    if (tok >= padded_rows) return;
    const int lane = threadIdx.x;
    if (lane >= 32) return;

    const int live = *live_rows;
    if (tok >= live) {
        if (lane < 8) {
            topk_ids[static_cast<size_t>(tok) * 8 + lane] = -1;
            topk_weights[static_cast<size_t>(tok) * 8 + lane] = 0.0f;
        }
        return;
    }

    __shared__ float s_prob[288];
    __shared__ float s_score[288];

    const float* row = logits + static_cast<size_t>(tok) * num_experts;
    for (int e = lane; e < num_experts; e += 32) {
        const float p = 1.0f / (1.0f + expf(-row[e]));
        s_prob[e] = p;
        s_score[e] = p + bias[e];
    }
    __syncwarp();

    if (lane == 0) {
        int sel_id[8];
        float sel_prob[8];
        float sum_prob = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < num_experts; ++e) {
                const float sc = s_score[e];
                if (sc > best_s) {
                    best_s = sc;
                    best_e = e;
                }
            }
            sel_id[k] = best_e;
            sel_prob[k] = s_prob[best_e];
            sum_prob += sel_prob[k];
            s_score[best_e] = -1e38f;
        }
        const float denom = sum_prob + 1e-20f;
        int32_t* id_out = topk_ids + static_cast<size_t>(tok) * 8;
        float* w_out = topk_weights + static_cast<size_t>(tok) * 8;
        for (int k = 0; k < 8; ++k) {
            id_out[k] = sel_id[k];
            w_out[k] = (sel_prob[k] / denom) * routed_scaling_factor;
        }
    }
}

// MTP Layer 45 fused_eh_norm:
//   if positions[t] == 0: emb = 0
//   out[t, 0..H)   = RMSNorm(emb[t], enorm_w, eps)
//   out[t, H..2H)  = RMSNorm(prev_h[t], hnorm_w, eps)
__global__ __launch_bounds__(256) void mtp_fused_eh_norm_kernel(
    const int32_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ embeds,
    const __nv_bfloat16* __restrict__ prev_h,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    int num_tokens,
    int hidden_size,
    float eps) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool zero_emb = (positions[tok] == 0);

    __shared__ float s_e[8];
    __shared__ float s_h[8];

    const __nv_bfloat16* e_row = embeds + static_cast<size_t>(tok) * hidden_size;
    const __nv_bfloat16* h_row = prev_h + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* o_row = out_2h + static_cast<size_t>(tok) * (2 * static_cast<size_t>(hidden_size));

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (int c = tid; c < hidden_size; c += blockDim.x) {
        const float ev = zero_emb ? 0.0f : __bfloat162float(e_row[c]);
        const float hv = __bfloat162float(h_row[c]);
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq_e += __shfl_down_sync(0xffffffffu, sq_e, off);
        sq_h += __shfl_down_sync(0xffffffffu, sq_h, off);
    }
    if (lane == 0) {
        s_e[warp] = sq_e;
        s_h[warp] = sq_h;
    }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_e[lane] : 0.0f;
        float th = (lane < 8) ? s_h[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            te += __shfl_down_sync(0xffffffffu, te, off);
            th += __shfl_down_sync(0xffffffffu, th, off);
        }
        if (lane == 0) {
            s_e[0] = rsqrtf(te / static_cast<float>(hidden_size) + eps);
            s_h[0] = rsqrtf(th / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();
    const float rstd_e = s_e[0];
    const float rstd_h = s_h[0];
    for (int c = tid; c < hidden_size; c += blockDim.x) {
        const float ev = zero_emb ? 0.0f : __bfloat162float(e_row[c]);
        const float hv = __bfloat162float(h_row[c]);
        o_row[c] = __float2bfloat16_rn(ev * rstd_e * __bfloat162float(enorm_w[c]));
        o_row[hidden_size + c] = __float2bfloat16_rn(hv * rstd_h * __bfloat162float(hnorm_w[c]));
    }
}

}  // namespace

extern "C" int glm53f_pad_512_to_576_fp8(cudaStream_t stream,
                                         const void* src_bf16,
                                         void* dst_fp8,
                                         int num_rows,
                                         float inv_scale) {
    if (!src_bf16 || !dst_fp8 || num_rows <= 0) return 0;
    pad_512_to_576_fp8_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_fp8_e4m3*>(dst_fp8),
        num_rows,
        inv_scale);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_transpose_pad_q_512_to_576_fp8(cudaStream_t stream,
                                                     const void* src_bf16,
                                                     void* dst_fp8,
                                                     int num_rows,
                                                     int num_heads,
                                                     float inv_scale) {
    if (!src_bf16 || !dst_fp8 || num_rows <= 0 || num_heads <= 0) return 0;
    const dim3 grid(static_cast<unsigned>(num_rows), static_cast<unsigned>(num_heads), 1);
    transpose_pad_q_512_to_576_fp8_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<__nv_fp8_e4m3*>(dst_fp8),
        num_rows,
        num_heads,
        inv_scale);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_scatter_nope_kv_fp8(cudaStream_t stream,
                                          const void* src_bf16,
                                          const int32_t* locations,
                                          void* kv_cache_fp8,
                                          int num_rows,
                                          float inv_scale) {
    if (!src_bf16 || !locations || !kv_cache_fp8 || num_rows <= 0) return 0;
    scatter_nope_kv_fp8_kernel<<<static_cast<unsigned>(num_rows), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        locations,
        static_cast<__nv_fp8_e4m3*>(kv_cache_fp8),
        num_rows,
        inv_scale);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_swiglu_clamped_bf16(cudaStream_t stream,
                                          const void* gate_up_bf16,
                                          void* out_bf16,
                                          int num_rows,
                                          int width,
                                          float limit) {
    if (!gate_up_bf16 || !out_bf16 || num_rows <= 0 || width <= 0 || limit <= 0.0f) return 0;
    const size_t total = static_cast<size_t>(num_rows) * width;
    const unsigned threads = 256;
    unsigned blocks = static_cast<unsigned>((total + threads - 1) / threads);
    if (blocks > 65535u) blocks = 65535u;
    swiglu_clamped_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        num_rows,
        width,
        limit);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_swiglu_clamped_interleaved_bf16(cudaStream_t stream,
                                                      const void* gate_up_bf16,
                                                      void* out_bf16,
                                                      int num_rows,
                                                      int width,
                                                      float limit) {
    if (!gate_up_bf16 || !out_bf16 || num_rows <= 0 || width <= 0 || (width & 7) != 0 || limit <= 0.0f) return 0;
    const size_t total = static_cast<size_t>(num_rows) * width;
    const unsigned threads = 256;
    unsigned blocks = static_cast<unsigned>((total + threads - 1) / threads);
    if (blocks > 65535u) blocks = 65535u;
    swiglu_clamped_interleaved_bf16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        num_rows,
        width,
        limit);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_router_288_top8(cudaStream_t stream,
                                      const float* logits_f32,
                                      const float* bias_f32,
                                      int32_t* topk_ids,
                                      float* topk_weights,
                                      int num_tokens,
                                      int num_experts,
                                      float routed_scaling_factor) {
    if (!logits_f32 || !bias_f32 || !topk_ids || !topk_weights ||
        num_tokens <= 0 || num_experts <= 0 || num_experts > 288) {
        return 0;
    }
    router_288_top8_kernel<<<static_cast<unsigned>(num_tokens), 32, 0, stream>>>(
        logits_f32, bias_f32, topk_ids, topk_weights, num_tokens, num_experts, routed_scaling_factor);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_router_288_top8_padded(cudaStream_t stream,
                                             const float* logits_f32,
                                             const float* bias_f32,
                                             const int32_t* live_rows,
                                             int32_t* topk_ids,
                                             float* topk_weights,
                                             int padded_rows,
                                             int num_experts,
                                             float routed_scaling_factor) {
    if (!logits_f32 || !bias_f32 || !live_rows || !topk_ids || !topk_weights ||
        padded_rows <= 0 || num_experts <= 0 || num_experts > 288) {
        return 0;
    }
    router_288_top8_padded_kernel<<<static_cast<unsigned>(padded_rows), 32, 0, stream>>>(
        logits_f32, bias_f32, live_rows, topk_ids, topk_weights, padded_rows, num_experts, routed_scaling_factor);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_mtp_fused_eh_norm(cudaStream_t stream,
                                        const int32_t* positions,
                                        const void* embeds_bf16,
                                        const void* prev_h_bf16,
                                        const void* enorm_w_bf16,
                                        const void* hnorm_w_bf16,
                                        void* out_2h_bf16,
                                        int num_tokens,
                                        int hidden_size,
                                        float eps) {
    if (!positions || !embeds_bf16 || !prev_h_bf16 || !enorm_w_bf16 || !hnorm_w_bf16 || !out_2h_bf16 ||
        num_tokens <= 0 || hidden_size <= 0) {
        return 0;
    }
    mtp_fused_eh_norm_kernel<<<static_cast<unsigned>(num_tokens), 256, 0, stream>>>(
        positions,
        static_cast<const __nv_bfloat16*>(embeds_bf16),
        static_cast<const __nv_bfloat16*>(prev_h_bf16),
        static_cast<const __nv_bfloat16*>(enorm_w_bf16),
        static_cast<const __nv_bfloat16*>(hnorm_w_bf16),
        static_cast<__nv_bfloat16*>(out_2h_bf16),
        num_tokens,
        hidden_size,
        eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
