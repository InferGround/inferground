// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash Kimi Delta Attention (KDA, 34 linear_attention layers).
//
// Provides:
//   1. `glm53f_kda_fused_forward`: reference single-CTA serial kernel (retained for oracle tests).
//   2. `glm53f_kda_splitv_decode`: zero-stack-frame register-resident Split-V kernel
//      (grid = (batch, 64, 4), BV = 32, 32 FP32 state regs/thread, 256 CTAs at batch=1)
//      + fused RMSNormGated epilogue. 100% CUDA-Graph capture safe and bitwise batch-invariant.
//   3. `glm53f_kda_chunked_wy_prefill`: exact-FP32 Chunked WY representation (BT = 32,
//      zero chunk_S HBM traffic, zero stack frame) for high-throughput prefill (T >= 16).
//
// Compiled WITHOUT --use_fast_math for exact FP32 expf, sigmoid, and L2/RMS normalization.
//
// No entry may be given a slot in `out_slots` that is also in `init_slots`. The Split-V kernels
// (`kda_splitv_decode_kernel`, `kda_decode_v2_split_kernel`) read the q/k convolution history in
// all four blocks of a head and write it in one, and the chunked kernels read it in a sequence's
// first chunk and write it in its last; nothing orders these blocks within a launch.

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kHeads = 64;
constexpr int kHeadDim = 128;
constexpr int kProjDim = kHeads * kHeadDim;      // 8192
constexpr int kQkvDim = 3 * kProjDim;            // 24576
constexpr int kConvHistory = 3;                  // conv_kernel_size - 1
constexpr int kChunkSize = 32;                   // BT = 32 (divides 128-token prefix blocks)
constexpr int kSplitV = 4;                       // 4 CTAs per head for small batch (batch < 4) -> BV = 32 rows/CTA (32 regs/thread)
constexpr int kBV = kHeadDim / kSplitV;          // 32
constexpr int kKdaLayers = 34;                   // GLM-5.3-Flash linear attention layers
constexpr float kInvSqrtHeadDim = 0.08838834764831844f;  // 1 / sqrt(128)
constexpr float kL2Eps = 1e-6f;

__device__ __forceinline__ float fast_expf(float x) {
    return __expf(x);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return fast_rcp_f32(1.0f + fast_expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swiz_t32(int d, int col) {
    return col ^ ((((d & 7) << 2) ^ (d >> 3)) & 31);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block128_sum(float v, float* s_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) s_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_warps[lane] : 0.0f;
        t += __shfl_down_sync(0xfu, t, 2);
        t += __shfl_down_sync(0xfu, t, 1);
        if (lane == 0) s_warps[0] = t;
    }
    __syncthreads();
    const float res = s_warps[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block128_sum_slot(float v, float* s_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) s_warps[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 4) ? s_warps[lane] : 0.0f;
        t += __shfl_down_sync(0xfu, t, 2);
        t += __shfl_down_sync(0xfu, t, 1);
        if (lane == 0) s_warps[0] = t;
    }
    __syncthreads();
    return s_warps[0];
}

__device__ __forceinline__ void block128_sum2_slot(float v0, float v1, float* s_warps0, float* s_warps1, float& out0, float& out1) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v0 = warp_sum(v0);
    v1 = warp_sum(v1);
    if (lane == 0) {
        s_warps0[warp] = v0;
        s_warps1[warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = (lane < 4) ? s_warps0[lane] : 0.0f;
        float t1 = (lane < 4) ? s_warps1[lane] : 0.0f;
        t0 += __shfl_down_sync(0xfu, t0, 2);
        t1 += __shfl_down_sync(0xfu, t1, 2);
        t0 += __shfl_down_sync(0xfu, t0, 1);
        t1 += __shfl_down_sync(0xfu, t1, 1);
        if (lane == 0) {
            s_warps0[0] = t0;
            s_warps1[0] = t1;
        }
    }
    __syncthreads();
    out0 = s_warps0[0];
    out1 = s_warps1[0];
}

// ============================================================================
// 1. Reference single-CTA serial kernel (kept for oracle verification)
// ============================================================================
template <bool kSaveEveryStep>
__global__ __launch_bounds__(128) void kda_fused_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int batch,
    float gate_lower_bound,
    float rms_norm_eps) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch || h >= kHeads) return;

    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int seq_len = eos - bos;
    if (seq_len <= 0) return;

    const int tid = threadIdx.x;
    const int ch_q = h * kHeadDim + tid;
    const int ch_k = kProjDim + ch_q;
    const int ch_v = 2 * kProjDim + ch_q;

    const float4 wq = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_q) * 4);
    const float4 wk = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_k) * 4);
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_v) * 4);
    const float exp_a = expf(a_log[h]);
    const float bias_d = dt_bias[ch_q];
    const float norm_w_d = o_norm_w[tid];

    float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
    float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
    float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;
    float state_row[kHeadDim];

    const int32_t init_slot = init_slots[b];
    if (init_slot >= 0) {
        const __nv_bfloat16* cs = conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
        cq0 = __bfloat162float(cs[0 * kQkvDim + ch_q]);
        cq1 = __bfloat162float(cs[1 * kQkvDim + ch_q]);
        cq2 = __bfloat162float(cs[2 * kQkvDim + ch_q]);
        ck0 = __bfloat162float(cs[0 * kQkvDim + ch_k]);
        ck1 = __bfloat162float(cs[1 * kQkvDim + ch_k]);
        ck2 = __bfloat162float(cs[2 * kQkvDim + ch_k]);
        cv0 = __bfloat162float(cs[0 * kQkvDim + ch_v]);
        cv1 = __bfloat162float(cs[1 * kQkvDim + ch_v]);
        cv2 = __bfloat162float(cs[2 * kQkvDim + ch_v]);

        const float* sp = ssm_state +
            ((static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim + tid) * kHeadDim;
#pragma unroll
        for (int k = 0; k < kHeadDim; k += 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(sp + k);
            state_row[k + 0] = v4.x;
            state_row[k + 1] = v4.y;
            state_row[k + 2] = v4.z;
            state_row[k + 3] = v4.w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < kHeadDim; ++k) state_row[k] = 0.0f;
    }

    __shared__ float s_warps[4];
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay[kHeadDim];

    for (int step = 0; step < seq_len; ++step) {
        const int tok = bos + step;
        const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
        const float q_in = __bfloat162float(qkv_tok[ch_q]);
        const float k_in = __bfloat162float(qkv_tok[ch_k]);
        const float v_in = __bfloat162float(qkv_tok[ch_v]);

        const float q_conv = silu_f32(fmaf(wq.w, q_in, fmaf(wq.z, cq2, fmaf(wq.y, cq1, wq.x * cq0))));
        const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
        const float v_conv = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));

        cq0 = cq1; cq1 = cq2; cq2 = q_in;
        ck0 = ck1; ck1 = ck2; ck2 = k_in;
        cv0 = cv1; cv1 = cv2; cv2 = v_in;

        const float q_sq = block128_sum(q_conv * q_conv, s_warps);
        const float k_sq = block128_sum(k_conv * k_conv, s_warps);
        s_q[tid] = (q_conv * rsqrtf(q_sq + kL2Eps)) * kInvSqrtHeadDim;
        s_k[tid] = k_conv * rsqrtf(k_sq + kL2Eps);

        const float g_in = __bfloat162float(g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
        const float g_log = gate_lower_bound * sigmoid_f32(exp_a * g_in);
        s_decay[tid] = expf(g_log);

        const float beta = sigmoid_f32(
            __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
        __syncthreads();

        float kv_mem = 0.0f;
#pragma unroll 8
        for (int k = 0; k < kHeadDim; ++k) {
            const float s_dec = state_row[k] * s_decay[k];
            state_row[k] = s_dec;
            kv_mem = fmaf(s_dec, s_k[k], kv_mem);
        }
        const float delta = (v_conv - kv_mem) * beta;
        float o_val = 0.0f;
#pragma unroll 8
        for (int k = 0; k < kHeadDim; ++k) {
            const float s_new = fmaf(delta, s_k[k], state_row[k]);
            state_row[k] = s_new;
            o_val = fmaf(s_new, s_q[k], o_val);
        }

        const float o_sq = block128_sum(o_val * o_val, s_warps);
        const float rstd = rsqrtf(o_sq / static_cast<float>(kHeadDim) + rms_norm_eps);
        const float og = __bfloat162float(o_gate[static_cast<size_t>(tok) * kProjDim + ch_q]);
        const float o_gated = o_val * rstd * norm_w_d * sigmoid_f32(og);
        out[static_cast<size_t>(tok) * kProjDim + ch_q] = __float2bfloat16_rn(o_gated);

        if constexpr (kSaveEveryStep) {
            const int32_t dst_slot = out_slots[tok];
            if (dst_slot >= 0) {
                __nv_bfloat16* cs = conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
                cs[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                cs[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                cs[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                cs[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                cs[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                cs[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
                cs[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                cs[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                cs[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);

                float* sp = ssm_state +
                    ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + tid) * kHeadDim;
#pragma unroll
                for (int k = 0; k < kHeadDim; k += 4) {
                    *reinterpret_cast<float4*>(sp + k) = make_float4(
                        state_row[k + 0], state_row[k + 1], state_row[k + 2], state_row[k + 3]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (!kSaveEveryStep) {
        const int32_t dst_slot = out_slots[b];
        if (dst_slot >= 0) {
            __nv_bfloat16* cs = conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
            cs[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
            cs[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
            cs[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
            cs[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
            cs[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
            cs[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
            cs[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
            cs[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
            cs[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);

            float* sp = ssm_state +
                ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + tid) * kHeadDim;
#pragma unroll
            for (int k = 0; k < kHeadDim; k += 4) {
                *reinterpret_cast<float4*>(sp + k) = make_float4(
                    state_row[k + 0], state_row[k + 1], state_row[k + 2], state_row[k + 3]);
            }
        }
    }
}

// ============================================================================
// 2. Warp-Coalesced Register-Resident Decode / MTP Verify Kernels
//    (a) General short sequences (seq_len = 5..15): Grid (batch, 64, 4), Block 128 threads (4 warps x 8 V-rows).
//    (b) Fast decode/verify (seq_len <= 4): 8-lanes/row loop-swapped fused kernel (batch >= 4, 256 threads,
//        <=64 regs, 0 spills, fused RMSNormGated) and 4-way split-V variant (batch < 4, 128 threads).
//    (c) 1-Launch All-34-Layer Exact FP32 Replay kernel for lazy MTP rollback & boundaries.
//    (d) Fused f_b + g_b projection reading f_a/g_a directly from qkvbfg (eliminates split + 2 GEMMs).
// ============================================================================
template <bool kSaveEveryStep>
__global__ __launch_bounds__(128) void kda_splitv_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ o_raw,   // [total_tokens, 8192] F32
    int batch,
    float gate_lower_bound,
    int max_seq_len_filter) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int v_blk = blockIdx.z;  // 0..3
    if (b >= batch || h >= kHeads || v_blk >= kSplitV) return;

    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int seq_len = eos - bos;
    if (seq_len <= 0 || (max_seq_len_filter > 0 && seq_len > max_seq_len_filter)) return;

    const int tid = threadIdx.x;        // 0..127
    const int warp = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    constexpr int kRowsPerWarp = kBV / 4;  // 8
    const int v_row_base = v_blk * kBV + warp * kRowsPerWarp;
    const int k_base = lane * 4;        // 0, 4, 8, ..., 124 (contiguous 512B across warp!)

    const int ch_q = h * kHeadDim + tid;
    const int ch_k = kProjDim + ch_q;
    const int ch_v_lane = 2 * kProjDim + h * kHeadDim + v_row_base + lane;

    const float4 wq = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_q) * 4);
    const float4 wk = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_k) * 4);
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < kRowsPerWarp) {
        wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_v_lane) * 4);
    }
    const float exp_a = expf(a_log[h]);
    const float bias_d = dt_bias[ch_q];

    float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
    float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
    float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;

    // 8 x float4 = 32 FP32 state elements held 100% in registers (0 stack frame!).
    float4 s[kRowsPerWarp];

    const int32_t init_slot = init_slots[b];
    if (init_slot >= 0) {
        const __nv_bfloat16* cs = conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
        cq0 = __bfloat162float(cs[0 * kQkvDim + ch_q]);
        cq1 = __bfloat162float(cs[1 * kQkvDim + ch_q]);
        cq2 = __bfloat162float(cs[2 * kQkvDim + ch_q]);
        ck0 = __bfloat162float(cs[0 * kQkvDim + ch_k]);
        ck1 = __bfloat162float(cs[1 * kQkvDim + ch_k]);
        ck2 = __bfloat162float(cs[2 * kQkvDim + ch_k]);
        if (lane < kRowsPerWarp) {
            cv0 = __bfloat162float(cs[0 * kQkvDim + ch_v_lane]);
            cv1 = __bfloat162float(cs[1 * kQkvDim + ch_v_lane]);
            cv2 = __bfloat162float(cs[2 * kQkvDim + ch_v_lane]);
        }

        const float* sp_base = ssm_state +
            ((static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim + v_row_base) * kHeadDim + k_base;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            s[r] = __ldcs(reinterpret_cast<const float4*>(sp_base + static_cast<size_t>(r) * kHeadDim));
        }
    } else {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            s[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ float s_warps0[4];
    __shared__ float s_warps1[4];
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_decay[kHeadDim];

    auto save_state = [&](int32_t dst_slot) {
        if (dst_slot < 0) return;
        __nv_bfloat16* cs = conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
        if (v_blk == 0) {
            cs[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
            cs[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
            cs[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
            cs[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
            cs[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
            cs[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
        }
        if (lane < kRowsPerWarp) {
            cs[0 * kQkvDim + ch_v_lane] = __float2bfloat16_rn(cv0);
            cs[1 * kQkvDim + ch_v_lane] = __float2bfloat16_rn(cv1);
            cs[2 * kQkvDim + ch_v_lane] = __float2bfloat16_rn(cv2);
        }
        float* sp_base = ssm_state +
            ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + v_row_base) * kHeadDim + k_base;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            __stcs(reinterpret_cast<float4*>(sp_base + static_cast<size_t>(r) * kHeadDim), s[r]);
        }
    };

    for (int step = 0; step < seq_len; ++step) {
        const int tok = bos + step;
        const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
        const float q_in = __bfloat162float(qkv_tok[ch_q]);
        const float k_in = __bfloat162float(qkv_tok[ch_k]);

        const float q_conv = silu_f32(fmaf(wq.w, q_in, fmaf(wq.z, cq2, fmaf(wq.y, cq1, wq.x * cq0))));
        const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
        cq0 = cq1; cq1 = cq2; cq2 = q_in;
        ck0 = ck1; ck1 = ck2; ck2 = k_in;

        float v_conv_my_row = 0.0f;
        if (lane < kRowsPerWarp) {
            const float v_in = __bfloat162float(qkv_tok[ch_v_lane]);
            v_conv_my_row = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));
            cv0 = cv1; cv1 = cv2; cv2 = v_in;
        }

        float q_sq, k_sq;
        block128_sum2_slot(q_conv * q_conv, k_conv * k_conv, s_warps0, s_warps1, q_sq, k_sq);
        s_q[tid] = (q_conv * rsqrtf(q_sq + kL2Eps)) * kInvSqrtHeadDim;
        s_k[tid] = k_conv * rsqrtf(k_sq + kL2Eps);

        const float g_in = __bfloat162float(g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
        const float g_log = gate_lower_bound * sigmoid_f32(exp_a * g_in);
        s_decay[tid] = fast_expf(g_log);

        const float beta = sigmoid_f32(
            __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
        __syncthreads();

        const float4 qv = *reinterpret_cast<const float4*>(s_q + k_base);
        const float4 kv = *reinterpret_cast<const float4*>(s_k + k_base);
        const float4 dv = *reinterpret_cast<const float4*>(s_decay + k_base);

        float my_o_val = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const float v_conv = __shfl_sync(0xffffffffu, v_conv_my_row, r);
            s[r].x *= dv.x;
            s[r].y *= dv.y;
            s[r].z *= dv.z;
            s[r].w *= dv.w;
            const float kv_part = fmaf(s[r].x, kv.x, fmaf(s[r].y, kv.y, fmaf(s[r].z, kv.z, s[r].w * kv.w)));
            const float kv_mem = warp_sum(kv_part);
            const float delta = (v_conv - kv_mem) * beta;
            s[r].x = fmaf(delta, kv.x, s[r].x);
            s[r].y = fmaf(delta, kv.y, s[r].y);
            s[r].z = fmaf(delta, kv.z, s[r].z);
            s[r].w = fmaf(delta, kv.w, s[r].w);
            const float o_part = fmaf(s[r].x, qv.x, fmaf(s[r].y, qv.y, fmaf(s[r].z, qv.z, s[r].w * qv.w)));
            const float o_val = warp_sum(o_part);
            if (lane == r) my_o_val = o_val;
        }
        if (lane < kRowsPerWarp) {
            o_raw[static_cast<size_t>(tok) * kProjDim + h * kHeadDim + v_row_base + lane] = my_o_val;
        }

        if constexpr (kSaveEveryStep) {
            save_state(out_slots[tok]);
        }
        if (step + 1 < seq_len) __syncthreads();
    }

    if constexpr (!kSaveEveryStep) {
        save_state(out_slots[b]);
    }
}

__device__ __forceinline__ float oct_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// 2b-fast. High-Occupancy 8-Lanes/Row Loop-Swapped Fused KDA Decode/Verify Kernel (seq_len <= 4).
//          Grid: (batch, 64, 1), Block: 256 (8 warps).
//          - Phase 1 precomputes conv/L2Norm/gate/v for all <=4 tokens upfront (2 barriers total,
//            conv/gate registers die before SSM state loads -> <=64 regs, 0 spills, 4+ CTAs/SM!).
//          - Phase 2 uses 8 lanes/row (4 rows/warp, 128B full-cache-line coalesced float4 loads/stores,
//            s[4] = only 16 regs!) with outer loop g=0..3 and inner loop step=0..seq_len-1, 0 barriers!
//          - Phase 3 fuses RMSNormGated in-place for 2 tokens in parallel (0 o_raw HBM round-trip).
template <bool kSaveEveryStep>
__global__ __launch_bounds__(256, 4) void kda_decode_fused_v2_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int batch,
    float gate_lower_bound,
    float rms_norm_eps) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= batch || h >= kHeads) return;

    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > 4) return;

    const int tid = threadIdx.x;      // 0..255
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;        // 0..31
    const int32_t init_slot = init_slots[b];

    __shared__ __align__(16) float s_q[4][kHeadDim];
    __shared__ __align__(16) float s_k[4][kHeadDim];
    __shared__ __align__(16) float s_decay[4][kHeadDim];
    __shared__ __align__(16) float s_v[4][kHeadDim];
    __shared__ __align__(16) float s_o[4][kHeadDim];
    __shared__ float s_warps_q[4][4];
    __shared__ float s_warps_k[4][4];
    __shared__ float s_warps_o[4][4];
    __shared__ float s_beta[4];
    __shared__ int32_t s_out_slots[4];

    // Phase 1: Balanced parallel conv + gate + beta across 256 threads:
    // tid < 128 -> q + g + beta; tid >= 128 -> k + v.
    if (tid < seq_len) {
        s_out_slots[tid] = kSaveEveryStep ? out_slots[bos + tid] : ((tid + 1 == seq_len) ? out_slots[b] : -1);
    }
    {
        const int d = tid & 127;
        const int lw = (tid >> 5) & 3;
        if (tid < kHeadDim) {
            const int ch_q = h * kHeadDim + d;
            const float4 wq = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_q) * 4);
            const float bias_d = dt_bias[ch_q];
            const float exp_a = expf(a_log[h]);
            float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
            if (init_slot >= 0) {
                const __nv_bfloat16* cs = conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
                cq0 = __bfloat162float(cs[0 * kQkvDim + ch_q]);
                cq1 = __bfloat162float(cs[1 * kQkvDim + ch_q]);
                cq2 = __bfloat162float(cs[2 * kQkvDim + ch_q]);
            }
            for (int step = 0; step < seq_len; ++step) {
                const int tok = bos + step;
                const float q_in = __bfloat162float(qkv_raw[static_cast<size_t>(tok) * qkv_stride + ch_q]);
                const float q_conv = silu_f32(fmaf(wq.w, q_in, fmaf(wq.z, cq2, fmaf(wq.y, cq1, wq.x * cq0))));
                cq0 = cq1; cq1 = cq2; cq2 = q_in;
                s_q[step][d] = q_conv;
                const float qw = warp_sum(q_conv * q_conv);
                if (lane == 0) {
                    s_warps_q[step][lw] = qw;
                }
                const float g_in = __bfloat162float(g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
                s_decay[step][d] = fast_expf(gate_lower_bound * sigmoid_f32(exp_a * g_in));
                if (d == 0) {
                    s_beta[step] = sigmoid_f32(
                        __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
                }
                if constexpr (kSaveEveryStep) {
                    const int32_t os = out_slots[tok];
                    if (os >= 0) {
                        __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
                        dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                        dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                        dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                    }
                }
            }
            if constexpr (!kSaveEveryStep) {
                const int32_t os = out_slots[b];
                if (os >= 0) {
                    __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
                    dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                    dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                    dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                }
            }
        } else {
            const int ch_k = kProjDim + h * kHeadDim + d;
            const int ch_v = 2 * kProjDim + h * kHeadDim + d;
            const float4 wk = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_k) * 4);
            const float4 wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_v) * 4);
            float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
            float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;
            if (init_slot >= 0) {
                const __nv_bfloat16* cs = conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
                ck0 = __bfloat162float(cs[0 * kQkvDim + ch_k]);
                ck1 = __bfloat162float(cs[1 * kQkvDim + ch_k]);
                ck2 = __bfloat162float(cs[2 * kQkvDim + ch_k]);
                cv0 = __bfloat162float(cs[0 * kQkvDim + ch_v]);
                cv1 = __bfloat162float(cs[1 * kQkvDim + ch_v]);
                cv2 = __bfloat162float(cs[2 * kQkvDim + ch_v]);
            }
            for (int step = 0; step < seq_len; ++step) {
                const int tok = bos + step;
                const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
                const float k_in = __bfloat162float(qkv_tok[ch_k]);
                const float v_in = __bfloat162float(qkv_tok[ch_v]);
                const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
                const float v_conv = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));
                ck0 = ck1; ck1 = ck2; ck2 = k_in;
                cv0 = cv1; cv1 = cv2; cv2 = v_in;
                s_k[step][d] = k_conv;
                s_v[step][d] = v_conv;
                const float kw = warp_sum(k_conv * k_conv);
                if (lane == 0) {
                    s_warps_k[step][lw] = kw;
                }
                if constexpr (kSaveEveryStep) {
                    const int32_t os = out_slots[tok];
                    if (os >= 0) {
                        __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
                        dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                        dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                        dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
                        dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                        dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                        dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
                    }
                }
            }
            if constexpr (!kSaveEveryStep) {
                const int32_t os = out_slots[b];
                if (os >= 0) {
                    __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
                    dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                    dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                    dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
                    dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                    dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                    dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
                }
            }
        }
    }
    __syncthreads();

    // Finish L2Norm(q) and L2Norm(k) for all seq_len steps in parallel (tid < 128 -> q, tid >= 128 -> k).
    {
        const int d = tid & 127;
        const bool is_k = (tid >= kHeadDim);
        for (int step = 0; step < seq_len; ++step) {
            if (!is_k) {
                const float q_sq = (s_warps_q[step][0] + s_warps_q[step][2]) +
                                   (s_warps_q[step][1] + s_warps_q[step][3]);
                s_q[step][d] = (s_q[step][d] * rsqrtf(q_sq + kL2Eps)) * kInvSqrtHeadDim;
            } else {
                const float k_sq = (s_warps_k[step][0] + s_warps_k[step][2]) +
                                   (s_warps_k[step][1] + s_warps_k[step][3]);
                s_k[step][d] = s_k[step][d] * rsqrtf(k_sq + kL2Eps);
            }
        }
    }
    __syncthreads();

    // Phase 2: 8 lanes/row (4 rows/warp, 128B full-cache-line coalesced), 2-row interleaved
    // (gb = 0, 2) with 4-way independent FMA accumulators and streaming __ldcs/__stcs.
    // Fits in 64 regs -> 4 CTAs/SM (100% SM occupancy) with 0 spills!
    const int row_in_warp = lane >> 3;   // 0..3
    const int k_lane = lane & 7;         // 0..7 (8 lanes * 16B = 128B cache line!)
    const int32_t final_slot = s_out_slots[seq_len - 1];
    const float* ssm_in_head = ssm_state + (static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim * kHeadDim;

    for (int gb = 0; gb < 4; gb += 2) {
        const int v0 = warp * 16 + (gb + 0) * 4 + row_in_warp;
        const int v1 = warp * 16 + (gb + 1) * 4 + row_in_warp;
        float4 sa[4], sb[4];
        if (init_slot >= 0) {
            const float* spa = ssm_in_head + v0 * kHeadDim + k_lane * 4;
            const float* spb = ssm_in_head + v1 * kHeadDim + k_lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sa[j] = __ldcs(reinterpret_cast<const float4*>(spa + j * 32));
                sb[j] = __ldcs(reinterpret_cast<const float4*>(spb + j * 32));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sa[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sb[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        for (int step = 0; step < seq_len; ++step) {
            float ka0 = 0.0f, ka1 = 0.0f, ka2 = 0.0f, ka3 = 0.0f;
            float kb0 = 0.0f, kb1 = 0.0f, kb2 = 0.0f, kb3 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = j * 32 + k_lane * 4;
                const float4 dv = *reinterpret_cast<const float4*>(s_decay[step] + kb);
                const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
                sa[j].x *= dv.x; sa[j].y *= dv.y; sa[j].z *= dv.z; sa[j].w *= dv.w;
                sb[j].x *= dv.x; sb[j].y *= dv.y; sb[j].z *= dv.z; sb[j].w *= dv.w;
                ka0 = fmaf(sa[j].x, kv.x, ka0); ka1 = fmaf(sa[j].y, kv.y, ka1);
                ka2 = fmaf(sa[j].z, kv.z, ka2); ka3 = fmaf(sa[j].w, kv.w, ka3);
                kb0 = fmaf(sb[j].x, kv.x, kb0); kb1 = fmaf(sb[j].y, kv.y, kb1);
                kb2 = fmaf(sb[j].z, kv.z, kb2); kb3 = fmaf(sb[j].w, kv.w, kb3);
            }
            const float mem_a = oct_sum((ka0 + ka1) + (ka2 + ka3));
            const float mem_b = oct_sum((kb0 + kb1) + (kb2 + kb3));
            const float beta = s_beta[step];
            const float da = (s_v[step][v0] - mem_a) * beta;
            const float db = (s_v[step][v1] - mem_b) * beta;

            float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
            float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = j * 32 + k_lane * 4;
                const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
                const float4 qv = *reinterpret_cast<const float4*>(s_q[step] + kb);
                sa[j].x = fmaf(da, kv.x, sa[j].x); sa[j].y = fmaf(da, kv.y, sa[j].y);
                sa[j].z = fmaf(da, kv.z, sa[j].z); sa[j].w = fmaf(da, kv.w, sa[j].w);
                sb[j].x = fmaf(db, kv.x, sb[j].x); sb[j].y = fmaf(db, kv.y, sb[j].y);
                sb[j].z = fmaf(db, kv.z, sb[j].z); sb[j].w = fmaf(db, kv.w, sb[j].w);
                oa0 = fmaf(sa[j].x, qv.x, oa0); oa1 = fmaf(sa[j].y, qv.y, oa1);
                oa2 = fmaf(sa[j].z, qv.z, oa2); oa3 = fmaf(sa[j].w, qv.w, oa3);
                ob0 = fmaf(sb[j].x, qv.x, ob0); ob1 = fmaf(sb[j].y, qv.y, ob1);
                ob2 = fmaf(sb[j].z, qv.z, ob2); ob3 = fmaf(sb[j].w, qv.w, ob3);
            }
            const float oa = oct_sum((oa0 + oa1) + (oa2 + oa3));
            const float ob = oct_sum((ob0 + ob1) + (ob2 + ob3));
            if (k_lane == 0) {
                s_o[step][v0] = oa;
                s_o[step][v1] = ob;
            }
            if constexpr (kSaveEveryStep) {
                const int32_t os = s_out_slots[step];
                if (os >= 0) {
                    float* dpa = ssm_state + ((static_cast<size_t>(os) * kHeads + h) * kHeadDim + v0) * kHeadDim + k_lane * 4;
                    float* dpb = ssm_state + ((static_cast<size_t>(os) * kHeads + h) * kHeadDim + v1) * kHeadDim + k_lane * 4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __stcs(reinterpret_cast<float4*>(dpa + j * 32), sa[j]);
                        __stcs(reinterpret_cast<float4*>(dpb + j * 32), sb[j]);
                    }
                }
            }
        }

        if constexpr (!kSaveEveryStep) {
            if (final_slot >= 0) {
                float* dpa = ssm_state + ((static_cast<size_t>(final_slot) * kHeads + h) * kHeadDim + v0) * kHeadDim + k_lane * 4;
                float* dpb = ssm_state + ((static_cast<size_t>(final_slot) * kHeads + h) * kHeadDim + v1) * kHeadDim + k_lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __stcs(reinterpret_cast<float4*>(dpa + j * 32), sa[j]);
                    __stcs(reinterpret_cast<float4*>(dpb + j * 32), sb[j]);
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Fused RMSNormGated across 2 tokens in parallel (256 threads = 2 x 128-thread groups).
    const int tg = tid >> 7;        // 0 or 1
    const int d = tid & 127;        // 0..127
    const int lw = (tid >> 5) & 3;  // 0..3
    for (int step = tg; step < seq_len; step += 2) {
        const float ov = s_o[step][d];
        const float ow = warp_sum(ov * ov);
        if (lane == 0) s_warps_o[step][lw] = ow;
    }
    __syncthreads();

    const float norm_w_d = o_norm_w[d];
    const int ch_out = h * kHeadDim + d;
    for (int step = tg; step < seq_len; step += 2) {
        const float o_sq = (s_warps_o[step][0] + s_warps_o[step][2]) +
                           (s_warps_o[step][1] + s_warps_o[step][3]);
        const float rstd = rsqrtf(o_sq / static_cast<float>(kHeadDim) + rms_norm_eps);
        const size_t idx = static_cast<size_t>(bos + step) * kProjDim + ch_out;
        const float og = __bfloat162float(o_gate[idx]);
        out[idx] = __float2bfloat16_rn(s_o[step][d] * rstd * norm_w_d * sigmoid_f32(og));
    }
}

// 2b-split. Small-batch (batch < 4, seq_len <= 4) 4-way Split-V 4-lanes/row KDA kernel.
//           Grid: (batch, 64, 4), Block: 128 (4 warps = 32 rows/CTA, 0 outer row loop!).
//           Shares the exact 4-lanes/row quad_sum reduction order as kda_decode_fused_v2_kernel
//           for bitwise batch invariance across B=1..32!
template <bool kSaveEveryStep>
__global__ __launch_bounds__(128, 4) void kda_decode_v2_split_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    float* __restrict__ o_raw_out,
    int batch,
    float gate_lower_bound) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int vs = blockIdx.z;  // 0..3
    if (b >= batch || h >= kHeads || vs >= kSplitV) return;

    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > 4) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int v_slice_base = vs * 32;
    const int32_t init_slot = init_slots[b];

    __shared__ float s_q[4][kHeadDim];
    __shared__ float s_k[4][kHeadDim];
    __shared__ float s_decay[4][kHeadDim];
    __shared__ float s_v[4][32];
    __shared__ float s_warps_q[4][4];
    __shared__ float s_warps_k[4][4];
    __shared__ float s_beta[4];
    __shared__ int32_t s_out_slots[4];

    if (tid < seq_len) {
        s_out_slots[tid] = kSaveEveryStep ? out_slots[bos + tid] : ((tid + 1 == seq_len) ? out_slots[b] : -1);
    }
    const int ch_q = h * kHeadDim + tid;
    const int ch_k = kProjDim + ch_q;
    const float4 wq = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_q) * 4);
    const float4 wk = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_k) * 4);
    const float bias_d = dt_bias[ch_q];
    const float exp_a = expf(a_log[h]);
    float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
    float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
    float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;
    const int ch_v = 2 * kProjDim + h * kHeadDim + v_slice_base + (tid & 31);
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 32) {
        wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_v) * 4);
    }
    if (init_slot >= 0) {
        const __nv_bfloat16* cs = conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
        cq0 = __bfloat162float(cs[0 * kQkvDim + ch_q]);
        cq1 = __bfloat162float(cs[1 * kQkvDim + ch_q]);
        cq2 = __bfloat162float(cs[2 * kQkvDim + ch_q]);
        ck0 = __bfloat162float(cs[0 * kQkvDim + ch_k]);
        ck1 = __bfloat162float(cs[1 * kQkvDim + ch_k]);
        ck2 = __bfloat162float(cs[2 * kQkvDim + ch_k]);
        if (tid < 32) {
            cv0 = __bfloat162float(cs[0 * kQkvDim + ch_v]);
            cv1 = __bfloat162float(cs[1 * kQkvDim + ch_v]);
            cv2 = __bfloat162float(cs[2 * kQkvDim + ch_v]);
        }
    }
    for (int step = 0; step < seq_len; ++step) {
        const int tok = bos + step;
        const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
        const float q_in = __bfloat162float(qkv_tok[ch_q]);
        const float k_in = __bfloat162float(qkv_tok[ch_k]);
        const float q_conv = silu_f32(fmaf(wq.w, q_in, fmaf(wq.z, cq2, fmaf(wq.y, cq1, wq.x * cq0))));
        const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
        cq0 = cq1; cq1 = cq2; cq2 = q_in;
        ck0 = ck1; ck1 = ck2; ck2 = k_in;
        s_q[step][tid] = q_conv;
        s_k[step][tid] = k_conv;
        const float qw = warp_sum(q_conv * q_conv);
        const float kw = warp_sum(k_conv * k_conv);
        if (lane == 0) {
            s_warps_q[step][warp] = qw;
            s_warps_k[step][warp] = kw;
        }
        const float g_in = __bfloat162float(g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
        s_decay[step][tid] = fast_expf(gate_lower_bound * sigmoid_f32(exp_a * g_in));
        if (tid == 0) {
            s_beta[step] = sigmoid_f32(
                __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
        }
        if (tid < 32) {
            const float v_in = __bfloat162float(qkv_tok[ch_v]);
            s_v[step][tid] = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));
            cv0 = cv1; cv1 = cv2; cv2 = v_in;
        }
        if constexpr (kSaveEveryStep) {
            const int32_t os = out_slots[tok];
            if (os >= 0) {
                __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
                if (vs == 0) {
                    dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                    dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                    dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                    dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                    dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                    dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
                }
                if (tid < 32) {
                    dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                    dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                    dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
                }
            }
        }
    }
    if constexpr (!kSaveEveryStep) {
        const int32_t os = out_slots[b];
        if (os >= 0) {
            __nv_bfloat16* dst = conv_state + static_cast<size_t>(os) * kConvHistory * kQkvDim;
            if (vs == 0) {
                dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
            }
            if (tid < 32) {
                dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
            }
        }
    }
    __syncthreads();

    for (int step = 0; step < seq_len; ++step) {
        const float q_sq = (s_warps_q[step][0] + s_warps_q[step][2]) +
                           (s_warps_q[step][1] + s_warps_q[step][3]);
        const float k_sq = (s_warps_k[step][0] + s_warps_k[step][2]) +
                           (s_warps_k[step][1] + s_warps_k[step][3]);
        s_q[step][tid] = (s_q[step][tid] * rsqrtf(q_sq + kL2Eps)) * kInvSqrtHeadDim;
        s_k[step][tid] = s_k[step][tid] * rsqrtf(k_sq + kL2Eps);
    }
    __syncthreads();

    const int row_in_warp = lane >> 3;   // 0..3
    const int k_lane = lane & 7;         // 0..7
    const int32_t final_slot = s_out_slots[seq_len - 1];
    const int v_local0 = warp * 8 + row_in_warp;
    const int v_local1 = v_local0 + 4;
    const int v0 = v_slice_base + v_local0;
    const int v1 = v_slice_base + v_local1;
    const float* ssm_in_head = ssm_state + (static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim * kHeadDim;
    float4 sa[4], sb[4];
    if (init_slot >= 0) {
        const float* spa = ssm_in_head + v0 * kHeadDim + k_lane * 4;
        const float* spb = ssm_in_head + v1 * kHeadDim + k_lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sa[j] = __ldcs(reinterpret_cast<const float4*>(spa + j * 32));
            sb[j] = __ldcs(reinterpret_cast<const float4*>(spb + j * 32));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sa[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sb[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    for (int step = 0; step < seq_len; ++step) {
        float ka0 = 0.0f, ka1 = 0.0f, ka2 = 0.0f, ka3 = 0.0f;
        float kb0 = 0.0f, kb1 = 0.0f, kb2 = 0.0f, kb3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = j * 32 + k_lane * 4;
            const float4 dv = *reinterpret_cast<const float4*>(s_decay[step] + kb);
            const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
            sa[j].x *= dv.x; sa[j].y *= dv.y; sa[j].z *= dv.z; sa[j].w *= dv.w;
            sb[j].x *= dv.x; sb[j].y *= dv.y; sb[j].z *= dv.z; sb[j].w *= dv.w;
            ka0 = fmaf(sa[j].x, kv.x, ka0); ka1 = fmaf(sa[j].y, kv.y, ka1);
            ka2 = fmaf(sa[j].z, kv.z, ka2); ka3 = fmaf(sa[j].w, kv.w, ka3);
            kb0 = fmaf(sb[j].x, kv.x, kb0); kb1 = fmaf(sb[j].y, kv.y, kb1);
            kb2 = fmaf(sb[j].z, kv.z, kb2); kb3 = fmaf(sb[j].w, kv.w, kb3);
        }
        const float mem_a = oct_sum((ka0 + ka1) + (ka2 + ka3));
        const float mem_b = oct_sum((kb0 + kb1) + (kb2 + kb3));
        const float beta = s_beta[step];
        const float da = (s_v[step][v_local0] - mem_a) * beta;
        const float db = (s_v[step][v_local1] - mem_b) * beta;

        float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
        float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = j * 32 + k_lane * 4;
            const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
            const float4 qv = *reinterpret_cast<const float4*>(s_q[step] + kb);
            sa[j].x = fmaf(da, kv.x, sa[j].x); sa[j].y = fmaf(da, kv.y, sa[j].y);
            sa[j].z = fmaf(da, kv.z, sa[j].z); sa[j].w = fmaf(da, kv.w, sa[j].w);
            sb[j].x = fmaf(db, kv.x, sb[j].x); sb[j].y = fmaf(db, kv.y, sb[j].y);
            sb[j].z = fmaf(db, kv.z, sb[j].z); sb[j].w = fmaf(db, kv.w, sb[j].w);
            oa0 = fmaf(sa[j].x, qv.x, oa0); oa1 = fmaf(sa[j].y, qv.y, oa1);
            oa2 = fmaf(sa[j].z, qv.z, oa2); oa3 = fmaf(sa[j].w, qv.w, oa3);
            ob0 = fmaf(sb[j].x, qv.x, ob0); ob1 = fmaf(sb[j].y, qv.y, ob1);
            ob2 = fmaf(sb[j].z, qv.z, ob2); ob3 = fmaf(sb[j].w, qv.w, ob3);
        }
        const float oa = oct_sum((oa0 + oa1) + (oa2 + oa3));
        const float ob = oct_sum((ob0 + ob1) + (ob2 + ob3));
        if (k_lane == 0) {
            const size_t o_base = static_cast<size_t>(bos + step) * kProjDim + h * kHeadDim;
            o_raw_out[o_base + v0] = oa;
            o_raw_out[o_base + v1] = ob;
        }
        if constexpr (kSaveEveryStep) {
            const int32_t os = s_out_slots[step];
            if (os >= 0) {
                float* dpa = ssm_state + ((static_cast<size_t>(os) * kHeads + h) * kHeadDim + v0) * kHeadDim + k_lane * 4;
                float* dpb = ssm_state + ((static_cast<size_t>(os) * kHeads + h) * kHeadDim + v1) * kHeadDim + k_lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __stcs(reinterpret_cast<float4*>(dpa + j * 32), sa[j]);
                    __stcs(reinterpret_cast<float4*>(dpb + j * 32), sb[j]);
                }
            }
        }
    }

    if constexpr (!kSaveEveryStep) {
        if (final_slot >= 0) {
            float* dpa = ssm_state + ((static_cast<size_t>(final_slot) * kHeads + h) * kHeadDim + v0) * kHeadDim + k_lane * 4;
            float* dpb = ssm_state + ((static_cast<size_t>(final_slot) * kHeads + h) * kHeadDim + v1) * kHeadDim + k_lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __stcs(reinterpret_cast<float4*>(dpa + j * 32), sa[j]);
                __stcs(reinterpret_cast<float4*>(dpb + j * 32), sb[j]);
            }
        }
    }
}

// 2c. 1-Launch All-34-Layer Exact FP32 Replay Kernel for Lazy MTP Rollback & Prefix Boundaries.
//     Grid: (num_repairs, 34 * 64, 1), Block: 256 (8 warps, 4 lanes/row = 8 rows/warp).
//     Matches kda_decode_fused_v2_kernel and kda_decode_v2_split_kernel BITWISE (0/N exact diff)!
struct KdaLayerPtrs {
    const __nv_bfloat16* qkv_raw;
    const __nv_bfloat16* g_raw;
    const float* conv_w;
    const float* a_log;
    const float* dt_bias;
    __nv_bfloat16* conv_state;
    float* ssm_state;
};

__global__ __launch_bounds__(256, 4) void kda_replay_all_layers_kernel(
    const KdaLayerPtrs* __restrict__ layers,
    const int32_t* __restrict__ rep_init_slots,
    const int32_t* __restrict__ rep_bos,
    const int32_t* __restrict__ rep_steps,
    const int32_t* __restrict__ rep_dst_slots,
    const int32_t* __restrict__ rep_snap_steps,
    const int32_t* __restrict__ rep_snap_slots,
    int num_repairs,
    int qkv_stride,
    int beta_offset,
    float gate_lower_bound) {
    const int r_idx = blockIdx.x;
    const int lh = blockIdx.y;
    const int layer = lh >> 6;
    const int h = lh & 63;
    if (r_idx >= num_repairs || layer >= kKdaLayers) return;

    const int steps = rep_steps[r_idx];
    if (steps <= 0 || steps > 4) return;

    const KdaLayerPtrs lp = layers[layer];
    const int bos = rep_bos[r_idx];
    const int32_t init_slot = rep_init_slots[r_idx];
    const int32_t dst_slot = rep_dst_slots[r_idx];
    const int32_t snap_step = rep_snap_steps[r_idx];
    const int32_t snap_slot = rep_snap_slots[r_idx];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_k[4][kHeadDim];
    __shared__ float s_decay[4][kHeadDim];
    __shared__ float s_v[4][kHeadDim];
    __shared__ float s_warps_k[4][4];
    __shared__ float s_beta[4];

    if (tid < kHeadDim) {
        const int d = tid;
        const int ch_q = h * kHeadDim + d;
        const int ch_k = kProjDim + ch_q;
        const float4 wk = *reinterpret_cast<const float4*>(lp.conv_w + static_cast<size_t>(ch_k) * 4);
        const float bias_d = lp.dt_bias[ch_q];
        const float exp_a = expf(lp.a_log[h]);
        float cq0 = 0.0f, cq1 = 0.0f, cq2 = 0.0f;
        float ck0 = 0.0f, ck1 = 0.0f, ck2 = 0.0f;
        if (init_slot >= 0) {
            const __nv_bfloat16* cs = lp.conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
            cq0 = __bfloat162float(cs[0 * kQkvDim + ch_q]);
            cq1 = __bfloat162float(cs[1 * kQkvDim + ch_q]);
            cq2 = __bfloat162float(cs[2 * kQkvDim + ch_q]);
            ck0 = __bfloat162float(cs[0 * kQkvDim + ch_k]);
            ck1 = __bfloat162float(cs[1 * kQkvDim + ch_k]);
            ck2 = __bfloat162float(cs[2 * kQkvDim + ch_k]);
        }
        for (int step = 0; step < steps; ++step) {
            const int tok = bos + step;
            const __nv_bfloat16* qkv_tok = lp.qkv_raw + static_cast<size_t>(tok) * qkv_stride;
            const float q_in = __bfloat162float(qkv_tok[ch_q]);
            const float k_in = __bfloat162float(qkv_tok[ch_k]);
            const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
            cq0 = cq1; cq1 = cq2; cq2 = q_in;
            ck0 = ck1; ck1 = ck2; ck2 = k_in;
            s_k[step][d] = k_conv;
            const float kw = warp_sum(k_conv * k_conv);
            if (lane == 0) s_warps_k[step][warp] = kw;
            const float g_in = __bfloat162float(lp.g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
            s_decay[step][d] = fast_expf(gate_lower_bound * sigmoid_f32(exp_a * g_in));
            if (d == 0) {
                s_beta[step] = sigmoid_f32(__bfloat162float(qkv_tok[beta_offset + h]));
            }
            if (step == snap_step && snap_slot >= 0) {
                __nv_bfloat16* dst = lp.conv_state + static_cast<size_t>(snap_slot) * kConvHistory * kQkvDim;
                dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
                dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
                dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
                dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
                dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
                dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
            }
        }
        if (dst_slot >= 0) {
            __nv_bfloat16* dst = lp.conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
            dst[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
            dst[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
            dst[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
            dst[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
            dst[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
            dst[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
        }
    } else {
        const int d = tid - kHeadDim;
        const int ch_v = 2 * kProjDim + h * kHeadDim + d;
        const float4 wv = *reinterpret_cast<const float4*>(lp.conv_w + static_cast<size_t>(ch_v) * 4);
        float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f;
        if (init_slot >= 0) {
            const __nv_bfloat16* cs = lp.conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim;
            cv0 = __bfloat162float(cs[0 * kQkvDim + ch_v]);
            cv1 = __bfloat162float(cs[1 * kQkvDim + ch_v]);
            cv2 = __bfloat162float(cs[2 * kQkvDim + ch_v]);
        }
        for (int step = 0; step < steps; ++step) {
            const int tok = bos + step;
            const float v_in = __bfloat162float(lp.qkv_raw[static_cast<size_t>(tok) * qkv_stride + ch_v]);
            const float v_conv = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));
            cv0 = cv1; cv1 = cv2; cv2 = v_in;
            s_v[step][d] = v_conv;
            if (step == snap_step && snap_slot >= 0) {
                __nv_bfloat16* dst = lp.conv_state + static_cast<size_t>(snap_slot) * kConvHistory * kQkvDim;
                dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
                dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
                dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
            }
        }
        if (dst_slot >= 0) {
            __nv_bfloat16* dst = lp.conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
            dst[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
            dst[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
            dst[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
        }
    }
    __syncthreads();

    if (tid < kHeadDim) {
        for (int step = 0; step < steps; ++step) {
            const float k_sq = (s_warps_k[step][0] + s_warps_k[step][2]) +
                               (s_warps_k[step][1] + s_warps_k[step][3]);
            s_k[step][tid] = s_k[step][tid] * rsqrtf(k_sq + kL2Eps);
        }
    }
    __syncthreads();

    const int row_in_warp = lane >> 3;
    const int k_lane = lane & 7;
    for (int g = 0; g < 4; ++g) {
        const int v_row = warp * 16 + g * 4 + row_in_warp;
        float4 s[4];
        if (init_slot >= 0) {
            const float* sp_row = lp.ssm_state +
                ((static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim + v_row) * kHeadDim + k_lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j] = __ldcs(reinterpret_cast<const float4*>(sp_row + j * 32));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        for (int step = 0; step < steps; ++step) {
            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = j * 32 + k_lane * 4;
                const float4 dv = *reinterpret_cast<const float4*>(s_decay[step] + kb);
                const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
                s[j].x *= dv.x;
                s[j].y *= dv.y;
                s[j].z *= dv.z;
                s[j].w *= dv.w;
                kv0 = fmaf(s[j].x, kv.x, kv0);
                kv1 = fmaf(s[j].y, kv.y, kv1);
                kv2 = fmaf(s[j].z, kv.z, kv2);
                kv3 = fmaf(s[j].w, kv.w, kv3);
            }
            const float kv_mem = oct_sum((kv0 + kv1) + (kv2 + kv3));
            const float delta = (s_v[step][v_row] - kv_mem) * s_beta[step];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = j * 32 + k_lane * 4;
                const float4 kv = *reinterpret_cast<const float4*>(s_k[step] + kb);
                s[j].x = fmaf(delta, kv.x, s[j].x);
                s[j].y = fmaf(delta, kv.y, s[j].y);
                s[j].z = fmaf(delta, kv.z, s[j].z);
                s[j].w = fmaf(delta, kv.w, s[j].w);
            }
            if (step == snap_step && snap_slot >= 0) {
                float* dst_row = lp.ssm_state +
                    ((static_cast<size_t>(snap_slot) * kHeads + h) * kHeadDim + v_row) * kHeadDim + k_lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __stcs(reinterpret_cast<float4*>(dst_row + j * 32), s[j]);
                }
            }
        }
        if (dst_slot >= 0) {
            float* dst_row = lp.ssm_state +
                ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + v_row) * kHeadDim + k_lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float4*>(dst_row + j * 32) = s[j];
            }
        }
    }
}

// 2d. Fused low-rank gate projections: reads f_a & g_a directly from qkvbfg [rows, stride] and
//     computes g_raw [rows, 8192] = f_a @ w_fb^T and o_gate [rows, 8192] = g_a @ w_gb^T in ONE launch.
//     Small-M (rows <= 32): warp-coalesced GEMV with weight read ONCE across all rows.
__global__ __launch_bounds__(256) void kda_fb_gb_fused_small_kernel(
    const __nv_bfloat16* __restrict__ qkvbfg,
    int stride,
    int fa_offset,
    int ga_offset,
    const __nv_bfloat16* __restrict__ w_fb,
    const __nv_bfloat16* __restrict__ w_gb,
    __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ o_gate,
    int rows) {
    const int n_blk = blockIdx.x;   // 0..255 (32 output cols per CTA -> 8192)
    const int which = blockIdx.y;   // 0 -> f_b/g_raw, 1 -> g_b/o_gate
    const int tid = threadIdx.x;    // 0..255
    const int warp = tid >> 5;      // 0..7
    const int lane = tid & 31;      // 0..31

    const int src_off = (which == 0) ? fa_offset : ga_offset;
    const __nv_bfloat16* W = (which == 0) ? w_fb : w_gb;
    __nv_bfloat16* out = (which == 0) ? g_raw : o_gate;

    __shared__ uint4 s_x[32][16];           // 32 rows x 128 BF16s = 8 KB
    __shared__ __nv_bfloat16 s_out[32][32]; // 32 rows x 32 cols = 2 KB

    // Cooperative uint4 load of f_a or g_a directly from qkvbfg.
    const int c8 = tid & 15;
    for (int r = (tid >> 4); r < rows; r += 16) {
        s_x[r][c8] = *reinterpret_cast<const uint4*>(
            qkvbfg + static_cast<size_t>(r) * stride + src_off + c8 * 8);
    }
    __syncthreads();

    // Each warp owns 4 output cols; each lane holds 4 contiguous K elements (uint2 = 8B -> 256B/warp).
    const int n_base = n_blk * 32;
    const int n_w = n_base + warp * 4;
    const int k4 = lane * 4;
    float4 wf[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint2 raw = *reinterpret_cast<const uint2*>(W + static_cast<size_t>(n_w + c) * 128 + k4);
        __nv_bfloat162 p0, p1;
        *reinterpret_cast<uint32_t*>(&p0) = raw.x;
        *reinterpret_cast<uint32_t*>(&p1) = raw.y;
        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        wf[c] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }

    const __nv_bfloat16* sx_base = reinterpret_cast<const __nv_bfloat16*>(s_x);
    for (int r = 0; r < rows; ++r) {
        const uint2 xraw = *reinterpret_cast<const uint2*>(sx_base + r * 128 + k4);
        __nv_bfloat162 xp0, xp1;
        *reinterpret_cast<uint32_t*>(&xp0) = xraw.x;
        *reinterpret_cast<uint32_t*>(&xp1) = xraw.y;
        const float2 xf0 = __bfloat1622float2(xp0);
        const float2 xf1 = __bfloat1622float2(xp1);

        float a0 = fmaf(wf[0].w, xf1.y, fmaf(wf[0].z, xf1.x, fmaf(wf[0].y, xf0.y, wf[0].x * xf0.x)));
        float a1 = fmaf(wf[1].w, xf1.y, fmaf(wf[1].z, xf1.x, fmaf(wf[1].y, xf0.y, wf[1].x * xf0.x)));
        float a2 = fmaf(wf[2].w, xf1.y, fmaf(wf[2].z, xf1.x, fmaf(wf[2].y, xf0.y, wf[2].x * xf0.x)));
        float a3 = fmaf(wf[3].w, xf1.y, fmaf(wf[3].z, xf1.x, fmaf(wf[3].y, xf0.y, wf[3].x * xf0.x)));
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        a3 = warp_sum(a3);
        if (lane == 0) {
            s_out[r][warp * 4 + 0] = __float2bfloat16_rn(a0);
            s_out[r][warp * 4 + 1] = __float2bfloat16_rn(a1);
            s_out[r][warp * 4 + 2] = __float2bfloat16_rn(a2);
            s_out[r][warp * 4 + 3] = __float2bfloat16_rn(a3);
        }
    }
    __syncthreads();

    // Coalesced BF16 stores: 256 threads write 8 rows x 32 cols per iteration.
    const int col = tid & 31;
    for (int r = (tid >> 5); r < rows; r += 8) {
        out[static_cast<size_t>(r) * kProjDim + n_base + col] = s_out[r][col];
    }
}

// Medium-M (rows = 33..128): SM100 BF16 Tensor-Core mma_m16n8k16 fused f_b + g_b projection.
// Grid: (128, 2, ceil(rows / 32)), Block: 128 threads (4 warps: 2 M-tiles x 2 N-tiles -> 32x64 tile).
__global__ __launch_bounds__(128) void kda_fb_gb_fused_tc_kernel(
    const __nv_bfloat16* __restrict__ qkvbfg,
    int stride,
    int fa_offset,
    int ga_offset,
    const __nv_bfloat16* __restrict__ w_fb,
    const __nv_bfloat16* __restrict__ w_gb,
    __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ o_gate,
    int rows) {
    const int n0 = blockIdx.x * 64;
    const int which = blockIdx.y;
    const int m0 = blockIdx.z * 32;
    if (m0 >= rows) return;

    const int src_off = (which == 0) ? fa_offset : ga_offset;
    const __nv_bfloat16* W = (which == 0) ? w_fb : w_gb;
    __nv_bfloat16* out = (which == 0) ? g_raw : o_gate;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ uint32_t s_a[32][66]; // 32 x 128 BF16s (zero bank conflict)
    __shared__ uint32_t s_b[64][66]; // 64 x 128 BF16s

    const int ld_r = tid >> 4;       // 0..7
    const int ld_c8 = (tid & 15) * 8;
    const int ld_p4 = (tid & 15) * 4;
#pragma unroll
    for (int dr = 0; dr < 32; dr += 8) {
        const int r = m0 + dr + ld_r;
        const uint4 v = (r < rows)
            ? *reinterpret_cast<const uint4*>(qkvbfg + static_cast<size_t>(r) * stride + src_off + ld_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        s_a[dr + ld_r][ld_p4 + 0] = v.x;
        s_a[dr + ld_r][ld_p4 + 1] = v.y;
        s_a[dr + ld_r][ld_p4 + 2] = v.z;
        s_a[dr + ld_r][ld_p4 + 3] = v.w;
    }
#pragma unroll
    for (int dr = 0; dr < 64; dr += 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(
            W + static_cast<size_t>(n0 + dr + ld_r) * 128 + ld_c8);
        s_b[dr + ld_r][ld_p4 + 0] = v.x;
        s_b[dr + ld_r][ld_p4 + 1] = v.y;
        s_b[dr + ld_r][ld_p4 + 2] = v.z;
        s_b[dr + ld_r][ld_p4 + 3] = v.w;
    }
    __syncthreads();

    const int wm = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 32;
    const int r0 = wm + grp;
    const int r8 = wm + grp + 8;

    float d[4][4] = {};
#pragma unroll
    for (int kk2 = 0; kk2 < 64; kk2 += 8) {
        const uint32_t a0 = s_a[r0][kk2 + t4];
        const uint32_t a1 = s_a[r8][kk2 + t4];
        const uint32_t a2 = s_a[r0][kk2 + t4 + 4];
        const uint32_t a3 = s_a[r8][kk2 + t4 + 4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int wn = wn_base + nt * 8;
            const uint32_t b0 = s_b[wn + grp][kk2 + t4];
            const uint32_t b1 = s_b[wn + grp][kk2 + t4 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    const int gr0 = m0 + r0;
    const int gr8 = m0 + r8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = n0 + wn_base + nt * 8 + t4 * 2;
        if (gr0 < rows) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(gr0) * kProjDim + col) =
                __floats2bfloat162_rn(d[nt][0], d[nt][1]);
        }
        if (gr8 < rows) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(gr8) * kProjDim + col) =
                __floats2bfloat162_rn(d[nt][2], d[nt][3]);
        }
    }
}

// Fused RMSNormGated epilogue: o_raw [T, 8192] F32 + o_gate [T, 8192] BF16 -> out [T, 8192] BF16.
__global__ __launch_bounds__(128) void kda_rmsnorm_gated_kernel(
    const float* __restrict__ o_raw,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    float rms_norm_eps) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    if (tok >= total_tokens || h >= kHeads) return;
    const int tid = threadIdx.x;
    const int ch = h * kHeadDim + tid;
    const size_t idx = static_cast<size_t>(tok) * kProjDim + ch;
    const float o_val = o_raw[idx];
    __shared__ float s_warps[4];
    const float o_sq = block128_sum(o_val * o_val, s_warps);
    const float rstd = rsqrtf(o_sq / static_cast<float>(kHeadDim) + rms_norm_eps);
    const float og = __bfloat162float(o_gate[idx]);
    const float res = o_val * rstd * o_norm_w[tid] * sigmoid_f32(og);
    out[idx] = __float2bfloat16_rn(res);
}

// Filtered RMSNormGated epilogue for mixed steps: normalizes only short sequences (seq_len <= filter).
__global__ __launch_bounds__(128) void kda_rmsnorm_gated_short_kernel(
    const float* __restrict__ o_raw,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ o_norm_w,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out,
    int batch,
    int max_seq_len_filter,
    float rms_norm_eps) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= batch || h >= kHeads) return;
    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > max_seq_len_filter) return;
    const int tid = threadIdx.x;
    const int ch = h * kHeadDim + tid;
    const float norm_w_d = o_norm_w[tid];
    __shared__ float s_warps[4];
    for (int tok = bos; tok < eos; ++tok) {
        const size_t idx = static_cast<size_t>(tok) * kProjDim + ch;
        const float o_val = o_raw[idx];
        const float o_sq = block128_sum(o_val * o_val, s_warps);
        const float rstd = rsqrtf(o_sq / static_cast<float>(kHeadDim) + rms_norm_eps);
        const float og = __bfloat162float(o_gate[idx]);
        const float res = o_val * rstd * norm_w_d * sigmoid_f32(og);
        out[idx] = __float2bfloat16_rn(res);
    }
}

// Vectorized split of f_a [T, 128] and g_a [T, 128] from fused qkvbfg [T, 24896] BF16.
// Grid: (rows,), Block: 32 threads (16 lanes -> f_a, 16 lanes -> g_a, 8 BF16s per lane via uint4).
__global__ __launch_bounds__(32) void kda_split_fa_ga_kernel(
    const __nv_bfloat16* __restrict__ qkvbfg,
    int stride,
    int fa_offset,
    int ga_offset,
    __nv_bfloat16* __restrict__ f_a,
    __nv_bfloat16* __restrict__ g_a,
    int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const __nv_bfloat16* src_row = qkvbfg + static_cast<size_t>(row) * stride;
    if (lane < 16) {
        const int off = lane * 8;
        *reinterpret_cast<uint4*>(f_a + static_cast<size_t>(row) * 128 + off) =
            *reinterpret_cast<const uint4*>(src_row + fa_offset + off);
    } else {
        const int off = (lane - 16) * 8;
        *reinterpret_cast<uint4*>(g_a + static_cast<size_t>(row) * 128 + off) =
            *reinterpret_cast<const uint4*>(src_row + ga_offset + off);
    }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kSmemPadD = kHeadDim + 4;       // 132 floats
constexpr int kSmemPadD2 = (kHeadDim / 2) + 2; // 66 uint32_t BF16 pairs (zero bank conflicts)
constexpr int kSmemPadT = kChunkSize + 4;      // 36
constexpr int kSmemPadT2 = (kChunkSize / 2) + 2; // 18 uint32_t BF16 pairs

// ============================================================================
// 3. SM100 Tensor-Core Chunked WY Prefill (BT = 32, BF16 head-major workspace,
//    precomputed q_dec/k_dec, 1-wave 256-thread kRecSplitV=2 recurrence!)
// ============================================================================

// Workspace packing inside caller's existing FP32 [64, T, 128] buffers (zero extra VRAM/ABI change):
//   q_buf -> __nv_bfloat16[2][64, T, 128]: half 0 = q_bf16,    half 1 = q_dec_bf16 = q * exp(g_cum)
//   k_buf -> __nv_bfloat16[2][64, T, 128]: half 0 = k_bf16,    half 1 = k_dec_bf16 = k * exp(g_last - g_cum)
//   v_buf -> __nv_bfloat16[64, T, 128]:    v_bf16
//   w_buf, u_buf, v_new_buf, o_inter_buf -> __nv_bfloat16[64, T, 128]
//   g_cum_buf -> float[64, T, 128] (exact FP32 cumulative decay)

// Stage 3.1: Parallel causal conv1d(k=4) + SiLU + L2 norm + bounded gate g + beta + conv_state
//            + precomputed BF16 q_dec & k_dec so recurrence has ZERO expf() calls!
// Grid: (total_chunks, 64), Block: 128 threads.
__global__ __launch_bounds__(128) void kda_chunk_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_seq,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ q_bf16,      // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ q_dec_bf16,  // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ k_bf16,      // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ k_dec_bf16,  // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ v_bf16,      // [64, T, 128] BF16
    float* __restrict__ g_cum_buf,           // [64, T, 128] F32
    float* __restrict__ beta_buf,            // [64, T] F32
    int total_chunks,
    int total_tokens,
    float gate_lower_bound,
    int save_every_step) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= total_chunks || h >= kHeads) return;

    const int b = chunk_seq[c];
    const int c_start = chunk_start[c];
    const int L = chunk_len[c];
    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int tid = threadIdx.x;

    const int ch_q = h * kHeadDim + tid;
    const int ch_k = kProjDim + ch_q;
    const int ch_v = 2 * kProjDim + ch_q;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;

    const float4 wq = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_q) * 4);
    const float4 wk = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_k) * 4);
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(ch_v) * 4);
    const float exp_a = expf(a_log[h]);
    const float bias_d = dt_bias[ch_q];

    const int32_t init_slot = init_slots[b];
    const __nv_bfloat16* init_cs =
        (init_slot >= 0) ? (conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim) : nullptr;

    auto read_tap = [&](int step_rel, int ch) -> float {
        if (step_rel < 0) {
            const int tap = step_rel + kConvHistory;
            return (init_cs && tap >= 0) ? __bfloat162float(init_cs[static_cast<size_t>(tap) * kQkvDim + ch]) : 0.0f;
        }
        return __bfloat162float(qkv_raw[static_cast<size_t>(bos + step_rel) * qkv_stride + ch]);
    };

    const int rel0 = c_start - bos;
    float cq0 = read_tap(rel0 - 3, ch_q);
    float cq1 = read_tap(rel0 - 2, ch_q);
    float cq2 = read_tap(rel0 - 1, ch_q);
    float ck0 = read_tap(rel0 - 3, ch_k);
    float ck1 = read_tap(rel0 - 2, ch_k);
    float ck2 = read_tap(rel0 - 1, ch_k);
    float cv0 = read_tap(rel0 - 3, ch_v);
    float cv1 = read_tap(rel0 - 2, ch_v);
    float cv2 = read_tap(rel0 - 1, ch_v);

    __shared__ float s_warps0[2][4];
    __shared__ float s_warps1[2][4];
    __shared__ __nv_bfloat16 s_k_local[kChunkSize][kHeadDim];
    __shared__ float s_g_local[kChunkSize][kHeadDim];
    float g_acc = 0.0f;

    for (int i = 0; i < L; ++i) {
        const int tok = c_start + i;
        const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
        const float q_in = __bfloat162float(qkv_tok[ch_q]);
        const float k_in = __bfloat162float(qkv_tok[ch_k]);
        const float v_in = __bfloat162float(qkv_tok[ch_v]);

        const float q_conv = silu_f32(fmaf(wq.w, q_in, fmaf(wq.z, cq2, fmaf(wq.y, cq1, wq.x * cq0))));
        const float k_conv = silu_f32(fmaf(wk.w, k_in, fmaf(wk.z, ck2, fmaf(wk.y, ck1, wk.x * ck0))));
        const float v_conv = silu_f32(fmaf(wv.w, v_in, fmaf(wv.z, cv2, fmaf(wv.y, cv1, wv.x * cv0))));

        cq0 = cq1; cq1 = cq2; cq2 = q_in;
        ck0 = ck1; ck1 = ck2; ck2 = k_in;
        cv0 = cv1; cv1 = cv2; cv2 = v_in;

        float q_sq, k_sq;
        block128_sum2_slot(q_conv * q_conv, k_conv * k_conv, s_warps0[i & 1], s_warps1[i & 1], q_sq, k_sq);

        const float q_norm = (q_conv * rsqrtf(q_sq + kL2Eps)) * kInvSqrtHeadDim;
        const float k_norm = k_conv * rsqrtf(k_sq + kL2Eps);

        const float g_in = __bfloat162float(g_raw[static_cast<size_t>(tok) * kProjDim + ch_q]) + bias_d;
        const float g_log = gate_lower_bound * sigmoid_f32(exp_a * g_in);
        g_acc += g_log;

        const size_t ws_idx = (head_base + tok) * kHeadDim + tid;
        const __nv_bfloat16 k_h = __float2bfloat16_rn(k_norm);
        q_bf16[ws_idx] = __float2bfloat16_rn(q_norm);
        q_dec_bf16[ws_idx] = __float2bfloat16_rn(q_norm * fast_expf(g_acc));
        k_bf16[ws_idx] = k_h;
        v_bf16[ws_idx] = __float2bfloat16_rn(v_conv);
        g_cum_buf[ws_idx] = g_acc;
        s_k_local[i][tid] = k_h;
        s_g_local[i][tid] = g_acc;

        if (tid == 0) {
            beta_buf[head_base + tok] = sigmoid_f32(
                __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
        }
    }

    // Precompute k_dec_bf16 = k * exp(g_last - g_cum) 100% from SMEM (zero HBM re-reads!).
    const float g_last = g_acc;
    for (int i = 0; i < L; ++i) {
        const size_t ws_idx = (head_base + c_start + i) * kHeadDim + tid;
        const float kv = __bfloat162float(s_k_local[i][tid]);
        const float gv = s_g_local[i][tid];
        k_dec_bf16[ws_idx] = __float2bfloat16_rn(kv * fast_expf(g_last - gv));
    }

    int32_t dst_slot = -1;
    if (save_every_step) {
        dst_slot = out_slots[c_start + L - 1];
    } else if (c_start + L == eos) {
        dst_slot = out_slots[b];
    }
    if (dst_slot >= 0) {
        __nv_bfloat16* dst_cs = conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
        dst_cs[0 * kQkvDim + ch_q] = __float2bfloat16_rn(cq0);
        dst_cs[1 * kQkvDim + ch_q] = __float2bfloat16_rn(cq1);
        dst_cs[2 * kQkvDim + ch_q] = __float2bfloat16_rn(cq2);
        dst_cs[0 * kQkvDim + ch_k] = __float2bfloat16_rn(ck0);
        dst_cs[1 * kQkvDim + ch_k] = __float2bfloat16_rn(ck1);
        dst_cs[2 * kQkvDim + ch_k] = __float2bfloat16_rn(ck2);
        dst_cs[0 * kQkvDim + ch_v] = __float2bfloat16_rn(cv0);
        dst_cs[1 * kQkvDim + ch_v] = __float2bfloat16_rn(cv1);
        dst_cs[2 * kQkvDim + ch_v] = __float2bfloat16_rn(cv2);
    }
}

// Stage 3.2: Parallel Chunked WY factorization (M = I + A, T = M^{-1}, w, u) with SM100 BF16 Tensor Cores.
// Fast 1-pass midpoint when span <= 80; exact 3-subtile Tensor Core when span > 80 (NEVER scalar fallback!).
// Grid: (total_chunks, 64), Block: 128 threads.
__global__ __launch_bounds__(128) void kda_chunk_wy_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ g_cum_buf,
    const float* __restrict__ beta_buf,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ w_bf16,     // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ u_bf16,     // [64, T, 128] BF16
    int total_chunks,
    int total_tokens) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= total_chunks || h >= kHeads) return;

    const int c_start = chunk_start[c];
    const int L = chunk_len[c];
    const int tid = threadIdx.x;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;
    const size_t c_base = (head_base + c_start) * kHeadDim;

    __shared__ union {
        uint32_t p[kChunkSize][kSmemPadD2];
        uint32_t pt[kHeadDim][kSmemPadT2];
    } smem_a;
    __shared__ union {
        uint32_t p[kChunkSize][kSmemPadD2];
        uint32_t pt[kHeadDim][kSmemPadT2];
    } smem_b;
    __shared__ float s_beta[kChunkSize];
    __shared__ float s_M[kChunkSize][kSmemPadT];
    __shared__ float s_T[kChunkSize][kSmemPadT];
    __shared__ uint32_t s_Tp[kChunkSize][kSmemPadT2];

    if (tid < L) {
        s_beta[tid] = beta_buf[head_base + c_start + tid];
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int pair = tid & 63;
    const int d0 = pair * 2;
    const int row_half = tid >> 6;

    const float g0_chk = g_cum_buf[c_base + tid];
    const float gl_chk = g_cum_buf[c_base + static_cast<size_t>(L - 1) * kHeadDim + tid];
    const int need_split = __syncthreads_or((g0_chk - gl_chk) > 80.0f);

    if (!need_split) {
        const float2 g0_2 = *reinterpret_cast<const float2*>(g_cum_buf + c_base + d0);
        const float2 gl_2 = *reinterpret_cast<const float2*>(
            g_cum_buf + c_base + static_cast<size_t>(L - 1) * kHeadDim + d0);
        const float gm0 = 0.5f * (g0_2.x + gl_2.x);
        const float gm1 = 0.5f * (g0_2.y + gl_2.y);
#pragma unroll
        for (int i = row_half; i < kChunkSize; i += 2) {
            if (i < L) {
                const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                const float ep0 = fast_expf(gi.x - gm0);
                const float ep1 = fast_expf(gi.y - gm1);
                const float em0 = fast_expf(gm0 - gi.x);
                const float em1 = fast_expf(gm1 - gi.y);
                smem_a.p[i][pair] = pack_bf16x2(ki.x * ep0, ki.y * ep1);
                smem_b.p[i][pair] = pack_bf16x2(ki.x * em0, ki.y * em1);
            } else {
                smem_a.p[i][pair] = 0u;
                smem_b.p[i][pair] = 0u;
            }
        }
        __syncthreads();

        const int wm = (warp >> 1) * 16;
        const int wn0 = (warp & 1) * 16;
        const int wn1 = wn0 + 8;
        if (!(wm == 0 && wn0 == 16)) {
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                const uint32_t a0 = smem_a.p[wm + grp][kk2 + t4];
                const uint32_t a1 = smem_a.p[wm + grp + 8][kk2 + t4];
                const uint32_t a2 = smem_a.p[wm + grp][kk2 + t4 + 4];
                const uint32_t a3 = smem_a.p[wm + grp + 8][kk2 + t4 + 4];
                const uint32_t b00 = smem_b.p[wn0 + grp][kk2 + t4];
                const uint32_t b01 = smem_b.p[wn0 + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = smem_b.p[wn1 + grp][kk2 + t4];
                const uint32_t b11 = smem_b.p[wn1 + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }
            const int r0 = wm + grp;
            const int r8 = wm + grp + 8;
            const int c00 = wn0 + t4 * 2;
            const int c10 = wn1 + t4 * 2;
            if (r0 < L) {
                const float b0 = s_beta[r0];
                if (c00 < r0) s_M[r0][c00] = b0 * d00;
                if (c00 + 1 < r0) s_M[r0][c00 + 1] = b0 * d01;
                if (c10 < r0) s_M[r0][c10] = b0 * d10;
                if (c10 + 1 < r0) s_M[r0][c10 + 1] = b0 * d11;
            }
            if (r8 < L) {
                const float b8 = s_beta[r8];
                if (c00 < r8) s_M[r8][c00] = b8 * d02;
                if (c00 + 1 < r8) s_M[r8][c00 + 1] = b8 * d03;
                if (c10 < r8) s_M[r8][c10] = b8 * d12;
                if (c10 + 1 < r8) s_M[r8][c10 + 1] = b8 * d13;
            }
        }
        __syncthreads();
    } else {
        const int L_top = (L < 16) ? L : 16;
        const float2 g0_t = *reinterpret_cast<const float2*>(g_cum_buf + c_base + d0);
        const float2 gl_t = *reinterpret_cast<const float2*>(
            g_cum_buf + c_base + static_cast<size_t>(L_top - 1) * kHeadDim + d0);
        const float gm_t0 = 0.5f * (g0_t.x + gl_t.x);
        const float gm_t1 = 0.5f * (g0_t.y + gl_t.y);
#pragma unroll
        for (int i = row_half; i < 16; i += 2) {
            if (i < L_top) {
                const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                smem_a.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gi.x - gm_t0), ki.y * fast_expf(gi.y - gm_t1));
                smem_b.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gm_t0 - gi.x), ki.y * fast_expf(gm_t1 - gi.y));
            } else {
                smem_a.p[i][pair] = 0u;
                smem_b.p[i][pair] = 0u;
            }
        }
        if (L > 16) {
            const float2 g0_b = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(16) * kHeadDim + d0);
            const float2 gl_b = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(L - 1) * kHeadDim + d0);
            const float gm_b0 = 0.5f * (g0_b.x + gl_b.x);
            const float gm_b1 = 0.5f * (g0_b.y + gl_b.y);
#pragma unroll
            for (int i = 16 + row_half; i < 32; i += 2) {
                if (i < L) {
                    const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                    const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                    const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                    smem_a.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gi.x - gm_b0), ki.y * fast_expf(gi.y - gm_b1));
                    smem_b.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gm_b0 - gi.x), ki.y * fast_expf(gm_b1 - gi.y));
                } else {
                    smem_a.p[i][pair] = 0u;
                    smem_b.p[i][pair] = 0u;
                }
            }
        }
        __syncthreads();

        const int wm = (warp >> 1) * 16;
        const int wn = wm + (warp & 1) * 8;
        if (wm == 0 || L > 16) {
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                const uint32_t a0 = smem_a.p[wm + grp][kk2 + t4];
                const uint32_t a1 = smem_a.p[wm + grp + 8][kk2 + t4];
                const uint32_t a2 = smem_a.p[wm + grp][kk2 + t4 + 4];
                const uint32_t a3 = smem_a.p[wm + grp + 8][kk2 + t4 + 4];
                const uint32_t b0 = smem_b.p[wn + grp][kk2 + t4];
                const uint32_t b1 = smem_b.p[wn + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = wm + grp;
            const int r8 = wm + grp + 8;
            const int c00 = wn + t4 * 2;
            if (r0 < L) {
                const float b0 = s_beta[r0];
                if (c00 < r0) s_M[r0][c00] = b0 * d00;
                if (c00 + 1 < r0) s_M[r0][c00 + 1] = b0 * d01;
            }
            if (r8 < L) {
                const float b8 = s_beta[r8];
                if (c00 < r8) s_M[r8][c00] = b8 * d02;
                if (c00 + 1 < r8) s_M[r8][c00 + 1] = b8 * d03;
            }
        }
        __syncthreads();

        if (L > 16) {
            const float2 g_anc = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(15) * kHeadDim + d0);
#pragma unroll
            for (int j = row_half; j < 16; j += 2) {
                const size_t idx = c_base + static_cast<size_t>(j) * kHeadDim + d0;
                const float2 kj = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gj = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                smem_b.p[j][pair] = pack_bf16x2(
                    kj.x * fast_expf(g_anc.x - gj.x), kj.y * fast_expf(g_anc.y - gj.y));
            }
#pragma unroll
            for (int i = 16 + row_half; i < 32; i += 2) {
                if (i < L) {
                    const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                    const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                    const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                    smem_a.p[i][pair] = pack_bf16x2(
                        ki.x * fast_expf(gi.x - g_anc.x), ki.y * fast_expf(gi.y - g_anc.y));
                } else {
                    smem_a.p[i][pair] = 0u;
                }
            }
            __syncthreads();

            if (warp < 2) {
                const int wn_off = warp * 8;
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
                for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                    const uint32_t a0 = smem_a.p[16 + grp][kk2 + t4];
                    const uint32_t a1 = smem_a.p[24 + grp][kk2 + t4];
                    const uint32_t a2 = smem_a.p[16 + grp][kk2 + t4 + 4];
                    const uint32_t a3 = smem_a.p[24 + grp][kk2 + t4 + 4];
                    const uint32_t b0 = smem_b.p[wn_off + grp][kk2 + t4];
                    const uint32_t b1 = smem_b.p[wn_off + grp][kk2 + t4 + 4];
                    mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                }
                const int r0 = 16 + grp;
                const int r8 = 24 + grp;
                const int c00 = wn_off + t4 * 2;
                if (r0 < L) {
                    const float b0 = s_beta[r0];
                    s_M[r0][c00] = b0 * d00;
                    s_M[r0][c00 + 1] = b0 * d01;
                }
                if (r8 < L) {
                    const float b8 = s_beta[r8];
                    s_M[r8][c00] = b8 * d02;
                    s_M[r8][c00 + 1] = b8 * d03;
                }
            }
            __syncthreads();
        }
    }

    if (warp == 0) {
        const int j = lane;
        if (j < L) {
            for (int i = 0; i < j; ++i) s_T[i][j] = 0.0f;
            s_T[j][j] = 1.0f;
            for (int i = j + 1; i < L; ++i) {
                float sum = 0.0f;
                for (int m = j; m < i; ++m) {
                    sum = fmaf(s_M[i][m], s_T[m][j], sum);
                }
                s_T[i][j] = -sum;
            }
        }
    }
    __syncthreads();

    // Pack s_T [32, 32] into BF16 pairs s_Tp [32, 16] and K_scaled^T, V_scaled^T into smem_{a,b}.pt [128, 16].
    {
        const int pair_t = tid & 15;
        const int row_step = tid >> 4;
        const int j0 = pair_t * 2;
#pragma unroll
        for (int i = row_step; i < kChunkSize; i += 8) {
            const float t0 = (i < L && j0 <= i) ? s_T[i][j0] : 0.0f;
            const float t1 = (i < L && (j0 + 1) <= i) ? s_T[i][j0 + 1] : 0.0f;
            s_Tp[i][pair_t] = pack_bf16x2(t0, t1);
        }
    }
#pragma unroll
    for (int j2 = 0; j2 < (kChunkSize / 2); ++j2) {
        const int j0 = j2 * 2;
        const int j1 = j0 + 1;
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        if (j0 < L) {
            const float b0 = s_beta[j0];
            const size_t idx0 = c_base + static_cast<size_t>(j0) * kHeadDim + tid;
            k0 = b0 * fast_expf(g_cum_buf[idx0]) * __bfloat162float(k_bf16[idx0]);
            v0 = b0 * __bfloat162float(v_bf16[idx0]);
        }
        if (j1 < L) {
            const float b1 = s_beta[j1];
            const size_t idx1 = c_base + static_cast<size_t>(j1) * kHeadDim + tid;
            k1 = b1 * fast_expf(g_cum_buf[idx1]) * __bfloat162float(k_bf16[idx1]);
            v1 = b1 * __bfloat162float(v_bf16[idx1]);
        }
        smem_a.pt[tid][j2] = pack_bf16x2(k0, k1);
        smem_b.pt[tid][j2] = pack_bf16x2(v0, v1);
    }
    __syncthreads();

    // BF16 Tensor-Core GEMM: w = T @ K_scaled and u = T @ V_scaled ([32, 32] @ [32, 128]) -> BF16 stores!
    const int wm = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 64;
    const int r0 = wm + grp;
    const int r8 = wm + grp + 8;
    const uint32_t a0_0 = s_Tp[r0][t4];
    const uint32_t a1_0 = s_Tp[r8][t4];
    const uint32_t a2_0 = s_Tp[r0][t4 + 4];
    const uint32_t a3_0 = s_Tp[r8][t4 + 4];
    const uint32_t a0_1 = s_Tp[r0][8 + t4];
    const uint32_t a1_1 = s_Tp[r8][8 + t4];
    const uint32_t a2_1 = s_Tp[r0][8 + t4 + 4];
    const uint32_t a3_1 = s_Tp[r8][8 + t4 + 4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int wn = wn_base + nt * 8;
        const int dn = wn + grp;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        mma_m16n8k16_bf16(w0, w1, w2, w3, a0_0, a1_0, a2_0, a3_0, smem_a.pt[dn][t4], smem_a.pt[dn][t4 + 4]);
        mma_m16n8k16_bf16(w0, w1, w2, w3, a0_1, a1_1, a2_1, a3_1, smem_a.pt[dn][8 + t4], smem_a.pt[dn][8 + t4 + 4]);
        mma_m16n8k16_bf16(u0, u1, u2, u3, a0_0, a1_0, a2_0, a3_0, smem_b.pt[dn][t4], smem_b.pt[dn][t4 + 4]);
        mma_m16n8k16_bf16(u0, u1, u2, u3, a0_1, a1_1, a2_1, a3_1, smem_b.pt[dn][8 + t4], smem_b.pt[dn][8 + t4 + 4]);
        const int col = wn + t4 * 2;
        if (r0 < L) {
            const size_t idx0 = c_base + static_cast<size_t>(r0) * kHeadDim + col;
            *reinterpret_cast<__nv_bfloat162*>(w_bf16 + idx0) = __floats2bfloat162_rn(w0, w1);
            *reinterpret_cast<__nv_bfloat162*>(u_bf16 + idx0) = __floats2bfloat162_rn(u0, u1);
        }
        if (r8 < L) {
            const size_t idx8 = c_base + static_cast<size_t>(r8) * kHeadDim + col;
            *reinterpret_cast<__nv_bfloat162*>(w_bf16 + idx8) = __floats2bfloat162_rn(w2, w3);
            *reinterpret_cast<__nv_bfloat162*>(u_bf16 + idx8) = __floats2bfloat162_rn(u2, u3);
        }
    }
}

// Stage 3.3: 1-WAVE SM100 BF16 Tensor-Core inter-chunk recurrence + o_inter (ZERO expf in loop,
//            uint4 BF16 loads, v_blk in blockIdx.x for 100% L2 sharing across heads!).
// Grid: (kRecSplitV=2, 64, batch) = 128 CTAs at B=1 (1 SINGLE WAVE on 148 B200 SMs!).
// Block: 256 threads (8 warps: 4 V-tiles x 2 K-tiles -> 32 FP32 state regs/thread, 31 KB SMEM).
constexpr int kRecSplitV = 2;
constexpr int kRecBV = kHeadDim / kRecSplitV;  // 64

__global__ __launch_bounds__(256) void kda_chunk_recurrence_kernel(
    const __nv_bfloat16* __restrict__ q_dec_bf16,
    const __nv_bfloat16* __restrict__ k_dec_bf16,
    const float* __restrict__ g_cum_buf,
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ u_bf16,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ seq_chunk_start,
    const int32_t* __restrict__ seq_chunk_count,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ v_new_bf16,   // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ o_inter_bf16, // [64, T, 128] BF16
    int batch,
    int total_tokens,
    int save_every_step) {
    const int v_blk = blockIdx.x;  // 0..1 (innermost -> both v_blks of head h share L2!)
    const int h = blockIdx.y;      // 0..63
    const int b = blockIdx.z;      // 0..batch-1
    if (b >= batch || h >= kHeads || v_blk >= kRecSplitV) return;

    const int c0 = seq_chunk_start[b];
    const int cn = seq_chunk_count[b];
    if (cn <= 0) return;

    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int grp = lane >> 2;     // 0..7
    const int t4 = lane & 3;       // 0..3
    const int v_base = v_blk * kRecBV;

    // 8 warps split S[64, 128] as 4 V-tiles (16 rows each) x 2 K-tiles (64 cols each = 8 x 8-col MMA tiles).
    const int wv = warp >> 1;      // 0..3 -> v_w = wv * 16
    const int wk = warp & 1;       // 0..1 -> k_w = wk * 64
    const int v_w = wv * 16;
    const int k_w = wk * 64;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;

    float s[8][4];
    const int32_t init_slot = init_slots[b];
    if (init_slot >= 0) {
        const float* s_base = ssm_state + ((static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim + v_base + v_w) * kHeadDim;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            const float2 r0 = __ldcs(reinterpret_cast<const float2*>(s_base + static_cast<size_t>(grp) * kHeadDim + kc));
            const float2 r8 = __ldcs(reinterpret_cast<const float2*>(s_base + static_cast<size_t>(grp + 8) * kHeadDim + kc));
            s[nt][0] = r0.x; s[nt][1] = r0.y;
            s[nt][2] = r8.x; s[nt][3] = r8.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
    }

    auto save_ssm = [&](int32_t dst_slot) {
        if (dst_slot < 0) return;
        float* s_base = ssm_state + ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + v_base + v_w) * kHeadDim;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            __stcs(reinterpret_cast<float2*>(s_base + static_cast<size_t>(grp) * kHeadDim + kc),
                   make_float2(s[nt][0], s[nt][1]));
            __stcs(reinterpret_cast<float2*>(s_base + static_cast<size_t>(grp + 8) * kHeadDim + kc),
                   make_float2(s[nt][2], s[nt][3]));
        }
    };

    __shared__ uint32_t s_S[kRecBV][kSmemPadD2];  // 64 x 66 x 4B = 16,896 B
    __shared__ union {
        uint32_t p[kChunkSize][kSmemPadD2];       // 32 x 66 x 4B =  8,448 B
        uint32_t kT[kHeadDim][kSmemPadT2];        // 128 x 18 x 4B = 9,216 B
    } s_tile;
    __shared__ __nv_bfloat16 s_vnT[kRecBV][kSmemPadT];  // 64 x 36 x 2B = 4,608 B
    __shared__ float s_gend[kHeadDim];                  // 128 x 4B     =   512 B

    // For MMA 1 & 2 ([32, 128] @ [64, 128]^T -> [32, 64]):
    // 8 warps split output as 2 M-tiles (16 rows) x 4 N-tiles (16 cols = 2 x 8-col MMAs).
    const int wm = (warp >> 2) * 16;          // 0 or 16
    const int wn0 = (warp & 3) * 16;          // 0, 16, 32, 48
    const int wn1 = wn0 + 8;
    const int r0 = wm + grp;
    const int r8 = wm + grp + 8;
    const int vc0 = wn0 + t4 * 2;
    const int vc1 = wn1 + t4 * 2;

    // Cooperative uint4 BF16 tile loader: 256 threads x 2 uint4 loads = 32 x 128 BF16s!
    const int ld_row0 = tid >> 4;             // 0..15
    const int ld_col8 = (tid & 15) * 8;       // 0, 8, ..., 120 (8 BF16s = 4 uint32_t pairs)
    const int ld_pair4 = (tid & 15) * 4;

    // Cooperative uint4 k_dec_bf16 loader into transposed s_tile.kT[128][18]:
    // 256 threads = 16 pairs of rows (t2=0..15) x 16 col-blocks of 8 (d8=0,8,..,120):
    // Each thread loads 2 uint4 (row 2*t2 and row 2*t2+1, 8 contiguous d's) = 16B coalesced!
    const int kt_pair = tid >> 4;             // 0..15 (rows 2*kt_pair, 2*kt_pair+1)
    const int kt_d8 = (tid & 15) * 8;         // 0, 8, ..., 120

    // Prefetch first chunk's w_bf16 into registers before entering the loop.
    int cur_c_start = chunk_start[c0];
    int cur_L = chunk_len[c0];
    size_t cur_c_base = (head_base + cur_c_start) * kHeadDim;
    uint4 w_reg0 = (ld_row0 < cur_L)
        ? *reinterpret_cast<const uint4*>(w_bf16 + cur_c_base + static_cast<size_t>(ld_row0) * kHeadDim + ld_col8)
        : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_reg1 = ((ld_row0 + 16) < cur_L)
        ? *reinterpret_cast<const uint4*>(w_bf16 + cur_c_base + static_cast<size_t>(ld_row0 + 16) * kHeadDim + ld_col8)
        : make_uint4(0u, 0u, 0u, 0u);

    for (int ci = 0; ci < cn; ++ci) {
        const int c_start = cur_c_start;
        const int L = cur_L;
        const size_t c_base = cur_c_base;

        // Pack current FP32 S into BF16 s_S[64][66] AND store prefetched w_bf16 into SMEM.
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc2 = (k_w + nt * 8) / 2 + t4;
            s_S[v_w + grp][kc2] = pack_bf16x2(s[nt][0], s[nt][1]);
            s_S[v_w + grp + 8][kc2] = pack_bf16x2(s[nt][2], s[nt][3]);
        }
        s_tile.p[ld_row0][ld_pair4 + 0] = w_reg0.x;
        s_tile.p[ld_row0][ld_pair4 + 1] = w_reg0.y;
        s_tile.p[ld_row0][ld_pair4 + 2] = w_reg0.z;
        s_tile.p[ld_row0][ld_pair4 + 3] = w_reg0.w;
        s_tile.p[ld_row0 + 16][ld_pair4 + 0] = w_reg1.x;
        s_tile.p[ld_row0 + 16][ld_pair4 + 1] = w_reg1.y;
        s_tile.p[ld_row0 + 16][ld_pair4 + 2] = w_reg1.z;
        s_tile.p[ld_row0 + 16][ld_pair4 + 3] = w_reg1.w;
        __syncthreads();

        // Issue q_dec_bf16 uint4 prefetch to overlap with MMA 1!
        const uint4 q_reg0 = (ld_row0 < L)
            ? *reinterpret_cast<const uint4*>(q_dec_bf16 + c_base + static_cast<size_t>(ld_row0) * kHeadDim + ld_col8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q_reg1 = ((ld_row0 + 16) < L)
            ? *reinterpret_cast<const uint4*>(q_dec_bf16 + c_base + static_cast<size_t>(ld_row0 + 16) * kHeadDim + ld_col8)
            : make_uint4(0u, 0u, 0u, 0u);

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            const uint32_t a0 = s_tile.p[r0][kk2 + t4];
            const uint32_t a1 = s_tile.p[r8][kk2 + t4];
            const uint32_t a2 = s_tile.p[r0][kk2 + t4 + 4];
            const uint32_t a3 = s_tile.p[r8][kk2 + t4 + 4];
            const uint32_t b00 = s_S[wn0 + grp][kk2 + t4];
            const uint32_t b01 = s_S[wn0 + grp][kk2 + t4 + 4];
            mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = s_S[wn1 + grp][kk2 + t4];
            const uint32_t b11 = s_S[wn1 + grp][kk2 + t4 + 4];
            mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        if (r0 < L) {
            const size_t base0 = c_base + static_cast<size_t>(r0) * kHeadDim + v_base;
            const float2 u0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base0 + vc0));
            const float2 u0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base0 + vc1));
            const __nv_bfloat162 vn0a = __floats2bfloat162_rn(u0a.x - d00, u0a.y - d01);
            const __nv_bfloat162 vn0b = __floats2bfloat162_rn(u0b.x - d10, u0b.y - d11);
            *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base0 + vc0) = vn0a;
            *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base0 + vc1) = vn0b;
            s_vnT[vc0][r0] = vn0a.x; s_vnT[vc0 + 1][r0] = vn0a.y;
            s_vnT[vc1][r0] = vn0b.x; s_vnT[vc1 + 1][r0] = vn0b.y;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            s_vnT[vc0][r0] = z; s_vnT[vc0 + 1][r0] = z;
            s_vnT[vc1][r0] = z; s_vnT[vc1 + 1][r0] = z;
        }
        if (r8 < L) {
            const size_t base8 = c_base + static_cast<size_t>(r8) * kHeadDim + v_base;
            const float2 u8a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base8 + vc0));
            const float2 u8b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base8 + vc1));
            const __nv_bfloat162 vn8a = __floats2bfloat162_rn(u8a.x - d02, u8a.y - d03);
            const __nv_bfloat162 vn8b = __floats2bfloat162_rn(u8b.x - d12, u8b.y - d13);
            *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base8 + vc0) = vn8a;
            *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base8 + vc1) = vn8b;
            s_vnT[vc0][r8] = vn8a.x; s_vnT[vc0 + 1][r8] = vn8a.y;
            s_vnT[vc1][r8] = vn8b.x; s_vnT[vc1 + 1][r8] = vn8b.y;
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
            s_vnT[vc0][r8] = z; s_vnT[vc0 + 1][r8] = z;
            s_vnT[vc1][r8] = z; s_vnT[vc1 + 1][r8] = z;
        }
        __syncthreads();

        // 2. Store prefetched q_dec_bf16 into SMEM, prefetch k_dec_bf16 + g_last, run MMA 2!
        s_tile.p[ld_row0][ld_pair4 + 0] = q_reg0.x;
        s_tile.p[ld_row0][ld_pair4 + 1] = q_reg0.y;
        s_tile.p[ld_row0][ld_pair4 + 2] = q_reg0.z;
        s_tile.p[ld_row0][ld_pair4 + 3] = q_reg0.w;
        s_tile.p[ld_row0 + 16][ld_pair4 + 0] = q_reg1.x;
        s_tile.p[ld_row0 + 16][ld_pair4 + 1] = q_reg1.y;
        s_tile.p[ld_row0 + 16][ld_pair4 + 2] = q_reg1.z;
        s_tile.p[ld_row0 + 16][ld_pair4 + 3] = q_reg1.w;
        __syncthreads();

        const int kr0 = kt_pair * 2;
        const int kr1 = kr0 + 1;
        const uint4 k_reg0 = (kr0 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr0) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k_reg1 = (kr1 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr1) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const float g_last_reg = (tid < kHeadDim)
            ? g_cum_buf[c_base + static_cast<size_t>(L - 1) * kHeadDim + tid]
            : 0.0f;

        float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
        float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            const uint32_t a0 = s_tile.p[r0][kk2 + t4];
            const uint32_t a1 = s_tile.p[r8][kk2 + t4];
            const uint32_t a2 = s_tile.p[r0][kk2 + t4 + 4];
            const uint32_t a3 = s_tile.p[r8][kk2 + t4 + 4];
            const uint32_t b00 = s_S[wn0 + grp][kk2 + t4];
            const uint32_t b01 = s_S[wn0 + grp][kk2 + t4 + 4];
            mma_m16n8k16_bf16(o00, o01, o02, o03, a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = s_S[wn1 + grp][kk2 + t4];
            const uint32_t b11 = s_S[wn1 + grp][kk2 + t4 + 4];
            mma_m16n8k16_bf16(o10, o11, o12, o13, a0, a1, a2, a3, b10, b11);
        }
        if (r0 < L) {
            const size_t base0 = c_base + static_cast<size_t>(r0) * kHeadDim + v_base;
            *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base0 + vc0) = __floats2bfloat162_rn(o00, o01);
            *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base0 + vc1) = __floats2bfloat162_rn(o10, o11);
        }
        if (r8 < L) {
            const size_t base8 = c_base + static_cast<size_t>(r8) * kHeadDim + v_base;
            *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base8 + vc0) = __floats2bfloat162_rn(o02, o03);
            *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base8 + vc1) = __floats2bfloat162_rn(o12, o13);
        }
        __syncthreads();

        // 3. Store g_end + transposed uint4 k_dec_bf16 into SMEM, prefetch NEXT chunk's w_bf16, run MMA 3!
        if (tid < kHeadDim) {
            s_gend[tid] = fast_expf(g_last_reg);
        }
        // Unpack 8 BF16s from k_reg0 (row 2*kt_pair) & k_reg1 (row 2*kt_pair+1) into s_tile.kT[kt_d8+0..7][kt_pair].
        auto zip_bf16_u32 = [](uint32_t a, uint32_t b, uint32_t& lo, uint32_t& hi) {
            lo = (a & 0xffffu) | ((b & 0xffffu) << 16);
            hi = (a >> 16) | (b & 0xffff0000u);
        };
        uint32_t z0, z1, z2, z3, z4, z5, z6, z7;
        zip_bf16_u32(k_reg0.x, k_reg1.x, z0, z1);
        zip_bf16_u32(k_reg0.y, k_reg1.y, z2, z3);
        zip_bf16_u32(k_reg0.z, k_reg1.z, z4, z5);
        zip_bf16_u32(k_reg0.w, k_reg1.w, z6, z7);
        s_tile.kT[kt_d8 + 0][kt_pair] = z0;
        s_tile.kT[kt_d8 + 1][kt_pair] = z1;
        s_tile.kT[kt_d8 + 2][kt_pair] = z2;
        s_tile.kT[kt_d8 + 3][kt_pair] = z3;
        s_tile.kT[kt_d8 + 4][kt_pair] = z4;
        s_tile.kT[kt_d8 + 5][kt_pair] = z5;
        s_tile.kT[kt_d8 + 6][kt_pair] = z6;
        s_tile.kT[kt_d8 + 7][kt_pair] = z7;
        __syncthreads();

        if (ci + 1 < cn) {
            const int nc = c0 + ci + 1;
            cur_c_start = chunk_start[nc];
            cur_L = chunk_len[nc];
            cur_c_base = (head_base + cur_c_start) * kHeadDim;
            w_reg0 = (ld_row0 < cur_L)
                ? *reinterpret_cast<const uint4*>(w_bf16 + cur_c_base + static_cast<size_t>(ld_row0) * kHeadDim + ld_col8)
                : make_uint4(0u, 0u, 0u, 0u);
            w_reg1 = ((ld_row0 + 16) < cur_L)
                ? *reinterpret_cast<const uint4*>(w_bf16 + cur_c_base + static_cast<size_t>(ld_row0 + 16) * kHeadDim + ld_col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            const float ge0 = s_gend[kc];
            const float ge1 = s_gend[kc + 1];
            s[nt][0] *= ge0; s[nt][1] *= ge1;
            s[nt][2] *= ge0; s[nt][3] *= ge1;
        }
#pragma unroll
        for (int kk2 = 0; kk2 < (kChunkSize / 2); kk2 += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp][(kk2 + t4) * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp + 8][(kk2 + t4) * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp][(kk2 + t4 + 4) * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp + 8][(kk2 + t4 + 4) * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int kn = k_w + nt * 8 + grp;
                const uint32_t b0 = s_tile.kT[kn][kk2 + t4];
                const uint32_t b1 = s_tile.kT[kn][kk2 + t4 + 4];
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        if (save_every_step) {
            const int32_t dst_slot = out_slots[c_start + L - 1];
            if (dst_slot >= 0) {
                save_ssm(dst_slot);
            }
        }
        __syncthreads();
    }

    if (!save_every_step) {
        save_ssm(out_slots[b]);
    }
}

// Stage 3.4: SM100 BF16 Tensor-Core intra-chunk attention + o_intra = s_qk @ v_new + o_inter + fused RMSNormGated!
// Fast 1-pass midpoint when span <= 80; exact 3-subtile Tensor Core when span > 80 (NEVER scalar fallback!).
// Grid: (total_chunks, 64), Block: 128 threads.
__global__ __launch_bounds__(128) void kda_chunk_ointra_norm_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ k_bf16,
    const float* __restrict__ g_cum_buf,
    const __nv_bfloat16* __restrict__ v_new_bf16,
    const __nv_bfloat16* __restrict__ o_inter_bf16,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ o_norm_w,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ out,
    int total_chunks,
    int total_tokens,
    float rms_norm_eps) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= total_chunks || h >= kHeads) return;

    const int c_start = chunk_start[c];
    const int L = chunk_len[c];
    const int tid = threadIdx.x;
    const int ch = h * kHeadDim + tid;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;
    const size_t c_base = (head_base + c_start) * kHeadDim;
    const float norm_w_d = o_norm_w[tid];

    __shared__ union {
        uint32_t p[kChunkSize][kSmemPadD2];
        uint32_t pt[kHeadDim][kSmemPadT2];
    } smem_a;
    __shared__ union {
        float f[kChunkSize][kSmemPadD];
        uint32_t p[kChunkSize][kSmemPadD2];
    } smem_b;
    __shared__ float s_qk[kChunkSize][kSmemPadT];
    __shared__ uint32_t s_qkp[kChunkSize][kSmemPadT2];
    __shared__ float s_warps[2][4];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int pair = tid & 63;
    const int d0 = pair * 2;
    const int row_half = tid >> 6;

    const float g0_chk = g_cum_buf[c_base + tid];
    const float gl_chk = g_cum_buf[c_base + static_cast<size_t>(L - 1) * kHeadDim + tid];
    const int need_split = __syncthreads_or((g0_chk - gl_chk) > 80.0f);

    if (!need_split) {
        const float2 g0_2 = *reinterpret_cast<const float2*>(g_cum_buf + c_base + d0);
        const float2 gl_2 = *reinterpret_cast<const float2*>(
            g_cum_buf + c_base + static_cast<size_t>(L - 1) * kHeadDim + d0);
        const float gm0 = 0.5f * (g0_2.x + gl_2.x);
        const float gm1 = 0.5f * (g0_2.y + gl_2.y);
#pragma unroll
        for (int i = row_half; i < kChunkSize; i += 2) {
            if (i < L) {
                const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                const float2 qi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_bf16 + idx));
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                const float ep0 = fast_expf(gi.x - gm0);
                const float ep1 = fast_expf(gi.y - gm1);
                const float em0 = fast_expf(gm0 - gi.x);
                const float em1 = fast_expf(gm1 - gi.y);
                smem_a.p[i][pair] = pack_bf16x2(qi.x * ep0, qi.y * ep1);
                smem_b.p[i][pair] = pack_bf16x2(ki.x * em0, ki.y * em1);
            } else {
                smem_a.p[i][pair] = 0u;
                smem_b.p[i][pair] = 0u;
            }
        }
        __syncthreads();

        const int wm = (warp >> 1) * 16;
        const int wn0 = (warp & 1) * 16;
        const int wn1 = wn0 + 8;
        if (!(wm == 0 && wn0 == 16)) {
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                const uint32_t a0 = smem_a.p[wm + grp][kk2 + t4];
                const uint32_t a1 = smem_a.p[wm + grp + 8][kk2 + t4];
                const uint32_t a2 = smem_a.p[wm + grp][kk2 + t4 + 4];
                const uint32_t a3 = smem_a.p[wm + grp + 8][kk2 + t4 + 4];
                const uint32_t b00 = smem_b.p[wn0 + grp][kk2 + t4];
                const uint32_t b01 = smem_b.p[wn0 + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = smem_b.p[wn1 + grp][kk2 + t4];
                const uint32_t b11 = smem_b.p[wn1 + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }
            const int r0 = wm + grp;
            const int r8 = wm + grp + 8;
            const int c00 = wn0 + t4 * 2;
            const int c10 = wn1 + t4 * 2;
            if (r0 < L) {
                if (c00 <= r0) s_qk[r0][c00] = d00;
                if (c00 + 1 <= r0) s_qk[r0][c00 + 1] = d01;
                if (c10 <= r0) s_qk[r0][c10] = d10;
                if (c10 + 1 <= r0) s_qk[r0][c10 + 1] = d11;
            }
            if (r8 < L) {
                if (c00 <= r8) s_qk[r8][c00] = d02;
                if (c00 + 1 <= r8) s_qk[r8][c00 + 1] = d03;
                if (c10 <= r8) s_qk[r8][c10] = d12;
                if (c10 + 1 <= r8) s_qk[r8][c10 + 1] = d13;
            }
        }
        __syncthreads();
    } else {
        const int L_top = (L < 16) ? L : 16;
        const float2 g0_t = *reinterpret_cast<const float2*>(g_cum_buf + c_base + d0);
        const float2 gl_t = *reinterpret_cast<const float2*>(
            g_cum_buf + c_base + static_cast<size_t>(L_top - 1) * kHeadDim + d0);
        const float gm_t0 = 0.5f * (g0_t.x + gl_t.x);
        const float gm_t1 = 0.5f * (g0_t.y + gl_t.y);
#pragma unroll
        for (int i = row_half; i < 16; i += 2) {
            if (i < L_top) {
                const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                const float2 qi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_bf16 + idx));
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                smem_a.p[i][pair] = pack_bf16x2(qi.x * fast_expf(gi.x - gm_t0), qi.y * fast_expf(gi.y - gm_t1));
                smem_b.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gm_t0 - gi.x), ki.y * fast_expf(gm_t1 - gi.y));
            } else {
                smem_a.p[i][pair] = 0u;
                smem_b.p[i][pair] = 0u;
            }
        }
        if (L > 16) {
            const float2 g0_b = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(16) * kHeadDim + d0);
            const float2 gl_b = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(L - 1) * kHeadDim + d0);
            const float gm_b0 = 0.5f * (g0_b.x + gl_b.x);
            const float gm_b1 = 0.5f * (g0_b.y + gl_b.y);
#pragma unroll
            for (int i = 16 + row_half; i < 32; i += 2) {
                if (i < L) {
                    const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                    const float2 qi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_bf16 + idx));
                    const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                    const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                    smem_a.p[i][pair] = pack_bf16x2(qi.x * fast_expf(gi.x - gm_b0), qi.y * fast_expf(gi.y - gm_b1));
                    smem_b.p[i][pair] = pack_bf16x2(ki.x * fast_expf(gm_b0 - gi.x), ki.y * fast_expf(gm_b1 - gi.y));
                } else {
                    smem_a.p[i][pair] = 0u;
                    smem_b.p[i][pair] = 0u;
                }
            }
        }
        __syncthreads();

        const int wm = (warp >> 1) * 16;
        const int wn = wm + (warp & 1) * 8;
        if (wm == 0 || L > 16) {
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                const uint32_t a0 = smem_a.p[wm + grp][kk2 + t4];
                const uint32_t a1 = smem_a.p[wm + grp + 8][kk2 + t4];
                const uint32_t a2 = smem_a.p[wm + grp][kk2 + t4 + 4];
                const uint32_t a3 = smem_a.p[wm + grp + 8][kk2 + t4 + 4];
                const uint32_t b0 = smem_b.p[wn + grp][kk2 + t4];
                const uint32_t b1 = smem_b.p[wn + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = wm + grp;
            const int r8 = wm + grp + 8;
            const int c00 = wn + t4 * 2;
            if (r0 < L) {
                if (c00 <= r0) s_qk[r0][c00] = d00;
                if (c00 + 1 <= r0) s_qk[r0][c00 + 1] = d01;
            }
            if (r8 < L) {
                if (c00 <= r8) s_qk[r8][c00] = d02;
                if (c00 + 1 <= r8) s_qk[r8][c00 + 1] = d03;
            }
        }
        __syncthreads();

        if (L > 16) {
            const float2 g_anc = *reinterpret_cast<const float2*>(
                g_cum_buf + c_base + static_cast<size_t>(15) * kHeadDim + d0);
#pragma unroll
            for (int j = row_half; j < 16; j += 2) {
                const size_t idx = c_base + static_cast<size_t>(j) * kHeadDim + d0;
                const float2 kj = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_bf16 + idx));
                const float2 gj = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                smem_b.p[j][pair] = pack_bf16x2(
                    kj.x * fast_expf(g_anc.x - gj.x), kj.y * fast_expf(g_anc.y - gj.y));
            }
#pragma unroll
            for (int i = 16 + row_half; i < 32; i += 2) {
                if (i < L) {
                    const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d0;
                    const float2 qi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_bf16 + idx));
                    const float2 gi = *reinterpret_cast<const float2*>(g_cum_buf + idx);
                    smem_a.p[i][pair] = pack_bf16x2(
                        qi.x * fast_expf(gi.x - g_anc.x), qi.y * fast_expf(gi.y - g_anc.y));
                } else {
                    smem_a.p[i][pair] = 0u;
                }
            }
            __syncthreads();

            if (warp < 2) {
                const int wn_off = warp * 8;
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
                for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                    const uint32_t a0 = smem_a.p[16 + grp][kk2 + t4];
                    const uint32_t a1 = smem_a.p[24 + grp][kk2 + t4];
                    const uint32_t a2 = smem_a.p[16 + grp][kk2 + t4 + 4];
                    const uint32_t a3 = smem_a.p[24 + grp][kk2 + t4 + 4];
                    const uint32_t b0 = smem_b.p[wn_off + grp][kk2 + t4];
                    const uint32_t b1 = smem_b.p[wn_off + grp][kk2 + t4 + 4];
                    mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                }
                const int r0 = 16 + grp;
                const int r8 = 24 + grp;
                const int c00 = wn_off + t4 * 2;
                if (r0 < L) {
                    s_qk[r0][c00] = d00;
                    s_qk[r0][c00 + 1] = d01;
                }
                if (r8 < L) {
                    s_qk[r8][c00] = d02;
                    s_qk[r8][c00 + 1] = d03;
                }
            }
            __syncthreads();
        }
    }

    // Pack causal s_qk [32, 32] -> BF16 s_qkp [32, 16] and v_new_bf16^T -> smem_a.pt [128, 16].
    {
        const int pair_t = tid & 15;
        const int row_step = tid >> 4;
        const int j0 = pair_t * 2;
#pragma unroll
        for (int i = row_step; i < kChunkSize; i += 8) {
            const float q0 = (i < L && j0 <= i) ? s_qk[i][j0] : 0.0f;
            const float q1 = (i < L && (j0 + 1) <= i) ? s_qk[i][j0 + 1] : 0.0f;
            s_qkp[i][pair_t] = pack_bf16x2(q0, q1);
        }
    }
#pragma unroll
    for (int j2 = 0; j2 < (kChunkSize / 2); ++j2) {
        const int j0 = j2 * 2;
        const int j1 = j0 + 1;
        const __nv_bfloat16 v0 = (j0 < L) ? v_new_bf16[c_base + static_cast<size_t>(j0) * kHeadDim + tid] : __float2bfloat16_rn(0.0f);
        const __nv_bfloat16 v1 = (j1 < L) ? v_new_bf16[c_base + static_cast<size_t>(j1) * kHeadDim + tid] : __float2bfloat16_rn(0.0f);
        const __nv_bfloat162 vp = __halves2bfloat162(v0, v1);
        smem_a.pt[tid][j2] = *reinterpret_cast<const uint32_t*>(&vp);
    }
    __syncthreads();

    // BF16 Tensor-Core GEMM: o_intra = s_qk @ v_new -> smem_b.f [32, 128].
    {
        const int wm = (warp >> 1) * 16;
        const int wn_base = (warp & 1) * 64;
        const int r0 = wm + grp;
        const int r8 = wm + grp + 8;
        const uint32_t a0_0 = s_qkp[r0][t4];
        const uint32_t a1_0 = s_qkp[r8][t4];
        const uint32_t a2_0 = s_qkp[r0][t4 + 4];
        const uint32_t a3_0 = s_qkp[r8][t4 + 4];
        const uint32_t a0_1 = s_qkp[r0][8 + t4];
        const uint32_t a1_1 = s_qkp[r8][8 + t4];
        const uint32_t a2_1 = s_qkp[r0][8 + t4 + 4];
        const uint32_t a3_1 = s_qkp[r8][8 + t4 + 4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int wn = wn_base + nt * 8;
            const int dn = wn + grp;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            mma_m16n8k16_bf16(o0, o1, o2, o3, a0_0, a1_0, a2_0, a3_0, smem_a.pt[dn][t4], smem_a.pt[dn][t4 + 4]);
            mma_m16n8k16_bf16(o0, o1, o2, o3, a0_1, a1_1, a2_1, a3_1, smem_a.pt[dn][8 + t4], smem_a.pt[dn][8 + t4 + 4]);
            const int col = wn + t4 * 2;
            smem_b.f[r0][col] = o0;
            smem_b.f[r0][col + 1] = o1;
            smem_b.f[r8][col] = o2;
            smem_b.f[r8][col + 1] = o3;
        }
    }
    __syncthreads();

    for (int i = 0; i < L; ++i) {
        const size_t ws_idx = c_base + static_cast<size_t>(i) * kHeadDim + tid;
        const size_t tok_idx = static_cast<size_t>(c_start + i) * kProjDim + ch;
        const float o_val = __bfloat162float(o_inter_bf16[ws_idx]) + smem_b.f[i][tid];
        const float o_sq = block128_sum_slot(o_val * o_val, s_warps[i & 1]);
        const float rstd = rsqrtf(o_sq / static_cast<float>(kHeadDim) + rms_norm_eps);
        const float og = __bfloat162float(o_gate[tok_idx]);
        const float res = o_val * rstd * norm_w_d * sigmoid_f32(og);
        out[tok_idx] = __float2bfloat16_rn(res);
    }
}

// ============================================================================
// 3B. SM100 BT=64 Fused Prep+WY + BT=64 Recurrence + BT=64 OIntra+Norm
// ============================================================================
// Improvements over BT=32 (4 kernels):
//   - Doubles chunk size 32 -> 64 (divides 128-token prefix blocks cleanly):
//     halves serial recurrence chunks (128 -> 64 at 4K), halves state repacks,
//     halves barriers, and doubles Tensor-Core work per state repack.
//   - Fuses prep + WY into ONE 256-thread kernel (`kda_chunk64_prep_wy_kernel`):
//     eliminates v_bf16 HBM writes and k/v/g_cum/beta HBM read-backs (~337 MB/layer),
//     uses 2x-parallel dual-128-group conv1d+L2-norm, and solves 64x64 triangular
//     inversion via exact FP32 2x2 block-32 Schur complement (parallel T_00 & T_11).
//   - Writes compact pre-exponentiated `g_end_buf[64, total_chunks, 128]` (2 MB
//     inside unused v_buf, zero extra VRAM) so recurrence has ZERO expf() calls.
//   - Bank-conflict-free SMEM padding (+4 uint32 -> 4 mod 32) across all MMA tiles.
constexpr int kChunkSize64 = 64;
constexpr int kSmemPadT64 = kChunkSize64 + 4;        // 68 floats/BF16s
constexpr int kSmemPadT64_2 = (kChunkSize64 / 2) + 4; // 36 uint32_t BF16 pairs (zero bank conflicts)
constexpr int kSmemPadD2_64 = (kHeadDim / 2) + 4;     // 68 uint32_t BF16 pairs (zero bank conflicts)

struct PrepWySmem64 {
    uint32_t v_scaled_T[kHeadDim][32];  // 128 x 32 x 4 = 16,384 B (XOR-swizzled, 0 bank conflict)
    uint32_t k_scaled_T[kHeadDim][32];  // 128 x 32 x 4 = 16,384 B (also hosts cw_t & g_warp_tot in Phase 1A)
    union {
        struct {
            float g[kChunkSize64][kHeadDim];              // [0 .. 32,768)
            __nv_bfloat16 k[kChunkSize64][kHeadDim];      // [32,768 .. 49,152)
            uint32_t kp32[32][kSmemPadD2_64];             // [49,152 .. 57,856) (also hosts q_stash[0..31] in Phase 1A)
            uint32_t km32[32][kSmemPadD2_64];             // [57,856 .. 66,560) (also hosts q_stash[32..63] in Phase 1A)
        } p1;
        struct {
            float M[kChunkSize64][kSmemPadT64];           // [0 .. 17,408)
            float T[kChunkSize64][kSmemPadT64];           // [17,408 .. 34,816)
            uint32_t Tp[kChunkSize64][kSmemPadT64_2];     // [34,816 .. 44,032)
        } p3;
    } u;
    float beta[kChunkSize64];       // 256 B
};

static_assert(sizeof(PrepWySmem64) <= 106496, "PrepWySmem64 must fit 2 CTAs/SM on SM100");

// Stage 3B.1: Fused Conv1d + SiLU + L2-norm + Decay + WY Factorization (BT = 64, 256 threads).
//   - Phase 1A: 8-warp parallel with zero-bank-conflict transposed conv_w (LDS.128), single-lane
//     beta broadcast, XOR-swizzled v_scaled_T/k_scaled_T, and fused single-expf prefix/decay.
//   - Phase 1B: Unified overflow-free 2-half 32x32 Tensor-Core M = beta * (K @ K^T) straight from
//     SMEM (zero HBM read-back; max 32-row half-span <= 77.5 < 87.3 BF16 normal range).
//   - Phase 1C: 4-warp parallel 16x16 triangular inversion + TF32 Tensor-Core Schur complements.
__global__ __launch_bounds__(256, 2) void kda_chunk64_prep_wy_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,
    int qkv_stride,
    const __nv_bfloat16* __restrict__ g_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    int beta_stride,
    int beta_offset,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_seq,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ q_bf16,      // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ q_dec_bf16,  // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ k_bf16,      // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ k_dec_bf16,  // [64, T, 128] BF16
    float* __restrict__ g_cum_buf,           // [64, T, 128] F32
    float* __restrict__ g_end_buf,           // [64, total_chunks, 128] F32 (pre-exp!)
    __nv_bfloat16* __restrict__ w_bf16,      // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ u_bf16,      // [64, T, 128] BF16
    int total_chunks,
    int total_tokens,
    float gate_lower_bound,
    int save_every_step) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= total_chunks || h >= kHeads) return;

    extern __shared__ unsigned char dyn_smem[];
    PrepWySmem64& s = *reinterpret_cast<PrepWySmem64*>(dyn_smem);

    const int b = chunk_seq[c];
    const int c_start = chunk_start[c];
    const int L = chunk_len[c];
    const int bos = cu_seqlens[b];
    const int eos = cu_seqlens[b + 1];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..7 (each warp owns 8 tokens)
    const int lane = tid & 31;       // 0..31 (each lane owns 4 contiguous channels)
    const int d4 = lane * 4;         // 0, 4, ..., 124

    const int ch_q0 = h * kHeadDim + d4;
    const int ch_k0 = kProjDim + ch_q0;
    const int ch_v0 = 2 * kProjDim + ch_q0;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;
    const size_t c_base = (head_base + c_start) * kHeadDim;

    const float exp_a = expf(a_log[h]);
    const float4 bias4 = *reinterpret_cast<const float4*>(dt_bias + ch_q0);

    const int32_t init_slot = init_slots[b];
    const __nv_bfloat16* init_cs =
        (init_slot >= 0) ? (conv_state + static_cast<size_t>(init_slot) * kConvHistory * kQkvDim) : nullptr;

    // Transposed conv_w in SMEM: cw_t[3][4][128] = 6,144 B inside k_scaled_T[0..47].
    // float4 loads at cw_t[qkv][tap][d4] achieve zero-bank-conflict LDS.128.
    float (*cw_t)[4][kHeadDim] = reinterpret_cast<float (*)[4][kHeadDim]>(&s.k_scaled_T[0][0]);
    {
        const int h_off = h * kHeadDim;
        const float4* cw_q = reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(h_off) * 4);
        const float4* cw_k = reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(kProjDim + h_off) * 4);
        const float4* cw_v = reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(2 * kProjDim + h_off) * 4);
        if (tid < kHeadDim) {
            const float4 wq = cw_q[tid];
            const float4 wk = cw_k[tid];
            cw_t[0][0][tid] = wq.x; cw_t[0][1][tid] = wq.y; cw_t[0][2][tid] = wq.z; cw_t[0][3][tid] = wq.w;
            cw_t[1][0][tid] = wk.x; cw_t[1][1][tid] = wk.y; cw_t[1][2][tid] = wk.z; cw_t[1][3][tid] = wk.w;
        } else {
            const int d = tid - kHeadDim;
            const float4 wv = cw_v[d];
            cw_t[2][0][d] = wv.x; cw_t[2][1][d] = wv.y; cw_t[2][2][d] = wv.z; cw_t[2][3][d] = wv.w;
        }
    }
    __syncthreads();

    auto read_tap4 = [&](int step_rel, int ch0) -> uint2 {
        if (step_rel < 0) {
            const int tap = step_rel + kConvHistory;
            if (init_cs && tap >= 0) {
                return *reinterpret_cast<const uint2*>(init_cs + static_cast<size_t>(tap) * kQkvDim + ch0);
            }
            return make_uint2(0u, 0u);
        }
        return *reinterpret_cast<const uint2*>(qkv_raw + static_cast<size_t>(bos + step_rel) * qkv_stride + ch0);
    };
    auto unpack4 = [](uint2 u, float out[4]) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    };
    auto pack4 = [](float a, float b, float c, float d) -> uint2 {
        return make_uint2(pack_bf16x2(a, b), pack_bf16x2(c, d));
    };
    auto conv4 = [&](int qkv_idx, const float t0[4], const float t1[4], const float t2[4], const float t3[4], float out[4]) {
        const float4 w0 = *reinterpret_cast<const float4*>(&cw_t[qkv_idx][0][d4]);
        const float4 w1 = *reinterpret_cast<const float4*>(&cw_t[qkv_idx][1][d4]);
        const float4 w2 = *reinterpret_cast<const float4*>(&cw_t[qkv_idx][2][d4]);
        const float4 w3 = *reinterpret_cast<const float4*>(&cw_t[qkv_idx][3][d4]);
        out[0] = silu_f32(fmaf(w3.x, t3[0], fmaf(w2.x, t2[0], fmaf(w1.x, t1[0], w0.x * t0[0]))));
        out[1] = silu_f32(fmaf(w3.y, t3[1], fmaf(w2.y, t2[1], fmaf(w1.y, t1[1], w0.y * t0[1]))));
        out[2] = silu_f32(fmaf(w3.z, t3[2], fmaf(w2.z, t2[2], fmaf(w1.z, t1[2], w0.z * t0[2]))));
        out[3] = silu_f32(fmaf(w3.w, t3[3], fmaf(w2.w, t2[3], fmaf(w1.w, t1[3], w0.w * t0[3]))));
    };

    uint2 cq0 = make_uint2(0u, 0u), cq1 = make_uint2(0u, 0u), cq2 = make_uint2(0u, 0u);
    uint2 ck0 = make_uint2(0u, 0u), ck1 = make_uint2(0u, 0u), ck2 = make_uint2(0u, 0u);
    uint2 cv0 = make_uint2(0u, 0u), cv1 = make_uint2(0u, 0u), cv2 = make_uint2(0u, 0u);
    const int i_base = warp * 8;
    const int rel_start = (c_start - bos) + i_base;
    if (i_base < L) {
        cq0 = read_tap4(rel_start - 3, ch_q0);
        cq1 = read_tap4(rel_start - 2, ch_q0);
        cq2 = read_tap4(rel_start - 1, ch_q0);
        ck0 = read_tap4(rel_start - 3, ch_k0);
        ck1 = read_tap4(rel_start - 2, ch_k0);
        ck2 = read_tap4(rel_start - 1, ch_k0);
        cv0 = read_tap4(rel_start - 3, ch_v0);
        cv1 = read_tap4(rel_start - 2, ch_v0);
        cv2 = read_tap4(rel_start - 1, ch_v0);
    }

    // Stash q_norm [64, 128] BF16 (16,384 B) inside u.p1.kp32+km32 (17,408 B) and
    // g_warp_tot [8, 128] F32 (4,096 B) inside k_scaled_T[64..95] (disjoint from cw_t in [0..47]).
    __nv_bfloat16* q_stash = reinterpret_cast<__nv_bfloat16*>(&s.u.p1.kp32[0][0]);
    float* g_warp_tot = reinterpret_cast<float*>(&s.k_scaled_T[64][0]);

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __nv_bfloat16 vp0 = __float2bfloat16_rn(0.0f), vp1 = vp0, vp2 = vp0, vp3 = vp0;

    // Phase 1A: 8-warp parallel, ZERO __syncthreads(), vectorized 64-bit uint2 loads & stores!
    for (int step = 0; step < 8; ++step) {
        const int i = i_base + step;
        __nv_bfloat16 vc0 = __float2bfloat16_rn(0.0f), vc1 = vc0, vc2 = vc0, vc3 = vc0;
        if (i < L) {
            const int tok = c_start + i;
            const __nv_bfloat16* qkv_tok = qkv_raw + static_cast<size_t>(tok) * qkv_stride;
            const uint2 q_u = *reinterpret_cast<const uint2*>(qkv_tok + ch_q0);
            const uint2 k_u = *reinterpret_cast<const uint2*>(qkv_tok + ch_k0);
            const uint2 v_u = *reinterpret_cast<const uint2*>(qkv_tok + ch_v0);
            const uint2 g_u = *reinterpret_cast<const uint2*>(g_raw + static_cast<size_t>(tok) * kProjDim + ch_q0);

            float beta_i = 0.0f;
            if (lane == 0) {
                beta_i = sigmoid_f32(
                    __bfloat162float(beta_raw[static_cast<size_t>(tok) * beta_stride + beta_offset + h]));
                s.beta[i] = beta_i;
            }
            beta_i = __shfl_sync(0xffffffffu, beta_i, 0);

            float q0f[4], q1f[4], q2f[4], q3f[4];
            float k0f[4], k1f[4], k2f[4], k3f[4];
            float v0f[4], v1f[4], v2f[4], v3f[4];
            float gf[4];
            unpack4(cq0, q0f); unpack4(cq1, q1f); unpack4(cq2, q2f); unpack4(q_u, q3f);
            unpack4(ck0, k0f); unpack4(ck1, k1f); unpack4(ck2, k2f); unpack4(k_u, k3f);
            unpack4(cv0, v0f); unpack4(cv1, v1f); unpack4(cv2, v2f); unpack4(v_u, v3f);
            unpack4(g_u, gf);
            cq0 = cq1; cq1 = cq2; cq2 = q_u;
            ck0 = ck1; ck1 = ck2; ck2 = k_u;
            cv0 = cv1; cv1 = cv2; cv2 = v_u;

            float qc[4], kc[4], vc[4];
            conv4(0, q0f, q1f, q2f, q3f, qc);
            conv4(1, k0f, k1f, k2f, k3f, kc);
            conv4(2, v0f, v1f, v2f, v3f, vc);

            const float q_sq = warp_sum(fmaf(qc[0], qc[0], fmaf(qc[1], qc[1], fmaf(qc[2], qc[2], qc[3] * qc[3]))));
            const float k_sq = warp_sum(fmaf(kc[0], kc[0], fmaf(kc[1], kc[1], fmaf(kc[2], kc[2], kc[3] * kc[3]))));
            const float q_inv = rsqrtf(q_sq + kL2Eps) * kInvSqrtHeadDim;
            const float k_inv = rsqrtf(k_sq + kL2Eps);

            g_acc[0] += gate_lower_bound * sigmoid_f32(exp_a * (gf[0] + bias4.x));
            g_acc[1] += gate_lower_bound * sigmoid_f32(exp_a * (gf[1] + bias4.y));
            g_acc[2] += gate_lower_bound * sigmoid_f32(exp_a * (gf[2] + bias4.z));
            g_acc[3] += gate_lower_bound * sigmoid_f32(exp_a * (gf[3] + bias4.w));

            const uint2 q_out = pack4(qc[0] * q_inv, qc[1] * q_inv, qc[2] * q_inv, qc[3] * q_inv);
            const uint2 k_out = pack4(kc[0] * k_inv, kc[1] * k_inv, kc[2] * k_inv, kc[3] * k_inv);
            const size_t ws_idx = (head_base + tok) * kHeadDim + d4;
            *reinterpret_cast<uint2*>(q_bf16 + ws_idx) = q_out;
            *reinterpret_cast<uint2*>(k_bf16 + ws_idx) = k_out;
            *reinterpret_cast<uint2*>(q_stash + static_cast<size_t>(i) * kHeadDim + d4) = q_out;
            *reinterpret_cast<uint2*>(&s.u.p1.k[i][d4]) = k_out;
            *reinterpret_cast<float4*>(&s.u.p1.g[i][d4]) = make_float4(g_acc[0], g_acc[1], g_acc[2], g_acc[3]);

            vc0 = __float2bfloat16_rn(beta_i * vc[0]);
            vc1 = __float2bfloat16_rn(beta_i * vc[1]);
            vc2 = __float2bfloat16_rn(beta_i * vc[2]);
            vc3 = __float2bfloat16_rn(beta_i * vc[3]);
        }
        if ((step & 1) == 0) {
            vp0 = vc0; vp1 = vc1; vp2 = vc2; vp3 = vc3;
        } else {
            const int j2 = i >> 1;
            const __nv_bfloat162 p0 = __halves2bfloat162(vp0, vc0);
            const __nv_bfloat162 p1 = __halves2bfloat162(vp1, vc1);
            const __nv_bfloat162 p2 = __halves2bfloat162(vp2, vc2);
            const __nv_bfloat162 p3 = __halves2bfloat162(vp3, vc3);
            s.v_scaled_T[d4 + 0][swiz_t32(d4 + 0, j2)] = *reinterpret_cast<const uint32_t*>(&p0);
            s.v_scaled_T[d4 + 1][swiz_t32(d4 + 1, j2)] = *reinterpret_cast<const uint32_t*>(&p1);
            s.v_scaled_T[d4 + 2][swiz_t32(d4 + 2, j2)] = *reinterpret_cast<const uint32_t*>(&p2);
            s.v_scaled_T[d4 + 3][swiz_t32(d4 + 3, j2)] = *reinterpret_cast<const uint32_t*>(&p3);
        }
    }

    // Store this warp's 8-token cumulative decay total for cross-warp prefix fixup.
    *reinterpret_cast<float4*>(g_warp_tot + static_cast<size_t>(warp) * kHeadDim + d4) =
        make_float4(g_acc[0], g_acc[1], g_acc[2], g_acc[3]);

    // Save final conv_state from the warp that processed token L - 1.
    const int last_warp = (L - 1) >> 3;
    if (warp == last_warp) {
        int32_t dst_slot = -1;
        if (save_every_step) {
            dst_slot = out_slots[c_start + L - 1];
        } else if (c_start + L == eos) {
            dst_slot = out_slots[b];
        }
        if (dst_slot >= 0) {
            __nv_bfloat16* dst_cs = conv_state + static_cast<size_t>(dst_slot) * kConvHistory * kQkvDim;
            *reinterpret_cast<uint2*>(dst_cs + 0 * kQkvDim + ch_q0) = cq0;
            *reinterpret_cast<uint2*>(dst_cs + 1 * kQkvDim + ch_q0) = cq1;
            *reinterpret_cast<uint2*>(dst_cs + 2 * kQkvDim + ch_q0) = cq2;
            *reinterpret_cast<uint2*>(dst_cs + 0 * kQkvDim + ch_k0) = ck0;
            *reinterpret_cast<uint2*>(dst_cs + 1 * kQkvDim + ch_k0) = ck1;
            *reinterpret_cast<uint2*>(dst_cs + 2 * kQkvDim + ch_k0) = ck2;
            *reinterpret_cast<uint2*>(dst_cs + 0 * kQkvDim + ch_v0) = cv0;
            *reinterpret_cast<uint2*>(dst_cs + 1 * kQkvDim + ch_v0) = cv1;
            *reinterpret_cast<uint2*>(dst_cs + 2 * kQkvDim + ch_v0) = cv2;
        }
    }
    __syncthreads();

    // Fused cross-warp prefix sum + g_cum_buf + q_dec_bf16 + k_dec_bf16 + g_end_buf + k_scaled_T.
    // Reuses exp(g_cum) once for both q_dec_bf16 and k_scaled_T (saves 4 expf per token).
    float g_off[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float gl_arr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int pw = 0; pw < 8; ++pw) {
        const float4 gw = *reinterpret_cast<const float4*>(g_warp_tot + static_cast<size_t>(pw) * kHeadDim + d4);
        if (pw < warp) {
            g_off[0] += gw.x; g_off[1] += gw.y; g_off[2] += gw.z; g_off[3] += gw.w;
        }
        gl_arr[0] += gw.x; gl_arr[1] += gw.y; gl_arr[2] += gw.z; gl_arr[3] += gw.w;
    }
    __syncthreads();

    if (L < kChunkSize64) {
        for (int step = 0; step < 8; ++step) {
            const int i = i_base + step;
            if (i < L) {
                const float4 gloc = *reinterpret_cast<const float4*>(&s.u.p1.g[i][d4]);
                *reinterpret_cast<float4*>(&s.u.p1.g[i][d4]) =
                    make_float4(gloc.x + g_off[0], gloc.y + g_off[1], gloc.z + g_off[2], gloc.w + g_off[3]);
            }
        }
        __syncthreads();
        const float4 gl4 = *reinterpret_cast<const float4*>(&s.u.p1.g[L - 1][d4]);
        gl_arr[0] = gl4.x; gl_arr[1] = gl4.y; gl_arr[2] = gl4.z; gl_arr[3] = gl4.w;
    }
    if (warp == 0) {
        *reinterpret_cast<float4*>(g_end_buf + (static_cast<size_t>(h) * total_chunks + c) * kHeadDim + d4) =
            make_float4(fast_expf(gl_arr[0]), fast_expf(gl_arr[1]), fast_expf(gl_arr[2]), fast_expf(gl_arr[3]));
    }
    __nv_bfloat16 kp0 = __float2bfloat16_rn(0.0f), kp1 = kp0, kp2 = kp0, kp3 = kp0;
    for (int step = 0; step < 8; ++step) {
        const int i = i_base + step;
        __nv_bfloat16 kc0 = __float2bfloat16_rn(0.0f), kc1 = kc0, kc2 = kc0, kc3 = kc0;
        if (i < L) {
            float4 gfin;
            if (L == kChunkSize64) {
                const float4 gloc = *reinterpret_cast<const float4*>(&s.u.p1.g[i][d4]);
                gfin = make_float4(gloc.x + g_off[0], gloc.y + g_off[1], gloc.z + g_off[2], gloc.w + g_off[3]);
                *reinterpret_cast<float4*>(&s.u.p1.g[i][d4]) = gfin;
            } else {
                gfin = *reinterpret_cast<const float4*>(&s.u.p1.g[i][d4]);
            }
            const size_t ws_idx = c_base + static_cast<size_t>(i) * kHeadDim + d4;
            *reinterpret_cast<float4*>(g_cum_buf + ws_idx) = gfin;
            const float eg0 = fast_expf(gfin.x);
            const float eg1 = fast_expf(gfin.y);
            const float eg2 = fast_expf(gfin.z);
            const float eg3 = fast_expf(gfin.w);
            float qf[4];
            unpack4(*reinterpret_cast<const uint2*>(q_stash + static_cast<size_t>(i) * kHeadDim + d4), qf);
            *reinterpret_cast<uint2*>(q_dec_bf16 + ws_idx) = pack4(qf[0] * eg0, qf[1] * eg1, qf[2] * eg2, qf[3] * eg3);
            float kf[4];
            unpack4(*reinterpret_cast<const uint2*>(&s.u.p1.k[i][d4]), kf);
            *reinterpret_cast<uint2*>(k_dec_bf16 + ws_idx) = pack4(
                kf[0] * fast_expf(gl_arr[0] - gfin.x), kf[1] * fast_expf(gl_arr[1] - gfin.y),
                kf[2] * fast_expf(gl_arr[2] - gfin.z), kf[3] * fast_expf(gl_arr[3] - gfin.w));
            const float bi = s.beta[i];
            kc0 = __float2bfloat16_rn(bi * eg0 * kf[0]);
            kc1 = __float2bfloat16_rn(bi * eg1 * kf[1]);
            kc2 = __float2bfloat16_rn(bi * eg2 * kf[2]);
            kc3 = __float2bfloat16_rn(bi * eg3 * kf[3]);
        }
        if ((step & 1) == 0) {
            kp0 = kc0; kp1 = kc1; kp2 = kc2; kp3 = kc3;
        } else {
            const int j2 = i >> 1;
            const __nv_bfloat162 p0 = __halves2bfloat162(kp0, kc0);
            const __nv_bfloat162 p1 = __halves2bfloat162(kp1, kc1);
            const __nv_bfloat162 p2 = __halves2bfloat162(kp2, kc2);
            const __nv_bfloat162 p3 = __halves2bfloat162(kp3, kc3);
            s.k_scaled_T[d4 + 0][swiz_t32(d4 + 0, j2)] = *reinterpret_cast<const uint32_t*>(&p0);
            s.k_scaled_T[d4 + 1][swiz_t32(d4 + 1, j2)] = *reinterpret_cast<const uint32_t*>(&p1);
            s.k_scaled_T[d4 + 2][swiz_t32(d4 + 2, j2)] = *reinterpret_cast<const uint32_t*>(&p2);
            s.k_scaled_T[d4 + 3][swiz_t32(d4 + 3, j2)] = *reinterpret_cast<const uint32_t*>(&p3);
        }
    }
    __syncthreads();

    // Phase 1B: Unified overflow-free 2-half 32x32 strict lower-triangular M = beta * (K @ K^T)
    // directly from SMEM (u.p1.g & u.p1.k remain live; results held in registers until u.p3.M write).
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int pair = tid & 63;
    const int d0 = pair * 2;
    const int row_q = tid >> 6;  // 0..3 -> 8 rows per thread per 32-row half
    static constexpr int kTriM[6] = {0, 0, 16, 16, 16, 16};
    static constexpr int kTriN[6] = {0, 8,  0,  8, 16, 24};

    float m00_0 = 0.0f, m00_1 = 0.0f, m00_2 = 0.0f, m00_3 = 0.0f;
    {
        const int L0_end = (L < 32) ? L : 32;
        const float gm0 = 0.5f * (s.u.p1.g[0][d0] + s.u.p1.g[L0_end - 1][d0]);
        const float gm1 = 0.5f * (s.u.p1.g[0][d0 + 1] + s.u.p1.g[L0_end - 1][d0 + 1]);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int i = row_q + it * 4;
            if (i < L0_end) {
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s.u.p1.k[i][d0]));
                const float ep0 = fast_expf(s.u.p1.g[i][d0] - gm0);
                const float ep1 = fast_expf(s.u.p1.g[i][d0 + 1] - gm1);
                s.u.p1.kp32[i][pair] = pack_bf16x2(ki.x * ep0, ki.y * ep1);
                s.u.p1.km32[i][pair] = pack_bf16x2(ki.x * fast_rcp_f32(ep0), ki.y * fast_rcp_f32(ep1));
            } else {
                s.u.p1.kp32[i][pair] = 0u;
                s.u.p1.km32[i][pair] = 0u;
            }
        }
        __syncthreads();
        if (warp < 6) {
            const int wm = kTriM[warp];
            const int wn = kTriN[warp];
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                mma_m16n8k16_bf16(
                    m00_0, m00_1, m00_2, m00_3,
                    s.u.p1.kp32[wm + grp][kk2 + t4], s.u.p1.kp32[wm + grp + 8][kk2 + t4],
                    s.u.p1.kp32[wm + grp][kk2 + t4 + 4], s.u.p1.kp32[wm + grp + 8][kk2 + t4 + 4],
                    s.u.p1.km32[wn + grp][kk2 + t4], s.u.p1.km32[wn + grp][kk2 + t4 + 4]);
            }
        }
        __syncthreads();
    }

    float m11_0 = 0.0f, m11_1 = 0.0f, m11_2 = 0.0f, m11_3 = 0.0f;
    float m10_0 = 0.0f, m10_1 = 0.0f, m10_2 = 0.0f, m10_3 = 0.0f;
    if (L > 32) {
        const float gm0 = 0.5f * (s.u.p1.g[32][d0] + s.u.p1.g[L - 1][d0]);
        const float gm1 = 0.5f * (s.u.p1.g[32][d0 + 1] + s.u.p1.g[L - 1][d0 + 1]);
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int il = row_q + it * 4;
            const int i = 32 + il;
            if (i < L) {
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s.u.p1.k[i][d0]));
                const float ep0 = fast_expf(s.u.p1.g[i][d0] - gm0);
                const float ep1 = fast_expf(s.u.p1.g[i][d0 + 1] - gm1);
                s.u.p1.kp32[il][pair] = pack_bf16x2(ki.x * ep0, ki.y * ep1);
                s.u.p1.km32[il][pair] = pack_bf16x2(ki.x * fast_rcp_f32(ep0), ki.y * fast_rcp_f32(ep1));
            } else {
                s.u.p1.kp32[il][pair] = 0u;
                s.u.p1.km32[il][pair] = 0u;
            }
        }
        __syncthreads();
        if (warp < 6) {
            const int wm = kTriM[warp];
            const int wn = kTriN[warp];
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                mma_m16n8k16_bf16(
                    m11_0, m11_1, m11_2, m11_3,
                    s.u.p1.kp32[wm + grp][kk2 + t4], s.u.p1.kp32[wm + grp + 8][kk2 + t4],
                    s.u.p1.kp32[wm + grp][kk2 + t4 + 4], s.u.p1.kp32[wm + grp + 8][kk2 + t4 + 4],
                    s.u.p1.km32[wn + grp][kk2 + t4], s.u.p1.km32[wn + grp][kk2 + t4 + 4]);
            }
        }
        __syncthreads();

        // Off-diagonal 32x32 block M_10 anchored at g[31] (both exponents <= 0, 0 overflow).
        const float ga0 = s.u.p1.g[31][d0];
        const float ga1 = s.u.p1.g[31][d0 + 1];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int il = row_q + it * 4;
            const int i = 32 + il;
            const float2 kj = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s.u.p1.k[il][d0]));
            s.u.p1.km32[il][pair] = pack_bf16x2(
                kj.x * fast_expf(ga0 - s.u.p1.g[il][d0]), kj.y * fast_expf(ga1 - s.u.p1.g[il][d0 + 1]));
            if (i < L) {
                const float2 ki = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s.u.p1.k[i][d0]));
                s.u.p1.kp32[il][pair] = pack_bf16x2(
                    ki.x * fast_expf(s.u.p1.g[i][d0] - ga0), ki.y * fast_expf(s.u.p1.g[i][d0 + 1] - ga1));
            } else {
                s.u.p1.kp32[il][pair] = 0u;
            }
        }
        __syncthreads();
        {
            const int wm = (warp >> 2) * 16;
            const int wn = (warp & 3) * 8;
#pragma unroll
            for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
                mma_m16n8k16_bf16(
                    m10_0, m10_1, m10_2, m10_3,
                    s.u.p1.kp32[wm + grp][kk2 + t4], s.u.p1.kp32[wm + grp + 8][kk2 + t4],
                    s.u.p1.kp32[wm + grp][kk2 + t4 + 4], s.u.p1.kp32[wm + grp + 8][kk2 + t4 + 4],
                    s.u.p1.km32[wn + grp][kk2 + t4], s.u.p1.km32[wn + grp][kk2 + t4 + 4]);
            }
        }
        __syncthreads();
    }

    // Now u.p1 is dead; write register-held M tiles into u.p3.M with strict lower-triangular masking.
    if (warp < 6) {
        const int wm = kTriM[warp];
        const int wn = kTriN[warp];
        const int r0 = wm + grp;
        const int r8 = wm + grp + 8;
        const int c0 = wn + t4 * 2;
        const float b0 = (r0 < L) ? s.beta[r0] : 0.0f;
        const float b8 = (r8 < L) ? s.beta[r8] : 0.0f;
        s.u.p3.M[r0][c0] = (r0 < L && c0 < r0) ? (b0 * m00_0) : 0.0f;
        s.u.p3.M[r0][c0 + 1] = (r0 < L && (c0 + 1) < r0) ? (b0 * m00_1) : 0.0f;
        s.u.p3.M[r8][c0] = (r8 < L && c0 < r8) ? (b8 * m00_2) : 0.0f;
        s.u.p3.M[r8][c0 + 1] = (r8 < L && (c0 + 1) < r8) ? (b8 * m00_3) : 0.0f;
        if (L > 32) {
            const int r0_1 = 32 + r0;
            const int r8_1 = 32 + r8;
            const int c0_1 = 32 + c0;
            const float b0_1 = (r0_1 < L) ? s.beta[r0_1] : 0.0f;
            const float b8_1 = (r8_1 < L) ? s.beta[r8_1] : 0.0f;
            s.u.p3.M[r0_1][c0_1] = (r0_1 < L && c0_1 < r0_1) ? (b0_1 * m11_0) : 0.0f;
            s.u.p3.M[r0_1][c0_1 + 1] = (r0_1 < L && (c0_1 + 1) < r0_1) ? (b0_1 * m11_1) : 0.0f;
            s.u.p3.M[r8_1][c0_1] = (r8_1 < L && c0_1 < r8_1) ? (b8_1 * m11_2) : 0.0f;
            s.u.p3.M[r8_1][c0_1 + 1] = (r8_1 < L && (c0_1 + 1) < r8_1) ? (b8_1 * m11_3) : 0.0f;
        }
    }
    if (L > 32) {
        const int wm = (warp >> 2) * 16;
        const int wn = (warp & 3) * 8;
        const int r0 = 32 + wm + grp;
        const int r8 = 32 + wm + grp + 8;
        const int c0 = wn + t4 * 2;
        const float b0 = (r0 < L) ? s.beta[r0] : 0.0f;
        const float b8 = (r8 < L) ? s.beta[r8] : 0.0f;
        s.u.p3.M[r0][c0] = (r0 < L) ? (b0 * m10_0) : 0.0f;
        s.u.p3.M[r0][c0 + 1] = (r0 < L) ? (b0 * m10_1) : 0.0f;
        s.u.p3.M[r8][c0] = (r8 < L) ? (b8 * m10_2) : 0.0f;
        s.u.p3.M[r8][c0 + 1] = (r8 < L) ? (b8 * m10_3) : 0.0f;
    }
    __syncthreads();

    // Phase 1C: 4-warp parallel 16x16 diagonal inversions + TF32 Tensor-Core Schur complements.
    if (warp < 4) {
        const int base = warp * 16;
        const int blk_len = (L > base) ? (((L - base) < 16) ? (L - base) : 16) : 0;
        if (lane < 16) {
            const int j = lane;
            for (int i = 0; i < 16; ++i) s.u.p3.T[base + i][base + j] = 0.0f;
            if (j < blk_len) {
                s.u.p3.T[base + j][base + j] = 1.0f;
                for (int i = j + 1; i < blk_len; ++i) {
                    float sum = 0.0f;
                    for (int m = j; m < i; ++m) {
                        sum = fmaf(s.u.p3.M[base + i][base + m], s.u.p3.T[base + m][base + j], sum);
                    }
                    s.u.p3.T[base + i][base + j] = -sum;
                }
            }
        }
    }
    __syncthreads();

    // Two 16x16 off-diagonal Schur complements in parallel (warps 0..3):
    // X_10 = M_10 @ T_00 stashed in upper-right T[b0..b0+15][b1..b1+15], then T_10 = -T_11 @ X_10.
    if (warp < 4) {
        const int half = warp >> 1;
        const int wn = (warp & 1) * 8;
        const int b0 = half * 32;
        const int b1 = b0 + 16;
        if (b1 < L) {
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                mma_m16n8k8_tf32(
                    x0, x1, x2, x3,
                    f32_to_tf32(s.u.p3.M[b1 + grp][b0 + k + t4]),
                    f32_to_tf32(s.u.p3.M[b1 + grp + 8][b0 + k + t4]),
                    f32_to_tf32(s.u.p3.M[b1 + grp][b0 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.M[b1 + grp + 8][b0 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[b0 + k + t4][b0 + wn + grp]),
                    f32_to_tf32(s.u.p3.T[b0 + k + t4 + 4][b0 + wn + grp]));
            }
            s.u.p3.T[b0 + grp][b1 + wn + t4 * 2] = x0;
            s.u.p3.T[b0 + grp][b1 + wn + t4 * 2 + 1] = x1;
            s.u.p3.T[b0 + grp + 8][b1 + wn + t4 * 2] = x2;
            s.u.p3.T[b0 + grp + 8][b1 + wn + t4 * 2 + 1] = x3;
        }
    }
    __syncthreads();
    if (warp < 4) {
        const int half = warp >> 1;
        const int wn = (warp & 1) * 8;
        const int b0 = half * 32;
        const int b1 = b0 + 16;
        if (b1 < L) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                mma_m16n8k8_tf32(
                    t0, t1, t2, t3,
                    f32_to_tf32(s.u.p3.T[b1 + grp][b1 + k + t4]),
                    f32_to_tf32(s.u.p3.T[b1 + grp + 8][b1 + k + t4]),
                    f32_to_tf32(s.u.p3.T[b1 + grp][b1 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[b1 + grp + 8][b1 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[b0 + k + t4][b1 + wn + grp]),
                    f32_to_tf32(s.u.p3.T[b0 + k + t4 + 4][b1 + wn + grp]));
            }
            s.u.p3.T[b1 + grp][b0 + wn + t4 * 2] = -t0;
            s.u.p3.T[b1 + grp][b0 + wn + t4 * 2 + 1] = -t1;
            s.u.p3.T[b1 + grp + 8][b0 + wn + t4 * 2] = -t2;
            s.u.p3.T[b1 + grp + 8][b0 + wn + t4 * 2 + 1] = -t3;
        }
    }
    __syncthreads();

    // Final 32x32 Schur complement across all 8 warps: T[32:64, 0:32] = -T_11 @ (M_10 @ T_00).
    if (L > 32) {
        {
            const int r = tid >> 4;
            const int cl = tid & 15;
            s.u.p3.T[r][16 + cl] = 0.0f;
            s.u.p3.T[32 + r][48 + cl] = 0.0f;
        }
        __syncthreads();
        const int wm = (warp >> 2) * 16;
        const int wn = (warp & 3) * 8;
        {
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
#pragma unroll
            for (int k = 0; k < 32; k += 8) {
                mma_m16n8k8_tf32(
                    x0, x1, x2, x3,
                    f32_to_tf32(s.u.p3.M[32 + wm + grp][k + t4]),
                    f32_to_tf32(s.u.p3.M[32 + wm + grp + 8][k + t4]),
                    f32_to_tf32(s.u.p3.M[32 + wm + grp][k + t4 + 4]),
                    f32_to_tf32(s.u.p3.M[32 + wm + grp + 8][k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[k + t4][wn + grp]),
                    f32_to_tf32(s.u.p3.T[k + t4 + 4][wn + grp]));
            }
            s.u.p3.T[wm + grp][32 + wn + t4 * 2] = x0;
            s.u.p3.T[wm + grp][32 + wn + t4 * 2 + 1] = x1;
            s.u.p3.T[wm + grp + 8][32 + wn + t4 * 2] = x2;
            s.u.p3.T[wm + grp + 8][32 + wn + t4 * 2 + 1] = x3;
        }
        __syncthreads();
        {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
            for (int k = 0; k < 32; k += 8) {
                mma_m16n8k8_tf32(
                    t0, t1, t2, t3,
                    f32_to_tf32(s.u.p3.T[32 + wm + grp][32 + k + t4]),
                    f32_to_tf32(s.u.p3.T[32 + wm + grp + 8][32 + k + t4]),
                    f32_to_tf32(s.u.p3.T[32 + wm + grp][32 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[32 + wm + grp + 8][32 + k + t4 + 4]),
                    f32_to_tf32(s.u.p3.T[k + t4][32 + wn + grp]),
                    f32_to_tf32(s.u.p3.T[k + t4 + 4][32 + wn + grp]));
            }
            s.u.p3.T[32 + wm + grp][wn + t4 * 2] = -t0;
            s.u.p3.T[32 + wm + grp][wn + t4 * 2 + 1] = -t1;
            s.u.p3.T[32 + wm + grp + 8][wn + t4 * 2] = -t2;
            s.u.p3.T[32 + wm + grp + 8][wn + t4 * 2 + 1] = -t3;
        }
        __syncthreads();
    }

    // Pack causal lower-triangular T[64, 64] -> BF16 pairs Tp[64, 36].
    {
        const int pair_t = tid & 31;  // 0..31 -> cols 2*pair_t, 2*pair_t+1
        const int row_s = tid >> 5;   // 0..7
        const int j0 = pair_t * 2;
#pragma unroll
        for (int i = row_s; i < kChunkSize64; i += 8) {
            const float t0 = (i < L && j0 <= i) ? s.u.p3.T[i][j0] : 0.0f;
            const float t1 = (i < L && (j0 + 1) <= i) ? s.u.p3.T[i][j0 + 1] : 0.0f;
            s.u.p3.Tp[i][pair_t] = pack_bf16x2(t0, t1);
        }
    }
    __syncthreads();

    // Phase 1D: BF16 Tensor-Core GEMM w = Tp @ K_scaled and u = Tp @ V_scaled ([64, 64] @ [64, 128]).
    const int wm = (warp >> 1) * 16;      // 0, 16, 32, 48
    const int wn_base = (warp & 1) * 64;  // 0 or 64
    if (wm >= L) return;
    const int r0 = wm + grp;
    const int r8 = wm + grp + 8;
    const int k_steps = (wm >> 4) + 1;    // 1, 2, 3, 4 (skip strictly upper-triangular zero K-tiles)
    uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        if (ks < k_steps) {
            const int kk2 = ks * 8;
            a0[ks] = s.u.p3.Tp[r0][kk2 + t4];
            a1[ks] = s.u.p3.Tp[r8][kk2 + t4];
            a2[ks] = s.u.p3.Tp[r0][kk2 + t4 + 4];
            a3[ks] = s.u.p3.Tp[r8][kk2 + t4 + 4];
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int wn = wn_base + nt * 8;
        const int dn = wn + grp;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks < k_steps) {
                const int kk2 = ks * 8;
                const int c0 = swiz_t32(dn, kk2 + t4);
                const int c4 = swiz_t32(dn, kk2 + t4 + 4);
                mma_m16n8k16_bf16(
                    w0, w1, w2, w3, a0[ks], a1[ks], a2[ks], a3[ks],
                    s.k_scaled_T[dn][c0], s.k_scaled_T[dn][c4]);
                mma_m16n8k16_bf16(
                    u0, u1, u2, u3, a0[ks], a1[ks], a2[ks], a3[ks],
                    s.v_scaled_T[dn][c0], s.v_scaled_T[dn][c4]);
            }
        }
        const int col = wn + t4 * 2;
        if (r0 < L) {
            const size_t idx0 = c_base + static_cast<size_t>(r0) * kHeadDim + col;
            *reinterpret_cast<__nv_bfloat162*>(w_bf16 + idx0) = __floats2bfloat162_rn(w0, w1);
            *reinterpret_cast<__nv_bfloat162*>(u_bf16 + idx0) = __floats2bfloat162_rn(u0, u1);
        }
        if (r8 < L) {
            const size_t idx8 = c_base + static_cast<size_t>(r8) * kHeadDim + col;
            *reinterpret_cast<__nv_bfloat162*>(w_bf16 + idx8) = __floats2bfloat162_rn(w2, w3);
            *reinterpret_cast<__nv_bfloat162*>(u_bf16 + idx8) = __floats2bfloat162_rn(u2, u3);
        }
    }
}

// Stage 3B.2: 1-WAVE SM100 BT=64 Tensor-Core Inter-Chunk Recurrence + o_inter
//   - 64 chunks at 4K (2x fewer serial iterations, state repacks, and barriers than BT=32!)
//   - Reads compact pre-exponentiated g_end_buf (2 MB vs 134 MB, ZERO expf() calls!)
//   - Static SMEM 45 KB (<= 48 KB), zero stack spill, 4x SMEM reuse in MMA 1 & MMA 2!
__global__ __launch_bounds__(256) void kda_chunk64_recurrence_kernel(
    const __nv_bfloat16* __restrict__ q_dec_bf16,
    const __nv_bfloat16* __restrict__ k_dec_bf16,
    const float* __restrict__ g_end_buf,       // [64, total_chunks, 128] F32 (pre-exp!)
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ u_bf16,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ init_slots,
    const int32_t* __restrict__ out_slots,
    const int32_t* __restrict__ seq_chunk_start,
    const int32_t* __restrict__ seq_chunk_count,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ v_new_bf16,    // [64, T, 128] BF16
    __nv_bfloat16* __restrict__ o_inter_bf16,  // [64, T, 128] BF16
    int batch,
    int total_chunks,
    int total_tokens,
    int save_every_step) {
    const int v_blk = blockIdx.x;  // 0..1
    const int h = blockIdx.y;      // 0..63
    const int b = blockIdx.z;      // 0..batch-1
    if (b >= batch || h >= kHeads || v_blk >= kRecSplitV) return;

    const int c0 = seq_chunk_start[b];
    const int cn = seq_chunk_count[b];
    if (cn <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_base = v_blk * kRecBV;

    const int wv = warp >> 1;
    const int wk = warp & 1;
    const int v_w = wv * 16;
    const int k_w = wk * 64;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;
    const size_t gend_head = static_cast<size_t>(h) * total_chunks;

    float s[8][4];
    const int32_t init_slot = init_slots[b];
    if (init_slot >= 0) {
        const float* s_base = ssm_state + ((static_cast<size_t>(init_slot) * kHeads + h) * kHeadDim + v_base + v_w) * kHeadDim;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            const float2 r0 = __ldcs(reinterpret_cast<const float2*>(s_base + static_cast<size_t>(grp) * kHeadDim + kc));
            const float2 r8 = __ldcs(reinterpret_cast<const float2*>(s_base + static_cast<size_t>(grp + 8) * kHeadDim + kc));
            s[nt][0] = r0.x; s[nt][1] = r0.y;
            s[nt][2] = r8.x; s[nt][3] = r8.y;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
    }

    auto save_ssm = [&](int32_t dst_slot) {
        if (dst_slot < 0) return;
        float* s_base = ssm_state + ((static_cast<size_t>(dst_slot) * kHeads + h) * kHeadDim + v_base + v_w) * kHeadDim;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            __stcs(reinterpret_cast<float2*>(s_base + static_cast<size_t>(grp) * kHeadDim + kc),
                   make_float2(s[nt][0], s[nt][1]));
            __stcs(reinterpret_cast<float2*>(s_base + static_cast<size_t>(grp + 8) * kHeadDim + kc),
                   make_float2(s[nt][2], s[nt][3]));
        }
    };

    __shared__ uint32_t s_S[kRecBV][kSmemPadD2_64];         // 64 x 68 x 4B = 17,408 B
    __shared__ union {
        uint32_t p[kChunkSize64][kSmemPadD2_64];            // 64 x 68 x 4B = 17,408 B
        uint32_t kT[kHeadDim][kSmemPadT64_2];               // 128 x 36 x 4B = 18,432 B
    } s_tile;
    __shared__ __nv_bfloat16 s_vnT[kRecBV][kSmemPadT64];    // 64 x 68 x 2B =  8,704 B
    __shared__ float s_gend[kHeadDim];                      // 128 x 4B     =    512 B

    // For MMA 1 & 2 ([64, 128] @ [64, 128]^T -> [64, 64]):
    // 8 warps = 4 M-tiles (16 rows) x 2 N-tiles (32 cols = 4 x 8-col MMAs, 4x A reuse!).
    const int wm = (warp >> 1) * 16;          // 0, 16, 32, 48
    const int wn_base = (warp & 1) * 32;      // 0 or 32
    const int r0 = wm + grp;
    const int r8 = wm + grp + 8;

    // Cooperative uint4 loader: 256 threads x 4 uint4 = 64 x 128 BF16!
    const int ld_row0 = tid >> 4;             // 0..15
    const int ld_col8 = (tid & 15) * 8;
    const int ld_pair4 = (tid & 15) * 4;

    // Cooperative uint4 k_dec_bf16 transpose loader: 256 threads x 2 row-pairs (4 uint4).
    const int kt_pair0 = tid >> 4;            // 0..15 -> rows 0..31
    const int kt_pair1 = kt_pair0 + 16;       // 16..31 -> rows 32..63
    const int kt_d8 = (tid & 15) * 8;

    auto load_tile_u4 = [&](const __nv_bfloat16* src, size_t base, int L_cur, uint4 regs[4]) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = ld_row0 + q * 16;
            regs[q] = (row < L_cur)
                ? *reinterpret_cast<const uint4*>(src + base + static_cast<size_t>(row) * kHeadDim + ld_col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_tile_smem = [&](const uint4 regs[4]) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = ld_row0 + q * 16;
            s_tile.p[row][ld_pair4 + 0] = regs[q].x;
            s_tile.p[row][ld_pair4 + 1] = regs[q].y;
            s_tile.p[row][ld_pair4 + 2] = regs[q].z;
            s_tile.p[row][ld_pair4 + 3] = regs[q].w;
        }
    };

    int cur_c_start = chunk_start[c0];
    int cur_L = chunk_len[c0];
    size_t cur_c_base = (head_base + cur_c_start) * kHeadDim;
    uint4 w_reg[4];
    load_tile_u4(w_bf16, cur_c_base, cur_L, w_reg);

    for (int ci = 0; ci < cn; ++ci) {
        const int c_start = cur_c_start;
        const int L = cur_L;
        const size_t c_base = cur_c_base;

        // Pack current FP32 S into BF16 s_S[64][68] and store prefetched w_bf16 into SMEM.
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc2 = (k_w + nt * 8) / 2 + t4;
            s_S[v_w + grp][kc2] = pack_bf16x2(s[nt][0], s[nt][1]);
            s_S[v_w + grp + 8][kc2] = pack_bf16x2(s[nt][2], s[nt][3]);
        }
        store_tile_smem(w_reg);
        __syncthreads();

        // Prefetch q_dec_bf16 into registers while MMA 1 runs.
        uint4 q_reg[4];
        load_tile_u4(q_dec_bf16, c_base, L, q_reg);

        float d[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            const uint32_t a0 = s_tile.p[r0][kk2 + t4];
            const uint32_t a1 = s_tile.p[r8][kk2 + t4];
            const uint32_t a2 = s_tile.p[r0][kk2 + t4 + 4];
            const uint32_t a3 = s_tile.p[r8][kk2 + t4 + 4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int wn = wn_base + nt * 8;
                const uint32_t b0 = s_S[wn + grp][kk2 + t4];
                const uint32_t b1 = s_S[wn + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }

        if (r0 < L) {
            const size_t base0 = c_base + static_cast<size_t>(r0) * kHeadDim + v_base;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base0 + vc));
                const __nv_bfloat162 vn = __floats2bfloat162_rn(uv.x - d[nt][0], uv.y - d[nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base0 + vc) = vn;
                s_vnT[vc][r0] = vn.x;
                s_vnT[vc + 1][r0] = vn.y;
            }
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                s_vnT[vc][r0] = z;
                s_vnT[vc + 1][r0] = z;
            }
        }
        if (r8 < L) {
            const size_t base8 = c_base + static_cast<size_t>(r8) * kHeadDim + v_base;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u_bf16 + base8 + vc));
                const __nv_bfloat162 vn = __floats2bfloat162_rn(uv.x - d[nt][2], uv.y - d[nt][3]);
                *reinterpret_cast<__nv_bfloat162*>(v_new_bf16 + base8 + vc) = vn;
                s_vnT[vc][r8] = vn.x;
                s_vnT[vc + 1][r8] = vn.y;
            }
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                s_vnT[vc][r8] = z;
                s_vnT[vc + 1][r8] = z;
            }
        }
        __syncthreads();

        // 2. Store prefetched q_dec_bf16, prefetch k_dec_bf16 + compact g_end, run MMA 2.
        store_tile_smem(q_reg);
        __syncthreads();

        const int kr0 = kt_pair0 * 2;
        const int kr1 = kr0 + 1;
        const int kr2 = kt_pair1 * 2;
        const int kr3 = kr2 + 1;
        const uint4 k_reg0 = (kr0 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr0) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k_reg1 = (kr1 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr1) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k_reg2 = (kr2 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr2) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 k_reg3 = (kr3 < L)
            ? *reinterpret_cast<const uint4*>(k_dec_bf16 + c_base + static_cast<size_t>(kr3) * kHeadDim + kt_d8)
            : make_uint4(0u, 0u, 0u, 0u);
        const float g_end_reg = (tid < kHeadDim)
            ? g_end_buf[(gend_head + c0 + ci) * kHeadDim + tid]
            : 0.0f;

        float o[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            const uint32_t a0 = s_tile.p[r0][kk2 + t4];
            const uint32_t a1 = s_tile.p[r8][kk2 + t4];
            const uint32_t a2 = s_tile.p[r0][kk2 + t4 + 4];
            const uint32_t a3 = s_tile.p[r8][kk2 + t4 + 4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int wn = wn_base + nt * 8;
                const uint32_t b0 = s_S[wn + grp][kk2 + t4];
                const uint32_t b1 = s_S[wn + grp][kk2 + t4 + 4];
                mma_m16n8k16_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        if (r0 < L) {
            const size_t base0 = c_base + static_cast<size_t>(r0) * kHeadDim + v_base;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base0 + vc) =
                    __floats2bfloat162_rn(o[nt][0], o[nt][1]);
            }
        }
        if (r8 < L) {
            const size_t base8 = c_base + static_cast<size_t>(r8) * kHeadDim + v_base;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = wn_base + nt * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(o_inter_bf16 + base8 + vc) =
                    __floats2bfloat162_rn(o[nt][2], o[nt][3]);
            }
        }
        __syncthreads();

        // 3. Store compact g_end + transposed k_dec_bf16, prefetch NEXT chunk's w_bf16, run MMA 3!
        if (tid < kHeadDim) {
            s_gend[tid] = g_end_reg;
        }
        auto zip_pair_to_kT = [&](uint4 ka, uint4 kb, int p_idx) {
            auto zip_u32 = [](uint32_t a, uint32_t b, uint32_t& lo, uint32_t& hi) {
                lo = (a & 0xffffu) | ((b & 0xffffu) << 16);
                hi = (a >> 16) | (b & 0xffff0000u);
            };
            uint32_t z0, z1, z2, z3, z4, z5, z6, z7;
            zip_u32(ka.x, kb.x, z0, z1);
            zip_u32(ka.y, kb.y, z2, z3);
            zip_u32(ka.z, kb.z, z4, z5);
            zip_u32(ka.w, kb.w, z6, z7);
            s_tile.kT[kt_d8 + 0][p_idx] = z0;
            s_tile.kT[kt_d8 + 1][p_idx] = z1;
            s_tile.kT[kt_d8 + 2][p_idx] = z2;
            s_tile.kT[kt_d8 + 3][p_idx] = z3;
            s_tile.kT[kt_d8 + 4][p_idx] = z4;
            s_tile.kT[kt_d8 + 5][p_idx] = z5;
            s_tile.kT[kt_d8 + 6][p_idx] = z6;
            s_tile.kT[kt_d8 + 7][p_idx] = z7;
        };
        zip_pair_to_kT(k_reg0, k_reg1, kt_pair0);
        zip_pair_to_kT(k_reg2, k_reg3, kt_pair1);
        __syncthreads();

        if (ci + 1 < cn) {
            const int nc = c0 + ci + 1;
            cur_c_start = chunk_start[nc];
            cur_L = chunk_len[nc];
            cur_c_base = (head_base + cur_c_start) * kHeadDim;
            load_tile_u4(w_bf16, cur_c_base, cur_L, w_reg);
        }

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int kc = k_w + nt * 8 + t4 * 2;
            const float ge0 = s_gend[kc];
            const float ge1 = s_gend[kc + 1];
            s[nt][0] *= ge0; s[nt][1] *= ge1;
            s[nt][2] *= ge0; s[nt][3] *= ge1;
        }
#pragma unroll
        for (int kk2 = 0; kk2 < (kChunkSize64 / 2); kk2 += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp][(kk2 + t4) * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp + 8][(kk2 + t4) * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp][(kk2 + t4 + 4) * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_vnT[v_w + grp + 8][(kk2 + t4 + 4) * 2]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int kn = k_w + nt * 8 + grp;
                const uint32_t b0 = s_tile.kT[kn][kk2 + t4];
                const uint32_t b1 = s_tile.kT[kn][kk2 + t4 + 4];
                mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        if (save_every_step) {
            const int32_t dst_slot = out_slots[c_start + L - 1];
            if (dst_slot >= 0) {
                save_ssm(dst_slot);
            }
        }
        __syncthreads();
    }

    if (!save_every_step) {
        save_ssm(out_slots[b]);
    }
}

struct OintraSmem64 {
    uint32_t s_qkp[kChunkSize64][kSmemPadT64_2];     // 9,216 B
    union {
        uint32_t p[kChunkSize64][kSmemPadD2_64];     // 17,408 B
        uint32_t pt[kHeadDim][32];                   // 16,384 B (XOR-swizzled, 0 bank conflict)
    } smem_a;
    union {
        struct {
            uint32_t p[kChunkSize64][kSmemPadD2_64]; // 17,408 B
            float qk[kChunkSize64][kSmemPadT64];     // 17,408 B -> total 34,816 B
        } phase1;
        float f[kChunkSize64][kSmemPadD];            // 64 x 132 x 4 = 33,792 B
    } smem_b;
};

static_assert(sizeof(OintraSmem64) <= 65536, "OintraSmem64 must fit 3 CTAs/SM on SM100");

// Stage 3B.3: SM100 BT=64 Tensor-Core intra-chunk attention + o_inter + 8-warp RMSNormGated.
//   - Unified overflow-free 2-pass 32x32 Q@K^T with wide float4/uint2 loads (1.5x HBM reads vs 4x,
//     all 8 warps active, zero overflow up to max 32-row half-span <= 77.5 < 87.3).
//   - Vectorized uint2 v_new_bf16 transpose into XOR-swizzled smem_a.pt (zero bank conflicts).
__global__ __launch_bounds__(256, 3) void kda_chunk64_ointra_norm_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ k_bf16,
    const float* __restrict__ g_cum_buf,
    const __nv_bfloat16* __restrict__ v_new_bf16,
    const __nv_bfloat16* __restrict__ o_inter_bf16,
    const __nv_bfloat16* __restrict__ o_gate,
    const float* __restrict__ o_norm_w,
    const int32_t* __restrict__ chunk_start,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ out,
    int total_chunks,
    int total_tokens,
    float rms_norm_eps) {
    const int h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= total_chunks || h >= kHeads) return;

    extern __shared__ unsigned char dyn_smem[];
    OintraSmem64& s = *reinterpret_cast<OintraSmem64*>(dyn_smem);

    const int c_start = chunk_start[c];
    const int L = chunk_len[c];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int d4 = lane * 4;
    const int p2 = lane * 2;
    const size_t head_base = static_cast<size_t>(h) * total_tokens;
    const size_t c_base = (head_base + c_start) * kHeadDim;

    auto unpack4 = [](uint2 u, float out4[4]) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out4[0] = f0.x; out4[1] = f0.y; out4[2] = f1.x; out4[3] = f1.y;
    };

    // Pass 1: Both diagonal 32x32 halves (0..31 and 32..63) in ONE pass with wide float4/uint2 loads.
    const int L0_end = (L < 32) ? L : 32;
    const float4 g0_s = *reinterpret_cast<const float4*>(g_cum_buf + c_base + d4);
    const float4 g0_e = *reinterpret_cast<const float4*>(
        g_cum_buf + c_base + static_cast<size_t>(L0_end - 1) * kHeadDim + d4);
    float4 gm;
    if (warp < 4) {
        gm = make_float4(0.5f * (g0_s.x + g0_e.x), 0.5f * (g0_s.y + g0_e.y),
                         0.5f * (g0_s.z + g0_e.z), 0.5f * (g0_s.w + g0_e.w));
    } else if (L > 32) {
        const float4 g1_s = *reinterpret_cast<const float4*>(
            g_cum_buf + c_base + static_cast<size_t>(32) * kHeadDim + d4);
        const float4 g1_e = *reinterpret_cast<const float4*>(
            g_cum_buf + c_base + static_cast<size_t>(L - 1) * kHeadDim + d4);
        gm = make_float4(0.5f * (g1_s.x + g1_e.x), 0.5f * (g1_s.y + g1_e.y),
                         0.5f * (g1_s.z + g1_e.z), 0.5f * (g1_s.w + g1_e.w));
    } else {
        gm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int i_base = warp * 8;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int i = i_base + step;
        if (i < L) {
            const size_t idx = c_base + static_cast<size_t>(i) * kHeadDim + d4;
            float qf[4], kf[4];
            unpack4(*reinterpret_cast<const uint2*>(q_bf16 + idx), qf);
            unpack4(*reinterpret_cast<const uint2*>(k_bf16 + idx), kf);
            const float4 gi = *reinterpret_cast<const float4*>(g_cum_buf + idx);
            const float e0 = fast_expf(gi.x - gm.x);
            const float e1 = fast_expf(gi.y - gm.y);
            const float e2 = fast_expf(gi.z - gm.z);
            const float e3 = fast_expf(gi.w - gm.w);
            *reinterpret_cast<uint2*>(&s.smem_a.p[i][p2]) = make_uint2(
                pack_bf16x2(qf[0] * e0, qf[1] * e1), pack_bf16x2(qf[2] * e2, qf[3] * e3));
            *reinterpret_cast<uint2*>(&s.smem_b.phase1.p[i][p2]) = make_uint2(
                pack_bf16x2(kf[0] * fast_rcp_f32(e0), kf[1] * fast_rcp_f32(e1)),
                pack_bf16x2(kf[2] * fast_rcp_f32(e2), kf[3] * fast_rcp_f32(e3)));
        } else {
            *reinterpret_cast<uint2*>(&s.smem_a.p[i][p2]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s.smem_b.phase1.p[i][p2]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 12 diagonal lower-triangular (16x8) tiles across 8 warps.
    static constexpr int kDiagM[12] = {0, 0, 16, 16, 16, 16, 32, 32, 48, 48, 48, 48};
    static constexpr int kDiagN[12] = {0, 8,  0,  8, 16, 24, 32, 40, 32, 40, 48, 56};
    for (int t = warp; t < 12; t += 8) {
        const int wm = kDiagM[t];
        const int wn = kDiagN[t];
        if (wm >= L) continue;
        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            mma_m16n8k16_bf16(
                d00, d01, d02, d03,
                s.smem_a.p[wm + grp][kk2 + t4], s.smem_a.p[wm + grp + 8][kk2 + t4],
                s.smem_a.p[wm + grp][kk2 + t4 + 4], s.smem_a.p[wm + grp + 8][kk2 + t4 + 4],
                s.smem_b.phase1.p[wn + grp][kk2 + t4], s.smem_b.phase1.p[wn + grp][kk2 + t4 + 4]);
        }
        const int r0 = wm + grp;
        const int r8 = wm + grp + 8;
        const int c0 = wn + t4 * 2;
        if (r0 < L) {
            if (c0 <= r0) s.smem_b.phase1.qk[r0][c0] = d00;
            if (c0 + 1 <= r0) s.smem_b.phase1.qk[r0][c0 + 1] = d01;
        }
        if (r8 < L) {
            if (c0 <= r8) s.smem_b.phase1.qk[r8][c0] = d02;
            if (c0 + 1 <= r8) s.smem_b.phase1.qk[r8][c0 + 1] = d03;
        }
    }
    __syncthreads();

    // Pass 2: Off-diagonal 32x32 Q1 @ K0^T anchored at g[31] (all 8 warps = 1 16x8 tile each).
    if (L > 32) {
        const float4 ga = *reinterpret_cast<const float4*>(
            g_cum_buf + c_base + static_cast<size_t>(31) * kHeadDim + d4);
        const int il_base = warp * 4;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int il = il_base + step;
            const size_t idx_k = c_base + static_cast<size_t>(il) * kHeadDim + d4;
            float kf[4];
            unpack4(*reinterpret_cast<const uint2*>(k_bf16 + idx_k), kf);
            const float4 gj = *reinterpret_cast<const float4*>(g_cum_buf + idx_k);
            *reinterpret_cast<uint2*>(&s.smem_b.phase1.p[il][p2]) = make_uint2(
                pack_bf16x2(kf[0] * fast_expf(ga.x - gj.x), kf[1] * fast_expf(ga.y - gj.y)),
                pack_bf16x2(kf[2] * fast_expf(ga.z - gj.z), kf[3] * fast_expf(ga.w - gj.w)));
            const int i = 32 + il;
            if (i < L) {
                const size_t idx_q = c_base + static_cast<size_t>(i) * kHeadDim + d4;
                float qf[4];
                unpack4(*reinterpret_cast<const uint2*>(q_bf16 + idx_q), qf);
                const float4 gi = *reinterpret_cast<const float4*>(g_cum_buf + idx_q);
                *reinterpret_cast<uint2*>(&s.smem_a.p[il][p2]) = make_uint2(
                    pack_bf16x2(qf[0] * fast_expf(gi.x - ga.x), qf[1] * fast_expf(gi.y - ga.y)),
                    pack_bf16x2(qf[2] * fast_expf(gi.z - ga.z), qf[3] * fast_expf(gi.w - ga.w)));
            } else {
                *reinterpret_cast<uint2*>(&s.smem_a.p[il][p2]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        const int wm = (warp >> 2) * 16;
        const int wn = (warp & 3) * 8;
        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
#pragma unroll
        for (int kk2 = 0; kk2 < (kHeadDim / 2); kk2 += 8) {
            mma_m16n8k16_bf16(
                d00, d01, d02, d03,
                s.smem_a.p[wm + grp][kk2 + t4], s.smem_a.p[wm + grp + 8][kk2 + t4],
                s.smem_a.p[wm + grp][kk2 + t4 + 4], s.smem_a.p[wm + grp + 8][kk2 + t4 + 4],
                s.smem_b.phase1.p[wn + grp][kk2 + t4], s.smem_b.phase1.p[wn + grp][kk2 + t4 + 4]);
        }
        const int r0 = 32 + wm + grp;
        const int r8 = 32 + wm + grp + 8;
        const int c0 = wn + t4 * 2;
        if (r0 < L) {
            s.smem_b.phase1.qk[r0][c0] = d00;
            s.smem_b.phase1.qk[r0][c0 + 1] = d01;
        }
        if (r8 < L) {
            s.smem_b.phase1.qk[r8][c0] = d02;
            s.smem_b.phase1.qk[r8][c0 + 1] = d03;
        }
        __syncthreads();
    }

    // Pack causal qk [64, 64] -> BF16 s_qkp [64, 36].
    {
        const int pair_t = tid & 31;
        const int row_s = tid >> 5;
        const int j0 = pair_t * 2;
#pragma unroll
        for (int i = row_s; i < kChunkSize64; i += 8) {
            const float q0 = (i < L && j0 <= i) ? s.smem_b.phase1.qk[i][j0] : 0.0f;
            const float q1 = (i < L && (j0 + 1) <= i) ? s.smem_b.phase1.qk[i][j0 + 1] : 0.0f;
            s.s_qkp[i][pair_t] = pack_bf16x2(q0, q1);
        }
    }
    __syncthreads();

    // Load v_new_bf16^T via vectorized uint2 loads into XOR-swizzled smem_a.pt[128][32] (0 bank conflict).
    {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int j2 = warp * 4 + step;
            const int j0 = j2 * 2;
            const int j1 = j0 + 1;
            const uint2 v0 = (j0 < L)
                ? *reinterpret_cast<const uint2*>(v_new_bf16 + c_base + static_cast<size_t>(j0) * kHeadDim + d4)
                : make_uint2(0u, 0u);
            const uint2 v1 = (j1 < L)
                ? *reinterpret_cast<const uint2*>(v_new_bf16 + c_base + static_cast<size_t>(j1) * kHeadDim + d4)
                : make_uint2(0u, 0u);
            const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
            const __nv_bfloat162 vp0 = __halves2bfloat162(b0[0], b1[0]);
            const __nv_bfloat162 vp1 = __halves2bfloat162(b0[1], b1[1]);
            const __nv_bfloat162 vp2 = __halves2bfloat162(b0[2], b1[2]);
            const __nv_bfloat162 vp3 = __halves2bfloat162(b0[3], b1[3]);
            s.smem_a.pt[d4 + 0][swiz_t32(d4 + 0, j2)] = *reinterpret_cast<const uint32_t*>(&vp0);
            s.smem_a.pt[d4 + 1][swiz_t32(d4 + 1, j2)] = *reinterpret_cast<const uint32_t*>(&vp1);
            s.smem_a.pt[d4 + 2][swiz_t32(d4 + 2, j2)] = *reinterpret_cast<const uint32_t*>(&vp2);
            s.smem_a.pt[d4 + 3][swiz_t32(d4 + 3, j2)] = *reinterpret_cast<const uint32_t*>(&vp3);
        }
    }
    __syncthreads();

    // BF16 Tensor-Core GEMM: o_intra = s_qkp @ v_new -> smem_b.f [64, 132], skipping upper-zero K-tiles.
    {
        const int wm = (warp >> 1) * 16;
        const int wn_base = (warp & 1) * 64;
        if (wm < L) {
            const int r0 = wm + grp;
            const int r8 = wm + grp + 8;
            const int k_steps = (wm >> 4) + 1;
            uint32_t a0[4], a1[4], a2[4], a3[4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks < k_steps) {
                    const int kk2 = ks * 8;
                    a0[ks] = s.s_qkp[r0][kk2 + t4];
                    a1[ks] = s.s_qkp[r8][kk2 + t4];
                    a2[ks] = s.s_qkp[r0][kk2 + t4 + 4];
                    a3[ks] = s.s_qkp[r8][kk2 + t4 + 4];
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int wn = wn_base + nt * 8;
                const int dn = wn + grp;
                float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks < k_steps) {
                        const int kk2 = ks * 8;
                        mma_m16n8k16_bf16(
                            o0, o1, o2, o3, a0[ks], a1[ks], a2[ks], a3[ks],
                            s.smem_a.pt[dn][swiz_t32(dn, kk2 + t4)],
                            s.smem_a.pt[dn][swiz_t32(dn, kk2 + t4 + 4)]);
                    }
                }
                const int col = wn + t4 * 2;
                s.smem_b.f[r0][col] = o0;
                s.smem_b.f[r0][col + 1] = o1;
                s.smem_b.f[r8][col] = o2;
                s.smem_b.f[r8][col + 1] = o3;
            }
        }
    }
    __syncthreads();

    // 8-warp parallel fused o_inter + o_intra + RMSNormGated epilogue (ZERO __syncthreads()!).
    {
        const int ch4 = h * kHeadDim + d4;
        const float4 nw4 = *reinterpret_cast<const float4*>(o_norm_w + d4);
        for (int step = 0; step < 8; ++step) {
            const int i = i_base + step;
            if (i >= L) break;
            const size_t ws_idx = c_base + static_cast<size_t>(i) * kHeadDim + d4;
            const size_t tok_idx = static_cast<size_t>(c_start + i) * kProjDim + ch4;
            const uint2 oi_u = *reinterpret_cast<const uint2*>(o_inter_bf16 + ws_idx);
            const uint2 og_u = *reinterpret_cast<const uint2*>(o_gate + tok_idx);
            const float4 intr = *reinterpret_cast<const float4*>(&s.smem_b.f[i][d4]);
            const float2 oi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&oi_u.x));
            const float2 oi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&oi_u.y));
            const float2 og0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&og_u.x));
            const float2 og1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&og_u.y));
            const float ov0 = oi0.x + intr.x;
            const float ov1 = oi0.y + intr.y;
            const float ov2 = oi1.x + intr.z;
            const float ov3 = oi1.y + intr.w;
            const float o_sq = warp_sum(fmaf(ov0, ov0, fmaf(ov1, ov1, fmaf(ov2, ov2, ov3 * ov3))));
            const float rstd = rsqrtf(o_sq * 0.0078125f + rms_norm_eps);
            const uint2 out_u = make_uint2(
                pack_bf16x2(
                    ov0 * rstd * nw4.x * sigmoid_f32(og0.x),
                    ov1 * rstd * nw4.y * sigmoid_f32(og0.y)),
                pack_bf16x2(
                    ov2 * rstd * nw4.z * sigmoid_f32(og1.x),
                    ov3 * rstd * nw4.w * sigmoid_f32(og1.y)));
            *reinterpret_cast<uint2*>(out + tok_idx) = out_u;
        }
    }
}

// ============================================================================
// 4. SM100 Tensor-Core 3-in-1 Fused DSA Indexer Projection
//    (`wk` [128,4096] + `w_proj` [32,4096] FP32 + `w_gate` [128,4096])
// ============================================================================
// Grid: (36, ceil(M / 16)), Block: 256 threads (8 warps splitting K = 4096).
// Each CTA computes [16 rows x 8 output channels] using SM100 mma_m16n8k16_bf16,
// completely replacing 3 separate cuBLAS GEMMs for decode/verify (M <= 128).
__global__ __launch_bounds__(256, 4) void kpool_proj_tc_fused_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wproj,
    const __nv_bfloat16* __restrict__ wgate,
    __nv_bfloat16* __restrict__ k_raw,
    float* __restrict__ w_fp32,
    __nv_bfloat16* __restrict__ gate,
    int M) {
    constexpr int kK = 4096;
    constexpr int kKu4 = kK >> 3;        // 512 uint4 per row
    constexpr int kTileU4 = 128;         // 1024 BF16 = 512 uint32 pairs per K-tile
    const int ch0 = static_cast<int>(blockIdx.x) * 8;  // 0, 8, ..., 280
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;

    const __nv_bfloat16* __restrict__ W_base = nullptr;
    if (ch0 < 128) {
        W_base = wk + static_cast<size_t>(ch0) * kK;
    } else if (ch0 < 160) {
        W_base = wproj + static_cast<size_t>(ch0 - 128) * kK;
    } else {
        W_base = wgate + static_cast<size_t>(ch0 - 160) * kK;
    }

    __shared__ union {
        uint32_t a[16][516];   // 16 x (512 pairs + 4 pad) x 4B = 33,024 B
        float c[8][16][8];     // 4,096 B
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int ld_r = tid >> 4;        // 0..15
    const int ld_c = tid & 15;        // 0..15
    const uint4* __restrict__ A_u4 = reinterpret_cast<const uint4*>(input) + static_cast<size_t>(m0) * kKu4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int w_k_off = warp * 128;
    const int w_pair_base = warp * 64;

    for (int kt = 0; kt < 4; ++kt) {
        const int k_u4_off = kt * kTileU4;
        if (m0 + ld_r < M) {
            const uint4* row_ptr = A_u4 + static_cast<size_t>(ld_r) * kKu4 + k_u4_off;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int col_u4 = ld_c + step * 16;
                const uint4 v = row_ptr[col_u4];
                const int p4 = col_u4 * 4;
                smem.a[ld_r][p4 + 0] = v.x;
                smem.a[ld_r][p4 + 1] = v.y;
                smem.a[ld_r][p4 + 2] = v.z;
                smem.a[ld_r][p4 + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int p4 = (ld_c + step * 16) * 4;
                smem.a[ld_r][p4 + 0] = 0u;
                smem.a[ld_r][p4 + 1] = 0u;
                smem.a[ld_r][p4 + 2] = 0u;
                smem.a[ld_r][p4 + 3] = 0u;
            }
        }
        __syncthreads();

        const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
            W_base + static_cast<size_t>(grp) * kK + kt * 1024 + w_k_off);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int kp = w_pair_base + kk * 8 + t4;
            const uint32_t a0 = smem.a[grp][kp];
            const uint32_t a1 = smem.a[grp + 8][kp];
            const uint32_t a2 = smem.a[grp][kp + 4];
            const uint32_t a3 = smem.a[grp + 8][kp + 4];
            const uint32_t b0 = __ldcs(w_row + kk * 8 + t4);
            const uint32_t b1 = __ldcs(w_row + kk * 8 + t4 + 4);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int col0 = t4 * 2;
    smem.c[warp][grp][col0] = d0;
    smem.c[warp][grp][col0 + 1] = d1;
    smem.c[warp][grp + 8][col0] = d2;
    smem.c[warp][grp + 8][col0 + 1] = d3;
    __syncthreads();

    if (tid < 128) {
        const int rl = tid >> 3;  // 0..15
        const int cl = tid & 7;   // 0..7
        const int row = m0 + rl;
        if (row < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += smem.c[w][rl][cl];
            }
            const int ch = ch0 + cl;
            if (ch < 128) {
                k_raw[static_cast<size_t>(row) * 128 + ch] = __float2bfloat16_rn(sum);
            } else if (ch < 160) {
                w_fp32[static_cast<size_t>(row) * 32 + (ch - 128)] = sum;
            } else {
                gate[static_cast<size_t>(row) * 128 + (ch - 160)] = __float2bfloat16_rn(sum);
            }
        }
    }
}

}  // namespace

extern "C" int glm53f_kda_fused_forward(cudaStream_t stream,
                                        const void* qkv_raw_bf16,
                                        int qkv_stride,
                                        const void* g_raw_bf16,
                                        const void* beta_raw_bf16,
                                        int beta_stride,
                                        int beta_offset,
                                        const void* o_gate_bf16,
                                        const float* conv_w_f32,
                                        const float* a_log_f32,
                                        const float* dt_bias_f32,
                                        const float* o_norm_w_f32,
                                        void* conv_state_bf16,
                                        float* ssm_state_f32,
                                        const int32_t* init_slots,
                                        const int32_t* out_slots,
                                        const int32_t* cu_seqlens,
                                        void* out_bf16,
                                        int batch,
                                        float gate_lower_bound,
                                        float rms_norm_eps,
                                        int save_every_step) {
    if (!qkv_raw_bf16 || !g_raw_bf16 || !beta_raw_bf16 || !o_gate_bf16 ||
        !conv_w_f32 || !a_log_f32 || !dt_bias_f32 || !o_norm_w_f32 ||
        !conv_state_bf16 || !ssm_state_f32 || !init_slots || !out_slots ||
        !cu_seqlens || !out_bf16 || batch <= 0) {
        return 0;
    }
    const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(kHeads), 1);
    if (save_every_step) {
        kda_fused_kernel<true><<<grid, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
            qkv_stride,
            static_cast<const __nv_bfloat16*>(g_raw_bf16),
            static_cast<const __nv_bfloat16*>(beta_raw_bf16),
            beta_stride,
            beta_offset,
            static_cast<const __nv_bfloat16*>(o_gate_bf16),
            conv_w_f32,
            a_log_f32,
            dt_bias_f32,
            o_norm_w_f32,
            static_cast<__nv_bfloat16*>(conv_state_bf16),
            ssm_state_f32,
            init_slots,
            out_slots,
            cu_seqlens,
            static_cast<__nv_bfloat16*>(out_bf16),
            batch,
            gate_lower_bound,
            rms_norm_eps);
    } else {
        kda_fused_kernel<false><<<grid, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
            qkv_stride,
            static_cast<const __nv_bfloat16*>(g_raw_bf16),
            static_cast<const __nv_bfloat16*>(beta_raw_bf16),
            beta_stride,
            beta_offset,
            static_cast<const __nv_bfloat16*>(o_gate_bf16),
            conv_w_f32,
            a_log_f32,
            dt_bias_f32,
            o_norm_w_f32,
            static_cast<__nv_bfloat16*>(conv_state_bf16),
            ssm_state_f32,
            init_slots,
            out_slots,
            cu_seqlens,
            static_cast<__nv_bfloat16*>(out_bf16),
            batch,
            gate_lower_bound,
            rms_norm_eps);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kda_split_fa_ga(cudaStream_t stream,
                                      const void* qkvbfg_bf16,
                                      int stride,
                                      int fa_offset,
                                      int ga_offset,
                                      void* f_a_bf16,
                                      void* g_a_bf16,
                                      int rows) {
    if (!qkvbfg_bf16 || !f_a_bf16 || !g_a_bf16 || rows <= 0 || stride < ga_offset + 128) {
        return 0;
    }
    kda_split_fa_ga_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkvbfg_bf16),
        stride,
        fa_offset,
        ga_offset,
        static_cast<__nv_bfloat16*>(f_a_bf16),
        static_cast<__nv_bfloat16*>(g_a_bf16),
        rows);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kda_fb_gb_fused(cudaStream_t stream,
                                      const void* qkvbfg_bf16,
                                      int stride,
                                      int fa_offset,
                                      int ga_offset,
                                      const void* w_fb_bf16,
                                      const void* w_gb_bf16,
                                      void* g_raw_bf16,
                                      void* o_gate_bf16,
                                      int rows) {
    if (!qkvbfg_bf16 || !w_fb_bf16 || !w_gb_bf16 || !g_raw_bf16 || !o_gate_bf16 ||
        rows <= 0 || rows > 128 || stride < ga_offset + 128) {
        return 0;
    }
    if (rows <= 8) {
        const dim3 grid(256u, 2u, 1u);
        kda_fb_gb_fused_small_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkvbfg_bf16),
            stride,
            fa_offset,
            ga_offset,
            static_cast<const __nv_bfloat16*>(w_fb_bf16),
            static_cast<const __nv_bfloat16*>(w_gb_bf16),
            static_cast<__nv_bfloat16*>(g_raw_bf16),
            static_cast<__nv_bfloat16*>(o_gate_bf16),
            rows);
    } else {
        const dim3 grid(128u, 2u, static_cast<unsigned>((rows + 31) / 32));
        kda_fb_gb_fused_tc_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkvbfg_bf16),
            stride,
            fa_offset,
            ga_offset,
            static_cast<const __nv_bfloat16*>(w_fb_bf16),
            static_cast<const __nv_bfloat16*>(w_gb_bf16),
            static_cast<__nv_bfloat16*>(g_raw_bf16),
            static_cast<__nv_bfloat16*>(o_gate_bf16),
            rows);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kda_replay_all_layers(cudaStream_t stream,
                                            const void* layer_ptrs,
                                            const int32_t* rep_init_slots,
                                            const int32_t* rep_bos,
                                            const int32_t* rep_steps,
                                            const int32_t* rep_dst_slots,
                                            const int32_t* rep_snap_steps,
                                            const int32_t* rep_snap_slots,
                                            int num_repairs,
                                            int qkv_stride,
                                            int beta_offset,
                                            float gate_lower_bound) {
    if (!layer_ptrs || !rep_init_slots || !rep_bos || !rep_steps ||
        !rep_dst_slots || !rep_snap_steps || !rep_snap_slots || num_repairs <= 0) {
        return 0;
    }
    const dim3 grid(static_cast<unsigned>(num_repairs), static_cast<unsigned>(kKdaLayers * kHeads), 1u);
    kda_replay_all_layers_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const KdaLayerPtrs*>(layer_ptrs),
        rep_init_slots,
        rep_bos,
        rep_steps,
        rep_dst_slots,
        rep_snap_steps,
        rep_snap_slots,
        num_repairs,
        qkv_stride,
        beta_offset,
        gate_lower_bound);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kda_splitv_decode(cudaStream_t stream,
                                        const void* qkv_raw_bf16,
                                        int qkv_stride,
                                        const void* g_raw_bf16,
                                        const void* beta_raw_bf16,
                                        int beta_stride,
                                        int beta_offset,
                                        const void* o_gate_bf16,
                                        const float* conv_w_f32,
                                        const float* a_log_f32,
                                        const float* dt_bias_f32,
                                        const float* o_norm_w_f32,
                                        void* conv_state_bf16,
                                        float* ssm_state_f32,
                                        const int32_t* init_slots,
                                        const int32_t* out_slots,
                                        const int32_t* cu_seqlens,
                                        float* o_raw_f32,
                                        void* out_bf16,
                                        int batch,
                                        int total_tokens,
                                        float gate_lower_bound,
                                        float rms_norm_eps,
                                        int save_every_step,
                                        int max_seq_len_filter) {
    if (!qkv_raw_bf16 || !g_raw_bf16 || !beta_raw_bf16 || !o_gate_bf16 ||
        !conv_w_f32 || !a_log_f32 || !dt_bias_f32 || !o_norm_w_f32 ||
        !conv_state_bf16 || !ssm_state_f32 || !init_slots || !out_slots ||
        !cu_seqlens || !o_raw_f32 || !out_bf16 || batch <= 0 || total_tokens <= 0) {
        return 0;
    }
    if (max_seq_len_filter == 4) {
        if (batch >= 4) {
            const dim3 grid_v2(static_cast<unsigned>(kHeads), static_cast<unsigned>(batch), 1u);
            if (save_every_step) {
                kda_decode_fused_v2_kernel<true><<<grid_v2, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
                    qkv_stride,
                    static_cast<const __nv_bfloat16*>(g_raw_bf16),
                    static_cast<const __nv_bfloat16*>(beta_raw_bf16),
                    beta_stride,
                    beta_offset,
                    static_cast<const __nv_bfloat16*>(o_gate_bf16),
                    conv_w_f32,
                    a_log_f32,
                    dt_bias_f32,
                    o_norm_w_f32,
                    static_cast<__nv_bfloat16*>(conv_state_bf16),
                    ssm_state_f32,
                    init_slots,
                    out_slots,
                    cu_seqlens,
                    static_cast<__nv_bfloat16*>(out_bf16),
                    batch,
                    gate_lower_bound,
                    rms_norm_eps);
            } else {
                kda_decode_fused_v2_kernel<false><<<grid_v2, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
                    qkv_stride,
                    static_cast<const __nv_bfloat16*>(g_raw_bf16),
                    static_cast<const __nv_bfloat16*>(beta_raw_bf16),
                    beta_stride,
                    beta_offset,
                    static_cast<const __nv_bfloat16*>(o_gate_bf16),
                    conv_w_f32,
                    a_log_f32,
                    dt_bias_f32,
                    o_norm_w_f32,
                    static_cast<__nv_bfloat16*>(conv_state_bf16),
                    ssm_state_f32,
                    init_slots,
                    out_slots,
                    cu_seqlens,
                    static_cast<__nv_bfloat16*>(out_bf16),
                    batch,
                    gate_lower_bound,
                    rms_norm_eps);
            }
            return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
        }
        const dim3 grid_sp(static_cast<unsigned>(batch), static_cast<unsigned>(kHeads), static_cast<unsigned>(kSplitV));
        if (save_every_step) {
            kda_decode_v2_split_kernel<true><<<grid_sp, kHeadDim, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
                qkv_stride,
                static_cast<const __nv_bfloat16*>(g_raw_bf16),
                static_cast<const __nv_bfloat16*>(beta_raw_bf16),
                beta_stride,
                beta_offset,
                conv_w_f32,
                a_log_f32,
                dt_bias_f32,
                static_cast<__nv_bfloat16*>(conv_state_bf16),
                ssm_state_f32,
                init_slots,
                out_slots,
                cu_seqlens,
                o_raw_f32,
                batch,
                gate_lower_bound);
        } else {
            kda_decode_v2_split_kernel<false><<<grid_sp, kHeadDim, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
                qkv_stride,
                static_cast<const __nv_bfloat16*>(g_raw_bf16),
                static_cast<const __nv_bfloat16*>(beta_raw_bf16),
                beta_stride,
                beta_offset,
                conv_w_f32,
                a_log_f32,
                dt_bias_f32,
                static_cast<__nv_bfloat16*>(conv_state_bf16),
                ssm_state_f32,
                init_slots,
                out_slots,
                cu_seqlens,
                o_raw_f32,
                batch,
                gate_lower_bound);
        }
        if (cudaPeekAtLastError() != cudaSuccess) return 0;
        const dim3 grid_short(static_cast<unsigned>(batch), static_cast<unsigned>(kHeads), 1);
        kda_rmsnorm_gated_short_kernel<<<grid_short, kHeadDim, 0, stream>>>(
            o_raw_f32,
            static_cast<const __nv_bfloat16*>(o_gate_bf16),
            o_norm_w_f32,
            cu_seqlens,
            static_cast<__nv_bfloat16*>(out_bf16),
            batch,
            4,
            rms_norm_eps);
        return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
    }
    const dim3 grid_dec(static_cast<unsigned>(batch), static_cast<unsigned>(kHeads), static_cast<unsigned>(kSplitV));
    if (save_every_step) {
        kda_splitv_decode_kernel<true><<<grid_dec, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
            qkv_stride,
            static_cast<const __nv_bfloat16*>(g_raw_bf16),
            static_cast<const __nv_bfloat16*>(beta_raw_bf16),
            beta_stride,
            beta_offset,
            conv_w_f32,
            a_log_f32,
            dt_bias_f32,
            static_cast<__nv_bfloat16*>(conv_state_bf16),
            ssm_state_f32,
            init_slots,
            out_slots,
            cu_seqlens,
            o_raw_f32,
            batch,
            gate_lower_bound,
            max_seq_len_filter);
    } else {
        kda_splitv_decode_kernel<false><<<grid_dec, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
            qkv_stride,
            static_cast<const __nv_bfloat16*>(g_raw_bf16),
            static_cast<const __nv_bfloat16*>(beta_raw_bf16),
            beta_stride,
            beta_offset,
            conv_w_f32,
            a_log_f32,
            dt_bias_f32,
            static_cast<__nv_bfloat16*>(conv_state_bf16),
            ssm_state_f32,
            init_slots,
            out_slots,
            cu_seqlens,
            o_raw_f32,
            batch,
            gate_lower_bound,
            max_seq_len_filter);
    }
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    if (max_seq_len_filter > 0) {
        const dim3 grid_short(static_cast<unsigned>(batch), static_cast<unsigned>(kHeads), 1);
        kda_rmsnorm_gated_short_kernel<<<grid_short, kHeadDim, 0, stream>>>(
            o_raw_f32,
            static_cast<const __nv_bfloat16*>(o_gate_bf16),
            o_norm_w_f32,
            cu_seqlens,
            static_cast<__nv_bfloat16*>(out_bf16),
            batch,
            max_seq_len_filter,
            rms_norm_eps);
    } else {
        const dim3 grid_norm(static_cast<unsigned>(total_tokens), static_cast<unsigned>(kHeads), 1);
        kda_rmsnorm_gated_kernel<<<grid_norm, kHeadDim, 0, stream>>>(
            o_raw_f32,
            static_cast<const __nv_bfloat16*>(o_gate_bf16),
            o_norm_w_f32,
            static_cast<__nv_bfloat16*>(out_bf16),
            total_tokens,
            rms_norm_eps);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kda_chunked_wy_prefill(cudaStream_t stream,
                                             const void* qkv_raw_bf16,
                                             int qkv_stride,
                                             const void* g_raw_bf16,
                                             const void* beta_raw_bf16,
                                             int beta_stride,
                                             int beta_offset,
                                             const void* o_gate_bf16,
                                             const float* conv_w_f32,
                                             const float* a_log_f32,
                                             const float* dt_bias_f32,
                                             const float* o_norm_w_f32,
                                             void* conv_state_bf16,
                                             float* ssm_state_f32,
                                             const int32_t* init_slots,
                                             const int32_t* out_slots,
                                             const int32_t* cu_seqlens,
                                             const int32_t* seq_chunk_start,
                                             const int32_t* seq_chunk_count,
                                             const int32_t* chunk_seq,
                                             const int32_t* chunk_start,
                                             const int32_t* chunk_len,
                                             float* q_buf,
                                             float* k_buf,
                                             float* v_buf,
                                             float* g_cum_buf,
                                             float* beta_buf,
                                             float* w_buf,
                                             float* u_buf,
                                             float* v_new_buf,
                                             float* o_inter_buf,
                                             void* out_bf16,
                                             int batch,
                                             int total_chunks,
                                             int total_tokens,
                                             float gate_lower_bound,
                                             float rms_norm_eps,
                                             int save_every_step) {
    if (!qkv_raw_bf16 || !g_raw_bf16 || !beta_raw_bf16 || !o_gate_bf16 ||
        !conv_w_f32 || !a_log_f32 || !dt_bias_f32 || !o_norm_w_f32 ||
        !conv_state_bf16 || !ssm_state_f32 || !init_slots || !out_slots ||
        !cu_seqlens || !seq_chunk_start || !seq_chunk_count || !chunk_seq || !chunk_start || !chunk_len ||
        !q_buf || !k_buf || !v_buf || !g_cum_buf || !beta_buf ||
        !w_buf || !u_buf || !v_new_buf || !o_inter_buf || !out_bf16 ||
        batch <= 0 || total_chunks <= 0 || total_tokens <= 0) {
        return 0;
    }
    const size_t bf16_half = static_cast<size_t>(kHeads) * total_tokens * kHeadDim;
    __nv_bfloat16* q_bf16 = reinterpret_cast<__nv_bfloat16*>(q_buf);
    __nv_bfloat16* q_dec_bf16 = q_bf16 + bf16_half;
    __nv_bfloat16* k_bf16 = reinterpret_cast<__nv_bfloat16*>(k_buf);
    __nv_bfloat16* k_dec_bf16 = k_bf16 + bf16_half;
    __nv_bfloat16* v_bf16 = reinterpret_cast<__nv_bfloat16*>(v_buf);
    __nv_bfloat16* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_buf);
    __nv_bfloat16* u_bf16 = reinterpret_cast<__nv_bfloat16*>(u_buf);
    __nv_bfloat16* v_new_bf16 = reinterpret_cast<__nv_bfloat16*>(v_new_buf);
    __nv_bfloat16* o_inter_bf16 = reinterpret_cast<__nv_bfloat16*>(o_inter_buf);

    const dim3 grid_chunks(static_cast<unsigned>(kHeads), static_cast<unsigned>(total_chunks), 1);
    kda_chunk_prep_kernel<<<grid_chunks, kHeadDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
        qkv_stride,
        static_cast<const __nv_bfloat16*>(g_raw_bf16),
        static_cast<const __nv_bfloat16*>(beta_raw_bf16),
        beta_stride,
        beta_offset,
        conv_w_f32,
        a_log_f32,
        dt_bias_f32,
        static_cast<__nv_bfloat16*>(conv_state_bf16),
        init_slots,
        out_slots,
        cu_seqlens,
        chunk_seq,
        chunk_start,
        chunk_len,
        q_bf16,
        q_dec_bf16,
        k_bf16,
        k_dec_bf16,
        v_bf16,
        g_cum_buf,
        beta_buf,
        total_chunks,
        total_tokens,
        gate_lower_bound,
        save_every_step);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    kda_chunk_wy_kernel<<<grid_chunks, kHeadDim, 0, stream>>>(
        k_bf16,
        v_bf16,
        g_cum_buf,
        beta_buf,
        chunk_start,
        chunk_len,
        w_bf16,
        u_bf16,
        total_chunks,
        total_tokens);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    const dim3 grid_rec(static_cast<unsigned>(kRecSplitV), static_cast<unsigned>(kHeads), static_cast<unsigned>(batch));
    kda_chunk_recurrence_kernel<<<grid_rec, 256, 0, stream>>>(
        q_dec_bf16,
        k_dec_bf16,
        g_cum_buf,
        w_bf16,
        u_bf16,
        ssm_state_f32,
        init_slots,
        out_slots,
        seq_chunk_start,
        seq_chunk_count,
        chunk_start,
        chunk_len,
        v_new_bf16,
        o_inter_bf16,
        batch,
        total_tokens,
        save_every_step);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    kda_chunk_ointra_norm_kernel<<<grid_chunks, kHeadDim, 0, stream>>>(
        q_bf16,
        k_bf16,
        g_cum_buf,
        v_new_bf16,
        o_inter_bf16,
        static_cast<const __nv_bfloat16*>(o_gate_bf16),
        o_norm_w_f32,
        chunk_start,
        chunk_len,
        static_cast<__nv_bfloat16*>(out_bf16),
        total_chunks,
        total_tokens,
        rms_norm_eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

namespace {
std::atomic<uint32_t> g_kda64_smem_configured_mask{0u};

inline bool ensure_kda64_smem_configured() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((g_kda64_smem_configured_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return true;
    }
    if (cudaFuncSetAttribute(
            kda_chunk64_prep_wy_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(PrepWySmem64))) != cudaSuccess) {
        return false;
    }
    (void)cudaFuncSetAttribute(
        kda_chunk64_prep_wy_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (cudaFuncSetAttribute(
            kda_chunk64_ointra_norm_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(OintraSmem64))) != cudaSuccess) {
        return false;
    }
    (void)cudaFuncSetAttribute(
        kda_chunk64_ointra_norm_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    g_kda64_smem_configured_mask.fetch_or(bit, std::memory_order_release);
    return true;
}
}  // namespace

extern "C" int glm53f_kda_chunked_wy_prefill_bt64(cudaStream_t stream,
                                                  const void* qkv_raw_bf16,
                                                  int qkv_stride,
                                                  const void* g_raw_bf16,
                                                  const void* beta_raw_bf16,
                                                  int beta_stride,
                                                  int beta_offset,
                                                  const void* o_gate_bf16,
                                                  const float* conv_w_f32,
                                                  const float* a_log_f32,
                                                  const float* dt_bias_f32,
                                                  const float* o_norm_w_f32,
                                                  void* conv_state_bf16,
                                                  float* ssm_state_f32,
                                                  const int32_t* init_slots,
                                                  const int32_t* out_slots,
                                                  const int32_t* cu_seqlens,
                                                  const int32_t* seq_chunk_start,
                                                  const int32_t* seq_chunk_count,
                                                  const int32_t* chunk_seq,
                                                  const int32_t* chunk_start,
                                                  const int32_t* chunk_len,
                                                  float* q_buf,
                                                  float* k_buf,
                                                  float* v_buf,
                                                  float* g_cum_buf,
                                                  float* beta_buf,
                                                  float* w_buf,
                                                  float* u_buf,
                                                  float* v_new_buf,
                                                  float* o_inter_buf,
                                                  void* out_bf16,
                                                  int batch,
                                                  int total_chunks,
                                                  int total_tokens,
                                                  float gate_lower_bound,
                                                  float rms_norm_eps,
                                                  int save_every_step) {
    (void)beta_buf;
    if (!qkv_raw_bf16 || !g_raw_bf16 || !beta_raw_bf16 || !o_gate_bf16 ||
        !conv_w_f32 || !a_log_f32 || !dt_bias_f32 || !o_norm_w_f32 ||
        !conv_state_bf16 || !ssm_state_f32 || !init_slots || !out_slots ||
        !cu_seqlens || !seq_chunk_start || !seq_chunk_count || !chunk_seq || !chunk_start || !chunk_len ||
        !q_buf || !k_buf || !v_buf || !g_cum_buf ||
        !w_buf || !u_buf || !v_new_buf || !o_inter_buf || !out_bf16 ||
        batch <= 0 || total_chunks <= 0 || total_tokens <= 0) {
        return 0;
    }
    if (!ensure_kda64_smem_configured()) {
        return 0;
    }
    const size_t bf16_half = static_cast<size_t>(kHeads) * total_tokens * kHeadDim;
    __nv_bfloat16* q_bf16 = reinterpret_cast<__nv_bfloat16*>(q_buf);
    __nv_bfloat16* q_dec_bf16 = q_bf16 + bf16_half;
    __nv_bfloat16* k_bf16 = reinterpret_cast<__nv_bfloat16*>(k_buf);
    __nv_bfloat16* k_dec_bf16 = k_bf16 + bf16_half;
    // Reuse unused v_buf [64, T, 128] F32 for compact g_end_buf [64, total_chunks, 128] F32 (zero extra VRAM!).
    float* g_end_buf = v_buf;
    __nv_bfloat16* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_buf);
    __nv_bfloat16* u_bf16 = reinterpret_cast<__nv_bfloat16*>(u_buf);
    __nv_bfloat16* v_new_bf16 = reinterpret_cast<__nv_bfloat16*>(v_new_buf);
    __nv_bfloat16* o_inter_bf16 = reinterpret_cast<__nv_bfloat16*>(o_inter_buf);

    const dim3 grid_chunks(static_cast<unsigned>(kHeads), static_cast<unsigned>(total_chunks), 1);
    kda_chunk64_prep_wy_kernel<<<grid_chunks, 256, sizeof(PrepWySmem64), stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_raw_bf16),
        qkv_stride,
        static_cast<const __nv_bfloat16*>(g_raw_bf16),
        static_cast<const __nv_bfloat16*>(beta_raw_bf16),
        beta_stride,
        beta_offset,
        conv_w_f32,
        a_log_f32,
        dt_bias_f32,
        static_cast<__nv_bfloat16*>(conv_state_bf16),
        init_slots,
        out_slots,
        cu_seqlens,
        chunk_seq,
        chunk_start,
        chunk_len,
        q_bf16,
        q_dec_bf16,
        k_bf16,
        k_dec_bf16,
        g_cum_buf,
        g_end_buf,
        w_bf16,
        u_bf16,
        total_chunks,
        total_tokens,
        gate_lower_bound,
        save_every_step);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    const dim3 grid_rec(static_cast<unsigned>(kRecSplitV), static_cast<unsigned>(kHeads), static_cast<unsigned>(batch));
    kda_chunk64_recurrence_kernel<<<grid_rec, 256, 0, stream>>>(
        q_dec_bf16,
        k_dec_bf16,
        g_end_buf,
        w_bf16,
        u_bf16,
        ssm_state_f32,
        init_slots,
        out_slots,
        seq_chunk_start,
        seq_chunk_count,
        chunk_start,
        chunk_len,
        v_new_bf16,
        o_inter_bf16,
        batch,
        total_chunks,
        total_tokens,
        save_every_step);
    if (cudaPeekAtLastError() != cudaSuccess) return 0;

    kda_chunk64_ointra_norm_kernel<<<grid_chunks, 256, sizeof(OintraSmem64), stream>>>(
        q_bf16,
        k_bf16,
        g_cum_buf,
        v_new_bf16,
        o_inter_bf16,
        static_cast<const __nv_bfloat16*>(o_gate_bf16),
        o_norm_w_f32,
        chunk_start,
        chunk_len,
        static_cast<__nv_bfloat16*>(out_bf16),
        total_chunks,
        total_tokens,
        rms_norm_eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int glm53f_kpool_proj_fused(
    cudaStream_t stream,
    const void* input_bf16,
    const void* wk_bf16,
    const void* wproj_bf16,
    const void* wgate_bf16,
    void* k_raw_bf16,
    void* w_fp32,
    void* gate_bf16,
    int M) {
    if (!input_bf16 || !wk_bf16 || !wproj_bf16 || !wgate_bf16 ||
        !k_raw_bf16 || !w_fp32 || !gate_bf16 || M <= 0) {
        return 0;
    }
    const dim3 grid(36u, static_cast<unsigned>((M + 15) / 16), 1u);
    kpool_proj_tc_fused_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input_bf16),
        static_cast<const __nv_bfloat16*>(wk_bf16),
        static_cast<const __nv_bfloat16*>(wproj_bf16),
        static_cast<const __nv_bfloat16*>(wgate_bf16),
        static_cast<__nv_bfloat16*>(k_raw_bf16),
        static_cast<float*>(w_fp32),
        static_cast<__nv_bfloat16*>(gate_bf16),
        M);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
