// SPDX-License-Identifier: Apache-2.0
// Hy4f Engram (layers 1, 11, 21, 31; NO short_conv) CUDA kernels:
//   1. hy4f_engram_lookup_norm: per-head RMSNorm over prefetched [T, 16, 96] BF16 -> [T, 1536] BF16
//   2. hy4f_engram_add_bias_5x3072: adds [5, 3072] BF16 biases onto fused KV GEMM output [T, 5, 3072]
//   3. hy4f_engram_gate_update: signed-sqrt gate across 4 iHC streams + in-place residual update
//      (skip_mask[t] != 0 leaves H[t, :, :] untouched).
//
// Compiled without --use_fast_math for exact FP32 RMSNorm, signed-sqrt, and sigmoid.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kHidden = 3072;
constexpr int kMult = 4;
constexpr int kEngramHeads = 16;
constexpr int kHeadDim = 96;
constexpr int kThreads = 256;
constexpr float kInvSqrtHidden = 0.018042195912175808f;  // 3072^-0.5
constexpr float kSignedSqrtFloor = 1e-6f;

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
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem_warps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < 8) ? smem_warps[lane] : 0.0f;
        out = warp_sum(out);
        if (lane == 0) smem_warps[0] = out;
    }
    __syncthreads();
    const float total = smem_warps[0];
    // Barrier before returning so no warp can re-enter block_sum_256 and overwrite
    // smem_warps[0] while another warp is still reading the previous reduction result.
    __syncthreads();
    return total;
}

// Grid: (16 heads, num_tokens), block: 96 threads (one per head element).
__global__ void engram_lookup_norm_kernel(
    const __nv_bfloat16* __restrict__ raw_embeds,      // [T, 16, 96]
    const __nv_bfloat16* __restrict__ head_norm_w,     // [16, 96]
    const uint8_t* __restrict__ skip_mask,             // [T], 1 => skip (zero out)
    __nv_bfloat16* __restrict__ out_concat,            // [T, 1536]
    int num_tokens,
    float eps_lookup) {
    const int tok = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 0..95
    if (tok >= num_tokens || h >= kEngramHeads || d >= kHeadDim) return;

    const size_t idx = (static_cast<size_t>(tok) * kEngramHeads + h) * kHeadDim + d;
    if (skip_mask && skip_mask[tok] != 0) {
        out_concat[idx] = f32_to_bf16(0.0f);
        return;
    }

    __shared__ float s_sq[128];
    const float x = bf16_to_f32(raw_embeds[idx]);
    s_sq[d] = x * x;
    if (d < 32) s_sq[96 + d] = 0.0f;
    __syncthreads();

    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) s_sq[d] += s_sq[d + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] / float(kHeadDim) + eps_lookup);
    const float w = bf16_to_f32(head_norm_w[static_cast<size_t>(h) * kHeadDim + d]);
    out_concat[idx] = f32_to_bf16(x * inv_rms * w);
}

// Metadata passed by value (in constant memory) for fused P2P hash + NVLink gather + RMSNorm.
struct EngramP2pArgs {
    const __nv_bfloat16* peer_ptrs[8];
    int64_t mult[3];
    int64_t primes[kEngramHeads];
};

__device__ __forceinline__ int64_t compress_tok_dev(const int32_t* __restrict__ lookup_table, int32_t raw) {
    if (raw < 0 || raw >= 120818) return 91804LL;
    return static_cast<int64_t>(lookup_table[raw]);
}

// Grid: (16 heads, num_tokens), block: 96 threads (one per head dim).
// Computes exact Engram XOR hash on GPU, loads 96 BF16 elements over NVLink 5 directly from
// peer GPU `h >> 1`, applies per-head FP32 RMSNorm, and writes `[T, 16 * 96]` BF16 + `skip_mask[T]`.
__global__ void engram_p2p_hash_gather_norm_kernel(
    const int32_t* __restrict__ tok_lb,            // [T, 3]: (cur, prev1, prev2), <0 = before start
    const int32_t* __restrict__ lookup_table,      // [120818]
    EngramP2pArgs args,
    const __nv_bfloat16* __restrict__ head_norm_w, // [16, 96]
    __nv_bfloat16* __restrict__ out_concat,        // [T, 1536]
    uint8_t* __restrict__ skip_mask,               // [T]
    int num_tokens,
    float eps_lookup) {
    const int tok = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 0..95
    if (tok >= num_tokens || h >= kEngramHeads || d >= kHeadDim) return;

    const int32_t cur = tok_lb[static_cast<size_t>(tok) * 3 + 0];
    const bool skip = (cur < 0 || cur == 120002 || cur == 120120 || cur == 120124);
    if (h == 0 && d == 0 && skip_mask) {
        skip_mask[tok] = skip ? 1u : 0u;
    }
    const size_t out_idx = (static_cast<size_t>(tok) * kEngramHeads + h) * kHeadDim + d;
    if (skip) {
        out_concat[out_idx] = f32_to_bf16(0.0f);
        return;
    }

    const int32_t prev1 = tok_lb[static_cast<size_t>(tok) * 3 + 1];
    const int64_t c0 = compress_tok_dev(lookup_table, cur);
    const int64_t c1 = (prev1 >= 0) ? compress_tok_dev(lookup_table, prev1) : 91804LL;
    int64_t mix = (c0 * args.mult[0]) ^ (c1 * args.mult[1]);
    if (h >= 8) {
        const int32_t prev2 = tok_lb[static_cast<size_t>(tok) * 3 + 2];
        const int64_t c2 = (prev2 >= 0) ? compress_tok_dev(lookup_table, prev2) : 91804LL;
        mix ^= (c2 * args.mult[2]);
    }
    const int64_t prime = args.primes[h];
    int64_t r = mix % prime;
    if (r < 0) r += prime;
    // Peer `h >> 1` stores contiguous heads `2*peer` (local offset 0) and `2*peer + 1` (offset primes[2*peer]).
    const int64_t local_row = r + ((h & 1) ? args.primes[h - 1] : 0LL);
    const __nv_bfloat16* peer_base = args.peer_ptrs[h >> 1];
    const float x = bf16_to_f32(peer_base[static_cast<size_t>(local_row) * kHeadDim + d]);

    __shared__ float s_sq[128];
    s_sq[d] = x * x;
    if (d < 32) s_sq[96 + d] = 0.0f;
    __syncthreads();

    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) s_sq[d] += s_sq[d + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] / float(kHeadDim) + eps_lookup);
    const float w = bf16_to_f32(head_norm_w[static_cast<size_t>(h) * kHeadDim + d]);
    out_concat[out_idx] = f32_to_bf16(x * inv_rms * w);
}

// Add bias [5 * 3072] BF16 in-place to [T, 5 * 3072] BF16.
__global__ void engram_add_bias_kernel(
    __nv_bfloat16* __restrict__ kv_buf,
    const __nv_bfloat16* __restrict__ bias,
    int num_tokens) {
    const int total = 5 * kHidden;
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= num_tokens || col >= total) return;
    const size_t idx = static_cast<size_t>(tok) * total + col;
    kv_buf[idx] = f32_to_bf16(bf16_to_f32(kv_buf[idx]) + bf16_to_f32(bias[col]));
}

// One block (256 threads) per token.
// Updates `h_streams` [T, 4, 3072] in-place using fused `kv_buf` [T, 5, 3072] (keys 0..3, value 4).
__global__ void engram_gate_update_kernel(
    __nv_bfloat16* __restrict__ h_streams,           // [T, 4, 3072]
    const __nv_bfloat16* __restrict__ kv_buf,        // [T, 5, 3072]
    const __nv_bfloat16* __restrict__ norm_key_w,    // [4, 3072]
    const __nv_bfloat16* __restrict__ norm_query_w,  // [4, 3072]
    const __nv_bfloat16* __restrict__ pre_gamma,     // [3072]
    const __nv_bfloat16* __restrict__ per_hc_scales, // [4, 3072]
    const uint8_t* __restrict__ skip_mask,           // [T], 1 => skip token
    int num_tokens,
    float eps_qk,
    float eps_val) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    if (skip_mask && skip_mask[tok] != 0) return;

    const int tid = threadIdx.x;
    __shared__ float s_warps[8];

    const __nv_bfloat16* kv_tok = kv_buf + static_cast<size_t>(tok) * 5 * kHidden;
    const __nv_bfloat16* v_row = kv_tok + 4 * kHidden;

    // 1. RMSNorm(val) * unified_pre_gamma.
    float v_sq = 0.0f;
    for (int d = tid; d < kHidden; d += kThreads) {
        const float v = bf16_to_f32(v_row[d]);
        v_sq = fmaf(v, v, v_sq);
    }
    const float v_inv_rms = rsqrtf(block_sum_256(v_sq, s_warps) / float(kHidden) + eps_val);

    // 2. For each of the 4 iHC streams: compute signed-sqrt gate and update H[t, c, d] in place.
    __nv_bfloat16* h_tok = h_streams + static_cast<size_t>(tok) * kMult * kHidden;
    for (int c = 0; c < kMult; ++c) {
        __nv_bfloat16* h_c = h_tok + static_cast<size_t>(c) * kHidden;
        const __nv_bfloat16* k_c = kv_tok + static_cast<size_t>(c) * kHidden;
        const __nv_bfloat16* nk_c = norm_key_w + static_cast<size_t>(c) * kHidden;
        const __nv_bfloat16* nq_c = norm_query_w + static_cast<size_t>(c) * kHidden;
        const __nv_bfloat16* sc_c = per_hc_scales + static_cast<size_t>(c) * kHidden;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int d = tid; d < kHidden; d += kThreads) {
            const float q = bf16_to_f32(h_c[d]);
            const float k = bf16_to_f32(k_c[d]);
            q_sq = fmaf(q, q, q_sq);
            k_sq = fmaf(k, k, k_sq);
        }
        const float q_inv_rms = rsqrtf(block_sum_256(q_sq, s_warps) / float(kHidden) + eps_qk);
        const float k_inv_rms = rsqrtf(block_sum_256(k_sq, s_warps) / float(kHidden) + eps_qk);

        float dot_acc = 0.0f;
        for (int d = tid; d < kHidden; d += kThreads) {
            const float qn = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_c[d]) * q_inv_rms * bf16_to_f32(nq_c[d])));
            const float kn = bf16_to_f32(f32_to_bf16(bf16_to_f32(k_c[d]) * k_inv_rms * bf16_to_f32(nk_c[d])));
            const float prod = bf16_to_f32(f32_to_bf16(qn * kn));
            dot_acc += prod;
        }
        const float dot = block_sum_256(dot_acc, s_warps) * kInvSqrtHidden;
        const float s_dot = copysignf(sqrtf(fmaxf(fabsf(dot), kSignedSqrtFloor)), dot);
        const float gate = sigmoid_f32(s_dot);

        for (int d = tid; d < kHidden; d += kThreads) {
            const float sig = bf16_to_f32(v_row[d]) * v_inv_rms * bf16_to_f32(pre_gamma[d]);
            const float delta = bf16_to_f32(f32_to_bf16((gate + bf16_to_f32(sc_c[d])) * sig));
            h_c[d] = f32_to_bf16(bf16_to_f32(h_c[d]) + delta);
        }
    }
}

}  // namespace

extern "C" int hy4f_engram_lookup_norm(
    const void* raw_embeds,
    const void* head_norm_w,
    const uint8_t* skip_mask,
    void* out_concat,
    int num_tokens,
    float eps_lookup,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    dim3 grid(kEngramHeads, static_cast<unsigned>(num_tokens));
    engram_lookup_norm_kernel<<<grid, kHeadDim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw_embeds),
        static_cast<const __nv_bfloat16*>(head_norm_w),
        skip_mask,
        static_cast<__nv_bfloat16*>(out_concat),
        num_tokens,
        eps_lookup);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_engram_add_bias_5x3072(
    void* kv_buf,
    const void* bias,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    const int total = 5 * kHidden;
    dim3 grid((total + kThreads - 1) / kThreads, static_cast<unsigned>(num_tokens));
    engram_add_bias_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(kv_buf),
        static_cast<const __nv_bfloat16*>(bias),
        num_tokens);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_engram_gate_update(
    void* h_streams,
    const void* kv_buf,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* pre_gamma,
    const void* per_hc_scales,
    const uint8_t* skip_mask,
    int num_tokens,
    float eps_qk,
    float eps_val,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    engram_gate_update_kernel<<<num_tokens, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(h_streams),
        static_cast<const __nv_bfloat16*>(kv_buf),
        static_cast<const __nv_bfloat16*>(norm_key_w),
        static_cast<const __nv_bfloat16*>(norm_query_w),
        static_cast<const __nv_bfloat16*>(pre_gamma),
        static_cast<const __nv_bfloat16*>(per_hc_scales),
        skip_mask,
        num_tokens,
        eps_qk,
        eps_val);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_engram_p2p_hash_gather_norm(
    const int32_t* tok_lb,
    const int32_t* lookup_table,
    const void* const* peer_ptrs_host,
    const int64_t* mult_host,
    const int64_t* primes_host,
    const void* head_norm_w,
    void* out_concat,
    uint8_t* skip_mask,
    int num_tokens,
    float eps_lookup,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    EngramP2pArgs args;
    for (int i = 0; i < 8; ++i) {
        args.peer_ptrs[i] = static_cast<const __nv_bfloat16*>(peer_ptrs_host[i]);
    }
    for (int i = 0; i < 3; ++i) {
        args.mult[i] = mult_host[i];
    }
    for (int i = 0; i < kEngramHeads; ++i) {
        args.primes[i] = primes_host[i];
    }
    dim3 grid(kEngramHeads, static_cast<unsigned>(num_tokens));
    engram_p2p_hash_gather_norm_kernel<<<grid, kHeadDim, 0, stream>>>(
        tok_lb,
        lookup_table,
        args,
        static_cast<const __nv_bfloat16*>(head_norm_w),
        static_cast<__nv_bfloat16*>(out_concat),
        skip_mask,
        num_tokens,
        eps_lookup);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_cuda_enable_peer_access_all(int self_rank, int world_size) {
    for (int peer = 0; peer < world_size; ++peer) {
        if (peer == self_rank) continue;
        int can = 0;
        cudaError_t err = cudaDeviceCanAccessPeer(&can, self_rank, peer);
        if (err != cudaSuccess) return static_cast<int>(err);
        if (!can) return -1001;
        err = cudaDeviceEnablePeerAccess(peer, 0);
        if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
            return static_cast<int>(err);
        }
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();  // clear sticky error state
        }
    }
    return 0;
}

extern "C" int hy4f_cuda_ipc_get_handle(void* dev_ptr, uint8_t out_handle[64]) {
    static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t must be 64 bytes");
    cudaIpcMemHandle_t h;
    cudaError_t err = cudaIpcGetMemHandle(&h, dev_ptr);
    if (err != cudaSuccess) return static_cast<int>(err);
    memcpy(out_handle, &h, 64);
    return 0;
}

extern "C" int hy4f_cuda_ipc_open_handle(const uint8_t handle[64], void** out_dev_ptr) {
    cudaIpcMemHandle_t h;
    memcpy(&h, handle, 64);
    cudaError_t err = cudaIpcOpenMemHandle(out_dev_ptr, h, cudaIpcMemLazyEnablePeerAccess);
    return static_cast<int>(err);
}

extern "C" int hy4f_cuda_ipc_close_handle(void* dev_ptr) {
    return static_cast<int>(cudaIpcCloseMemHandle(dev_ptr));
}
