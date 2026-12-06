/* ds CUDA kernel library.
 *
 * gqa_kernels.inc and iq2_tables.inc are derived verbatim from the
 * NeutronStar fork of ds4 (github.com/antirez/ds4), MIT License:
 *   Copyright (c) 2026 The ds4.c authors
 *   Copyright (c) 2023-2026 The ggml authors
 * The MoE dequant functors below are ports of ds4's ds4_cuda_glm_moe.inc
 * (itself a port of metal/moe.metal), same license and attribution.
 * The shim below provides the minimal glue the .inc expects (a tensor is
 * a device pointer plus a byte count) so the kernels build standalone.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* M8-2 VMM(POSIX_FD) cross-process device memory sharing: {pid, fd} is exchanged over a unix
 * socket channel, and the peer uses pidfd_getfd (Linux 5.6+) to dup the fd out of the other
 * process's fd table before calling cuMemImportFromShareableHandle. Mirrors the IPC import of
 * PyTorch CUDACachingAllocator::ExpandableSegment; replaces v1.1's unix socket + SCM_RIGHTS
 * direct fd passing -- measured: an fd passed via SCM_RIGHTS made
 * cuMemImportFromShareableHandle return CUDA_ERROR_UNKNOWN.
 * This is the v1.2 approach. Host code only (nvcc passes it through to the host compiler). */
#include <errno.h>
#include <fcntl.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* Host-only VMM rendezvous path mapping (short /tmp dir + fail-loud length
 * guard); see the header for the P0 sun_path truncation this fixes. */
#include "ds_vmm_sockpath.h"
/* Host-only launch envelope of the Stage-2 W5 fast t==1 q8_0 GEMV: the
 * IG_GEMV_FAST mode gate (all sites vs big-K sites) lives there so the CPU
 * unit test and the probe exercise the same predicate as this dispatch. */
#include "ig_gemv_fast_shape.h"
/* e4m3 code -> f32 codec (cvt.rn.f16x2.e4m3x2 on sm_89+, bit-identical to its
 * portable reference): IG_DENSE_WQ decodes its fp8 weight codes with it, so
 * the quantized arm agrees with the host quantizer's reference dequantizer.
 * gqa_kernels.inc includes the same guard-protected header further down. */
#include "e4m3_kv_codec.h"

typedef struct ds4_gpu_tensor {
    void *ptr;
    uint64_t bytes;
} ds4_gpu_tensor;

static int cuda_ok(cudaError_t err, const char *what) {
    if (err == cudaSuccess) return 1;
    fprintf(stderr, "ig-kernels: %s: %s\n", what, cudaGetErrorString(err));
    return 0;
}

static ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->bytes = bytes;
    if (!cuda_ok(cudaMalloc(&t->ptr, bytes), "cudaMalloc")) {
        free(t);
        return NULL;
    }
    return t;
}

static void ds4_gpu_tensor_free(ds4_gpu_tensor *t) {
    if (!t) return;
    if (t->ptr) (void)cudaFree(t->ptr);
    free(t);
}

static int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t off,
                                const void *src, uint64_t bytes) {
    if (!t || off + bytes > t->bytes) return 0;
    return cuda_ok(cudaMemcpy((char *)t->ptr + off, src, bytes,
                              cudaMemcpyHostToDevice), "h2d");
}

static int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t off,
                               void *dst, uint64_t bytes) {
    if (!t || off + bytes > t->bytes) return 0;
    return cuda_ok(cudaMemcpy(dst, (const char *)t->ptr + off, bytes,
                              cudaMemcpyDeviceToHost), "d2h");
}

/* Per-host-thread scratch-arena lane (see the preq_scratch comment):
 * defined ahead of every .inc include so all arenas can index it. */
static thread_local int t_lane = 0;
extern "C" void ig_set_lane(int lane) { t_lane = lane & 1; }

/* IG_ATTN_AUX_STREAM=1 (decode attention front, default off): a per-thread
 * launch-stream redirect for the q8_0 GEMM family, so one independent
 * sub-chain can be issued on the auxiliary stream while the rest of the layer
 * keeps the per-thread default stream. Ported from SGLang's
 * `_forward_prepare_multi_stream`
 * (refs/sglang-git/python/sglang/srt/models/deepseek_v4.py:1657-1704); the
 * structure and its OURS-side mapping are those of the IG_ATTN_AUX_STREAM lane.
 *
 * Unset (nullptr) is today's behaviour byte for byte: `<<<>>>` in this TU
 * compiles to the per-thread default stream (--default-stream=per-thread,
 * build.rs:257), which is exactly what ig_launch_stream() returns, and the MMQ
 * entry keeps passing the nullptr it has always passed to its two launch
 * helpers (ig_mmq.cu:118,141).
 *
 * The redirect is set/restored by the engine's RAII guard
 * (ig_kernels::LaunchStreamScope) around ONE sub-chain; it never nests and it
 * carries no device state, so a captured graph records the same stream a
 * replay uses. */
static thread_local cudaStream_t ig_tls_launch_stream = nullptr;
extern "C" void *ig_launch_stream_set(void *s) {
    void *prev = (void *)ig_tls_launch_stream;
    ig_tls_launch_stream = (cudaStream_t)s;
    return prev;
}
extern "C" void *ig_launch_stream_get(void) { return (void *)ig_tls_launch_stream; }
/* The launch stream for an entry that today omits the stream: the redirect
 * when armed, else the per-thread default (`<<<>>>`). */
static inline cudaStream_t ig_launch_stream(void) {
    return ig_tls_launch_stream ? ig_tls_launch_stream : cudaStreamPerThread;
}

#include "gqa_kernels.inc"

static float f16_to_f32_host(uint16_t h) {
    /* scalar IEEE 754 half -> float, host side (no device intrinsics) */
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) { man <<= 1; exp--; }
            man &= 0x3FF;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ---- Q8_0 matmul, ds4 dp4a path ----------------------------------------
 * Activations are quantized to q8_0 first (quantize_q8_0_f32_kernel), then
 * the dot runs int8 x int8 via dp4a - exactly ds4's math, so decode logits
 * match the reference engine. Kernels are verbatim from ds4_cuda.cu. */

typedef struct __align__(2) {
    uint16_t scale_f16;
    int8_t q[32];
} q8_0_block;

__device__ static float f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

/* gelu tanh approximation (ggml GELU / gelu_pytorch_tanh) */
__device__ __forceinline__ static float ig_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535588f *
                                    (x + 0.044715f * x * x * x)));
}

/* act_op for the gated-FFN kernels: 0 = silu (swiglu), 1 = gelu tanh */
__device__ __forceinline__ static float ig_gate_act(float g, uint32_t op) {
    return op ? ig_gelu(g) : g / (1.0f + expf(-g));
}

/* Gated-FFN combine: act(gate) * up by act_op.
 *   0 = silu (swiglu), 1 = gelu tanh, 2 = swiglu_oai (gpt-oss / MiniMax
 *   M3): gate one-side clamped to 7, up clamped to +-7, alpha-sharpened
 *   sigmoid (1.702), and the +1 on up - llama.cpp ggml_swiglu_oai,
 *   3 = deepseek4 clamped silu: gate one-side clamped to 10, up clamped
 *   to +-10 (DS4_SWIGLU_CLAMP_EXP, both Flash and Pro), plain silu,
 *   4 = kimi-k3 SiTU-GLU: both branches soft-capped by beta*tanh(x/beta)
 *   instead of clamped, gate keeps the plain sigmoid. betas are baked in
 *   like the clamps above (K3 ships situ_beta 4 / situ_linear_beta 25 in
 *   its file; re-check those keys before reusing this op for a new model). */
__device__ __forceinline__ static float ig_glu(float g, float u, uint32_t op) {
    if (op == 2u) {
        g = fminf(g, 7.0f);
        u = fminf(fmaxf(u, -7.0f), 7.0f);
        return g / (1.0f + expf(-1.702f * g)) * (u + 1.0f);
    }
    if (op == 3u) {
        g = fminf(g, 10.0f);
        u = fminf(fmaxf(u, -10.0f), 10.0f);
        return g / (1.0f + expf(-g)) * u;
    }
    if (op == 4u) {
        const float b1 = 4.0f, b2 = 25.0f;
        const float a = b1 * tanhf(g / b1) / (1.0f + expf(-g));
        return a * (b2 * tanhf(u / b2));
    }
    return ig_gate_act(g, op) * u;
}

__device__ static float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ static int32_t load_i8x4_i32_aligned(const int8_t *p) {
    return *(const int32_t *)p;
}

__device__ __forceinline__ static int32_t load_i8x4_i32_unaligned(const int8_t *p) {
    const uint8_t *u = (const uint8_t *)p;
    return (int32_t)((uint32_t)u[0] |
                     ((uint32_t)u[1] << 8) |
                     ((uint32_t)u[2] << 16) |
                     ((uint32_t)u[3] << 24));
}

__device__ __forceinline__ static int32_t dot_i8x32_dp4a(const int8_t *a, const int8_t *b) {
    int32_t dot = 0;
#pragma unroll
    for (uint32_t i = 0; i < 32u; i += 4u) {
        dot = __dp4a(load_i8x4_i32_unaligned(a + i), load_i8x4_i32_aligned(b + i), dot);
    }
    return dot;
}

/* Stage-1.4 P1 (IG_PROJ_GEOM_MT, default off): aligned-window read of the q8_0
 * weight bytes (the K1 geometry move). A q8_0 block
 * is 34 B (2 B half scale + 32 B int8), so the 32 quantized bytes start at
 * p = block_base + 2, a 2 (mod 4) address: the reference loader above compiles
 * into 32 LDG.E.U8 per sub-block (one instruction per byte, 20 SASS per dp4a).
 * The window reads the 34-byte block as aligned 4-byte words and extracts each
 * 4-byte dp4a operand with one funnel shift; the operands, the per-lane
 * accumulation order and the warp reduction tree are untouched, so the result
 * is bitwise identical (integer dp4a is exact).
 *
 * Envelope (no access ever crosses the row end): a q8_0 row is blocks*34 B,
 * even sized, and the launch guard below refuses an odd weight base, so
 * p & 3 is 0 or 2 and the funnel shift is 0 or 16. With w = p & ~3 the 32
 * sub-block bytes are the words w[0..7]; group k takes its bytes from w[k] and
 * w[k+1], which are block bytes for every k < 7. The k = 7 high half is a
 * 2-byte load of the two bytes after w[7]: the next block's scale bytes, or for
 * the row-final block the row's own last two bytes (the same two bytes), so the
 * load is clamped to row_end - 2 and stays in bounds. The x-side operand stays
 * the existing 4-byte aligned load.
 * The launch guards in ig_q8_0_matmul* refuse, loud and without a silent
 * fallback, a weight pointer that is not 4-byte aligned when a window mode is
 * selected. */
__device__ __forceinline__ static int32_t dot_i8x32_dp4a_win(const int8_t *a, const int8_t *b,
                                                             const int8_t *row_end) {
    const uintptr_t u = (uintptr_t)a;
    const uint32_t *w = (const uint32_t *)(u & ~(uintptr_t)3u);
    const uint32_t sh = (uint32_t)((u & 3u) << 3);
    const unsigned short *h8 = (const unsigned short *)(w + 8u);
    const unsigned short *hclamp = (const unsigned short *)(row_end - 2u);
    const bool h8_ok = ((const char *)h8 + 2u) <= (const char *)row_end;
    const uint32_t hi7 = (uint32_t)__ldg(h8_ok ? h8 : hclamp);
    int32_t dot = 0;
#pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        const uint32_t hi = (k == 7u) ? hi7 : __ldg(w + k + 1u);
        dot = __dp4a((int32_t)__funnelshift_r(__ldg(w + k), hi, sh),
                     load_i8x4_i32_aligned(b + k * 4u), dot);
    }
    return dot;
}

__global__ static void quantize_q8_0_f32_kernel(
        int8_t *xq,
        float *xscale,
        const float *x,
        uint64_t in_dim,
        uint64_t blocks) {
    uint64_t b = blockIdx.x;
    uint64_t tok = blockIdx.y;
    if (b >= blocks) return;
    uint64_t i0 = b * 32;
    uint64_t bn = in_dim - i0 < 32 ? in_dim - i0 : 32;
    const float *xr = x + tok * in_dim + i0;

    float a = 0.0f;
    if (threadIdx.x < bn) a = fabsf(xr[threadIdx.x]);
    __shared__ float vals[32];
    vals[threadIdx.x] = a;
    __syncthreads();
    for (uint32_t stride = 16; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) vals[threadIdx.x] = fmaxf(vals[threadIdx.x], vals[threadIdx.x + stride]);
        __syncthreads();
    }
    const float d = vals[0] / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (threadIdx.x == 0) xscale[tok * blocks + b] = d;
    int8_t *dst = xq + (tok * blocks + b) * 32;
    if (threadIdx.x < bn) {
        int v = (int)lrintf(xr[threadIdx.x] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        dst[threadIdx.x] = (int8_t)v;
    } else {
        dst[threadIdx.x] = 0;
    }
}

__global__ static void matmul_q8_0_preq_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t n_tok,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x;
    uint64_t tok = (uint64_t)blockIdx.y;
    if (row >= out_dim || tok >= n_tok) return;
    const unsigned char *wr = w + row * blocks * 34;
    const int8_t *xqr = xq + tok * blocks * 32;
    const float *xsr = xscale + tok * blocks;
    float acc = 0.0f;
    for (uint64_t b = threadIdx.x; b < blocks; b += blockDim.x) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xqr + b * 32);
        acc += __half2float(*scale_h) * xsr[b] * (float)dot;
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[tok * out_dim + row] = partial[0];
}

/* tiled prefill GEMM: the per-(row,token) kernel re-reads each weight row
 * from global once per token; here a warp stages k-slabs of its own row in
 * shared memory once and dots them against a 16-token tile, cutting weight
 * traffic 16x. Per-warp slab, so no cross-warp sync. Tile layout is the
 * substrate for the WMMA int8 variant (same slabs, mma.sync consumers). */
#define DS_Q8_TILE_TOK 16u
#define DS_Q8_SLAB_BLOCKS 32u /* 32 q8_0 blocks = 1088 B per warp */

/* Stage-2 W3 (IG_NMERGE_T8): the same kernel is instantiated twice. SEG2 ==
 * false is the reference separate-projection kernel, byte-for-byte the source
 * that shipped before the merge (the two existing launch sites below pass
 * <false> and nullptr placeholders). SEG2 == true is the N-merge twin: the
 * weight matrix is the load-time concatenation of two same-K q8_0 matrices
 * and the epilogue writes row r to out0[r] (r < n0) or out1[r - n0], so each
 * segment lands in the buffer its separate launch used. The arithmetic body
 * (lane->block mapping, slab staging, per-lane ascending-K accumulation and
 * the warp reduction tree) is the SAME statements in both instantiations,
 * hence every output element of the merged launch is bitwise identical to
 * the separate tiled launch that produced it. */
template <bool SEG2>
__global__ static void matmul_q8_0_preq_tiled_tmpl_kernel(
        float *out0,
        float *out1,
        uint32_t n0,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t n_tok,
        uint64_t blocks) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row = (uint64_t)blockIdx.x * 8u + warp;
    const uint64_t t0 = (uint64_t)blockIdx.y * DS_Q8_TILE_TOK;
    if (row >= out_dim || t0 >= n_tok) return;
    const uint32_t tn = n_tok - t0 < DS_Q8_TILE_TOK
            ? (uint32_t)(n_tok - t0) : DS_Q8_TILE_TOK;
    __shared__ unsigned char slab[8][DS_Q8_SLAB_BLOCKS * 34u];
    const unsigned char *wr = w + row * blocks * 34u;
    float acc[DS_Q8_TILE_TOK];
#pragma unroll
    for (uint32_t t = 0; t < DS_Q8_TILE_TOK; t++) acc[t] = 0.0f;
    for (uint64_t b0 = 0; b0 < blocks; b0 += DS_Q8_SLAB_BLOCKS) {
        const uint32_t bn = blocks - b0 < DS_Q8_SLAB_BLOCKS
                ? (uint32_t)(blocks - b0) : DS_Q8_SLAB_BLOCKS;
        const uint32_t slab_bytes = bn * 34u;
        for (uint32_t i = lane; i < slab_bytes; i += 32u) {
            slab[warp][i] = wr[b0 * 34u + i];
        }
        __syncwarp();
        for (uint32_t t = 0; t < tn; t++) {
            const int8_t *xt = xq + (t0 + t) * blocks * 32u;
            const float *xs = xscale + (t0 + t) * blocks;
            float a = 0.0f;
            for (uint32_t b = lane; b < bn; b += 32u) {
                const unsigned char *blk = slab[warp] + b * 34u;
                int dot = dot_i8x32_dp4a((const int8_t *)(blk + 2),
                                         xt + (b0 + b) * 32u);
                a += __half2float(*(const __half *)blk) * xs[b0 + b] * (float)dot;
            }
            acc[t] += a;
        }
        __syncwarp();
    }
    for (uint32_t t = 0; t < tn; t++) {
        float v = warp_sum_f32(acc[t]);
        if (lane == 0) {
            if constexpr (SEG2) {
                if (row < n0) out0[(t0 + t) * n0 + row] = v;
                else out1[(t0 + t) * (out_dim - n0) + (row - n0)] = v;
            } else {
                out0[(t0 + t) * out_dim + row] = v;
            }
        }
    }
}

__global__ static void matmul_q8_0_preq_warp8_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const unsigned char *wr = w + row * blocks * 34;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xq + b * 32);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

/* Stage-1.4 P1 (IG_PROJ_GEOM_MT): the reference warp8 GEMV above with the
 * aligned-window weight read. Lane->block mapping, per-lane accumulation order
 * and the warp reduction tree are byte-for-byte the reference ones, so the
 * output is bitwise identical; only the load instructions differ. */
__global__ static void matmul_q8_0_preq_warp8_win_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    (void)in_dim;
    const unsigned char *wr = w + row * blocks * 34;
    const int8_t *row_end = (const int8_t *)(wr + blocks * 34u);
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a_win(qs, xq + b * 32, row_end);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

/* ================= Stage-2 W5-L4: t==1 q8_0 GEMV, bandwidth form ===========
 * `IG_GEMV_FAST` (default OFF) replaces the shipped t==1 GEMV
 * (`matmul_q8_0_preq_warp8_win_kernel` above) with a load re-cut. The
 * reference body is kept verbatim - one warp per output row, lane->block map
 * `b = lane, lane+32, ...`, the same `scale * xscale * (float)dot` term in the
 * same order and the same `warp_sum_f32` tree - so the output is BITWISE
 * identical (integer dp4a is exact; only the load instructions change).
 *
 * WHY. A q8_0 block is 34 B (2 B f16 scale + 32 int8), so in the reference
 * every lane reads its own block at a 34 B stride: each warp instruction
 * touches the whole 1088 B chunk (34 sectors / 9 128-B lines) to use 128 B,
 * i.e. ~9x the minimal request count. At t==1 the long cell measures
 * 1.2-1.5 TB/s effective on the large projections (q_b 32768x1024, o_b
 * 4096x8192, the shexp gate/up, the fused compressor at out 1024/2048 and the
 * 129280-row LM head) against ~6 TB/s HBM, which is request throughput, not
 * DRAM.
 *
 * HOW. 32 blocks = 1088 B = 68 uint4 form a chunk. The warp stages a chunk
 * with fully coalesced `uint4` loads (3 instructions, 512 B each, 4 lines each
 * = 12 line-wavefronts per chunk instead of 81), double-buffers it in shared
 * memory and prefetches chunk c+1 into registers while chunk c is decoded, so
 * the next chunk's global load overlaps the current decode. Decode reads the
 * lane's own block out of smem through the aligned 4-byte window of
 * `dot_i8x32_dp4a_win` (base = (qs & ~3)/4, funnel shift (qs & 3) * 8),
 * reproducing the reference operand sequence exactly; the 2-byte f16 scale is
 * read from the same window. The activation row is staged once per CTA into
 * shared memory (coalesced 4-byte copy, 36 B per block so the decode word
 * 9*block + k is a bank permutation for every k): every warp of the block reads
 * the same x, so this removes the x side's 32-sector-per-instruction
 * amplification entirely instead of paying it once per warp.
 *
 * ENVELOPE. Every staged chunk is a multiple of 16 B and each lane loads whole
 * uint4s, so the weight base must be 16-B aligned and `blocks % 8 == 0` (row
 * stride blocks*34 B a multiple of 16); `blocks <= 256` (K <= 8192) keeps the
 * activation row inside the 48 KB static shared-memory limit next to the eight
 * double-buffered chunks. A shape or pointer outside the envelope keeps the
 * reference kernel; a trailing partial chunk (`blocks % 32 != 0`) is decoded by
 * the reference global-memory path, so the staged loop and the tail together
 * cover exactly the reference's per-lane block sequence.
 *
 * WHICH SITES (W5-L5). The envelope above is shape-agnostic, and the W5-L4
 * "all sites" form lost on the calls the probe bills as latency-bound: at t==1
 * the step issues 470 GEMV launches, 170 of them from the tiny-N projections
 * (idx_proj 4096x64, idx_kv/idx_sc 4096x256, kv_a 4096x512, q_a and the
 * ratio-4 compressor 4096x1024) whose per-call time is the ~10.25 us launch
 * floor regardless of weight bytes, so the per-CTA staging/prologue can only
 * add cost there. `IG_GEMV_FAST=2` (W5-L5) therefore admits only the big-K
 * class (see ig_gemv_fast_shape.h: K >= 1024 = one whole staged chunk per row,
 * and >= 2048 rows = 256 CTAs, total across bank slices); `=1` keeps the W5-L4
 * all-sites form for a same-lease A/B/C; unset/0 keeps the reference
 * everywhere. Anything else is refused loud and keeps the reference kernel.
 *
 * `IG_BATCH_INVARIANT=1` keeps the reference kernel (same reason as the banked
 * MMA switch: the invariant lane pins its kernel set). */
#define DS_GEMV_FAST_CHUNK_BLOCKS 32u
#define DS_GEMV_FAST_CHUNK_BYTES 1088u
#define DS_GEMV_FAST_CHUNK_U4 68u
#define DS_GEMV_FAST_CHUNK_WORDS 272u
#define DS_GEMV_FAST_WARPS 8u

static int ig_gemv_fast_mode() {
    static int e = -1;
    if (e >= 0) return e;
    e = DS_GEMV_FAST_OFF;
    const char *v = getenv("IG_GEMV_FAST");
    if (v && v[0] != 0) {
        if (v[0] == '1' && v[1] == 0) {
            e = DS_GEMV_FAST_ALL;
            fprintf(stderr, "ds: IG_GEMV_FAST=1 on (t==1 q8_0 GEMV: all sites inside the envelope, 128-bit coalesced chunk staging + prefetch, reference reduction order)\n");
        } else if (v[0] == '2' && v[1] == 0) {
            e = DS_GEMV_FAST_BIG;
            fprintf(stderr, "ds: IG_GEMV_FAST=2 on (t==1 q8_0 GEMV: big-K sites only, K >= %u and rows >= %u; 128-bit coalesced chunk staging + prefetch, reference reduction order)\n",
                    (unsigned)DS_GEMV_FAST_BIG_MIN_IN_DIM,
                    (unsigned)DS_GEMV_FAST_BIG_MIN_OUT_ROWS);
        } else if (!(v[0] == '0' && v[1] == 0)) {
            fprintf(stderr, "ds: IG_GEMV_FAST=%s refused (expected 0, 1 or 2); keeping the reference warp8 kernel\n", v);
        }
    }
    return e;
}

/* Lease-greppable variant name: a W5-L5 big-only run must not be mistaken for
 * the frozen W5-L4 all-sites lane in a profile. */
static const char *ig_gemv_fast_label(int banked) {
    if (ig_gemv_fast_mode() == DS_GEMV_FAST_BIG)
        return banked ? "q8_0/banked_gemv_fast_big" : "q8_0/gemv_fast_big";
    return banked ? "q8_0/banked_gemv_fast" : "q8_0/gemv_fast";
}

/* Launch envelope of the fast form (see the block comment above and
 * ig_gemv_fast_shape.h). `out_rows` is the launch's total row count: out_dim
 * for the plain GEMV, out_dim * n_bank for the banked o-projection. */
static bool ig_gemv_fast_ok(const void *w, uint64_t in_dim, uint64_t out_rows,
                            uint64_t blocks) {
    const int mode = ig_gemv_fast_mode();
    if (mode == DS_GEMV_FAST_OFF) return false;
    const int aligned = ((uintptr_t)w & 15u) == 0u;
    return ig_gemv_fast_shape_ok(mode, in_dim, out_rows, blocks, aligned) != 0;
}

__device__ __forceinline__ static void ig_gemv_fast_load_chunk(
        const unsigned char *src, uint32_t lane, uint4 &q0, uint4 &q1, uint4 &q2) {
    const uint4 *p = (const uint4 *)src;
    q0 = p[lane];
    q1 = (lane + 32u < DS_GEMV_FAST_CHUNK_U4) ? p[lane + 32u] : make_uint4(0u, 0u, 0u, 0u);
    q2 = (lane + 64u < DS_GEMV_FAST_CHUNK_U4) ? p[lane + 64u] : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ static void ig_gemv_fast_publish(
        uint4 *dst, uint32_t lane, const uint4 &q0, const uint4 &q1, const uint4 &q2) {
    dst[lane] = q0;
    if (lane + 32u < DS_GEMV_FAST_CHUNK_U4) dst[lane + 32u] = q1;
    if (lane + 64u < DS_GEMV_FAST_CHUNK_U4) dst[lane + 64u] = q2;
}

/* One block's 32 int8 codes: 8 aligned 4-byte words at (qs & ~3) / 4 funnel
 * shifted by (qs & 3) * 8, i.e. the operand sequence of dot_i8x32_dp4a_win.
 * The chunk-final block (lane 31) needs V[base + 8] only when the shift is
 * non-zero and has shift 0 there, so clamping that one read to the last chunk
 * word keeps every access inside the 1088 B buffer. `xv` is the lane's block
 * of the CTA-shared activation row (8 code words + the f32 block scale in
 * word 8, 36 B stride so the word index is 9*block + k, a permutation of the
 * 32 banks for every k). */
__device__ __forceinline__ static int ig_gemv_fast_block_dot(
        const uint32_t *V, uint32_t qs, const uint32_t *xv) {
    const uint32_t base = qs >> 2;
    const uint32_t sh = (qs & 3u) << 3;
    uint32_t last = base + 8u;
    if (last >= DS_GEMV_FAST_CHUNK_WORDS) last = DS_GEMV_FAST_CHUNK_WORDS - 1u;
    const uint32_t hi_last = V[last];
    int dot = 0;
#pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        const uint32_t hi = (k == 7u) ? hi_last : V[base + k + 1u];
        dot = __dp4a((int32_t)__funnelshift_r(V[base + k], hi, sh),
                     (int32_t)xv[k], dot);
    }
    return dot;
}

/* grid = (ceil(out_dim / 8), n_slice); one warp per (slice, row). n_slice == 1
 * with zero strides is the plain GEMV; the banked o-projection passes
 * n_slice = n_bank with per-bank weight/x/xscale/out strides (at t == 1 its
 * pseudo-row j == bank, so the slice index is the bank index). */
__global__ static void matmul_q8_0_preq_gemv_fast_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t blocks,
        uint64_t w_slice_stride,
        uint64_t x_slice_blocks) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid = threadIdx.x >> 5u;
    const uint64_t row = (uint64_t)blockIdx.x * DS_GEMV_FAST_WARPS + wid;
    const uint64_t slice = blockIdx.y;
    __shared__ uint4 stage[DS_GEMV_FAST_WARPS][2][DS_GEMV_FAST_CHUNK_U4];
    /* Activation row staged once per CTA: every warp of the block reads the
     * same x, so the per-warp global x traffic (and its 32-sector-per-
     * instruction amplification) is paid once, as a coalesced copy. The 9-word
     * stride keeps the per-lane decode conflict free (word 9*b + k). */
    __shared__ uint32_t xsm[DS_GEMV_FAST_MAX_BLOCKS * 9u];
    {
        const int8_t *xr = xq + slice * x_slice_blocks * 32u;
        const float *xs = xscale + slice * x_slice_blocks;
        const uint32_t nw = (uint32_t)(blocks * 8u);
        for (uint32_t i = threadIdx.x; i < nw; i += blockDim.x) {
            xsm[(i >> 3u) * 9u + (i & 7u)] = ((const uint32_t *)xr)[i];
        }
        for (uint32_t i = threadIdx.x; i < (uint32_t)blocks; i += blockDim.x) {
            ((float *)xsm)[i * 9u + 8u] = xs[i];
        }
    }
    __syncthreads();
    if (row >= out_dim) return;
    const unsigned char *wr = w + slice * w_slice_stride + row * blocks * 34u;
    uint4 (*buf)[DS_GEMV_FAST_CHUNK_U4] = stage[wid];
    const uint64_t full = blocks / DS_GEMV_FAST_CHUNK_BLOCKS;
    const uint32_t tail = (uint32_t)(blocks - full * DS_GEMV_FAST_CHUNK_BLOCKS);
    float acc = 0.0f;
    if (full > 0) {
        uint4 q0, q1, q2;
        ig_gemv_fast_load_chunk(wr, lane, q0, q1, q2);
        for (uint64_t c = 0; c < full; c++) {
            const uint32_t cur = (uint32_t)(c & 1u);
            __syncwarp();
            ig_gemv_fast_publish(buf[cur], lane, q0, q1, q2);
            if (c + 1u < full) {
                ig_gemv_fast_load_chunk(wr + (c + 1u) * DS_GEMV_FAST_CHUNK_BYTES,
                                        lane, q0, q1, q2);
            }
            __syncwarp();
            const uint32_t *V = (const uint32_t *)buf[cur];
            const uint32_t b = (uint32_t)(c * DS_GEMV_FAST_CHUNK_BLOCKS) + lane;
            const uint32_t o = lane * 34u;
            const uint32_t *xv = xsm + (uint64_t)b * 9u;
            const float sc = __half2float(*(const __half *)((const unsigned char *)V + o));
            const int dot = ig_gemv_fast_block_dot(V, o + 2u, xv);
            acc += sc * ((const float *)xv)[8] * (float)dot;
        }
    }
    if (tail != 0u) {
        const uint64_t b = full * DS_GEMV_FAST_CHUNK_BLOCKS + lane;
        if (b < blocks) {
            const unsigned char *blk = wr + b * 34u;
            const int8_t *row_end = (const int8_t *)(wr + blocks * 34u);
            const int dot = dot_i8x32_dp4a_win((const int8_t *)(blk + 2u),
                                               xq + slice * x_slice_blocks * 32u + b * 32u,
                                               row_end);
            acc += __half2float(*(const __half *)blk)
                 * xscale[slice * x_slice_blocks + b] * (float)dot;
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) out[slice * out_dim + row] = acc;
}

/* warp-per-row GEMV for sm_70 (V100): cooperative coalesced staging. Each warp
 * copies its row into shared memory 1088B at a time (32 lanes x uint4, fully
 * coalesced), then computes 16 quant-block pairs from smem per chunk. The old
 * byte-load kernel loses ~45% of peak on sm_70 because per-instruction lane
 * addresses sit 68B apart (LSU wavefront amplification); sm_86 doesn't care.
 * Staging needs blocks % 8 == 0 so both the row start and every 1088B chunk
 * stay 16B-aligned. Microbench: V100 631 vs 451 GB/s (ceiling 858); 3090
 * unchanged within noise, so dispatch is cc_major < 8 only. */
__global__ static void matmul_q8_0_preq_warp8v5_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t blocks) {
    (void)in_dim;
    __shared__ uint4 smem[8][68];
    const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    uint64_t row = (uint64_t)blockIdx.x * 8u + wid;
    if (row >= out_dim) return;
    const uint64_t pairs = blocks / 2u;
    const uint32_t *Vr = (const uint32_t *)(w + row * blocks * 34u);
    const int32_t *xw = (const int32_t *)xq;
    const uint64_t chunks = (pairs + 15u) / 16u;
    const uint64_t row_bytes = blocks * 34u;
    float acc = 0.0f;
    for (uint64_t c = 0; c < chunks; ++c) {
        const uint4 *src = (const uint4 *)((const unsigned char *)Vr + c * 1088u);
        uint4 *dst = smem[wid];
        const uint64_t rem = row_bytes - c * 1088u;
        const uint32_t valid16 = (uint32_t)((rem < 1088u ? rem : 1088u) + 15u) / 16u;
#pragma unroll
        for (uint32_t r = 0; r < 3u; ++r) {
            uint32_t idx = lane + 32u * r;
            if (idx < valid16) dst[idx] = src[idx];
        }
        __syncwarp();
        const uint32_t *V = (const uint32_t *)dst;
        const uint64_t pair = c * 16u + lane;
        if (lane < 16u && pair < pairs) {
            const int32_t *xa = xw + pair * 16u;
            const uint32_t o = lane * 17u;
            int32_t d0 = 0, d1 = 0;
#pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) {
                d0 = __dp4a((int32_t)__byte_perm(V[o + g], V[o + g + 1u], 0x5432), xa[g], d0);
                d1 = __dp4a((int32_t)V[o + 9u + g], xa[8u + g], d1);
            }
            const float sa = __half2float(__ushort_as_half((unsigned short)(V[o] & 0xFFFFu)));
            const float sb = __half2float(__ushort_as_half((unsigned short)(V[o + 8u] >> 16)));
            acc += sa * xscale[pair * 2u] * (float)d0
                 + sb * xscale[pair * 2u + 1u] * (float)d1;
        }
        __syncwarp();
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

/* 2-token GEMV for sm_70 (V100): v5 staging (1088B chunk, smem 8.7KB,
 * 8 blocks/SM) with lanes split by token — lanes 0-15 compute tok0,
 * 16-31 compute tok1. Per-lane work identical to v5; weights streamed once
 * for both tokens. x vectorized via 4 LDG.128 (saves v7's 16-LDG.32 hot
 * path on V100's LSU — microbench: 130us vs v5 151us, vs v7 267us).
 * Out layout [2][out_dim] token-major, matches tiled kernel. */
__global__ static void matmul_q8_0_preq_warp8v7b_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t blocks) {
    __shared__ uint4 smem[8][68];
    const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    uint64_t row = (uint64_t)blockIdx.x * 8u + wid;
    if (row >= out_dim) return;
    const uint64_t pairs = blocks / 2u;
    const uint32_t *Vr = (const uint32_t *)(w + row * blocks * 34u);
    const uint32_t tok = lane >> 4u;
    const uint4 *xt = (const uint4 *)(xq + (uint64_t)tok * blocks * 32u);
    const float *xst = xscale + (uint64_t)tok * blocks;
    const uint64_t chunks = (pairs + 15u) / 16u;
    const uint64_t row_bytes = blocks * 34u;
    float acc = 0.0f;
    for (uint64_t c = 0; c < chunks; ++c) {
        const uint4 *src = (const uint4 *)((const unsigned char *)Vr + c * 1088u);
        uint4 *dst = smem[wid];
        const uint64_t rem = row_bytes - c * 1088u;
        const uint32_t valid16 = (uint32_t)((rem < 1088u ? rem : 1088u) + 15u) / 16u;
#pragma unroll
        for (uint32_t r = 0; r < 3u; ++r) {
            uint32_t idx = lane + 32u * r;
            if (idx < valid16) dst[idx] = src[idx];
        }
        __syncwarp();
        const uint32_t *V = (const uint32_t *)dst;
        const uint64_t pair = c * 16u + (lane & 15u);
        if (pair < pairs) {
            const uint4 xvs[4] = {xt[pair * 4u + 0u], xt[pair * 4u + 1u],
                                  xt[pair * 4u + 2u], xt[pair * 4u + 3u]};
            const uint32_t *xw = (const uint32_t *)xvs;
            const uint32_t o = (lane & 15u) * 17u;
            int32_t d0 = 0, d1 = 0;
#pragma unroll
            for (uint32_t g = 0; g < 8u; ++g) {
                d0 = __dp4a((int32_t)__byte_perm(V[o + g], V[o + g + 1u], 0x5432), (int32_t)xw[g], d0);
                d1 = __dp4a((int32_t)V[o + 9u + g], (int32_t)xw[8u + g], d1);
            }
            const float sa = __half2float(__ushort_as_half((unsigned short)(V[o] & 0xFFFFu)));
            const float sb = __half2float(__ushort_as_half((unsigned short)(V[o + 8u] >> 16)));
            acc += sa * xst[pair * 2u] * (float)d0
                 + sb * xst[pair * 2u + 1u] * (float)d1;
        }
        __syncwarp();
    }
    const float s0 = warp_sum_f32(tok == 0u ? acc : 0.0f);
    const float s1 = warp_sum_f32(tok == 1u ? acc : 0.0f);
    if (lane == 0u) {
        out[row] = s0;
        out[out_dim + row] = s1;
    }
}

/* banked q8_0 matmul: pseudo-row j = token*n_bank + bank multiplies weight
 * bank j % n_bank (deepseek4's grouped out-proj: heads is [t][n_bank]
 * contiguous slices, low is [t][n_bank] contiguous rank-rows, so the whole
 * t*n_bank loop collapses into one launch). Per-thread accumulation order
 * matches matmul_q8_0_preq_warp8_kernel exactly -> bitwise identical to the
 * per-(token,bank) launch loop it replaces. */
__global__ static void matmul_q8_0_preq_banked_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t n_bank,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint64_t j = (uint64_t)blockIdx.y;
    if (row >= out_dim) return;
    const unsigned char *wr = w + ((j % n_bank) * out_dim + row) * blocks * 34;
    const int8_t *xqr = xq + j * blocks * 32;
    const float *xsr = xscale + j * blocks;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xqr + b * 32);
        acc += __half2float(*scale_h) * xsr[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[j * out_dim + row] = acc;
}

/* Stage-1.4 P1 (IG_PROJ_GEOM_MT): the reference banked kernel above with the
 * aligned-window weight read. Same body, same accumulation order, bitwise
 * identical output; only the weight load instructions differ. */
__global__ static void matmul_q8_0_preq_banked_win_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t n_bank,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint64_t j = (uint64_t)blockIdx.y;
    if (row >= out_dim) return;
    const unsigned char *wr = w + ((j % n_bank) * out_dim + row) * blocks * 34;
    const int8_t *row_end = (const int8_t *)(wr + blocks * 34u);
    const int8_t *xqr = xq + j * blocks * 32;
    const float *xsr = xscale + j * blocks;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a_win(qs, xqr + b * 32, row_end);
        acc += __half2float(*scale_h) * xsr[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[j * out_dim + row] = acc;
}

/* tensor-core prefill GEMM (sm_80+): one mma.m16n8k32 s8s8s32 covers
 * exactly one q8_0 quant block (k=32), so the integer accumulator can be
 * rescaled by scale_w[row][blk] * scale_x[tok][blk] in registers using
 * the DOCUMENTED PTX fragment mapping (the opaque WMMA API can't do
 * per-block rescale). Warp tile: 16 rows x 8 tokens; block: 8 warps in a
 * 4x2 grid = 64 rows x 16 tokens. No smem: A/B reuse across the warp
 * grid rides L1/L2 (v1; smem staging is the next lever). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ static void mma_s8_16x8x32(
        int32_t d[4], const int32_t a[4], const int32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

__device__ __forceinline__ static float f16_bytes_to_f32(const unsigned char *p) {
    unsigned short h = (unsigned short)(p[0] | (p[1] << 8));
    return __half2float(__ushort_as_half(h));
}

__global__ static void matmul_q8_0_preq_mma_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t warp = threadIdx.x >> 5u;   /* 0..7 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;             /* row group / B col 0..7 */
    const uint32_t tg = lane & 3u;             /* thread-in-group 0..3 */
    /* 4 row-warps x 2 token-warps */
    const uint32_t r0 = blockIdx.x * 64u + (warp >> 1u) * 16u;
    const uint32_t t0 = blockIdx.y * 16u + (warp & 1u) * 8u;
    if (r0 >= out_dim || t0 >= n_tok) return;

    const uint32_t row_a = r0 + g;       /* a0/a2 row */
    const uint32_t row_b = r0 + g + 8u;  /* a1/a3 row */
    const uint32_t tok_b0 = t0 + g;      /* B load column */
    const uint32_t col0 = t0 + tg * 2u;  /* C columns */
    const uint32_t col1 = col0 + 1u;
    const bool ra_ok = row_a < out_dim;
    const bool rb_ok = row_b < out_dim;
    const bool tb_ok = tok_b0 < n_tok;

    const unsigned char *wr_a = w + (uint64_t)row_a * blocks * 34u;
    const unsigned char *wr_b = w + (uint64_t)row_b * blocks * 34u;
    const int8_t *xr = xq + (uint64_t)tok_b0 * blocks * 32u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t blk = 0; blk < blocks; blk++) {
        int32_t a[4], b[2], d[4];
        const unsigned char *ba = wr_a + blk * 34u;
        const unsigned char *bb = wr_b + blk * 34u;
        a[0] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 2u + tg * 4u)) : 0;
        a[1] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 2u + tg * 4u)) : 0;
        a[2] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 18u + tg * 4u)) : 0;
        a[3] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 18u + tg * 4u)) : 0;
        b[0] = tb_ok ? *(const int32_t *)(xr + blk * 32u + tg * 4u) : 0;
        b[1] = tb_ok ? *(const int32_t *)(xr + blk * 32u + 16u + tg * 4u) : 0;
        mma_s8_16x8x32(d, a, b);
        const float wsa = ra_ok ? f16_bytes_to_f32(ba) : 0.0f;
        const float wsb = rb_ok ? f16_bytes_to_f32(bb) : 0.0f;
        const float xs0 = col0 < n_tok ? xscale[(uint64_t)col0 * blocks + blk] : 0.0f;
        const float xs1 = col1 < n_tok ? xscale[(uint64_t)col1 * blocks + blk] : 0.0f;
        acc0 += (float)d[0] * wsa * xs0;
        acc1 += (float)d[1] * wsa * xs1;
        acc2 += (float)d[2] * wsb * xs0;
        acc3 += (float)d[3] * wsb * xs1;
    }
    if (ra_ok && col0 < n_tok) out[(uint64_t)col0 * out_dim + row_a] = acc0;
    if (ra_ok && col1 < n_tok) out[(uint64_t)col1 * out_dim + row_a] = acc1;
    if (rb_ok && col0 < n_tok) out[(uint64_t)col0 * out_dim + row_b] = acc2;
    if (rb_ok && col1 < n_tok) out[(uint64_t)col1 * out_dim + row_b] = acc3;
#else
    (void)out; (void)w; (void)xq; (void)xscale;
    (void)out_dim; (void)n_tok; (void)blocks;
#endif
}

/* S13b-0/③ (opt-in IG_OPROJ_BANKED_MMA): tensor-core grouped out-proj.
 * Same 64-row x 16-token mma tile and per-k-block rescale as
 * matmul_q8_0_preq_mma_kernel, but the n_bank output slabs are grid.z and
 * the token column of pseudo-row j = tok*n_bank + bank is recovered by the
 * strided x/xscale indexing. The warp8 banked kernel above assigns one warp
 * to each (token,bank,row) output element, so a bank's weight slab is
 * streamed once per token and never reaches tensor cores; this tile consumes
 * all n_tok rows of a bank in one block (weight read once per row tile,
 * int8 mma). Optional split-K along the input blocks: sk==1 stores straight
 * to out, sk>1 writes pk-partials that dsv4_q8_partial_combine_kernel sums
 * in ascending pk order (same deterministic contract as the plain mma
 * split-K). Only used behind the opt-in switch; the default stays the
 * bitwise warp8 kernel. */
__global__ static void matmul_q8_0_preq_banked_mma_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint32_t out_dim,
        uint32_t n_bank,
        uint32_t n_tok,
        uint32_t blocks,
        uint32_t sk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t warp = threadIdx.x >> 5u;   /* 0..7 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;             /* row group / B col 0..7 */
    const uint32_t tg = lane & 3u;             /* thread-in-group 0..3 */
    const uint32_t bank = blockIdx.z % n_bank;
    const uint32_t pk = blockIdx.z / n_bank;
    /* 4 row-warps x 2 token-warps (same tile as the plain mma kernel) */
    const uint32_t r0 = blockIdx.x * 64u + (warp >> 1u) * 16u;
    const uint32_t t0 = blockIdx.y * 16u + (warp & 1u) * 8u;
    if (r0 >= out_dim || t0 >= n_tok || bank >= n_bank) return;
    const uint32_t seg = (blocks + sk - 1u) / sk;
    const uint32_t blk0 = pk * seg;
    uint32_t blk1 = blk0 + seg;
    if (blk1 > blocks) blk1 = blocks;

    const uint32_t row_a = r0 + g;       /* a0/a2 row */
    const uint32_t row_b = r0 + g + 8u;  /* a1/a3 row */
    const uint32_t tok_b0 = t0 + g;      /* B load column */
    const uint32_t col0 = t0 + tg * 2u;  /* C columns */
    const uint32_t col1 = col0 + 1u;
    const bool ra_ok = row_a < out_dim;
    const bool rb_ok = row_b < out_dim;
    const bool tb_ok = tok_b0 < n_tok;

    const unsigned char *wr_a =
            w + ((uint64_t)bank * out_dim + row_a) * blocks * 34u;
    const unsigned char *wr_b =
            w + ((uint64_t)bank * out_dim + row_b) * blocks * 34u;
    /* pseudo-row j = tok*n_bank + bank (token-major) -> x/xscale stride */
    const int8_t *xr =
            xq + ((uint64_t)tok_b0 * n_bank + bank) * blocks * 32u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t blk = blk0; blk < blk1; blk++) {
        int32_t a[4], b[2], d[4];
        const unsigned char *ba = wr_a + blk * 34u;
        const unsigned char *bb = wr_b + blk * 34u;
        a[0] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 2u + tg * 4u)) : 0;
        a[1] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 2u + tg * 4u)) : 0;
        a[2] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 18u + tg * 4u)) : 0;
        a[3] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 18u + tg * 4u)) : 0;
        b[0] = tb_ok ? *(const int32_t *)(xr + blk * 32u + tg * 4u) : 0;
        b[1] = tb_ok ? *(const int32_t *)(xr + blk * 32u + 16u + tg * 4u) : 0;
        mma_s8_16x8x32(d, a, b);
        const float wsa = ra_ok ? f16_bytes_to_f32(ba) : 0.0f;
        const float wsb = rb_ok ? f16_bytes_to_f32(bb) : 0.0f;
        const float xs0 = col0 < n_tok
                ? xscale[((uint64_t)col0 * n_bank + bank) * blocks + blk] : 0.0f;
        const float xs1 = col1 < n_tok
                ? xscale[((uint64_t)col1 * n_bank + bank) * blocks + blk] : 0.0f;
        acc0 += (float)d[0] * wsa * xs0;
        acc1 += (float)d[1] * wsa * xs1;
        acc2 += (float)d[2] * wsb * xs0;
        acc3 += (float)d[3] * wsb * xs1;
    }
    const uint64_t rows = (uint64_t)n_tok * n_bank;
    const uint64_t pbase = (sk > 1u) ? (uint64_t)pk * rows * out_dim : 0u;
    if (ra_ok && col0 < n_tok)
        out[pbase + ((uint64_t)col0 * n_bank + bank) * out_dim + row_a] = acc0;
    if (ra_ok && col1 < n_tok)
        out[pbase + ((uint64_t)col1 * n_bank + bank) * out_dim + row_a] = acc1;
    if (rb_ok && col0 < n_tok)
        out[pbase + ((uint64_t)col0 * n_bank + bank) * out_dim + row_b] = acc2;
    if (rb_ok && col1 < n_tok)
        out[pbase + ((uint64_t)col1 * n_bank + bank) * out_dim + row_b] = acc3;
#else
    (void)out; (void)w; (void)xq; (void)xscale;
    (void)out_dim; (void)n_bank; (void)n_tok; (void)blocks; (void)sk;
#endif
}

/* S13b-1: split-K q8_0 mma GEMM for narrow out_dim. Same 64-row x 16-tok
 * block tile as matmul_q8_0_preq_mma_kernel, but the input block range is
 * partitioned across sk blocks (grid.z): block z=pk handles
 * [pk*seg, min((pk+1)*seg, blocks)) and writes its partial to
 * part[pk][tok][row]; dsv4_q8_partial_combine_kernel sums the sk partials
 * in fixed pk order (deterministic - identical per-slice accumulation
 * order to the base kernel, only the slice range differs). Used when the
 * plain grid (ceil(out/64) x ceil(t/16)) is far below the SM count:
 * decode kv/comp out=512->8 blocks, idx.proj out=64->1 block, q_a
 * out=1024->16 blocks at t=16. Every slot in [0, n_tok*out_dim) is
 * written by exactly one (r0,t0) tile block, so the combine needs no
 * zero-init of the partial buffer. */
__global__ static void matmul_q8_0_preq_mma_sk_kernel(
        float *part,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t blocks,
        uint32_t sk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t warp = threadIdx.x >> 5u;   /* 0..7 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;             /* row group / B col 0..7 */
    const uint32_t tg = lane & 3u;             /* thread-in-group 0..3 */
    const uint32_t r0 = blockIdx.x * 64u + (warp >> 1u) * 16u;
    const uint32_t t0 = blockIdx.y * 16u + (warp & 1u) * 8u;
    const uint32_t pk = blockIdx.z;
    if (r0 >= out_dim || t0 >= n_tok) return;
    const uint32_t seg = (blocks + sk - 1u) / sk;
    const uint32_t blk0 = pk * seg;
    uint32_t blk1 = blk0 + seg;
    if (blk1 > blocks) blk1 = blocks;

    const uint32_t row_a = r0 + g;       /* a0/a2 row */
    const uint32_t row_b = r0 + g + 8u;  /* a1/a3 row */
    const uint32_t tok_b0 = t0 + g;      /* B load column */
    const uint32_t col0 = t0 + tg * 2u;  /* C columns */
    const uint32_t col1 = col0 + 1u;
    const bool ra_ok = row_a < out_dim;
    const bool rb_ok = row_b < out_dim;
    const bool tb_ok = tok_b0 < n_tok;

    const unsigned char *wr_a = w + (uint64_t)row_a * blocks * 34u;
    const unsigned char *wr_b = w + (uint64_t)row_b * blocks * 34u;
    const int8_t *xr = xq + (uint64_t)tok_b0 * blocks * 32u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t blk = blk0; blk < blk1; blk++) {
        int32_t a[4], b[2], d[4];
        const unsigned char *ba = wr_a + blk * 34u;
        const unsigned char *bb = wr_b + blk * 34u;
        a[0] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 2u + tg * 4u)) : 0;
        a[1] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 2u + tg * 4u)) : 0;
        a[2] = ra_ok ? load_i8x4_i32_unaligned((const int8_t *)(ba + 18u + tg * 4u)) : 0;
        a[3] = rb_ok ? load_i8x4_i32_unaligned((const int8_t *)(bb + 18u + tg * 4u)) : 0;
        b[0] = tb_ok ? *(const int32_t *)(xr + blk * 32u + tg * 4u) : 0;
        b[1] = tb_ok ? *(const int32_t *)(xr + blk * 32u + 16u + tg * 4u) : 0;
        mma_s8_16x8x32(d, a, b);
        const float wsa = ra_ok ? f16_bytes_to_f32(ba) : 0.0f;
        const float wsb = rb_ok ? f16_bytes_to_f32(bb) : 0.0f;
        const float xs0 = col0 < n_tok ? xscale[(uint64_t)col0 * blocks + blk] : 0.0f;
        const float xs1 = col1 < n_tok ? xscale[(uint64_t)col1 * blocks + blk] : 0.0f;
        acc0 += (float)d[0] * wsa * xs0;
        acc1 += (float)d[1] * wsa * xs1;
        acc2 += (float)d[2] * wsb * xs0;
        acc3 += (float)d[3] * wsb * xs1;
    }
    const uint64_t pbase = (uint64_t)pk * n_tok * out_dim;
    if (ra_ok && col0 < n_tok) part[pbase + (uint64_t)col0 * out_dim + row_a] = acc0;
    if (ra_ok && col1 < n_tok) part[pbase + (uint64_t)col1 * out_dim + row_a] = acc1;
    if (rb_ok && col0 < n_tok) part[pbase + (uint64_t)col0 * out_dim + row_b] = acc2;
    if (rb_ok && col1 < n_tok) part[pbase + (uint64_t)col1 * out_dim + row_b] = acc3;
#else
    (void)part; (void)w; (void)xq; (void)xscale;
    (void)out_dim; (void)n_tok; (void)blocks; (void)sk;
#endif
}

/* fixed-order sum of sk split-K partials (pk ascending = deterministic) */
__global__ static void dsv4_q8_partial_combine_kernel(
        float *out, const float *part, uint32_t out_dim, uint32_t n_tok, uint32_t sk) {
    const uint32_t total = n_tok * out_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < sk; k++) acc += part[(uint64_t)k * total + idx];
    out[idx] = acc;
}

/* S13b-1: split-K target block count for narrow-out q8_0 mma GEMMs. The
 * plain grid (ceil(out/64) x ceil(t/16)) for decode shapes is only 1-16
 * blocks on a 148-SM GPU; split-K lifts it to >= this many z-blocks. */
#define DSV4_MMQ_SK_TARGET 128u

static int ig_device_cc_major(void) {
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1,
                             -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return 0;
    if (cached[dev] < 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            major = 0;
        }
        cached[dev] = major;
    }
    return cached[dev];
}

/* grow-only PER-DEVICE scratch for activation prequant: matmuls run on
 * whichever device is current (attn GPU vs expert GPU), and VRAM is only
 * dereferenceable on its own device without P2P.
 * Arenas are [device][lane]: the IG_PIPE prefill runs two lanes on
 * two host threads, and a shared arena would let lane B clobber lane
 * A\'s staged data between its build and its consuming kernel. The lane
 * SELECTOR is thread_local (a plain int - pipe threads leak nothing);
 * the allocations stay process-global and persist across pipe runs. */
#define DS_MAX_DEVICES 16
static void *g_preq_scratch[DS_MAX_DEVICES][2];
static uint64_t g_preq_scratch_cap[DS_MAX_DEVICES][2];
/* IG_ATTN_AUX_STREAM=1 / =3: the auxiliary launch lanes get arenas of their
 * own, ONE PER LANE. These arenas are single-in-flight by construction (every
 * entry bump-allocates from the base and the kernels consume the buffers in
 * stream order, see ig_mmq.cu's pool note), so an aux stream's MMQ calls must
 * not share the main stream's arena: the main stream keeps its own q8_0 GEMMs
 * in flight while the aux chain runs, and two bump allocators over one block
 * would hand out overlapping staging bytes. Selected by the thread-local
 * redirect above, so the main stream's requests are untouched (same pointer,
 * same cap).
 *
 * IG_ATTN_AUX_STREAM=3 runs three aux lanes concurrently, so the single aux
 * arena became three: two lanes in flight at once would otherwise bump the same
 * block and overwrite each other's staged activation rows before the consuming
 * kernel reads them (each lane's allocation lifetime is its own stream's order,
 * which does not order against a sibling lane). The lane index rides the same
 * thread-local redirect: the engine installs both together
 * (ig_kernels::LaunchStreamScope::on_lane), so preq_scratch picks the arena of
 * the lane the launches are going to. Value 1 always selects lane 0, i.e.
 * exactly the one aux arena it had (same pointer, same cap, same reserve). */
#define DS_AUX_ARENAS 3
static void *g_preq_scratch_aux[DS_MAX_DEVICES][DS_AUX_ARENAS];
static uint64_t g_preq_scratch_aux_cap[DS_MAX_DEVICES][DS_AUX_ARENAS];

/* IG_ATTN_AUX_STREAM=3: the aux-lane selector installed with the redirect.
 * Out-of-range clamps to lane 0 (a caller bug must not index past the table);
 * the engine only ever passes 0..DS_AUX_ARENAS-1. */
static thread_local int t_aux_lane = 0;
extern "C" void ig_aux_lane_set(int lane) {
    t_aux_lane = (lane < 0 || lane >= DS_AUX_ARENAS) ? 0 : lane;
}
extern "C" int ig_aux_lane_get(void) { return t_aux_lane; }

static void *preq_scratch(uint64_t bytes) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= DS_MAX_DEVICES) return NULL;
    const bool aux = ig_tls_launch_stream != nullptr;
    void **slot = aux ? &g_preq_scratch_aux[dev][t_aux_lane]
                      : &g_preq_scratch[dev][t_lane];
    uint64_t *cap_bytes = aux ? &g_preq_scratch_aux_cap[dev][t_aux_lane]
                              : &g_preq_scratch_cap[dev][t_lane];
    if (bytes <= *cap_bytes) return *slot;
    /* cudaMalloc is illegal mid graph-capture and ds captures the
     * GDN+FFN chain (DSV4 prefill graphs); grow only outside capture, with a
     * floor so it happens once - a later grow would cudaFree the
     * pointer already baked into captured graphs. Capture-time callers
     * prewarm via ig_preq_scratch_reserve before Graph::capture (the engine
     * prewarms the aux lane the same way, under the redirect). */
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    const uint64_t floor_bytes = 64u << 20;
    if (bytes < floor_bytes) bytes = floor_bytes;
    if (*slot) (void)cudaFree(*slot);
    *slot = NULL;
    *cap_bytes = 0;
    if (!cuda_ok(cudaMalloc(slot, bytes), "preq scratch alloc")) return NULL;
    *cap_bytes = bytes;
    return *slot;
}

/* prewarm the per-device preq scratch OUTSIDE any graph capture, so
 * the first matmul_q8_0 inside the capture hits the cached pointer */
/* Allocate this thread-lane's arenas on the CURRENT device at their
 * floors, so the first pipe prefill does not eat the cudaMalloc stalls
 * mid-flight (measured as a one-off ~2s outlier). The FP4 activation
 * arena only when the a4 path can run (IG_FP4 set). */
static void *oct_scratch(uint64_t bytes);
static void *nvfp4_act_scratch(uint64_t bytes);
/* ig_mmq.cu (WP1a): allocate + zero this launch stream's stream-K handshake
 * slice. Must run before any graph capture, like the arenas above. */
extern "C" int ig_mmq_stream_k_prewarm(void);
extern "C" void ig_lane_prewarm(void) {
    (void)preq_scratch(1);
    (void)oct_scratch(1);
    if (getenv("IG_FP4")) (void)nvfp4_act_scratch(1);
    (void)ig_mmq_stream_k_prewarm();
}

extern "C" int ig_preq_scratch_reserve(uint64_t bytes) {
    return preq_scratch(bytes) != NULL;
}

/* ig_mmq.cu (upstream MMQ port) borrows the same arena for its y-quant +
 * stream-K fixup buffers, so graph-capture growth rules stay in one place. */
extern "C" void *ig_preq_scratch_ptr(uint64_t bytes) {
    return preq_scratch(bytes);
}

/* IG_ATTN_AUX_STREAM=1 / =3 capture preflight: does the arena the CURRENT
 * redirect selects (the main lane's [device][lane] slot or the current aux
 * lane's slot) already hold at least "bytes"? Pure host read, never allocates:
 * the engine asserts this after its pre-capture reserve -- once per armed aux
 * lane, each under that lane's redirect -- so a missing aux prewarm fails on
 * the host instead of surfacing as a mid-capture ig_mmq_q8_0 refusal. */
extern "C" int ig_preq_scratch_covers(uint64_t bytes) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= DS_MAX_DEVICES) return 0;
    const uint64_t cap = ig_tls_launch_stream
                             ? g_preq_scratch_aux_cap[dev][t_aux_lane]
                             : g_preq_scratch_cap[dev][t_lane];
    return cap >= bytes;
}

/* F5.4-R1-A2 measurement only (IG_GEMM_KERNEL_LOG=1, off by default, zero behavioral impact):
 * prints one line the first time each (variant, n_tok) is hit, used to build a constructive
 * baseline of "the same operator across its n_tok variants". The host launcher is
 * single-threaded, so the seen table needs no lock. */
static bool ig_gemm_log_on() {
    static int e = -1;
    if (e < 0) e = getenv("IG_GEMM_KERNEL_LOG") ? 1 : 0;
    return e == 1;
}
static void ig_gemm_log(const char *variant, uint32_t n_tok) {
    if (!ig_gemm_log_on()) return;
    static const char *seen_v[256];
    static uint32_t seen_n[256];
    static int seen_k = 0;
    for (int i = 0; i < seen_k; i++)
        if (seen_v[i] == variant && seen_n[i] == n_tok) return;
    if (seen_k < 256) { seen_v[seen_k] = variant; seen_n[seen_k] = n_tok; seen_k++; }
    fprintf(stderr, "gemm-kernel variant=%s n_tok=%u\n", variant, n_tok);
}

/* F5.4-R1-A2-I: batch-invariant soft switch (default off, zero effect when unset).
 * =1 forces the dense GEMM dispatch to a single n_tok-independent reduction
 * order: q8_0 always per-token warp8 (same kernel/segment order as n_tok=1),
 * no MMQ stream-K, no int8-MMA split-K; K-quant skips the n_tok>=32 GEMM.
 * Never rewrites IG_T2_WARP8/IG_NO_MMA/IG_NO_GEMM at runtime (OnceLock order
 * trap) -- it is OR-ed into the predicates instead. */
static bool ig_batch_invariant() {
    static int e = -1;
    if (e < 0) {
        const char *v = getenv("IG_BATCH_INVARIANT");
        e = (v && v[0] == '1' && v[1] == 0) ? 1 : 0;
    }
    return e == 1;
}
static bool ig_t2_warp8() {
    static int e = -1;
    if (e < 0) e = getenv("IG_T2_WARP8") ? 1 : 0;
    return e == 1;
}

/* S13b-0/③: opt-in tensor-core grouped out-proj banked GEMM
 * (IG_OPROJ_BANKED_MMA=1, default off -> zero behavior change). The default
 * banked kernel is the bitwise warp8 form; this switches to the tiled int8
 * mma form, keeping IG_NO_MMA and the batch-invariant reduction order as
 * hard overrides. Read once (getenv) and cached, like the sibling switches. */
static bool ig_banked_mma_on() {
    static int e = -1;
    if (e < 0) {
        const char *v = getenv("IG_OPROJ_BANKED_MMA");
        e = (v && v[0] == '1' && v[1] == 0) ? 1 : 0;
    }
    return e == 1;
}

/* Stage-1.4 P1 / Stage-1.4 defaults2 (factory default ON): selects the
 * aligned-window weight read (see load_i8x4_i32_win
 * above) for the projection GEMV family. Unset/empty selects mode 2 (the whole
 * family); an explicit =0 keeps the reference kernels bit-identically.
 *   1 = warp8 dense GEMV kernels (warp8 + pair)
 *   2 = the whole projection GEMV family (warp8 + pair + banked grouped)
 *   3 = the banked grouped o_proj kernel only (isolates its term)
 * A value outside 0..3 is NOT accepted silently: with the default now on, a
 * typo must not quietly select the reference kernels, so it maps to the same
 * fail-loud refusal channel as the OOB hook below.
 * IG_PROJ_GEOM_MT_TEST_OOB=1 forces an out-of-range mode so the kernel-side
 * fail-loud refusal can be exercised; it must never fall back silently. */
enum {
    DS_PROJ_GEOM_OFF = 0,
    DS_PROJ_GEOM_WARP8 = 1,
    DS_PROJ_GEOM_ALL = 2,
    DS_PROJ_GEOM_BANKED = 3,
    DS_PROJ_GEOM_DEFAULT = DS_PROJ_GEOM_ALL,
    DS_PROJ_GEOM_OOB = 99
};

/* GEMV forms the switch can cover. */
enum { DS_PGF_WARP8 = 0, DS_PGF_BANKED = 1 };

static int ig_proj_geom_mt() {
    static int mode = -1;
    if (mode >= 0) return mode;
    mode = DS_PROJ_GEOM_DEFAULT;
    const char *oob = getenv("IG_PROJ_GEOM_MT_TEST_OOB");
    if (oob && oob[0] != 0 && oob[0] != '0') {
        fprintf(stderr, "ds: IG_PROJ_GEOM_MT_TEST_OOB on: forcing an out-of-range projection geometry mode\n");
        mode = DS_PROJ_GEOM_OOB;
        return mode;
    }
    const char *v = getenv("IG_PROJ_GEOM_MT");
    if (v && v[0] != 0) {
        char *end = NULL;
        const long m = strtol(v, &end, 10);
        if (end == v || (end && *end != 0) || m < 0 || m > 3) {
            fprintf(stderr, "ds: IG_PROJ_GEOM_MT=%s refused (expected 0..3);"
                            " forcing the fail-loud out-of-range mode\n", v);
            mode = DS_PROJ_GEOM_OOB;
            return mode;
        }
        mode = (int)m;
    }
    if (mode != DS_PROJ_GEOM_OFF) {
        const char *what = mode == DS_PROJ_GEOM_WARP8 ? "warp8 dense GEMV"
                : (mode == DS_PROJ_GEOM_ALL ? "warp8 + banked grouped GEMV"
                                            : "banked grouped GEMV");
        fprintf(stderr, "ds: IG_PROJ_GEOM_MT on mode=%d (aligned-window q8_0 reads: %s)\n",
                mode, what);
    }
    return mode;
}

/* True when the selected mode covers this GEMV form. */
static bool ig_proj_geom_win(int form) {
    const int m = ig_proj_geom_mt();
    if (form == DS_PGF_WARP8) return m == DS_PROJ_GEOM_WARP8 || m == DS_PROJ_GEOM_ALL;
    return m == DS_PROJ_GEOM_ALL || m == DS_PROJ_GEOM_BANKED;
}

/* The window read needs an even weight base (q8_0 rows are even sized, so an
 * even base keeps every 4-byte word window inside the row). A violation is
 * refused loud, without a silent fallback to the byte-load kernel. */
static bool ig_proj_geom_align_ok(const void *w, const char *what) {
    if (((uintptr_t)w & 3u) == 0u) return true;
    fprintf(stderr, "ds: IG_PROJ_GEOM_MT_REFUSED %s weight_base=%p not 4-byte aligned;"
                    " the aligned-window read is refused (no silent fallback)\n", what, w);
    return false;
}

/* Forced out-of-range probe: every projection GEMV entry refuses. */
static bool ig_proj_geom_refuse(const char *what) {
    if (ig_proj_geom_mt() != DS_PROJ_GEOM_OOB) return false;
    fprintf(stderr, "ds: IG_PROJ_GEOM_MT_REFUSED %s rc=-1002 (IG_PROJ_GEOM_MT_TEST_OOB=1)\n", what);
    return true;
}

extern "C" int ig_q8_0_matmul(
        void *out_dev,
        const void *w_dev,
        const void *x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok) {
    if (in_dim == 0 || in_dim % 32u != 0 || out_dim == 0 || n_tok == 0) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t xq_bytes = (uint64_t)n_tok * blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    /* S13b-1: narrow-out mma split-K. If the plain mma grid
     * (ceil(out/64) x ceil(t/16)) is far below the SM count, partition
     * the input block range across grid.z and stage sk x n_tok x out_dim
     * fp32 partials after the xscale region. */
    uint32_t sk = 1u;
    if (n_tok >= 16 && ig_device_cc_major() >= 8 && !getenv("IG_NO_MMA") &&
        !ig_batch_invariant()) {
        const uint32_t xb = (out_dim + 63u) / 64u;
        const uint32_t yb = (n_tok + 15u) / 16u;
        if (blocks > 1u && xb * yb < DSV4_MMQ_SK_TARGET) {
            sk = (DSV4_MMQ_SK_TARGET + xb * yb - 1u) / (xb * yb);
            if ((uint64_t)sk > blocks) sk = (uint32_t)blocks;
        }
    }
    const uint64_t xscale_bytes = (uint64_t)n_tok * blocks * sizeof(float);
    const uint64_t part_bytes = (uint64_t)sk * n_tok * out_dim * sizeof(float);
    void *tmp = preq_scratch(scale_off + xscale_bytes + part_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    float *part = (float *)((char *)tmp + scale_off + xscale_bytes);

    dim3 qgrid((unsigned)blocks, n_tok, 1);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 prequant launch")) return 0;

    /* DIAGNOSTIC (parity harness): with IG_T2_WARP8=1, a multi-token batched GEMM is split
     * token by token into single-token warp8 calls (per-token accumulation order exactly
     * matches serial n_tok=1), making the batched path bit-comparable with the per-seq
     * reference. Used to decide whether a decode-phase |dlogits|=O(1) is
     * warp8v7b/tiled-vs-warp8 accumulation-order noise (amplified by MoE discrete routing)
     * rather than a structural bug in the batched path (slots / row routing / scatter). */
    if (n_tok >= 2 && (ig_t2_warp8() || ig_batch_invariant())) {
        ig_gemm_log(ig_batch_invariant() ? "q8_0/BI_warp8_pertoken" : "q8_0/warp8_per_token", n_tok);
        const bool win = ig_proj_geom_win(DS_PGF_WARP8);
        if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul/per_token")) return 0;
        for (uint32_t tk = 0; tk < n_tok; tk++) {
            if (win)
                matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                        (float *)out_dev + (uint64_t)tk * out_dim,
                        (const unsigned char *)w_dev,
                        xq + (uint64_t)tk * blocks * 32,
                        xscale + (uint64_t)tk * blocks,
                        in_dim, out_dim, blocks);
            else
                matmul_q8_0_preq_warp8_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                        (float *)out_dev + (uint64_t)tk * out_dim,
                        (const unsigned char *)w_dev,
                        xq + (uint64_t)tk * blocks * 32,
                        xscale + (uint64_t)tk * blocks,
                        in_dim, out_dim, blocks);
        }
    } else if (n_tok == 1) {
        /* Stage-2 W5-L4/L5 (IG_GEMV_FAST, default off): coalesced-staging GEMV,
         * mode 1 = every site inside the envelope, mode 2 = the big-K sites
         * only (see ig_gemv_fast_shape.h). Bitwise identical to the reference
         * body below (same lane->block map, accumulation order and warp tree),
         * just a different load re-cut. */
        const bool fast = !ig_batch_invariant() && ig_gemv_fast_ok(w_dev, in_dim, out_dim, blocks);
        ig_gemm_log(fast ? ig_gemv_fast_label(0)
                    : (ig_batch_invariant() ? "q8_0/BI_warp8_pertoken"
                    : ((blocks & 7u) == 0u && ig_device_cc_major() < 8 ? "q8_0/warp8v5" : "q8_0/warp8")), n_tok);
        const bool w8v5 = (blocks & 7u) == 0u && ig_device_cc_major() < 8 && !ig_batch_invariant();
        const bool win = !w8v5 && ig_proj_geom_win(DS_PGF_WARP8);
        if (!fast && win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul/n_tok1")) return 0;
        if (fast)
            matmul_q8_0_preq_gemv_fast_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                    (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                    out_dim, blocks, 0ull, 0ull);
        else if (w8v5)
            matmul_q8_0_preq_warp8v5_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                    (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                    in_dim, out_dim, blocks);
        else if (win)
            matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                    (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                    in_dim, out_dim, blocks);
        else
            matmul_q8_0_preq_warp8_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                    (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                    in_dim, out_dim, blocks);
    } else if (n_tok >= 16 && ig_device_cc_major() >= 8 &&
               !getenv("IG_NO_MMA") && !ig_batch_invariant()) {
        const uint32_t xb = (out_dim + 63u) / 64u;
        const uint32_t yb = (n_tok + 15u) / 16u;
        if (sk > 1u) {
            ig_gemm_log("q8_0/mma_sk", n_tok);
            /* split-K two-pass: sk grid.z blocks write disjoint partials,
             * combine sums them in fixed pk order (deterministic) */
            const uint64_t total = (uint64_t)n_tok * out_dim;
            dim3 grid(xb, yb, sk);
            matmul_q8_0_preq_mma_sk_kernel<<<grid, 256>>>(
                    part, (const unsigned char *)w_dev, xq, xscale,
                    out_dim, n_tok, (uint32_t)blocks, sk);
            if (!cuda_ok(cudaGetLastError(), "q8_0 mma splitk launch")) return 0;
            dsv4_q8_partial_combine_kernel<<<(unsigned)((total + 255u) / 256u), 256>>>(
                    (float *)out_dev, part, out_dim, n_tok, sk);
            return cuda_ok(cudaGetLastError(), "q8_0 mma combine launch");
        }
        ig_gemm_log("q8_0/mma", n_tok);
        dim3 grid(xb, yb, 1);
        matmul_q8_0_preq_mma_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, n_tok, (uint32_t)blocks);
    } else if (n_tok == 2 && (blocks & 7u) == 0u) {
        ig_gemm_log("q8_0/warp8v7b", n_tok);
        matmul_q8_0_preq_warp8v7b_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, blocks);
    } else if (n_tok >= 2) {
        ig_gemm_log("q8_0/tiled", n_tok);
        dim3 grid((unsigned)((out_dim + 7u) / 8u),
                  (unsigned)((n_tok + DS_Q8_TILE_TOK - 1u) / DS_Q8_TILE_TOK), 1);
        matmul_q8_0_preq_tiled_tmpl_kernel<false><<<grid, 256>>>(
                (float *)out_dev, nullptr, 0u, (const unsigned char *)w_dev,
                xq, xscale, out_dim, n_tok, blocks);
    } else {
        ig_gemm_log("q8_0/preq", n_tok);
        dim3 grid(out_dim, n_tok, 1);
        matmul_q8_0_preq_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                in_dim, out_dim, n_tok, blocks);
    }
    return cuda_ok(cudaGetLastError(), "q8_0 matmul launch");
}

/* banked matmul: x is n_tok*n_bank contiguous pseudo-rows of in_dim floats
 * (row j = token*n_bank + bank), w is n_bank stacked [out_dim x in_dim]
 * q8_0 matrices, out is n_tok*n_bank contiguous out_dim rows.
 *
 * S13b-0/③: shared body. use_mma selects the opt-in tensor-core tiled form
 * (see matmul_q8_0_preq_banked_mma_kernel); the extern "C" wrapper passes
 * ig_banked_mma_on() so the default path stays the bitwise warp8 kernel.
 * The mma form is gated on n_tok >= 16 (the mma token-tile width: below it
 * the warp-halves idle, same floor as ig_q8_0_matmul's mma route) plus the
 * same cc>=8 / IG_NO_MMA / batch-invariant guards. Its base grid already
 * carries the n_bank factor, so for the production rank=1024 slab (16 row
 * tiles x 8 banks = 128 blocks at t=16) split-K stays 1; the generic
 * partial+combine path is kept and reuses the same fixed-pk-order combine
 * for undersized rank slabs. */
static int ig_q8_0_matmul_banked_impl(
        void *out_dev,
        const void *w_dev,
        const void *x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_bank,
        uint32_t n_tok,
        int use_mma) {
    if (in_dim == 0 || in_dim % 32u != 0 || out_dim == 0 || n_bank == 0 || n_tok == 0) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_banked")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t rows = (uint64_t)n_tok * n_bank;
    const uint64_t xq_bytes = rows * blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    const int mma = use_mma && n_tok >= 16u && ig_device_cc_major() >= 8 &&
                    !getenv("IG_NO_MMA") && !ig_batch_invariant();
    uint32_t sk = 1u;
    if (mma) {
        const uint64_t xb = (out_dim + 63u) / 64u;
        const uint64_t yb = (n_tok + 15u) / 16u;
        const uint64_t base = xb * yb * n_bank;
        if (blocks > 1u && base < DSV4_MMQ_SK_TARGET) {
            uint64_t s = (DSV4_MMQ_SK_TARGET + base - 1u) / base;
            if (s > blocks) s = blocks;
            sk = (uint32_t)s;
        }
    }
    const uint64_t part_bytes =
            (mma && sk > 1u) ? (uint64_t)sk * rows * out_dim * sizeof(float) : 0u;
    void *tmp = preq_scratch(scale_off + rows * blocks * sizeof(float) + part_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    float *part = (float *)((char *)tmp + scale_off + rows * blocks * sizeof(float));

    dim3 qgrid((unsigned)blocks, (unsigned)rows, 1);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 banked prequant launch")) return 0;

    if (mma) {
        const unsigned xb = (unsigned)((out_dim + 63u) / 64u);
        const unsigned yb = (unsigned)((n_tok + 15u) / 16u);
        if (sk > 1u) {
            ig_gemm_log("q8_0/banked_mma_sk", n_tok);
            dim3 grid(xb, yb, (unsigned)(n_bank * sk));
            matmul_q8_0_preq_banked_mma_kernel<<<grid, 256>>>(
                    part, (const unsigned char *)w_dev, xq, xscale,
                    out_dim, n_bank, n_tok, (uint32_t)blocks, sk);
            if (!cuda_ok(cudaGetLastError(), "q8_0 banked mma splitk launch")) return 0;
            const uint64_t total = rows * out_dim;
            dsv4_q8_partial_combine_kernel<<<(unsigned)((total + 255u) / 256u), 256>>>(
                    (float *)out_dev, part, out_dim, (uint32_t)rows, sk);
            return cuda_ok(cudaGetLastError(), "q8_0 banked mma combine launch");
        }
        ig_gemm_log("q8_0/banked_mma", n_tok);
        dim3 grid(xb, yb, (unsigned)n_bank);
        matmul_q8_0_preq_banked_mma_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, n_bank, n_tok, (uint32_t)blocks, 1u);
        return cuda_ok(cudaGetLastError(), "q8_0 banked mma launch");
    }

    /* Stage-2 W5-L4/L5 (IG_GEMV_FAST, default off): at t == 1 the pseudo-row j
     * is the bank index, so the grouped launch is n_bank independent GEMVs and
     * the fast kernel takes it as grid.y with per-bank strides. Bitwise
     * identical to the banked reference below (same per-(bank,row) body). The
     * envelope sees the launch's total row count (out_dim * n_bank): that is
     * what decides whether the launch fills the GPU. */
    if (n_tok == 1 && !ig_batch_invariant() &&
        ig_gemv_fast_ok(w_dev, in_dim, out_dim * (uint64_t)n_bank, blocks)) {
        ig_gemm_log(ig_gemv_fast_label(1), n_tok);
        dim3 grid((out_dim + 7u) / 8u, (unsigned)n_bank, 1);
        matmul_q8_0_preq_gemv_fast_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, blocks, (uint64_t)out_dim * blocks * 34u, blocks);
        return cuda_ok(cudaGetLastError(), "q8_0 banked gemv fast launch");
    }
    const bool win = ig_proj_geom_win(DS_PGF_BANKED);
    if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_banked")) return 0;
    dim3 grid((out_dim + 7u) / 8u, (unsigned)rows, 1);
    if (win)
        matmul_q8_0_preq_banked_win_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, n_bank, blocks);
    else
        matmul_q8_0_preq_banked_kernel<<<grid, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev, xq, xscale,
                out_dim, n_bank, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 banked matmul launch");
}

extern "C" int ig_q8_0_matmul_banked(
        void *out_dev,
        const void *w_dev,
        const void *x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_bank,
        uint32_t n_tok) {
    return ig_q8_0_matmul_banked_impl(out_dev, w_dev, x_dev, in_dim, out_dim,
                                      n_bank, n_tok, ig_banked_mma_on());
}

/* CPU-reference selftest: quantize random weights to q8_0 on the host,
 * run both pipelines, compare. */
static uint16_t f32_to_f16_bits(float f) {
    /* scalar IEEE 754 float -> half (round-to-nearest-even), host side */
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_man = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_man & 1u))) half_man++;
        return (uint16_t)(sign | half_man);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_man = man >> 13;
    uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1u))) {
        half_man++;
        if (half_man == 0x400u) { half_man = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_man);
}

static int q8_0_matmul_selftest_one(uint32_t in_dim, uint32_t n_tok, uint32_t out_dim) {
    /* n_tok 9 = tiled path incl. partial tile; 19/40 = tensor-core mma on
     * sm_80+ (partial + multi 16-token tiles), tiled elsewhere; in_dim
     * 4256 -> 133 blocks, a partial 5-block weight slab; n_tok 1 hits the
     * decode GEMV: 4096 -> 128 blocks (blocks%8==0, v5 smem path on sm_70),
     * 4256 -> 133 blocks (warp8 byte-wise fallback). Narrow out_dim
     * (64/512/1024 at n_tok=16) exercises the S13b-1 split-K mma path on
     * sm_80+: base grid 1/8/16 blocks is lifted to 128 z-blocks. */
    const uint32_t blocks = in_dim / 32u;
    q8_0_block *w = (q8_0_block *)malloc((uint64_t)out_dim * blocks * sizeof(*w));
    float *wf = (float *)malloc((uint64_t)out_dim * in_dim * sizeof(float));
    float *x = (float *)malloc((uint64_t)n_tok * in_dim * sizeof(float));
    float *ref = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    float *gpu = (float *)malloc((uint64_t)n_tok * out_dim * sizeof(float));

    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();
    /* quantize: per 32-block, scale = amax/127, q = round(v/scale) */
    for (uint32_t r = 0; r < out_dim; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            float amax = 0.0f, vals[32];
            for (int i = 0; i < 32; i++) {
                vals[i] = gqa_test_randf();
                float a = fabsf(vals[i]);
                if (a > amax) amax = a;
            }
            float scale = amax / 127.0f;
            q8_0_block *blk = &w[(uint64_t)r * blocks + b];
            blk->scale_f16 = f32_to_f16_bits(scale);
            float s = f16_to_f32_host(blk->scale_f16);
            for (int i = 0; i < 32; i++) {
                int qi = scale > 0.0f ? (int)lrintf(vals[i] / scale) : 0;
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                blk->q[i] = (int8_t)qi;
                wf[(uint64_t)r * in_dim + b * 32u + i] = s * (float)qi;
            }
        }
    }
    /* reference: mirror the GPU path exactly - quantize activations to
     * q8_0 per 32-block, integer dot, scale product */
    int8_t *xq = (int8_t *)malloc((uint64_t)n_tok * in_dim);
    float *xd = (float *)malloc((uint64_t)n_tok * blocks * sizeof(float));
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const float *xb = x + (uint64_t)t * in_dim + b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            xd[(uint64_t)t * blocks + b] = d;
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(xb[i] * id);
                v = v > 127 ? 127 : (v < -128 ? -128 : v);
                xq[(uint64_t)t * in_dim + b * 32u + i] = (int8_t)v;
            }
        }
    }
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t r = 0; r < out_dim; r++) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < blocks; b++) {
                const q8_0_block *blk = &w[(uint64_t)r * blocks + b];
                int32_t dot = 0;
                for (int i = 0; i < 32; i++)
                    dot += (int32_t)blk->q[i] * (int32_t)xq[(uint64_t)t * in_dim + b * 32u + i];
                acc += f16_to_f32_host(blk->scale_f16) * xd[(uint64_t)t * blocks + b] * (float)dot;
            }
            ref[(uint64_t)t * out_dim + r] = acc;
        }
    free(xq);
    free(xd);

    void *w_dev = NULL, *x_dev = NULL, *out_dev = NULL;
    const uint64_t w_bytes = (uint64_t)out_dim * blocks * sizeof(*w);
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&out_dev, o_bytes), "out alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "w h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "x h2d") &&
             ig_preq_scratch_reserve((uint64_t)n_tok * in_dim + 64u) &&
             ig_q8_0_matmul(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(gpu, out_dev, o_bytes, cudaMemcpyDeviceToHost), "d2h");
    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            float d = fabsf(gpu[i] - ref[i]);
            if (d > maxd) maxd = d;
            float a = fabsf(ref[i]);
            if (a > maxref) maxref = a;
        }
        ok = maxd <= 1e-3f * (maxref > 1.0f ? maxref : 1.0f);
    }
    fprintf(stderr, "q8_0-matmul-selftest in_dim=%u n_tok=%u: %s (max abs diff %.2e, max |ref| %.2e)\n",
            in_dim, n_tok, ok ? "PASS" : "FAIL", (double)maxd, (double)maxref);
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (out_dev) cudaFree(out_dev);
    free(w); free(wf); free(x); free(ref); free(gpu);
    return ok;
}

/* banked kernel must be BITWISE identical to the per-(token,bank) warp8
 * launch loop it replaces (dsv4 grouped out-proj), so compare with memcmp. */
static int q8_0_banked_selftest_one(uint32_t n_tok) {
    const uint32_t in_dim = 1088, out_dim = 96, n_bank = 8;
    const uint32_t blocks = in_dim / 32u;
    const uint64_t w_bytes = (uint64_t)n_bank * out_dim * blocks * 34u;
    const uint64_t rows = (uint64_t)n_tok * n_bank;
    const uint64_t x_bytes = rows * in_dim * sizeof(float);
    const uint64_t o_bytes = rows * out_dim * sizeof(float);

    unsigned char *w = (unsigned char *)malloc(w_bytes);
    float *x = (float *)malloc(x_bytes);
    float *out_a = (float *)malloc(o_bytes);
    float *out_b = (float *)malloc(o_bytes);
    for (uint64_t b = 0; b < w_bytes / 34u; b++) {
        unsigned char *blk = w + b * 34u;
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    for (uint64_t i = 0; i < rows * in_dim; i++) x[i] = gqa_test_randf();

    void *w_dev = NULL, *x_dev = NULL, *oa_dev = NULL, *ob_dev = NULL;
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&oa_dev, o_bytes), "oa alloc") &&
             cuda_ok(cudaMalloc(&ob_dev, o_bytes), "ob alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "w h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "x h2d") &&
             ig_q8_0_matmul_banked(oa_dev, w_dev, x_dev, in_dim, out_dim, n_bank, n_tok);
    if (ok) {
        for (uint32_t t = 0; t < n_tok && ok; t++)
            for (uint32_t g = 0; g < n_bank && ok; g++) {
                uint64_t j = (uint64_t)t * n_bank + g;
                ok = ig_q8_0_matmul(
                        (char *)ob_dev + j * out_dim * sizeof(float),
                        (const char *)w_dev + (uint64_t)g * out_dim * blocks * 34u,
                        (const char *)x_dev + j * in_dim * sizeof(float),
                        in_dim, out_dim, 1);
            }
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync") &&
         cuda_ok(cudaMemcpy(out_a, oa_dev, o_bytes, cudaMemcpyDeviceToHost), "oa d2h") &&
         cuda_ok(cudaMemcpy(out_b, ob_dev, o_bytes, cudaMemcpyDeviceToHost), "ob d2h") &&
         memcmp(out_a, out_b, o_bytes) == 0;
    fprintf(stderr, "q8_0-banked-selftest n_tok=%u: %s\n", n_tok, ok ? "PASS" : "FAIL");
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (oa_dev) cudaFree(oa_dev);
    if (ob_dev) cudaFree(ob_dev);
    free(w); free(x); free(out_a); free(out_b);
    return ok;
}

/* S13b-0/③: the opt-in tensor-core banked form must match the per-
 * (token,bank) warp8 golden within tolerance (different fp accumulation
 * order; the warp8 banked kernel's bitwise contract is covered by
 * q8_0_banked_selftest_one above). Shapes cover the production oproj slab
 * (group_dim 4096 -> rank 1024 x 8 banks) at t=16/t=32, a partial row tile
 * (out_dim 96), and undersized base grids that force the banked split-K
 * partial+combine path. */
static int q8_0_banked_mma_selftest_one(
        uint32_t in_dim, uint32_t n_tok, uint32_t out_dim, uint32_t n_bank) {
    const uint32_t blocks = in_dim / 32u;
    const uint64_t w_bytes = (uint64_t)n_bank * out_dim * blocks * 34u;
    const uint64_t rows = (uint64_t)n_tok * n_bank;
    const uint64_t x_bytes = rows * in_dim * sizeof(float);
    const uint64_t o_bytes = rows * out_dim * sizeof(float);

    unsigned char *w = (unsigned char *)malloc(w_bytes);
    float *x = (float *)malloc(x_bytes);
    float *out_ref = (float *)malloc(o_bytes);
    float *out_mma = (float *)malloc(o_bytes);
    for (uint64_t b = 0; b < w_bytes / 34u; b++) {
        unsigned char *blk = w + b * 34u;
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    for (uint64_t i = 0; i < rows * in_dim; i++) x[i] = gqa_test_randf();

    void *w_dev = NULL, *x_dev = NULL, *oa_dev = NULL, *ob_dev = NULL;
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&oa_dev, o_bytes), "oa alloc") &&
             cuda_ok(cudaMalloc(&ob_dev, o_bytes), "ob alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "w h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "x h2d") &&
             ig_preq_scratch_reserve((uint64_t)rows * in_dim +
                                     (uint64_t)rows * out_dim * 4u + 64u) &&
             ig_q8_0_matmul_banked_impl(ob_dev, w_dev, x_dev, in_dim, out_dim,
                                        n_bank, n_tok, 1);
    if (ok) {
        for (uint32_t t = 0; t < n_tok && ok; t++)
            for (uint32_t g = 0; g < n_bank && ok; g++) {
                uint64_t j = (uint64_t)t * n_bank + g;
                ok = ig_q8_0_matmul(
                        (char *)oa_dev + j * out_dim * sizeof(float),
                        (const char *)w_dev + (uint64_t)g * out_dim * blocks * 34u,
                        (const char *)x_dev + j * in_dim * sizeof(float),
                        in_dim, out_dim, 1);
            }
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync") &&
         cuda_ok(cudaMemcpy(out_ref, oa_dev, o_bytes, cudaMemcpyDeviceToHost), "oa d2h") &&
         cuda_ok(cudaMemcpy(out_mma, ob_dev, o_bytes, cudaMemcpyDeviceToHost), "ob d2h");
    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < rows * out_dim; i++) {
            float d = fabsf(out_mma[i] - out_ref[i]);
            if (d > maxd) maxd = d;
            float a = fabsf(out_ref[i]);
            if (a > maxref) maxref = a;
        }
        ok = maxd <= 1e-3f * (maxref > 1.0f ? maxref : 1.0f);
    }
    fprintf(stderr,
            "q8_0-banked-mma-selftest in_dim=%u n_tok=%u out_dim=%u n_bank=%u: %s "
            "(max abs diff %.2e, max |ref| %.2e)\n",
            in_dim, n_tok, out_dim, n_bank, ok ? "PASS" : "FAIL",
            (double)maxd, (double)maxref);
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (oa_dev) cudaFree(oa_dev);
    if (ob_dev) cudaFree(ob_dev);
    free(w); free(x); free(out_ref); free(out_mma);
    return ok;
}

/* Stage-2 P4e3 (IG_DENSE_NMERGE): defined next to the seg2 entries at the
 * tail of this file; declared here so the q8_0 gate covers the merged form. */
static int q8_0_nmerge_selftest_one(uint32_t in_dim, uint32_t n0, uint32_t n1);
/* Stage-2 round-5 D5 step 1 (IG_DENSE_T1_SEG2): the three-segment t == 1 merge
 * of the two dense calls that share one activation row; covers the
 * merged-vs-separate bitwise claim and the loud refusals. */
static int q8_0_nmerge_seg3_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n2);
/* The armed lane's aggregate gate (the three production shapes); defined next
 * to the per-case gate at the tail, called from `ig_q8_0_matmul_selftest` and
 * exported for the engine's once-per-process armed-lane gate. */
extern "C" int ig_q8_0_nmerge_seg3_selftest(void);
/* Stage-2 W3 (IG_NMERGE_T8): multi-row twin, defined next to the seg2 rows
 * entries; covers the merged-vs-separate bitwise claim at t > 1. */
static int q8_0_nmerge_rows_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok);
/* Stage-2 W4 (IG_HEAD_CUT2): the one-weight-read M=3..=8 head GEMM must be
 * bit-identical to the shipped `matmul_q8_0_preqn` launch it replaces; defined
 * next to the preq8 entry at the tail of this file. */
static int q8_0_preq8_selftest_one(uint32_t in_dim, uint32_t n_tok, uint32_t out_dim);
/* Decode lever B (IG_HEAD_PREQ8_REPACK, default off): the repacked-plane head
 * GEMM with a multi-stage cp.async load path must be bitwise identical to the
 * shipped preq8 launch and to preqn, and its plane emit must round-trip every
 * block. Defined in cuda/q8_preq8_repack.cuh, included at the tail. */
extern "C" int ig_q8_0_preq8_repack_selftest(void);
/* Stage-2 W3b (IG_NMERGE_T8_PREQ): the merged pair on the preq8 body must be
 * bitwise identical to the two separate per-segment launches (preqn and
 * preq8); defined next to the merged rows8 entries at the tail. */
static int q8_0_nmerge_rows8_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok);

/* Stage-2 W5-L5 (IG_GEMV_FAST=2): the dispatch predicate must admit exactly
 * the sites the probe bills as throughput-bound and refuse the latency-bound
 * ones. Host-only, no GPU state: the same truth table runs CPU-only in
 * cuda/ig_gemv_fast_shape_test.cpp, this copy keeps a lease's
 * `cargo test -p ig-kernels` run covering the dispatch shape gate too. */
static int ig_gemv_fast_shape_selftest(void) {
    static const struct {
        uint32_t in_dim, out_dim, n_bank;
        int big;
    } cases[] = {
        /* Big-K class: mode 2 admits. */
        {1024, 32768, 1, 1},  /* q_b (K=1024 = one whole staged chunk) */
        {1024, 8192, 1, 1},   /* indexer q_b */
        {8192, 4096, 1, 1},   /* attn_output_b */
        {4096, 2048, 1, 1},   /* shexp gate/up, compressor ratio 128 */
        {2048, 4096, 1, 1},   /* shexp down */
        {4096, 129280, 1, 1}, /* lm_head */
        {4096, 1024, 8, 1},   /* o-projection banked: 8192 rows across banks */
        /* Latency-bound: mode 2 keeps the reference kernel. */
        {4096, 1024, 1, 0},   /* q_a, compressor ratio 4 */
        {4096, 512, 1, 0},    /* kv_a */
        {4096, 256, 1, 0},    /* indexer kv / scale */
        {4096, 64, 1, 0},     /* indexer proj */
        {1280, 96, 1, 0},     /* 40 blocks, small */
    };
    int ok = 1;
    const size_t n = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n; i++) {
        const uint64_t blocks = cases[i].in_dim / 32u;
        const uint64_t rows = (uint64_t)cases[i].out_dim * cases[i].n_bank;
        const int all = ig_gemv_fast_shape_ok(
                DS_GEMV_FAST_ALL, cases[i].in_dim, rows, blocks, 1);
        const int big = ig_gemv_fast_shape_ok(
                DS_GEMV_FAST_BIG, cases[i].in_dim, rows, blocks, 1);
        if (!all || big != cases[i].big) {
            fprintf(stderr,
                    "q8_0-gemv-fast-envelope: FAIL %ux%u x%u rows=%llu all=%d big=%d want_big=%d\n",
                    cases[i].in_dim, cases[i].out_dim, cases[i].n_bank,
                    (unsigned long long)rows, all, big, cases[i].big);
            ok = 0;
        }
    }
    /* Mode 0 (and any value outside the enum) never admits; the base envelope
     * bounds stay: blocks 0 / >256 / not a multiple of 8 and an unaligned
     * weight base all refuse in both modes. */
    if (ig_gemv_fast_shape_ok(DS_GEMV_FAST_OFF, 1024, 32768, 32, 1)) {
        fprintf(stderr, "q8_0-gemv-fast-envelope: FAIL mode 0 admitted a big site\n");
        ok = 0;
    }
    if (ig_gemv_fast_shape_ok(3, 1024, 32768, 32, 1)) {
        fprintf(stderr, "q8_0-gemv-fast-envelope: FAIL mode 3 admitted a big site\n");
        ok = 0;
    }
    if (ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 1024, 32768, 32, 0) ||
        ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 1024, 32768, 32, 0)) {
        fprintf(stderr, "q8_0-gemv-fast-envelope: FAIL unaligned base admitted\n");
        ok = 0;
    }
    if (ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 8448, 4096, 264, 1) ||
        ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 0, 4096, 0, 1)) {
        fprintf(stderr, "q8_0-gemv-fast-envelope: FAIL base envelope bound\n");
        ok = 0;
    }
    /* Boundaries: K 768 (< one staged chunk) and 2047 rows refuse in mode 2,
     * K 1024 / 2048 rows admit; mode 1 still takes K 768 (frozen W5-L4). */
    if (ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 768, 8192, 24, 1) ||
        ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 4096, 2047, 128, 1) ||
        !ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 1024, 2048, 32, 1) ||
        !ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 768, 8192, 24, 1)) {
        fprintf(stderr, "q8_0-gemv-fast-envelope: FAIL big-class boundary\n");
        ok = 0;
    }
    fprintf(stderr, "q8_0-gemv-fast-envelope: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* Stage-2 W5-L4 (IG_GEMV_FAST=1): the coalesced-staging t==1 GEMV must be
 * BITWISE identical to the reference warp8 GEMV it replaces (same lane->block
 * map, per-lane ascending-K accumulation and warp reduction tree; only the
 * load instructions differ). Byte-compares the two launches at the production
 * projection shapes, a narrow out_dim (8-CTA grid), a partial trailing chunk
 * (in_dim 1280 -> 40 blocks) and the banked o-projection slice form
 * (n_bank > 1 -> grid.y slices with per-bank strides). */
static int q8_0_gemv_fast_selftest_one(uint32_t in_dim, uint32_t out_dim, uint32_t n_bank) {
    const uint32_t blocks = in_dim / 32u;
    const uint32_t slices = n_bank == 0 ? 1u : n_bank;
    const uint64_t w_blocks = (uint64_t)slices * out_dim * blocks;
    const uint64_t w_bytes = w_blocks * sizeof(q8_0_block);
    q8_0_block *w = (q8_0_block *)malloc(w_bytes);
    float *x = (float *)malloc((uint64_t)slices * in_dim * sizeof(float));
    if (!w || !x) {
        free(w);
        free(x);
        return 0;
    }
    uint32_t rng = 12345u;
    for (uint64_t i = 0; i < w_blocks; i++) {
        rng = rng * 1664525u + 1013904223u;
        w[i].scale_f16 = f32_to_f16_bits(1e-3f + (float)((rng >> 8) & 0xFFu) * 1e-4f);
        for (int k = 0; k < 32; k++) {
            rng = rng * 1664525u + 1013904223u;
            w[i].q[k] = (int8_t)((int)((rng >> 16) & 0xFFu) - 128);
        }
    }
    for (uint64_t i = 0; i < (uint64_t)slices * in_dim; i++) x[i] = gqa_test_randf();
    const uint64_t x_bytes = (uint64_t)slices * in_dim * sizeof(float);
    const uint64_t q_bytes = (uint64_t)slices * blocks * 32u;
    const uint64_t s_bytes = (uint64_t)slices * blocks * sizeof(float);
    const uint64_t o_bytes = (uint64_t)slices * out_dim * sizeof(float);
    void *w_dev = NULL, *x_dev = NULL, *q_dev = NULL, *s_dev = NULL;
    void *ref_dev = NULL, *fast_dev = NULL;
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&q_dev, q_bytes), "q alloc") &&
             cuda_ok(cudaMalloc(&s_dev, s_bytes), "s alloc") &&
             cuda_ok(cudaMalloc(&ref_dev, o_bytes), "ref alloc") &&
             cuda_ok(cudaMalloc(&fast_dev, o_bytes), "fast alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "w h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "x h2d");
    if (ok) {
        dim3 qgrid((unsigned)blocks, (unsigned)slices, 1);
        quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
                (int8_t *)q_dev, (float *)s_dev, (const float *)x_dev, in_dim, blocks);
        for (uint32_t sl = 0; sl < slices; sl++) {
            matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                    (float *)ref_dev + (uint64_t)sl * out_dim,
                    (const unsigned char *)w_dev + (uint64_t)sl * out_dim * blocks * 34u,
                    (const int8_t *)q_dev + (uint64_t)sl * blocks * 32u,
                    (const float *)s_dev + (uint64_t)sl * blocks,
                    in_dim, out_dim, blocks);
        }
        dim3 grid((out_dim + 7u) / 8u, slices, 1);
        matmul_q8_0_preq_gemv_fast_kernel<<<grid, 256>>>(
                (float *)fast_dev, (const unsigned char *)w_dev,
                (const int8_t *)q_dev, (const float *)s_dev,
                out_dim, blocks, (uint64_t)out_dim * blocks * 34u, blocks);
        ok = cuda_ok(cudaGetLastError(), "gemv fast selftest launch") &&
             cuda_ok(cudaDeviceSynchronize(), "gemv fast selftest sync");
    }
    if (ok) {
        float *ra = (float *)malloc(o_bytes);
        float *rb = (float *)malloc(o_bytes);
        ok = ra && rb &&
             cuda_ok(cudaMemcpy(ra, ref_dev, o_bytes, cudaMemcpyDeviceToHost), "ref d2h") &&
             cuda_ok(cudaMemcpy(rb, fast_dev, o_bytes, cudaMemcpyDeviceToHost), "fast d2h") &&
             memcmp(ra, rb, o_bytes) == 0;
        free(ra);
        free(rb);
    }
    fprintf(stderr, "q8_0-gemv-fast-selftest in_dim=%u out_dim=%u slices=%u: %s\n",
            in_dim, out_dim, slices, ok ? "PASS (bitwise)" : "FAIL");
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (q_dev) cudaFree(q_dev);
    if (s_dev) cudaFree(s_dev);
    if (ref_dev) cudaFree(ref_dev);
    if (fast_dev) cudaFree(fast_dev);
    free(w);
    free(x);
    return ok;
}

static int ig_q8_0_gemv_fast_selftest(void) {
    /* W5-L5: the dispatch shape gate first (host-only truth table), then the
     * bitwise kernel comparison at the admitted shapes (plus the small ones the
     * =1 arm still routes here) and the envelope edges. */
    return ig_gemv_fast_shape_selftest() &&
           q8_0_gemv_fast_selftest_one(4096, 1024, 1) &&   /* q_a / compressor width */
           q8_0_gemv_fast_selftest_one(1024, 32768, 1) &&  /* q_b (K=1024, one chunk) */
           q8_0_gemv_fast_selftest_one(8192, 4096, 1) &&   /* attn_output K=8192 */
           q8_0_gemv_fast_selftest_one(2048, 4096, 1) &&   /* shexp down */
           q8_0_gemv_fast_selftest_one(4096, 2048, 1) &&   /* shexp gate/up, comp c128 */
           q8_0_gemv_fast_selftest_one(1024, 8192, 1) &&   /* indexer q_b */
           q8_0_gemv_fast_selftest_one(4096, 64, 1) &&     /* indexer proj, 8-CTA grid */
           q8_0_gemv_fast_selftest_one(1280, 96, 1) &&     /* 40 blocks: trailing partial chunk */
           q8_0_gemv_fast_selftest_one(4096, 1024, 8);     /* o-projection banked slices */
}

extern "C" int ig_q8_0_matmul_selftest(void) {
    return q8_0_matmul_selftest_one(4256, 9, 512) &&
           q8_0_matmul_selftest_one(4256, 19, 512) &&
           q8_0_matmul_selftest_one(4256, 40, 512) &&
           q8_0_matmul_selftest_one(4096, 1, 512) &&
           q8_0_matmul_selftest_one(4256, 1, 512) &&
           /* (4096, 2): blocks%8==0 routes to the v7b cross-word dp4a
            * GEMV, which is unguarded by cc and had no coverage */
           q8_0_matmul_selftest_one(4096, 2, 512) &&
           q8_0_matmul_selftest_one(4256, 2, 512) &&
           /* S13b-1 split-K mma narrow-out coverage: exact decode shapes
            * idx.proj 4096->64 (1 base block), kv/comp 4096->512 (8),
            * q_a 4096->1024 (16) at t=16 */
           q8_0_matmul_selftest_one(4096, 16, 64) &&
           q8_0_matmul_selftest_one(4096, 16, 512) &&
           q8_0_matmul_selftest_one(4096, 16, 1024) &&
           /* Stage-2 P4e3: the N-merged seg2 entry must be bitwise identical
            * to the two separate n_tok == 1 launches (production A1 split and
            * a split that is not a multiple of the 8-warp block). */
           q8_0_nmerge_selftest_one(4096, 1024, 512) &&
           q8_0_nmerge_selftest_one(4096, 13, 7) &&
           /* Stage-2 round-5 D5 step 1 (IG_DENSE_T1_SEG2): the three-segment
            * t == 1 merge of the compressor fused projection (2048 rows on the
            * CSA layers) with the indexer kv_w|gate_w pair (256 + 256 rows)
            * must be byte-identical to the separate launches, and the seg2
            * entry the pair runs today must agree with the merged segment; a
            * split off the 8-warp block and the envelope edge are covered too.
            */
           ig_q8_0_nmerge_seg3_selftest() &&
           /* Stage-2 W3 (IG_NMERGE_T8): the multi-row merged entry must be
            * bitwise identical to the reference warp8/tiled launches at the
            * production pairs (q_a+kv 1024+512, gate+up 2048+2048), a split
            * that is not a multiple of the 8-warp block, and t=2/t=8/t=16. */
           q8_0_nmerge_rows_selftest_one(4096, 1024, 512, 8) &&
           q8_0_nmerge_rows_selftest_one(4096, 2048, 2048, 8) &&
           q8_0_nmerge_rows_selftest_one(4096, 13, 7, 8) &&
           q8_0_nmerge_rows_selftest_one(4096, 1024, 512, 2) &&
           q8_0_nmerge_rows_selftest_one(4096, 1024, 512, 16) &&
           /* Stage-2 W4 (IG_HEAD_CUT2): the one-weight-read M-row head GEMM
            * is bit-identical to `matmul_q8_0_preqn` at the production head
            * shape (4096 -> 129280 class, 3..=8 rows), a partial 133-block
            * slab (in_dim 4256) and an out_dim not divisible by 8 (partial
            * warp row). */
           q8_0_preq8_selftest_one(4096, 3, 512) &&
           q8_0_preq8_selftest_one(4096, 5, 512) &&
           q8_0_preq8_selftest_one(4096, 8, 512) &&
           q8_0_preq8_selftest_one(4256, 8, 100) &&
           /* Decode lever B (IG_HEAD_PREQ8_REPACK): the split-plane head GEMM
            * with the cp.async staging is bit-identical to both shipped
            * launches at the head shape, at a partial stage (K=4352 -> 136
            * blocks) and at a partial warp row, and its emit is audited
            * (byte multiset + per-block (d, qs) bijection). */
           ig_q8_0_preq8_repack_selftest() &&
           /* Stage-2 W3b (IG_NMERGE_T8_PREQ): the merged pair on the preq8
            * body at the production splits (q_a+kv 1024+512, gate+up
            * 2048+2048), a split that is not a multiple of the 8-warp block,
            * and both ends of the 3..=8 row scope. */
           q8_0_nmerge_rows8_selftest_one(4096, 1024, 512, 8) &&
           q8_0_nmerge_rows8_selftest_one(4096, 2048, 2048, 8) &&
           q8_0_nmerge_rows8_selftest_one(4096, 13, 7, 8) &&
           q8_0_nmerge_rows8_selftest_one(4096, 1024, 512, 3) &&
           q8_0_banked_selftest_one(1) &&
           q8_0_banked_selftest_one(5) &&
           q8_0_banked_selftest_one(16) &&
           /* S13b-0/③ opt-in banked mma vs the per-(token,bank) warp8
            * golden: production oproj slab 4096->1024 x8 banks @t=16/32,
            * partial row tile, and undersized base grids (sk=8/16) that
            * exercise the banked partial+combine path */
           q8_0_banked_mma_selftest_one(4096, 16, 1024, 8) &&
           q8_0_banked_mma_selftest_one(4096, 32, 1024, 8) &&
           q8_0_banked_mma_selftest_one(1088, 16, 96, 8) &&
           q8_0_banked_mma_selftest_one(1024, 16, 64, 8) &&
           /* Stage-2 W5-L4 (IG_GEMV_FAST): the coalesced-staging GEMV must be
            * bitwise identical to the reference warp8 GEMV at the production
            * shapes, a partial chunk, a narrow out_dim and the banked slices. */
           ig_q8_0_gemv_fast_selftest();
}

/* ---- sigmoid router + top-k select ------------------------------------
 * Warp-per-token select, derived from ds4's glm_router_select_kernel (the
 * Hy3 router mirrors GLM: probs = sigmoid(logits), selection score =
 * prob + bias, route weights = selected probs normalized * scale).
 * ds contract: bias is an explicit device pointer, not a model-map
 * offset. n_expert <= 512 (templated register tiling), k_used <= n_expert. */

__device__ __forceinline__ static float router_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

/* mode 3 (dsv4, N1-S4d): probs = sqrt(softplus(logits)). Same
 * branch-stable form as the host reference (dsv4.rs softplus_stable),
 * so the device/host deltas stay confined to expf/log1pf ULP noise. */
__device__ __forceinline__ static float router_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ static bool router_better(
        float av, uint32_t ai, float bv, uint32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

/* softmax_mode 1 (qwen3moe): softmax(logits) then renormalize over the
 * selected k is algebraically softmax over just the selected logits, and
 * softmax is monotonic so top-k by prob == top-k by logit. So: select on
 * raw logits, then exp-normalize the k winners.
 *
 * softmax_mode 2 (inkling sink): the gate matmul emits n_expert routed
 * logits + n_shexp shared-expert logits per token. Selection = mode-0
 * (sigmoid + bias) over the routed rows only; weights = softmax of
 * logsigmoid over [k winners' raw logits ++ shared logits] * scale, and
 * the shared experts append as always-selected slots k_used..k_used+n_shexp
 * with ids n_expert+s (their gammas ride the same weights array). */
template <uint32_t J>
__global__ static void router_select_kernel(
        int32_t *selected,         /* [n_tok][k_used(+n_shexp)] */
        float *weights,            /* [n_tok][k_used(+n_shexp)] */
        const float *logits,       /* [n_tok][n_expert(+n_shexp)] */
        const float *bias,         /* [n_expert] */
        uint32_t n_expert,
        uint32_t k_used,
        float weight_scale,
        uint32_t n_tok,
        uint32_t softmax_mode,
        uint32_t n_shexp) {        /* mode 2 only; 0 otherwise */
    const uint32_t lane = threadIdx.x;
    const uint32_t token = blockIdx.x * blockDim.y + threadIdx.y;
    if (token >= n_tok || lane >= 32u) return;

    const uint32_t sink = softmax_mode == 2u ? n_shexp : 0u;
    const uint32_t n_logit = n_expert + sink;
    const uint32_t n_slot = k_used + sink;
    const float *log = logits + (uint64_t)token * n_logit;
    int32_t *sel = selected + (uint64_t)token * n_slot;
    float *w = weights + (uint64_t)token * n_slot;

    float local_prob[J];
    float local_score[J];
    #pragma unroll
    for (uint32_t j = 0; j < J; j++) {
        const uint32_t e = lane + j * 32u;
        if (e < n_expert) {
            const float raw = log[e];
            const float p = softmax_mode == 1u ? raw
                          : softmax_mode == 3u ? sqrtf(router_softplus(raw))
                          : router_sigmoid(raw);
            /* mode 2 weights use the raw winner logit, not its sigmoid */
            local_prob[j] = softmax_mode == 2u ? raw : p;
            local_score[j] = p + bias[e];
        } else {
            local_prob[j] = 0.0f;
            local_score[j] = -INFINITY;
        }
    }
    __syncwarp();

    float sum = 0.0f;
    for (uint32_t k = 0; k < k_used; k++) {
        float best_score = -INFINITY;
        float best_prob = 0.0f;
        uint32_t best_idx = UINT32_MAX;
        #pragma unroll
        for (uint32_t j = 0; j < J; j++) {
            const uint32_t e = lane + j * 32u;
            if (router_better(local_score[j], e, best_score, best_idx)) {
                best_score = local_score[j];
                best_prob = local_prob[j];
                best_idx = e;
            }
        }
        #pragma unroll
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            const float other_score = __shfl_xor_sync(0xffffffffu, best_score, mask);
            const float other_prob = __shfl_xor_sync(0xffffffffu, best_prob, mask);
            const uint32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, mask);
            if (router_better(other_score, other_idx, best_score, best_idx)) {
                best_score = other_score;
                best_prob = other_prob;
                best_idx = other_idx;
            }
        }
        #pragma unroll
        for (uint32_t j = 0; j < J; j++) {
            if (lane + j * 32u == best_idx) local_score[j] = -INFINITY;
        }
        if (lane == 0) {
            sel[k] = (int32_t)best_idx;
            w[k] = best_prob;
        }
        sum += best_prob;
    }

    if (lane == 0) {
        if (softmax_mode == 2u) {
            /* append the always-on shared experts, then weight everyone by
             * softmax(logsigmoid(raw logit)) * scale (logsigmoid(x) =
             * -softplus(-x); softmax input <= 0, plain exp-sum is safe) */
            for (uint32_t s = 0; s < sink; s++) {
                sel[k_used + s] = (int32_t)(n_expert + s);
                w[k_used + s] = log[n_expert + s];
            }
            float m = -INFINITY;
            for (uint32_t k = 0; k < n_slot; k++) {
                const float x = w[k];
                w[k] = x < 0.0f ? x - log1pf(expf(x)) : -log1pf(expf(-x));
                m = fmaxf(m, w[k]);
            }
            float es = 0.0f;
            for (uint32_t k = 0; k < n_slot; k++) {
                w[k] = expf(w[k] - m);
                es += w[k];
            }
            for (uint32_t k = 0; k < n_slot; k++) w[k] = w[k] / es * weight_scale;
        } else if (softmax_mode == 1u) {
            float m = -INFINITY;
            for (uint32_t k = 0; k < k_used; k++) m = fmaxf(m, w[k]);
            float es = 0.0f;
            for (uint32_t k = 0; k < k_used; k++) {
                w[k] = expf(w[k] - m);
                es += w[k];
            }
            for (uint32_t k = 0; k < k_used; k++) w[k] = w[k] / es * weight_scale;
        } else {
            sum = fmaxf(sum, 6.103515625e-5f);
            for (uint32_t k = 0; k < k_used; k++) w[k] = w[k] / sum * weight_scale;
        }
    }
}

extern "C" int ig_router_select(
        void *selected_dev,        /* int32 [n_tok][k_used(+n_shexp)] */
        void *weights_dev,         /* f32   [n_tok][k_used(+n_shexp)] */
        const void *logits_dev,    /* f32   [n_tok][n_expert(+n_shexp)] */
        const void *bias_dev,      /* f32   [n_expert] */
        uint32_t n_expert,
        uint32_t k_used,
        float weight_scale,
        uint32_t n_tok,
        uint32_t softmax_mode,
        uint32_t n_shexp) {
    if (n_expert == 0 || k_used == 0 || k_used > n_expert || n_tok == 0 ||
        (softmax_mode != 2u && n_shexp != 0) ||
        softmax_mode > 3u ||
        n_expert + (softmax_mode == 2u ? n_shexp : 0u) > 1024u) {
        return 0;
    }
    dim3 block(32, 4, 1);
    const uint32_t n_route = n_expert + (softmax_mode == 2u ? n_shexp : 0u);
    /* J = per-lane slots, so the warp covers J*32 experts. kimi-k3 routes
     * 896 of them, past what J=16 holds. */
    if (n_route > 512u) {
        router_select_kernel<32><<<(n_tok + 3u) / 4u, block>>>(
                (int32_t *)selected_dev, (float *)weights_dev,
                (const float *)logits_dev, (const float *)bias_dev,
                n_expert, k_used, weight_scale, n_tok, softmax_mode, n_shexp);
        return cuda_ok(cudaGetLastError(), "router select launch");
    }
    if (n_expert > 256u || (softmax_mode == 2u && n_expert + n_shexp > 256u)) {
        router_select_kernel<16><<<(n_tok + 3u) / 4u, block>>>(
                (int32_t *)selected_dev, (float *)weights_dev,
                (const float *)logits_dev, (const float *)bias_dev,
                n_expert, k_used, weight_scale, n_tok, softmax_mode, n_shexp);
        return cuda_ok(cudaGetLastError(), "router select launch");
    }
    router_select_kernel<8><<<(n_tok + 3u) / 4u, block>>>(
            (int32_t *)selected_dev, (float *)weights_dev,
            (const float *)logits_dev, (const float *)bias_dev,
            n_expert, k_used, weight_scale, n_tok, softmax_mode, n_shexp);
    return cuda_ok(cudaGetLastError(), "router select launch");
}

/* ---- E: SGLang hash_topk (K1 domain-E port) -----------------------------
 * Ported from sglang kernels/jit/csrc/deepseek_v4/hash_topk.cuh
 * (moe_hash_topk_fused, PR #36684 v2). Warp per token: look the token's
 * expert ids up in the tid2eid table, score them with sqrt(softplus)
 * over the router logits, butterfly-reduce the sum across the warp,
 * normalize. Adaptations from upstream (everything else verbatim):
 *  - POD FFI replaces the tvm-ffi TensorMatcher/LaunchKernel host side
 *  - PDL template parameter dropped (kUsePDL=false form)
 *  - input_id int64 -> int32 (ds token ids < 2^31)
 *  - numerical contract aligned with ds's host route(): sum floor
 *    (ROUTER_FLOOR, same 2^-14 the mode-3 branch clamps to) and a
 *    weight_scale multiply on the output weights
 *  - shared-expert fused columns dropped: ds runs shexp as its own
 *    matmul (dsv4_ffn_half_dev), the fused lane writes are dead code
 *    here - num_shared_experts stays a host-side concept (0 at this
 *    call site).
 */
struct DsHashTopKParams {
    const float * __restrict__ router_logits;   /* [n_tok x n_expert] */
    const int32_t * __restrict__ input_id;      /* [n_tok] */
    const int32_t * __restrict__ tid2eid;       /* [vocab x topk] */
    int32_t * __restrict__ topk_ids;            /* [n_tok x topk] */
    float * __restrict__ topk_weights;          /* [n_tok x topk] */
    uint32_t num_tokens;
    uint32_t topk;
    uint32_t num_routed_experts;
    float sum_floor;
    float weight_scale;
};

static __device__ __forceinline__ float ig_act_sqrt_softplus(float x) {
    const float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    return sqrtf(softplus);
}

__global__ static void ig_hash_topk_kernel(const DsHashTopKParams p) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t warp_id = tid / 32u;
    const uint32_t lane_id = tid % 32u;
    if (warp_id >= p.num_tokens) return;
    /* we can safely prefetch the token id */
    const int32_t token_id = p.input_id[warp_id];

    float routed_weight = 0.0f;
    int32_t expert_id = 0;
    if (lane_id < p.topk) {
        expert_id = p.tid2eid[(uint64_t)token_id * p.topk + lane_id];
        routed_weight = ig_act_sqrt_softplus(
                p.router_logits[(uint64_t)warp_id * p.num_routed_experts + expert_id]);
    }

    /* butterfly warp sum (upstream device::warp::reduce_sum) - into a
     * SEPARATE accumulator: upstream keeps routed_weight as the numerator
     * (weight = routed_weight / routed_sum). An in-place reduce leaves the
     * sum in the numerator, so every weight degenerates to sum/sum == 1.0
     * (the 8.33e-01 = 1 - 1/6 selftest signature on B200). */
    float routed_sum = routed_weight;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        routed_sum += __shfl_xor_sync(0xFFFFFFFFu, routed_sum, mask);

    if (lane_id < p.topk) {
        const float sum = fmaxf(routed_sum, p.sum_floor);
        const uint64_t out = (uint64_t)warp_id * p.topk + lane_id;
        p.topk_ids[out] = expert_id;
        p.topk_weights[out] = routed_weight / sum * p.weight_scale;
    }
}

extern "C" int ig_hash_topk(
        void *selected_dev,       /* int32 [n_tok x topk] */
        void *weights_dev,        /* f32   [n_tok x topk] */
        const void *logits_dev,   /* f32   [n_tok x n_expert] */
        const void *tokens_dev,   /* int32 [n_tok] */
        const void *tid2eid_dev,  /* int32 [vocab x topk] */
        uint32_t n_tok,
        uint32_t topk,
        uint32_t n_expert,
        float weight_scale) {
    if (n_tok == 0 || topk == 0 || topk > 32u || n_expert == 0 ||
        tid2eid_dev == NULL || logits_dev == NULL || tokens_dev == NULL) {
        return 0;
    }
    DsHashTopKParams p = {
        (const float *)logits_dev, (const int32_t *)tokens_dev,
        (const int32_t *)tid2eid_dev, (int32_t *)selected_dev, (float *)weights_dev,
        n_tok, topk, n_expert,
        6.103515625e-5f, /* ROUTER_FLOOR, matches host route()/mode-3 clamp */
        weight_scale,
    };
    const uint32_t block = 128u; /* upstream kBlockSize */
    const uint32_t warps = block / 32u;
    const uint32_t grid = (n_tok + warps - 1u) / warps;
    ig_hash_topk_kernel<<<grid, block>>>(p);
    return cuda_ok(cudaGetLastError(), "hash topk launch");
}

/* CPU-reference selftest across Hy3-like and GLM-like shapes. The softmax
 * reference is the llama.cpp order (full softmax over ALL experts, top-k,
 * renormalize the selected) - deliberately NOT the kernel's select-on-
 * logits algebra, so this also proves the equivalence the kernel relies on.
 * mode 3 (N1-S4d) references the dsv4 host route(): sqrt(softplus(logit)),
 * biased top-k, floor-renormalized winners * scale. The reference runs
 * glibc expf/log1pf while the kernel runs CUDA's, so a rare top-k boundary
 * flip is the documented ULP class - counted, tolerated up to 0.5%, and
 * reported (the engine's IG_ROUTE_CHECK lane measures the real-model rate). */
static float router_softplus_ref(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static int router_selftest_one(uint32_t n_expert, uint32_t k_used,
                               float scale, uint32_t n_tok, uint32_t mode) {
    float *logits = (float *)malloc((uint64_t)n_tok * n_expert * sizeof(float));
    float *bias = (float *)malloc((uint64_t)n_expert * sizeof(float));
    int32_t *sel_ref = (int32_t *)malloc((uint64_t)n_tok * k_used * sizeof(int32_t));
    float *w_ref = (float *)malloc((uint64_t)n_tok * k_used * sizeof(float));
    int32_t *sel_gpu = (int32_t *)malloc((uint64_t)n_tok * k_used * sizeof(int32_t));
    float *w_gpu = (float *)malloc((uint64_t)n_tok * k_used * sizeof(float));

    for (uint64_t i = 0; i < (uint64_t)n_tok * n_expert; i++)
        logits[i] = gqa_test_randf() * 4.0f;
    for (uint32_t e = 0; e < n_expert; e++)
        bias[e] = mode == 1 ? 0.0f : gqa_test_randf();

    /* heap, not stack: these were fixed [512] arrays, which n_expert 896
     * (kimi-k3) walked straight past - the resulting "kernel mismatch"
     * was the reference corrupting its own frame. */
    float *prob = (float *)malloc((uint64_t)n_expert * sizeof(float));
    float *score = (float *)malloc((uint64_t)n_expert * sizeof(float));
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *log = logits + (uint64_t)t * n_expert;
        float lmax = -INFINITY, lsum = 0.0f;
        if (mode == 1) {
            for (uint32_t e = 0; e < n_expert; e++) lmax = fmaxf(lmax, log[e]);
            for (uint32_t e = 0; e < n_expert; e++) lsum += expf(log[e] - lmax);
        }
        for (uint32_t e = 0; e < n_expert; e++) {
            prob[e] = mode == 1 ? expf(log[e] - lmax) / lsum
                     : mode == 3 ? sqrtf(router_softplus_ref(log[e]))
                     : 1.0f / (1.0f + expf(-log[e]));
            score[e] = prob[e] + bias[e];
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < k_used; k++) {
            uint32_t best = UINT32_MAX;
            for (uint32_t e = 0; e < n_expert; e++) {
                if (best == UINT32_MAX || score[e] > score[best]) best = e;
            }
            sel_ref[(uint64_t)t * k_used + k] = (int32_t)best;
            w_ref[(uint64_t)t * k_used + k] = prob[best];
            sum += prob[best];
            score[best] = -INFINITY;
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        for (uint32_t k = 0; k < k_used; k++)
            w_ref[(uint64_t)t * k_used + k] =
                w_ref[(uint64_t)t * k_used + k] / sum * scale;
    }

    void *log_dev = NULL, *bias_dev = NULL, *sel_dev = NULL, *w_dev = NULL;
    const uint64_t log_bytes = (uint64_t)n_tok * n_expert * sizeof(float);
    const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
    const uint64_t sel_bytes = (uint64_t)n_tok * k_used * sizeof(int32_t);
    const uint64_t w_bytes = (uint64_t)n_tok * k_used * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&log_dev, log_bytes), "logits alloc") &&
             cuda_ok(cudaMalloc(&bias_dev, bias_bytes), "bias alloc") &&
             cuda_ok(cudaMalloc(&sel_dev, sel_bytes), "sel alloc") &&
             cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMemcpy(log_dev, logits, log_bytes, cudaMemcpyHostToDevice), "logits h2d") &&
             cuda_ok(cudaMemcpy(bias_dev, bias, bias_bytes, cudaMemcpyHostToDevice), "bias h2d") &&
             ig_router_select(sel_dev, w_dev, log_dev, bias_dev,
                                  n_expert, k_used, scale, n_tok, mode, 0) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(sel_gpu, sel_dev, sel_bytes, cudaMemcpyDeviceToHost), "sel d2h") &&
             cuda_ok(cudaMemcpy(w_gpu, w_dev, w_bytes, cudaMemcpyDeviceToHost), "w d2h");
    float maxd = 0.0f;
    uint32_t idx_mismatch = 0;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * k_used; i++) {
            if (sel_gpu[i] != sel_ref[i]) idx_mismatch++;
            float d = fabsf(w_gpu[i] - w_ref[i]);
            if (d > maxd) maxd = d;
        }
        /* mode 3: the glibc-vs-CUDA expf/log1pf ULP noise can flip a
         * near-tied top-k boundary; tolerate a 0.5% slot flip rate and
         * a slightly wider weight delta (the engine's IG_ROUTE_CHECK
         * lane quantifies the real-model rate). */
        const uint32_t flip_cap = (mode == 3u)
            ? (uint32_t)((uint64_t)n_tok * k_used * 5u / 1000u) : 0u;
        ok = idx_mismatch <= flip_cap && maxd <= (mode == 3u ? 2e-4f : 1e-5f);
    }
    fprintf(stderr,
            "router-selftest n_expert=%u k=%u mode=%u: %s (idx mismatches %u, max w diff %.2e)\n",
            n_expert, k_used, mode,
            ok ? "PASS" : "FAIL", idx_mismatch, (double)maxd);
    if (log_dev) cudaFree(log_dev);
    if (bias_dev) cudaFree(bias_dev);
    if (sel_dev) cudaFree(sel_dev);
    if (w_dev) cudaFree(w_dev);
    free(prob); free(score);
    free(logits); free(bias); free(sel_ref); free(w_ref); free(sel_gpu); free(w_gpu);
    return ok;
}

/* mode 2 (inkling sink): CPU reference mirrors the llama.cpp graph -
 * select top-k by sigmoid+bias over routed rows, weights = softmax of
 * logsigmoid over [k winners' raw logits ++ shared logits] * scale. */
static int router_sink_selftest_one(uint32_t n_expert, uint32_t k_used,
                                    uint32_t n_shexp, float scale,
                                    uint32_t n_tok) {
    const uint32_t n_logit = n_expert + n_shexp;
    const uint32_t n_slot = k_used + n_shexp;
    float *logits = (float *)malloc((uint64_t)n_tok * n_logit * sizeof(float));
    float *bias = (float *)malloc((uint64_t)n_expert * sizeof(float));
    int32_t *sel_ref = (int32_t *)malloc((uint64_t)n_tok * n_slot * sizeof(int32_t));
    float *w_ref = (float *)malloc((uint64_t)n_tok * n_slot * sizeof(float));
    int32_t *sel_gpu = (int32_t *)malloc((uint64_t)n_tok * n_slot * sizeof(int32_t));
    float *w_gpu = (float *)malloc((uint64_t)n_tok * n_slot * sizeof(float));

    for (uint64_t i = 0; i < (uint64_t)n_tok * n_logit; i++)
        logits[i] = gqa_test_randf() * 4.0f;
    for (uint32_t e = 0; e < n_expert; e++) bias[e] = gqa_test_randf();

    for (uint32_t t = 0; t < n_tok; t++) {
        const float *log = logits + (uint64_t)t * n_logit;
        float score[512];
        for (uint32_t e = 0; e < n_expert; e++)
            score[e] = 1.0f / (1.0f + expf(-log[e])) + bias[e];
        float raw[64];
        for (uint32_t k = 0; k < k_used; k++) {
            uint32_t best = UINT32_MAX;
            for (uint32_t e = 0; e < n_expert; e++) {
                if (best == UINT32_MAX || score[e] > score[best]) best = e;
            }
            sel_ref[(uint64_t)t * n_slot + k] = (int32_t)best;
            raw[k] = log[best];
            score[best] = -INFINITY;
        }
        for (uint32_t s = 0; s < n_shexp; s++) {
            sel_ref[(uint64_t)t * n_slot + k_used + s] = (int32_t)(n_expert + s);
            raw[k_used + s] = log[n_expert + s];
        }
        float m = -INFINITY, es = 0.0f;
        for (uint32_t k = 0; k < n_slot; k++) {
            /* logsigmoid via double log1p for a tight reference */
            raw[k] = (float)(-log1p(exp(-(double)raw[k])));
            m = fmaxf(m, raw[k]);
        }
        for (uint32_t k = 0; k < n_slot; k++) es += expf(raw[k] - m);
        for (uint32_t k = 0; k < n_slot; k++)
            w_ref[(uint64_t)t * n_slot + k] = expf(raw[k] - m) / es * scale;
    }

    void *log_dev = NULL, *bias_dev = NULL, *sel_dev = NULL, *w_dev = NULL;
    const uint64_t log_bytes = (uint64_t)n_tok * n_logit * sizeof(float);
    const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
    const uint64_t sel_bytes = (uint64_t)n_tok * n_slot * sizeof(int32_t);
    const uint64_t w_bytes = (uint64_t)n_tok * n_slot * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&log_dev, log_bytes), "logits alloc") &&
             cuda_ok(cudaMalloc(&bias_dev, bias_bytes), "bias alloc") &&
             cuda_ok(cudaMalloc(&sel_dev, sel_bytes), "sel alloc") &&
             cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMemcpy(log_dev, logits, log_bytes, cudaMemcpyHostToDevice), "logits h2d") &&
             cuda_ok(cudaMemcpy(bias_dev, bias, bias_bytes, cudaMemcpyHostToDevice), "bias h2d") &&
             ig_router_select(sel_dev, w_dev, log_dev, bias_dev,
                                  n_expert, k_used, scale, n_tok, 2, n_shexp) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(sel_gpu, sel_dev, sel_bytes, cudaMemcpyDeviceToHost), "sel d2h") &&
             cuda_ok(cudaMemcpy(w_gpu, w_dev, w_bytes, cudaMemcpyDeviceToHost), "w d2h");
    float maxd = 0.0f;
    uint32_t idx_mismatch = 0;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * n_slot; i++) {
            if (sel_gpu[i] != sel_ref[i]) idx_mismatch++;
            float d = fabsf(w_gpu[i] - w_ref[i]);
            if (d > maxd) maxd = d;
        }
        ok = idx_mismatch == 0 && maxd <= 1e-5f;
    }
    fprintf(stderr,
            "router-sink-selftest n_expert=%u k=%u shexp=%u: %s (idx mismatches %u, max w diff %.2e)\n",
            n_expert, k_used, n_shexp, ok ? "PASS" : "FAIL", idx_mismatch,
            (double)maxd);
    if (log_dev) cudaFree(log_dev);
    if (bias_dev) cudaFree(bias_dev);
    if (sel_dev) cudaFree(sel_dev);
    if (w_dev) cudaFree(w_dev);
    free(logits); free(bias); free(sel_ref); free(w_ref); free(sel_gpu); free(w_gpu);
    return ok;
}

extern "C" int ig_router_selftest(void) {
    /* Hy3-like (64 experts, top-8), GLM-like (256, top-8), odd token
     * count; qwen3moe-like softmax (128, top-8) + wide softmax (384);
     * inkling sink (256 routed + 2 shared, top-6); kimi-k3 (896, top-16,
     * the J=32 path) */
    return router_selftest_one(64, 8, 2.5f, 7, 0) &&
           router_selftest_one(256, 8, 1.0f, 5, 0) &&
           router_selftest_one(96, 6, 1.5f, 1, 0) &&
           router_selftest_one(128, 8, 1.0f, 6, 1) &&
           router_selftest_one(384, 8, 1.0f, 3, 1) &&
           router_selftest_one(896, 16, 1.0f, 3, 0) &&
           router_selftest_one(896, 16, 1.0f, 2, 1) &&
           /* N1-S4d dsv4 shapes: n_expert 256 / k 8, decode-width n_tok */
           router_selftest_one(256, 8, 1.0f, 1, 3) &&
           router_selftest_one(256, 8, 2.7f, 7, 3) &&
           router_selftest_one(64, 6, 1.5f, 15, 3) &&
           router_sink_selftest_one(256, 6, 2, 8.0f, 5) &&
           router_sink_selftest_one(64, 4, 1, 1.0f, 3);
}

/* hash_topk selftest: random tid2eid table + logits, CPU reference mirrors
 * the ds host route() hash branch (sqrt(softplus), table lookup, floor
 * renorm * scale). Table rows may repeat experts (upstream allows it);
 * ids compare exactly, weights to the usual ULP tolerance. */
static int hash_topk_selftest_one(uint32_t n_expert, uint32_t topk,
                                  uint32_t vocab, uint32_t n_tok,
                                  float scale) {
    float *logits = (float *)malloc((uint64_t)n_tok * n_expert * sizeof(float));
    int32_t *tid2eid = (int32_t *)malloc((uint64_t)vocab * topk * sizeof(int32_t));
    int32_t *toks = (int32_t *)malloc((uint64_t)n_tok * sizeof(int32_t));
    int32_t *sel_ref = (int32_t *)malloc((uint64_t)n_tok * topk * sizeof(int32_t));
    float *w_ref = (float *)malloc((uint64_t)n_tok * topk * sizeof(float));
    int32_t *sel_gpu = (int32_t *)malloc((uint64_t)n_tok * topk * sizeof(int32_t));
    float *w_gpu = (float *)malloc((uint64_t)n_tok * topk * sizeof(float));

    for (uint64_t i = 0; i < (uint64_t)n_tok * n_expert; i++)
        logits[i] = gqa_test_randf() * 4.0f;
    /* map randf [-1,1] -> [0,1] -> [0, n): a bare (int)(r*0.5f+0.5f)
     * truncates to 0 for every draw (the degenerate all-expert-0 table
     * that masked the reduce bug's distinct-expert paths on first run) */
    for (uint64_t i = 0; i < (uint64_t)vocab * topk; i++)
        tid2eid[i] = (int32_t)((gqa_test_randf() * 0.5f + 0.5f) * (float)n_expert) % (int32_t)n_expert;
    for (uint64_t i = 0; i < n_tok; i++)
        toks[i] = (int32_t)((gqa_test_randf() * 0.5f + 0.5f) * (float)vocab) % (int32_t)vocab;

    for (uint32_t t = 0; t < n_tok; t++) {
        const float *log = logits + (uint64_t)t * n_expert;
        const int32_t *row = tid2eid + (uint64_t)toks[t] * topk;
        float sum = 0.0f;
        for (uint32_t k = 0; k < topk; k++) {
            sel_ref[(uint64_t)t * topk + k] = row[k];
            w_ref[(uint64_t)t * topk + k] = sqrtf(router_softplus_ref(log[row[k]]));
            sum += w_ref[(uint64_t)t * topk + k];
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        for (uint32_t k = 0; k < topk; k++)
            w_ref[(uint64_t)t * topk + k] =
                w_ref[(uint64_t)t * topk + k] / sum * scale;
    }

    void *log_dev = NULL, *tab_dev = NULL, *tok_dev = NULL, *sel_dev = NULL, *w_dev = NULL;
    const uint64_t log_bytes = (uint64_t)n_tok * n_expert * sizeof(float);
    const uint64_t tab_bytes = (uint64_t)vocab * topk * sizeof(int32_t);
    const uint64_t tok_bytes = (uint64_t)n_tok * sizeof(int32_t);
    const uint64_t sel_bytes = (uint64_t)n_tok * topk * sizeof(int32_t);
    const uint64_t w_bytes = (uint64_t)n_tok * topk * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&log_dev, log_bytes), "logits alloc") &&
             cuda_ok(cudaMalloc(&tab_dev, tab_bytes), "table alloc") &&
             cuda_ok(cudaMalloc(&tok_dev, tok_bytes), "tokens alloc") &&
             cuda_ok(cudaMalloc(&sel_dev, sel_bytes), "sel alloc") &&
             cuda_ok(cudaMalloc(&w_dev, w_bytes), "w alloc") &&
             cuda_ok(cudaMemcpy(log_dev, logits, log_bytes, cudaMemcpyHostToDevice), "logits h2d") &&
             cuda_ok(cudaMemcpy(tab_dev, tid2eid, tab_bytes, cudaMemcpyHostToDevice), "table h2d") &&
             cuda_ok(cudaMemcpy(tok_dev, toks, tok_bytes, cudaMemcpyHostToDevice), "tokens h2d") &&
             ig_hash_topk(sel_dev, w_dev, log_dev, tok_dev, tab_dev,
                          n_tok, topk, n_expert, scale) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(sel_gpu, sel_dev, sel_bytes, cudaMemcpyDeviceToHost), "sel d2h") &&
             cuda_ok(cudaMemcpy(w_gpu, w_dev, w_bytes, cudaMemcpyDeviceToHost), "w d2h");
    float maxd = 0.0f;
    uint32_t idx_mismatch = 0;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * topk; i++) {
            if (sel_gpu[i] != sel_ref[i]) idx_mismatch++;
            float d = fabsf(w_gpu[i] - w_ref[i]);
            if (d > maxd) maxd = d;
        }
        ok = idx_mismatch == 0 && maxd <= 2e-4f;
    } else {
        fprintf(stderr, "hash-topk-selftest: launch failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
    }
    fprintf(stderr,
            "hash-topk-selftest n_expert=%u k=%u vocab=%u n_tok=%u: %s (idx mismatches %u, max w diff %.2e)\n",
            n_expert, topk, vocab, n_tok,
            ok ? "PASS" : "FAIL", idx_mismatch, (double)maxd);
    if (log_dev) cudaFree(log_dev);
    if (tab_dev) cudaFree(tab_dev);
    if (tok_dev) cudaFree(tok_dev);
    if (sel_dev) cudaFree(sel_dev);
    if (w_dev) cudaFree(w_dev);
    free(logits); free(tid2eid); free(toks);
    free(sel_ref); free(w_ref); free(sel_gpu); free(w_gpu);
    return ok;
}

extern "C" int ig_hash_topk_selftest(void) {
    /* dsv4 production shape (256 routed, k=6 hashed) at decode widths,
     * a multi-warp batch, and the topk=32 warp edge. */
    return hash_topk_selftest_one(256, 6, 129280, 1, 1.0f) &&
           hash_topk_selftest_one(256, 6, 129280, 9, 2.7f) &&
           hash_topk_selftest_one(256, 6, 4096, 15, 1.5f) &&
           hash_topk_selftest_one(64, 32, 1024, 5, 1.0f);
}

/* ---- routed-expert MoE: IQ2_XXS / Q2_K dequant-dot kernels -------------
 * pair swiglu: mid[tok][slot][row] = silu(gate_row.x) * (up_row.x) * w
 * down:        out[tok][row]      = sum_slot down_row . mid[tok][slot]
 * ds contract: each (token, slot) carries explicit device pointers to
 * that expert's gate/up/down slabs (DESIGN-expert-store.md); a NULL slab
 * means "not routed" and contributes zero. One warp per output row. */

#define DS_QK_K 256u

typedef struct {
    uint8_t scales[DS_QK_K / 16];
    uint8_t qs[DS_QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} block_q2_K;

typedef struct {
    uint16_t d;
    uint16_t qs[DS_QK_K / 8];
} block_iq2_xxs;

/* K-quants (ggml layouts, verbatim): unlock the AngelSlim official Hy3
 * files whose experts are q4_K/q5_K/q6_K. */
typedef struct {
    uint8_t hmask[DS_QK_K / 8]; /* high bit of each 3-bit quant */
    uint8_t qs[DS_QK_K / 4];    /* low 2 bits */
    uint8_t scales[12];             /* 16x 6-bit scales */
    uint16_t d;
} block_q3_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12]; /* 8x (scale, min), 6 bits each */
    uint8_t qs[DS_QK_K / 2];
} block_q4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[DS_QK_K / 8];
    uint8_t qs[DS_QK_K / 2];
} block_q5_K;

typedef struct {
    uint8_t ql[DS_QK_K / 2];
    uint8_t qh[DS_QK_K / 4];
    int8_t scales[DS_QK_K / 16];
    uint16_t d;
} block_q6_K;

/* iq4_xs (MiniMax M3 ffn_down_exps): 256-superblock, non-linear 4-bit.
 * 8 sub-blocks x 32, each with a 6-bit scale (4 low bits in scales_l,
 * 2 high bits in scales_h); quants index the fixed kvalues_iq4nl codebook. */
typedef struct {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[DS_QK_K / 64]; /* 4 bytes: 8x 4-bit low scale */
    uint8_t qs[DS_QK_K / 2];        /* 128 bytes: 256x 4-bit */
} block_iq4_xs;                         /* 136 bytes */

/* ggml's get_scale_min_k4: 8 (scale, min) pairs packed 6-bit in 12 bytes */
__host__ __device__ static inline void k4_scale_min(
        int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

#include "iq2_tables.inc"
#include "iq_extra_tables.inc"

typedef struct {
    uint16_t d;
    uint16_t qs[DS_QK_K / 8]; /* 9-bit grid index + 7-bit sign index */
    uint8_t scales[DS_QK_K / 32];
} block_iq2_xs;

typedef struct {
    uint16_t d;
    uint8_t qs[3 * DS_QK_K / 8]; /* 256 grid bytes + 8 aux u32 */
} block_iq3_xxs;

/* iq2_s: 256 values in 82 bytes. qs holds BOTH the 32 low index bytes and,
 * from offset QK_K/8, 32 explicit sign bytes; qh supplies 2 more index bits
 * per element (10-bit index into the 1024-entry grid); scales carries two
 * 4-bit scales per group of 32. Scale convention matches iq2_xs:
 * d*(0.5+n)*0.25 == 0.125*d*(2n+1), so the integer accumulate is identical. */
typedef struct {
    uint16_t d;
    uint8_t qs[DS_QK_K / 4];    /* 64: 32 index bytes then 32 sign bytes */
    uint8_t qh[DS_QK_K / 32];   /* 8:  2 index bits per element */
    uint8_t scales[DS_QK_K / 32]; /* 8: two 4-bit scales each */
} block_iq2_s;                      /* 82 bytes */

/* iq3_s: 256 values. Unlike iq3_xxs (which packs a 7-bit ksigns INDEX and a
 * 5-bit scale into an aux u32), iq3_s stores explicit sign BYTES, a 9th grid
 * bit per pair in qh, and 4-bit scales - 110 bytes total. */
typedef struct {
    uint16_t d;
    uint8_t qs[DS_QK_K / 4];   /* 64: low 8 bits of each grid index */
    uint8_t qh[DS_QK_K / 32];  /* 8:  the 9th grid bit, 2 per l */
    uint8_t signs[DS_QK_K / 8];/* 32: one byte per 8 values */
    uint8_t scales[DS_QK_K / 64]; /* 4: two 4-bit scales each */
} block_iq3_s;                     /* 110 bytes */

/* iq1_s: 256 values in 50 bytes (1.5625 bpw). qs holds the low 8 bits of
 * 32 grid indices (one ternary 8-value row each); each qh entry covers a
 * group of 32: 4x3 high index bits, a 3-bit scale, and a delta sign that
 * shifts EVERY value in the group by +-1/8. value = d*(2s+1)*(g +- 0.125)
 * with g in {-1,0,1}; the doubled-by-8 form 0.125*d*(2s+1)*(8g +- 1) is
 * integral, so the dot stays in __dp4a with the iq2-style 0.125 prefactor. */
typedef struct {
    uint16_t d;
    uint8_t qs[DS_QK_K / 8];   /* 32: low 8 index bits, 4 per group */
    uint16_t qh[DS_QK_K / 32]; /* 8: 4x3 index bits | scale | delta sign */
} block_iq1_s;                     /* 50 bytes */

typedef struct {
    uint16_t d;
    uint8_t qs[16]; /* 32 x 4-bit, offset -8 */
} block_q4_0;

/* iq4_nl: q4_0's shape (32 values, one f16 scale) but the nibble indexes
 * the SAME non-linear codebook iq4_xs uses - "NL" is non-linear, values
 * clustered near zero and sparse at the tails instead of q4_0's uniform
 * steps. No affine offset, so nothing folds through bsums. */
typedef struct {
    uint16_t d;
    uint8_t qs[16]; /* 32 x 4-bit, low nibble = j, high = j + 16 */
} block_iq4_nl;     /* 18 bytes */

/* OCP microscaling FP4 (gpt-oss routed experts). 32 values share one E8M0
 * exponent byte; each value is 4-bit E2M1. Note 17 bytes, so a block is
 * NOT 4-aligned inside a row - every load here goes through memcpy. */
typedef struct {
    uint8_t e;      /* E8M0 shared exponent, bias 127 */
    uint8_t qs[16]; /* 32 x 4-bit E2M1, low nibble = j, high = j + 16 */
} block_mxfp4;

/* E2M1 magnitudes {0,.5,1,1.5,2,3,4,6} doubled so the table is integral;
 * the matching scale below carries the compensating 1/2. Keeping these
 * int8 lets the dot stay in __dp4a. */
__device__ __constant__ static const int8_t mxfp4_kv[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

/* 2^(e-127)/2, i.e. the doubled table's compensating half. Built by hand
 * from the exponent field rather than exp2f: (e-1)<<23 IS that float.
 * e < 2 would underflow the exponent field, so clamp it to zero. */
__device__ __forceinline__ static float mxfp4_scale_half(uint8_t e) {
    if (e < 2) return 0.0f;
    const uint32_t bits = (uint32_t)(e - 1) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* Map 4 packed nibbles to 4 int8 table values, one byte lane each.
 * REGISTER PRMT lookup like iq4nl_lut4: kd-style __constant__ tables
 * serialize on divergent per-lane indices (measured 6x on iq4_xs), and
 * NVFP4 puts this codebook in the dense decode hot path. Selector
 * nibbles pack contiguously into bits [15:0]; bit 3 must stay clear
 * (PRMT MSB-replication mode), the 8-15 half rides the second pair. */
__device__ __forceinline__ static int32_t mxfp4_lookup4(uint32_t nib) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0C080604u; /* kv[0..7] */
    const uint32_t t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu; /* kv[8..15] */
    const uint32_t s = (nib & 0x7u)
        | ((nib >> 4) & 0x70u)
        | ((nib >> 8) & 0x700u)
        | ((nib >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(t0, t1, s);
    const uint32_t hi = __byte_perm(t2, t3, s);
    const uint32_t m = __vcmpeq4(nib & 0x08080808u, 0u);
    return (int32_t)((lo & m) | (hi & ~m));
}

/* UE4M3 block scale decode, ggml_ue4m3_to_fp32 verbatim: unsigned, 4
 * exponent bits (bias 7), 3 mantissa bits; 0 and 0x7F decode to zero;
 * the result carries the *0.5 that compensates the doubled codebook. */
__device__ __forceinline__ static float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 7;
    const float raw = exp == 0 ? ldexpf((float)man, -9)
                               : ldexpf(1.0f + (float)man / 8.0f, exp - 7);
    return raw * 0.5f;
}

typedef struct {
    uint16_t d;     /* delta */
    uint16_t m;     /* min */
    uint32_t qh;    /* high bit of each 5-bit quant */
    uint8_t qs[16]; /* low 4 bits */
} block_q5_1;

/* Activations for expert dots are quantized to q8_K (ggml layout: f32
 * scale, 256 int8, 16 block sums), then the dots run integer dp4a -
 * ds4's exact math. Device functions verbatim from ds4_cuda.cu. */

typedef struct {
    float d;
    int8_t qs[DS_QK_K];
    int16_t bsums[DS_QK_K / 16];
} block_q8_K;

__global__ static void q8_K_quantize_kernel(block_q8_K *out, const float *x, uint32_t in_dim, uint32_t n_rows) {
    /* tail block (in_dim not a 256-multiple, e.g. gemma4's 704-wide
     * experts): elements past in_dim quantize as zero, so integer dots
     * against ANY weight bytes there contribute exactly nothing */
    /* S1 flattened index: the launcher below uses a
     * 1-D grid because gridDim.y is capped at 65535 and the wide-step EP lane
     * hands this kernel world * bound_r * n_used rows (measured job
     * a measured run: step 2048/4096 on the 8192-token cell failed with
     * cudaErrorInvalidValue at 65536+ rows). The quantisation arithmetic below
     * is unchanged. */
    const uint32_t n_blocks = (in_dim + DS_QK_K - 1u) / DS_QK_K;
    const uint32_t flat = blockIdx.x;
    const uint32_t row = n_blocks ? (flat / n_blocks) : 0u;
    const uint32_t b = n_blocks ? (flat % n_blocks) : 0u;
    if (row >= n_rows || b >= n_blocks) return;
    const uint32_t bn = min(DS_QK_K, in_dim - b * DS_QK_K);
    const float *xr = x + (uint64_t)row * in_dim + (uint64_t)b * DS_QK_K;
    block_q8_K *yb = out + (uint64_t)row * n_blocks + b;
    __shared__ float abs_part[256];
    __shared__ float val_part[256];
    __shared__ float maxv_s;
    __shared__ float iscale_s;
    uint32_t tid = threadIdx.x;
    float v = tid < bn ? xr[tid] : 0.0f;
    abs_part[tid] = tid < bn ? fabsf(v) : 0.0f;
    val_part[tid] = v;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && abs_part[tid + stride] > abs_part[tid]) {
            abs_part[tid] = abs_part[tid + stride];
            val_part[tid] = val_part[tid + stride];
        }
        __syncthreads();
    }
    float amax = abs_part[0];
    if (amax == 0.0f) {
        if (tid == 0) yb->d = 0.0f;
        if (tid < DS_QK_K) yb->qs[tid] = 0;
        if (tid < DS_QK_K / 16) yb->bsums[tid] = 0;
        return;
    }
    if (tid == 0) {
        maxv_s = val_part[0];
        iscale_s = -127.0f / maxv_s;
    }
    __syncthreads();
    if (tid < DS_QK_K) {
        int qv = tid < bn ? (int)lrintf(iscale_s * xr[tid]) : 0;
        if (qv > 127) qv = 127;
        if (qv < -128) qv = -128;
        yb->qs[tid] = (int8_t)qv;
    }
    __syncthreads();
    if (tid < DS_QK_K / 16) {
        int sum = 0;
        for (int i = 0; i < 16; i++) sum += yb->qs[tid * 16 + i];
        yb->bsums[tid] = (int16_t)sum;
    }
    if (tid == 0) yb->d = 1.0f / iscale_s;
}

extern "C" int ig_quantize_q8_K(
        void *out_dev, const void *x_dev, uint32_t in_dim, uint32_t n_rows) {
    if (in_dim == 0 || n_rows == 0) return 0;
    /* S1 flattened launch: the old two-dimensional
     * (n_blocks, n_rows) grid carried n_rows in gridDim.y, capped at 65535,
     * while this launcher is handed world * bound_r * n_used rows on the
     * wide-step EP lane (a measured run: 131072 rows at step 2048).
     * One 1-D grid carries up to 2^31-1 blocks; the row/block split moved into
     * the kernel, so the arithmetic and the synchronisation are unchanged. */
    const uint64_t n_blocks64 = ((uint64_t)in_dim + DS_QK_K - 1u) / DS_QK_K;
    const uint64_t blocks = n_blocks64 * (uint64_t)n_rows;
    if (blocks > 0x7FFFFFFFull) {
        fprintf(stderr,
                "ig-kernels: q8_K quantize launch: %llu blocks exceed the 1-D grid limit\n",
                (unsigned long long)blocks);
        return 0;
    }
    q8_K_quantize_kernel<<<(uint32_t)blocks, 256>>>(
            (block_q8_K *)out_dev, (const float *)x_dev, in_dim, n_rows);
    return cuda_ok(cudaGetLastError(), "q8_K quantize launch");
}

__device__ __forceinline__ static uint32_t dev_unpack_iq2_signs(uint32_t v) {
    const uint32_t p = __popc(v) & 1u;
    const uint32_t s = v ^ (p << 7u);
    return s * 0x01010101u;
}

__device__ __forceinline__ static void dev_iq2_i8x8_lut(
        const uint64_t *grid,
        const uint8_t *signs,
        uint8_t grid_idx,
        uint32_t sign_idx,
        int32_t *w0,
        int32_t *w1) {
    const uint32_t s = dev_unpack_iq2_signs(signs[sign_idx]);
    const int32_t sm0 = __vcmpne4(s & 0x08040201u, 0);
    const int32_t sm1 = __vcmpne4(s & 0x80402010u, 0);
    const uint64_t g = grid[grid_idx];
    *w0 = __vsub4((int32_t)(uint32_t)g ^ sm0, sm0);
    *w1 = __vsub4((int32_t)(uint32_t)(g >> 32) ^ sm1, sm1);
}

__device__ static float dev_dot_iq2_xxs_q8_K_block_lut(
        const block_iq2_xxs *x,
        const block_q8_K *y,
        const uint64_t *grid,
        const uint8_t *signs) {
    const float xd = f16_to_f32(x->d);
    const uint16_t *q2 = x->qs;
    const int8_t *q8 = y->qs;
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < DS_QK_K / 32; ib32++) {
        const uint32_t aux0 = (uint32_t)q2[0] | ((uint32_t)q2[1] << 16);
        const uint32_t aux1 = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
        q2 += 4;
        const int32_t ls = (int32_t)(2u * (aux1 >> 28) + 1u);
        int32_t w[8];
        dev_iq2_i8x8_lut(grid, signs, (uint8_t)(aux0 & 0xffu),           (aux1 >> 0)  & 127u, &w[0], &w[1]);
        dev_iq2_i8x8_lut(grid, signs, (uint8_t)((aux0 >> 8)  & 0xffu),   (aux1 >> 7)  & 127u, &w[2], &w[3]);
        dev_iq2_i8x8_lut(grid, signs, (uint8_t)((aux0 >> 16) & 0xffu),   (aux1 >> 14) & 127u, &w[4], &w[5]);
        dev_iq2_i8x8_lut(grid, signs, (uint8_t)((aux0 >> 24) & 0xffu),   (aux1 >> 21) & 127u, &w[6], &w[7]);
        int32_t sumi = 0;
        sumi = __dp4a(w[0], *(const int32_t *)(q8 + ib32 * 32u + 0),  sumi);
        sumi = __dp4a(w[1], *(const int32_t *)(q8 + ib32 * 32u + 4),  sumi);
        sumi = __dp4a(w[2], *(const int32_t *)(q8 + ib32 * 32u + 8),  sumi);
        sumi = __dp4a(w[3], *(const int32_t *)(q8 + ib32 * 32u + 12), sumi);
        sumi = __dp4a(w[4], *(const int32_t *)(q8 + ib32 * 32u + 16), sumi);
        sumi = __dp4a(w[5], *(const int32_t *)(q8 + ib32 * 32u + 20), sumi);
        sumi = __dp4a(w[6], *(const int32_t *)(q8 + ib32 * 32u + 24), sumi);
        sumi = __dp4a(w[7], *(const int32_t *)(q8 + ib32 * 32u + 28), sumi);
        bsum += sumi * ls;
    }
    return 0.125f * xd * y->d * (float)bsum;
}

__device__ __forceinline__ static int32_t dev_dot_q2_16(const uint8_t *q2, const int8_t *q8, int shift) {
    int32_t sum = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 16; i += 4) {
        const int32_t v = (*(const int32_t *)(q2 + i) >> shift) & 0x03030303;
        sum = __dp4a(v, *(const int32_t *)(q8 + i), sum);
    }
    return sum;
}

__device__ static float dev_dot_q2_K_q8_K_block(const block_q2_K *x, const block_q8_K *y) {
    const uint8_t *q2 = x->qs;
    const int8_t *q8 = y->qs;
    const uint8_t *sc = x->scales;
    int summs = 0;
    for (int j = 0; j < 16; j++) summs += y->bsums[j] * (sc[j] >> 4);
    const float dall = y->d * f16_to_f32(x->d);
    const float dmin = y->d * f16_to_f32(x->dmin);
    int isum = 0;
    int is = 0;
    for (int k = 0; k < (int)(DS_QK_K / 128); k++) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            int d = sc[is++] & 0x0f;
            isum += d * dev_dot_q2_16(q2, q8, shift);
            d = sc[is++] & 0x0f;
            isum += d * dev_dot_q2_16(q2 + 16, q8 + 16, shift);
            shift += 2;
            q8 += 32;
        }
        q2 += 32;
    }
    return dall * (float)isum - dmin * (float)summs;
}

/* K-quant dots vs q8_K activations. Integer accumulation via dp4a, float
 * scaling at the end - same shape as the ggml scalar references, so the
 * host mirrors in the selftests match to float rounding. */

/* q3_K: 16 6-bit scales (packed 12 bytes, value-32 signed), quants =
 * low 2 bits + hmask high bit, centered: q = lo2 - (hbit ? 0 : 4). */
__host__ __device__ static inline void k3_unpack_scales(const uint8_t *scales, int8_t *sc) {
    for (int j = 0; j < 16; j++) {
        uint8_t s;
        if (j < 8) {
            s = (scales[j] & 0x0fu) | (((scales[8 + j % 4] >> (2 * (j / 4))) & 3u) << 4);
        } else {
            s = (scales[j - 8] >> 4) | (((scales[8 + j % 4] >> (2 * (j / 4))) & 3u) << 4);
        }
        sc[j] = (int8_t)(s - 32);
    }
}

__device__ static float dev_dot_q3_K_q8_K_block(const block_q3_K *x, const block_q8_K *y) {
    const float d = f16_to_f32(x->d) * y->d;
    int8_t sc[16];
    k3_unpack_scales(x->scales, sc);
    const uint8_t *q3 = x->qs;
    const uint8_t *hm = x->hmask;
    const int8_t *q8 = y->qs;
    int isum = 0;
    uint32_t hbit = 1u;
    int is = 0;
    for (int k = 0; k < 2; k++) { /* 128 values per chunk */
        int shift = 0;
        for (int j = 0; j < 4; j++) { /* 4 x 32 per chunk */
            for (int half = 0; half < 2; half++) {
                int s16 = 0;
                for (int i = 0; i < 16; i++) {
                    const int l = half * 16 + i;
                    int q = (q3[l] >> shift) & 3;
                    if ((hm[l] & hbit) == 0u) q -= 4;
                    s16 += q * (int)q8[l];
                }
                isum += (int)sc[is++] * s16;
            }
            shift += 2;
            q8 += 32;
            hbit <<= 1u; /* hmask bit index runs 0..7 across BOTH chunks */
        }
        q3 += 32;
    }
    return d * (float)isum;
}
__device__ static float dev_dot_q4_K_q8_K_block(const block_q4_K *x, const block_q8_K *y) {
    const float d = f16_to_f32(x->d) * y->d;
    const float dmin = f16_to_f32(x->dmin) * y->d;
    const uint8_t *q4 = x->qs;
    const int8_t *q8 = y->qs;
    int isum = 0;
    int msum = 0;
    for (int j = 0; j < 4; j++) { /* 64 values per chunk */
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * j, x->scales, &sc1, &m1);
        k4_scale_min(2 * j + 1, x->scales, &sc2, &m2);
        int s1 = 0, s2 = 0;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const uint32_t v = *(const uint32_t *)(q4 + i);
            s1 = __dp4a((int)(v & 0x0f0f0f0fu), *(const int32_t *)(q8 + i), s1);
            s2 = __dp4a((int)((v >> 4) & 0x0f0f0f0fu), *(const int32_t *)(q8 + 32 + i), s2);
        }
        isum += (int)sc1 * s1 + (int)sc2 * s2;
        msum += (int)m1 * (y->bsums[4 * j] + y->bsums[4 * j + 1]) +
                (int)m2 * (y->bsums[4 * j + 2] + y->bsums[4 * j + 3]);
        q4 += 32;
        q8 += 64;
    }
    return d * (float)isum - dmin * (float)msum;
}

__device__ static float dev_dot_q5_K_q8_K_block(const block_q5_K *x, const block_q8_K *y) {
    const float d = f16_to_f32(x->d) * y->d;
    const float dmin = f16_to_f32(x->dmin) * y->d;
    const uint8_t *q5 = x->qs;
    const uint8_t *qh = x->qh;
    const int8_t *q8 = y->qs;
    int isum = 0;
    int msum = 0;
    for (int j = 0; j < 4; j++) {
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * j, x->scales, &sc1, &m1);
        k4_scale_min(2 * j + 1, x->scales, &sc2, &m2);
        int s1 = 0, s2 = 0;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const uint32_t v = *(const uint32_t *)(q5 + i);
            const uint32_t h = *(const uint32_t *)(qh + i);
            const uint32_t hb1 = ((h >> (2 * j)) & 0x01010101u) << 4;
            const uint32_t hb2 = ((h >> (2 * j + 1)) & 0x01010101u) << 4;
            s1 = __dp4a((int)((v & 0x0f0f0f0fu) | hb1), *(const int32_t *)(q8 + i), s1);
            s2 = __dp4a((int)(((v >> 4) & 0x0f0f0f0fu) | hb2), *(const int32_t *)(q8 + 32 + i), s2);
        }
        isum += (int)sc1 * s1 + (int)sc2 * s2;
        msum += (int)m1 * (y->bsums[4 * j] + y->bsums[4 * j + 1]) +
                (int)m2 * (y->bsums[4 * j + 2] + y->bsums[4 * j + 3]);
        q5 += 32;
        q8 += 64;
    }
    return d * (float)isum - dmin * (float)msum;
}

/* iq4_xs/iq4_nl non-linear codebook (ggml kvalues_iq4nl) lives as PRMT
 * immediates inside iq4nl_lut4 below - see the note there for why a
 * __constant__ table is the wrong home for divergent per-lane indices. */

/* Resolve four 4-bit codebook indices (one per byte of `nib4`, already
 * masked) into four int8 weights packed as one int, ready for __dp4a.
 * REGISTER lookup, not kd_iq4nl: constant memory broadcasts only when
 * the warp reads ONE address, and here every lane carries different
 * nibbles, so the constant cache serialized up to 32 replays per load -
 * measured 67.6 GB/s vs 401 for q4_K on the same matvec shape. The 16
 * codebook bytes pack into four immediates; two PRMT selects (entries
 * 0-7 and 8-15) and a per-byte mask on nibble bit 3 pick between them.
 * PRMT selector nibbles must stay 0-7: bit 3 flips PRMT into MSB
 * replication mode, hence the 0x07070707 mask. */
__device__ __forceinline__ static int iq4nl_lut4(uint32_t nib4) {
    /* kvalues_iq4nl bytes, little-endian words: [0..3] [4..7] [8..11] [12..15] */
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu;
    const uint32_t t2 = 0x26190D01u, t3 = 0x71594535u;
    /* PRMT reads its four selector nibbles from bits [15:0] CONTIGUOUSLY
     * (result byte i <- s[4i+3 : 4i]), so the per-byte indices compress
     * into the low half first; bit 3 of each stays clear (>= 8 would flip
     * PRMT into MSB-replication mode), the 8-15 half rides the second
     * table pair instead. */
    const uint32_t s = (nib4 & 0x7u)
        | ((nib4 >> 4) & 0x70u)
        | ((nib4 >> 8) & 0x700u)
        | ((nib4 >> 12) & 0x7000u);
    const uint32_t lo = __byte_perm(t0, t1, s);
    const uint32_t hi = __byte_perm(t2, t3, s);
    const uint32_t m = __vcmpeq4(nib4 & 0x08080808u, 0u); /* 0xFF where idx < 8 */
    return (int)((lo & m) | (hi & ~m));
}

__device__ static float dev_dot_iq4_xs_q8_K_block(const block_iq4_xs *x, const block_q8_K *y) {
    const uint8_t *qs = x->qs;
    const int8_t *q8 = y->qs;
    const uint16_t sh = x->scales_h;
    float sumf = 0.0f;
    int any = 0;
    for (int ib = 0; ib < 8; ib++) {
        const int ls = (int)(((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                             (((sh >> (2 * ib)) & 3) << 4)) - 32;
        int sumi = 0;
        /* Four nibbles at a time through __dp4a, the same integer-SIMD path
         * the K-quants use: 64 four-wide MACs per block where the scalar
         * version did 256. Exact integer arithmetic, so regrouping the
         * accumulation cannot change the result.
         * block_iq4_xs is 136 bytes (multiple of 4) and qs sits at offset 8,
         * so qs stays 4-byte aligned in every block and direct u32 loads are
         * safe - unlike q6_K at 210 bytes, which needs load_u32_bytes. */
        #pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const uint32_t b4 = *(const uint32_t *)(qs + j);
            sumi = __dp4a(iq4nl_lut4(b4 & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + j), sumi);
            sumi = __dp4a(iq4nl_lut4((b4 >> 4) & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + 16 + j), sumi);
        }
        /* tail guard: a zero-quantized activation block dots to 0; leaving
         * the super-scale x->d untouched keeps overread garbage from NaNs */
        if (sumi != 0) { sumf += (float)(ls * sumi); any = 1; }
        qs += 16;
        q8 += 32;
    }
    return any ? y->d * f16_to_f32(x->d) * sumf : 0.0f;
}

/* byte-assembled u32: block_q6_K is 210 bytes, so blocks after the first
 * sit 2-byte aligned and direct u32 loads fault */
__device__ __forceinline__ static uint32_t load_u32_bytes(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ static float dev_dot_q6_K_q8_K_block(const block_q6_K *x, const block_q8_K *y) {
    const float d = f16_to_f32(x->d) * y->d;
    const uint8_t *ql = x->ql;
    const uint8_t *qh = x->qh;
    const int8_t *sc = x->scales;
    const int8_t *q8 = y->qs;
    int isum = 0;
    for (int j = 0; j < 2; j++) { /* 128 values per chunk */
        int g[8] = {0, 0, 0, 0, 0, 0, 0, 0}; /* 8 x 16-value scale groups */
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const uint32_t lo0 = load_u32_bytes(ql + i);
            const uint32_t lo1 = load_u32_bytes(ql + 32 + i);
            const uint32_t h = load_u32_bytes(qh + i);
            const int32_t v0 = __vsub4((int)((lo0 & 0x0f0f0f0fu) | (((h >> 0) & 0x03030303u) << 4)), 0x20202020);
            const int32_t v1 = __vsub4((int)((lo1 & 0x0f0f0f0fu) | (((h >> 2) & 0x03030303u) << 4)), 0x20202020);
            const int32_t v2 = __vsub4((int)(((lo0 >> 4) & 0x0f0f0f0fu) | (((h >> 4) & 0x03030303u) << 4)), 0x20202020);
            const int32_t v3 = __vsub4((int)(((lo1 >> 4) & 0x0f0f0f0fu) | (((h >> 6) & 0x03030303u) << 4)), 0x20202020);
            const int sub = i >> 4; /* 16-value half within each 32-group */
            g[0 + sub] = __dp4a(v0, *(const int32_t *)(q8 + i), g[0 + sub]);
            g[2 + sub] = __dp4a(v1, *(const int32_t *)(q8 + 32 + i), g[2 + sub]);
            g[4 + sub] = __dp4a(v2, *(const int32_t *)(q8 + 64 + i), g[4 + sub]);
            g[6 + sub] = __dp4a(v3, *(const int32_t *)(q8 + 96 + i), g[6 + sub]);
        }
        for (int k = 0; k < 8; k++) isum += (int)sc[k] * g[k];
        sc += 8;
        ql += 64;
        qh += 32;
        q8 += 128;
    }
    return d * (float)isum;
}

/* iq2_xs: 32 groups of 8 values; qs[k]&511 -> grid row, qs[k]>>9 ->
 * ksigns (same table as iq2_xxs); 4-bit scales per 32-value pair. */
__device__ static float dev_dot_iq2_xs_q8_K_block(
        const block_iq2_xs *x, const block_q8_K *y,
        const uint64_t *grid, const uint8_t *signs) {
    const float xd = f16_to_f32(x->d);
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) { /* 8 groups of 32 values */
        const int ls1 = 2 * (x->scales[g] & 0x0f) + 1;
        const int ls2 = 2 * (x->scales[g] >> 4) + 1;
        int s1 = 0, s2 = 0;
        for (int j = 0; j < 4; j++) {
            const uint16_t q = x->qs[g * 4 + j];
            int32_t w0, w1;
            const uint64_t gr = grid[q & 511];
            const uint32_t sgn = dev_unpack_iq2_signs(signs[q >> 9]);
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            w0 = __vsub4((int32_t)(uint32_t)gr ^ sm0, sm0);
            w1 = __vsub4((int32_t)(uint32_t)(gr >> 32) ^ sm1, sm1);
            int acc = 0;
            acc = __dp4a(w0, *(const int32_t *)(q8 + (g * 32 + j * 8)), acc);
            acc = __dp4a(w1, *(const int32_t *)(q8 + (g * 32 + j * 8 + 4)), acc);
            if (j < 2) s1 += acc; else s2 += acc;
        }
        sumf += (float)(ls1 * s1 + ls2 * s2);
    }
    return 0.125f * xd * y->d * sumf;
}

/* iq2_s: same 8-groups-of-32, 4-subgroups-of-8 shape as iq2_xs, and the same
 * two-scales-per-group accumulate. Differences are only in how the grid index
 * and the sign mask are built: a 10-bit index (qs byte + 2 bits from qh)
 * instead of 9, and explicit sign BYTES instead of a ksigns lookup. */
__device__ static float dev_dot_iq2_s_q8_K_block(
        const block_iq2_s *x, const block_q8_K *y, const uint64_t *grid) {
    const float xd = f16_to_f32(x->d);
    const int8_t *q8 = y->qs;
    const uint8_t *sgn_base = x->qs + DS_QK_K / 8; /* 32 sign bytes */
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) { /* 8 groups of 32 values */
        const int ls1 = 2 * (x->scales[g] & 0x0f) + 1;
        const int ls2 = 2 * (x->scales[g] >> 4) + 1;
        const uint32_t qh = x->qh[g];
        int s1 = 0, s2 = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t idx = (uint32_t)x->qs[g * 4 + j]
                               | ((qh << (8 - 2 * j)) & 0x300u);
            const uint64_t gr = grid[idx];
            const uint32_t sgn = (uint32_t)sgn_base[g * 4 + j] * 0x01010101u;
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            const int32_t w0 = __vsub4((int32_t)(uint32_t)gr ^ sm0, sm0);
            const int32_t w1 = __vsub4((int32_t)(uint32_t)(gr >> 32) ^ sm1, sm1);
            int acc = 0;
            acc = __dp4a(w0, *(const int32_t *)(q8 + (g * 32 + j * 8)), acc);
            acc = __dp4a(w1, *(const int32_t *)(q8 + (g * 32 + j * 8 + 4)), acc);
            if (j < 2) s1 += acc; else s2 += acc;
        }
        sumf += (float)(ls1 * s1 + ls2 * s2);
    }
    return 0.125f * xd * y->d * sumf;
}

/* iq1_s: 8 groups of 32, no sign bytes - the ternary grid rows carry their
 * own signs. Per group one qh entry gives the high index bits, the scale,
 * and the delta sign; weights are built as 8g +- 1 per byte ((grid << 3)
 * masked, then a saturating-free per-byte +-1 via __vadd4), so one integer
 * accumulator per group suffices and the 0.125 folds into the prefactor. */
__device__ static float dev_dot_iq1_s_q8_K_block(
        const block_iq1_s *x, const block_q8_K *y, const uint64_t *grid) {
    const float xd = f16_to_f32(x->d);
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) { /* 8 groups of 32 values */
        const uint32_t qh = x->qh[g];
        const int ls = 2 * (int)((qh >> 12) & 7u) + 1;
        const int32_t dsign = (qh & 0x8000u) ? (int32_t)0xffffffffu : 0x01010101;
        int acc = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint64_t gr = grid[(uint32_t)x->qs[g * 4 + j]
                                     | (((qh >> (3 * j)) & 7u) << 8)];
            const int32_t w0 = __vadd4((int32_t)(((uint32_t)gr << 3) & 0xf8f8f8f8u), dsign);
            const int32_t w1 = __vadd4((int32_t)(((uint32_t)(gr >> 32) << 3) & 0xf8f8f8f8u), dsign);
            acc = __dp4a(w0, *(const int32_t *)(q8 + (g * 32 + j * 8)), acc);
            acc = __dp4a(w1, *(const int32_t *)(q8 + (g * 32 + j * 8 + 4)), acc);
        }
        sumf += (float)(ls * acc);
    }
    return 0.125f * xd * y->d * sumf;
}

/* iq3_xxs: first 64 qs bytes = 256 values via u32 grid rows of 4; the
 * trailing 8 u32 hold 7-bit sign indices (ksigns) + a 4-bit scale. */
__device__ static float dev_dot_iq3_xxs_q8_K_block(
        const block_iq3_xxs *x, const block_q8_K *y,
        const uint32_t *grid, const uint8_t *signs) {
    const float xd = f16_to_f32(x->d);
    const uint8_t *qg = x->qs;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) { /* 8 groups of 32 values */
        uint32_t aux;
        memcpy(&aux, x->qs + 64 + 4 * g, 4);
        const float db = xd * (0.5f + (float)(aux >> 28)) * 0.5f;
        int sumi = 0;
        for (int j = 0; j < 4; j++) { /* 4 sub-groups of 8 */
            const uint32_t sgn = dev_unpack_iq2_signs(signs[(aux >> (7 * j)) & 127]);
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            uint32_t g0, g1;
            memcpy(&g0, &grid[qg[g * 4 * 2 + j * 2]], 4);
            memcpy(&g1, &grid[qg[g * 4 * 2 + j * 2 + 1]], 4);
            const int32_t w0 = __vsub4((int32_t)g0 ^ sm0, sm0);
            const int32_t w1 = __vsub4((int32_t)g1 ^ sm1, sm1);
            sumi = __dp4a(w0, *(const int32_t *)(q8 + g * 32 + j * 8), sumi);
            sumi = __dp4a(w1, *(const int32_t *)(q8 + g * 32 + j * 8 + 4), sumi);
        }
        sumf += db * (float)sumi;
    }
    return y->d * sumf;
}

/* iq3_s: eight groups of 32. Per group: 8 grid indices (qs byte + a 9th bit
 * from qh), 4 sign bytes, and one 4-bit scale nibble; value = d*(1+2*scale)
 * * grid_magnitude * sign. Sign application and dp4a packing are identical
 * to iq3_xxs - only the index assembly and the scale differ. */
__device__ static float dev_dot_iq3_s_q8_K_block(
        const block_iq3_s *x, const block_q8_K *y, const uint32_t *grid) {
    const float xd = f16_to_f32(x->d);
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) { /* 8 groups of 32 values */
        const uint32_t sc = (g & 1) ? (uint32_t)(x->scales[g >> 1] >> 4)
                                    : (uint32_t)(x->scales[g >> 1] & 0xf);
        const float db = xd * (float)(1u + 2u * sc);
        const uint8_t *qs = x->qs + g * 8;
        const uint8_t *sg = x->signs + g * 4;
        const uint32_t qh = x->qh[g];
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            /* 9th index bit: even element takes qh bit (2l+1), odd takes 2l -
             * expressed by ggml as a shift into bit 8 */
            const uint32_t i0 = (uint32_t)qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i1 = (uint32_t)qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t sgn = (uint32_t)sg[l] * 0x01010101u;
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            uint32_t g0, g1;
            memcpy(&g0, &grid[i0], 4);
            memcpy(&g1, &grid[i1], 4);
            const int32_t w0 = __vsub4((int32_t)g0 ^ sm0, sm0);
            const int32_t w1 = __vsub4((int32_t)g1 ^ sm1, sm1);
            sumi = __dp4a(w0, *(const int32_t *)(q8 + g * 32 + l * 8), sumi);
            sumi = __dp4a(w1, *(const int32_t *)(q8 + g * 32 + l * 8 + 4), sumi);
        }
        sumf += db * (float)sumi;
    }
    return y->d * sumf;
}

/* q4_0: eight 32-element blocks per q8_K super-block; value = nib - 8,
 * folded via bsums (two 16-sums per q4_0 block). */
__device__ static float dev_dot_q4_0_q8_K_block(const char *row, const block_q8_K *y) {
    const block_q4_0 *xb = (const block_q4_0 *)row;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const block_q4_0 *x = xb + b;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            uint32_t v;
            memcpy(&v, x->qs + i, 4);
            sumi = __dp4a((int)(v & 0x0f0f0f0fu), *(const int32_t *)(q8 + b * 32 + i), sumi);
            sumi = __dp4a((int)((v >> 4) & 0x0f0f0f0fu), *(const int32_t *)(q8 + b * 32 + 16 + i), sumi);
        }
        const int bsum = y->bsums[2 * b] + y->bsums[2 * b + 1];
        sumf += f16_to_f32(x->d) * (float)(sumi - 8 * bsum);
    }
    return y->d * sumf;
}

/* mxfp4: eight 32-element blocks per q8_K super-block. Values come from a
 * table rather than an affine map, so there is no offset to fold through
 * bsums the way q4_0 folds its -8. Blocks are 17 bytes, hence memcpy. */
__device__ static float dev_dot_mxfp4_q8_K_block(const char *row, const block_q8_K *y) {
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const char *bp = row + (uint64_t)b * sizeof(block_mxfp4);
        uint8_t e;
        memcpy(&e, bp, 1);
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            uint32_t v;
            memcpy(&v, bp + 1 + i, 4);
            sumi = __dp4a(mxfp4_lookup4(v & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + b * 32 + i), sumi);
            sumi = __dp4a(mxfp4_lookup4((v >> 4) & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + b * 32 + 16 + i), sumi);
        }
        sumf += mxfp4_scale_half(e) * (float)sumi;
    }
    return y->d * sumf;
}

/* ---- Stage-1.4 S4-lite-K1: bit-exact ILP dot variants --------------------
 * The reference dot above accumulates each 32-value mxfp4 sub-block into one
 * int32 chain of eight __dp4a and leaves the 8-sub-block loop rolled. The
 * variants below keep every byte, every float operation and its order, and the
 * (float)sumi value identical; they only expose more instruction-level
 * parallelism:
 *   - the per-sub-block int32 chain is split into two independent 4-deep
 *     chains. Integer addition is associative and never overflows here, so
 *     sumi0 + sumi1 == sumi bit for bit;
 *   - the sub-block loop is unrolled by UNROLL so independent chains overlap;
 *   - with WIN, the unaligned 4-byte reads of the 17-byte mxfp4 blocks go
 *     through two 4-byte aligned loads plus one funnel shift instead of four
 *     byte loads plus assembly. Same bytes, different instruction mix.
 * Selected only by IG_MOE_GEOM_MT (default off); the reference path is
 * untouched. */
__device__ __forceinline__ static uint32_t k1_aligned_u32(const uint32_t *w, uint32_t sh) {
    return __funnelshift_r(__ldg(w), __ldg(w + 1), sh);
}

template <int UNROLL, bool WIN>
__device__ static float dev_dot_mxfp4_q8_K_block_k1(const char *row, const block_q8_K *y) {
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
#pragma unroll UNROLL
    for (int b = 0; b < 8; b++) {
        const char *bp = row + (uint64_t)b * sizeof(block_mxfp4);
        uint8_t e;
        memcpy(&e, bp, 1);
        uint32_t vv[4];
        if (WIN) {
            /* The window base is the 4-byte aligned address at or just below
             * bp+1, so the first load can reach up to 2 bytes before the block
             * and the last one up to 3 bytes past bp+17. Rows are 4-aligned
             * (slab bases are align256 in ep_shard and MXFP4 row_bytes is a
             * multiple of 4 for the shapes this lane runs) and every expert
             * slab is followed by SLAB_SLACK bytes, so the envelope stays
             * inside the arena; the launch guard rejects unaligned rows. */
            const uintptr_t u = (uintptr_t)(bp + 1);
            const uint32_t *w = (const uint32_t *)(u & ~(uintptr_t)3u);
            const uint32_t sh = (uint32_t)((u & 3u) << 3);
#pragma unroll
            for (int k = 0; k < 4; k++) vv[k] = k1_aligned_u32(w + k, sh);
        } else {
#pragma unroll
            for (int k = 0; k < 4; k++) memcpy(&vv[k], bp + 1 + k * 4, 4);
        }
        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const uint32_t v = vv[i >> 2];
            sumi0 = __dp4a(mxfp4_lookup4(v & 0x0f0f0f0fu),
                           *(const int32_t *)(q8 + b * 32 + i), sumi0);
            sumi1 = __dp4a(mxfp4_lookup4((v >> 4) & 0x0f0f0f0fu),
                           *(const int32_t *)(q8 + b * 32 + 16 + i), sumi1);
        }
        sumf += mxfp4_scale_half(e) * (float)(sumi0 + sumi1);
    }
    return y->d * sumf;
}

/* nvfp4: four 64-element blocks per q8_K super-block, each holding four
 * UE4M3-scaled 16-value sub-blocks (ggml block_nvfp4: 4 scale bytes then
 * 32 nibble bytes = 36 B, 4-aligned). Same doubled-e2m1 codebook as
 * mxfp4; ue4m3_half carries the compensating half. Within a sub-block
 * the low nibbles are values 0..7 and the high nibbles 8..15. */
__device__ static float dev_dot_nvfp4_q8_K_block(const char *row, const block_q8_K *y) {
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 4; b++) {
        const char *bp = row + (uint64_t)b * 36u;
        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            uint8_t e;
            memcpy(&e, bp + sub, 1);
            int sumi = 0;
            #pragma unroll
            for (int i = 0; i < 8; i += 4) {
                uint32_t v;
                memcpy(&v, bp + 4 + sub * 8 + i, 4);
                sumi = __dp4a(mxfp4_lookup4(v & 0x0f0f0f0fu),
                              *(const int32_t *)(q8 + b * 64 + sub * 16 + i), sumi);
                sumi = __dp4a(mxfp4_lookup4((v >> 4) & 0x0f0f0f0fu),
                              *(const int32_t *)(q8 + b * 64 + sub * 16 + 8 + i), sumi);
            }
            sumf += ue4m3_half(e) * (float)sumi;
        }
    }
    return y->d * sumf;
}

/* iq4_nl: eight 32-element blocks per q8_K super-block. Same codebook and
 * same packed-lookup + dp4a path as iq4_xs; only the blocking differs (one
 * f16 scale per 32 values instead of 6-bit sub-scales over 256). Blocks are
 * 18 bytes so a block is 2-byte aligned inside a row - loads go via memcpy. */
__device__ static float dev_dot_iq4_nl_q8_K_block(const char *row, const block_q8_K *y) {
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const char *bp = row + (uint64_t)b * sizeof(block_iq4_nl);
        uint16_t d16;
        memcpy(&d16, bp, 2);
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            uint32_t v;
            memcpy(&v, bp + 2 + i, 4);
            sumi = __dp4a(iq4nl_lut4(v & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + b * 32 + i), sumi);
            sumi = __dp4a(iq4nl_lut4((v >> 4) & 0x0f0f0f0fu),
                          *(const int32_t *)(q8 + b * 32 + 16 + i), sumi);
        }
        /* tail guard, as elsewhere: a zero activation block must not mint
         * inf*0 from a garbage scale overread past the row end */
        if (sumi != 0) sumf += f16_to_f32(d16) * (float)sumi;
    }
    return y->d * sumf;
}

/* q5_1 (Gemma 4 down_exps): eight 32-element blocks per q8_K super-block.
 * value = d * ((nib | qh_bit<<4)) + m; the +m term folds via bsums. */
__device__ static float dev_dot_q5_1_q8_K_block(const char *row, const block_q8_K *y) {
    const block_q5_1 *xb = (const block_q5_1 *)row;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const block_q5_1 *x = xb + b;
        uint32_t qh;
        memcpy(&qh, &x->qh, 4);
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 16; i += 4) {
            uint32_t v;
            memcpy(&v, x->qs + i, 4);
            const uint32_t hlo = (((qh >> (i + 0)) & 1u) << 4) |
                                 (((qh >> (i + 1)) & 1u) << 12) |
                                 (((qh >> (i + 2)) & 1u) << 20) |
                                 (((qh >> (i + 3)) & 1u) << 28);
            const uint32_t hhi = (((qh >> (i + 16)) & 1u) << 4) |
                                 (((qh >> (i + 17)) & 1u) << 12) |
                                 (((qh >> (i + 18)) & 1u) << 20) |
                                 (((qh >> (i + 19)) & 1u) << 28);
            sumi = __dp4a((int)((v & 0x0f0f0f0fu) | hlo), *(const int32_t *)(q8 + b * 32 + i), sumi);
            sumi = __dp4a((int)(((v >> 4) & 0x0f0f0f0fu) | hhi), *(const int32_t *)(q8 + b * 32 + 16 + i), sumi);
        }
        const int bsum = y->bsums[2 * b] + y->bsums[2 * b + 1];
        /* tail guard: a zero-quantized activation block has sumi == 0 and
         * bsum == 0; skipping it keeps garbage weight scales (overread
         * past the row end) from minting inf*0 NaNs */
        if (sumi != 0 || bsum != 0) {
            sumf += f16_to_f32(x->d) * (float)sumi + f16_to_f32(x->m) * (float)bsum;
        }
    }
    return y->d * sumf;
}

/* q8_0 (Gemma 4 down_exps): eight 32-element blocks per q8_K super-block.
 * values are already int8 - no nibble unpack, no offset, no minima - just
 * dp4a and scale by the block's f16 d. (weight qs is 2-byte aligned, so
 * memcpy the 4-byte word like q4_0; the q8_K side is 4-aligned.) */
__device__ static float dev_dot_q8_0_q8_K_block(const char *row, const block_q8_K *y) {
    const q8_0_block *xb = (const q8_0_block *)row;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const q8_0_block *x = xb + b;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            int32_t wv;
            memcpy(&wv, x->q + i, 4);
            sumi = __dp4a(wv, *(const int32_t *)(q8 + b * 32 + i), sumi);
        }
        /* tail guard (see q5_1): zero-quantized activation block dots to 0;
         * skipping keeps overread garbage f16 scales from minting NaNs */
        if (sumi != 0) sumf += f16_to_f32(x->scale_f16) * (float)sumi;
    }
    return y->d * sumf;
}

/* per-block dot functors for the templated MoE kernels */
struct dot_iq2_xxs {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq2_xxs_q8_K_block_lut(
                (const block_iq2_xxs *)row + b, xq + b,
                cuda_iq2xxs_grid, cuda_ksigns_iq2xs);
    }
};

struct dot_iq2_xs {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq2_xs_q8_K_block(
                (const block_iq2_xs *)row + b, xq + b,
                cuda_iq2xs_grid, cuda_ksigns_iq2xs);
    }
};

struct dot_iq3_xxs {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq3_xxs_q8_K_block(
                (const block_iq3_xxs *)row + b, xq + b,
                cuda_iq3xxs_grid, cuda_ksigns_iq2xs);
    }
};

struct dot_q4_0 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        /* 8 q4_0 blocks per 256-element q8_K block */
        return dev_dot_q4_0_q8_K_block(row + (uint64_t)b * 8u * sizeof(block_q4_0), xq + b);
    }
};

struct dot_mxfp4 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        /* 8 mxfp4 blocks per 256-element q8_K block */
        return dev_dot_mxfp4_q8_K_block(row + (uint64_t)b * 8u * sizeof(block_mxfp4), xq + b);
    }
};

/* K1 dot wrappers; the struct names are only used by the geom kernels below.
 * u2: unroll 2 with the reference byte loads; w2/w4: unroll 2/4 with the
 * aligned window read. */
struct dot_mxfp4_u2 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_mxfp4_q8_K_block_k1<2, false>(row + (uint64_t)b * 8u * sizeof(block_mxfp4), xq + b);
    }
};

struct dot_mxfp4_w2 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_mxfp4_q8_K_block_k1<2, true>(row + (uint64_t)b * 8u * sizeof(block_mxfp4), xq + b);
    }
};

struct dot_mxfp4_w4 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_mxfp4_q8_K_block_k1<4, true>(row + (uint64_t)b * 8u * sizeof(block_mxfp4), xq + b);
    }
};

struct dot_nvfp4 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_nvfp4_q8_K_block(row + (uint64_t)b * 144u, xq + b);
    }
};

struct dot_iq2_s {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq2_s_q8_K_block((const block_iq2_s *)row + b, xq + b, cuda_iq2s_grid);
    }
};

struct dot_iq3_s {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq3_s_q8_K_block((const block_iq3_s *)row + b, xq + b, cuda_iq3s_grid);
    }
};

struct dot_iq4_nl {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        /* 8 iq4_nl blocks per 256-element q8_K block */
        return dev_dot_iq4_nl_q8_K_block(row + (uint64_t)b * 8u * sizeof(block_iq4_nl), xq + b);
    }
};

struct dot_iq1_s {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq1_s_q8_K_block((const block_iq1_s *)row + b, xq + b, cuda_iq1s_grid);
    }
};

struct dot_q5_1 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q5_1_q8_K_block(row + (uint64_t)b * 8u * sizeof(block_q5_1), xq + b);
    }
};

struct dot_q8_0 {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        /* 8 q8_0 blocks per 256-element q8_K block */
        return dev_dot_q8_0_q8_K_block(row + (uint64_t)b * 8u * sizeof(q8_0_block), xq + b);
    }
};

struct dot_iq4_xs {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_iq4_xs_q8_K_block((const block_iq4_xs *)row + b, xq + b);
    }
};

struct dot_q2_K {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q2_K_q8_K_block((const block_q2_K *)row + b, xq + b);
    }
};

struct dot_q3_K {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q3_K_q8_K_block((const block_q3_K *)row + b, xq + b);
    }
};

struct dot_q4_K {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q4_K_q8_K_block((const block_q4_K *)row + b, xq + b);
    }
};

/* Warp-cooperative K-quant dots: the whole warp walks each block
 * together, lanes on consecutive 4-byte quant words - coalesced loads
 * and zero idle lanes even on short rows (a 5120-wide row is only 20
 * blocks; the lane-per-block layout left 12 of 32 lanes idle and
 * strided the loads 144B apart). Returns this lane's float partial;
 * the caller warp-reduces once per row. */

struct wdot_q4_K {
    /* per-(block, lane) weight decode, done ONCE per block however many
     * tokens ride the tile */
    struct Prep {
        uint32_t vlo, vhi;
        float d, dmin;
        int sc1, sc2, m1, m2;
        uint32_t j, wi;
    };
    __device__ __forceinline__ static Prep prepare(const char *row, uint32_t b, uint32_t lane) {
        const block_q4_K *x = (const block_q4_K *)row + b;
        Prep p;
        /* qs = 32 words; lane w -> chunk j = w/8 (64 values), word w%8.
         * low nibbles pair with q8[j*64 + 4*(w%8)], high with +32. */
        p.j = lane >> 3;
        p.wi = (lane & 7u) << 2;
        const uint32_t v = *(const uint32_t *)(x->qs + 32 * p.j + p.wi);
        p.vlo = v & 0x0f0f0f0fu;
        p.vhi = (v >> 4) & 0x0f0f0f0fu;
        p.d = f16_to_f32(x->d);
        p.dmin = f16_to_f32(x->dmin);
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * p.j, x->scales, &sc1, &m1);
        k4_scale_min(2 * p.j + 1, x->scales, &sc2, &m2);
        p.sc1 = sc1; p.m1 = m1; p.sc2 = sc2; p.m2 = m2;
        return p;
    }
    __device__ __forceinline__ static float apply(const Prep &p, const block_q8_K *y, uint32_t b, uint32_t lane) {
        const block_q8_K *yb = y + b;
        const int8_t *q8 = yb->qs + 64 * p.j;
        const int s1 = __dp4a((int)p.vlo, *(const int32_t *)(q8 + p.wi), 0);
        const int s2 = __dp4a((int)p.vhi, *(const int32_t *)(q8 + 32 + p.wi), 0);
        float acc = p.d * yb->d * (float)(p.sc1 * s1 + p.sc2 * s2);
        if ((lane & 7u) == 0) {
            /* one lane per chunk carries the min term */
            acc -= p.dmin * yb->d *
                   (float)(p.m1 * (yb->bsums[4 * p.j] + yb->bsums[4 * p.j + 1]) +
                           p.m2 * (yb->bsums[4 * p.j + 2] + yb->bsums[4 * p.j + 3]));
        }
        return acc;
    }
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b, uint32_t lane) {
        return apply(prepare(row, b, lane), xq, b, lane);
    }
};

struct wdot_q6_K {
    struct Prep {
        int32_t va, vb;
        float d;
        int sca, scb;
        uint32_t off_a; /* q8 byte offset of the va word */
    };
    __device__ __forceinline__ static Prep prepare(const char *row, uint32_t b, uint32_t lane) {
        const block_q6_K *x = (const block_q6_K *)row + b;
        /* lane -> (chunk j of 128 values, i in {0,4..28}, low/high pair) */
        const uint32_t j = lane >> 4, i = (lane & 7u) << 2, hi = (lane >> 3) & 1u;
        /* block_q6_K is 210 bytes - rows are only 2-aligned, so the
         * quant words go through the byte loader (q8_K stays 4-aligned) */
        const uint8_t *ql = x->ql + 64 * j;
        const uint32_t h = load_u32_bytes(x->qh + 32 * j + i);
        const int8_t *sc = x->scales + 8 * j + 4 * hi;
        const uint32_t lo0 = load_u32_bytes(ql + i);
        const uint32_t lo1 = load_u32_bytes(ql + 32 + i);
        const uint32_t sub = i >> 4;
        Prep p;
        if (hi == 0) {
            p.va = __vsub4((int)((lo0 & 0x0f0f0f0fu) | (((h >> 0) & 0x03030303u) << 4)), 0x20202020);
            p.vb = __vsub4((int)((lo1 & 0x0f0f0f0fu) | (((h >> 2) & 0x03030303u) << 4)), 0x20202020);
        } else {
            p.va = __vsub4((int)(((lo0 >> 4) & 0x0f0f0f0fu) | (((h >> 4) & 0x03030303u) << 4)), 0x20202020);
            p.vb = __vsub4((int)(((lo1 >> 4) & 0x0f0f0f0fu) | (((h >> 6) & 0x03030303u) << 4)), 0x20202020);
        }
        p.d = f16_to_f32(x->d);
        p.sca = sc[0 + sub];
        p.scb = sc[2 + sub];
        p.off_a = 128 * j + 64 * hi + i;
        return p;
    }
    __device__ __forceinline__ static float apply(const Prep &p, const block_q8_K *y, uint32_t b, uint32_t lane) {
        const block_q8_K *yb = y + b;
        const int8_t *q8 = yb->qs + p.off_a;
        const int sa = __dp4a(p.va, *(const int32_t *)(q8), 0);
        const int sb = __dp4a(p.vb, *(const int32_t *)(q8 + 32), 0);
        return p.d * yb->d * (float)(p.sca * sa + p.scb * sb);
    }
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b, uint32_t lane) {
        return apply(prepare(row, b, lane), xq, b, lane);
    }
};

struct dot_q5_K {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q5_K_q8_K_block((const block_q5_K *)row + b, xq + b);
    }
};

/* q4_K plus the qh high-bit plane: q = nibble | (qh bit << 4), scales
 * and mins identical (k4_scale_min). Same lane layout as wdot_q4_K:
 * chunk j = lane/8 (64 values), word wi = 4*(lane%8). For chunk j the
 * low nibbles carry qh bit 2j, the high nibbles bit 2j+1, both indexed
 * by the value's position l = wi..wi+3 (qh is 32 bytes, reused across
 * chunks). block_q5_K is 176 bytes = 4-aligned rows, so the direct u32
 * loads q4_K uses are legal here too (q6_K's 210 needed byte loads).
 * Added for Qwen3.8-27B UD-Q4_K_XL, which ships attention and FFN
 * mostly Q5_K: the generic per-lane dot ran the dense FFN at 161ms a
 * token where ThinkingCap's wdot path takes 34ms. */
/* Warp-cooperative iq4_xs: sub-block ib = lane/4, four qs bytes per
 * lane (i = 4*(lane%4)), low nibbles pair with q8[32*ib + i], high with
 * q8[32*ib + 16 + i], both under the sub-block's single 6-bit scale.
 * Same codebook decode (iq4nl_lut4 + dp4a) as the per-lane dot; the
 * win is one BLOCK split across the warp instead of one block per
 * lane. No zero-tail guard: MatW contractions are 256-divisible by
 * keep_native and quantize_q8_k zero-pads, so there is no overread. */
struct wdot_iq4_xs {
    struct Prep {
        int32_t va, vb;
        float dl;
        uint32_t off; /* q8 byte offset of the va word */
    };
    __device__ __forceinline__ static Prep prepare(const char *row, uint32_t b, uint32_t lane) {
        const block_iq4_xs *x = (const block_iq4_xs *)row + b;
        const uint32_t ib = lane >> 2, i = (lane & 3u) << 2;
        const int ls = (int)(((x->scales_l[ib >> 1] >> (4 * (ib & 1u))) & 0xfu) |
                             (((x->scales_h >> (2 * ib)) & 3u) << 4)) - 32;
        const uint32_t b4 = *(const uint32_t *)(x->qs + 16 * ib + i);
        Prep p;
        p.va = iq4nl_lut4(b4 & 0x0f0f0f0fu);
        p.vb = iq4nl_lut4((b4 >> 4) & 0x0f0f0f0fu);
        p.dl = f16_to_f32(x->d) * (float)ls;
        p.off = 32 * ib + i;
        return p;
    }
    __device__ __forceinline__ static float apply(const Prep &p, const block_q8_K *y, uint32_t b, uint32_t lane) {
        (void)lane;
        const block_q8_K *yb = y + b;
        const int sa = __dp4a(p.va, *(const int32_t *)(yb->qs + p.off), 0);
        const int sb = __dp4a(p.vb, *(const int32_t *)(yb->qs + p.off + 16), 0);
        return p.dl * yb->d * (float)(sa + sb);
    }
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b, uint32_t lane) {
        return apply(prepare(row, b, lane), xq, b, lane);
    }
};

/* Warp-cooperative nvfp4: 32 lanes over a 256-value super-block = 4
 * nvfp4 blocks (8 lanes each); a lane owns half a 16-value sub-block:
 * one u32 of nibbles = 4 low values (q8 +0) and 4 high (q8 +8) under
 * one UE4M3 sub-scale. 36-byte blocks keep everything 4-aligned when
 * in_dim %% 256 == 0 (keep_native guarantees it). */
struct wdot_nvfp4 {
    struct Prep {
        int32_t va, vb;
        float dl;
        uint32_t off; /* q8 byte offset of the va word */
    };
    __device__ __forceinline__ static Prep prepare(const char *row, uint32_t b, uint32_t lane) {
        const uint32_t nb = lane >> 3, sub = (lane >> 1) & 3u, h = lane & 1u;
        const char *bp = row + (uint64_t)b * 144u + (uint64_t)nb * 36u;
        uint8_t e;
        memcpy(&e, bp + sub, 1);
        const uint32_t v = *(const uint32_t *)(bp + 4 + sub * 8 + h * 4);
        Prep p;
        p.va = mxfp4_lookup4(v & 0x0f0f0f0fu);
        p.vb = mxfp4_lookup4((v >> 4) & 0x0f0f0f0fu);
        p.dl = ue4m3_half(e);
        p.off = nb * 64 + sub * 16 + h * 4;
        return p;
    }
    __device__ __forceinline__ static float apply(const Prep &p, const block_q8_K *y, uint32_t b, uint32_t lane) {
        (void)lane;
        const block_q8_K *yb = y + b;
        const int sa = __dp4a(p.va, *(const int32_t *)(yb->qs + p.off), 0);
        const int sb = __dp4a(p.vb, *(const int32_t *)(yb->qs + p.off + 8), 0);
        return p.dl * yb->d * (float)(sa + sb);
    }
    /* The activation words a lane touches are fixed by the LANE, not by
     * the weight row (see prepare: off is a pure function of lane), so a
     * warp holding several rows can load them once and reuse. */
    struct Act { int32_t a, b; float d; };
    __device__ __forceinline__ static uint32_t act_off(uint32_t lane) {
        const uint32_t nb = lane >> 3, sub = (lane >> 1) & 3u, h = lane & 1u;
        return nb * 64 + sub * 16 + h * 4;
    }
    __device__ __forceinline__ static Act act(const block_q8_K *y, uint32_t off) {
        Act a;
        a.a = *(const int32_t *)(y->qs + off);
        a.b = *(const int32_t *)(y->qs + off + 8);
        a.d = y->d;
        return a;
    }
    __device__ __forceinline__ static float apply_act(const Prep &p, const Act &y) {
        return p.dl * y.d * (float)(__dp4a(p.va, y.a, 0) + __dp4a(p.vb, y.b, 0));
    }
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b, uint32_t lane) {
        return apply(prepare(row, b, lane), xq, b, lane);
    }
};

struct wdot_q5_K {
    struct Prep {
        uint32_t vlo, vhi;
        float d, dmin;
        int sc1, sc2, m1, m2;
        uint32_t j, wi;
    };
    __device__ __forceinline__ static Prep prepare(const char *row, uint32_t b, uint32_t lane) {
        const block_q5_K *x = (const block_q5_K *)row + b;
        Prep p;
        p.j = lane >> 3;
        p.wi = (lane & 7u) << 2;
        const uint32_t v = *(const uint32_t *)(x->qs + 32 * p.j + p.wi);
        const uint32_t h = *(const uint32_t *)(x->qh + p.wi);
        p.vlo = (v & 0x0f0f0f0fu) | (((h >> (2 * p.j)) & 0x01010101u) << 4);
        p.vhi = ((v >> 4) & 0x0f0f0f0fu) | (((h >> (2 * p.j + 1)) & 0x01010101u) << 4);
        p.d = f16_to_f32(x->d);
        p.dmin = f16_to_f32(x->dmin);
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * p.j, x->scales, &sc1, &m1);
        k4_scale_min(2 * p.j + 1, x->scales, &sc2, &m2);
        p.sc1 = sc1; p.m1 = m1; p.sc2 = sc2; p.m2 = m2;
        return p;
    }
    __device__ __forceinline__ static float apply(const Prep &p, const block_q8_K *y, uint32_t b, uint32_t lane) {
        const block_q8_K *yb = y + b;
        const int8_t *q8 = yb->qs + 64 * p.j;
        const int s1 = __dp4a((int)p.vlo, *(const int32_t *)(q8 + p.wi), 0);
        const int s2 = __dp4a((int)p.vhi, *(const int32_t *)(q8 + 32 + p.wi), 0);
        float acc = p.d * yb->d * (float)(p.sc1 * s1 + p.sc2 * s2);
        if ((lane & 7u) == 0) {
            acc -= p.dmin * yb->d *
                   (float)(p.m1 * (yb->bsums[4 * p.j] + yb->bsums[4 * p.j + 1]) +
                           p.m2 * (yb->bsums[4 * p.j + 2] + yb->bsums[4 * p.j + 3]));
        }
        return acc;
    }
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b, uint32_t lane) {
        return apply(prepare(row, b, lane), xq, b, lane);
    }
};

struct dot_q6_K {
    __device__ __forceinline__ static float block(const char *row, const block_q8_K *xq, uint32_t b) {
        return dev_dot_q6_K_q8_K_block((const block_q6_K *)row + b, xq + b);
    }
};

typedef struct {
    const void *gate;
    const void *up;
    const void *down;
    /* per-expert f32 bias vectors, NULL when the arch has none (gpt-oss is
     * the only one so far). gate/up are mid_dim long, down is out_dim. */
    const float *gate_b;
    const float *up_b;
    const float *down_b;
} ig_expert_ptrs;

/* ---- N1-S4d: device-side expert pointer gather ------------------------
 * The tier-routed decode path routes ON the device (router_select mode
 * 3) and never reads the selection back to the host, so the per-slot
 * ig_expert_ptrs array the slot-indexed MoE kernels consume is built
 * here instead of on the host. `table` is a per-tier [n_layer][n_expert]
 * array of resident triples, already offset to the layer's row; entries
 * for non-resident experts / non-full layers are all-NULL, which the MoE
 * kernels already treat as "not routed". One thread per slot.
 * (Lives below the ig_expert_ptrs definition on purpose: the sandbox has
 * no nvcc, so build.rs compiles this file declarations-only there and a
 * forward use of the struct only breaks on the real B200 build.) */
__global__ static void gather_ptrs_kernel(
        ig_expert_ptrs *out,          /* [n_slot] */
        const ig_expert_ptrs *table,  /* [n_expert] (this layer's row) */
        const int32_t *selected,      /* [n_slot] */
        uint32_t n_slot) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_slot) return;
    const int32_t e = selected[i];
    if (e >= 0) {
        out[i] = table[e];
    } else {
        out[i].gate = NULL;
        out[i].up = NULL;
        out[i].down = NULL;
        out[i].gate_b = NULL;
        out[i].up_b = NULL;
        out[i].down_b = NULL;
    }
}

/* A2.9 2-1: vLLM `moe_align_block_size` semantics, device side. Stable
 * per-expert grouping of the valid slots: expert_bounds[e]..expert_bounds[e+1]
 * is the contiguous run of slot indices routed to expert e, in slot order;
 * negative or out-of-range ids are dropped. n_valid is a device scalar. One
 * block / one thread keeps it deterministic; the decode path is small and the
 * expert count is capped at 1024 (dsv4 uses 256). The align only permutes
 * indices, so the expert numerics are unchanged. */
__global__ static void moe_align_kernel(
        const int32_t *selected,   /* [n_slot] */
        uint32_t n_slot,
        uint32_t n_expert,
        int32_t *bounds,           /* [n_expert + 1] */
        int32_t *sorted_pairs,     /* [n_slot] */
        uint32_t *n_valid) {
    __shared__ int32_t cursor[1024];
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t e = 0; e <= n_expert; ++e) bounds[e] = 0;
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = selected[i];
        if (e >= 0 && (uint32_t)e < n_expert) bounds[(uint32_t)e + 1] += 1;
    }
    for (uint32_t e = 0; e < n_expert; ++e) {
        bounds[e + 1] += bounds[e];
        cursor[e] = bounds[e];
    }
    uint32_t nv = 0;
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = selected[i];
        if (e >= 0 && (uint32_t)e < n_expert) {
            sorted_pairs[cursor[(uint32_t)e]++] = (int32_t)i;
            nv += 1;
        }
    }
    *n_valid = nv;
}

extern "C" int ig_moe_align(
        const void *selected_dev,  /* int32 [n_slot] */
        uint32_t n_slot,
        uint32_t n_expert,
        void *expert_bounds_dev,   /* int32 [n_expert + 1] */
        void *sorted_pairs_dev,    /* int32 [n_slot] */
        void *n_valid_dev) {        /* uint32 [1] */
    if (expert_bounds_dev == NULL || sorted_pairs_dev == NULL || n_valid_dev == NULL) return 0;
    if (n_expert == 0u || n_expert > 1024u) return 0;
    moe_align_kernel<<<1, 1>>>(
            (const int32_t *)selected_dev, n_slot, n_expert,
            (int32_t *)expert_bounds_dev, (int32_t *)sorted_pairs_dev,
            (uint32_t *)n_valid_dev);
    return cuda_ok(cudaGetLastError(), "moe align launch");
}

/* S4-lite-K2 (a): device-side expert compaction for the grouped-MMQ MoE path.
 * Device twin of the engine-side moe_mmq_group_masked (dsv4.rs) - the count /
 * prefix-sum / scatter arithmetic is the same, so both produce identical
 * expert_bounds / ids_dst / ids_src1_inv for the same input. Provenance: vLLM
 * moe_align_block_size (the bounds + sorted_pairs semantics already ported as
 * ig_moe_align above) plus llama.cpp mmid.cu, whose ids_src1 inverse map
 * (token slot -> compact row, write_inverse=true) is what MMQ's activation
 * scatter quantizer consumes.
 * selected[] carries GLOBAL expert ids; local_of_expert[] maps a global id to
 * its slab channel (-1 = not owned by this rank), so the compact columns are
 * indexed by slab channel. One block / one thread keeps the grouping
 * deterministic and capture-safe (decode shapes: <= 48 slots, <= 1024
 * channels). max_group is the largest compact group, the fail-loud witness
 * for the MMQ tile width. */
__global__ static void moe_mmq_sort_kernel(
        const int32_t *selected,          /* [n_slot] global expert ids, <0 masked */
        uint32_t n_slot,
        uint32_t n_expert,
        const int32_t *local_of_expert,   /* [n_expert] slab channel or -1 */
        uint32_t n_local,
        int32_t *bounds,                  /* [n_local + 1] */
        int32_t *ids_dst,                 /* [n_slot] compact row -> pair */
        int32_t *ids_inv,                 /* [n_slot] pair -> compact row, -1 masked */
        uint32_t *n_valid,                /* [1] */
        uint32_t *max_group) {            /* [1], may be NULL */
    __shared__ int32_t cursor[1024];
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t e = 0; e <= n_local; ++e) bounds[e] = 0;
    for (uint32_t i = 0; i < n_slot; ++i) ids_inv[i] = -1;
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = selected[i];
        if (e < 0 || (uint32_t)e >= n_expert) continue;
        const int32_t c = local_of_expert[(uint32_t)e];
        if (c >= 0 && (uint32_t)c < n_local) bounds[(uint32_t)c + 1] += 1;
    }
    for (uint32_t e = 0; e < n_local; ++e) {
        bounds[e + 1] += bounds[e];
        cursor[e] = bounds[e];
    }
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = selected[i];
        if (e < 0 || (uint32_t)e >= n_expert) continue;
        const int32_t c = local_of_expert[(uint32_t)e];
        if (c >= 0 && (uint32_t)c < n_local) {
            const int32_t row = cursor[(uint32_t)c]++;
            ids_dst[row] = (int32_t)i;
            ids_inv[i] = row;
        }
    }
    uint32_t nv = 0u, mg = 0u;
    for (uint32_t e = 0; e < n_local; ++e) {
        const uint32_t c = (uint32_t)(bounds[e + 1] - bounds[e]);
        if (c > mg) mg = c;
        nv += c;
    }
    *n_valid = nv;
    if (max_group != NULL) *max_group = mg;
}

extern "C" int ig_moe_mmq_sort(
        const void *selected_dev,        /* int32 [n_slot] global expert ids */
        uint32_t n_slot,
        uint32_t n_expert,
        const void *local_of_expert_dev, /* int32 [n_expert] slab channel or -1 */
        uint32_t n_local,
        void *bounds_dev,                /* int32 [n_local + 1] */
        void *ids_dst_dev,               /* int32 [n_slot] */
        void *ids_inv_dev,               /* int32 [n_slot] */
        void *n_valid_dev,               /* uint32 [1] */
        void *max_group_dev) {           /* uint32 [1], may be NULL */
    if (bounds_dev == NULL || ids_dst_dev == NULL || ids_inv_dev == NULL ||
        n_valid_dev == NULL || local_of_expert_dev == NULL)
        return 0;
    if (n_local == 0u || n_local > 1024u) return 0;
    moe_mmq_sort_kernel<<<1, 1>>>(
            (const int32_t *)selected_dev, n_slot, n_expert,
            (const int32_t *)local_of_expert_dev, n_local,
            (int32_t *)bounds_dev, (int32_t *)ids_dst_dev, (int32_t *)ids_inv_dev,
            (uint32_t *)n_valid_dev, (uint32_t *)max_group_dev);
    return cuda_ok(cudaGetLastError(), "moe mmq sort launch");
}

/* Host reference for ig_moe_mmq_sort (same arithmetic as the engine-side
 * moe_mmq_group_masked): counts -> exclusive prefix sum -> stable scatter, so
 * expert e owns compact rows bounds[e]..bounds[e+1] in pair order. */
static void moe_mmq_sort_ref(const int32_t *sel, uint32_t n_slot, uint32_t n_expert,
                             const int32_t *local_of, uint32_t n_local,
                             int32_t *bounds, int32_t *dst, int32_t *inv,
                             uint32_t *n_valid, uint32_t *max_group) {
    for (uint32_t e = 0; e <= n_local; ++e) bounds[e] = 0;
    for (uint32_t i = 0; i < n_slot; ++i) inv[i] = -1;
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = sel[i];
        if (e < 0 || (uint32_t)e >= n_expert) continue;
        const int32_t c = local_of[(uint32_t)e];
        if (c >= 0 && (uint32_t)c < n_local) bounds[(uint32_t)c + 1] += 1;
    }
    for (uint32_t e = 0; e < n_local; ++e) bounds[e + 1] += bounds[e];
    int32_t cursor[1024];
    for (uint32_t e = 0; e < n_local; ++e) cursor[e] = bounds[e];
    for (uint32_t i = 0; i < n_slot; ++i) {
        const int32_t e = sel[i];
        if (e < 0 || (uint32_t)e >= n_expert) continue;
        const int32_t c = local_of[(uint32_t)e];
        if (c >= 0 && (uint32_t)c < n_local) {
            dst[cursor[(uint32_t)c]] = (int32_t)i;
            inv[i] = cursor[(uint32_t)c];
            cursor[(uint32_t)c] += 1;
        }
    }
    uint32_t nv = 0u, mg = 0u;
    for (uint32_t e = 0; e < n_local; ++e) {
        const uint32_t c = (uint32_t)(bounds[e + 1] - bounds[e]);
        if (c > mg) mg = c;
        nv += c;
    }
    *n_valid = nv;
    *max_group = mg;
}

/* Deterministic cases: masked padding, non-owned ids, duplicate picks inside
 * one token, an all-masked layer and the single-channel slab. Compares the
 * device output byte for byte against the host reference and re-checks the
 * inverse-map / ordering invariants. */
static int moe_mmq_sort_selftest_one(uint32_t n_slot, uint32_t n_expert, uint32_t n_local,
                                     uint32_t n_tok, uint32_t n_used, uint32_t seed,
                                     uint32_t mask_every, int32_t dup_expert) {
    const uint32_t bounds_n = n_local + 1;
    int32_t * sel = (int32_t *)malloc(n_slot * sizeof(int32_t));
    int32_t * local_of = (int32_t *)malloc(n_expert * sizeof(int32_t));
    if (!sel || !local_of) { free(sel); free(local_of); return 0; }
    const int32_t local_base = (int32_t)((n_expert - n_local) / 2);
    for (uint32_t e = 0; e < n_expert; ++e) {
        local_of[e] = (e >= (uint32_t)local_base && e < (uint32_t)(local_base + (int32_t)n_local))
                          ? (int32_t)(e - (uint32_t)local_base) : -1;
    }
    uint32_t rnd = seed * 2654435761u + 1u;
    for (uint32_t i = 0; i < n_slot; ++i) {
        rnd = rnd * 1664525u + 1013904223u;
        if (mask_every && (i % mask_every) == 0) { sel[i] = -1; continue; }
        if (dup_expert >= 0) { sel[i] = dup_expert; continue; }
        /* 3/4 local, 1/4 non-owned: exercises the local_of filter both ways */
        if ((rnd >> 8) % 4u == 0u) {
            sel[i] = (int32_t)((rnd >> 16) % n_expert);
        } else {
            sel[i] = local_base + (int32_t)((rnd >> 16) % n_local);
        }
    }
    int32_t * h_bounds = (int32_t *)malloc(bounds_n * sizeof(int32_t));
    int32_t * h_dst = (int32_t *)malloc(n_slot * sizeof(int32_t));
    int32_t * h_inv = (int32_t *)malloc(n_slot * sizeof(int32_t));
    uint32_t h_nv = 0u, h_mg = 0u;
    moe_mmq_sort_ref(sel, n_slot, n_expert, local_of, n_local, h_bounds, h_dst, h_inv, &h_nv, &h_mg);

    void *sel_d = NULL, *lof_d = NULL, *b_d = NULL, *dst_d = NULL, *inv_d = NULL, *nv_d = NULL, *mg_d = NULL;
    int ok = cudaMalloc(&sel_d, n_slot * 4) == cudaSuccess &&
             cudaMalloc(&lof_d, n_expert * 4) == cudaSuccess &&
             cudaMalloc(&b_d, bounds_n * 4) == cudaSuccess &&
             cudaMalloc(&dst_d, n_slot * 4 + 64) == cudaSuccess &&
             cudaMalloc(&inv_d, n_slot * 4) == cudaSuccess &&
             cudaMalloc(&nv_d, 4) == cudaSuccess &&
             cudaMalloc(&mg_d, 4) == cudaSuccess &&
             cudaMemcpy(sel_d, sel, n_slot * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(lof_d, local_of, n_expert * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(dst_d, 0x7f, n_slot * 4 + 64) == cudaSuccess &&
             ig_moe_mmq_sort(sel_d, n_slot, n_expert, lof_d, n_local, b_d, dst_d, inv_d, nv_d, mg_d) &&
             cudaDeviceSynchronize() == cudaSuccess;
    if (ok) {
        int32_t g_bounds[1025];
        int32_t * g_dst = (int32_t *)malloc(n_slot * 4);
        int32_t * g_inv = (int32_t *)malloc(n_slot * 4);
        uint32_t g_nv = 0u, g_mg = 0u;
        ok = cudaMemcpy(g_bounds, b_d, bounds_n * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(g_dst, dst_d, n_slot * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(g_inv, inv_d, n_slot * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&g_nv, nv_d, 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&g_mg, mg_d, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (ok) {
            ok = g_nv == h_nv && g_mg == h_mg;
            for (uint32_t e = 0; ok && e < bounds_n; ++e) ok = g_bounds[e] == h_bounds[e];
            for (uint32_t i = 0; ok && i < n_slot; ++i) {
                ok = g_inv[i] == h_inv[i];
            }
            for (uint32_t c = 0; ok && c < h_nv; ++c) ok = g_dst[c] == h_dst[c];
            /* invariants: bounds monotone from 0, every compact row maps back */
            ok = ok && g_bounds[0] == 0 && g_bounds[n_local] == (int32_t)h_nv;
            for (uint32_t e = 0; ok && e < n_local; ++e) {
                ok = g_bounds[e] <= g_bounds[e + 1];
                for (int32_t c = g_bounds[e]; ok && c < g_bounds[e + 1]; ++c) {
                    ok = g_dst[c] >= 0 && (uint32_t)g_dst[c] < n_slot && g_inv[g_dst[c]] == c;
                }
            }
            for (uint32_t i = 0; ok && i < n_slot; ++i) {
                if (g_inv[i] >= 0) {
                    ok = g_dst[g_inv[i]] == (int32_t)i;
                } else {
                    const int32_t e = sel[i];
                    ok = e < 0 || (uint32_t)e >= n_expert || local_of[e] < 0;
                }
            }
        }
        free(g_dst); free(g_inv);
    }
    fprintf(stderr, "moe-mmq-sort selftest slots=%u experts=%u local=%u mask=%u dup=%d: %s (valid=%u max_group=%u)\n",
            n_slot, n_expert, n_local, mask_every, dup_expert, ok ? "PASS" : "FAIL", h_nv, h_mg);
    if (sel_d) cudaFree(sel_d);
    if (lof_d) cudaFree(lof_d);
    if (b_d) cudaFree(b_d);
    if (dst_d) cudaFree(dst_d);
    if (inv_d) cudaFree(inv_d);
    if (nv_d) cudaFree(nv_d);
    if (mg_d) cudaFree(mg_d);
    free(sel); free(local_of);
    free(h_bounds); free(h_dst); free(h_inv);
    return ok;
}

extern "C" int ig_moe_mmq_sort_selftest(void) {
    if (!moe_mmq_sort_selftest_one(48u, 256u, 32u, 8u, 6u, 1u, 7u, -1)) return 0;
    if (!moe_mmq_sort_selftest_one(48u, 256u, 32u, 8u, 6u, 2u, 0u, -1)) return 0;
    if (!moe_mmq_sort_selftest_one(48u, 256u, 32u, 8u, 6u, 3u, 1u, 5)) return 0;
    if (!moe_mmq_sort_selftest_one(48u, 256u, 32u, 8u, 6u, 4u, 1u, 0)) return 0;
    if (!moe_mmq_sort_selftest_one(16u, 64u, 1u, 4u, 4u, 5u, 3u, -1)) return 0;
    if (!moe_mmq_sort_selftest_one(8u, 8u, 8u, 2u, 4u, 6u, 1u, -1)) return 0;
    return 1;
}

extern "C" int ig_gather_ptrs(
        void *out_dev,           /* ig_expert_ptrs [n_slot] */
        const void *table_dev,   /* ig_expert_ptrs [n_expert] (layer row) */
        const void *selected_dev,/* int32 [n_slot] */
        uint32_t n_slot) {
    if (n_slot == 0) return 1;
    const uint32_t threads = 128;
    const uint32_t blocks = (n_slot + threads - 1) / threads;
    gather_ptrs_kernel<<<blocks, threads>>>(
            (ig_expert_ptrs *)out_dev, (const ig_expert_ptrs *)table_dev,
            (const int32_t *)selected_dev, n_slot);
    return cuda_ok(cudaGetLastError(), "gather ptrs launch");
}

/* A2.9 2-4: widen the engine's int32 selection to the int64 ids the DeepEP
 * dispatch ABI consumes, on the device, so the EP hook never uploads a host
 * copy of router_selected. */
__global__ static void cast_i32_i64_kernel(
        const int32_t *in, int64_t *out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (int64_t)in[i];
}

extern "C" int ig_cast_i32_i64(void *out_dev, const void *in_dev, uint32_t n) {
    if (n == 0) return 0;
    const uint32_t threads = 256;
    const uint32_t blocks = (n + threads - 1) / threads;
    cast_i32_i64_kernel<<<blocks, threads>>>((const int32_t *)in_dev, (int64_t *)out_dev, n);
    return cuda_ok(cudaGetLastError(), "cast i32 i64 launch");
}

/* A2.9 2-4: DeepEP returns per-slot LOCAL expert ids as int64 (-1 padding).
 * Map them to the engine's global int32 ids (local + rank base) on the device
 * so the post hook does not read recv_topk_idx back to the host. */
__global__ static void deepep_remap_kernel(
        const int64_t *in, int32_t *out, uint32_t n, int32_t base, int32_t n_expert) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t v = in[i];
    const int32_t g = (v < 0) ? -1 : (int32_t)v + base;
    /* The static-table gather has no upper bound check, so clamp any id the
     * dispatch could not have produced back to the NULL slot. */
    out[i] = (g >= 0 && g < n_expert) ? g : -1;
}

extern "C" int ig_deepep_remap(void *out_dev, const void *in_dev, uint32_t n, int32_t base,
                               int32_t n_expert) {
    if (n == 0) return 0;
    const uint32_t threads = 256;
    const uint32_t blocks = (n + threads - 1) / threads;
    deepep_remap_kernel<<<blocks, threads>>>((const int64_t *)in_dev, (int32_t *)out_dev, n, base,
                                             n_expert);
    return cuda_ok(cudaGetLastError(), "deepep remap launch");
}

template <typename DOT>
__global__ static void moe_pair_swiglu_kernel(
        float *mid,                     /* [n_tok][n_used][mid_dim] */
        const ig_expert_ptrs *ptrs, /* [n_tok][n_used] */
        const float *weights,           /* [n_tok][n_used] */
        const block_q8_K *xq,           /* [n_tok][in_dim/256] */
        uint32_t in_blocks,
        uint32_t mid_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,             /* gate and up share type+in_dim */
        uint32_t act_op) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    if (row >= mid_dim || slot >= n_used || token >= n_tok) return;

    const uint64_t slot_off = (uint64_t)token * n_used + slot;
    const uint64_t mid_off = slot_off * mid_dim + row;
    const ig_expert_ptrs p = ptrs[slot_off];
    if (!p.gate || !p.up) {
        if (lane == 0) mid[mid_off] = 0.0f;
        return;
    }

    const char *gate_row = (const char *)p.gate + (uint64_t)row * row_bytes;
    const char *up_row = (const char *)p.up + (uint64_t)row * row_bytes;
    const block_q8_K *token_xq = xq + (uint64_t)token * in_blocks;

    float acc_gate = 0.0f;
    float acc_up = 0.0f;
    for (uint32_t b = lane; b < in_blocks; b += 32u) {
        acc_gate += DOT::block(gate_row, token_xq, b);
        acc_up += DOT::block(up_row, token_xq, b);
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc_gate += __shfl_xor_sync(0xffffffffu, acc_gate, mask);
        acc_up += __shfl_xor_sync(0xffffffffu, acc_up, mask);
    }
    if (lane == 0) {
        /* per-expert bias lands on the projection output, i.e. before the
         * gate, and the router weight still multiplies the whole thing */
        if (p.gate_b) acc_gate += p.gate_b[row];
        if (p.up_b) acc_up += p.up_b[row];
        mid[mid_off] = ig_glu(acc_gate, acc_up, act_op) * weights[slot_off];
    }
}

template <typename DOT>
__global__ static void moe_down_kernel(
        float *out,                     /* [n_tok][out_dim] */
        const ig_expert_ptrs *ptrs, /* [n_tok][n_used] */
        const block_q8_K *midq,         /* [n_tok][n_used][mid_dim/256] */
        uint32_t mid_blocks,
        uint32_t out_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t token = blockIdx.y;
    if (row >= out_dim || token >= n_tok) return;

    const uint64_t slot_base = (uint64_t)token * n_used;
    float acc = 0.0f;
    for (uint32_t slot = 0; slot < n_used; slot++) {
        const ig_expert_ptrs p = ptrs[slot_base + slot];
        if (!p.down) continue;
        const char *down_row = (const char *)p.down + (uint64_t)row * row_bytes;
        const block_q8_K *slot_midq = midq + (slot_base + slot) * mid_blocks;
        for (uint32_t b = lane; b < mid_blocks; b += 32u) {
            acc += DOT::block(down_row, slot_midq, b);
        }
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) out[(uint64_t)token * out_dim + row] = acc;
}

/* ---- Stage-1.4 S4-lite-K1: geometry variants of the two expert kernels ---
 * Same body as the reference kernels above (same per-row lane mapping, same
 * per-lane accumulation order, same 5-step xor shuffle tree), only the CTA
 * shape changes: ROWS rows per CTA instead of four and __launch_bounds__ so
 * the compiler schedules for that block size. Default off; reached only
 * through IG_MOE_GEOM_MT. */
template <typename DOT, int ROWS>
__global__ static void __launch_bounds__(32 * ROWS) moe_pair_swiglu_geom_kernel(
        float *mid,                     /* [n_tok][n_used][mid_dim] */
        const ig_expert_ptrs *ptrs, /* [n_tok][n_used] */
        const float *weights,           /* [n_tok][n_used] */
        const block_q8_K *xq,           /* [n_tok][in_dim/256] */
        uint32_t in_blocks,
        uint32_t mid_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,             /* gate and up share type+in_dim */
        uint32_t act_op) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t slot = blockIdx.y;
    const uint32_t token = blockIdx.z;
    if (row >= mid_dim || slot >= n_used || token >= n_tok) return;

    const uint64_t slot_off = (uint64_t)token * n_used + slot;
    const uint64_t mid_off = slot_off * mid_dim + row;
    const ig_expert_ptrs p = ptrs[slot_off];
    if (!p.gate || !p.up) {
        if (lane == 0) mid[mid_off] = 0.0f;
        return;
    }

    const char *gate_row = (const char *)p.gate + (uint64_t)row * row_bytes;
    const char *up_row = (const char *)p.up + (uint64_t)row * row_bytes;
    const block_q8_K *token_xq = xq + (uint64_t)token * in_blocks;

    float acc_gate = 0.0f;
    float acc_up = 0.0f;
    for (uint32_t b = lane; b < in_blocks; b += 32u) {
        acc_gate += DOT::block(gate_row, token_xq, b);
        acc_up += DOT::block(up_row, token_xq, b);
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc_gate += __shfl_xor_sync(0xffffffffu, acc_gate, mask);
        acc_up += __shfl_xor_sync(0xffffffffu, acc_up, mask);
    }
    if (lane == 0) {
        if (p.gate_b) acc_gate += p.gate_b[row];
        if (p.up_b) acc_up += p.up_b[row];
        mid[mid_off] = ig_glu(acc_gate, acc_up, act_op) * weights[slot_off];
    }
}

template <typename DOT, int ROWS>
__global__ static void __launch_bounds__(32 * ROWS) moe_down_geom_kernel(
        float *out,                     /* [n_tok][out_dim] */
        const ig_expert_ptrs *ptrs, /* [n_tok][n_used] */
        const block_q8_K *midq,         /* [n_tok][n_used][mid_dim/256] */
        uint32_t mid_blocks,
        uint32_t out_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t token = blockIdx.y;
    if (row >= out_dim || token >= n_tok) return;

    const uint64_t slot_base = (uint64_t)token * n_used;
    float acc = 0.0f;
    for (uint32_t slot = 0; slot < n_used; slot++) {
        const ig_expert_ptrs p = ptrs[slot_base + slot];
        if (!p.down) continue;
        const char *down_row = (const char *)p.down + (uint64_t)row * row_bytes;
        const block_q8_K *slot_midq = midq + (slot_base + slot) * mid_blocks;
        for (uint32_t b = lane; b < mid_blocks; b += 32u) {
            acc += DOT::block(down_row, slot_midq, b);
        }
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) out[(uint64_t)token * out_dim + row] = acc;
}


enum {
    DS_QUANT_Q2_K = 0,
    DS_QUANT_IQ2_XXS = 1,
    DS_QUANT_Q4_K = 2,
    DS_QUANT_Q5_K = 3,
    DS_QUANT_Q6_K = 4,
    DS_QUANT_Q3_K = 5,
    DS_QUANT_IQ2_XS = 6,
    DS_QUANT_IQ3_XXS = 7,
    DS_QUANT_Q4_0 = 8,
    DS_QUANT_Q5_1 = 9,
    DS_QUANT_Q8_0 = 10,
    DS_QUANT_IQ4_XS = 11,
    DS_QUANT_MXFP4 = 12,
    DS_QUANT_IQ4_NL = 13,
    DS_QUANT_IQ3_S = 14,
    DS_QUANT_IQ2_S = 15,
    DS_QUANT_IQ1_S = 16,
    DS_QUANT_NVFP4 = 17,
};

/* ---- grouped batch MoE: amortize weight reads across the prefill batch.
 * The plain kernels re-read each expert row once per (token, slot); in a
 * 256-token chunk an expert typically serves ~10 tokens, so rows are read
 * ~10x. Here tokens are grouped by expert (CSR: starts[], pairs[] packing
 * token*256+slot), each block stages its weight rows in shared memory
 * ONCE, and all of the group's tokens dot against the staged copy. Same
 * DOT templates, so every quant format inherits it. Down partials land in
 * mid-layout [token][slot][out_dim] and a deterministic slot-sum follows
 * (no atomics: prefill logits stay reproducible).
 *
 * What actually pays here is amortizing DEQUANT, not the raw weight reads,
 * so the win scales with how costly the format is to unpack. Measured
 * 2026-07-24 on a 728-token prompt, grouped vs IG_NO_GROUPED: Hy3
 * iq2_xxs 24.3s vs 31.7s (1.31x), Laguna Q2K 6.39s vs 6.39s (nothing).
 * Cheap-unpack K-quants get no benefit because L2 already absorbs the
 * re-reads; do not assume this path is load-bearing on every model. */

#define DS_GROUP_SMEM 49152 /* dynamic smem default ceiling */

template <typename DOT>
__global__ static void moe_pair_swiglu_grouped_kernel(
        float *mid,                     /* [n_tok][n_used][mid_dim] */
        const ig_expert_ptrs *gptrs, /* [n_group] */
        const uint32_t *starts,          /* [n_group+1] */
        const uint32_t *pairs,           /* token*16+slot (n_used <= 16) */
        const float *weights,            /* [n_tok][n_used] */
        const block_q8_K *xq,            /* [n_tok][in_blocks] */
        uint32_t in_blocks,
        uint32_t mid_dim,
        uint32_t n_used,
        uint64_t row_bytes,
        uint32_t act_op) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t group = blockIdx.y;
    const ig_expert_ptrs p = gptrs[group];
    if (!p.gate || !p.up) return;
    extern __shared__ char smem[];
    char *gate_s = smem + (uint64_t)threadIdx.y * 2u * row_bytes;
    char *up_s = gate_s + row_bytes;
    if (row < mid_dim) {
        const char *gate_g = (const char *)p.gate + (uint64_t)row * row_bytes;
        const char *up_g = (const char *)p.up + (uint64_t)row * row_bytes;
        for (uint32_t b = lane; b < row_bytes; b += 32u) {
            gate_s[b] = gate_g[b];
            up_s[b] = up_g[b];
        }
    }
    __syncwarp();
    if (row >= mid_dim) return;
    const uint32_t s0 = starts[group], s1 = starts[group + 1];
    for (uint32_t i = s0; i < s1; i++) {
        const uint32_t pr = pairs[i];
        const uint32_t token = pr >> 4;
        const uint32_t slot = pr & 0x0fu;
        const block_q8_K *txq = xq + (uint64_t)token * in_blocks;
        float ag = 0.0f, au = 0.0f;
        for (uint32_t b = lane; b < in_blocks; b += 32u) {
            ag += DOT::block(gate_s, txq, b);
            au += DOT::block(up_s, txq, b);
        }
        #pragma unroll
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            ag += __shfl_xor_sync(0xffffffffu, ag, mask);
            au += __shfl_xor_sync(0xffffffffu, au, mask);
        }
        if (lane == 0) {
            if (p.gate_b) ag += p.gate_b[row];
            if (p.up_b) au += p.up_b[row];
            mid[((uint64_t)token * n_used + slot) * mid_dim + row] =
                ig_glu(ag, au, act_op) * weights[(uint64_t)token * n_used + slot];
        }
    }
}

template <typename DOT>
__global__ static void moe_down_grouped_kernel(
        float *partial,                  /* [n_tok][n_used][out_dim] */
        const ig_expert_ptrs *gptrs,
        const uint32_t *starts,
        const uint32_t *pairs,
        const block_q8_K *midq,          /* [n_tok][n_used][mid_blocks] */
        uint32_t mid_blocks,
        uint32_t out_dim,
        uint32_t n_used,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t group = blockIdx.y;
    const ig_expert_ptrs p = gptrs[group];
    if (!p.down) return;
    extern __shared__ char smem[];
    char *down_s = smem + (uint64_t)threadIdx.y * row_bytes;
    if (row < out_dim) {
        const char *down_g = (const char *)p.down + (uint64_t)row * row_bytes;
        for (uint32_t b = lane; b < row_bytes; b += 32u) {
            down_s[b] = down_g[b];
        }
    }
    __syncwarp();
    if (row >= out_dim) return;
    const uint32_t s0 = starts[group], s1 = starts[group + 1];
    for (uint32_t i = s0; i < s1; i++) {
        const uint32_t pr = pairs[i];
        const uint32_t token = pr >> 4;
        const uint32_t slot = pr & 0x0fu;
        const block_q8_K *smq = midq + ((uint64_t)token * n_used + slot) * mid_blocks;
        float acc = 0.0f;
        for (uint32_t b = lane; b < mid_blocks; b += 32u) {
            acc += DOT::block(down_s, smq, b);
        }
        #pragma unroll
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            acc += __shfl_xor_sync(0xffffffffu, acc, mask);
        }
        if (lane == 0) {
            partial[((uint64_t)token * n_used + slot) * out_dim + row] = acc;
        }
    }
}

/* deterministic slot reduce: out[t][r] = sum_s partial[t][s][r]; slots
 * with NULL down never wrote - engine zeroes partial for those first */
__global__ static void moe_slot_sum_kernel(
        float *out, const float *partial, uint32_t out_dim, uint32_t n_used,
        uint32_t n_tok) {
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_tok * out_dim;
    if (gid >= total) return;
    const uint32_t token = (uint32_t)(gid / out_dim);
    const uint32_t row = (uint32_t)(gid - (uint64_t)token * out_dim);
    float acc = 0.0f;
    for (uint32_t s = 0; s < n_used; s++) {
        acc += partial[((uint64_t)token * n_used + s) * out_dim + row];
    }
    out[gid] = acc;
}

/* S4-lite-K2 (a): masked sibling of moe_slot_sum_kernel. The grouped MMQ
 * down projection only writes the compact (valid) pairs and leaves every
 * masked pair row untouched, so the reduction has to drop those slots instead
 * of reading stale data: `inv[t*n_used+s] < 0` marks a padded slot (llama.cpp
 * ids_src1_inv semantics). A valid slot sums its own pair row, so the result
 * is bit-identical to the unmasked reduce over the pairs the compaction kept. */
__global__ static void moe_slot_sum_masked_kernel(
        float *out, const float *partial, const int32_t *ids_inv, uint32_t out_dim,
        uint32_t n_used, uint32_t n_tok) {
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_tok * out_dim;
    if (gid >= total) return;
    const uint32_t token = (uint32_t)(gid / out_dim);
    const uint32_t row = (uint32_t)(gid - (uint64_t)token * out_dim);
    float acc = 0.0f;
    for (uint32_t s = 0; s < n_used; s++) {
        if (ids_inv[(uint64_t)token * n_used + s] < 0) continue;
        acc += partial[((uint64_t)token * n_used + s) * out_dim + row];
    }
    out[gid] = acc;
}

/* ---- mmq-style tensor-core MoE (sm_80+, phase 3) -----------------------
 * The grouped CSR already amortizes weight traffic across a prefill
 * chunk's tokens; here it also amortizes DEQUANT: each block unpacks one
 * superblock of its 16 weight rows to int8 in shared memory (plus a
 * per-16-chunk float scale), then every token tile consumes the unpacked
 * copy through mma.m16n8k16 s8s8s32, rescaling per chunk in registers
 * via the documented PTX fragment mapping. k=16 chunks make ONE uniform
 * inner loop legal for every quant format - per-format code is only the
 * 16-element unpacker. v1 formats: iq2_xxs (Hy3/GLM routed experts). */

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ static void mma_s8_16x8x16(
        int32_t d[4], const int32_t a[2], const int32_t b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

/* unpacker functors: 16 elements (chunk c of a 256-superblock) of one
 * row into int8[16] + one float scale + one float min offset. The chunk
 * dot is scale * sumi - minoff * bsum (bsum = the activation chunk's
 * int sum, q8_K keeps one per 16 elements); HAS_MIN=false formats leave
 * minoff untouched and the harness compiles the bsum term out. */
struct unpack_iq2_xxs {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq2_xxs);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq2_xxs *x = (const block_iq2_xxs *)block;
        const uint16_t *q2 = x->qs + (c >> 1) * 4u;
        const uint32_t aux0 = (uint32_t)q2[0] | ((uint32_t)q2[1] << 16);
        const uint32_t aux1 = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
        const uint32_t h = c & 1u;
        dev_iq2_i8x8_lut(cuda_iq2xxs_grid, cuda_ksigns_iq2xs,
                         (uint8_t)((aux0 >> (16u * h)) & 0xffu),
                         (aux1 >> (14u * h)) & 127u, &out[0], &out[1]);
        dev_iq2_i8x8_lut(cuda_iq2xxs_grid, cuda_ksigns_iq2xs,
                         (uint8_t)((aux0 >> (16u * h + 8u)) & 0xffu),
                         (aux1 >> (14u * h + 7u)) & 127u, &out[2], &out[3]);
        const float ls = (float)(2u * (aux1 >> 28) + 1u);
        *scale = 0.125f * f16_to_f32(x->d) * ls;
    }
};

struct unpack_iq2_xs {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq2_xs);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq2_xs *x = (const block_iq2_xs *)block;
        const uint32_t g = c >> 1;
        const uint32_t h = c & 1u;
        #pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            const uint16_t q = x->qs[g * 4u + h * 2u + j];
            const uint64_t gr = cuda_iq2xs_grid[q & 511u];
            const uint32_t sgn = dev_unpack_iq2_signs(cuda_ksigns_iq2xs[q >> 9]);
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            out[j * 2u] = __vsub4((int32_t)(uint32_t)gr ^ sm0, sm0);
            out[j * 2u + 1u] = __vsub4((int32_t)(uint32_t)(gr >> 32) ^ sm1, sm1);
        }
        const float ls = (float)(2u * ((x->scales[g] >> (4u * h)) & 0x0fu) + 1u);
        *scale = 0.125f * f16_to_f32(x->d) * ls;
    }
};

struct unpack_iq3_xxs {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq3_xxs);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq3_xxs *x = (const block_iq3_xxs *)block;
        const uint32_t g = c >> 1;
        const uint32_t h = c & 1u;
        uint32_t aux;
        memcpy(&aux, x->qs + 64u + 4u * g, 4u);
        #pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            const uint32_t sj = h * 2u + j; /* sub-group of 8 within g */
            const uint32_t sgn = dev_unpack_iq2_signs(
                    cuda_ksigns_iq2xs[(aux >> (7u * sj)) & 127u]);
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            uint32_t g0, g1;
            memcpy(&g0, &cuda_iq3xxs_grid[x->qs[g * 8u + sj * 2u]], 4u);
            memcpy(&g1, &cuda_iq3xxs_grid[x->qs[g * 8u + sj * 2u + 1u]], 4u);
            out[j * 2u] = __vsub4((int32_t)g0 ^ sm0, sm0);
            out[j * 2u + 1u] = __vsub4((int32_t)g1 ^ sm1, sm1);
        }
        *scale = f16_to_f32(x->d) * (0.5f + (float)(aux >> 28)) * 0.5f;
    }
};

struct unpack_iq2_s {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq2_s);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq2_s *x = (const block_iq2_s *)block;
        const uint32_t g = c >> 1;   /* group of 32 */
        const uint32_t h = c & 1u;   /* which half -> which scale nibble */
        const uint8_t *sgn_base = x->qs + DS_QK_K / 8;
        const uint32_t qh = x->qh[g];
        #pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t j = h * 2u + k; /* sub-group of 8 within g */
            const uint32_t idx = (uint32_t)x->qs[g * 4u + j]
                               | ((qh << (8u - 2u * j)) & 0x300u);
            const uint64_t gr = cuda_iq2s_grid[idx];
            const uint32_t sgn = (uint32_t)sgn_base[g * 4u + j] * 0x01010101u;
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            out[k * 2u] = __vsub4((int32_t)(uint32_t)gr ^ sm0, sm0);
            out[k * 2u + 1u] = __vsub4((int32_t)(uint32_t)(gr >> 32) ^ sm1, sm1);
        }
        const uint32_t n = h ? (uint32_t)(x->scales[g] >> 4) : (uint32_t)(x->scales[g] & 0x0f);
        *scale = 0.125f * f16_to_f32(x->d) * (float)(2u * n + 1u);
    }
};

struct unpack_iq1_s {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq1_s);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq1_s *x = (const block_iq1_s *)block;
        const uint32_t g = c >> 1;   /* group of 32 */
        const uint32_t h = c & 1u;   /* which half of it */
        const uint32_t qh = x->qh[g];
        const int32_t dsign = (qh & 0x8000u) ? (int32_t)0xffffffffu : 0x01010101;
        #pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t j = h * 2u + k; /* sub-group of 8 within g */
            const uint64_t gr = cuda_iq1s_grid[(uint32_t)x->qs[g * 4u + j]
                                               | (((qh >> (3u * j)) & 7u) << 8)];
            out[k * 2u] = __vadd4((int32_t)(((uint32_t)gr << 3) & 0xf8f8f8f8u), dsign);
            out[k * 2u + 1u] = __vadd4((int32_t)(((uint32_t)(gr >> 32) << 3) & 0xf8f8f8f8u), dsign);
        }
        *scale = 0.125f * f16_to_f32(x->d) * (float)(2u * ((qh >> 12) & 7u) + 1u);
    }
};

struct unpack_iq3_s {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq3_s);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq3_s *x = (const block_iq3_s *)block;
        const uint32_t g = c >> 1;      /* group of 32 */
        const uint32_t h = c & 1u;      /* which half of it */
        const uint32_t qh = x->qh[g];
        #pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            const uint32_t l = h * 2u + j; /* sub-group of 8 within g */
            const uint32_t i0 = (uint32_t)x->qs[g * 8u + l * 2u]
                              | ((qh << (8u - 2u * l)) & 256u);
            const uint32_t i1 = (uint32_t)x->qs[g * 8u + l * 2u + 1u]
                              | ((qh << (7u - 2u * l)) & 256u);
            const uint32_t sgn = (uint32_t)x->signs[g * 4u + l] * 0x01010101u;
            const int32_t sm0 = __vcmpne4(sgn & 0x08040201u, 0);
            const int32_t sm1 = __vcmpne4(sgn & 0x80402010u, 0);
            uint32_t g0, g1;
            memcpy(&g0, &cuda_iq3s_grid[i0], 4u);
            memcpy(&g1, &cuda_iq3s_grid[i1], 4u);
            out[j * 2u] = __vsub4((int32_t)g0 ^ sm0, sm0);
            out[j * 2u + 1u] = __vsub4((int32_t)g1 ^ sm1, sm1);
        }
        const uint32_t sc = (g & 1u) ? (uint32_t)(x->scales[g >> 1] >> 4)
                                     : (uint32_t)(x->scales[g >> 1] & 0xf);
        *scale = f16_to_f32(x->d) * (float)(1u + 2u * sc);
    }
};

struct unpack_q4_0 {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = 8u * sizeof(block_q4_0);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_q4_0 *x = (const block_q4_0 *)block + (c >> 1);
        const uint32_t shift = (c & 1u) * 4u; /* low / high nibbles */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, x->qs + j * 4u, 4u);
            /* (nib - 8) per byte lane */
            out[j] = __vsub4((int32_t)((v >> shift) & 0x0f0f0f0fu), 0x08080808);
        }
        *scale = f16_to_f32(x->d);
    }
};

struct unpack_q8_0 {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = 8u * sizeof(q8_0_block);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const q8_0_block *x = (const q8_0_block *)block + (c >> 1);
        const int8_t *q = x->q + (c & 1u) * 16u; /* 2-byte aligned */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) memcpy(&out[j], q + j * 4u, 4u);
        *scale = f16_to_f32(x->scale_f16);
    }
};

struct unpack_iq4_xs {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = sizeof(block_iq4_xs);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_iq4_xs *x = (const block_iq4_xs *)block;
        const uint32_t s = c >> 1;
        const uint32_t shift = (c & 1u) * 4u;
        /* one word load + one packed lookup per 4 values, mirroring
         * unpack_mxfp4 below; the byte-at-a-time version did 4 separate
         * loads and 4 scalar lookups for the same work */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, x->qs + s * 16u + j * 4u, 4u);
            out[j] = iq4nl_lut4((v >> shift) & 0x0f0f0f0fu);
        }
        const int ls = (int)(((x->scales_l[s >> 1] >> (4u * (s & 1u))) & 0xfu) |
                             (((x->scales_h >> (2u * s)) & 3u) << 4u)) - 32;
        *scale = f16_to_f32(x->d) * (float)ls;
    }
};

struct unpack_iq4_nl {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = 8u * sizeof(block_iq4_nl);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const char *bp = block + (uint64_t)(c >> 1) * sizeof(block_iq4_nl);
        uint16_t d16;
        memcpy(&d16, bp, 2);
        const uint32_t shift = (c & 1u) * 4u; /* low / high nibbles */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, bp + 2 + j * 4u, 4u);
            out[j] = iq4nl_lut4((v >> shift) & 0x0f0f0f0fu);
        }
        *scale = f16_to_f32(d16);
    }
};

struct unpack_mxfp4 {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = 8u * sizeof(block_mxfp4);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const char *bp = block + (uint64_t)(c >> 1) * sizeof(block_mxfp4);
        uint8_t e;
        memcpy(&e, bp, 1);
        const uint32_t shift = (c & 1u) * 4u; /* low / high nibbles */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, bp + 1 + j * 4u, 4u);
            out[j] = mxfp4_lookup4((v >> shift) & 0x0f0f0f0fu);
        }
        *scale = mxfp4_scale_half(e);
    }
};

/* minima formats: chunk dot = scale*sumi - minoff*bsum. q5_1 ADDS its
 * offset m (minoff = -m folds the sign). */
struct unpack_q5_1 {
    static const bool HAS_MIN = true;
    static const uint32_t SB_BYTES = 8u * sizeof(block_q5_1);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        const block_q5_1 *x = (const block_q5_1 *)block + (c >> 1);
        uint32_t qh;
        memcpy(&qh, &x->qh, 4u);
        const uint32_t hs = (c & 1u) * 16u; /* qh bit base for this half */
        const uint32_t shift = (c & 1u) * 4u;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, x->qs + j * 4u, 4u);
            const uint32_t hb = (((qh >> (hs + j * 4u + 0u)) & 1u) << 4)
                              | (((qh >> (hs + j * 4u + 1u)) & 1u) << 12)
                              | (((qh >> (hs + j * 4u + 2u)) & 1u) << 20)
                              | (((qh >> (hs + j * 4u + 3u)) & 1u) << 28);
            out[j] = (int32_t)(((v >> shift) & 0x0f0f0f0fu) | hb);
        }
        *scale = f16_to_f32(x->d);
        *minoff = -f16_to_f32(x->m);
    }
};

struct unpack_q2_K {
    static const bool HAS_MIN = true;
    static const uint32_t SB_BYTES = sizeof(block_q2_K);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        const block_q2_K *x = (const block_q2_K *)block;
        const uint32_t boff = (c >> 3u) * 32u + (c & 1u) * 16u;
        const uint32_t shift = 2u * ((c >> 1u) & 3u);
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, x->qs + boff + j * 4u, 4u);
            out[j] = (int32_t)((v >> shift) & 0x03030303u);
        }
        const uint32_t sb = x->scales[c]; /* 16 sub-blocks == 16 chunks */
        *scale = f16_to_f32(x->d) * (float)(sb & 0xfu);
        *minoff = f16_to_f32(x->dmin) * (float)(sb >> 4);
    }
};

struct unpack_q3_K {
    static const bool HAS_MIN = false; /* centered by hmask, no minima */
    static const uint32_t SB_BYTES = sizeof(block_q3_K);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_q3_K *x = (const block_q3_K *)block;
        const uint32_t boff = (c >> 3u) * 32u + (c & 1u) * 16u;
        const uint32_t shift = 2u * ((c >> 1u) & 3u);
        const uint32_t hbit = c >> 1u;      /* hmask bit for this chunk */
        const uint32_t hoff = (c & 1u) * 16u;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v, h;
            memcpy(&v, x->qs + boff + j * 4u, 4u);
            memcpy(&h, x->hmask + hoff + j * 4u, 4u);
            /* q = lo2 - (hbit set ? 0 : 4) */
            const int32_t miss = __vcmpeq4((int32_t)((h >> hbit) & 0x01010101u), 0);
            out[j] = __vsub4((int32_t)((v >> shift) & 0x03030303u),
                             (int32_t)(0x04040404u & (uint32_t)miss));
        }
        int8_t sc[16];
        k3_unpack_scales(x->scales, sc);
        *scale = f16_to_f32(x->d) * (float)sc[c];
    }
};

struct unpack_q6_K {
    static const bool HAS_MIN = false; /* centered -32, signed scales */
    static const uint32_t SB_BYTES = sizeof(block_q6_K);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const block_q6_K *x = (const block_q6_K *)block;
        const uint32_t k = c >> 3u;       /* 128-element half */
        const uint32_t cc = c & 7u;       /* chunk within the half */
        const uint32_t qq = cc >> 1u;     /* quarter: q1/q2/q3/q4 region */
        const uint32_t loff = k * 64u + (qq & 1u) * 32u + (cc & 1u) * 16u;
        const uint32_t hoff = k * 32u + (cc & 1u) * 16u;
        const uint32_t lsh = (qq >> 1u) * 4u;
        const uint32_t hsh = qq * 2u;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v, h; /* 210-byte blocks: 2-aligned, memcpy only */
            memcpy(&v, x->ql + loff + j * 4u, 4u);
            memcpy(&h, x->qh + hoff + j * 4u, 4u);
            const uint32_t q = ((v >> lsh) & 0x0f0f0f0fu)
                             | (((h >> hsh) & 0x03030303u) << 4);
            out[j] = __vsub4((int32_t)q, 0x20202020);
        }
        *scale = f16_to_f32(x->d) * (float)x->scales[c];
    }
};

/* nvfp4 for the MMA path: 144B superblock = 4 blocks x 36B, each block
 * 4 UE4M3 scale bytes then 32 nibble bytes. chunk c of 16 values maps to
 * block c>>2, sub-block c&3; within a sub-block the low nibbles are
 * values 0..7 and the high nibbles 8..15, so the two 4-byte words give
 * out[0]=v0..3, out[1]=v4..7 (lows) and out[2]=v8..11, out[3]=v12..15
 * (highs). The doubled-e2m1 codebook decodes to int8 and ue4m3_half
 * carries the compensating 0.5, so there is no min term. */
struct unpack_nvfp4 {
    static const bool HAS_MIN = false;
    static const uint32_t SB_BYTES = 144u;
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        (void)minoff;
        const uint32_t nb = c >> 2, sub = c & 3u;
        const char *bp = block + (uint64_t)nb * 36u;
        uint8_t e;
        memcpy(&e, bp + sub, 1);
        *scale = ue4m3_half(e);
        const uint32_t w0 = load_u32_bytes((const uint8_t *)(bp + 4u + sub * 8u));
        const uint32_t w1 = load_u32_bytes((const uint8_t *)(bp + 4u + sub * 8u + 4u));
        out[0] = mxfp4_lookup4(w0 & 0x0f0f0f0fu);
        out[1] = mxfp4_lookup4(w1 & 0x0f0f0f0fu);
        out[2] = mxfp4_lookup4((w0 >> 4) & 0x0f0f0f0fu);
        out[3] = mxfp4_lookup4((w1 >> 4) & 0x0f0f0f0fu);
    }
};

struct unpack_q4_K {
    static const bool HAS_MIN = true;
    static const uint32_t SB_BYTES = sizeof(block_q4_K);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        const block_q4_K *x = (const block_q4_K *)block;
        const uint32_t s = c >> 1u;                       /* sub-block 0..7 */
        const uint32_t boff = (s >> 1u) * 32u + (c & 1u) * 16u;
        const uint32_t shift = (s & 1u) * 4u;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v;
            memcpy(&v, x->qs + boff + j * 4u, 4u);
            out[j] = (int32_t)((v >> shift) & 0x0f0f0f0fu);
        }
        uint8_t sc, m;
        k4_scale_min(s, x->scales, &sc, &m);
        *scale = f16_to_f32(x->d) * (float)sc;
        *minoff = f16_to_f32(x->dmin) * (float)m;
    }
};

struct unpack_q5_K {
    static const bool HAS_MIN = true;
    static const uint32_t SB_BYTES = sizeof(block_q5_K);
    __device__ __forceinline__ static void chunk16(
            const char *block, uint32_t c, int32_t out[4], float *scale, float *minoff) {
        const block_q5_K *x = (const block_q5_K *)block;
        const uint32_t s = c >> 1u;
        const uint32_t boff = (s >> 1u) * 32u + (c & 1u) * 16u;
        const uint32_t shift = (s & 1u) * 4u;
        const uint32_t hoff = (c & 1u) * 16u; /* qh byte base (no j advance) */
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t v, h;
            memcpy(&v, x->qs + boff + j * 4u, 4u);
            memcpy(&h, x->qh + hoff + j * 4u, 4u);
            const uint32_t hb = ((h >> s) & 0x01010101u) << 4;
            out[j] = (int32_t)(((v >> shift) & 0x0f0f0f0fu) | hb);
        }
        uint8_t sc, m;
        k4_scale_min(s, x->scales, &sc, &m);
        *scale = f16_to_f32(x->d) * (float)sc;
        *minoff = f16_to_f32(x->dmin) * (float)m;
    }
};

#define DS_MMA_TPW 4u /* token tiles per warp: 8 warps x 4 x 8 = 256 */

/* One block: 16 weight rows of one expert group vs all its tokens.
 * kind 0 = pair (gate+up staged interleaved, swiglu+route-weight at the
 * end), kind 1 = down (midq activations, partial write for slot-sum). */
template <int KIND, typename UNPACK>
__global__ static void moe_grouped_mma_kernel(
        float *out,                      /* pair: mid / down: partial */
        const ig_expert_ptrs *gptrs,
        const uint32_t *starts,
        const uint32_t *pairs,
        const float *weights,            /* [n_tok][n_used] (pair only) */
        const void *actq,                /* block_q8_K rows */
        uint32_t n_blocks,               /* superblocks along k */
        uint32_t n_rows,                 /* mid_dim (pair) / out_dim (down) */
        uint32_t n_used,
        uint64_t row_bytes,
        uint32_t act_op) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t group = blockIdx.y;
    const uint32_t r0 = blockIdx.x * 16u;
    const ig_expert_ptrs p = gptrs[group];
    if (KIND == 0 ? (!p.gate || !p.up) : !p.down) return;
    const uint32_t s0 = starts[group];
    const uint32_t len = starts[group + 1] - s0;
    if (len == 0 || r0 >= n_rows) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t g = lane >> 2u;
    const uint32_t tg = lane & 3u;

    /* A rows for this block's tile, gate and up as two planes */
    __shared__ int8_t a_s[2][16][256];
    __shared__ float s_w[2][16][16];
    /* per-chunk min offsets (minima formats): dot = sc*sumi - mo*bsum.
     * dimensioned [2] unconditionally: the !HAS_MIN branches are dead
     * code but still type-checked, and [1]-dim indexing would be UB */
    __shared__ float s_m[2][16][16];
    const uint32_t planes = KIND == 0 ? 2u : 1u;

    const uint32_t n_tiles = (len + 7u) / 8u;
    const uint32_t tiles_per_round = 8u * DS_MMA_TPW;

    for (uint32_t round = 0; round * tiles_per_round < n_tiles; round++) {
        float accg[DS_MMA_TPW][4];
        float accu[DS_MMA_TPW][4];
        #pragma unroll
        for (uint32_t t = 0; t < DS_MMA_TPW; t++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { accg[t][i] = 0.0f; accu[t][i] = 0.0f; }
        }

        for (uint32_t sb = 0; sb < n_blocks; sb++) {
            __syncthreads();
            /* 256 threads unpack 16 rows x 16 chunks per plane */
            {
                const uint32_t r = threadIdx.x >> 4u;
                const uint32_t c = threadIdx.x & 15u;
                for (uint32_t pl = 0; pl < planes; pl++) {
                    const char *base = (const char *)(KIND == 0
                            ? (pl == 0 ? p.gate : p.up) : p.down);
                    int32_t w4[4] = {0, 0, 0, 0};
                    float sc = 0.0f;
                    float mo = 0.0f;
                    if (r0 + r < n_rows) {
                        UNPACK::chunk16(base + (uint64_t)(r0 + r) * row_bytes
                                                + (uint64_t)sb * UNPACK::SB_BYTES,
                                        c, w4, &sc, &mo);
                    }
                    *(int4 *)&a_s[pl][r][c * 16u] = *(const int4 *)w4;
                    s_w[pl][r][c] = sc;
                    if (UNPACK::HAS_MIN) s_m[pl][r][c] = mo;
                }
            }
            __syncthreads();

            for (uint32_t t = 0; t < DS_MMA_TPW; t++) {
                const uint32_t tile = round * tiles_per_round + warp * DS_MMA_TPW + t;
                if (tile >= n_tiles) break;
                /* lane j < 8 holds pair j of the tile; shfl distributes */
                uint32_t pr_own = 0xffffffffu;
                if (lane < 8u && tile * 8u + lane < len) {
                    pr_own = pairs[s0 + tile * 8u + lane];
                }
                const uint32_t pr_b = __shfl_sync(0xffffffffu, pr_own, (int)g);
                const uint32_t pr_c0 = __shfl_sync(0xffffffffu, pr_own, (int)(tg * 2u));
                const uint32_t pr_c1 = __shfl_sync(0xffffffffu, pr_own, (int)(tg * 2u + 1u));
                /* activation row: pair kernel reads token rows, down reads
                 * (token*n_used + slot) mid rows */
                const uint32_t arow_b = KIND == 0 ? (pr_b >> 4) : (pr_b >> 4) * n_used + (pr_b & 15u);
                const uint32_t arow_c0 = KIND == 0 ? (pr_c0 >> 4) : (pr_c0 >> 4) * n_used + (pr_c0 & 15u);
                const uint32_t arow_c1 = KIND == 0 ? (pr_c1 >> 4) : (pr_c1 >> 4) * n_used + (pr_c1 & 15u);
                const char *yb = pr_b != 0xffffffffu
                        ? (const char *)actq + ((uint64_t)arow_b * n_blocks + sb) * sizeof(block_q8_K)
                        : NULL;
                const char *yc0 = pr_c0 != 0xffffffffu
                        ? (const char *)actq + ((uint64_t)arow_c0 * n_blocks + sb) * sizeof(block_q8_K)
                        : NULL;
                const char *yc1 = pr_c1 != 0xffffffffu
                        ? (const char *)actq + ((uint64_t)arow_c1 * n_blocks + sb) * sizeof(block_q8_K)
                        : NULL;
                const float d0 = yc0 ? ((const block_q8_K *)yc0)->d : 0.0f;
                const float d1 = yc1 ? ((const block_q8_K *)yc1)->d : 0.0f;

                #pragma unroll
                for (uint32_t ch = 0; ch < 16u; ch++) {
                    const int32_t b = yb
                            ? *(const int32_t *)(yb + 4u + ch * 16u + tg * 4u)
                            : 0;
                    /* minima formats: chunk dot = sc*sumi - mo*bsum; the
                     * bsum rides the same activation scale d as sumi.
                     * q8_K bsums: one i16 per 16-element chunk at +260 */
                    float bs0 = 0.0f, bs1 = 0.0f;
                    if (UNPACK::HAS_MIN) {
                        bs0 = yc0 ? (float)((const int16_t *)(yc0 + 4u + 256u))[ch] : 0.0f;
                        bs1 = yc1 ? (float)((const int16_t *)(yc1 + 4u + 256u))[ch] : 0.0f;
                        accg[t][0] -= s_m[0][g][ch] * bs0 * d0;
                        accg[t][1] -= s_m[0][g][ch] * bs1 * d1;
                        accg[t][2] -= s_m[0][g + 8u][ch] * bs0 * d0;
                        accg[t][3] -= s_m[0][g + 8u][ch] * bs1 * d1;
                        if (KIND == 0) {
                            accu[t][0] -= s_m[1][g][ch] * bs0 * d0;
                            accu[t][1] -= s_m[1][g][ch] * bs1 * d1;
                            accu[t][2] -= s_m[1][g + 8u][ch] * bs0 * d0;
                            accu[t][3] -= s_m[1][g + 8u][ch] * bs1 * d1;
                        }
                    }
                    int32_t a[2], dsum[4];
                    a[0] = *(const int32_t *)&a_s[0][g][ch * 16u + tg * 4u];
                    a[1] = *(const int32_t *)&a_s[0][g + 8u][ch * 16u + tg * 4u];
                    mma_s8_16x8x16(dsum, a, b);
                    const float sg0 = s_w[0][g][ch];
                    const float sg8 = s_w[0][g + 8u][ch];
                    accg[t][0] += (float)dsum[0] * sg0 * d0;
                    accg[t][1] += (float)dsum[1] * sg0 * d1;
                    accg[t][2] += (float)dsum[2] * sg8 * d0;
                    accg[t][3] += (float)dsum[3] * sg8 * d1;
                    if (KIND == 0) {
                        a[0] = *(const int32_t *)&a_s[1][g][ch * 16u + tg * 4u];
                        a[1] = *(const int32_t *)&a_s[1][g + 8u][ch * 16u + tg * 4u];
                        mma_s8_16x8x16(dsum, a, b);
                        const float su0 = s_w[1][g][ch];
                        const float su8 = s_w[1][g + 8u][ch];
                        accu[t][0] += (float)dsum[0] * su0 * d0;
                        accu[t][1] += (float)dsum[1] * su0 * d1;
                        accu[t][2] += (float)dsum[2] * su8 * d0;
                        accu[t][3] += (float)dsum[3] * su8 * d1;
                    }
                }
            }
        }

        /* writeback this round's tiles */
        for (uint32_t t = 0; t < DS_MMA_TPW; t++) {
            const uint32_t tile = round * tiles_per_round + warp * DS_MMA_TPW + t;
            if (tile >= n_tiles) break;
            uint32_t pr_own = 0xffffffffu;
            if (lane < 8u && tile * 8u + lane < len) {
                pr_own = pairs[s0 + tile * 8u + lane];
            }
            #pragma unroll
            for (uint32_t half = 0; half < 2u; half++) {
                const uint32_t col = tg * 2u + half;
                const uint32_t pr = __shfl_sync(0xffffffffu, pr_own, (int)col);
                if (pr == 0xffffffffu) continue;
                const uint32_t token = pr >> 4;
                const uint32_t slot = pr & 15u;
                const uint64_t srow = (uint64_t)token * n_used + slot;
                #pragma unroll
                for (uint32_t rh = 0; rh < 2u; rh++) {
                    const uint32_t row = r0 + g + rh * 8u;
                    if (row >= n_rows) continue;
                    const uint32_t ci = rh * 2u + half;
                    if (KIND == 0) {
                        float g = accg[t][ci], u = accu[t][ci];
                        if (p.gate_b) g += p.gate_b[row];
                        if (p.up_b) u += p.up_b[row];
                        out[srow * n_rows + row] =
                            ig_glu(g, u, act_op) * weights[srow];
                    } else {
                        out[srow * n_rows + row] = accg[t][ci];
                    }
                }
            }
        }
    }
#else
    (void)out; (void)gptrs; (void)starts; (void)pairs; (void)weights;
    (void)actq; (void)n_blocks; (void)n_rows; (void)n_used; (void)row_bytes;
    (void)act_op;
#endif
}

#define DS_GROUPED_DISPATCH(kern, ...)                                    \
    do {                                                                      \
        switch (quant) {                                                      \
        case DS_QUANT_Q2_K:    kern<dot_q2_K><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ2_XXS: kern<dot_iq2_xxs><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q3_K:    kern<dot_q3_K><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q4_K:    kern<dot_q4_K><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q5_K:    kern<dot_q5_K><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q6_K:    kern<dot_q6_K><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ2_XS:  kern<dot_iq2_xs><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ3_XXS: kern<dot_iq3_xxs><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q4_0:    kern<dot_q4_0><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q5_1:    kern<dot_q5_1><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_Q8_0:    kern<dot_q8_0><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ4_XS:  kern<dot_iq4_xs><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_MXFP4:   kern<dot_mxfp4><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_NVFP4:   kern<dot_nvfp4><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ4_NL:  kern<dot_iq4_nl><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ3_S:   kern<dot_iq3_s><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ2_S:   kern<dot_iq2_s><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        case DS_QUANT_IQ1_S:   kern<dot_iq1_s><<<grid, block, shmem>>>(__VA_ARGS__); break; \
        default: return 0;                                                    \
        }                                                                     \
    } while (0)

extern "C" int ig_moe_pair_swiglu_grouped(
        void *mid_dev, const void *gptrs_dev, const void *starts_dev,
        const void *pairs_dev, const void *weights_dev, const void *xq_dev,
        uint32_t in_dim, uint32_t mid_dim, uint32_t n_used, uint32_t n_group,
        uint64_t row_bytes, uint32_t quant, uint32_t act_op) {
    if (in_dim == 0 || in_dim % DS_QK_K != 0 || mid_dim == 0 ||
        n_used == 0 || n_group == 0 || row_bytes == 0 ||
        2u * row_bytes * 4u > DS_GROUP_SMEM) {
        return 0;
    }
    const uint32_t in_blocks = in_dim / DS_QK_K;
    if (ig_device_cc_major() >= 8 && !getenv("IG_NO_MMA")) {
        dim3 mgrid((mid_dim + 15u) / 16u, n_group, 1);
        switch (quant) {
#define DS_MMA_PAIR(Q, U)                                                  \
        case Q:                                                                \
            moe_grouped_mma_kernel<0, U><<<mgrid, 256>>>(                      \
                    (float *)mid_dev, (const ig_expert_ptrs *)gptrs_dev,   \
                    (const uint32_t *)starts_dev, (const uint32_t *)pairs_dev, \
                    (const float *)weights_dev, xq_dev,                        \
                    in_blocks, mid_dim, n_used, row_bytes, act_op);            \
            return cuda_ok(cudaGetLastError(), "moe pair mma launch")
        DS_MMA_PAIR(DS_QUANT_IQ2_XXS, unpack_iq2_xxs);
        DS_MMA_PAIR(DS_QUANT_IQ2_XS, unpack_iq2_xs);
        DS_MMA_PAIR(DS_QUANT_IQ3_XXS, unpack_iq3_xxs);
        DS_MMA_PAIR(DS_QUANT_Q4_0, unpack_q4_0);
        DS_MMA_PAIR(DS_QUANT_Q8_0, unpack_q8_0);
        DS_MMA_PAIR(DS_QUANT_IQ4_XS, unpack_iq4_xs);
        DS_MMA_PAIR(DS_QUANT_MXFP4, unpack_mxfp4);
        DS_MMA_PAIR(DS_QUANT_IQ4_NL, unpack_iq4_nl);
        DS_MMA_PAIR(DS_QUANT_IQ3_S, unpack_iq3_s);
        DS_MMA_PAIR(DS_QUANT_IQ2_S, unpack_iq2_s);
        DS_MMA_PAIR(DS_QUANT_IQ1_S, unpack_iq1_s);
        DS_MMA_PAIR(DS_QUANT_Q5_1, unpack_q5_1);
        DS_MMA_PAIR(DS_QUANT_Q2_K, unpack_q2_K);
        DS_MMA_PAIR(DS_QUANT_Q3_K, unpack_q3_K);
        DS_MMA_PAIR(DS_QUANT_Q4_K, unpack_q4_K);
        DS_MMA_PAIR(DS_QUANT_Q5_K, unpack_q5_K);
        DS_MMA_PAIR(DS_QUANT_Q6_K, unpack_q6_K);
#undef DS_MMA_PAIR
        default: break;
        }
    }
    dim3 block(32, 4, 1);
    dim3 grid((mid_dim + 3u) / 4u, n_group, 1);
    const uint32_t shmem = 2u * (uint32_t)row_bytes * 4u;
    DS_GROUPED_DISPATCH(moe_pair_swiglu_grouped_kernel,
            (float *)mid_dev, (const ig_expert_ptrs *)gptrs_dev,
            (const uint32_t *)starts_dev, (const uint32_t *)pairs_dev,
            (const float *)weights_dev, (const block_q8_K *)xq_dev,
            in_blocks, mid_dim, n_used, row_bytes, act_op);
    return cuda_ok(cudaGetLastError(), "moe pair swiglu grouped launch");
}

extern "C" int ig_moe_down_grouped(
        void *partial_dev, const void *gptrs_dev, const void *starts_dev,
        const void *pairs_dev, const void *midq_dev,
        uint32_t mid_dim, uint32_t out_dim, uint32_t n_used, uint32_t n_group,
        uint64_t row_bytes, uint32_t quant) {
    if (mid_dim == 0 || out_dim == 0 ||
        n_used == 0 || n_group == 0 || row_bytes == 0 ||
        row_bytes * 4u > DS_GROUP_SMEM ||
        /* smem row copies have no slack for the tail overread */
        mid_dim % DS_QK_K != 0) {
        return 0;
    }
    const uint32_t mid_blocks = mid_dim / DS_QK_K;
    if (ig_device_cc_major() >= 8 && !getenv("IG_NO_MMA") &&
        mid_dim % DS_QK_K == 0) {
        dim3 mgrid((out_dim + 15u) / 16u, n_group, 1);
        switch (quant) {
#define DS_MMA_DOWN(Q, U)                                                  \
        case Q:                                                                \
            moe_grouped_mma_kernel<1, U><<<mgrid, 256>>>(                      \
                    (float *)partial_dev, (const ig_expert_ptrs *)gptrs_dev, \
                    (const uint32_t *)starts_dev, (const uint32_t *)pairs_dev, \
                    NULL, midq_dev, mid_blocks, out_dim, n_used, row_bytes, 0); \
            return cuda_ok(cudaGetLastError(), "moe down mma launch")
        DS_MMA_DOWN(DS_QUANT_IQ2_XXS, unpack_iq2_xxs);
        DS_MMA_DOWN(DS_QUANT_IQ2_XS, unpack_iq2_xs);
        DS_MMA_DOWN(DS_QUANT_IQ3_XXS, unpack_iq3_xxs);
        DS_MMA_DOWN(DS_QUANT_Q4_0, unpack_q4_0);
        DS_MMA_DOWN(DS_QUANT_Q8_0, unpack_q8_0);
        DS_MMA_DOWN(DS_QUANT_IQ4_XS, unpack_iq4_xs);
        DS_MMA_DOWN(DS_QUANT_MXFP4, unpack_mxfp4);
        DS_MMA_DOWN(DS_QUANT_IQ4_NL, unpack_iq4_nl);
        DS_MMA_DOWN(DS_QUANT_IQ3_S, unpack_iq3_s);
        DS_MMA_DOWN(DS_QUANT_IQ2_S, unpack_iq2_s);
        DS_MMA_DOWN(DS_QUANT_IQ1_S, unpack_iq1_s);
        DS_MMA_DOWN(DS_QUANT_Q5_1, unpack_q5_1);
        DS_MMA_DOWN(DS_QUANT_Q2_K, unpack_q2_K);
        DS_MMA_DOWN(DS_QUANT_Q3_K, unpack_q3_K);
        DS_MMA_DOWN(DS_QUANT_Q4_K, unpack_q4_K);
        DS_MMA_DOWN(DS_QUANT_Q5_K, unpack_q5_K);
        DS_MMA_DOWN(DS_QUANT_Q6_K, unpack_q6_K);
#undef DS_MMA_DOWN
        default: break;
        }
    }
    dim3 block(32, 4, 1);
    dim3 grid((out_dim + 3u) / 4u, n_group, 1);
    const uint32_t shmem = (uint32_t)row_bytes * 4u;
    DS_GROUPED_DISPATCH(moe_down_grouped_kernel,
            (float *)partial_dev, (const ig_expert_ptrs *)gptrs_dev,
            (const uint32_t *)starts_dev, (const uint32_t *)pairs_dev,
            (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
            row_bytes);
    return cuda_ok(cudaGetLastError(), "moe down grouped launch");
}

/* Down-projection bias, as its own pass.
 *
 * The bias belongs to the projection output and the router weight scales
 * the sum of that: out = sum_s w_s * (h_s @ W_s + b_s). The pair stage has
 * already folded w_s into mid, so the weighted bias cannot ride along with
 * the down matmul and needs w_s again here. Doing it separately keeps all
 * three down kernels (plain, grouped, mma) untouched, and it reads the
 * per-slot ptrs array, which both the plain and grouped paths populate. */
__global__ static void moe_down_bias_kernel(
        float *out,                     /* [n_tok][out_dim] */
        const ig_expert_ptrs *ptrs, /* [n_tok][n_used] */
        const float *weights,           /* [n_tok][n_used] */
        uint32_t out_dim,
        uint32_t n_used,
        uint32_t n_tok) {
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (uint64_t)n_tok * out_dim) return;
    const uint32_t token = (uint32_t)(gid / out_dim);
    const uint32_t row = (uint32_t)(gid % out_dim);
    float b = 0.0f;
    for (uint32_t s = 0; s < n_used; s++) {
        const uint64_t so = (uint64_t)token * n_used + s;
        const ig_expert_ptrs p = ptrs[so];
        if (p.down_b) b += weights[so] * p.down_b[row];
    }
    if (b != 0.0f) out[gid] += b;
}

/* Adds a [dim] bias to each of `rows` contiguous rows. gpt-oss carries
 * q/k/v/output biases on its attention projections; every other arch here
 * has none and never calls this. */
__global__ static void add_bias_rows_kernel(
        float *x, const float *bias, uint32_t dim, uint32_t rows) {
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (uint64_t)rows * dim) return;
    x[gid] += bias[gid % dim];
}

extern "C" int ig_add_bias_rows(
        void *x_dev, const void *bias_dev, uint32_t dim, uint32_t rows) {
    if (dim == 0 || rows == 0) return 0;
    const uint64_t total = (uint64_t)rows * dim;
    add_bias_rows_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)x_dev, (const float *)bias_dev, dim, rows);
    return cuda_ok(cudaGetLastError(), "add bias rows launch");
}

extern "C" int ig_moe_down_bias(
        void *out_dev, const void *ptrs_dev, const void *weights_dev,
        uint32_t out_dim, uint32_t n_used, uint32_t n_tok) {
    if (out_dim == 0 || n_used == 0 || n_tok == 0) return 0;
    const uint64_t total = (uint64_t)n_tok * out_dim;
    moe_down_bias_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
            (const float *)weights_dev, out_dim, n_used, n_tok);
    return cuda_ok(cudaGetLastError(), "moe down bias launch");
}

extern "C" int ig_moe_slot_sum(
        void *out_dev, const void *partial_dev, uint32_t out_dim,
        uint32_t n_used, uint32_t n_tok) {
    if (out_dim == 0 || n_used == 0 || n_tok == 0) return 0;
    const uint64_t total = (uint64_t)n_tok * out_dim;
    moe_slot_sum_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)out_dev, (const float *)partial_dev, out_dim, n_used, n_tok);
    return cuda_ok(cudaGetLastError(), "moe slot sum launch");
}

/* S4-lite-K2 (a): slot reduce that drops the padded slots the grouped MMQ
 * down projection never wrote (ids_inv[pair] < 0). See the kernel comment. */
extern "C" int ig_moe_slot_sum_masked(
        void *out_dev, const void *partial_dev, const void *ids_inv_dev,
        uint32_t out_dim, uint32_t n_used, uint32_t n_tok) {
    if (out_dev == NULL || partial_dev == NULL || ids_inv_dev == NULL) return 0;
    if (out_dim == 0 || n_used == 0 || n_tok == 0) return 0;
    const uint64_t total = (uint64_t)n_tok * out_dim;
    moe_slot_sum_masked_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)out_dev, (const float *)partial_dev, (const int32_t *)ids_inv_dev,
            out_dim, n_used, n_tok);
    return cuda_ok(cudaGetLastError(), "moe slot sum masked launch");
}

/* Dense matmul over a K-quant weight matrix vs q8_K activations - the
 * lm-head of K-quant files (AngelSlim Q4_K_M keeps output.weight q6_K).
 * Same warp-per-row shape as moe_down, single weight matrix. */
template <typename DOT>
__global__ static void matmul_kq_kernel(
        float *out,           /* [n_tok][out_dim] */
        const char *w,        /* [out_dim] rows of row_bytes */
        const block_q8_K *xq, /* [n_tok][in_blocks] */
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t token = blockIdx.y;
    if (row >= out_dim || token >= n_tok) return;
    const char *wr = w + (uint64_t)row * row_bytes;
    const block_q8_K *txq = xq + (uint64_t)token * in_blocks;
    float acc = 0.0f;
    for (uint32_t b = lane; b < in_blocks; b += 32u) {
        acc += DOT::block(wr, txq, b);
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) out[(uint64_t)token * out_dim + row] = acc;
}

/* Warp-cooperative variant (wdot_*): the warp walks blocks together,
 * lanes on consecutive quant words - the dense-FFN decode path (squat
 * 5120-wide rows starved the lane-per-block layout above). */
template <typename WDOT>
__global__ static void matmul_kqw_kernel(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    const uint32_t token = blockIdx.y;
    if (row >= out_dim || token >= n_tok) return;
    const char *wr = w + (uint64_t)row * row_bytes;
    const block_q8_K *txq = xq + (uint64_t)token * in_blocks;
    float acc = 0.0f;
    for (uint32_t b = 0; b < in_blocks; b++) {
        acc += WDOT::block(wr, txq, b, lane);
    }
    #pragma unroll
    for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
    }
    if (lane == 0) out[(uint64_t)token * out_dim + row] = acc;
}

/* Warp-cooperative token-tiled variant: coalesced weight words read
 * ONCE per row serve every token (runtime n_tok <= 16) - MTP/DFlash
 * verify rows were re-reading the full weight matrix per token. */
template <typename WDOT, int TT>
__global__ static void matmul_kqw_tokens_kernel(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok, /* <= TT; TT is the register budget */
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    /* NO early return: the staging loop below has __syncthreads(), so
     * every thread of the block must reach it. Rows past out_dim clamp
     * their weight pointer (read is harmless) and skip only the store. */
    const bool live = row < out_dim;
    const char *wr = w + (uint64_t)(live ? row : out_dim - 1u) * row_bytes;

    /* The 4 row-warps of a block all dot against the SAME activation
     * blocks, so reading them from global per warp burns 4x the L1
     * traffic - and ncu had this kernel at L1 94% / DRAM 28%, i.e.
     * bound on exactly those loads. Stage the tile's q8 blocks in
     * shared once per weight block; all warps then read them from
     * smem and the L1 path is left to the weight rows. */
    constexpr uint32_t QW = sizeof(block_q8_K) / 4u;
    __shared__ uint32_t xs[TT * QW];
    const uint32_t tid = threadIdx.y * blockDim.x + lane;
    const uint32_t nthr = blockDim.y * blockDim.x;

    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; t++) acc[t] = 0.0f;
    for (uint32_t b = 0; b < in_blocks; b++) {
        const uint32_t total = n_tok * QW;
        for (uint32_t i = tid; i < total; i += nthr) {
            const uint32_t t = i / QW;
            xs[i] = ((const uint32_t *)(xq + (uint64_t)t * in_blocks + b))[i - t * QW];
        }
        __syncthreads();
        /* decode the weight word once; only the dp4a runs per token.
         * Compile-time unroll with an early exit keeps acc[] in
         * registers - a runtime trip count spills it to local memory. */
        const typename WDOT::Prep p = WDOT::prepare(wr, b, lane);
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            if ((uint32_t)t >= n_tok) break;
            acc[t] += WDOT::apply(p, (const block_q8_K *)xs + t, 0u, lane);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < TT; t++) {
        if ((uint32_t)t >= n_tok) break;
        float a = acc[t];
        #pragma unroll
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            a += __shfl_xor_sync(0xffffffffu, a, mask);
        }
        if (lane == 0 && live) out[(uint64_t)t * out_dim + row] = a;
    }
}


/* Row-tiled token kernel: each warp owns R rows for all TT tokens.
 * One-row-per-warp made every warp re-read the same staged activation
 * words for its single row, and ncu had that kernel at L1 94% / DRAM
 * 28% - starved on load-store throughput, not on memory. Hoisting the
 * activation into registers once per (block, token) and reusing it
 * across R rows cuts the shared traffic per weight byte by R while the
 * weight reads, which are the traffic we actually want, stay put. */
template <typename WDOT, int TT, int R>
__global__ static void matmul_kqw_rows_kernel(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row0 = (blockIdx.x * blockDim.y + threadIdx.y) * (uint32_t)R;
    constexpr uint32_t QW = sizeof(block_q8_K) / 4u;
    __shared__ uint32_t xs[TT * QW];
    const uint32_t tid = threadIdx.y * blockDim.x + lane;
    const uint32_t nthr = blockDim.y * blockDim.x;

    /* clamp out-of-range rows onto the last one: the staging loop below
     * has __syncthreads(), so no warp may return early */
    const char *wr[R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        const uint32_t rr = (row0 + (uint32_t)r) < out_dim ? (row0 + (uint32_t)r) : (out_dim - 1u);
        wr[r] = w + (uint64_t)rr * row_bytes;
    }
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;

    const uint32_t off = WDOT::act_off(lane);
    for (uint32_t b = 0; b < in_blocks; b++) {
        const uint32_t total = n_tok * QW;
        for (uint32_t i = tid; i < total; i += nthr) {
            const uint32_t t = i / QW;
            xs[i] = ((const uint32_t *)(xq + (uint64_t)t * in_blocks + b))[i - t * QW];
        }
        __syncthreads();
        typename WDOT::Act ya[TT];
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            if ((uint32_t)t >= n_tok) break;
            ya[t] = WDOT::act((const block_q8_K *)xs + t, off);
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const typename WDOT::Prep p = WDOT::prepare(wr[r], b, lane);
            #pragma unroll
            for (int t = 0; t < TT; t++) {
                if ((uint32_t)t >= n_tok) break;
                acc[r][t] += WDOT::apply_act(p, ya[t]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            if ((uint32_t)t >= n_tok) break;
            float a = acc[r][t];
            #pragma unroll
            for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
                a += __shfl_xor_sync(0xffffffffu, a, mask);
            }
            if (lane == 0 && (row0 + (uint32_t)r) < out_dim) {
                out[(uint64_t)t * out_dim + row0 + (uint32_t)r] = a;
            }
        }
    }
}

/* Token-tiled variant: one warp owns a row for ALL TT tokens, so the
 * row bytes are read once (L1-hot across the register token loop)
 * instead of once per token - on a 248k-row lm head the legacy grid
 * re-reads ~417MB per token (DFlash verify/draft: 6.7GB per call). */
template <typename DOT, int TT>
__global__ static void matmul_kq_tokens_kernel(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint64_t row_bytes) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= out_dim) return;
    const char *wr = w + (uint64_t)row * row_bytes;
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; t++) acc[t] = 0.0f;
    for (uint32_t b = lane; b < in_blocks; b += 32u) {
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            acc[t] += DOT::block(wr, xq + (uint64_t)t * in_blocks, b);
        }
    }
    #pragma unroll
    for (int t = 0; t < TT; t++) {
        float a = acc[t];
        #pragma unroll
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            a += __shfl_xor_sync(0xffffffffu, a, mask);
        }
        if (lane == 0) out[(uint64_t)t * out_dim + row] = a;
    }
}


/* ---- prefill GEMM ------------------------------------------------------
 * The register-tiled kernel above tops out at 16 tokens per weight read
 * (acc[] spills past that, measured), which leaves prefill sweeping the
 * full weight matrix once per 16 tokens - memory-bound at ~28% of DRAM
 * and ~6% of the integer pipe. This is the MMQ-shaped fix: a block
 * dequantizes a 32-row weight tile into shared memory ONCE, stages the
 * 64-token activation tile next to it, and each thread accumulates
 * 8 rows x 1 token over dp4a. Weights stream once per 64 tokens and the
 * inner loop runs register-to-register.
 *
 * For streamed (host/SSD-tier) models the same reuse factor divides the
 * PCIe/SSD traffic, which is the whole ballgame there.
 *
 * q4_K only for now; other quants fall through to the grouped path.
 * ponytail: BN=64 and dp4a; wider tiles + int8 MMA are the next rungs. */
#define DS_GEMM_BM 32u
#define DS_GEMM_BN 64u
#define DS_GEMM_WS 260u /* padded int8 row stride: breaks smem bank conflicts */
#define DS_GEMM_YS 260u

__global__ static void matmul_kq_gemm_q4K(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    __shared__ int8_t wq_s[DS_GEMM_BM * DS_GEMM_WS];
    __shared__ int8_t yq_s[DS_GEMM_BN * DS_GEMM_YS];
    __shared__ float wsc_s[DS_GEMM_BM][8];
    __shared__ float wmin_s[DS_GEMM_BM][8];
    __shared__ float yd_s[DS_GEMM_BN];
    __shared__ float ybs_s[DS_GEMM_BN][8];

    const uint32_t tx = threadIdx.x;      /* token lane, 0..63 */
    const uint32_t ty = threadIdx.y;      /* row group, 0..3 */
    const uint32_t tid = ty * 64u + tx;
    const uint32_t row0 = blockIdx.x * DS_GEMM_BM;
    const uint32_t tok0 = blockIdx.y * DS_GEMM_BN;
    const uint32_t tok = tok0 + tx;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    for (uint32_t b = 0; b < in_blocks; b++) {
        /* stage the weight tile: 8 threads per row expand the 4-bit qs
         * to int8 (same nibble->value order the wdot path uses: chunk c
         * low nibbles are values 64c+i, high nibbles 64c+32+i) */
        {
            const uint32_t r = tid >> 3;
            const uint32_t j = tid & 7u;
            const uint32_t rg = row0 + r < out_dim ? row0 + r : out_dim - 1u;
            const block_q4_K *xb = (const block_q4_K *)(w + (uint64_t)rg * row_bytes) + b;
            const uint32_t c = j >> 1, h = j & 1u;
            const uint8_t *src = xb->qs + 32u * c + 16u * h;
            int8_t *dlo = wq_s + r * DS_GEMM_WS + 64u * c + 16u * h;
            #pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const uint32_t v = *(const uint32_t *)(src + i);
                *(uint32_t *)(dlo + i) = v & 0x0f0f0f0fu;
                *(uint32_t *)(dlo + 32 + i) = (v >> 4) & 0x0f0f0f0fu;
            }
            /* 32-value group j's scale/min, premultiplied by d/dmin */
            uint8_t sc, mn;
            k4_scale_min((int)j, xb->scales, &sc, &mn);
            wsc_s[r][j] = f16_to_f32(xb->d) * (float)sc;
            wmin_s[r][j] = f16_to_f32(xb->dmin) * (float)mn;
        }
        /* stage the activation tile: 4 threads per token copy the q8 block */
        {
            const uint32_t t = tid >> 2;
            const uint32_t q = tid & 3u;
            const uint32_t tg = tok0 + t < n_tok ? tok0 + t : n_tok - 1u;
            const block_q8_K *yb = xq + (uint64_t)tg * in_blocks + b;
            const uint8_t *src = (const uint8_t *)yb->qs + 64u * q;
            int8_t *dst = yq_s + t * DS_GEMM_YS + 64u * q;
            #pragma unroll
            for (int i = 0; i < 64; i += 4)
                *(uint32_t *)(dst + i) = *(const uint32_t *)(src + i);
            if (q == 0u) yd_s[t] = yb->d;
        }
        for (uint32_t sl = tid; sl < DS_GEMM_BN * 8u; sl += 256u) {
            const uint32_t t = sl >> 3, g = sl & 7u;
            const uint32_t tg = tok0 + t < n_tok ? tok0 + t : n_tok - 1u;
            const block_q8_K *yb = xq + (uint64_t)tg * in_blocks + b;
            ybs_s[t][g] = (float)(yb->bsums[2u * g] + yb->bsums[2u * g + 1u]);
        }
        __syncthreads();

        /* compute: token tx against rows ty*8..ty*8+7. y words load once
         * per group and serve all 8 rows from registers; the weight and
         * scale reads are warp-uniform (broadcast, no bank conflicts). */
        const int8_t *yrow = yq_s + tx * DS_GEMM_YS;
        const float ydv = yd_s[tx];
        #pragma unroll
        for (uint32_t g = 0; g < 8u; g++) {
            int yw[8];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                yw[i] = *(const int32_t *)(yrow + 32u * g + 4u * i);
            const float bsg = ybs_s[tx][g];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint32_t rl = ty * 8u + r;
                const int8_t *wr_ = wq_s + rl * DS_GEMM_WS + 32u * g;
                int sg = 0;
                #pragma unroll
                for (int i = 0; i < 8; i++)
                    sg = __dp4a(*(const int32_t *)(wr_ + 4 * i), yw[i], sg);
                acc[r] += ydv * (wsc_s[rl][g] * (float)sg - wmin_s[rl][g] * bsg);
            }
        }
        __syncthreads();
    }

    if (tok < n_tok) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const uint32_t rg = row0 + ty * 8u + r;
            if (rg < out_dim) out[(uint64_t)tok * out_dim + rg] = acc[r];
        }
    }
}


/* q6_K flavor of the prefill GEMM. Same frame as q4K above; the block
 * dequantizes to (q - 32) int8 so the offset folds into the values and
 * no bsum term is needed, and scales run per 16 values (scales[v>>4]).
 * q6_K blocks are 210 bytes - rows are only 2-aligned, so the quant
 * bytes go through load_u32_bytes like wdot_q6_K does. */
__global__ static void matmul_kq_gemm_q6K(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    __shared__ int8_t wq_s[DS_GEMM_BM * DS_GEMM_WS];
    __shared__ int8_t yq_s[DS_GEMM_BN * DS_GEMM_YS];
    __shared__ float wsc_s[DS_GEMM_BM][16];
    __shared__ float yd_s[DS_GEMM_BN];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 64u + tx;
    const uint32_t row0 = blockIdx.x * DS_GEMM_BM;
    const uint32_t tok0 = blockIdx.y * DS_GEMM_BN;
    const uint32_t tok = tok0 + tx;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    for (uint32_t b = 0; b < in_blocks; b++) {
        {
            const uint32_t r = tid >> 3;
            const uint32_t j5 = tid & 7u;
            const uint32_t rg = row0 + r < out_dim ? row0 + r : out_dim - 1u;
            const block_q6_K *xb = (const block_q6_K *)(w + (uint64_t)rg * row_bytes) + b;
            /* thread j5 -> (chunk j of 128, hi nibble, 16-value half) */
            const uint32_t j = j5 >> 2, hi = (j5 >> 1) & 1u, ib = (j5 & 1u) << 4;
            const uint8_t *ql = xb->ql + 64u * j;
            int8_t *dst = wq_s + r * DS_GEMM_WS + 128u * j + 64u * hi + ib;
            #pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const uint32_t lo0 = load_u32_bytes(ql + ib + i);
                const uint32_t lo1 = load_u32_bytes(ql + 32u + ib + i);
                const uint32_t h = load_u32_bytes(xb->qh + 32u * j + ib + i);
                uint32_t va, vb;
                if (hi == 0u) {
                    va = (lo0 & 0x0f0f0f0fu) | (((h >> 0) & 0x03030303u) << 4);
                    vb = (lo1 & 0x0f0f0f0fu) | (((h >> 2) & 0x03030303u) << 4);
                } else {
                    va = ((lo0 >> 4) & 0x0f0f0f0fu) | (((h >> 4) & 0x03030303u) << 4);
                    vb = ((lo1 >> 4) & 0x0f0f0f0fu) | (((h >> 6) & 0x03030303u) << 4);
                }
                *(uint32_t *)(dst + i) = (uint32_t)__vsub4((int)va, 0x20202020);
                *(uint32_t *)(dst + 32 + i) = (uint32_t)__vsub4((int)vb, 0x20202020);
            }
            /* this thread's two 16-value runs sit at scale slots k0, k0+2 */
            const uint32_t k0 = (128u * j + 64u * hi + ib) >> 4;
            const float d = f16_to_f32(xb->d);
            wsc_s[r][k0] = d * (float)xb->scales[k0];
            wsc_s[r][k0 + 2u] = d * (float)xb->scales[k0 + 2u];
        }
        {
            const uint32_t t = tid >> 2;
            const uint32_t q = tid & 3u;
            const uint32_t tg = tok0 + t < n_tok ? tok0 + t : n_tok - 1u;
            const block_q8_K *yb = xq + (uint64_t)tg * in_blocks + b;
            const uint8_t *src = (const uint8_t *)yb->qs + 64u * q;
            int8_t *dst = yq_s + t * DS_GEMM_YS + 64u * q;
            #pragma unroll
            for (int i = 0; i < 64; i += 4)
                *(uint32_t *)(dst + i) = *(const uint32_t *)(src + i);
            if (q == 0u) yd_s[t] = yb->d;
        }
        __syncthreads();

        const int8_t *yrow = yq_s + tx * DS_GEMM_YS;
        const float ydv = yd_s[tx];
        #pragma unroll
        for (uint32_t k = 0; k < 16u; k++) {
            int yw[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                yw[i] = *(const int32_t *)(yrow + 16u * k + 4u * i);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint32_t rl = ty * 8u + r;
                const int8_t *wr_ = wq_s + rl * DS_GEMM_WS + 16u * k;
                int sg = 0;
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    sg = __dp4a(*(const int32_t *)(wr_ + 4 * i), yw[i], sg);
                acc[r] += ydv * wsc_s[rl][k] * (float)sg;
            }
        }
        __syncthreads();
    }

    if (tok < n_tok) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const uint32_t rg = row0 + ty * 8u + r;
            if (rg < out_dim) out[(uint64_t)tok * out_dim + rg] = acc[r];
        }
    }
}



/* Octet-major q8_K activations for the prefill GEMM.
 *
 * The GEMM's B fragment has lane (g, tg) reading token tb+g at chunk
 * offset tg*4, so one load reaches 8 different token rows a whole q8_K
 * row apart (in_blocks * 292 bytes) and touches 8 cache lines. The FP4
 * GEMM had exactly this defect and fixing it there was worth 1.47x,
 * more than ldmatrix and wider tiles combined.
 *
 * This lays a warp's 8 tokens side by side: per (octet, superblock),
 * 16 chunks of [8 tokens x 16 bytes] followed by the 8 f32 scales. A
 * warp's whole B read for one chunk is then 128 contiguous bytes, one
 * cache line instead of eight. Pure data movement, so the arithmetic
 * and the output are unchanged. */
#define DS_OCT_TILE 2080u   /* 16*128 qs + 8*4 d */

__global__ static void q8K_to_octet_kernel(
        char *out, const block_q8_K *xq, uint32_t in_blocks, uint32_t n_tok) {
    const uint32_t sb = blockIdx.x, oct = blockIdx.y;
    char *dst = out + ((uint64_t)oct * in_blocks + sb) * DS_OCT_TILE;
    for (uint32_t i = threadIdx.x; i < 8u * 64u; i += 256u) {
        const uint32_t r = i >> 6, w = i & 63u;
        const uint32_t tk = oct * 8u + r;
        const block_q8_K *blk = xq + (uint64_t)(tk < n_tok ? tk : n_tok - 1u) * in_blocks + sb;
        const int32_t v = *(const int32_t *)(blk->qs + w * 4u);
        /* qs[w*4] belongs to chunk w>>2, quad w&3 */
        *(int32_t *)(dst + (w >> 2) * 128u + r * 16u + (w & 3u) * 4u) = v;
    }
    if (threadIdx.x < 8u) {
        const uint32_t tk = oct * 8u + threadIdx.x;
        *(float *)(dst + 2048u + threadIdx.x * 4u) =
                (xq + (uint64_t)(tk < n_tok ? tk : n_tok - 1u) * in_blocks + sb)->d;
    }
}

static void *g_oct_scratch[16][2];
static uint64_t g_oct_cap[16][2];

static void *oct_scratch(uint64_t bytes) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return NULL;
    if (bytes <= g_oct_cap[dev][t_lane]) return g_oct_scratch[dev][t_lane];
    /* cudaMalloc is illegal mid graph-capture and ds captures the
     * forward; grow only outside capture, with a floor so it happens once */
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    const uint64_t floor_bytes = 128u << 20;
    if (bytes < floor_bytes) bytes = floor_bytes;
    if (g_oct_scratch[dev][t_lane]) (void)cudaFree(g_oct_scratch[dev][t_lane]);
    g_oct_scratch[dev][t_lane] = NULL;
    g_oct_cap[dev][t_lane] = 0;
    if (!cuda_ok(cudaMalloc(&g_oct_scratch[dev][t_lane], bytes), "oct scratch")) return NULL;
    g_oct_cap[dev][t_lane] = bytes;
    return g_oct_scratch[dev][t_lane];
}

/* tensor-core flavor of the prefill GEMM (sm_80+). Reuses the MoE MMA
 * machinery - the UNPACK::chunk16 dequant policies and the m16n8k16
 * fragment mapping - minus the pair/gather bookkeeping: B columns are
 * just consecutive tokens. A block stages a 16-row weight tile in smem;
 * each of its 8 warps owns one 8-token column tile, so a block covers
 * 16 rows x 64 tokens. B rides L1/L2 straight from the q8_K rows, same
 * as the MoE kernel. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ static void ldmatrix_x4(
        uint32_t f[4], const void *smem_row) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem_row);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(sa));
}
__device__ __forceinline__ static float f4_at(const float4 &f, uint32_t i) {
    return i == 0u ? f.x : i == 1u ? f.y : i == 2u ? f.z : f.w;
}
__device__ __forceinline__ static void ldmatrix_x2(
        uint32_t f[2], const void *smem_row) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem_row);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(f[0]), "=r"(f[1]) : "r"(sa));
}
#endif

/* a_s rows pad to 272 so ldmatrix's 32 row addresses spread over the
 * banks (256 would land every row on bank 0) */
#define DS_GEMM_AS 272u

/* OCT is a template parameter, not a runtime pointer test: the B read
 * sits in the innermost loop and a runtime select there measured ~4%
 * even when never taken. */
template <typename UNPACK, bool OCT>
__global__ static void matmul_kq_gemm_mma_kernel(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes,
        const char *yoct) {   /* octet-major B, NULL = read q8_K rows */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t r0 = blockIdx.x * 32u;
    const uint32_t tok0 = blockIdx.y * 64u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u; /* 0..7: which token octet */
    const uint32_t g = lane >> 2u;           /* fragment row / B column */
    const uint32_t tg = lane & 3u;           /* K quad / D column pair */

    /* 32-row tile (a 16-row diet halved B reuse and lost: 14.9s vs
     * 12.6s - B global loads are the top stall, do not double them),
     * double-buffered: registers cap occupancy at 3 blocks/SM anyway,
     * so the second buffer is free smem; staging sb+1 overlaps the
     * mma of sb and the loop runs ONE barrier per superblock. */
    __shared__ int8_t a_s[2][32][DS_GEMM_AS];
    __shared__ float s_w[2][32][16];
    /* [2] planes unconditionally, matching the MoE kernel: HAS_MIN
     * false leaves them unwritten dead weight, never UB */
    __shared__ float s_m[2][32][16];

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t tb = tok0 + warp * 8u;
    const uint32_t t_b = tb + g;
    const uint32_t t_c0 = tb + tg * 2u;
    const uint32_t t_c1 = tb + tg * 2u + 1u;
    /* clamped, not NULL: b rides an always-valid row so the inner loop
     * carries no guard; out-of-range tokens only skip the store. B
     * stays in global on purpose: an smem-staged y tile + ldmatrix B
     * fragments measured SLOWER (12.98s vs 12.67s) - the token rows
     * are re-read by every grid.x block and sit hot in L1. */
    const char *yb = (const char *)(xq + (uint64_t)(t_b < n_tok ? t_b : n_tok - 1u) * in_blocks);
    const char *yc0 = t_c0 < n_tok ? (const char *)(xq + (uint64_t)t_c0 * in_blocks) : NULL;
    const char *yc1 = t_c1 < n_tok ? (const char *)(xq + (uint64_t)t_c1 * in_blocks) : NULL;

    /* two (row, chunk) slots per thread per stage */
    const uint32_t sc_i = threadIdx.x & 15u;

#define DS_GEMM_STAGE(buf, sb)                                             \
    do {                                                                       \
        for (uint32_t r = threadIdx.x >> 4u; r < 32u; r += 16u) {              \
            const uint32_t rg = r0 + r < out_dim ? r0 + r : out_dim - 1u;      \
            int32_t w4[4] = {0, 0, 0, 0};                                      \
            float sc = 0.0f, mo = 0.0f;                                        \
            UNPACK::chunk16(w + (uint64_t)rg * row_bytes                       \
                                    + (uint64_t)(sb) * UNPACK::SB_BYTES,       \
                            sc_i, w4, &sc, &mo);                               \
            *(int4 *)&a_s[buf][r][sc_i * 16u] = *(const int4 *)w4;             \
            s_w[buf][r][sc_i] = sc;                                            \
            if (UNPACK::HAS_MIN) s_m[buf][r][sc_i] = mo;                       \
        }                                                                      \
    } while (0)

    DS_GEMM_STAGE(0u, 0u);
    __syncthreads();

    for (uint32_t sb = 0; sb < in_blocks; sb++) {
        const uint32_t cur = sb & 1u;
        if (sb + 1u < in_blocks) DS_GEMM_STAGE(cur ^ 1u, sb + 1u);

        const char *ybs = yb + (uint64_t)sb * sizeof(block_q8_K);
        const char *yc0s = yc0 ? yc0 + (uint64_t)sb * sizeof(block_q8_K) : NULL;
        const char *yc1s = yc1 ? yc1 + (uint64_t)sb * sizeof(block_q8_K) : NULL;
        /* octet tile: the warp's 8 tokens laid side by side, so the B
         * read below is one cache line rather than eight */
        const char *obs = OCT
                ? yoct + ((uint64_t)(tb >> 3) * in_blocks + sb) * DS_OCT_TILE
                : NULL;
        const float d0 = OCT ? *(const float *)(obs + 2048u + tg * 8u)
                             : (yc0s ? ((const block_q8_K *)yc0s)->d : 0.0f);
        const float d1 = OCT ? *(const float *)(obs + 2048u + tg * 8u + 4u)
                             : (yc1s ? ((const block_q8_K *)yc1s)->d : 0.0f);

        /* ncu: MIO-queue stalls were 35% of warp wait when this loop
         * was narrow 32-bit smem loads. Scales come 4 chunks per
         * float4; the A fragments of BOTH 16-row tiles arrive in one
         * ldmatrix.x4 per chunk (lane i supplies row i; rows pad to
         * 272 to spread the banks). */
        #pragma unroll
        for (uint32_t ch4 = 0; ch4 < 4u; ch4++) {
            const float4 sw0 = *(const float4 *)&s_w[cur][g][ch4 * 4u];
            const float4 sw8 = *(const float4 *)&s_w[cur][g + 8u][ch4 * 4u];
            const float4 swg = *(const float4 *)&s_w[cur][g + 16u][ch4 * 4u];
            const float4 swq = *(const float4 *)&s_w[cur][g + 24u][ch4 * 4u];
            float4 sm0 = {0, 0, 0, 0}, sm8 = sm0, smg = sm0, smq = sm0;
            if (UNPACK::HAS_MIN) {
                sm0 = *(const float4 *)&s_m[cur][g][ch4 * 4u];
                sm8 = *(const float4 *)&s_m[cur][g + 8u][ch4 * 4u];
                smg = *(const float4 *)&s_m[cur][g + 16u][ch4 * 4u];
                smq = *(const float4 *)&s_m[cur][g + 24u][ch4 * 4u];
            }
            #pragma unroll
            for (uint32_t chi = 0; chi < 4u; chi++) {
                const uint32_t ch = ch4 * 4u + chi;
                const int32_t b = OCT
                        ? *(const int32_t *)(obs + ch * 128u + g * 16u + tg * 4u)
                        : *(const int32_t *)(ybs + 4u + ch * 16u + tg * 4u);
                if (UNPACK::HAS_MIN) {
                    const float bs0 = yc0s ? (float)((const int16_t *)(yc0s + 4u + 256u))[ch] * d0 : 0.0f;
                    const float bs1 = yc1s ? (float)((const int16_t *)(yc1s + 4u + 256u))[ch] * d1 : 0.0f;
                    acc[0] -= f4_at(sm0, chi) * bs0;
                    acc[1] -= f4_at(sm0, chi) * bs1;
                    acc[2] -= f4_at(sm8, chi) * bs0;
                    acc[3] -= f4_at(sm8, chi) * bs1;
                    acc[4] -= f4_at(smg, chi) * bs0;
                    acc[5] -= f4_at(smg, chi) * bs1;
                    acc[6] -= f4_at(smq, chi) * bs0;
                    acc[7] -= f4_at(smq, chi) * bs1;
                }
                uint32_t f[4];
                ldmatrix_x4(f, &a_s[cur][lane][ch * 16u]);
                int32_t dsum[4];
                mma_s8_16x8x16(dsum, (const int32_t *)f, b);
                acc[0] += (float)dsum[0] * f4_at(sw0, chi) * d0;
                acc[1] += (float)dsum[1] * f4_at(sw0, chi) * d1;
                acc[2] += (float)dsum[2] * f4_at(sw8, chi) * d0;
                acc[3] += (float)dsum[3] * f4_at(sw8, chi) * d1;
                mma_s8_16x8x16(dsum, (const int32_t *)(f + 2), b);
                acc[4] += (float)dsum[0] * f4_at(swg, chi) * d0;
                acc[5] += (float)dsum[1] * f4_at(swg, chi) * d1;
                acc[6] += (float)dsum[2] * f4_at(swq, chi) * d0;
                acc[7] += (float)dsum[3] * f4_at(swq, chi) * d1;
            }
        }
        __syncthreads();
    }
#undef DS_GEMM_STAGE

    /* D fragment element -> (row, token): c0/c1 at rows g and g+8,
     * repeated for the second 16-row tile */
    #pragma unroll
    for (uint32_t h = 0; h < 2u; h++) {
        const uint32_t rg0 = r0 + 16u * h + g, rg8 = r0 + 16u * h + g + 8u;
        if (t_c0 < n_tok) {
            if (rg0 < out_dim) out[(uint64_t)t_c0 * out_dim + rg0] = acc[4u * h + 0u];
            if (rg8 < out_dim) out[(uint64_t)t_c0 * out_dim + rg8] = acc[4u * h + 2u];
        }
        if (t_c1 < n_tok) {
            if (rg0 < out_dim) out[(uint64_t)t_c1 * out_dim + rg0] = acc[4u * h + 1u];
            if (rg8 < out_dim) out[(uint64_t)t_c1 * out_dim + rg8] = acc[4u * h + 3u];
        }
    }
#endif
}


/* NVFP4 flavor of the prefill GEMM. Layout: 144B per 256-value
 * superblock = 4 blocks x 36B, each block holding 4 UE4M3 scale bytes
 * then 32 nibble bytes; within a 16-value sub-block the low nibbles are
 * values 0..7 and the high nibbles 8..15. The doubled-e2m1 codebook
 * (mxfp4_lookup4) decodes straight to int8 and ue4m3_half carries the
 * compensating 0.5, so this rides the same per-16-scale frame as q6_K
 * with no min term. */
__global__ static void matmul_kq_gemm_nvfp4(
        float *out,
        const char *w,
        const block_q8_K *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
    __shared__ int8_t wq_s[DS_GEMM_BM * DS_GEMM_WS];
    __shared__ int8_t yq_s[DS_GEMM_BN * DS_GEMM_YS];
    __shared__ float wsc_s[DS_GEMM_BM][16];
    __shared__ float yd_s[DS_GEMM_BN];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 64u + tx;
    const uint32_t row0 = blockIdx.x * DS_GEMM_BM;
    const uint32_t tok0 = blockIdx.y * DS_GEMM_BN;
    const uint32_t tok = tok0 + tx;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) acc[r] = 0.0f;

    for (uint32_t b = 0; b < in_blocks; b++) {
        {
            const uint32_t r = tid >> 3;
            const uint32_t j5 = tid & 7u;
            const uint32_t rg = row0 + r < out_dim ? row0 + r : out_dim - 1u;
            /* thread j5 -> block nb, sub-block pair sp: 2 subs x 2 halves */
            const uint32_t nb = j5 >> 1, sp = j5 & 1u;
            const char *bp = w + (uint64_t)rg * row_bytes + (uint64_t)b * 144u
                    + (uint64_t)nb * 36u;
            #pragma unroll
            for (uint32_t si = 0; si < 2u; si++) {
                const uint32_t sub = sp * 2u + si;
                uint8_t e;
                memcpy(&e, bp + sub, 1);
                wsc_s[r][nb * 4u + sub] = ue4m3_half(e);
                #pragma unroll
                for (uint32_t h = 0; h < 2u; h++) {
                    const uint32_t v = *(const uint32_t *)(bp + 4u + sub * 8u + h * 4u);
                    const int32_t lo = mxfp4_lookup4(v & 0x0f0f0f0fu);
                    const int32_t hi = mxfp4_lookup4((v >> 4) & 0x0f0f0f0fu);
                    int8_t *dst = wq_s + r * DS_GEMM_WS + nb * 64u + sub * 16u + h * 4u;
                    *(int32_t *)dst = lo;
                    *(int32_t *)(dst + 8) = hi;
                }
            }
        }
        {
            const uint32_t t = tid >> 2;
            const uint32_t q = tid & 3u;
            const uint32_t tg = tok0 + t < n_tok ? tok0 + t : n_tok - 1u;
            const block_q8_K *yb = xq + (uint64_t)tg * in_blocks + b;
            const uint8_t *src = (const uint8_t *)yb->qs + 64u * q;
            int8_t *dst = yq_s + t * DS_GEMM_YS + 64u * q;
            #pragma unroll
            for (int i = 0; i < 64; i += 4)
                *(uint32_t *)(dst + i) = *(const uint32_t *)(src + i);
            if (q == 0u) yd_s[t] = yb->d;
        }
        __syncthreads();

        const int8_t *yrow = yq_s + tx * DS_GEMM_YS;
        const float ydv = yd_s[tx];
        #pragma unroll
        for (uint32_t k = 0; k < 16u; k++) {
            int yw[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                yw[i] = *(const int32_t *)(yrow + 16u * k + 4u * i);
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint32_t rl = ty * 8u + r;
                const int8_t *wr_ = wq_s + rl * DS_GEMM_WS + 16u * k;
                int sg = 0;
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    sg = __dp4a(*(const int32_t *)(wr_ + 4 * i), yw[i], sg);
                acc[r] += ydv * wsc_s[rl][k] * (float)sg;
            }
        }
        __syncthreads();
    }

    if (tok < n_tok) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const uint32_t rg = row0 + ty * 8u + r;
            if (rg < out_dim) out[(uint64_t)tok * out_dim + rg] = acc[r];
        }
    }
}


/* ---- native Blackwell FP4 path (W4A4) ------------------------------
 * One 36-byte NVFP4 block is 64 values carrying four ue4m3 scales,
 * which is exactly one m16n8k64 mma with scale_vec::4X, so weights feed
 * the tensor core straight from the file: no dequant, no lookup table.
 * A matmul does not care what order it sums k in, so quantizing
 * activations into the SAME block format makes both operands raw 32-bit
 * loads and no nibble shuffle is needed on either side. Measured 419
 * TOPS here against 105 for the int8 m16n8k16 path this replaces. */
/* high bit of the quant word: caller permits W4A4 at this call site */
#define DS_QUANT_A4_OK 0x80000000u
#define DS_NVFP4_SB_BYTES  144u   /* 256 values: 4 blocks x 36B */
#define DS_NVFP4_BLK_BYTES  36u   /* 64 values: 4 scales + 32 nibble */
/* Activations use the same 4-bit encoding but an octet-major tile: per
 * 8 tokens and superblock, four k-blocks of [8 rows x 32 nibble bytes]
 * then [8 scale words]. A warp's whole B fragment is then one
 * contiguous 288-byte region instead of eight rows 2304B apart, which
 * is the difference between 8 cache lines per load and 2. Weights keep
 * the on-disk layout; only activations, which we quantize ourselves,
 * are free to be reordered. */
#define DS_NVFP4_ACT_TILE 1152u   /* 8 tokens x one 144B superblock */
#define DS_NVFP4_ACT_BLK   288u   /* 8x32 nibble bytes + 8 scale words */

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
/* arch-specific: plain sm_120 rejects .kind::mxf4nvf4 outright */
__device__ __forceinline__ static void mma_nvfp4_16x8x64(
        float d[4], const uint32_t a[4], const uint32_t b[2],
        uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale."
        "scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
#endif

/* OCP e4m3 with the sign bit unused, matching ue4m3_half's decode. 0x7F
 * is NaN in hardware (ggml reads it as zero), so the encoder never emits
 * it: the top finite code is 0x7E = 448. */
__device__ __forceinline__ static uint8_t e4m3_encode(float s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;
    if (s < ldexpf(1.0f, -9)) return 0;
    int e;
    const float m = frexpf(s, &e);          /* s = m * 2^e, m in [0.5,1) */
    int E = e - 1 + 7;
    int M = (int)rintf((2.0f * m - 1.0f) * 8.0f);
    if (M == 8) { M = 0; E++; }
    if (E <= 0) {                            /* subnormal: s = man * 2^-9 */
        int man = (int)rintf(ldexpf(s, 9));
        return (uint8_t)(man > 7 ? 7 : man);
    }
    if (E > 15) { E = 15; M = 6; }
    if (E == 15 && M > 6) M = 6;
    return (uint8_t)((E << 3) | M);
}

/* nearest e2m1 code; magnitudes {0,.5,1,1.5,2,3,4,6}, bit 3 is sign */
__device__ __forceinline__ static uint32_t e2m1_encode(float x) {
    const float a = fabsf(x);
    uint32_t c;
    if (a < 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a < 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a < 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a < 5.0f) c = 6;
    else c = 7;
    return (x < 0.0f ? 8u : 0u) | c;
}

/* f32 -> NVFP4 in the identical block format the weights ship in, one
 * thread per 16-value sub-block. Scales are absolute (the format carries
 * no per-tensor factor), so a window whose absmax exceeds 6*448 = 2688
 * saturates.
 * ponytail: saturation is fine for hidden states; add a per-token global
 * scale (it factors out of the mma as a per-column constant) if a model
 * ever trips it. */
__global__ static void nvfp4_quantize_kernel(
        uint8_t *out, const float *x, uint32_t in_dim, uint32_t n_sub,
        uint32_t n_rows) {
    const uint32_t sub = blockIdx.x * blockDim.x + threadIdx.x;
    if (sub >= n_sub) return;
    /* rows round up to a whole octet; padding rows re-quantize the last
     * real token rather than being left uninitialized, so no stale 0x7F
     * can reach the mma as a NaN scale */
    const uint32_t t = blockIdx.y;
    const uint32_t src_row = t < n_rows ? t : n_rows - 1u;
    const float *src = x + (uint64_t)src_row * in_dim + (uint64_t)sub * 16u;

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(src[i]));

    const uint8_t e = e4m3_encode(amax * (1.0f / 6.0f));
    const uint32_t sb = sub >> 4, kb = (sub >> 2) & 3u, sq = sub & 3u;
    const uint32_t o = t >> 3, r = t & 7u;
    uint8_t *base = out
            + ((uint64_t)o * (in_dim / 256u) + sb) * DS_NVFP4_ACT_TILE
            + (uint64_t)kb * DS_NVFP4_ACT_BLK;
    base[256u + r * 4u + sq] = e;

    /* ue4m3_half carries the *0.5 that compensates the doubled codebook;
     * the hardware uses the true e2m1 values, so undo it here */
    const float dec = ue4m3_half(e) * 2.0f;
    const float inv = dec > 0.0f ? 1.0f / dec : 0.0f;
    uint8_t *q = base + r * 32u + sq * 8u;
    #pragma unroll
    for (int i = 0; i < 8; i++)
        q[i] = (uint8_t)(e2m1_encode(src[i] * inv)
                         | (e2m1_encode(src[i + 8] * inv) << 4));
}

/* Same block/warp shape as the int8 prefill GEMM: 32 rows x 64 tokens,
 * 8 warps each owning one token octet, which is exactly the mma's n=8.
 * The smem stage is now a pure copy - no dequant - and a 36-word row
 * stride lands lane (g,l) on bank g*4+l, so all 32 banks stay distinct. */
__global__ static void matmul_nvfp4_a4_kernel(
        float *out,
        const char *w,
        const char *xq,
        uint32_t in_blocks,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const uint32_t r0 = blockIdx.x * 32u;
    const uint32_t tok0 = blockIdx.y * 128u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t g = lane >> 2u;   /* fragment row / B column */
    const uint32_t l = lane & 3u;    /* k quad / D column pair */
    /* ldmatrix addressing: lane supplies row (lane&7) of matrix lane>>3 */
    const uint32_t lm = lane >> 3u, lr = lane & 7u;

    /* Nibbles and scales stage separately so the nibble rows stay 16B
     * aligned for ldmatrix: the four scale bytes at the head of every
     * 36-byte block would otherwise skew every row to 4 mod 16. A
     * 36-word stride is 144B, a multiple of 16, and still lands the 8
     * rows of an ldmatrix matrix on distinct banks. */
    __shared__ uint32_t a_q[2][32][36];
    __shared__ uint32_t a_sc[2][32][4];

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;

    /* a warp owns 16 tokens as two octets; one A fragment feeds both, so
     * the ldmatrix and the weight tile amortize over twice the work */
    const uint32_t tb = tok0 + warp * 16u;
    /* clamped, not NULL: B rides an always-valid row so the inner loop
     * carries no guard; out-of-range tokens only skip the store */
    const uint32_t n_oct = (n_tok + 7u) >> 3;
    const uint32_t o0 = (tb >> 3) < n_oct ? (tb >> 3) : n_oct - 1u;
    const uint32_t o1 = ((tb + 8u) >> 3) < n_oct ? ((tb + 8u) >> 3) : n_oct - 1u;
    const char *yb0 = xq + (uint64_t)o0 * in_blocks * DS_NVFP4_ACT_TILE;
    const char *yb1 = xq + (uint64_t)o1 * in_blocks * DS_NVFP4_ACT_TILE;

#define DS_NVFP4_STAGE(buf, sb)                                            \
    do {                                                                       \
        for (uint32_t i = threadIdx.x; i < 32u * 36u; i += 256u) {             \
            const uint32_t r = i / 36u, wd = i - r * 36u;                      \
            const uint32_t rg = r0 + r < out_dim ? r0 + r : out_dim - 1u;      \
            const uint32_t v = *(const uint32_t *)(w + (uint64_t)rg * row_bytes \
                    + (uint64_t)(sb) * DS_NVFP4_SB_BYTES + wd * 4u);       \
            const uint32_t bk = wd / 9u, j = wd - bk * 9u;                     \
            if (j == 0u) a_sc[buf][r][bk] = v;                                 \
            else a_q[buf][r][bk * 8u + j - 1u] = v;                            \
        }                                                                      \
    } while (0)

    DS_NVFP4_STAGE(0u, 0u);
    __syncthreads();

    for (uint32_t sb = 0; sb < in_blocks; sb++) {
        const uint32_t cur = sb & 1u;
        if (sb + 1u < in_blocks) DS_NVFP4_STAGE(cur ^ 1u, sb + 1u);
        const char *ybs0 = yb0 + (uint64_t)sb * DS_NVFP4_ACT_TILE;
        const char *ybs1 = yb1 + (uint64_t)sb * DS_NVFP4_ACT_TILE;

        #pragma unroll
        for (uint32_t kb = 0; kb < 4u; kb++) {
            /* word 0 of a block is its 4 scale bytes, words 1..8 the
             * nibbles; reg0 covers k [8l,8l+8), reg2 the same 32 later */
            const char *blk0 = ybs0 + kb * DS_NVFP4_ACT_BLK;
            const char *blk1 = ybs1 + kb * DS_NVFP4_ACT_BLK;
            uint32_t b0[2], b1[2];
            b0[0] = *(const uint32_t *)(blk0 + g * 32u + l * 4u);
            b0[1] = *(const uint32_t *)(blk0 + g * 32u + 16u + l * 4u);
            b1[0] = *(const uint32_t *)(blk1 + g * 32u + l * 4u);
            b1[1] = *(const uint32_t *)(blk1 + g * 32u + 16u + l * 4u);
            const uint32_t sbw0 = *(const uint32_t *)(blk0 + 256u + g * 4u);
            const uint32_t sbw1 = *(const uint32_t *)(blk1 + 256u + g * 4u);
            #pragma unroll
            for (uint32_t h = 0; h < 2u; h++) {
                /* all four A registers in one instruction instead of
                 * four narrow smem loads: matrix m covers rows
                 * 16h + 8*(m&1) + 0..7 at byte 16*(m>>1), which is
                 * exactly the m16n8k64 A fragment */
                uint32_t a[4];
                ldmatrix_x4(a, &a_q[cur][16u * h + lr + 8u * (lm & 1u)]
                                        [kb * 8u + 4u * (lm >> 1u)]);
                /* row r's scales come from lane (r&7)*4 + (r>>3), i.e.
                 * this lane feeds row g + 8l and only l < 2 is read;
                 * l&1 keeps the index in range for the l >= 2 lanes */
                const uint32_t saw = a_sc[cur][16u * h + g + 8u * (l & 1u)][kb];
                mma_nvfp4_16x8x64(&acc[8u * h], a, b0, saw, sbw0);
                mma_nvfp4_16x8x64(&acc[8u * h + 4u], a, b1, saw, sbw1);
            }
        }
        __syncthreads();
    }
#undef DS_NVFP4_STAGE

    #pragma unroll
    for (uint32_t h = 0; h < 2u; h++) {
        const uint32_t rg0 = r0 + 16u * h + g, rg8 = rg0 + 8u;
        #pragma unroll
        for (uint32_t o = 0; o < 2u; o++) {
            const uint32_t base = 8u * h + 4u * o;
            const uint32_t t0 = tb + 8u * o + l * 2u, t1 = t0 + 1u;
            if (t0 < n_tok) {
                if (rg0 < out_dim) out[(uint64_t)t0 * out_dim + rg0] = acc[base + 0u];
                if (rg8 < out_dim) out[(uint64_t)t0 * out_dim + rg8] = acc[base + 2u];
            }
            if (t1 < n_tok) {
                if (rg0 < out_dim) out[(uint64_t)t1 * out_dim + rg0] = acc[base + 1u];
                if (rg8 < out_dim) out[(uint64_t)t1 * out_dim + rg8] = acc[base + 3u];
            }
        }
    }
#else
    (void)out; (void)w; (void)xq; (void)in_blocks;
    (void)out_dim; (void)n_tok; (void)row_bytes;
#endif
}

/* exposed so the Rust selftest can skip on non-Blackwell devices */
extern "C" int ig_cc_major(void) { return ig_device_cc_major(); }


/* q8_K activations -> NVFP4, so the FP4 GEMM can be reached without
 * touching a single engine call site: every caller already hands
 * matmul_kq a q8_K buffer. The direct f32 path (ig_quantize_nvfp4)
 * is one rounding step better and is what a later engine-level wiring
 * should use; this converts what is already there.
 * Layout is the octet-major activation tile the GEMM expects. */
__global__ static void nvfp4_from_q8K_kernel(
        uint8_t *out, const block_q8_K *xq, uint32_t in_dim,
        uint32_t n_sub, uint32_t n_rows) {
    const uint32_t sub = blockIdx.x * blockDim.x + threadIdx.x;
    if (sub >= n_sub) return;
    const uint32_t t = blockIdx.y;
    const uint32_t src_row = t < n_rows ? t : n_rows - 1u;
    const uint32_t in_blocks = in_dim / 256u;
    const uint32_t sb = sub >> 4, loc = sub & 15u;
    const block_q8_K *blk = xq + (uint64_t)src_row * in_blocks + sb;
    const int8_t *qs = blk->qs + loc * 16u;

    int amax = 0;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        const int a = qs[i] < 0 ? -(int)qs[i] : (int)qs[i];
        if (a > amax) amax = a;
    }
    /* q8_K carries a SIGNED d: the quantizer uses iscale = -127/max over
     * the signed extreme, so d is negative whenever the largest-magnitude
     * value is positive. Scale off |d| and let the sign ride through inv
     * below. Feeding the signed product to e4m3_encode returned 0 for
     * about half of all blocks, zeroing them outright, which is what made
     * W4A4 output degenerate. */
    const float d = blk->d;
    const uint8_t e = e4m3_encode(fabsf(d) * (float)amax * (1.0f / 6.0f));
    const uint32_t kb = (sub >> 2) & 3u, sq = sub & 3u;
    uint8_t *base = out
            + ((uint64_t)(t >> 3) * in_blocks + sb) * DS_NVFP4_ACT_TILE
            + (uint64_t)kb * DS_NVFP4_ACT_BLK;
    const uint32_t r = t & 7u;
    base[256u + r * 4u + sq] = e;

    const float dec = ue4m3_half(e) * 2.0f;
    const float inv = dec > 0.0f ? d / dec : 0.0f;   /* signed on purpose */
    uint8_t *q = base + r * 32u + sq * 8u;
    #pragma unroll
    for (int i = 0; i < 8; i++)
        q[i] = (uint8_t)(e2m1_encode((float)qs[i] * inv)
                         | (e2m1_encode((float)qs[i + 8] * inv) << 4));
}

/* per-device, grow-on-demand activation scratch (same shape as the gqa
 * split scratch): the converted tile is transient and sized by n_tok */
static void *g_nvfp4_act[16][2];
static uint64_t g_nvfp4_act_cap[16][2];

static void *nvfp4_act_scratch(uint64_t bytes) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return NULL;
    if (bytes <= g_nvfp4_act_cap[dev][t_lane]) return g_nvfp4_act[dev][t_lane];
    /* cudaMalloc is illegal mid graph-capture and ds captures the
     * forward, so grow only when free to do so and take a generous floor
     * to make that happen exactly once. A call that finds the buffer
     * short while capturing returns NULL and rides the int8 path. */
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    const uint64_t floor_bytes = 64u << 20;
    if (bytes < floor_bytes) bytes = floor_bytes;
    if (g_nvfp4_act[dev][t_lane]) (void)cudaFree(g_nvfp4_act[dev][t_lane]);
    g_nvfp4_act[dev][t_lane] = NULL;
    g_nvfp4_act_cap[dev][t_lane] = 0;
    if (!cuda_ok(cudaMalloc(&g_nvfp4_act[dev][t_lane], bytes), "nvfp4 act scratch")) return NULL;
    g_nvfp4_act_cap[dev][t_lane] = bytes;
    return g_nvfp4_act[dev][t_lane];
}

/* W4A4 is per CALL SITE, not global. The calibrated NVFP4 checkpoint
 * this recipe comes from (qwen38-ara, compressed-tensors
 * nvfp4-pack-quantized) excludes lm_head, the whole MTP block and EVERY
 * linear_attn layer from quantization, leaving only the FFN and the
 * full-attention projections in fp4. Gated DeltaNet carries a recurrent
 * state across the sequence, so activation noise there accumulates
 * instead of averaging out - which is exactly what a blanket
 * IG_FP4=1 did to our output. The caller ORs DS_QUANT_A4_OK
 * into  on the sites the recipe allows. */
static bool nvfp4_a4_on() {
    static const bool on = getenv("IG_FP4") != NULL;
    return on;
}

/* exposed for the activation error-budget selftest */
extern "C" int ig_nvfp4_from_q8k(
        void *out_dev, const void *xq_dev, uint32_t in_dim, uint32_t n_tok) {
    if (in_dim == 0 || n_tok == 0) return 0;
    const uint32_t n_sub = in_dim / 16u;
    dim3 grid((n_sub + 255u) / 256u, (n_tok + 7u) & ~7u, 1);
    nvfp4_from_q8K_kernel<<<grid, 256>>>(
            (uint8_t *)out_dev, (const block_q8_K *)xq_dev, in_dim, n_sub, n_tok);
    return cuda_ok(cudaGetLastError(), "nvfp4_from_q8k launch");
}

extern "C" int ig_quantize_nvfp4(
        void *out_dev, const void *x_dev, uint32_t in_dim, uint32_t n_rows) {
    if (in_dim == 0 || n_rows == 0) return 0;
    if (in_dim % 256u) return cuda_ok(cudaErrorInvalidValue, "nvfp4 quantize in_dim%256");
    const uint32_t n_sub = in_dim / 16u;
    dim3 grid((n_sub + 255u) / 256u, (n_rows + 7u) & ~7u, 1);
    nvfp4_quantize_kernel<<<grid, 256>>>(
            (uint8_t *)out_dev, (const float *)x_dev, in_dim, n_sub, n_rows);
    return cuda_ok(cudaGetLastError(), "nvfp4 quantize launch");
}

extern "C" int ig_matmul_nvfp4_a4(
        void *out_dev, const void *w_dev, const void *xq_dev,
        uint32_t in_dim, uint32_t out_dim, uint32_t n_tok, uint64_t row_bytes) {
    if (out_dim == 0 || n_tok == 0) return 0;
    if (in_dim % 256u) return cuda_ok(cudaErrorInvalidValue, "nvfp4 a4 in_dim%256");
    if (ig_device_cc_major() < 12)
        return cuda_ok(cudaErrorNotSupported, "nvfp4 a4 needs sm_120a");
    dim3 grid((out_dim + 31u) / 32u, (n_tok + 127u) / 128u, 1);
    matmul_nvfp4_a4_kernel<<<grid, 256>>>(
            (float *)out_dev, (const char *)w_dev, (const char *)xq_dev,
            in_dim / 256u, out_dim, n_tok, row_bytes);
    return cuda_ok(cudaGetLastError(), "matmul_nvfp4_a4 launch");
}


/* Builds (or reuses) the octet-major activation tile for this call.
 * Returns NULL when the scratch cannot be grown right now, which just
 * means the GEMM reads q8_K rows the old way. */
static const char *gemm_octet_tile(const void *xq_dev, uint32_t in_blocks, uint32_t n_tok) {
    if (getenv("IG_NO_OCT")) return NULL;
    const uint32_t n_oct = (n_tok + 7u) >> 3;
    void *tile = oct_scratch((uint64_t)n_oct * in_blocks * DS_OCT_TILE);
    if (!tile) return NULL;
    dim3 cg(in_blocks, n_oct, 1);
    q8K_to_octet_kernel<<<cg, 256>>>(
            (char *)tile, (const block_q8_K *)xq_dev, in_blocks, n_tok);
    return (const char *)tile;
}


/* Streaming-read bandwidth probe. A D2D cudaMemcpy cannot measure this:
 * it is bounded by the copy engine (~390 GB/s on every card in this box)
 * and a small buffer additionally lands in L2, which runs to 32MB on Ada.
 * Decode reads weights through the SMs, so probe that path instead. */
__global__ static void bw_read_kernel(const float4 *p, uint64_t n4, float *out) {
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    /* never true: keeps the loads from being optimized away */
    if (acc == 1.2345678e30f) out[0] = acc;
}

extern "C" int ig_bw_read(void *buf, uint64_t bytes, void *sink) {
    bw_read_kernel<<<1024, 256>>>((const float4 *)buf, bytes / 16u, (float *)sink);
    return cuda_ok(cudaGetLastError(), "bw_read launch");
}

extern "C" int ig_matmul_kq(
        void *out_dev,
        const void *w_dev,
        const void *xq_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint64_t row_bytes,
        uint32_t quant) {
    if (in_dim == 0 || in_dim % DS_QK_K != 0 || out_dim == 0 || n_tok == 0 || row_bytes == 0) {
        return 0;
    }
    const bool a4_ok = (quant & DS_QUANT_A4_OK) != 0u;
    quant &= ~DS_QUANT_A4_OK;
    const uint32_t in_blocks = in_dim / DS_QK_K;
    dim3 block(32, 4, 1);
    /* wide prefill batches on q4_K take the shared-memory GEMM: one
     * weight read per 64 tokens instead of per 16. IG_NO_GEMM=1
     * falls back to the grouped path (uncached read: it is one launch). */
    if (n_tok >= 32u &&
        (quant == DS_QUANT_Q4_K || quant == DS_QUANT_Q6_K
         || quant == DS_QUANT_NVFP4) &&
        !getenv("IG_NO_GEMM") && !ig_batch_invariant()) {
        /* Blackwell native FP4: weights ride into the tensor core with
         * no dequant at all and the mma covers k=64 per instruction
         * instead of 16. Measured 2.79x on the GEMM in isolation.
         * Opt-in via IG_FP4 because it puts activations in fp4 too
         * (W4A4), which changes numerics by construction. */
        if (quant == DS_QUANT_NVFP4 && a4_ok && ig_device_cc_major() >= 12
            && nvfp4_a4_on()) {
            const uint32_t rows = (n_tok + 7u) & ~7u;
            const uint64_t abytes = (uint64_t)rows * in_blocks * DS_NVFP4_SB_BYTES;
            void *act = nvfp4_act_scratch(abytes);
            if (act) { /* alloc failure falls through to the int8 path */
                const uint32_t n_sub = in_dim / 16u;
                dim3 cg((n_sub + 255u) / 256u, rows, 1);
                nvfp4_from_q8K_kernel<<<cg, 256>>>(
                        (uint8_t *)act, (const block_q8_K *)xq_dev, in_dim, n_sub, n_tok);
                dim3 fg((out_dim + 31u) / 32u, (n_tok + 127u) / 128u, 1);
                matmul_nvfp4_a4_kernel<<<fg, 256>>>(
                        (float *)out_dev, (const char *)w_dev, (const char *)act,
                        in_blocks, out_dim, n_tok, row_bytes);
                return cuda_ok(cudaGetLastError(), "matmul_nvfp4_a4 dispatch");
            }
        }
        if (quant == DS_QUANT_NVFP4 && ig_device_cc_major() >= 8
            && !getenv("IG_NO_MMA")) {
            const char *yoct = gemm_octet_tile(xq_dev, in_blocks, n_tok);
            dim3 mgrid((out_dim + 31u) / 32u, (n_tok + 63u) / 64u, 1);
            if (yoct) {
                matmul_kq_gemm_mma_kernel<unpack_nvfp4, true><<<mgrid, 256>>>(
                        (float *)out_dev, (const char *)w_dev,
                        (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes, yoct);
            } else {
                matmul_kq_gemm_mma_kernel<unpack_nvfp4, false><<<mgrid, 256>>>(
                        (float *)out_dev, (const char *)w_dev,
                        (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes, NULL);
            }
            return cuda_ok(cudaGetLastError(), "matmul_kq_gemm_mma nvfp4 launch");
        }
        if (quant == DS_QUANT_NVFP4) {
            dim3 ggrid((out_dim + DS_GEMM_BM - 1u) / DS_GEMM_BM,
                       (n_tok + DS_GEMM_BN - 1u) / DS_GEMM_BN, 1);
            dim3 gblock(64, 4, 1);
            matmul_kq_gemm_nvfp4<<<ggrid, gblock>>>(
                    (float *)out_dev, (const char *)w_dev,
                    (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
            return cuda_ok(cudaGetLastError(), "matmul_kq_gemm_nvfp4 launch");
        }
        if (ig_device_cc_major() >= 8 && !getenv("IG_NO_MMA")) {
            dim3 mgrid((out_dim + 31u) / 32u, (n_tok + 63u) / 64u, 1);
            if (quant == DS_QUANT_Q4_K)
                matmul_kq_gemm_mma_kernel<unpack_q4_K, false><<<mgrid, 256>>>(
                        (float *)out_dev, (const char *)w_dev,
                        (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes, NULL);
            else
                matmul_kq_gemm_mma_kernel<unpack_q6_K, false><<<mgrid, 256>>>(
                        (float *)out_dev, (const char *)w_dev,
                        (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes, NULL);
            return cuda_ok(cudaGetLastError(), "matmul_kq_gemm_mma launch");
        }
        dim3 ggrid((out_dim + DS_GEMM_BM - 1u) / DS_GEMM_BM,
                   (n_tok + DS_GEMM_BN - 1u) / DS_GEMM_BN, 1);
        dim3 gblock(64, 4, 1);
        if (quant == DS_QUANT_Q4_K)
            matmul_kq_gemm_q4K<<<ggrid, gblock>>>(
                    (float *)out_dev, (const char *)w_dev,
                    (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        else
            matmul_kq_gemm_q6K<<<ggrid, gblock>>>(
                    (float *)out_dev, (const char *)w_dev,
                    (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        return cuda_ok(cudaGetLastError(), "matmul_kq_gemm launch");
    }

    /* Wide batches (prefill chunks) tile in groups of TT: each group
     * reads the weights ONCE for its 16 tokens. Without this, anything
     * past 16 fell through to the per-token kernel below, whose grid is
     * (out_dim, n_tok) - i.e. one full weight pass PER TOKEN. That cliff
     * is why the prefill chunk width was pinned at 16: widening it made
     * prefill slower (4000 tok: 49s at width 16, 74s at width 128)
     * instead of faster. Recursing per group keeps one code path.
     * The group stays 16: TT=32 spills acc[] to local memory and
     * measured 61.6s vs 45.2s. The kernel is LSU-bound on the q8
     * activation loads (ncu: L1 94%, DRAM 28%), so a wider register
     * tile buys nothing - getting past this needs the activations
     * staged in shared memory, or tensor-core MMA. */
    if (n_tok > 16u) {
        const uint32_t in_blocks_g = in_dim / DS_QK_K;
        for (uint32_t base = 0; base < n_tok; base += 16u) {
            const uint32_t cnt = n_tok - base < 16u ? n_tok - base : 16u;
            if (!ig_matmul_kq(
                    (float *)out_dev + (uint64_t)base * out_dim,
                    w_dev,
                    (const block_q8_K *)xq_dev + (uint64_t)base * in_blocks_g,
                    in_dim, out_dim, cnt, row_bytes,
                    quant | (a4_ok ? DS_QUANT_A4_OK : 0u))) {
                return 0;
            }
        }
        return 1;
    }

    /* multi-token batches (MTP/DFlash verify, chunked prefill) tile
     * tokens over one weight read; q4_K/q6_K ride the warp-cooperative
     * dots for any 2..16 rows */
    if (n_tok >= 2u && n_tok <= 16u) {
        dim3 tgrid((out_dim + 3u) / 4u, 1, 1);
        /* smallest register-budget tile that fits n_tok */
        #define DS_KQW_T(WDOT)                                             \
            do {                                                               \
                if (n_tok <= 4u)                                               \
                    matmul_kqw_tokens_kernel<WDOT, 4><<<tgrid, block>>>(       \
                            (float *)out_dev, (const char *)w_dev,             \
                            (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes); \
                else if (n_tok <= 8u)                                          \
                    matmul_kqw_tokens_kernel<WDOT, 8><<<tgrid, block>>>(       \
                            (float *)out_dev, (const char *)w_dev,             \
                            (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes); \
                else                                                           \
                    matmul_kqw_tokens_kernel<WDOT, 16><<<tgrid, block>>>(      \
                            (float *)out_dev, (const char *)w_dev,             \
                            (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes); \
                return cuda_ok(cudaGetLastError(), "matmul_kqw_tokens launch"); \
            } while (0)
        /* measured on prefill chunks: one TT16 launch beats two TT8
         * launches (weight re-read costs more than the register tile);
         * the kernel sits at the L1/LSU floor of the coalesced q8
         * loads, not on occupancy - ncu: L1 94%, DRAM 28%, 56 regs */
        switch (quant) {
        case DS_QUANT_Q4_K: DS_KQW_T(wdot_q4_K);
        case DS_QUANT_Q5_K: DS_KQW_T(wdot_q5_K);
        case DS_QUANT_Q6_K: DS_KQW_T(wdot_q6_K);
case DS_QUANT_IQ4_XS: DS_KQW_T(wdot_iq4_xs);
        /* NVFP4 was missing here, so every multi-token pass on an NVFP4
         * file fell to matmul_kqw_kernel = one FULL weight sweep per
         * token. nsys on an MTP run: 90% of GPU time in
         * matmul_kqw_kernel<wdot_nvfp4>. That made a 2-token
         * speculative verify cost ~2 forwards, which is why MTP could
         * not profit even at 88% draft acceptance. */
        case DS_QUANT_NVFP4: {
            /* NVFP4 is the decode hot path (63% of GPU time on an MTP
             * run), so it takes the row-tiled kernel: R rows per warp
             * amortize the staged activation loads that the profiler
             * showed this kernel starving on. IG_ROWTILE=<1|2|4>
             * overrides; 1 restores the one-row-per-warp kernel. */
            /* R=2 measured best: 53.2 tok/s vs 50.4 at R=1 and 50.8 at
             * R=4, where the acc[R][TT] register file starts costing
             * more occupancy than the reuse buys back. */
            uint32_t rt = 2u;
            if (const char *e = getenv("IG_ROWTILE")) {
                const uint32_t v = (uint32_t)atoi(e);
                if (v == 1u || v == 2u || v == 4u) rt = v;
            }
            if (rt > 1u && n_tok <= 4u) {
                const uint32_t per = 4u * rt; /* 4 row-warps per block */
                dim3 rgrid((out_dim + per - 1u) / per, 1, 1);
                if (rt == 2u)
                    matmul_kqw_rows_kernel<wdot_nvfp4, 4, 2><<<rgrid, block>>>(
                            (float *)out_dev, (const char *)w_dev,
                            (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
                else
                    matmul_kqw_rows_kernel<wdot_nvfp4, 4, 4><<<rgrid, block>>>(
                            (float *)out_dev, (const char *)w_dev,
                            (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
                return cuda_ok(cudaGetLastError(), "matmul_kqw_rows launch");
            }
            DS_KQW_T(wdot_nvfp4);
        }
        default: break;
        }
        #undef DS_KQW_T
    }
    /* verify/draft-sized batches take the token-tiled kernel: one row
     * read serves all 16 tokens (identical math, per-token order) */
    if (n_tok == 16u) {
        dim3 tgrid((out_dim + 3u) / 4u, 1, 1);
        switch (quant) {
#define DS_KQ16(Q, DOT)                                                    \
        case Q:                                                                \
            matmul_kq_tokens_kernel<DOT, 16><<<tgrid, block>>>(                \
                    (float *)out_dev, (const char *)w_dev,                     \
                    (const block_q8_K *)xq_dev, in_blocks, out_dim, row_bytes); \
            return cuda_ok(cudaGetLastError(), "matmul_kq16 launch")
        DS_KQ16(DS_QUANT_Q2_K, dot_q2_K);
        DS_KQ16(DS_QUANT_IQ2_XXS, dot_iq2_xxs);
        DS_KQ16(DS_QUANT_Q4_K, dot_q4_K);
        DS_KQ16(DS_QUANT_Q5_K, dot_q5_K);
        DS_KQ16(DS_QUANT_Q6_K, dot_q6_K);
        DS_KQ16(DS_QUANT_Q3_K, dot_q3_K);
        /* unsloth UD dense files mix IQ4 into the K-quant stack
         * (Qwen3.8-27B UD-Q4_K_XL ships ffn_gate as IQ4_XS) */
        DS_KQ16(DS_QUANT_IQ4_XS, dot_iq4_xs);
        DS_KQ16(DS_QUANT_IQ4_NL, dot_iq4_nl);
        DS_KQ16(DS_QUANT_NVFP4, dot_nvfp4);
#undef DS_KQ16
        default: return 0;
        }
    }
    dim3 grid((out_dim + 3u) / 4u, n_tok, 1);
    switch (quant) {
    case DS_QUANT_Q2_K:
        matmul_kq_kernel<dot_q2_K><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_IQ2_XXS:
        matmul_kq_kernel<dot_iq2_xxs><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_Q4_K:
        matmul_kqw_kernel<wdot_q4_K><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_Q5_K:
        matmul_kqw_kernel<wdot_q5_K><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_Q6_K:
        matmul_kqw_kernel<wdot_q6_K><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_Q3_K:
        matmul_kq_kernel<dot_q3_K><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_IQ4_XS:
        matmul_kqw_kernel<wdot_iq4_xs><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_IQ4_NL:
        matmul_kq_kernel<dot_iq4_nl><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    case DS_QUANT_NVFP4:
        matmul_kqw_kernel<wdot_nvfp4><<<grid, block>>>((float *)out_dev, (const char *)w_dev, (const block_q8_K *)xq_dev, in_blocks, out_dim, n_tok, row_bytes);
        break;
    default:
        return 0;
    }
    return cuda_ok(cudaGetLastError(), "matmul_kq launch");
}

extern "C" int ig_moe_pair_swiglu(
        void *mid_dev,
        const void *ptrs_dev,
        const void *weights_dev,
        const void *xq_dev,        /* q8_K [n_tok][in_dim/256] */
        uint32_t in_dim,
        uint32_t mid_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,
        uint32_t quant,
        uint32_t act_op) {
    if (in_dim == 0 || mid_dim == 0 ||
        n_used == 0 || n_tok == 0 || row_bytes == 0) {
        return 0;
    }
    /* ceil, matching ig_moe_down: a partial tail superblock rides
     * zero-quantized activations (see q8_K_quantize_kernel) and the weight
     * overread lands in the IG_SLAB_SLACK after each expert slab. The
     * down path has always done this; requiring exact division here just
     * refused models whose hidden dim is not a multiple of 256, which
     * gpt-oss (2880) is not. */
    const uint32_t in_blocks = (in_dim + DS_QK_K - 1) / DS_QK_K;
    dim3 block(32, 4, 1);
    dim3 grid((mid_dim + 3u) / 4u, n_used, n_tok);
    switch (quant) {
    case DS_QUANT_Q2_K:
        moe_pair_swiglu_kernel<dot_q2_K><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ2_XXS:
        moe_pair_swiglu_kernel<dot_iq2_xxs><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q4_K:
        moe_pair_swiglu_kernel<dot_q4_K><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q5_K:
        moe_pair_swiglu_kernel<dot_q5_K><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q6_K:
        moe_pair_swiglu_kernel<dot_q6_K><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q3_K:
        moe_pair_swiglu_kernel<dot_q3_K><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ2_XS:
        moe_pair_swiglu_kernel<dot_iq2_xs><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ3_XXS:
        moe_pair_swiglu_kernel<dot_iq3_xxs><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q4_0:
        moe_pair_swiglu_kernel<dot_q4_0><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q5_1:
        moe_pair_swiglu_kernel<dot_q5_1><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_Q8_0:
        moe_pair_swiglu_kernel<dot_q8_0><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ4_XS:
        moe_pair_swiglu_kernel<dot_iq4_xs><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ2_S:
        moe_pair_swiglu_kernel<dot_iq2_s><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ1_S:
        moe_pair_swiglu_kernel<dot_iq1_s><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ3_S:
        moe_pair_swiglu_kernel<dot_iq3_s><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_IQ4_NL:
        moe_pair_swiglu_kernel<dot_iq4_nl><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_MXFP4:
        moe_pair_swiglu_kernel<dot_mxfp4><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    case DS_QUANT_NVFP4:
        moe_pair_swiglu_kernel<dot_nvfp4><<<grid, block>>>(
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const float *)weights_dev, (const block_q8_K *)xq_dev,
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);
        break;
    default:
        return 0;
    }
    return cuda_ok(cudaGetLastError(), "moe pair swiglu launch");
}

/* Stage-1.4 S4-lite-K1 (IG_MOE_GEOM_MT, default off): geometry/ILP variant of
 * the pair+swiglu expert GEMM. geom 1/3 select the ILP dot, geom 2 the aligned
 * window dot; rows_per_cta is the CTA row block (4/8/16). Every rejected shape
 * returns a distinct negative code so the caller fails loud instead of
 * launching a truncated grid. */
#define DS_GEOM_PAIR_LAUNCH(DOT, ROWS)                                                       \
    do {                                                                                     \
        moe_pair_swiglu_geom_kernel<DOT, ROWS><<<grid, block>>>(                             \
                (float *)mid_dev, (const ig_expert_ptrs *)ptrs_dev,                          \
                (const float *)weights_dev, (const block_q8_K *)xq_dev,                      \
                in_blocks, mid_dim, n_used, n_tok, row_bytes, act_op);                       \
    } while (0)

extern "C" int ig_moe_pair_swiglu_geom(
        void *mid_dev,
        const void *ptrs_dev,
        const void *weights_dev,
        const void *xq_dev,
        uint32_t in_dim,
        uint32_t mid_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,
        uint32_t act_op,
        uint32_t geom,
        uint32_t rows_per_cta) {
    if (geom < 1u || geom > 4u) return -1001;
    if (rows_per_cta != 4u && rows_per_cta != 8u) return -1002;
    if (in_dim == 0u || mid_dim == 0u || n_used == 0u || n_tok == 0u || row_bytes == 0u) return -1003;
    if (n_used > 65535u || n_tok > 65535u) return -1004;
    /* window modes read a 4-byte aligned envelope around each 17-byte block;
     * the row base must be 4-aligned for the first block to stay in the slab */
    if (geom != 1u && (row_bytes & 3u) != 0u) return -1007;
    const uint32_t grid_x = (mid_dim + rows_per_cta - 1u) / rows_per_cta;
    if (grid_x == 0u || grid_x > 0x7fffffffu) return -1006;
    const uint32_t in_blocks = (in_dim + DS_QK_K - 1u) / DS_QK_K;
    dim3 block(32, rows_per_cta, 1);
    dim3 grid(grid_x, n_used, n_tok);
    if (rows_per_cta == 4u) {
        if (geom == 1u) DS_GEOM_PAIR_LAUNCH(dot_mxfp4_u2, 4);
        else if (geom == 3u) DS_GEOM_PAIR_LAUNCH(dot_mxfp4_w4, 4);
        else DS_GEOM_PAIR_LAUNCH(dot_mxfp4_w2, 4);
    } else {
        if (geom == 1u) DS_GEOM_PAIR_LAUNCH(dot_mxfp4_u2, 8);
        else if (geom == 3u) DS_GEOM_PAIR_LAUNCH(dot_mxfp4_w4, 8);
        else DS_GEOM_PAIR_LAUNCH(dot_mxfp4_w2, 8);
    }
    return cuda_ok(cudaGetLastError(), "moe pair swiglu geom launch");
}

extern "C" int ig_moe_down(
        void *out_dev,
        const void *ptrs_dev,
        const void *midq_dev,      /* q8_K [n_tok][n_used][mid_dim/256] */
        uint32_t mid_dim,
        uint32_t out_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,
        uint32_t quant) {
    if (mid_dim == 0 || out_dim == 0 ||
        n_used == 0 || n_tok == 0 || row_bytes == 0) {
        return 0;
    }
    /* ceil: a partial tail superblock rides zero-quantized activations
     * (see q8_K_quantize_kernel); weight reads past the row end need
     * IG_SLAB_SLACK bytes of slack after each expert slab */
    const uint32_t mid_blocks = (mid_dim + DS_QK_K - 1u) / DS_QK_K;
    dim3 block(32, 4, 1);
    dim3 grid((out_dim + 3u) / 4u, n_tok, 1);
    switch (quant) {
    case DS_QUANT_Q2_K:
        moe_down_kernel<dot_q2_K><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ2_XXS:
        moe_down_kernel<dot_iq2_xxs><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q4_K:
        moe_down_kernel<dot_q4_K><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q5_K:
        moe_down_kernel<dot_q5_K><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q6_K:
        moe_down_kernel<dot_q6_K><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q3_K:
        moe_down_kernel<dot_q3_K><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ2_XS:
        moe_down_kernel<dot_iq2_xs><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ3_XXS:
        moe_down_kernel<dot_iq3_xxs><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q4_0:
        moe_down_kernel<dot_q4_0><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q5_1:
        moe_down_kernel<dot_q5_1><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_Q8_0:
        moe_down_kernel<dot_q8_0><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ4_XS:
        moe_down_kernel<dot_iq4_xs><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ2_S:
        moe_down_kernel<dot_iq2_s><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ1_S:
        moe_down_kernel<dot_iq1_s><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ3_S:
        moe_down_kernel<dot_iq3_s><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_IQ4_NL:
        moe_down_kernel<dot_iq4_nl><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_MXFP4:
        moe_down_kernel<dot_mxfp4><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    case DS_QUANT_NVFP4:
        moe_down_kernel<dot_nvfp4><<<grid, block>>>(
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used,
                n_tok, row_bytes);
        break;
    default:
        return 0;
    }
    return cuda_ok(cudaGetLastError(), "moe down launch");
}

/* Stage-1.4 S4-lite-K1 down half; see ig_moe_pair_swiglu_geom for the mode
 * and rows_per_cta contract and the fail-loud code map. */
#define DS_GEOM_DOWN_LAUNCH(DOT, ROWS)                                                       \
    do {                                                                                     \
        moe_down_geom_kernel<DOT, ROWS><<<grid, block>>>(                                    \
                (float *)out_dev, (const ig_expert_ptrs *)ptrs_dev,                          \
                (const block_q8_K *)midq_dev, mid_blocks, out_dim, n_used, n_tok,            \
                row_bytes);                                                                   \
    } while (0)

extern "C" int ig_moe_down_geom(
        void *out_dev,
        const void *ptrs_dev,
        const void *midq_dev,
        uint32_t mid_dim,
        uint32_t out_dim,
        uint32_t n_used,
        uint32_t n_tok,
        uint64_t row_bytes,
        uint32_t geom,
        uint32_t rows_per_cta) {
    if (geom < 1u || geom > 4u) return -1001;
    if (rows_per_cta != 4u && rows_per_cta != 8u) return -1002;
    if (mid_dim == 0u || out_dim == 0u || n_used == 0u || n_tok == 0u || row_bytes == 0u) return -1003;
    if (n_used > 65535u || n_tok > 65535u) return -1004;
    if (geom != 1u && (row_bytes & 3u) != 0u) return -1007;
    const uint32_t grid_x = (out_dim + rows_per_cta - 1u) / rows_per_cta;
    if (grid_x == 0u || grid_x > 0x7fffffffu) return -1006;
    const uint32_t mid_blocks = (mid_dim + DS_QK_K - 1u) / DS_QK_K;
    dim3 block(32, rows_per_cta, 1);
    dim3 grid(grid_x, n_tok, 1);
    if (rows_per_cta == 4u) {
        if (geom == 1u) DS_GEOM_DOWN_LAUNCH(dot_mxfp4_u2, 4);
        else if (geom == 3u) DS_GEOM_DOWN_LAUNCH(dot_mxfp4_w4, 4);
        else DS_GEOM_DOWN_LAUNCH(dot_mxfp4_w2, 4);
    } else {
        if (geom == 1u) DS_GEOM_DOWN_LAUNCH(dot_mxfp4_u2, 8);
        else if (geom == 3u) DS_GEOM_DOWN_LAUNCH(dot_mxfp4_w4, 8);
        else DS_GEOM_DOWN_LAUNCH(dot_mxfp4_w2, 8);
    }
    return cuda_ok(cudaGetLastError(), "moe down geom launch");
}

/* ---- MoE selftest: random quantized slabs vs a host dequant reference -- */

static uint8_t test_randbyte(void) {
    return (uint8_t)lrintf((gqa_test_randf() * 0.5f + 0.5f) * 255.0f);
}

/* host mirrors of the device quantizer and integer block dots; tables
 * fetched from the device so both sides read identical constants */
static uint8_t h_ksigns[128];
static uint64_t h_grid[256];
/* host mirror of cuda_iq3s_grid, pulled via cudaMemcpyFromSymbol so the
 * reference reads the SAME table the kernel does - a hand-copied second
 * table could drift and would validate nothing. */
static uint32_t h_iq3s_grid[512];
/* host mirror of cuda_iq2s_grid, same reasoning: the reference must read
 * the table the kernel reads, not a second transcription. */
static uint64_t h_iq2s_grid[1024];
/* host mirror of cuda_iq1s_grid */
static uint64_t h_iq1s_grid[2048];

/* mirror of q8_K_quantize_kernel, incl. the first-max tiebreak */
static void host_quantize_q8_K(block_q8_K *out, const float *x,
                               uint32_t in_dim, uint32_t n_rows) {
    const uint32_t n_blocks = (in_dim + DS_QK_K - 1) / DS_QK_K;
    for (uint32_t row = 0; row < n_rows; row++) {
        for (uint32_t b = 0; b < n_blocks; b++) {
            const uint32_t bn = in_dim - b * DS_QK_K < DS_QK_K
                    ? in_dim - b * DS_QK_K : DS_QK_K;
            const float *xr = x + (uint64_t)row * in_dim + (uint64_t)b * DS_QK_K;
            block_q8_K *yb = out + (uint64_t)row * n_blocks + b;
            float amax = 0.0f, maxv = 0.0f;
            for (uint32_t i = 0; i < bn; i++) {
                const float a = fabsf(xr[i]);
                if (a > amax) { amax = a; maxv = xr[i]; }
            }
            if (amax == 0.0f) {
                memset(yb, 0, sizeof(*yb));
                continue;
            }
            const float iscale = -127.0f / maxv;
            for (uint32_t i = 0; i < DS_QK_K; i++) {
                int qv = i < bn ? (int)lrintf(iscale * xr[i]) : 0;
                if (qv > 127) qv = 127;
                if (qv < -128) qv = -128;
                yb->qs[i] = (int8_t)qv;
            }
            for (uint32_t j = 0; j < DS_QK_K / 16; j++) {
                int sum = 0;
                for (int i = 0; i < 16; i++) sum += yb->qs[j * 16 + i];
                yb->bsums[j] = (int16_t)sum;
            }
            yb->d = 1.0f / iscale;
        }
    }
}

static float host_dot_iq2_xxs_block(const char *row, const block_q8_K *xq, uint32_t b) {
    const block_iq2_xxs *xb = (const block_iq2_xxs *)row + b;
    const block_q8_K *y = xq + b;
    int64_t bsum = 0;
    for (uint32_t ib32 = 0; ib32 < DS_QK_K / 32; ib32++) {
        const uint16_t *q2 = xb->qs + 4u * ib32;
        const uint32_t aux0 = (uint32_t)q2[0] | ((uint32_t)q2[1] << 16);
        const uint32_t aux1 = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
        const int32_t ls = (int32_t)(2u * (aux1 >> 28) + 1u);
        int32_t sumi = 0;
        for (uint32_t kk = 0; kk < 32; kk++) {
            const uint32_t l = kk >> 3, j = kk & 7u;
            const uint8_t grid_idx = (uint8_t)((aux0 >> (8u * l)) & 0xffu);
            const uint32_t sign_idx = (aux1 >> (7u * l)) & 127u;
            int32_t w = (int32_t)(uint8_t)(h_grid[grid_idx] >> (8u * j));
            if (h_ksigns[sign_idx] & (1u << j)) w = -w;
            sumi += w * (int32_t)y->qs[ib32 * 32 + kk];
        }
        bsum += (int64_t)sumi * ls;
    }
    return 0.125f * f16_to_f32_host(xb->d) * y->d * (float)bsum;
}

static float host_dot_q2_K_block(const char *row, const block_q8_K *xq, uint32_t b) {
    const block_q2_K *xb = (const block_q2_K *)row + b;
    const block_q8_K *y = xq + b;
    const uint8_t *sc = xb->scales;
    int summs = 0;
    for (int j = 0; j < 16; j++) summs += y->bsums[j] * (sc[j] >> 4);
    int isum = 0;
    int is = 0;
    const uint8_t *q2 = xb->qs;
    const int8_t *q8 = y->qs;
    for (int k = 0; k < (int)(DS_QK_K / 128); k++) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            for (int half = 0; half < 2; half++) {
                const int d = sc[is++] & 0x0f;
                int sum16 = 0;
                for (int i = 0; i < 16; i++)
                    sum16 += ((q2[half * 16 + i] >> shift) & 3) * (int)q8[half * 16 + i];
                isum += d * sum16;
            }
            shift += 2;
            q8 += 32;
        }
        q2 += 32;
    }
    return y->d * f16_to_f32_host(xb->d) * (float)isum -
           y->d * f16_to_f32_host(xb->dmin) * (float)summs;
}

/* host mirrors of the K-quant device dots: identical integer accumulation
 * order, scalar instead of dp4a */
static float host_dot_iq2_xs_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_iq2_xs *x = (const block_iq2_xs *)row + bi;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    uint64_t grid_host[512];
    uint8_t signs_host[128];
    cudaMemcpyFromSymbol(grid_host, cuda_iq2xs_grid, sizeof(grid_host));
    cudaMemcpyFromSymbol(signs_host, cuda_ksigns_iq2xs, sizeof(signs_host));
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) {
        const int ls1 = 2 * (x->scales[g] & 0x0f) + 1;
        const int ls2 = 2 * (x->scales[g] >> 4) + 1;
        int s1 = 0, s2 = 0;
        for (int j = 0; j < 4; j++) {
            const uint16_t q = x->qs[g * 4 + j];
            const uint8_t *gr = (const uint8_t *)&grid_host[q & 511];
            const uint8_t sgn = signs_host[q >> 9];
            int acc = 0;
            for (int i = 0; i < 8; i++) {
                int w = (int8_t)gr[i];
                if (sgn & (1 << i)) w = -w;
                acc += w * (int)q8[g * 32 + j * 8 + i];
            }
            if (j < 2) s1 += acc; else s2 += acc;
        }
        sumf += (float)(ls1 * s1 + ls2 * s2);
    }
    return 0.125f * f16_to_f32_host(x->d) * y->d * sumf;
}

static float host_dot_iq3_xxs_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)row + bi;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    uint32_t grid_host[256];
    uint8_t signs_host[128];
    cudaMemcpyFromSymbol(grid_host, cuda_iq3xxs_grid, sizeof(grid_host));
    cudaMemcpyFromSymbol(signs_host, cuda_ksigns_iq2xs, sizeof(signs_host));
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) {
        uint32_t aux;
        memcpy(&aux, x->qs + 64 + 4 * g, 4);
        const float db = f16_to_f32_host(x->d) * (0.5f + (float)(aux >> 28)) * 0.5f;
        int sumi = 0;
        for (int j = 0; j < 4; j++) {
            const uint8_t sgn = signs_host[(aux >> (7 * j)) & 127];
            const uint8_t *g0 = (const uint8_t *)&grid_host[x->qs[g * 8 + j * 2]];
            const uint8_t *g1 = (const uint8_t *)&grid_host[x->qs[g * 8 + j * 2 + 1]];
            for (int i = 0; i < 4; i++) {
                int w = (int8_t)g0[i];
                if (sgn & (1 << i)) w = -w;
                sumi += w * (int)q8[g * 32 + j * 8 + i];
            }
            for (int i = 0; i < 4; i++) {
                int w = (int8_t)g1[i];
                if (sgn & (1 << (4 + i))) w = -w;
                sumi += w * (int)q8[g * 32 + j * 8 + 4 + i];
            }
        }
        sumf += db * (float)sumi;
    }
    return y->d * sumf;
}

/* host reference for iq4_nl: same non-linear codebook as iq4_xs, one f16
 * scale per 32 values, no offset. Deliberately scalar - this is the
 * independent check the dp4a kernel is scored against. */
/* host reference for iq3_s, transcribed from ggml's dequantize_row_iq3_s:
 * scalar, no dp4a, no SIMD sign tricks - the independent check. */
static float host_dot_iq3_s_block(const char *row, const block_q8_K *xq, uint32_t bi);
static float host_dot_iq2_s_block(const char *row, const block_q8_K *xq, uint32_t bi);
static float host_dot_iq4_nl_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    static const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113};
    const char *base = row + (uint64_t)bi * 8u * sizeof(block_iq4_nl);
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const char *bp = base + (uint64_t)b * sizeof(block_iq4_nl);
        uint16_t d16;
        memcpy(&d16, bp, 2);
        int sumi = 0;
        for (int i = 0; i < 16; i++) {
            const unsigned char q = (unsigned char)bp[2 + i];
            sumi += kv[q & 0x0f] * (int)q8[b * 32 + i];
            sumi += kv[q >> 4] * (int)q8[b * 32 + 16 + i];
        }
        if (sumi != 0) sumf += f16_to_f32_host(d16) * (float)sumi;
    }
    return y->d * sumf;
}

static float host_dot_iq2_s_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    static const uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const block_iq2_s *x = (const block_iq2_s *)row + bi;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    const uint8_t *sgn_base = x->qs + DS_QK_K / 8;
    const float d = f16_to_f32_host(x->d);
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) {
        const unsigned qh = x->qh[g];
        for (int j = 0; j < 4; j++) {
            const unsigned idx = (unsigned)x->qs[g * 4 + j] | ((qh << (8 - 2 * j)) & 0x300u);
            const uint64_t gr = h_iq2s_grid[idx];
            const uint8_t *gb = (const uint8_t *)&gr;
            const uint8_t sb = sgn_base[g * 4 + j];
            /* l=0,1 take the low scale nibble; l=2,3 the high one */
            const int n = (j < 2) ? (x->scales[g] & 0x0f) : (x->scales[g] >> 4);
            const float dl = d * (0.5f + (float)n) * 0.25f;
            int acc = 0;
            for (int k = 0; k < 8; k++) {
                const int w = (sb & kmask[k]) ? -(int)gb[k] : (int)gb[k];
                acc += w * (int)q8[g * 32 + j * 8 + k];
            }
            sumf += dl * (float)acc;
        }
    }
    return y->d * sumf;
}

/* host reference for iq1_s, following ggml's vec_dot_iq1_s_q8_K: the
 * per-group +-0.125 delta folds through bsums here instead of the device
 * kernel's 8g+-1 integer route - agreement validates both formulations. */
static float host_dot_iq1_s_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_iq1_s *x = (const block_iq1_s *)row + bi;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    int sumi = 0, sumi1 = 0;
    for (int g = 0; g < 8; g++) {
        const unsigned qh = x->qh[g];
        const int ls = 2 * (int)((qh >> 12) & 7u) + 1;
        const int dsign = (qh & 0x8000u) ? -1 : 1;
        int lsum = 0;
        for (int j = 0; j < 4; j++) {
            const uint64_t gr = h_iq1s_grid[(unsigned)x->qs[g * 4 + j]
                                            | (((qh >> (3 * j)) & 7u) << 8)];
            const int8_t *gb = (const int8_t *)&gr;
            for (int k = 0; k < 8; k++)
                lsum += (int)gb[k] * (int)q8[g * 32 + j * 8 + k];
        }
        const int bsum = y->bsums[2 * g] + y->bsums[2 * g + 1];
        sumi += ls * lsum;
        sumi1 += ls * dsign * bsum;
    }
    return f16_to_f32_host(x->d) * y->d * ((float)sumi + 0.125f * (float)sumi1);
}

static float host_dot_iq3_s_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    static const uint8_t kmask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const block_iq3_s *x = (const block_iq3_s *)row + bi;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    const float d = f16_to_f32_host(x->d);
    float sumf = 0.0f;
    for (int g = 0; g < 8; g++) {
        const int sc = (g & 1) ? (x->scales[g >> 1] >> 4) : (x->scales[g >> 1] & 0xf);
        const float db = d * (float)(1 + 2 * sc);
        const uint8_t *qs = x->qs + g * 8;
        const uint8_t *sg = x->signs + g * 4;
        const unsigned qh = x->qh[g];
        int sumi = 0;
        for (int l = 0; l < 4; l++) {
            const unsigned i0 = (unsigned)qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
            const unsigned i1 = (unsigned)qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            uint32_t g0 = h_iq3s_grid[i0], g1 = h_iq3s_grid[i1];
            const uint8_t *b0 = (const uint8_t *)&g0;
            const uint8_t *b1 = (const uint8_t *)&g1;
            for (int j = 0; j < 4; j++) {
                const int v0 = (sg[l] & kmask[j]) ? -(int)b0[j] : (int)b0[j];
                const int v1 = (sg[l] & kmask[j + 4]) ? -(int)b1[j] : (int)b1[j];
                sumi += v0 * (int)q8[g * 32 + l * 8 + j];
                sumi += v1 * (int)q8[g * 32 + l * 8 + 4 + j];
            }
        }
        sumf += db * (float)sumi;
    }
    return y->d * sumf;
}

static float host_dot_mxfp4_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const char *base = row + (uint64_t)bi * 8u * sizeof(block_mxfp4);
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const char *bp = base + (uint64_t)b * sizeof(block_mxfp4);
        const unsigned char e = (unsigned char)bp[0];
        int sumi = 0;
        for (int i = 0; i < 16; i++) {
            const unsigned char q = (unsigned char)bp[1 + i];
            sumi += kv[q & 0x0f] * (int)q8[b * 32 + i];
            sumi += kv[q >> 4] * (int)q8[b * 32 + 16 + i];
        }
        if (sumi != 0) {
            /* mirrors mxfp4_scale_half: (e-1)<<23 IS 2^(e-127)/2 */
            float d = 0.0f;
            if (e >= 2) {
                const uint32_t bits = (uint32_t)(e - 1) << 23;
                memcpy(&d, &bits, 4);
            }
            sumf += d * (float)sumi;
        }
    }
    return y->d * sumf;
}

static float host_dot_nvfp4_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const char *base = row + (uint64_t)bi * 144u;
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float sumf = 0.0f;
    for (int b = 0; b < 4; b++) {
        const char *bp = base + (uint64_t)b * 36u;
        for (int sub = 0; sub < 4; sub++) {
            const unsigned char e = (unsigned char)bp[sub];
            int sumi = 0;
            for (int i = 0; i < 8; i++) {
                const unsigned char q = (unsigned char)bp[4 + sub * 8 + i];
                sumi += kv[q & 0x0f] * (int)q8[b * 64 + sub * 16 + i];
                sumi += kv[q >> 4] * (int)q8[b * 64 + sub * 16 + 8 + i];
            }
            /* ggml_ue4m3_to_fp32 verbatim (0 and 0x7F are zero) */
            float d = 0.0f;
            if (e != 0 && e != 0x7F) {
                const int ex = (e >> 3) & 0xF;
                const int man = e & 7;
                d = (ex == 0 ? ldexpf((float)man, -9)
                             : ldexpf(1.0f + (float)man / 8.0f, ex - 7)) * 0.5f;
            }
            sumf += d * (float)sumi;
        }
    }
    return y->d * sumf;
}

static float host_dot_q4_0_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q4_0 *xb = (const block_q4_0 *)(row + (uint64_t)bi * 8u * sizeof(block_q4_0));
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const block_q4_0 *x = xb + b;
        int sumi = 0;
        for (int i = 0; i < 16; i++) {
            sumi += (int)(x->qs[i] & 0x0f) * (int)q8[b * 32 + i];
            sumi += (int)(x->qs[i] >> 4) * (int)q8[b * 32 + 16 + i];
        }
        const int bsum = y->bsums[2 * b] + y->bsums[2 * b + 1];
        if (sumi != 0 || bsum != 0) {
            sumf += f16_to_f32_host(x->d) * (float)(sumi - 8 * bsum);
        }
    }
    return y->d * sumf;
}

static float host_dot_q8_0_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const q8_0_block *xb = (const q8_0_block *)(row + (uint64_t)bi * 8u * sizeof(q8_0_block));
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const q8_0_block *x = xb + b;
        int sumi = 0;
        for (int i = 0; i < 32; i++) sumi += (int)x->q[i] * (int)q8[b * 32 + i];
        if (sumi != 0) sumf += f16_to_f32_host(x->scale_f16) * (float)sumi;
    }
    return y->d * sumf;
}

static float host_dot_q3_K_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q3_K *x = (const block_q3_K *)row + bi;
    const block_q8_K *y = xq + bi;
    int8_t sc[16];
    k3_unpack_scales(x->scales, sc);
    const uint8_t *q3 = x->qs;
    const uint8_t *hm = x->hmask;
    const int8_t *q8 = y->qs;
    int isum = 0;
    uint32_t hbit = 1u;
    int is = 0;
    for (int k = 0; k < 2; k++) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            for (int half = 0; half < 2; half++) {
                int s16 = 0;
                for (int i = 0; i < 16; i++) {
                    const int l = half * 16 + i;
                    int q = (q3[l] >> shift) & 3;
                    if ((hm[l] & hbit) == 0u) q -= 4;
                    s16 += q * (int)q8[l];
                }
                isum += (int)sc[is++] * s16;
            }
            shift += 2;
            q8 += 32;
            hbit <<= 1u;
        }
        q3 += 32;
    }
    return f16_to_f32_host(x->d) * y->d * (float)isum;
}

static const int8_t kh_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float host_dot_iq4_xs_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_iq4_xs *x = (const block_iq4_xs *)row + bi;
    const block_q8_K *y = xq + bi;
    const uint8_t *qs = x->qs;
    const int8_t *q8 = y->qs;
    const uint16_t sh = x->scales_h;
    float sumf = 0.0f;
    int any = 0;
    for (int ib = 0; ib < 8; ib++) {
        const int ls = (int)(((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                             (((sh >> (2 * ib)) & 3) << 4)) - 32;
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = qs[j];
            sumi += kh_iq4nl[b & 0xf] * (int)q8[j];
            sumi += kh_iq4nl[b >> 4] * (int)q8[j + 16];
        }
        if (sumi != 0) { sumf += (float)(ls * sumi); any = 1; }
        qs += 16;
        q8 += 32;
    }
    return any ? f16_to_f32_host(x->d) * y->d * sumf : 0.0f;
}

static float host_dot_q4_K_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q4_K *x = (const block_q4_K *)row + bi;
    const block_q8_K *y = xq + bi;
    const uint8_t *q4 = x->qs;
    const int8_t *q8 = y->qs;
    int isum = 0, msum = 0;
    for (int j = 0; j < 4; j++) {
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * j, x->scales, &sc1, &m1);
        k4_scale_min(2 * j + 1, x->scales, &sc2, &m2);
        int s1 = 0, s2 = 0;
        for (int i = 0; i < 32; i++) {
            s1 += (int)(q4[i] & 0x0f) * (int)q8[i];
            s2 += (int)(q4[i] >> 4) * (int)q8[32 + i];
        }
        isum += (int)sc1 * s1 + (int)sc2 * s2;
        msum += (int)m1 * (y->bsums[4 * j] + y->bsums[4 * j + 1]) +
                (int)m2 * (y->bsums[4 * j + 2] + y->bsums[4 * j + 3]);
        q4 += 32;
        q8 += 64;
    }
    return f16_to_f32_host(x->d) * y->d * (float)isum -
           f16_to_f32_host(x->dmin) * y->d * (float)msum;
}

static float host_dot_q5_K_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q5_K *x = (const block_q5_K *)row + bi;
    const block_q8_K *y = xq + bi;
    const uint8_t *q5 = x->qs;
    const uint8_t *qh = x->qh;
    const int8_t *q8 = y->qs;
    int isum = 0, msum = 0;
    for (int j = 0; j < 4; j++) {
        uint8_t sc1, m1, sc2, m2;
        k4_scale_min(2 * j, x->scales, &sc1, &m1);
        k4_scale_min(2 * j + 1, x->scales, &sc2, &m2);
        int s1 = 0, s2 = 0;
        for (int i = 0; i < 32; i++) {
            const int h1 = (qh[i] >> (2 * j)) & 1;
            const int h2 = (qh[i] >> (2 * j + 1)) & 1;
            s1 += ((int)(q5[i] & 0x0f) | (h1 << 4)) * (int)q8[i];
            s2 += ((int)(q5[i] >> 4) | (h2 << 4)) * (int)q8[32 + i];
        }
        isum += (int)sc1 * s1 + (int)sc2 * s2;
        msum += (int)m1 * (y->bsums[4 * j] + y->bsums[4 * j + 1]) +
                (int)m2 * (y->bsums[4 * j + 2] + y->bsums[4 * j + 3]);
        q5 += 32;
        q8 += 64;
    }
    return f16_to_f32_host(x->d) * y->d * (float)isum -
           f16_to_f32_host(x->dmin) * y->d * (float)msum;
}

static float host_dot_q6_K_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q6_K *x = (const block_q6_K *)row + bi;
    const block_q8_K *y = xq + bi;
    const uint8_t *ql = x->ql;
    const uint8_t *qh = x->qh;
    const int8_t *sc = x->scales;
    const int8_t *q8 = y->qs;
    int isum = 0;
    for (int j = 0; j < 2; j++) {
        int g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 32; i++) {
            const int sub = i >> 4;
            const int v0 = ((int)(ql[i] & 0x0f) | (((qh[i] >> 0) & 3) << 4)) - 32;
            const int v1 = ((int)(ql[32 + i] & 0x0f) | (((qh[i] >> 2) & 3) << 4)) - 32;
            const int v2 = ((int)(ql[i] >> 4) | (((qh[i] >> 4) & 3) << 4)) - 32;
            const int v3 = ((int)(ql[32 + i] >> 4) | (((qh[i] >> 6) & 3) << 4)) - 32;
            g[0 + sub] += v0 * (int)q8[i];
            g[2 + sub] += v1 * (int)q8[32 + i];
            g[4 + sub] += v2 * (int)q8[64 + i];
            g[6 + sub] += v3 * (int)q8[96 + i];
        }
        for (int k = 0; k < 8; k++) isum += (int)sc[k] * g[k];
        sc += 8;
        ql += 64;
        qh += 32;
        q8 += 128;
    }
    return f16_to_f32_host(x->d) * y->d * (float)isum;
}

static float host_dot_q5_1_block(const char *row, const block_q8_K *xq, uint32_t bi) {
    const block_q5_1 *xb = (const block_q5_1 *)(row + (uint64_t)bi * 8u * sizeof(block_q5_1));
    const block_q8_K *y = xq + bi;
    const int8_t *q8 = y->qs;
    float sumf = 0.0f;
    for (int b = 0; b < 8; b++) {
        const block_q5_1 *x = xb + b;
        uint32_t qh;
        memcpy(&qh, &x->qh, 4);
        int sumi = 0;
        for (int i = 0; i < 16; i++) {
            const int lo = (int)(x->qs[i] & 0x0f) | (int)(((qh >> i) & 1u) << 4);
            const int hi = (int)(x->qs[i] >> 4) | (int)(((qh >> (i + 16)) & 1u) << 4);
            sumi += lo * (int)q8[b * 32 + i];
            sumi += hi * (int)q8[b * 32 + 16 + i];
        }
        const int bsum = y->bsums[2 * b] + y->bsums[2 * b + 1];
        if (sumi != 0 || bsum != 0) {
            sumf += f16_to_f32_host(x->d) * (float)sumi + f16_to_f32_host(x->m) * (float)bsum;
        }
    }
    return y->d * sumf;
}

static void fill_slab(char *slab, uint32_t n_rows, uint32_t n_el,
                      uint64_t row_bytes, uint32_t quant) {
    for (uint32_t r = 0; r < n_rows; r++) {
        char *row = slab + (uint64_t)r * row_bytes;
        for (uint64_t b = 0; b < row_bytes; b++) row[b] = (char)test_randbyte();
        /* overwrite scale halves with sane small values (random f16 bits
         * can be inf/nan) */
        for (uint32_t blk = 0; blk < (n_el + DS_QK_K - 1) / DS_QK_K; blk++) {
            const uint16_t dv = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
            const uint16_t dm = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f);
            switch (quant) {
            case DS_QUANT_Q2_K: {
                block_q2_K *q = (block_q2_K *)row + blk;
                q->d = dv;
                q->dmin = dm;
                break;
            }
            case DS_QUANT_IQ2_XS: {
                block_iq2_xs *q = (block_iq2_xs *)row + blk;
                q->d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.1f + 0.001f);
                break;
            }
            case DS_QUANT_IQ3_XXS: {
                block_iq3_xxs *q = (block_iq3_xxs *)row + blk;
                q->d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.1f + 0.001f);
                break;
            }
            case DS_QUANT_IQ2_S: {
                block_iq2_s *q = (block_iq2_s *)row + blk;
                q->d = dv;
                break;
            }
            case DS_QUANT_IQ1_S: {
                /* random qh bits are all valid: 11-bit grid indices cover
                 * the full 2048-entry table, scale and delta sign are free */
                block_iq1_s *q = (block_iq1_s *)row + blk;
                q->d = dv;
                break;
            }
            case DS_QUANT_IQ3_S: {
                block_iq3_s *q = (block_iq3_s *)row + blk;
                q->d = dv;
                break;
            }
            case DS_QUANT_IQ4_NL: {
                if (blk == 0) {
                    block_iq4_nl *q = (block_iq4_nl *)row;
                    for (uint32_t k = 0; k < n_el / 32u; k++)
                        q[k].d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
                }
                break;
            }
            case DS_QUANT_Q4_0: {
                if (blk == 0) {
                    block_q4_0 *q = (block_q4_0 *)row;
                    for (uint32_t k = 0; k < n_el / 32u; k++)
                        q[k].d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
                }
                break;
            }
            case DS_QUANT_MXFP4: {
                if (blk == 0) {
                    /* E8M0 around 2^-5..2^-1 keeps the doubled E2M1 table in
                     * the same magnitude range the other formats test at */
                    for (uint32_t k = 0; k < n_el / 32u; k++) {
                        row[k * sizeof(block_mxfp4)] =
                                (char)(unsigned char)(122 + (k % 5));
                    }
                }
                break;
            }
            case DS_QUANT_Q5_1: {
                if (blk == 0) {
                    block_q5_1 *q = (block_q5_1 *)row;
                    for (uint32_t k = 0; k < n_el / 32u; k++) {
                        q[k].d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
                        q[k].m = f32_to_f16_bits(gqa_test_randf() * 0.05f);
                    }
                }
                break;
            }
            case DS_QUANT_Q8_0: {
                if (blk == 0) {
                    q8_0_block *q = (q8_0_block *)row;
                    for (uint32_t k = 0; k < n_el / 32u; k++)
                        q[k].scale_f16 = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
                }
                break;
            }
            case DS_QUANT_Q3_K: {
                block_q3_K *q = (block_q3_K *)row + blk;
                q->d = dv;
                break;
            }
            case DS_QUANT_Q4_K: {
                block_q4_K *q = (block_q4_K *)row + blk;
                q->d = dv;
                q->dmin = dm;
                break;
            }
            case DS_QUANT_Q5_K: {
                block_q5_K *q = (block_q5_K *)row + blk;
                q->d = dv;
                q->dmin = dm;
                break;
            }
            case DS_QUANT_Q6_K: {
                block_q6_K *q = (block_q6_K *)row + blk;
                q->d = dv;
                break;
            }
            case DS_QUANT_IQ4_XS: {
                block_iq4_xs *q = (block_iq4_xs *)row + blk;
                q->d = dv;
                break;
            }
            default: {
                block_iq2_xxs *q = (block_iq2_xxs *)row + blk;
                q->d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.1f + 0.001f);
                break;
            }
            }
        }
    }
}

/* GPU q8_K quantizer vs the host mirror. Not bit-exact: both ds and
 * ds4 build with --use_fast_math, so device division is approximate; allow
 * +-1 on quants at rounding boundaries and last-ulp scale drift, and check
 * bsums are self-consistent with the GPU quants. */
static int q8_K_quantize_selftest(void) {
    const uint32_t in_dim = 512, n_rows = 5;
    const uint32_t blocks = in_dim / DS_QK_K;
    float *x = (float *)malloc((uint64_t)n_rows * in_dim * sizeof(float));
    block_q8_K *ref = (block_q8_K *)malloc((uint64_t)n_rows * blocks * sizeof(block_q8_K));
    block_q8_K *gpu = (block_q8_K *)malloc((uint64_t)n_rows * blocks * sizeof(block_q8_K));
    for (uint64_t i = 0; i < (uint64_t)n_rows * in_dim; i++) x[i] = gqa_test_randf() * 3.0f;
    host_quantize_q8_K(ref, x, in_dim, n_rows);

    void *x_dev = NULL, *q_dev = NULL;
    const uint64_t q_bytes = (uint64_t)n_rows * blocks * sizeof(block_q8_K);
    int ok = cuda_ok(cudaMalloc(&x_dev, (uint64_t)n_rows * in_dim * 4), "x alloc") &&
             cuda_ok(cudaMalloc(&q_dev, q_bytes), "q alloc") &&
             cuda_ok(cudaMemcpy(x_dev, x, (uint64_t)n_rows * in_dim * 4, cudaMemcpyHostToDevice), "x h2d") &&
             ig_quantize_q8_K(q_dev, x_dev, in_dim, n_rows) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(gpu, q_dev, q_bytes, cudaMemcpyDeviceToHost), "q d2h");
    uint64_t q_off = 0;
    float d_maxrel = 0.0f;
    if (ok) {
        for (uint32_t bi = 0; bi < n_rows * blocks && ok; bi++) {
            const block_q8_K *r = &ref[bi], *g = &gpu[bi];
            const float dr = fabsf(g->d - r->d) / fmaxf(fabsf(r->d), 1e-30f);
            if (dr > d_maxrel) d_maxrel = dr;
            ok = dr <= 4e-7f;
            for (uint32_t i = 0; i < DS_QK_K && ok; i++) {
                const int diff = abs((int)g->qs[i] - (int)r->qs[i]);
                if (diff > 0) q_off++;
                ok = diff <= 1;
            }
            for (uint32_t j = 0; j < DS_QK_K / 16 && ok; j++) {
                int sum = 0;
                for (int i = 0; i < 16; i++) sum += g->qs[j * 16 + i];
                ok = g->bsums[j] == (int16_t)sum;
            }
        }
    }
    fprintf(stderr, "q8_K-quantize-selftest: %s (quants off-by-one %llu/%u, d max rel %.2e)\n",
            ok ? "PASS" : "FAIL", (unsigned long long)q_off,
            n_rows * blocks * DS_QK_K, (double)d_maxrel);
    if (x_dev) cudaFree(x_dev);
    if (q_dev) cudaFree(q_dev);
    free(x); free(ref); free(gpu);
    return ok;
}

static int moe_selftest_one2(uint32_t quant, const char *name, uint32_t mid_dim) {
    const uint32_t in_dim = 512, out_dim = 320;
    const uint32_t n_expert = 8, n_used = 4, n_tok = 3;
    const uint32_t in_blocks = in_dim / DS_QK_K;
    const uint32_t mid_blocks = (mid_dim + DS_QK_K - 1) / DS_QK_K;
    uint64_t block_bytes;
    float (*dot)(const char *, const block_q8_K *, uint32_t);
    switch (quant) {
    case DS_QUANT_Q2_K:   block_bytes = sizeof(block_q2_K);    dot = host_dot_q2_K_block;    break;
    case DS_QUANT_Q3_K:   block_bytes = sizeof(block_q3_K);    dot = host_dot_q3_K_block;    break;
    case DS_QUANT_IQ2_XS: block_bytes = sizeof(block_iq2_xs);  dot = host_dot_iq2_xs_block;  break;
    case DS_QUANT_IQ3_XXS: block_bytes = sizeof(block_iq3_xxs); dot = host_dot_iq3_xxs_block; break;
    case DS_QUANT_Q4_0:   block_bytes = 8 * sizeof(block_q4_0); dot = host_dot_q4_0_block;   break;
    case DS_QUANT_Q5_1:   block_bytes = 8 * sizeof(block_q5_1); dot = host_dot_q5_1_block;   break;
    case DS_QUANT_Q8_0:   block_bytes = 8 * sizeof(q8_0_block); dot = host_dot_q8_0_block;   break;
    case DS_QUANT_IQ4_XS: block_bytes = sizeof(block_iq4_xs);   dot = host_dot_iq4_xs_block; break;
    case DS_QUANT_MXFP4:  block_bytes = 8 * sizeof(block_mxfp4); dot = host_dot_mxfp4_block; break;
    case DS_QUANT_NVFP4:  block_bytes = 144; dot = host_dot_nvfp4_block; break;
    case DS_QUANT_IQ4_NL: block_bytes = 8 * sizeof(block_iq4_nl); dot = host_dot_iq4_nl_block; break;
    case DS_QUANT_IQ3_S:  block_bytes = sizeof(block_iq3_s);      dot = host_dot_iq3_s_block; break;
    case DS_QUANT_IQ2_S:  block_bytes = sizeof(block_iq2_s);      dot = host_dot_iq2_s_block; break;
    case DS_QUANT_IQ1_S:  block_bytes = sizeof(block_iq1_s);      dot = host_dot_iq1_s_block; break;
    case DS_QUANT_Q4_K:   block_bytes = sizeof(block_q4_K);    dot = host_dot_q4_K_block;    break;
    case DS_QUANT_Q5_K:   block_bytes = sizeof(block_q5_K);    dot = host_dot_q5_K_block;    break;
    case DS_QUANT_Q6_K:   block_bytes = sizeof(block_q6_K);    dot = host_dot_q6_K_block;    break;
    default:                  block_bytes = sizeof(block_iq2_xxs); dot = host_dot_iq2_xxs_block; break;
    }
    /* sub-block quants (q4_0/q5_1) pack rows exactly (22 blocks for 704),
     * not per-superblock - mirror the real file row layout */
    const int subblock = quant == DS_QUANT_Q4_0 || quant == DS_QUANT_Q5_1 ||
                         quant == DS_QUANT_Q8_0 || quant == DS_QUANT_MXFP4 ||
                         quant == DS_QUANT_IQ4_NL;
    const uint64_t pair_row_bytes = (uint64_t)in_blocks * block_bytes;
    const uint64_t down_row_bytes = subblock
            ? (uint64_t)(mid_dim / 32) * (block_bytes / 8)
            : (uint64_t)mid_blocks * block_bytes;
    const uint64_t gate_slab_bytes = (uint64_t)n_expert * mid_dim * pair_row_bytes;
    const uint64_t down_slab_bytes = (uint64_t)n_expert * out_dim * down_row_bytes;

    /* +256: host reference dots read phantom tail sub-blocks past the last
     * row (up to 68B for q8_0 at 704) - mirror the engine's SLAB_SLACK */
    char *gate = (char *)malloc(gate_slab_bytes + 256);
    char *up = (char *)malloc(gate_slab_bytes + 256);
    char *down = (char *)malloc(down_slab_bytes + 256);
    memset(gate + gate_slab_bytes, 0, 256);
    memset(up + gate_slab_bytes, 0, 256);
    memset(down + down_slab_bytes, 0, 256);
    float *x = (float *)malloc((uint64_t)n_tok * in_dim * sizeof(float));
    float *w = (float *)malloc((uint64_t)n_tok * n_used * sizeof(float));
    int32_t *sel = (int32_t *)malloc((uint64_t)n_tok * n_used * sizeof(int32_t));
    block_q8_K *xq = (block_q8_K *)malloc((uint64_t)n_tok * in_blocks * sizeof(block_q8_K));
    float *mid_host = (float *)malloc((uint64_t)n_tok * n_used * mid_dim * sizeof(float));
    block_q8_K *midq = (block_q8_K *)malloc((uint64_t)n_tok * n_used * mid_blocks * sizeof(block_q8_K));
    float *mid_ref = (float *)calloc((uint64_t)n_tok * n_used * mid_dim, sizeof(float));
    float *out_ref = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    float *mid_gpu = (float *)malloc((uint64_t)n_tok * n_used * mid_dim * sizeof(float));
    float *out_gpu = (float *)malloc((uint64_t)n_tok * out_dim * sizeof(float));

    fill_slab(gate, n_expert * mid_dim, in_dim, pair_row_bytes, quant);
    fill_slab(up, n_expert * mid_dim, in_dim, pair_row_bytes, quant);
    fill_slab(down, n_expert * out_dim, mid_dim, down_row_bytes, quant);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();
    for (uint64_t i = 0; i < (uint64_t)n_tok * n_used * mid_dim; i++)
        mid_host[i] = gqa_test_randf();
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t s = 0; s < n_used; s++) {
            sel[t * n_used + s] = (int32_t)(test_randbyte() % n_expert);
            w[t * n_used + s] = fabsf(gqa_test_randf()) + 0.1f;
        }
    }
    sel[1 * n_used + 2] = -1; /* one unrouted slot: NULL ptrs, zero output */

    /* both sides consume the same host-quantized activations (the GPU
     * quantizer is proven bit-exact separately) */
    host_quantize_q8_K(xq, x, in_dim, n_tok);
    host_quantize_q8_K(midq, mid_host, mid_dim, n_tok * n_used);

    void *gate_dev = NULL, *up_dev = NULL, *down_dev = NULL;
    void *xq_dev = NULL, *midq_dev = NULL, *w_dev = NULL, *ptrs_dev = NULL;
    void *mid_dev = NULL, *out_dev = NULL;
    ig_expert_ptrs ptrs[n_tok * n_used] = {}; /* bias fields must be null */
    const uint64_t xq_bytes = (uint64_t)n_tok * in_blocks * sizeof(block_q8_K);
    const uint64_t midq_bytes = (uint64_t)n_tok * n_used * mid_blocks * sizeof(block_q8_K);
    /* +256: the device dots read the same phantom tail as the host ones */
    int ok = cuda_ok(cudaMalloc(&gate_dev, gate_slab_bytes + 256), "gate alloc") &&
             cuda_ok(cudaMalloc(&up_dev, gate_slab_bytes + 256), "up alloc") &&
             cuda_ok(cudaMalloc(&down_dev, down_slab_bytes + 256), "down alloc") &&
             cuda_ok(cudaMalloc(&xq_dev, xq_bytes), "xq alloc") &&
             cuda_ok(cudaMalloc(&midq_dev, midq_bytes), "midq alloc") &&
             cuda_ok(cudaMalloc(&w_dev, (uint64_t)n_tok * n_used * sizeof(float)), "w alloc") &&
             cuda_ok(cudaMalloc(&ptrs_dev, sizeof(ptrs)), "ptrs alloc") &&
             cuda_ok(cudaMalloc(&mid_dev, (uint64_t)n_tok * n_used * mid_dim * sizeof(float)), "mid alloc") &&
             cuda_ok(cudaMalloc(&out_dev, (uint64_t)n_tok * out_dim * sizeof(float)), "out alloc") &&
             cuda_ok(cudaMemcpy(gate_dev, gate, gate_slab_bytes, cudaMemcpyHostToDevice), "gate h2d") &&
             cuda_ok(cudaMemcpy(up_dev, up, gate_slab_bytes, cudaMemcpyHostToDevice), "up h2d") &&
             cuda_ok(cudaMemcpy(down_dev, down, down_slab_bytes, cudaMemcpyHostToDevice), "down h2d") &&
             cuda_ok(cudaMemcpy(xq_dev, xq, xq_bytes, cudaMemcpyHostToDevice), "xq h2d") &&
             cuda_ok(cudaMemcpy(midq_dev, midq, midq_bytes, cudaMemcpyHostToDevice), "midq h2d") &&
             cuda_ok(cudaMemcpy(w_dev, w, (uint64_t)n_tok * n_used * sizeof(float), cudaMemcpyHostToDevice), "w h2d");

    for (uint32_t i = 0; i < n_tok * n_used; i++) {
        const int32_t e = sel[i];
        if (e < 0) {
            ptrs[i].gate = ptrs[i].up = ptrs[i].down = NULL;
            continue;
        }
        ptrs[i].gate = (char *)gate_dev + (uint64_t)e * mid_dim * pair_row_bytes;
        ptrs[i].up = (char *)up_dev + (uint64_t)e * mid_dim * pair_row_bytes;
        ptrs[i].down = (char *)down_dev + (uint64_t)e * out_dim * down_row_bytes;
    }
    ok = ok && cuda_ok(cudaMemcpy(ptrs_dev, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice), "ptrs h2d") &&
         ig_moe_pair_swiglu(mid_dev, ptrs_dev, w_dev, xq_dev,
                                in_dim, mid_dim, n_used, n_tok,
                                pair_row_bytes, quant, 0) &&
         ig_moe_down(out_dev, ptrs_dev, midq_dev, mid_dim, out_dim,
                         n_used, n_tok, down_row_bytes, quant) &&
         cuda_ok(cudaDeviceSynchronize(), "sync") &&
         cuda_ok(cudaMemcpy(mid_gpu, mid_dev, (uint64_t)n_tok * n_used * mid_dim * sizeof(float), cudaMemcpyDeviceToHost), "mid d2h") &&
         cuda_ok(cudaMemcpy(out_gpu, out_dev, (uint64_t)n_tok * out_dim * sizeof(float), cudaMemcpyDeviceToHost), "out d2h");

    /* host reference: same integer block dots, f32 accumulation */
    for (uint32_t t = 0; t < n_tok && ok; t++) {
        for (uint32_t s = 0; s < n_used; s++) {
            const int32_t e = sel[t * n_used + s];
            if (e < 0) continue;
            const char *gs = gate + (uint64_t)e * mid_dim * pair_row_bytes;
            const char *us = up + (uint64_t)e * mid_dim * pair_row_bytes;
            const block_q8_K *txq = xq + (uint64_t)t * in_blocks;
            for (uint32_t r = 0; r < mid_dim; r++) {
                float ag = 0.0f, au = 0.0f;
                for (uint32_t b = 0; b < in_blocks; b++) {
                    ag += dot(gs + (uint64_t)r * pair_row_bytes, txq, b);
                    au += dot(us + (uint64_t)r * pair_row_bytes, txq, b);
                }
                const float sw = ag / (1.0f + expf(-ag));
                mid_ref[((uint64_t)t * n_used + s) * mid_dim + r] =
                    sw * au * w[t * n_used + s];
            }
        }
        for (uint32_t r = 0; r < out_dim; r++) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < n_used; s++) {
                const int32_t e = sel[t * n_used + s];
                if (e < 0) continue;
                const char *dr = down + (uint64_t)e * out_dim * down_row_bytes +
                                 (uint64_t)r * down_row_bytes;
                const block_q8_K *smq = midq + ((uint64_t)t * n_used + s) * mid_blocks;
                for (uint32_t b = 0; b < mid_blocks; b++)
                    acc += dot(dr, smq, b);
            }
            out_ref[(uint64_t)t * out_dim + r] = acc;
        }
    }

    float mid_maxd = 0.0f, mid_maxref = 0.0f, out_maxd = 0.0f, out_maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * n_used * mid_dim; i++) {
            const float d = fabsf(mid_gpu[i] - mid_ref[i]);
            if (d > mid_maxd) mid_maxd = d;
            const float a = fabsf(mid_ref[i]);
            if (a > mid_maxref) mid_maxref = a;
        }
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            const float d = fabsf(out_gpu[i] - out_ref[i]);
            if (d > out_maxd) out_maxd = d;
            const float a = fabsf(out_ref[i]);
            if (a > out_maxref) out_maxref = a;
        }
        ok = mid_maxd <= 1e-3f * (mid_maxref > 1.0f ? mid_maxref : 1.0f) &&
             out_maxd <= 1e-3f * (out_maxref > 1.0f ? out_maxref : 1.0f);
    }

    /* grouped-path crosscheck (mma variant on iq2_xxs/sm_80+): CSR of the
     * same routing, compared against the (host-validated) plain output.
     * Tolerance is looser: the mma path reorders float accumulation. */
    if (ok && mid_dim % DS_QK_K == 0) {
        uint32_t gsel[64];
        uint32_t n_group = 0;
        uint32_t starts_h[65];
        uint32_t pairs_h[64];
        ig_expert_ptrs gptrs_h[64] = {}; /* bias fields must be null */
        /* group by expert (matches the engine's pointer-keyed grouping) */
        for (uint32_t si = 0; si < n_tok * n_used; si++) {
            if (sel[si] < 0) continue;
            uint32_t gi = n_group;
            for (uint32_t k2 = 0; k2 < n_group; k2++) {
                if (gsel[k2] == (uint32_t)sel[si]) { gi = k2; break; }
            }
            if (gi == n_group) gsel[n_group++] = (uint32_t)sel[si];
        }
        uint32_t cursor = 0;
        for (uint32_t k2 = 0; k2 < n_group; k2++) {
            starts_h[k2] = cursor;
            const uint32_t e = gsel[k2];
            gptrs_h[k2].gate = (char *)gate_dev + (uint64_t)e * mid_dim * pair_row_bytes;
            gptrs_h[k2].up = (char *)up_dev + (uint64_t)e * mid_dim * pair_row_bytes;
            gptrs_h[k2].down = (char *)down_dev + (uint64_t)e * out_dim * down_row_bytes;
            for (uint32_t si = 0; si < n_tok * n_used; si++) {
                if (sel[si] == (int32_t)e) {
                    pairs_h[cursor++] = ((si / n_used) << 4) | (si % n_used);
                }
            }
        }
        starts_h[n_group] = cursor;
        void *gp_d = NULL, *st_d = NULL, *pr_d = NULL, *partial_d = NULL;
        float *mid2 = (float *)malloc((uint64_t)n_tok * n_used * mid_dim * 4);
        float *out2 = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        const uint64_t partial_bytes = (uint64_t)n_tok * n_used * out_dim * 4;
        ok = cuda_ok(cudaMalloc(&gp_d, sizeof(gptrs_h)), "gp") &&
             cuda_ok(cudaMalloc(&st_d, sizeof(starts_h)), "st") &&
             cuda_ok(cudaMalloc(&pr_d, sizeof(pairs_h)), "pr") &&
             cuda_ok(cudaMalloc(&partial_d, partial_bytes), "partial") &&
             cuda_ok(cudaMemcpy(gp_d, gptrs_h, sizeof(gptrs_h), cudaMemcpyHostToDevice), "gp h2d") &&
             cuda_ok(cudaMemcpy(st_d, starts_h, sizeof(starts_h), cudaMemcpyHostToDevice), "st h2d") &&
             cuda_ok(cudaMemcpy(pr_d, pairs_h, sizeof(pairs_h), cudaMemcpyHostToDevice), "pr h2d") &&
             cuda_ok(cudaMemset(mid_dev, 0, (uint64_t)n_tok * n_used * mid_dim * 4), "mid clear") &&
             cuda_ok(cudaMemset(partial_d, 0, partial_bytes), "partial clear") &&
             ig_moe_pair_swiglu_grouped(mid_dev, gp_d, st_d, pr_d, w_dev, xq_dev,
                                            in_dim, mid_dim, n_used, n_group,
                                            pair_row_bytes, quant, 0) &&
             ig_moe_down_grouped(partial_d, gp_d, st_d, pr_d, midq_dev,
                                     mid_dim, out_dim, n_used, n_group,
                                     down_row_bytes, quant) &&
             ig_moe_slot_sum(out_dev, partial_d, out_dim, n_used, n_tok) &&
             cuda_ok(cudaDeviceSynchronize(), "gsync") &&
             cuda_ok(cudaMemcpy(mid2, mid_dev, (uint64_t)n_tok * n_used * mid_dim * 4, cudaMemcpyDeviceToHost), "mid2 d2h") &&
             cuda_ok(cudaMemcpy(out2, out_dev, (uint64_t)n_tok * out_dim * 4, cudaMemcpyDeviceToHost), "out2 d2h");
        float gmaxd = 0.0f;
        if (ok) {
            for (uint64_t i = 0; i < (uint64_t)n_tok * n_used * mid_dim; i++) {
                /* NULL-slot rows are zero in grouped, nonzero-garbage-free
                 * in plain (plain writes 0 too) - direct compare ok */
                const float d = fabsf(mid2[i] - mid_gpu[i]);
                if (d > gmaxd) gmaxd = d;
            }
            for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
                const float d = fabsf(out2[i] - out_gpu[i]);
                if (d > gmaxd) gmaxd = d;
            }
            ok = gmaxd <= 5e-3f * (out_maxref > 1.0f ? out_maxref : 1.0f);
            fprintf(stderr, "moe-selftest %s grouped/mma crosscheck: %s (max diff vs plain %.2e)\n",
                    name, ok ? "PASS" : "FAIL", (double)gmaxd);
        }
        if (gp_d) cudaFree(gp_d);
        if (st_d) cudaFree(st_d);
        if (pr_d) cudaFree(pr_d);
        if (partial_d) cudaFree(partial_d);
        free(mid2); free(out2);
    }
    fprintf(stderr, "moe-selftest %s: %s (mid max diff %.2e, out max diff %.2e, max |out ref| %.2e)\n",
            name, ok ? "PASS" : "FAIL", (double)mid_maxd, (double)out_maxd,
            (double)out_maxref);
    if (gate_dev) cudaFree(gate_dev);
    if (up_dev) cudaFree(up_dev);
    if (down_dev) cudaFree(down_dev);
    if (xq_dev) cudaFree(xq_dev);
    if (midq_dev) cudaFree(midq_dev);
    if (w_dev) cudaFree(w_dev);
    if (ptrs_dev) cudaFree(ptrs_dev);
    if (mid_dev) cudaFree(mid_dev);
    if (out_dev) cudaFree(out_dev);
    free(gate); free(up); free(down); free(x); free(w); free(sel);
    free(xq); free(mid_host); free(midq);
    free(mid_ref); free(out_ref); free(mid_gpu); free(out_gpu);
    return ok;
}

static int moe_selftest_one(uint32_t quant, const char *name) {
    return moe_selftest_one2(quant, name, 256);
}

extern "C" int ig_moe_selftest(void) {
    if (!cuda_ok(cudaMemcpyFromSymbol(h_ksigns, cuda_ksigns_iq2xs,
                                      sizeof(h_ksigns)), "ksigns fetch") ||
        !cuda_ok(cudaMemcpyFromSymbol(h_grid, cuda_iq2xxs_grid,
                                      sizeof(h_grid)), "grid fetch") ||
        !cuda_ok(cudaMemcpyFromSymbol(h_iq3s_grid, cuda_iq3s_grid,
                                      sizeof(h_iq3s_grid)), "iq3s grid fetch") ||
        !cuda_ok(cudaMemcpyFromSymbol(h_iq2s_grid, cuda_iq2s_grid,
                                      sizeof(h_iq2s_grid)), "iq2s grid fetch") ||
        !cuda_ok(cudaMemcpyFromSymbol(h_iq1s_grid, cuda_iq1s_grid,
                                      sizeof(h_iq1s_grid)), "iq1s grid fetch")) {
        return 0;
    }
    return q8_K_quantize_selftest() &&
           moe_selftest_one(DS_QUANT_Q2_K, "q2_K") &&
           moe_selftest_one(DS_QUANT_IQ2_XXS, "iq2_xxs") &&
           moe_selftest_one(DS_QUANT_Q4_K, "q4_K") &&
           moe_selftest_one(DS_QUANT_Q5_K, "q5_K") &&
           moe_selftest_one(DS_QUANT_Q6_K, "q6_K") &&
           moe_selftest_one(DS_QUANT_Q3_K, "q3_K") &&
           moe_selftest_one(DS_QUANT_IQ2_XS, "iq2_xs") &&
           moe_selftest_one(DS_QUANT_IQ3_XXS, "iq3_xxs") &&
           moe_selftest_one(DS_QUANT_Q4_0, "q4_0") &&
           moe_selftest_one(DS_QUANT_Q5_1, "q5_1") &&
           moe_selftest_one(DS_QUANT_Q8_0, "q8_0") &&
           moe_selftest_one(DS_QUANT_IQ4_XS, "iq4_xs") &&
           moe_selftest_one(DS_QUANT_MXFP4, "mxfp4") &&
           moe_selftest_one(DS_QUANT_NVFP4, "nvfp4") &&
           moe_selftest_one(DS_QUANT_IQ4_NL, "iq4_nl") &&
           moe_selftest_one(DS_QUANT_IQ3_S, "iq3_s") &&
           moe_selftest_one(DS_QUANT_IQ2_S, "iq2_s") &&
           moe_selftest_one(DS_QUANT_IQ1_S, "iq1_s") &&
           /* gemma4 shape: 704-wide experts, ceil-superblock tail */
           moe_selftest_one2(DS_QUANT_Q5_1, "q5_1-704", 704) &&
           moe_selftest_one2(DS_QUANT_Q8_0, "q8_0-704", 704) &&
           moe_selftest_one2(DS_QUANT_IQ4_XS, "iq4_xs-704", 704) &&
           moe_selftest_one2(DS_QUANT_MXFP4, "mxfp4-704", 704) &&
           moe_selftest_one2(DS_QUANT_NVFP4, "nvfp4-704", 704) &&
           moe_selftest_one2(DS_QUANT_IQ4_NL, "iq4_nl-704", 704) &&
           moe_selftest_one2(DS_QUANT_IQ3_S, "iq3_s-704", 704) &&
           moe_selftest_one2(DS_QUANT_IQ2_S, "iq2_s-704", 704) &&
           moe_selftest_one2(DS_QUANT_IQ1_S, "iq1_s-704", 704);
}

/* ---- forward-graph glue: rms-norm, f32 matmul, swiglu, add, embed ------
 * Verbatim ports of ds4's elementwise/reduction kernels; together with the
 * kernels above these cover every op in the Hy3 decode graph. */

__global__ static void rms_norm_weight_kernel(
        float *out, const float *x, const float *w,
        uint32_t n, uint32_t rows, float eps) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float *xr = x + (uint64_t)row * n;
    float *orow = out + (uint64_t)row * n;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        sum += v * v;
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    float scale = rsqrtf(partial[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = xr[i] * scale * w[i];
    }
}

/* Stage-1 in-graph token attribution: one device timestamp (ns, %globaltimer)
 * written by a 1-thread kernel. The launch is a stream-ordered node, so it
 * measures the stream position it is issued at; under CUDA graph capture it
 * becomes a graph node and re-stamps on every replay. Measurement only: the
 * model never reads the pool. */
__global__ void ig_prof_stamp_kernel(unsigned long long *buf, unsigned int idx) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[idx] = t;
}

extern "C" int ig_prof_stamp(void *buf_dev, unsigned int idx) {
    ig_prof_stamp_kernel<<<1, 1>>>((unsigned long long *)buf_dev, idx);
    return cuda_ok(cudaGetLastError(), "prof stamp launch");
}

/* Stage-1 EP-wait diagnosis: the same stamp on an explicit stream, so a stamp
 * can bracket a kernel that runs on the DeepEP side stream (the dispatch and
 * combine launches) instead of the per-thread default stream. Measurement only;
 * the default path never issues it. */
extern "C" int ig_prof_stamp_on(void *buf_dev, unsigned int idx, void *stream) {
    ig_prof_stamp_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
            (unsigned long long *)buf_dev, idx);
    return cuda_ok(cudaGetLastError(), "prof stamp on launch");
}

/* A10 v0.10: non-clearing CUDA error peek (cudaPeekAtLastError) for the stream
 * capture diagnostic. A capture invalidated by an unsupported operation makes
 * every later launch fail with "operation failed due to a previous error during
 * capture", which names only the victim; this lets the engine name the first
 * layer/point whose operation poisoned the capture. Measurement only. */
extern "C" int ig_cuda_peek_error(void) {
    return (int)cudaPeekAtLastError();
}

/* Clearing counterpart: drop any error pending before a capture starts. */
extern "C" void ig_cuda_clear_error(void) {
    (void)cudaGetLastError();
}

/* A10 v0.12: stream capture status (0 none, 1 active, 2 invalidated; negative =
 * the API error code). cudaPeekAtLastError cannot see an invalidated capture --
 * invalidation is capture state, not a sticky thread error -- which is why the
 * v0.10 peek probe stayed silent while the very next launch reported the victim
 * ("operation failed due to a previous error during capture"). */
extern "C" int ig_capture_status(void *stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamGetCaptureInfo((cudaStream_t)stream, &st, nullptr);
    if (err != cudaSuccess) return -(int)err;
    return (int)st;
}

extern "C" int ig_capture_id(void *stream, unsigned long long *id) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const auto error = cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream), &status, id);
    if (error != cudaSuccess) return -static_cast<int>(error);
    return static_cast<int>(status);
}

extern "C" int ig_rms_norm(
        void *out_dev, const void *x_dev, const void *w_dev,
        uint32_t n, uint32_t rows, float eps) {
    if (n == 0 || rows == 0) return 0;
    rms_norm_weight_kernel<<<rows, 256>>>(
            (float *)out_dev, (const float *)x_dev, (const float *)w_dev,
            n, rows, eps);
    return cuda_ok(cudaGetLastError(), "rms norm launch");
}

/* v2 batch hc: rms_norm over rows read from SLOT-ADDRESSED pool rows.
 * out[row] = norm(pool[slots[row]*n .. +n]) -- token-major output, so the
 * control matmul/sinkhorn that follow keep their contiguous batch layout.
 * One launch covers the whole sub-batch; no gather/scatter staging copy. */
__global__ static void rms_norm_slot_kernel(
        float *out, const float *x, const float *w, const uint32_t *slots,
        uint32_t n, float eps) {
    uint32_t row = blockIdx.x;
    const uint32_t slot = slots[row];
    const float *xr = x + (uint64_t)slot * n;
    float *orow = out + (uint64_t)row * n;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i];
        sum += v * v;
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    float scale = rsqrtf(partial[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = xr[i] * scale * w[i];
    }
}

extern "C" int ig_dsv4_rms_norm_slot(
        void *out_dev, const void *x_dev, const void *w_dev,
        const void *slots_dev, uint32_t n, uint32_t rows, float eps) {
    if (n == 0 || rows == 0) return 0;
    rms_norm_slot_kernel<<<rows, 256>>>(
            (float *)out_dev, (const float *)x_dev, (const float *)w_dev,
            (const uint32_t *)slots_dev, n, eps);
    return cuda_ok(cudaGetLastError(), "rms norm slot launch");
}

/* S13b-1: tiled f32 GEMM. Block = 256 threads (8 warps): each block
 * computes DSV4_MATF_ROWS output rows × 1 tok, and each row's dot product
 * over in_dim is split across DSV4_MATF_GRP warps (block-level split-K),
 * so a wide-in/narrow-out GEMM (hc_attn/hc_ffn/router: in 16384/4096 ×
 * out 24/256) gets ~(out/2 × t × 4) blocks instead of out×t single-output
 * blocks. Main loop uses float4 loads (in_dim % 16 == 0 covers every
 * production shape). fp accumulation order is deterministic (fixed
 * warp/segment order + shuffle tree + fixed g order) but differs from the
 * old serial loop; the selftest's 1e-4×max(|ref|,1) tolerance covers the
 * reordering. All threads reach every __syncthreads (no per-warp return). */
#define DSV4_MATF_GRP 4u  /* warps per output row */
#define DSV4_MATF_ROWS 2u /* output rows per block */

__global__ static void matmul_f32_kernel(
        float *out, const float *w, const float *x,
        uint64_t in_dim, uint64_t out_dim, uint64_t n_tok) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t tok = blockIdx.y;
    const uint64_t row_l = (uint64_t)blockIdx.x * DSV4_MATF_ROWS;
    const uint64_t row = row_l + (warp >> 2u);
    const uint32_t g = warp & (DSV4_MATF_GRP - 1u);
    const bool active = (row < out_dim) && (tok < n_tok);
    const uint64_t seg = (in_dim + DSV4_MATF_GRP - 1u) / DSV4_MATF_GRP;
    float sum = 0.0f;
    if (active) {
        const float *wr = w + row * in_dim;
        const float *xr = x + tok * in_dim;
        const uint64_t g0 = (uint64_t)g * seg;
        uint64_t g1 = g0 + seg;
        if (g1 > in_dim) g1 = in_dim;
        if ((in_dim & 15u) == 0u) { /* float4 main body, seg % 4 == 0 */
            uint64_t i = g0;
            for (; i + 128u <= g1; i += 128u) {
                const float4 a = *reinterpret_cast<const float4 *>(wr + i + 4u * lane);
                const float4 b = *reinterpret_cast<const float4 *>(xr + i + 4u * lane);
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            for (uint64_t j = i + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        } else {
            for (uint64_t j = g0 + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        }
    }
    /* warp-wide reduction, then fixed-order combine of the GRP segments */
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float s_part[DSV4_MATF_ROWS * DSV4_MATF_GRP];
    if (active && lane == 0u) s_part[(warp >> 2u) * DSV4_MATF_GRP + g] = sum;
    __syncthreads();
    if (active && threadIdx.x < DSV4_MATF_ROWS && row_l + threadIdx.x < out_dim) {
        const uint64_t rr = row_l + threadIdx.x;
        float acc = 0.0f;
        for (uint32_t gg = 0u; gg < DSV4_MATF_GRP; gg++)
            acc += s_part[threadIdx.x * DSV4_MATF_GRP + gg];
        out[tok * out_dim + rr] = acc;
    }
}

extern "C" int ig_matmul_f32(
        void *out_dev, const void *w_dev, const void *x_dev,
        uint32_t in_dim, uint32_t out_dim, uint32_t n_tok) {
    if (in_dim == 0 || out_dim == 0 || n_tok == 0) return 0;
    dim3 grid((out_dim + DSV4_MATF_ROWS - 1u) / DSV4_MATF_ROWS, n_tok, 1);
    matmul_f32_kernel<<<grid, 256>>>(
            (float *)out_dev, (const float *)w_dev, (const float *)x_dev,
            in_dim, out_dim, n_tok);
    return cuda_ok(cudaGetLastError(), "matmul f32 launch");
}

/* ---- Stage-2 P4e2 (IG_DENSE_WQ): fp8 e4m3 dense weight GEMV (M = 1) --------
 *
 * The f32 projections the arm quantizes are tiny-output shapes (24, 256, 64
 * and 4 rows over K = 16384/4096), so the f32 kernel is bound by bytes
 * streamed and by block count, not by FLOPs: one launch moves at most
 * 256*4096 = 1.05 M MAC, i.e. <= 256 m16n8k32 tensor-core instructions, and
 * the 24-row hc shape runs 12 blocks of the 148-SM part. That is why this
 * kernel is a bandwidth/latency GEMV rather than an mma lane: the win is 4x
 * fewer weight bytes plus one block per output row, and M = 1 would waste
 * 15/16 of an m16 tile (D1 measured a hand-rolled mma.sync at 0.61x warp8
 * for exactly this shape class).
 *
 * Weight layout (produced by quant_convert.rs `quantize_w_f32_per32`, the
 * only encoder -- this kernel never encodes):
 *   w  : out_dim * in_dim e4m3 codes, row-major, no padding
 *   ws : out_dim * (in_dim/32) bf16 scales, row-major: one scale per
 *        (output row, 32-K block). No scale is shared across rows, unlike
 *        vLLM's 128x128 block form, which keeps the router gate's per-row
 *        resolution at its finest.
 *
 * Numerics: each 16-code group sits inside exactly one 32-code scale block
 * (the group offset is a multiple of 16 and every block is 32-aligned), so
 * the group's dot product is multiplied by that one scale after the fact.
 * Accumulation is f32 with a fixed order -- thread-local ascending K, warp
 * shuffle tree, then the 8 warp partials summed in warp order -- so a replay
 * reproduces the same bits. Decoding reuses `e4m3_kv_codec.h`
 * (cvt.rn.f16x2.e4m3x2, bit-identical to the portable reference), so the
 * kernel agrees with quant_convert.rs `dequant_w_fp8_per32` element for
 * element. Activation stays f32: quantizing it too would add one launch per
 * projection and more drift for no bandwidth win at these sizes.
 */
#define DSV4_WQ_THREADS 256u
#define DSV4_WQ_VEC 16u /* e4m3 codes per thread per iteration */
#define DSV4_WQ_STEP (DSV4_WQ_THREADS * DSV4_WQ_VEC) /* K per iteration */

__global__ static void dense_wq_gemv_kernel(
        float *out, const unsigned char *w, const unsigned short *ws,
        const float *x, uint64_t in_dim) {
    const uint64_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const unsigned char *wr = w + row * in_dim;
    const unsigned short *sr = ws + row * (in_dim >> 5u);
    float sum = 0.0f;
    for (uint64_t base = 0; base < in_dim; base += DSV4_WQ_STEP) {
        const uint64_t off = base + (uint64_t)tid * DSV4_WQ_VEC;
        float acc = 0.0f;
        if (off < in_dim) {
            /* one 16 B load per group; 16 codes share a 32-code scale */
            const uint4 cw = *reinterpret_cast<const uint4 *>(wr + off);
            const uint32_t codes[4] = {cw.x, cw.y, cw.z, cw.w};
            const uint32_t sbits = (uint32_t)sr[(base >> 5u) + (tid >> 1u)] << 16;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float v[4];
                ig_e4m3_dec4(codes[g], v);
                const float4 xv = *reinterpret_cast<const float4 *>(x + off + 4u * g);
                acc += v[0] * xv.x + v[1] * xv.y + v[2] * xv.z + v[3] * xv.w;
            }
            acc *= __uint_as_float(sbits); /* bf16 scale -> f32 is exact */
        }
        sum += acc;
    }
    #pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1u)
        sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float s_part[DSV4_WQ_THREADS / 32u];
    if ((tid & 31u) == 0u) s_part[tid >> 5u] = sum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        #pragma unroll
        for (uint32_t wi = 0u; wi < DSV4_WQ_THREADS / 32u; wi++) total += s_part[wi];
        out[row] = total;
    }
}

extern "C" int ig_dense_wq_gemv(
        void *out_dev, const void *w_dev, const void *ws_dev, const void *x_dev,
        uint32_t in_dim, uint32_t out_dim) {
    if (in_dim == 0 || out_dim == 0) return 0;
    /* The 16-code grouping only covers a row exactly when the row is a
     * multiple of one scale block; refuse anything else instead of reading
     * past the row (production shapes are 4096 and 16384). */
    if ((in_dim & 31u) != 0u) {
        fprintf(stderr, "ig-kernels: dense wq gemv: in_dim=%u is not a multiple of 32\n",
                in_dim);
        return 0;
    }
    dense_wq_gemv_kernel<<<dim3(out_dim, 1, 1), DSV4_WQ_THREADS>>>(
            (float *)out_dev, (const unsigned char *)w_dev,
            (const unsigned short *)ws_dev, (const float *)x_dev, in_dim);
    return cuda_ok(cudaGetLastError(), "dense wq gemv launch");
}

__global__ static void swiglu_kernel(
        float *out, const float *gate, const float *up,
        uint32_t n, float clamp, float weight, uint32_t act_op) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp > 1.0e-6f) {
        g = fminf(g, clamp);
        u = fminf(fmaxf(u, -clamp), clamp);
    }
    out[i] = ig_glu(g, u, act_op) * weight;
}

extern "C" int ig_swiglu(
        void *out_dev, const void *gate_dev, const void *up_dev,
        uint32_t n, float clamp, float weight, uint32_t act_op) {
    if (n == 0) return 0;
    swiglu_kernel<<<(n + 255u) / 256u, 256>>>(
            (float *)out_dev, (const float *)gate_dev, (const float *)up_dev,
            n, clamp, weight, act_op);
    return cuda_ok(cudaGetLastError(), "swiglu launch");
}

/* Alignment-B: grouped masked sibling of ig_swiglu for the DeepGEMM
 * contiguous FFN layout [m_total, dim]. Group g's valid rows are the compact
 * CSR rows bounds[g] .. bounds[g+1], which live at abounds[g] in the
 * contiguous layout (the same bases the quantisers, the GEMMs and the
 * scatter use); the padding rows are A = 0 by construction and never
 * scattered, so the elementwise pass is kept proportional to the valid rows
 * instead of the padded layout total. */
__global__ static void swiglu_masked_kernel(
        float *out, const float *gate, const float *up, const int *bounds,
        const int *abounds, uint32_t dim, float clamp, float weight, uint32_t act_op) {
    const uint32_t g = blockIdx.y;
    const uint32_t i = blockIdx.x;
    if ((int)i >= bounds[g + 1] - bounds[g]) return;
    const size_t base = ((size_t)abounds[g] + i) * dim;
    for (uint32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float gg = gate[base + j];
        float uu = up[base + j];
        if (clamp > 1.0e-6f) {
            gg = fminf(gg, clamp);
            uu = fminf(fmaxf(uu, -clamp), clamp);
        }
        out[base + j] = ig_glu(gg, uu, act_op) * weight;
    }
}

/* bounds[g] is the compact CSR row base of group g, bounds[g+1] its end and
 * abounds[g] the group's row base in the contiguous layout; max_count is a
 * host upper bound on any group count (the grid's row extent). */
extern "C" int ig_swiglu_masked(
        void *out_dev, const void *gate_dev, const void *up_dev,
        const void *bounds_dev, const void *abounds_dev, uint32_t dim,
        uint32_t num_groups, uint32_t max_count, float clamp, float weight,
        uint32_t act_op, void *stream) {
    if (out_dev == nullptr || gate_dev == nullptr || up_dev == nullptr ||
        bounds_dev == nullptr || abounds_dev == nullptr)
        return 0;
    if (dim == 0 || num_groups == 0 || max_count == 0) return 0;
    /* stream == nullptr keeps the per-thread default stream, so every
     * existing caller is unchanged; the EP overlap lane passes its side
     * stream so the slot chain stays ordered on that stream. */
    cudaStream_t s = stream ? (cudaStream_t)stream : cudaStreamPerThread;
    dim3 grid(max_count, num_groups);
    swiglu_masked_kernel<<<grid, 256, 0, s>>>(
            (float *)out_dev, (const float *)gate_dev, (const float *)up_dev,
            (const int *)bounds_dev, (const int *)abounds_dev, dim, clamp,
            weight, act_op);
    return cuda_ok(cudaGetLastError(), "swiglu masked launch");
}

/* K3 3c: per-row weighted swiglu for the MMQ MoE pair path. `weight[row]` is
 * the router weight per (token, slot), matching moe_pair_swiglu_kernel's
 * `ig_glu(acc_gate, acc_up, act_op) * weights[slot_off]` exactly (no extra
 * scalar clamp - act_op 3 does its own DS4 clamping). */
__global__ static void swiglu_rows_kernel(
        float *out, const float *gate, const float *up, const float *weight,
        uint32_t dim, float clamp, uint32_t act_op) {
    const uint32_t row = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const uint64_t off = (uint64_t) row * dim + i;
    float g = gate[off];
    float u = up[off];
    if (clamp > 1.0e-6f) {
        g = fminf(g, clamp);
        u = fminf(fmaxf(u, -clamp), clamp);
    }
    out[off] = ig_glu(g, u, act_op) * weight[row];
}

extern "C" int ig_swiglu_rows(
        void *out_dev, const void *gate_dev, const void *up_dev, const void *weight_dev,
        uint32_t dim, uint32_t n_rows, float clamp, uint32_t act_op) {
    if (dim == 0 || n_rows == 0) return 0;
    const dim3 grid((dim + 255u) / 256u, n_rows, 1);
    swiglu_rows_kernel<<<grid, 256>>>(
            (float *)out_dev, (const float *)gate_dev, (const float *)up_dev,
            (const float *)weight_dev, dim, clamp, act_op);
    return cuda_ok(cudaGetLastError(), "swiglu rows launch");
}

/* ---- Inkling shortconv: y = x + causal depthwise conv1d over the last K
 * inputs. x: [n_tok][w] token-major; kern: [w][K] (file blk.*.shortconv_*
 * ne = [K, w], taps contiguous per channel, tap K-1 = current token);
 * state: [w][K-1] rolling window of the K-1 inputs BEFORE this chunk
 * (channel-major). out must not alias x. Chunked prefill carries state
 * across calls; the engine zeroes it at pos 0. */
__global__ static void sconv_kernel(
        float *out, const float *x, const float *kern, const float *state,
        uint32_t n_tok, uint32_t w, uint32_t K) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (uint64_t)n_tok * w) return;
    const uint32_t c = (uint32_t)(i % w);
    const uint32_t t = (uint32_t)(i / w);
    const uint32_t d = K - 1u;
    const float *kc = kern + (uint64_t)c * K;
    float acc = 0.0f;
    for (uint32_t j = 0; j < K; j++) {
        const int32_t src = (int32_t)(t + j) - (int32_t)d;
        const float v = src >= 0
                ? x[(uint64_t)src * w + c]
                : state[(uint64_t)c * d + (uint32_t)(src + (int32_t)d)];
        acc += kc[j] * v;
    }
    out[i] = x[i] + acc;
}

/* Roll the state window forward by n_tok columns: new state = last K-1
 * inputs of (old state ++ x). One thread per channel owns all K-1 columns
 * in registers, so the in-place shift has no cross-thread hazard. */
__global__ static void sconv_state_kernel(
        float *state, const float *x, uint32_t n_tok, uint32_t w, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= w) return;
    const uint32_t d = K - 1u;
    float nv[7]; /* K <= 8 */
    for (uint32_t j = 0; j < d; j++) {
        const int32_t src = (int32_t)(n_tok + j) - (int32_t)d;
        nv[j] = src >= 0
                ? x[(uint64_t)src * w + c]
                : state[(uint64_t)c * d + (uint32_t)(src + (int32_t)d)];
    }
    for (uint32_t j = 0; j < d; j++) state[(uint64_t)c * d + j] = nv[j];
}

extern "C" int ig_sconv(
        void *out_dev, const void *x_dev, const void *kern_dev,
        void *state_dev, uint32_t n_tok, uint32_t w, uint32_t K) {
    if (n_tok == 0 || w == 0 || K < 2u || K > 8u || out_dev == x_dev) return 0;
    const uint64_t total = (uint64_t)n_tok * w;
    sconv_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)out_dev, (const float *)x_dev, (const float *)kern_dev,
            (const float *)state_dev, n_tok, w, K);
    if (!cuda_ok(cudaGetLastError(), "sconv launch")) return 0;
    sconv_state_kernel<<<(w + 255u) / 256u, 256>>>(
            (float *)state_dev, (const float *)x_dev, n_tok, w, K);
    return cuda_ok(cudaGetLastError(), "sconv state launch");
}

/* Selftest: CPU reference + chunked-vs-single equivalence (state carry). */
extern "C" int ig_sconv_selftest(void) {
    const uint32_t n_tok = 11, w = 96, K = 4, d = K - 1;
    float *x = (float *)malloc((uint64_t)n_tok * w * 4);
    float *kern = (float *)malloc((uint64_t)w * K * 4);
    float *ref = (float *)malloc((uint64_t)n_tok * w * 4);
    float *got = (float *)malloc((uint64_t)n_tok * w * 4);
    float *st_ref = (float *)calloc((uint64_t)w * d, 4);
    for (uint64_t i = 0; i < (uint64_t)n_tok * w; i++) x[i] = gqa_test_randf();
    for (uint64_t i = 0; i < (uint64_t)w * K; i++) kern[i] = gqa_test_randf() * 0.5f;
    /* reference: zero history before t=0 */
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t c = 0; c < w; c++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < K; j++) {
                const int32_t src = (int32_t)(t + j) - (int32_t)d;
                acc += kern[(uint64_t)c * K + j] *
                       (src >= 0 ? x[(uint64_t)src * w + c] : 0.0f);
            }
            ref[(uint64_t)t * w + c] = x[(uint64_t)t * w + c] + acc;
        }
    }
    for (uint32_t c = 0; c < w; c++)
        for (uint32_t j = 0; j < d; j++)
            st_ref[(uint64_t)c * d + j] = x[(uint64_t)(n_tok - d + j) * w + c];

    void *x_d = NULL, *k_d = NULL, *o_d = NULL, *s_d = NULL;
    float *st_got = (float *)malloc((uint64_t)w * d * 4);
    int ok = cuda_ok(cudaMalloc(&x_d, (uint64_t)n_tok * w * 4), "x") &&
             cuda_ok(cudaMalloc(&k_d, (uint64_t)w * K * 4), "k") &&
             cuda_ok(cudaMalloc(&o_d, (uint64_t)n_tok * w * 4), "o") &&
             cuda_ok(cudaMalloc(&s_d, (uint64_t)w * d * 4), "s") &&
             cuda_ok(cudaMemcpy(x_d, x, (uint64_t)n_tok * w * 4, cudaMemcpyHostToDevice), "x h2d") &&
             cuda_ok(cudaMemcpy(k_d, kern, (uint64_t)w * K * 4, cudaMemcpyHostToDevice), "k h2d") &&
             cuda_ok(cudaMemset(s_d, 0, (uint64_t)w * d * 4), "s zero") &&
             /* chunked: 4 + 1 + 6 tokens, state carries */
             ig_sconv(o_d, x_d, k_d, s_d, 4, w, K) &&
             ig_sconv((char *)o_d + (uint64_t)4 * w * 4,
                          (const char *)x_d + (uint64_t)4 * w * 4, k_d, s_d, 1, w, K) &&
             ig_sconv((char *)o_d + (uint64_t)5 * w * 4,
                          (const char *)x_d + (uint64_t)5 * w * 4, k_d, s_d, 6, w, K) &&
             cuda_ok(cudaDeviceSynchronize(), "sync") &&
             cuda_ok(cudaMemcpy(got, o_d, (uint64_t)n_tok * w * 4, cudaMemcpyDeviceToHost), "o d2h") &&
             cuda_ok(cudaMemcpy(st_got, s_d, (uint64_t)w * d * 4, cudaMemcpyDeviceToHost), "s d2h");
    float maxd = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * w; i++)
            maxd = fmaxf(maxd, fabsf(got[i] - ref[i]));
        for (uint64_t i = 0; i < (uint64_t)w * d; i++)
            maxd = fmaxf(maxd, fabsf(st_got[i] - st_ref[i]));
        ok = maxd <= 1e-6f;
    }
    fprintf(stderr, "sconv-selftest: %s (max diff %.2e)\n",
            ok ? "PASS" : "FAIL", (double)maxd);
    if (x_d) cudaFree(x_d);
    if (k_d) cudaFree(k_d);
    if (o_d) cudaFree(o_d);
    if (s_d) cudaFree(s_d);
    free(x); free(kern); free(ref); free(got); free(st_ref); free(st_got);
    return ok;
}

/* Poison the padded tail of each logits row (inkling pads the vocab:
 * rows past unpadded_vocab_size hold garbage weights). */
__global__ static void fill_row_tail_kernel(
        float *x, uint32_t rows, uint32_t row_w, uint32_t keep, float v) {
    const uint32_t tail = row_w - keep;
    const uint64_t total = (uint64_t)rows * tail;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t r = (uint32_t)(i / tail);
    const uint32_t c = keep + (uint32_t)(i % tail);
    x[(uint64_t)r * row_w + c] = v;
}

extern "C" int ig_fill_row_tail(
        void *x_dev, uint32_t rows, uint32_t row_w, uint32_t keep, float v) {
    if (rows == 0 || keep >= row_w) return 1; /* nothing to poison */
    const uint64_t total = (uint64_t)rows * (row_w - keep);
    fill_row_tail_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)x_dev, rows, row_w, keep, v);
    return cuda_ok(cudaGetLastError(), "fill row tail launch");
}

__global__ static void scale_kernel(float *x, uint32_t n, float c) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= c;
}

extern "C" int ig_scale(void *x_dev, uint32_t n, float c) {
    if (n == 0) return 0;
    scale_kernel<<<(n + 255u) / 256u, 256>>>((float *)x_dev, n, c);
    return cuda_ok(cudaGetLastError(), "scale launch");
}

/* logit softcap (gemma): x = cap * tanh(x / cap) */
__global__ static void softcap_kernel(float *x, uint32_t n, float cap) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

extern "C" int ig_softcap(void *x_dev, uint32_t n, float cap) {
    if (n == 0) return 0;
    softcap_kernel<<<(n + 255u) / 256u, 256>>>((float *)x_dev, n, cap);
    return cuda_ok(cudaGetLastError(), "softcap launch");
}

/* fold a per-expert scale into selected route weights (gemma4
 * down_exps.scale): w[i] *= scale[sel[i]] */
__global__ static void router_scale_selected_kernel(
        float *w, const int32_t *sel, const float *scale, uint32_t n,
        uint32_t n_expert) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t e = sel[i];
    if (e >= 0 && (uint32_t)e < n_expert) w[i] *= scale[e];
}

extern "C" int ig_router_scale_selected(
        void *w_dev, const void *sel_dev, const void *scale_dev, uint32_t n,
        uint32_t n_expert) {
    if (n == 0 || n_expert == 0) return 0;
    router_scale_selected_kernel<<<(n + 255u) / 256u, 256>>>(
            (float *)w_dev, (const int32_t *)sel_dev,
            (const float *)scale_dev, n, n_expert);
    return cuda_ok(cudaGetLastError(), "router scale launch");
}

__global__ static void add_kernel(
        float *out, const float *a, const float *b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

extern "C" int ig_add(
        void *out_dev, const void *a_dev, const void *b_dev, uint32_t n) {
    if (n == 0) return 0;
    add_kernel<<<(n + 255u) / 256u, 256>>>(
            (float *)out_dev, (const float *)a_dev, (const float *)b_dev, n);
    return cuda_ok(cudaGetLastError(), "add launch");
}

__global__ static void embed_tokens_q8_0_kernel(
        float *out,                /* [n_tok][n_embd] */
        const unsigned char *w,    /* q8_0 embedding matrix base */
        const int32_t *tokens,     /* [n_tok] */
        uint32_t n_embd,
        uint32_t n_vocab,
        uint32_t n_tok) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (e >= n_embd || t >= n_tok) return;
    int32_t tok = tokens[t];
    if (tok < 0 || (uint32_t)tok >= n_vocab) tok = 0;
    const uint64_t row_bytes = (uint64_t)(n_embd / 32u) * 34u;
    const unsigned char *row = w + (uint64_t)(uint32_t)tok * row_bytes;
    const uint32_t blk = e >> 5;
    const uint32_t idx = e & 31u;
    const unsigned char *b = row + (uint64_t)blk * 34u;
    const float d = f16_to_f32(*(const uint16_t *)b);
    out[(uint64_t)t * n_embd + e] = d * (float)((const signed char *)(b + 2))[idx];
}

extern "C" int ig_embed_q8_0(
        void *out_dev, const void *w_dev, const void *tokens_dev,
        uint32_t n_embd, uint32_t n_vocab, uint32_t n_tok) {
    if (n_embd == 0 || n_embd % 32u != 0 || n_vocab == 0 || n_tok == 0) return 0;
    dim3 grid((n_embd + 255u) / 256u, n_tok, 1);
    embed_tokens_q8_0_kernel<<<grid, 256>>>(
            (float *)out_dev, (const unsigned char *)w_dev,
            (const int32_t *)tokens_dev, n_embd, n_vocab, n_tok);
    return cuda_ok(cudaGetLastError(), "embed q8_0 launch");
}

/* DSpark markov-biased argmax: id = argmax_v logits[v] + q8dot(w2[v], state).
 * w2 is the q8_0 requant of the [vocab x rank] markov projection; state is
 * the f32 dequant of markov_w1[prev_token]. Fused so the vocab-sized bias
 * vector never materializes. Two-stage reduce: per-block winners into
 * scratch, then a single-block final argmax. */
__global__ void dspark_markov_argmax_part_kernel(
        const float *__restrict__ logits, const unsigned char *__restrict__ w2,
        const float *__restrict__ state, int vocab, int rank,
        float *__restrict__ best_val, int *__restrict__ best_id) {
    extern __shared__ float sh_state[];
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) sh_state[i] = state[i];
    __syncthreads();
    const int nb = rank / 32;
    const size_t row_bytes = (size_t)nb * 34u;
    float bv = -3.4e38f;
    int bi = 0;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < vocab;
         v += gridDim.x * blockDim.x) {
        const unsigned char *row = w2 + (size_t)v * row_bytes;
        float dot = 0.f;
        for (int b = 0; b < nb; b++) {
            const __half *scale_h = (const __half *)(row + b * 34);
            const int8_t *qs = (const int8_t *)(row + b * 34 + 2);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) acc += (float)qs[i] * sh_state[b * 32 + i];
            dot += __half2float(*scale_h) * acc;
        }
        float sc = logits[v] + dot;
        if (sc > bv) { bv = sc; bi = v; }
    }
    s_val[threadIdx.x] = bv;
    s_id[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + s];
            s_id[threadIdx.x] = s_id[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        best_val[blockIdx.x] = s_val[0];
        best_id[blockIdx.x] = s_id[0];
    }
}

__global__ void dspark_argmax_reduce_kernel(
        const float *__restrict__ vals, const int *__restrict__ ids, int n,
        int *__restrict__ out) {
    __shared__ float s_val[256];
    __shared__ int s_id[256];
    float bv = -3.4e38f;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (vals[i] > bv) { bv = vals[i]; bi = ids[i]; }
    }
    s_val[threadIdx.x] = bv;
    s_id[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + s];
            s_id[threadIdx.x] = s_id[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s_id[0];
}

extern "C" int ig_dspark_markov_argmax(
        const void *logits_dev, const void *w2_dev, const void *state_dev,
        uint32_t vocab, uint32_t rank, void *scratch_dev, void *out_dev) {
    if (vocab == 0 || rank == 0 || rank % 32u != 0) return 0;
    const int blocks = 128;
    float *bv = (float *)scratch_dev;
    int *bi = (int *)((char *)scratch_dev + blocks * sizeof(float));
    dspark_markov_argmax_part_kernel<<<blocks, 256, rank * sizeof(float)>>>(
            (const float *)logits_dev, (const unsigned char *)w2_dev,
            (const float *)state_dev, (int)vocab, (int)rank, bv, bi);
    dspark_argmax_reduce_kernel<<<1, 256>>>(bv, bi, blocks, (int *)out_dev);
    return cuda_ok(cudaGetLastError(), "dspark markov argmax launch");
}

/* combined glue selftest vs CPU references */
extern "C" int ig_glue_selftest(void) {
    const uint32_t n = 512, rows = 3, n_vocab = 64;
    const float eps = 1e-5f;
    int ok = 1;
    float maxd;

    /* rms norm */
    {
        float *x = (float *)malloc(rows * n * sizeof(float));
        float *w = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(rows * n * sizeof(float));
        float *gpu = (float *)malloc(rows * n * sizeof(float));
        for (uint32_t i = 0; i < rows * n; i++) x[i] = gqa_test_randf();
        for (uint32_t i = 0; i < n; i++) w[i] = gqa_test_randf();
        for (uint32_t r = 0; r < rows; r++) {
            double sum = 0.0;
            for (uint32_t i = 0; i < n; i++) sum += (double)x[r * n + i] * x[r * n + i];
            float scale = (float)(1.0 / sqrt(sum / n + eps));
            for (uint32_t i = 0; i < n; i++) ref[r * n + i] = x[r * n + i] * scale * w[i];
        }
        void *x_d = NULL, *w_d = NULL, *o_d = NULL;
        ok = cuda_ok(cudaMalloc(&x_d, rows * n * 4), "x") &&
             cuda_ok(cudaMalloc(&w_d, n * 4), "w") &&
             cuda_ok(cudaMalloc(&o_d, rows * n * 4), "o") &&
             cuda_ok(cudaMemcpy(x_d, x, rows * n * 4, cudaMemcpyHostToDevice), "h2d") &&
             cuda_ok(cudaMemcpy(w_d, w, n * 4, cudaMemcpyHostToDevice), "h2d") &&
             ig_rms_norm(o_d, x_d, w_d, n, rows, eps) &&
             cuda_ok(cudaMemcpy(gpu, o_d, rows * n * 4, cudaMemcpyDeviceToHost), "d2h");
        maxd = 0.0f;
        if (ok) {
            for (uint32_t i = 0; i < rows * n; i++)
                maxd = fmaxf(maxd, fabsf(gpu[i] - ref[i]));
            ok = maxd <= 1e-5f;
        }
        fprintf(stderr, "glue-selftest rms_norm: %s (max diff %.2e)\n",
                ok ? "PASS" : "FAIL", (double)maxd);
        cudaFree(x_d); cudaFree(w_d); cudaFree(o_d);
        free(x); free(w); free(ref); free(gpu);
        if (!ok) return 0;
    }

    /* f32 matmul + swiglu + add, chained the way the dense FFN uses them */
    {
        const uint32_t in_dim = 512, out_dim = 128, n_tok = 2;
        float *w = (float *)malloc((uint64_t)out_dim * in_dim * 4);
        float *x = (float *)malloc((uint64_t)n_tok * in_dim * 4);
        float *ref_mm = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        float *ref_sw = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        float *ref_add = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        float *gpu = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        for (uint64_t i = 0; i < (uint64_t)out_dim * in_dim; i++) w[i] = gqa_test_randf();
        for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();
        for (uint32_t t = 0; t < n_tok; t++)
            for (uint32_t r = 0; r < out_dim; r++) {
                double acc = 0.0;
                for (uint32_t i = 0; i < in_dim; i++)
                    acc += (double)w[(uint64_t)r * in_dim + i] * x[(uint64_t)t * in_dim + i];
                ref_mm[(uint64_t)t * out_dim + r] = (float)acc;
            }
        const uint32_t nel = n_tok * out_dim;
        for (uint32_t i = 0; i < nel; i++) {
            float g = ref_mm[i], u = ref_mm[i];
            float s = g / (1.0f + expf(-g));
            ref_sw[i] = s * u * 1.25f;
            ref_add[i] = ref_sw[i] + ref_mm[i];
        }
        void *w_d = NULL, *x_d = NULL, *mm_d = NULL, *sw_d = NULL, *add_d = NULL;
        ok = cuda_ok(cudaMalloc(&w_d, (uint64_t)out_dim * in_dim * 4), "w") &&
             cuda_ok(cudaMalloc(&x_d, (uint64_t)n_tok * in_dim * 4), "x") &&
             cuda_ok(cudaMalloc(&mm_d, nel * 4), "mm") &&
             cuda_ok(cudaMalloc(&sw_d, nel * 4), "sw") &&
             cuda_ok(cudaMalloc(&add_d, nel * 4), "add") &&
             cuda_ok(cudaMemcpy(w_d, w, (uint64_t)out_dim * in_dim * 4, cudaMemcpyHostToDevice), "h2d") &&
             cuda_ok(cudaMemcpy(x_d, x, (uint64_t)n_tok * in_dim * 4, cudaMemcpyHostToDevice), "h2d") &&
             ig_matmul_f32(mm_d, w_d, x_d, in_dim, out_dim, n_tok) &&
             ig_swiglu(sw_d, mm_d, mm_d, nel, 0.0f, 1.25f, 0) &&
             ig_add(add_d, sw_d, mm_d, nel) &&
             cuda_ok(cudaMemcpy(gpu, add_d, nel * 4, cudaMemcpyDeviceToHost), "d2h");
        maxd = 0.0f;
        if (ok) {
            float maxref = 0.0f;
            for (uint32_t i = 0; i < nel; i++) {
                maxd = fmaxf(maxd, fabsf(gpu[i] - ref_add[i]));
                maxref = fmaxf(maxref, fabsf(ref_add[i]));
            }
            ok = maxd <= 1e-4f * fmaxf(maxref, 1.0f);
        }
        fprintf(stderr, "glue-selftest matmul_f32+swiglu+add: %s (max diff %.2e)\n",
                ok ? "PASS" : "FAIL", (double)maxd);
        cudaFree(w_d); cudaFree(x_d); cudaFree(mm_d); cudaFree(sw_d); cudaFree(add_d);
        free(w); free(x); free(ref_mm); free(ref_sw); free(ref_add); free(gpu);
        if (!ok) return 0;
    }

    /* S13b-1: matmul_f32 tiled kernel at the hc_attn/hc_ffn production shape
     * (wide in 16384 × narrow out 24): exercises GRP=4 split-K, 32-iteration
     * float4 loops, warp shuffle + fixed-order segment combine. */
    {
        const uint32_t in_dim = 16384, out_dim = 24, n_tok = 2;
        float *w = (float *)malloc((uint64_t)out_dim * in_dim * 4);
        float *x = (float *)malloc((uint64_t)n_tok * in_dim * 4);
        float *ref = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        float *gpu = (float *)malloc((uint64_t)n_tok * out_dim * 4);
        for (uint64_t i = 0; i < (uint64_t)out_dim * in_dim; i++) w[i] = gqa_test_randf() * 0.05f;
        for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf() * 0.1f;
        for (uint32_t t = 0; t < n_tok; t++)
            for (uint32_t r = 0; r < out_dim; r++) {
                double acc = 0.0;
                for (uint32_t i = 0; i < in_dim; i++)
                    acc += (double)w[(uint64_t)r * in_dim + i] * x[(uint64_t)t * in_dim + i];
                ref[(uint64_t)t * out_dim + r] = (float)acc;
            }
        void *w_d = NULL, *x_d = NULL, *mm_d = NULL;
        ok = cuda_ok(cudaMalloc(&w_d, (uint64_t)out_dim * in_dim * 4), "w") &&
             cuda_ok(cudaMalloc(&x_d, (uint64_t)n_tok * in_dim * 4), "x") &&
             cuda_ok(cudaMalloc(&mm_d, (uint64_t)n_tok * out_dim * 4), "mm") &&
             cuda_ok(cudaMemcpy(w_d, w, (uint64_t)out_dim * in_dim * 4, cudaMemcpyHostToDevice), "h2d") &&
             cuda_ok(cudaMemcpy(x_d, x, (uint64_t)n_tok * in_dim * 4, cudaMemcpyHostToDevice), "h2d") &&
             ig_matmul_f32(mm_d, w_d, x_d, in_dim, out_dim, n_tok) &&
             cuda_ok(cudaMemcpy(gpu, mm_d, (uint64_t)n_tok * out_dim * 4, cudaMemcpyDeviceToHost), "d2h");
        maxd = 0.0f;
        if (ok) {
            float maxref = 0.0f;
            for (uint32_t i = 0; i < n_tok * out_dim; i++) {
                maxd = fmaxf(maxd, fabsf(gpu[i] - ref[i]));
                maxref = fmaxf(maxref, fabsf(ref[i]));
            }
            ok = maxd <= 1e-4f * fmaxf(maxref, 1.0f);
        }
        fprintf(stderr, "glue-selftest matmul_f32 hc-shape 16384x24: %s (max diff %.2e)\n",
                ok ? "PASS" : "FAIL", (double)maxd);
        cudaFree(w_d); cudaFree(x_d); cudaFree(mm_d);
        free(w); free(x); free(ref); free(gpu);
        if (!ok) return 0;
    }

    /* q8_0 embedding lookup */
    {
        const uint32_t n_embd = 256, n_tok = 4;
        const uint64_t row_bytes = (uint64_t)(n_embd / 32u) * 34u;
        unsigned char *w = (unsigned char *)malloc((uint64_t)n_vocab * row_bytes);
        int32_t tokens[4] = {0, 5, 63, -1}; /* -1 clamps to 0 */
        float *ref = (float *)malloc((uint64_t)n_tok * n_embd * 4);
        float *gpu = (float *)malloc((uint64_t)n_tok * n_embd * 4);
        for (uint64_t i = 0; i < (uint64_t)n_vocab * row_bytes; i++)
            w[i] = test_randbyte();
        for (uint32_t v = 0; v < n_vocab; v++)
            for (uint32_t blk = 0; blk < n_embd / 32u; blk++) {
                uint16_t d = f32_to_f16_bits(gqa_test_randf() * 0.05f);
                memcpy(w + (uint64_t)v * row_bytes + (uint64_t)blk * 34u, &d, 2);
            }
        for (uint32_t t = 0; t < n_tok; t++) {
            int32_t tok = tokens[t];
            if (tok < 0 || (uint32_t)tok >= n_vocab) tok = 0;
            const unsigned char *row = w + (uint64_t)(uint32_t)tok * row_bytes;
            for (uint32_t e = 0; e < n_embd; e++) {
                const unsigned char *b = row + (uint64_t)(e >> 5) * 34u;
                uint16_t d16;
                memcpy(&d16, b, 2);
                ref[(uint64_t)t * n_embd + e] =
                    f16_to_f32_host(d16) * (float)((const signed char *)(b + 2))[e & 31u];
            }
        }
        void *w_d = NULL, *t_d = NULL, *o_d = NULL;
        ok = cuda_ok(cudaMalloc(&w_d, (uint64_t)n_vocab * row_bytes), "w") &&
             cuda_ok(cudaMalloc(&t_d, sizeof(tokens)), "t") &&
             cuda_ok(cudaMalloc(&o_d, (uint64_t)n_tok * n_embd * 4), "o") &&
             cuda_ok(cudaMemcpy(w_d, w, (uint64_t)n_vocab * row_bytes, cudaMemcpyHostToDevice), "h2d") &&
             cuda_ok(cudaMemcpy(t_d, tokens, sizeof(tokens), cudaMemcpyHostToDevice), "h2d") &&
             ig_embed_q8_0(o_d, w_d, t_d, n_embd, n_vocab, n_tok) &&
             cuda_ok(cudaMemcpy(gpu, o_d, (uint64_t)n_tok * n_embd * 4, cudaMemcpyDeviceToHost), "d2h");
        maxd = 0.0f;
        if (ok) {
            for (uint64_t i = 0; i < (uint64_t)n_tok * n_embd; i++)
                maxd = fmaxf(maxd, fabsf(gpu[i] - ref[i]));
            ok = maxd == 0.0f; /* pure lookup: bit-exact */
        }
        fprintf(stderr, "glue-selftest embed_q8_0: %s (max diff %.2e)\n",
                ok ? "PASS" : "FAIL", (double)maxd);
        cudaFree(w_d); cudaFree(t_d); cudaFree(o_d);
        free(w); free(ref); free(gpu);
    }
    return ok;
}

/* ---- raw-pointer wrappers over the gqa inc (its wrappers take shim
 * tensors; Rust passes device pointers) ---------------------------------- */

static ds4_gpu_tensor shim(const void *ptr) {
    ds4_gpu_tensor t;
    t.ptr = (void *)ptr;
    t.bytes = UINT64_MAX; /* the inc wrappers never consult bytes */
    return t;
}

extern "C" int ig_gqa_head_rms_norm(
        void *x, const void *w, uint32_t rows, uint32_t head_dim, float eps) {
    ds4_gpu_tensor xt = shim(x), wt = shim(w);
    return ds4_gpu_gqa_head_rms_norm_weight(&xt, w ? &wt : NULL, rows, head_dim, eps);
}

extern "C" int ig_gqa_rope(
        void *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, uint32_t pos0, float theta, const void *factors) {
    ds4_gpu_tensor xt = shim(x), ft = shim(factors);
    return ds4_gpu_gqa_rope(&xt, n_tok, n_head, head_dim, rot_dim, pos0, theta,
                            factors ? &ft : NULL);
}

extern "C" int ig_gqa_kv_append(
        void *cache, const void *kv, uint32_t n_tok, uint32_t n_kv_head,
        uint32_t head_dim, uint32_t cap, uint32_t pos0, uint32_t kvq) {
    ds4_gpu_tensor ct = shim(cache), kt = shim(kv);
    switch (kvq) {
        case 1:
            return ds4_gpu_gqa_kv_cache_append_fp8(&ct, &kt, n_tok, n_kv_head,
                                                   head_dim, cap, pos0);
        case 2:
            return ds4_gpu_gqa_kv_cache_append_fp16(&ct, &kt, n_tok, n_kv_head,
                                                    head_dim, cap, pos0);
        case 3:
            return ds4_gpu_gqa_kv_cache_append_int8(&ct, &kt, n_tok, n_kv_head,
                                                    head_dim, cap, pos0);
        case 4:
            return ds4_gpu_gqa_kv_cache_append_q8_0(&ct, &kt, n_tok, n_kv_head,
                                                    head_dim, cap, pos0);
        case 5:
            return ds4_gpu_gqa_kv_cache_append_q4_0(&ct, &kt, n_tok, n_kv_head,
                                                    head_dim, cap, pos0);
        default:
            return ds4_gpu_gqa_kv_cache_append(&ct, &kt, n_tok, n_kv_head,
                                               head_dim, cap, pos0);
    }
}

extern "C" int ig_gqa_attention(
        void *out, const void *q, const void *k_cache, const void *v_cache,
        uint32_t n_tok, uint32_t n_head, uint32_t n_kv_head,
        uint32_t head_dim, uint32_t cap, uint32_t pos0,
        float scale, uint32_t window,
        const void *rel, uint32_t rel_extent, uint32_t kvq,
        const void *sinks) {
    ds4_gpu_tensor ot = shim(out), qt = shim(q), kt = shim(k_cache),
                   vt = shim(v_cache);
    ds4_gpu_tensor rt = shim(rel);
    const ds4_gpu_tensor *rpt = rel ? &rt : NULL;
    ds4_gpu_tensor st_ = shim(sinks);
    const ds4_gpu_tensor *spt = sinks ? &st_ : NULL;
    switch (kvq) {
        case 1:
            return ds4_gpu_gqa_attention_fp8(&ot, &qt, &kt, &vt, n_tok, n_head,
                                             n_kv_head, head_dim, cap, pos0,
                                             scale, window, rpt, rel_extent, spt);
        case 2:
            return ds4_gpu_gqa_attention_fp16(&ot, &qt, &kt, &vt, n_tok, n_head,
                                              n_kv_head, head_dim, cap, pos0,
                                              scale, window, rpt, rel_extent, spt);
        case 3:
            return ds4_gpu_gqa_attention_int8(&ot, &qt, &kt, &vt, n_tok, n_head,
                                              n_kv_head, head_dim, cap, pos0,
                                              scale, window, rpt, rel_extent, spt);
        case 4:
            return ds4_gpu_gqa_attention_q8_0(&ot, &qt, &kt, &vt, n_tok, n_head,
                                              n_kv_head, head_dim, cap, pos0,
                                              scale, window, rpt, rel_extent, spt);
        case 5:
            return ds4_gpu_gqa_attention_q4_0(&ot, &qt, &kt, &vt, n_tok, n_head,
                                              n_kv_head, head_dim, cap, pos0,
                                              scale, window, rpt, rel_extent, spt);
        default:
            return ds4_gpu_gqa_attention(&ot, &qt, &kt, &vt, n_tok, n_head,
                                         n_kv_head, head_dim, cap, pos0, scale,
                                         window, rpt, rel_extent, spt);
    }
}

extern "C" int ig_gqa_rope_dev(
        void *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, const void *pos_dev, float theta) {
    ds4_gpu_tensor xt = shim(x);
    return ds4_gpu_gqa_rope_dev(&xt, n_tok, n_head, head_dim, rot_dim, pos_dev, theta);
}

extern "C" int ig_gqa_kv_append_dev(
        void *cache, const void *kv, uint32_t n_tok, uint32_t n_kv_head,
        uint32_t head_dim, uint32_t cap, const void *pos_dev) {
    ds4_gpu_tensor ct = shim(cache), kt = shim(kv);
    return ds4_gpu_gqa_kv_cache_append_dev(&ct, &kt, n_tok, n_kv_head, head_dim, cap, pos_dev);
}

extern "C" int ig_gqa_attention_dev(
        void *out, const void *q, const void *k_cache, const void *v_cache,
        uint32_t n_tok, uint32_t n_head, uint32_t n_kv_head,
        uint32_t head_dim, uint32_t cap, const void *pos_dev, float scale) {
    ds4_gpu_tensor ot = shim(out), qt = shim(q), kt = shim(k_cache), vt = shim(v_cache);
    return ds4_gpu_gqa_attention_dev(&ot, &qt, &kt, &vt, n_tok, n_head,
                                     n_kv_head, head_dim, cap, pos_dev, scale);
}

/* Row-wise argmax: one block per row, 256 threads scan the row strided
 * and reduce (value, index) in shared memory. First index wins ties,
 * matching the host scan the spec loop used. Turns per-round megabyte
 * logits readbacks into 4 bytes per row. */
template<bool RequireFinite, bool ProHead = false>
__global__ static void argmax_rows_kernel(
        void *out, const void *x, uint32_t n, uint32_t rows,
        uint32_t global_rows = 0, uint32_t row_offset = 0) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    float best = -INFINITY;
    uint32_t bi = 0;
    bool invalid = false;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) {
        float v;
        if constexpr (ProHead) {
            constexpr uint32_t shard_cols = 16160;
            const uint64_t shard = i / shard_cols;
            const uint64_t gathered_row = shard * global_rows + row_offset + row;
            const uint16_t bits = static_cast<const uint16_t *>(x)[
                gathered_row * shard_cols + i % shard_cols];
            v = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        } else {
            v = static_cast<const float *>(x)[(uint64_t)row * n + i];
        }
        if constexpr (RequireFinite) {
            invalid |= (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u;
        }
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    if constexpr (RequireFinite) {
        if (__syncthreads_or(invalid)) {
            if (threadIdx.x == 0) {
                auto *pair = static_cast<uint32_t *>(out) + (uint64_t)row * 2u;
                pair[0] = 0;
                pair[1] = UINT32_MAX;
            }
            return;
        }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (uint32_t st = 128u; st != 0; st >>= 1u) {
        if (threadIdx.x < st) {
            const float ov = sv[threadIdx.x + st];
            const uint32_t oi = si[threadIdx.x + st];
            if (ov > sv[threadIdx.x] ||
                (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        /* (value, index) pair per row: a vocab-split head compares the
         * halves' maxima host-side exactly like one full scan would */
        float *op = (float *)out + (uint64_t)row * 2u;
        op[0] = sv[0];
        memcpy(op + 1, &si[0], 4);
    }
}

extern "C" int ig_argmax_rows(
        void *out, const void *x, uint32_t n, uint32_t rows) {
    if (n == 0 || rows == 0) return 0;
    argmax_rows_kernel<false><<<rows, 256>>>((int32_t *)out, (const float *)x, n, rows);
    return cuda_ok(cudaGetLastError(), "argmax_rows launch");
}

extern "C" int ig_argmax_rows_finite(void *out, const void *x, uint32_t n, uint32_t rows) {
    if (n == 0 || rows == 0) return 0;
    argmax_rows_kernel<true><<<rows, 256, 0, cudaStreamPerThread>>>(out, (const float *)x, n, rows);
    return cuda_ok(cudaGetLastError(), "finite argmax_rows launch");
}

/* Device sampling (logit edits, grammar masks): argmax of edited logits on a caller stream. A grammar
   mask writes -inf, so this is the variant that skips non-finite values (no
   row-wide finite check); the caller rejects a non-finite maximum. */
extern "C" int ig_argmax_rows_on_stream(
        void *out, const void *x, uint32_t n, uint32_t rows, cudaStream_t stream) {
    if (n == 0 || rows == 0 || !stream) return 0;
    argmax_rows_kernel<false><<<rows, 256, 0, stream>>>(out, (const float *)x, n, rows);
    return cuda_ok(cudaGetLastError(), "argmax_rows launch on stream");
}

extern "C" int ig_pro_head_argmax_on_stream(
        void *out, const void *shards, uint32_t global_rows,
        uint32_t row_offset, uint32_t local_rows, cudaStream_t stream) {
    /* R2 E-21: the 64-row MTP verify head samples 64 of 512 global rows;
       R3 9.38: the four-lane verify head 128 of 1024. */
    if (!out || !shards || !stream || global_rows == 0 || global_rows > 1024 ||
        local_rows == 0 || local_rows > 128 || row_offset >= global_rows ||
        local_rows > global_rows - row_offset)
        return 0;
    argmax_rows_kernel<true, true><<<local_rows, 256, 0, stream>>>(
        out, shards, 129280, local_rows, global_rows, row_offset);
    return cuda_ok(cudaGetLastError(), "Pro head argmax launch");
}

// A finite head writes UINT32_MAX on error. A lookahead is provisional
// until that producer's original pair is validated; guard every device lookup.
__global__ static void pro_b32_future_tokens_kernel(
        uint32_t *out, const uint32_t *pairs, uint32_t rows) {
    uint32_t lane = threadIdx.x;
    if (lane >= rows) return;
    uint32_t token = pairs[lane * 2u + 1u];
    out[lane] = token < 129280u ? token : 0u;
}

extern "C" int ig_pro_b32_future_tokens(
        void *out, const void *pairs, uint32_t rows, cudaStream_t origin) {
    if (!out || !pairs || !origin || rows > 32u) return 0;
    if (rows == 0) return 1;
    pro_b32_future_tokens_kernel<<<1, 32, 0, origin>>>(
        static_cast<uint32_t *>(out), static_cast<const uint32_t *>(pairs), rows);
    return cuda_ok(cudaGetLastError(), "Pro B32 future tokens launch");
}

/* one-thread device write: the per-token position cells the graph-
 * captured kernels dereference (a host H2D would sync; this launches
 * async on the per-thread stream, correctly ordered before the graph) */
__global__ static void set_u32_kernel(uint32_t *dst, uint32_t v) { *dst = v; }

extern "C" int ig_set_u32(void *dst, uint32_t v) {
    set_u32_kernel<<<1, 1>>>((uint32_t *)dst, v);
    return cuda_ok(cudaGetLastError(), "set_u32 launch");
}

extern "C" int ig_gqa_selftest(void) { return ds4_gpu_gqa_selftest(); }

#include "mla_kernels.inc"

/* ---- MLA selftest: full compact-path chain vs a host reference --------- */

static float mla_host_q8_dot(const uint8_t *row, const float *x, uint32_t n) {
    float acc = 0.0f;
    for (uint32_t b = 0; b < (n + 31u) / 32u; b++) {
        uint16_t d16;
        memcpy(&d16, row + (uint64_t)b * 34u, 2);
        const float d = f16_to_f32_host(d16);
        const int8_t *qs = (const int8_t *)(row + (uint64_t)b * 34u + 2u);
        const uint32_t base = b * 32u;
        const uint32_t count = n - base < 32u ? n - base : 32u;
        for (uint32_t i = 0; i < count; i++) acc += d * (float)qs[i] * x[base + i];
    }
    return acc;
}

static void mla_host_yarn(float theta_extrap, float freq_scale, float c0,
                          float c1, int i0, float ext, float mscale,
                          float *c, float *s) {
    const float interp = freq_scale * theta_extrap;
    float theta = interp;
    if (ext != 0.0f) {
        const float y = ((float)(i0 / 2) - c0) / fmaxf(0.001f, c1 - c0);
        const float ramp = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext;
        theta = interp * (1.0f - ramp) + theta_extrap * ramp;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *c = cosf(theta) * mscale;
    *s = sinf(theta) * mscale;
}

static void mla_host_corr(uint32_t n_dims, uint32_t n_ctx_orig, float fb,
                          float bfast, float bslow, float *c0, float *c1) {
    const float denom = 2.0f * logf(fb);
    *c0 = fmaxf(0.0f, floorf((float)n_dims *
            logf((float)n_ctx_orig / (bfast * 2.0f * (float)M_PI)) / denom));
    *c1 = fminf((float)n_dims - 1.0f, ceilf((float)n_dims *
            logf((float)n_ctx_orig / (bslow * 2.0f * (float)M_PI)) / denom));
}

static void mla_fill_q8(uint8_t *w, uint64_t rows, uint32_t cols) {
    const uint64_t row_bytes = mla_q8_row_bytes(cols);
    for (uint64_t r = 0; r < rows; r++) {
        uint8_t *row = w + r * row_bytes;
        for (uint32_t b = 0; b < (cols + 31u) / 32u; b++) {
            uint16_t d = f32_to_f16_bits(fabsf(gqa_test_randf()) * 0.05f + 0.001f);
            memcpy(row + (uint64_t)b * 34u, &d, 2);
            int8_t *qs = (int8_t *)(row + (uint64_t)b * 34u + 2u);
            for (int i = 0; i < 32; i++)
                qs[i] = (int8_t)((int)test_randbyte() - 128);
        }
    }
}

/* Shapes are parameters, not constants, because the attention kernel's
 * scoring loop is warp-cooperative: lanes stride kv_lora_dim by 32 and the
 * rope pairs by 32, so how many times each loop iterates depends entirely
 * on the dims. A 64/8 toy exercises the single-iteration case only - GLM
 * runs 512/64 with thousands of selected rows and takes different paths
 * through the same code. Both are covered below. */
static int mla_selftest_one(float freq_scale, float ext_factor,
                            float beta_fast, float beta_slow,
                            uint32_t kv_lora, uint32_t qk_rope,
                            uint32_t cache_cap, uint32_t n_prefill,
                            uint32_t kvq, const char *name) {
    /* the host reference below keeps its per-head scratch on the stack;
     * these bound it. Exceeding them silently smashed the stack when the
     * dims first became parameters, so fail loudly instead. */
    const uint32_t MAX_LORA = 1024u, MAX_SEL = 256u;
    if (kv_lora > MAX_LORA || cache_cap > MAX_SEL) {
        printf("mla-selftest %s: SKIP (dims exceed host scratch)\n", name);
        return 0;
    }
    const uint32_t n_head = 4, qk_nope = 32;
    const uint32_t qk_dim = qk_nope + qk_rope, value_dim = 16;
    const uint32_t kv_raw_dim = kv_lora + qk_rope;
    const uint32_t n_ctx_orig = 64;
    const float freq_base = 10000.0f, attn_factor = 1.0f, eps = 1e-5f;
    const float scale = 1.0f / sqrtf((float)qk_dim);

    const uint64_t kb_row = mla_q8_row_bytes(qk_nope);
    const uint64_t vb_row = mla_q8_row_bytes(kv_lora);
    const uint64_t kb_bytes = (uint64_t)n_head * kv_lora * kb_row;
    const uint64_t vb_bytes = (uint64_t)n_head * value_dim * vb_row;
    const uint32_t n_tok = n_prefill + 1; /* prefill batch + one decode */

    float *q = (float *)malloc((uint64_t)n_tok * n_head * qk_dim * 4);
    float *kv_raw = (float *)malloc((uint64_t)n_tok * kv_raw_dim * 4);
    float *w_norm = (float *)malloc(kv_lora * 4);
    uint8_t *k_b = (uint8_t *)malloc(kb_bytes);
    uint8_t *v_b = (uint8_t *)malloc(vb_bytes);
    for (uint64_t i = 0; i < (uint64_t)n_tok * n_head * qk_dim; i++)
        q[i] = gqa_test_randf();
    for (uint64_t i = 0; i < (uint64_t)n_tok * kv_raw_dim; i++)
        kv_raw[i] = gqa_test_randf();
    for (uint32_t i = 0; i < kv_lora; i++) w_norm[i] = gqa_test_randf();
    mla_fill_q8(k_b, (uint64_t)n_head * kv_lora, qk_nope);
    mla_fill_q8(v_b, (uint64_t)n_head * value_dim, kv_lora);

    /* ---- host reference over all n_tok positions ---- */
    float *h_kv_lora = (float *)calloc((uint64_t)cache_cap * kv_lora, 4);
    float *h_k_rope = (float *)calloc((uint64_t)cache_cap * qk_rope, 4);
    float *h_q_roped = (float *)malloc((uint64_t)n_tok * n_head * qk_dim * 4);
    float *h_heads = (float *)malloc((uint64_t)n_tok * n_head * value_dim * 4);
    memcpy(h_q_roped, q, (uint64_t)n_tok * n_head * qk_dim * 4);
    float corr0 = 0.0f, corr1 = 0.0f;
    if (ext_factor != 0.0f)
        mla_host_corr(qk_rope, n_ctx_orig, freq_base, beta_fast, beta_slow,
                      &corr0, &corr1);
    for (uint32_t t = 0; t < n_tok; t++) {
        const float *raw = kv_raw + (uint64_t)t * kv_raw_dim;
        double sum = 0.0;
        for (uint32_t i = 0; i < kv_lora; i++) sum += (double)raw[i] * raw[i];
        const float inv = 1.0f / sqrtf((float)(sum / kv_lora) + eps);
        for (uint32_t i = 0; i < kv_lora; i++)
            h_kv_lora[(uint64_t)t * kv_lora + i] = raw[i] * inv * w_norm[i];
        for (uint32_t i = 0; i < qk_rope; i++)
            h_k_rope[(uint64_t)t * qk_rope + i] = raw[kv_lora + i];
        for (uint32_t h = 0; h < n_head; h++) {
            float *row = h_q_roped + ((uint64_t)t * n_head + h) * qk_dim + qk_nope;
            for (uint32_t i = 0; i < qk_rope; i += 2) {
                const float theta = (float)t *
                    powf(freq_base, -((float)i) / (float)qk_rope);
                float c, s;
                mla_host_yarn(theta, freq_scale, corr0, corr1, (int)i,
                              ext_factor, attn_factor, &c, &s);
                const float x0 = row[i], x1 = row[i + 1];
                row[i] = x0 * c - x1 * s;
                row[i + 1] = x0 * s + x1 * c;
            }
        }
    }
    /* the attention half of the reference runs AFTER the GPU phases: for
     * quantized caches (kvq != 0) it must read what the store kernel
     * actually wrote (dequantized), or the comparison would measure
     * quantization error instead of kernel agreement. */

    /* ---- GPU: prefill batch of n_prefill, then one decode token ---- */
    void *q_d = NULL, *kvr_d = NULL, *wn_d = NULL, *kb_d = NULL, *vb_d = NULL;
    void *kvn_d = NULL, *lora_d = NULL, *rope_d = NULL, *sel_d = NULL;
    void *low_d = NULL, *heads_d = NULL;
    float *gpu_heads = (float *)malloc((uint64_t)n_tok * n_head * value_dim * 4);
    int ok = cuda_ok(cudaMalloc(&q_d, (uint64_t)n_tok * n_head * qk_dim * 4), "q") &&
             cuda_ok(cudaMalloc(&kvr_d, (uint64_t)n_tok * kv_raw_dim * 4), "kvr") &&
             cuda_ok(cudaMalloc(&wn_d, kv_lora * 4), "wn") &&
             cuda_ok(cudaMalloc(&kb_d, kb_bytes), "kb") &&
             cuda_ok(cudaMalloc(&vb_d, vb_bytes), "vb") &&
             cuda_ok(cudaMalloc(&kvn_d, (uint64_t)n_tok * kv_lora * 4), "kvn") &&
             cuda_ok(cudaMalloc(&lora_d, (uint64_t)cache_cap * mla_lat_stride(kvq, kv_lora)), "lora") &&
             cuda_ok(cudaMalloc(&rope_d, (uint64_t)cache_cap * mla_lat_stride(kvq, qk_rope)), "rope") &&
             cuda_ok(cudaMalloc(&sel_d, (uint64_t)n_tok * cache_cap * 4), "sel") &&
             cuda_ok(cudaMalloc(&low_d, (uint64_t)n_tok * n_head * kv_lora * 4), "low") &&
             cuda_ok(cudaMalloc(&heads_d, (uint64_t)n_tok * n_head * value_dim * 4), "heads") &&
             cuda_ok(cudaMemcpy(q_d, q, (uint64_t)n_tok * n_head * qk_dim * 4, cudaMemcpyHostToDevice), "q h2d") &&
             cuda_ok(cudaMemcpy(kvr_d, kv_raw, (uint64_t)n_tok * kv_raw_dim * 4, cudaMemcpyHostToDevice), "kvr h2d") &&
             cuda_ok(cudaMemcpy(wn_d, w_norm, kv_lora * 4, cudaMemcpyHostToDevice), "wn h2d") &&
             cuda_ok(cudaMemcpy(kb_d, k_b, kb_bytes, cudaMemcpyHostToDevice), "kb h2d") &&
             cuda_ok(cudaMemcpy(vb_d, v_b, vb_bytes, cudaMemcpyHostToDevice), "vb h2d");

    const struct { uint32_t pos0, n; } phase[2] = {
        {0, n_prefill}, {n_prefill, 1},
    };
    for (int p = 0; ok && p < 2; p++) {
        const uint32_t pos0 = phase[p].pos0, n = phase[p].n;
        const uint32_t n_selected = pos0 + n;
        float *qp = (float *)q_d + (uint64_t)pos0 * n_head * qk_dim;
        float *kvp = (float *)kvr_d + (uint64_t)pos0 * kv_raw_dim;
        float *kvnp = (float *)kvn_d + (uint64_t)pos0 * kv_lora;
        float *lowp = (float *)low_d + (uint64_t)pos0 * n_head * kv_lora;
        float *headsp = (float *)heads_d + (uint64_t)pos0 * n_head * value_dim;
        ok = ig_mla_rope_tail(qp, n, n_head, qk_dim, qk_rope, pos0,
                                  n_ctx_orig, freq_base, freq_scale,
                                  ext_factor, attn_factor, beta_fast, beta_slow) &&
             ig_mla_kv_lora_rms_norm(kvnp, kvp, wn_d, n, kv_raw_dim,
                                         kv_lora, eps) &&
             ig_mla_store_compact_kv(lora_d, rope_d, kvnp, kvp, pos0, n,
                                         cache_cap, kv_raw_dim, kv_lora, qk_rope,
                                         kvq) &&
             ig_mla_fill_selected_range(sel_d, n, pos0, n_selected,
                                            cache_cap) &&
             ig_mla_qk_lowrank(lowp, qp, kb_d, n, n_head, kv_lora,
                                   qk_nope, qk_dim) &&
             ig_mla_attention(headsp, qp, lowp, lora_d, rope_d, vb_d,
                                  sel_d, n, n_selected, cache_cap, n_head,
                                  kv_lora, qk_nope, qk_rope, value_dim,
                                  n_ctx_orig, freq_base, freq_scale,
                                  ext_factor, attn_factor, beta_fast,
                                  beta_slow, 1.0f, kvq);
    }
    ok = ok && cuda_ok(cudaDeviceSynchronize(), "sync") &&
         cuda_ok(cudaMemcpy(gpu_heads, heads_d,
                            (uint64_t)n_tok * n_head * value_dim * 4,
                            cudaMemcpyDeviceToHost), "heads d2h");

    /* pull the cache back and dequantize it over the exact host rows so
     * the reference attention reads what the store kernel wrote. For
     * kvq != 0 also bound the round-trip error against the exact rows -
     * that is the store kernel's own check (without it a store that
     * wrote garbage would propagate into a reference that agrees). */
    if (ok) {
        const uint64_t ls = mla_lat_stride(kvq, kv_lora);
        const uint64_t rs = mla_lat_stride(kvq, qk_rope);
        uint8_t *raw_l = (uint8_t *)malloc((uint64_t)cache_cap * ls);
        uint8_t *raw_r = (uint8_t *)malloc((uint64_t)cache_cap * rs);
        ok = cuda_ok(cudaMemcpy(raw_l, lora_d, (uint64_t)cache_cap * ls,
                                cudaMemcpyDeviceToHost), "lora d2h") &&
             cuda_ok(cudaMemcpy(raw_r, rope_d, (uint64_t)cache_cap * rs,
                                cudaMemcpyDeviceToHost), "rope d2h");
        float rt_max = 0.0f; /* round-trip error relative to row amax */
        for (uint32_t which = 0; ok && which < 2; which++) {
            const uint32_t dim = which == 0 ? kv_lora : qk_rope;
            const uint64_t stride = which == 0 ? ls : rs;
            const uint8_t *raw = which == 0 ? raw_l : raw_r;
            float *h_rows = which == 0 ? h_kv_lora : h_k_rope;
            for (uint32_t r = 0; r < n_tok; r++) {
                const uint8_t *row = raw + (uint64_t)r * stride;
                float amax = 0.0f;
                for (uint32_t i = 0; i < dim; i++)
                    amax = fmaxf(amax, fabsf(h_rows[(uint64_t)r * dim + i]));
                for (uint32_t i = 0; i < dim; i++) {
                    float v;
                    if (kvq == 0u) {
                        v = ((const float *)row)[i];
                    } else if (kvq == 2u) {
                        v = f16_to_f32_host(((const uint16_t *)row)[i]);
                    } else {
                        float sc_row;
                        memcpy(&sc_row, row + dim, 4);
                        v = e4m3_dec_common(row[i]) * sc_row;
                    }
                    if (kvq != 0u && amax > 0.0f) {
                        rt_max = fmaxf(rt_max,
                                       fabsf(v - h_rows[(uint64_t)r * dim + i]) / amax);
                    }
                    h_rows[(uint64_t)r * dim + i] = v;
                }
            }
        }
        free(raw_l);
        free(raw_r);
        if (ok && kvq != 0u) {
            const float rt_tol = kvq == 1u ? 0.08f : 1e-3f;
            if (rt_max > rt_tol) {
                printf("mla-selftest %s: store round-trip error %.3e > %.1e\n",
                       name, (double)rt_max, (double)rt_tol);
                ok = 0;
            }
        }
    }

    /* ---- host reference attention over the (de)quantized cache ---- */
    for (uint32_t t = 0; ok && t < n_tok; t++) {
        for (uint32_t h = 0; h < n_head; h++) {
            const float *qh = h_q_roped + ((uint64_t)t * n_head + h) * qk_dim;
            float low[MAX_LORA];
            for (uint32_t j = 0; j < kv_lora; j++)
                low[j] = mla_host_q8_dot(
                        k_b + ((uint64_t)h * kv_lora + j) * kb_row, qh, qk_nope);
            float sc[MAX_SEL];
            float maxs = -INFINITY;
            for (uint32_t r = 0; r <= t; r++) {
                float dotv = 0.0f;
                for (uint32_t j = 0; j < kv_lora; j++)
                    dotv += low[j] * h_kv_lora[(uint64_t)r * kv_lora + j];
                for (uint32_t i = 0; i < qk_rope; i += 2) {
                    const float theta = (float)r *
                        powf(freq_base, -((float)i) / (float)qk_rope);
                    float c, s;
                    mla_host_yarn(theta, freq_scale, corr0, corr1, (int)i,
                                  ext_factor, attn_factor, &c, &s);
                    const float x0 = h_k_rope[(uint64_t)r * qk_rope + i];
                    const float x1 = h_k_rope[(uint64_t)r * qk_rope + i + 1];
                    dotv += qh[qk_nope + i] * (x0 * c - x1 * s) +
                            qh[qk_nope + i + 1] * (x0 * s + x1 * c);
                }
                sc[r] = dotv * scale;
                maxs = fmaxf(maxs, sc[r]);
            }
            float denom = 0.0f;
            for (uint32_t r = 0; r <= t; r++) {
                sc[r] = expf(sc[r] - maxs);
                denom += sc[r];
            }
            denom = fmaxf(denom, 1.0e-20f);
            float lora_sum[MAX_LORA];
            for (uint32_t j = 0; j < kv_lora; j++) {
                float acc = 0.0f;
                for (uint32_t r = 0; r <= t; r++)
                    acc += sc[r] * h_kv_lora[(uint64_t)r * kv_lora + j];
                lora_sum[j] = acc / denom;
            }
            float *out = h_heads + ((uint64_t)t * n_head + h) * value_dim;
            for (uint32_t d = 0; d < value_dim; d++)
                out[d] = mla_host_q8_dot(
                        v_b + ((uint64_t)h * value_dim + d) * vb_row,
                        lora_sum, kv_lora);
        }
    }

    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * n_head * value_dim; i++) {
            maxd = fmaxf(maxd, fabsf(gpu_heads[i] - h_heads[i]));
            maxref = fmaxf(maxref, fabsf(h_heads[i]));
        }
        ok = maxd <= 2e-3f * fmaxf(maxref, 1.0f);
    }
    fprintf(stderr, "mla-selftest %s: %s (max diff %.2e, max |ref| %.2e)\n",
            name, ok ? "PASS" : "FAIL", (double)maxd, (double)maxref);
    if (q_d) cudaFree(q_d);
    if (kvr_d) cudaFree(kvr_d);
    if (wn_d) cudaFree(wn_d);
    if (kb_d) cudaFree(kb_d);
    if (vb_d) cudaFree(vb_d);
    if (kvn_d) cudaFree(kvn_d);
    if (lora_d) cudaFree(lora_d);
    if (rope_d) cudaFree(rope_d);
    if (sel_d) cudaFree(sel_d);
    if (low_d) cudaFree(low_d);
    if (heads_d) cudaFree(heads_d);
    free(q); free(kv_raw); free(w_norm); free(k_b); free(v_b);
    free(h_kv_lora); free(h_k_rope); free(h_q_roped); free(h_heads);
    free(gpu_heads);
    return ok;
}

extern "C" int ig_mla_selftest(void) {
    /* plain rope (GLM-5.2's live config) and a yarn config to exercise
     * the correction path, both at toy dims; then GLM's real geometry
     * (kv_lora 512, qk_rope 64) with enough cached rows that the
     * warp-per-score loop iterates many times - the shape the toy cases
     * cannot reach and the one the engine actually runs. The fp16/fp8
     * cases run the quantized latent store + attention pair against a
     * reference that reads the same quantized rows. */
    return mla_selftest_one(1.0f, 0.0f, 0.0f, 0.0f, 64, 8, 16, 3, 0, "plain") &&
           mla_selftest_one(0.5f, 1.0f, 32.0f, 1.0f, 64, 8, 16, 3, 0, "yarn") &&
           mla_selftest_one(1.0f, 0.0f, 0.0f, 0.0f, 512, 64, 96, 24, 0, "glm-shape") &&
           mla_selftest_one(1.0f, 0.0f, 0.0f, 0.0f, 512, 64, 96, 24, 2, "glm-shape-fp16") &&
           mla_selftest_one(1.0f, 0.0f, 0.0f, 0.0f, 512, 64, 96, 24, 1, "glm-shape-fp8");
}
#include "dsa_indexer.inc"
#include "dsv4_kernels.inc"
#include "dsv4_shared_kernels.inc"

/* The selftests share the single gqa_test_rng_state stream, so a test's inputs
 * depend on how many randf() calls every earlier test made; several checks sit
 * at marginal tolerances and flake on the shifted stream. The Rust test harness
 * calls this before each wrapper so every test starts from the same seed and is
 * order-independent. */
extern "C" void ig_selftest_reseed(void) {
    gqa_test_rng_state = 0x1234567u;
}

/* ---- bf16 staging for TP hops -------------------------------------
 * Consumer GeForce cards have no P2P, so every tensor-parallel hop is
 * staged D2H -> pinned -> H2D. That traffic is the prefill critical
 * path (measured: 15.2GB per 2545-token prefill, 535ms of primary-card
 * stall). Activations do not need 24 mantissa bits to cross a bus, so
 * pack to bf16 on the sender and unpack on the receiver: same shape,
 * half the bytes. Round-to-nearest-even, not truncation - truncation
 * biases every value toward zero and that bias compounds over 64
 * layers of residual adds. */
__device__ static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t x = __float_as_uint(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 0x0040u); /* NaN */
    uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7fffu + lsb) >> 16);
}

__global__ static void pack_bf16_kernel(uint16_t *out, const float *in, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16_rne(in[i]);
}

__global__ static void unpack_bf16_kernel(float *out, const uint16_t *in, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t)in[i] << 16);
}

extern "C" int ig_pack_bf16(void *out, const void *in, uint32_t n) {
    if (!out || !in || n == 0) return 0;
    pack_bf16_kernel<<<(n + 255u) / 256u, 256>>>((uint16_t *)out, (const float *)in, n);
    return cuda_ok(cudaGetLastError(), "pack bf16");
}

extern "C" int ig_unpack_bf16(void *out, const void *in, uint32_t n) {
    if (!out || !in || n == 0) return 0;
    unpack_bf16_kernel<<<(n + 255u) / 256u, 256>>>((float *)out, (const uint16_t *)in, n);
    return cuda_ok(cudaGetLastError(), "unpack bf16");
}

/* R2 D-3d: the same conversions and F32 RMSNorm on an explicit stream, so a
 * graph capture records them; results are those of the default-stream forms.
 * These return the CUDA status (0 on success), as pro_nextn.cu does. */
extern "C" int ig_pack_bf16_on(void *out, const void *in, uint32_t n, void *stream) {
    if (!out || !in || n == 0 || !stream) return (int)cudaErrorInvalidValue;
    pack_bf16_kernel<<<(n + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(
        (uint16_t *)out, (const float *)in, n);
    return (int)cudaGetLastError();  /* 0 on success, unlike cuda_ok */
}

extern "C" int ig_unpack_bf16_on(void *out, const void *in, uint32_t n, void *stream) {
    if (!out || !in || n == 0 || !stream) return (int)cudaErrorInvalidValue;
    unpack_bf16_kernel<<<(n + 255u) / 256u, 256, 0, (cudaStream_t)stream>>>(
        (float *)out, (const uint16_t *)in, n);
    return (int)cudaGetLastError();  /* 0 on success, unlike cuda_ok */
}

extern "C" int ig_rms_norm_on(
        void *out_dev, const void *x_dev, const void *w_dev,
        uint32_t n, uint32_t rows, float eps, void *stream) {
    if (n == 0 || rows == 0 || !stream) return (int)cudaErrorInvalidValue;
    rms_norm_weight_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
            (float *)out_dev, (const float *)x_dev, (const float *)w_dev,
            n, rows, eps);
    return (int)cudaGetLastError();  /* 0 on success, unlike cuda_ok */
}


/* ---- A2.11 low-latency main-sequence device path -------------------
 * The LL dispatch produces expert-major packed_recv_x plus a per-expert
 * packed_recv_count. The first engine cut read the counts back to the host,
 * gathered every valid bf16 row into a compact f32 slab on the host, ran the
 * per-slot FFN, then read the f32 result back and re-uploaded it as the bf16
 * combine input - three full-tensor PCIe round trips per layer, which is the
 * HOST_BOUND source the A2.11 step-2 job recorded. These kernels keep the
 * prefix sum and the row moves on the device, the same "device owns the index
 * bookkeeping" contract as ig_moe_align / ig_gather_ptrs. Rows stay in
 * dispatch order, so the moved rows and their labels are exactly what the
 * host gather produced. */
__global__ static void ll_expert_bounds_kernel(
        int32_t *bounds,            /* [e_local + 1] */
        const int32_t *counts,      /* [e_local] */
        uint32_t e_local) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int32_t acc = 0;
    bounds[0] = 0;
    for (uint32_t e = 0; e < e_local; ++e) {
        int32_t c = counts[e];
        if (c < 0) c = 0;           /* the host twin clamps negatives too */
        acc += c;
        bounds[e + 1] = acc;
    }
}

/* One block per (expert, row-within-expert); threads sweep the hidden columns.
 * Row (e, j) of the expert-major packed slab lands at the compact slot
 * bounds[e] + j and is labelled with the global expert id base + e. */
__global__ static void ll_gather_rows_kernel(
        float *xin,                 /* [max_slots][hidden] */
        int32_t *sel,               /* [max_slots] */
        const uint16_t *packed_x,   /* [e_local][cap][hidden] bf16 */
        const int32_t *bounds,      /* [e_local + 1] */
        uint32_t e_local, uint32_t cap, uint32_t hidden, int32_t base, uint32_t slot_cap) {
    /* A2.11 step 4: 2*half blocks. The first half gathers the valid rows; the
     * second half fills every compact slot past the device-side valid count
     * (and below the caller's host upper bound slot_cap) with a dummy expert
     * id and a zero row, so the caller can size the FFN launch from that bound
     * and never read the count back. The tail rows are dropped again by
     * ll_scatter_rows via bounds. slot_cap <= max_slots <= xin capacity. */
    const uint32_t half = e_local * cap;
    if (blockIdx.x >= 2u * half) return;
    if (blockIdx.x >= half) {
        const uint32_t t = (uint32_t)bounds[e_local] + (blockIdx.x - half);
        if (t >= slot_cap) return;
        if (threadIdx.x == 0) sel[t] = base;
        float *dst = xin + (size_t)t * hidden;
        for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const uint32_t row = blockIdx.x;
    const uint32_t e = row / cap;
    const uint32_t j = row % cap;
    const int32_t c = bounds[e + 1] - bounds[e];
    if (j >= (uint32_t)c) return;
    const uint32_t g = (uint32_t)bounds[e] + j;
    if (g >= slot_cap) return;
    const uint16_t *src = packed_x + (size_t)row * hidden;
    float *dst = xin + (size_t)g * hidden;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = __uint_as_float((uint32_t)src[i] << 16);
    }
    if (threadIdx.x == 0) sel[g] = base + (int32_t)e;
}

/* Inverse of the gather: the compact f32 slot result goes back to the
 * expert-major bf16 combine input, RNE like ig_pack_bf16. */
__global__ static void ll_scatter_rows_kernel(
        uint16_t *row_out,          /* [e_local][cap][hidden] bf16 */
        const float *slot_out,      /* [max_slots][hidden] */
        const int32_t *bounds,      /* [e_local + 1] */
        uint32_t e_local, uint32_t cap, uint32_t hidden) {
    const uint32_t row = blockIdx.x;
    if (row >= e_local * cap) return;
    const uint32_t e = row / cap;
    const uint32_t j = row % cap;
    const int32_t c = bounds[e + 1] - bounds[e];
    if (j >= (uint32_t)c) return;
    const uint32_t g = (uint32_t)bounds[e] + j;
    const float *src = slot_out + (size_t)g * hidden;
    uint16_t *dst = row_out + (size_t)row * hidden;
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

extern "C" int ig_ll_expert_bounds(void *bounds_dev, const void *counts_dev, uint32_t e_local) {
    if (bounds_dev == NULL || counts_dev == NULL || e_local == 0u) return 0;
    if (e_local > 1024u) return 0;
    ll_expert_bounds_kernel<<<1, 1>>>((int32_t *)bounds_dev, (const int32_t *)counts_dev, e_local);
    return cuda_ok(cudaGetLastError(), "ll expert bounds launch");
}

extern "C" int ig_ll_gather_rows(
        void *xin_dev, void *sel_dev, const void *packed_x_dev, const void *bounds_dev,
        uint32_t e_local, uint32_t cap, uint32_t hidden, int32_t base, uint32_t slot_cap) {
    if (xin_dev == NULL || sel_dev == NULL || packed_x_dev == NULL || bounds_dev == NULL) return 0;
    if (e_local == 0u || cap == 0u || hidden == 0u) return 0;
    ll_gather_rows_kernel<<<(unsigned)(2u * e_local * cap), 256>>>(
            (float *)xin_dev, (int32_t *)sel_dev, (const uint16_t *)packed_x_dev,
            (const int32_t *)bounds_dev, e_local, cap, hidden, base, slot_cap);
    return cuda_ok(cudaGetLastError(), "ll gather rows launch");
}

extern "C" int ig_ll_scatter_rows(
        void *row_out_dev, const void *slot_out_dev, const void *bounds_dev,
        uint32_t e_local, uint32_t cap, uint32_t hidden) {
    if (row_out_dev == NULL || slot_out_dev == NULL || bounds_dev == NULL) return 0;
    if (e_local == 0u || cap == 0u || hidden == 0u) return 0;
    ll_scatter_rows_kernel<<<(unsigned)(e_local * cap), 256>>>(
            (uint16_t *)row_out_dev, (const float *)slot_out_dev,
            (const int32_t *)bounds_dev, e_local, cap, hidden);
    return cuda_ok(cudaGetLastError(), "ll scatter rows launch");
}

/* K2-5c mHC wiring bridges (consumed via ig-kernels lib.rs): the batch
 * engine keeps its hyper-connection streams in an f32 slot-addressed pool
 * (the hc_mix_dev_slot contract), the vendored FlashInfer mhc TUs want
 * contiguous [n_tok, row] rows (f32 for the raw control-GEMM input, bf16
 * for the residual input / post output). Boundary-conversion decision:
 * the f32 pool and every other consumer stay untouched; these three
 * gather/scatter casts live ONLY at the mhc segment boundary. grid =
 * (ceil(row/256), n_tok), coalesced on both sides. The single-sequence
 * path (hc_cur is already contiguous f32) uses ig_pack_bf16/
 * ig_unpack_bf16 above instead. */
__global__ static void mhc_gather_f32_kernel(
        float *dst, const float *pool, const uint32_t *slots, uint32_t row_elems) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= row_elems) return;
    const uint64_t t = blockIdx.y;
    dst[t * row_elems + e] = pool[(uint64_t)slots[t] * row_elems + e];
}

__global__ static void mhc_gather_pack_kernel(
        uint16_t *dst, const float *pool, const uint32_t *slots, uint32_t row_elems) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= row_elems) return;
    const uint64_t t = blockIdx.y;
    dst[t * row_elems + e] = f32_to_bf16_rne(pool[(uint64_t)slots[t] * row_elems + e]);
}

__global__ static void mhc_unpack_scatter_kernel(
        float *pool, const uint16_t *src, const uint32_t *slots, uint32_t row_elems) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= row_elems) return;
    const uint64_t t = blockIdx.y;
    pool[(uint64_t)slots[t] * row_elems + e] =
        __uint_as_float((uint32_t)src[t * row_elems + e] << 16);
}

extern "C" int ig_mhc_pool_gather(
        void *dst, const void *pool, const void *slots, int64_t row_elems, int64_t n_tok) {
    if (!dst || !pool || !slots) return 0;
    if (n_tok == 0) return 1; /* nothing to launch: ok */
    if (row_elems < 1 || row_elems > 0x7fffffffll || n_tok < 0) return 0;
    dim3 grid((uint32_t)((row_elems + 255) / 256), (uint32_t)n_tok);
    mhc_gather_f32_kernel<<<grid, 256>>>(
            (float *)dst, (const float *)pool, (const uint32_t *)slots, (uint32_t)row_elems);
    return cuda_ok(cudaGetLastError(), "mhc pool gather");
}

extern "C" int ig_mhc_gather_pack_bf16(
        void *dst, const void *pool, const void *slots, int64_t row_elems, int64_t n_tok) {
    if (!dst || !pool || !slots) return 0;
    if (n_tok == 0) return 1;
    if (row_elems < 1 || row_elems > 0x7fffffffll || n_tok < 0) return 0;
    dim3 grid((uint32_t)((row_elems + 255) / 256), (uint32_t)n_tok);
    mhc_gather_pack_kernel<<<grid, 256>>>(
            (uint16_t *)dst, (const float *)pool, (const uint32_t *)slots,
            (uint32_t)row_elems);
    return cuda_ok(cudaGetLastError(), "mhc gather pack bf16");
}

/* Distinct slots per row are the engine's contract; a repeated slot would
 * race exactly like the legacy in-place hc_mix_dev_slot write it replaces. */
extern "C" int ig_mhc_unpack_scatter_bf16(
        void *pool, const void *src, const void *slots, int64_t row_elems, int64_t n_tok) {
    if (!pool || !src || !slots) return 0;
    if (n_tok == 0) return 1;
    if (row_elems < 1 || row_elems > 0x7fffffffll || n_tok < 0) return 0;
    dim3 grid((uint32_t)((row_elems + 255) / 256), (uint32_t)n_tok);
    mhc_unpack_scatter_kernel<<<grid, 256>>>(
            (float *)pool, (const uint16_t *)src, (const uint32_t *)slots,
            (uint32_t)row_elems);
    return cuda_ok(cudaGetLastError(), "mhc unpack scatter bf16");
}

/* ===== WP4 (IG_PREFILL_HC_SEED_ROWS=1, default off): the prefill block
 * prologue's hc-pool seed in ONE launch =====================================
 *
 * The shipped path rebuilds every block row's n_hc pool slots with one
 * cudaMemcpyAsync per (row, hc slot) followed by a stream drain
 * (ig-engine real/dsv4.rs, the `copy_d2d` loop of the block prologue; the
 * entry is ig-kernels lib.rs `copy_d2d`). On the merged 1 024-row prefill
 * lane that is t * n_hc = 4 096 issues of n_embd * 4 bytes each at 10.3 us,
 * i.e. pfp_embed 42.348 ms measured on that lane. Every one of
 * those copies moves the SAME source row: the four hc streams of a token are
 * all seeded from that token's embedding row, and the four destinations are
 * the four consecutive pool rows of the token's slot -- so the loop is one
 * broadcast of each source row into n_hc consecutive pool rows.
 *
 * This entry is the mirror image of ig_mhc_pool_gather above and keeps its
 * frame on purpose (grid (ceil(row/256), n_tok), 256 threads, one row per
 * blockIdx.y, coalesced reads and writes, the same slot-table addressing and
 * u32 guards): the gather reads a slot row into a compact row, this writes a
 * compact row into a slot row. Only two things differ: the direction, and
 * that all n_hc destination rows of one token receive the same source row,
 * which is what the shipped loop copies n_hc times.
 *
 * Byte identity. For every token t and element e the destination bytes are
 * the source bytes of row t: the shipped loop copies [src + t*row, +row) into
 * [pool + (slots[t]*n_hc + h)*row, +row) for h = 0..n_hc-1, and the kernel
 * stores the same value at the same three addresses. Distinct slots per row
 * are the caller's contract (a repeated slot would race exactly like the
 * legacy in-place hc_mix_dev_slot write the gather/scatter pair documents);
 * the engine re-proves it per block before it folds. The device gate below
 * runs both arms on the same synthetic inputs and memcmps the WHOLE pool,
 * including a negative control that must make the comparison fail. */
__global__ static void mhc_pool_seed_kernel(
        float *pool, const float *src, const uint32_t *slots, uint32_t row_elems,
        uint32_t n_hc) {
    uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= row_elems) return;
    const uint64_t t = blockIdx.y;
    const float v = src[t * row_elems + e];
    float *dst = pool + (uint64_t)slots[t] * (uint64_t)n_hc * row_elems + e;
    for (uint32_t h = 0; h < n_hc; ++h) dst[(uint64_t)h * row_elems] = v;
}

extern "C" int ig_mhc_pool_seed(
        void *pool, const void *src, const void *slots, int64_t row_elems, int64_t n_hc,
        int64_t n_tok) {
    if (!pool || !src || !slots) return 0;
    if (n_tok == 0) return 1; /* nothing to launch: ok */
    if (row_elems < 1 || row_elems > 0x7fffffffll) return 0;
    if (n_hc < 1 || n_hc > 64 || n_tok < 0) return 0;
    dim3 grid((uint32_t)((row_elems + 255) / 256), (uint32_t)n_tok);
    mhc_pool_seed_kernel<<<grid, 256>>>(
            (float *)pool, (const float *)src, (const uint32_t *)slots,
            (uint32_t)row_elems, (uint32_t)n_hc);
    return cuda_ok(cudaGetLastError(), "mhc pool seed");
}

/* Device A/B gate for ig_mhc_pool_seed: arm A is the shipped per-(row, slot)
 * copy_d2d schedule (cudaMemcpyAsync on the per-thread default stream followed
 * by a stream synchronise, exactly ig-kernels lib.rs copy_d2d), arm B is the
 * one launch. Both arms write their own pool from the same source rows and the
 * same slot table, the pools start from the same sentinel, and the WHOLE pool
 * buffer is memcmp'd against the host twin -- so a write outside the seeded
 * slots fails as loudly as a wrong value inside them. The negative control
 * then corrupts one byte of arm B and requires the comparison to report it:
 * a gate that cannot fail is not a gate. */
static int mhc_pool_seed_cmp(
        const float *got, const float *want, size_t elems, size_t *n_bad, size_t *first_bad) {
    *n_bad = 0;
    *first_bad = 0;
    int identical = 1;
    for (size_t i = 0; i < elems; ++i) {
        if (memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            if (*n_bad == 0) *first_bad = i;
            *n_bad += 1;
            identical = 0;
        }
    }
    return identical;
}

extern "C" int ig_mhc_pool_seed_selftest(void) {
    /* row_elems, n_hc, n_tok, n_pool, slot mode (0 identity+offset, 1 strided,
     * 2 dense identity over the block, 3 permuted/gapped). The third case is
     * the merged prefill lane's shape (1 024 rows x 4 slots of 4 096 f32). */
    static const struct {
        uint32_t row_elems, n_hc, n_tok, n_pool, mode;
    } cases[] = {
        {64u, 1u, 3u, 8u, 0u},
        {100u, 4u, 5u, 12u, 1u},
        {4096u, 4u, 1024u, 1032u, 2u},
        {256u, 4u, 7u, 40u, 3u},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    int ok = 1;
    for (size_t c = 0; c < n_cases && ok; ++c) {
        const uint32_t row_elems = cases[c].row_elems;
        const uint32_t n_hc = cases[c].n_hc;
        const uint32_t n_tok = cases[c].n_tok;
        const uint32_t n_pool = cases[c].n_pool;
        const size_t slot_elems = (size_t)n_pool * n_hc * row_elems;
        const size_t pool_bytes = slot_elems * sizeof(float);
        const size_t src_elems = (size_t)n_tok * row_elems;
        const size_t src_bytes = src_elems * sizeof(float);

        float *hsrc = (float *)malloc(src_bytes);
        float *ha = (float *)malloc(pool_bytes);
        float *hb = (float *)malloc(pool_bytes);
        float *hw = (float *)malloc(pool_bytes);
        uint32_t *hslots = (uint32_t *)malloc((size_t)n_tok * sizeof(uint32_t));
        float *bsrc = NULL, *ba = NULL, *bb = NULL;
        uint32_t *bslots = NULL;
        if (!hsrc || !ha || !hb || !hw || !hslots) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL host alloc\n");
            ok = 0;
        }
        if (ok && (cudaMalloc((void **)&bsrc, src_bytes) != cudaSuccess
                   || cudaMalloc((void **)&ba, pool_bytes) != cudaSuccess
                   || cudaMalloc((void **)&bb, pool_bytes) != cudaSuccess
                   || cudaMalloc((void **)&bslots, (size_t)n_tok * sizeof(uint32_t))
                          != cudaSuccess)) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL device alloc\n");
            ok = 0;
        }

        uint32_t s = 0x5eed1234u + (uint32_t)c;
        for (size_t i = 0; i < src_elems && ok; ++i) {
            s = s * 1664525u + 1013904223u;
            hsrc[i] = ((float)(s >> 8) * (1.0f / 16777216.0f) * 4.0f) - 2.0f;
        }
        for (uint32_t i = 0; i < n_tok && ok; ++i) {
            switch (cases[c].mode) {
            case 0u: hslots[i] = i + 1u; break;
            case 1u: hslots[i] = (i * 2u + 1u) % n_pool; break;
            case 2u: hslots[i] = i; break;
            default: hslots[i] = (i * 7u + 3u) % n_pool; break;
            }
        }
        /* distinctness is the engine's contract; refuse a bad fixture instead
         * of letting a race decide the comparison */
        for (uint32_t i = 0; i < n_tok && ok; ++i) {
            for (uint32_t j = i + 1; j < n_tok && ok; ++j) {
                if (hslots[i] == hslots[j] || hslots[i] >= n_pool) {
                    printf("MHC_POOL_SEED_SELFTEST_FAIL fixture slots\n");
                    ok = 0;
                }
            }
        }
        /* the expected image: the shipped loop's addresses, host side */
        for (size_t i = 0; i < slot_elems && ok; ++i) {
            hw[i] = -12345.0f;
            ha[i] = -12345.0f;
            hb[i] = -12345.0f;
        }
        for (uint32_t t = 0; t < n_tok && ok; ++t) {
            for (uint32_t h = 0; h < n_hc; ++h) {
                memcpy(hw + ((size_t)hslots[t] * n_hc + h) * row_elems,
                       hsrc + (size_t)t * row_elems, (size_t)row_elems * sizeof(float));
            }
        }
        if (ok && (cudaMemcpy(bsrc, hsrc, src_bytes, cudaMemcpyHostToDevice)
                       != cudaSuccess
                   || cudaMemcpy(ba, ha, pool_bytes, cudaMemcpyHostToDevice)
                          != cudaSuccess
                   || cudaMemcpy(bb, hb, pool_bytes, cudaMemcpyHostToDevice)
                          != cudaSuccess
                   || cudaMemcpy(bslots, hslots, (size_t)n_tok * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice) != cudaSuccess)) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL h2d\n");
            ok = 0;
        }

        /* ---- arm A: the shipped schedule, statement for statement ---- */
        if (ok) {
            for (uint32_t t = 0; t < n_tok && ok; ++t) {
                for (uint32_t h = 0; h < n_hc && ok; ++h) {
                    void *dst = (float *)ba
                              + ((size_t)hslots[t] * n_hc + h) * row_elems;
                    const void *src = (const float *)bsrc + (size_t)t * row_elems;
                    if (cudaMemcpyAsync(dst, src, (size_t)row_elems * sizeof(float),
                                        cudaMemcpyDeviceToDevice,
                                        cudaStreamPerThread) != cudaSuccess
                        || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
                        printf("MHC_POOL_SEED_SELFTEST_FAIL arm A copy\n");
                        ok = 0;
                    }
                }
            }
        }
        /* ---- arm B: one launch ---- */
        if (ok && !ig_mhc_pool_seed(bb, bsrc, bslots, (int64_t)row_elems, (int64_t)n_hc,
                                    (int64_t)n_tok)) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL arm B launch\n");
            ok = 0;
        }
        if (ok && cudaDeviceSynchronize() != cudaSuccess) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL sync\n");
            ok = 0;
        }

        /* ---- read back and memcmp the whole pool against the twin ---- */
        size_t bad_a = 0, first_a = 0, bad_b = 0, first_b = 0;
        int eq_a = 0, eq_b = 0;
        if (ok && (cudaMemcpy(ha, ba, pool_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
                   || cudaMemcpy(hb, bb, pool_bytes, cudaMemcpyDeviceToHost)
                          != cudaSuccess)) {
            printf("MHC_POOL_SEED_SELFTEST_FAIL d2h\n");
            ok = 0;
        }
        if (ok) {
            eq_a = mhc_pool_seed_cmp(ha, hw, slot_elems, &bad_a, &first_a);
            eq_b = mhc_pool_seed_cmp(hb, hw, slot_elems, &bad_b, &first_b);
            if (!eq_a || !eq_b) {
                printf("MHC_POOL_SEED_SELFTEST_FAIL mismatch eq_a=%d eq_b=%d "
                       "bad_a=%zu first_a=%zu bad_b=%zu first_b=%zu\n",
                       eq_a, eq_b, bad_a, first_a, bad_b, first_b);
                ok = 0;
            }
        }

        /* ---- negative control: a one-byte corruption MUST be caught ---- */
        int neg = 0;
        if (ok) {
            float corrupted = hb[0] + 1.0f;
            size_t bad_n = 0, first = 0;
            if (cudaMemcpy(hb, &corrupted, sizeof(float), cudaMemcpyHostToDevice)
                != cudaSuccess) {
                printf("MHC_POOL_SEED_SELFTEST_FAIL negative control h2d\n");
                ok = 0;
            } else if (mhc_pool_seed_cmp(hb, hw, slot_elems, &bad_n, &first) == 0
                       && bad_n == 1 && first == 0) {
                neg = 1; /* the comparison caught exactly the injected word */
            } else {
                printf("MHC_POOL_SEED_SELFTEST_FAIL negative control not caught\n");
                ok = 0;
            }
        }

        printf("MHC_POOL_SEED_SELFTEST case=%zu row_elems=%u n_hc=%u n_tok=%u "
               "n_pool=%u mode=%u bytes=%zu eq=1 neg=%d mismatches=0\n",
               c, row_elems, n_hc, n_tok, n_pool, cases[c].mode, pool_bytes, neg);
        if (bsrc) cudaFree(bsrc);
        if (ba) cudaFree(ba);
        if (bb) cudaFree(bb);
        if (bslots) cudaFree(bslots);
        free(hsrc);
        free(ha);
        free(hb);
        free(hw);
        free(hslots);
    }
    if (!ok) return 0;
    printf("MHC_POOL_SEED_SELFTEST OK\n");
    return 1;
}

/* ===== Stage-2 W1 (IG_MHC_FUSE=1, default off): the batch lane's whole mHC
 * segment as TWO launches per half-layer (four per layer) ===================
 *
 * Per half-layer the batch lane's vendored (`mhc_dev`) hc segment issues
 *   pre : mhc_pool_gather -> matmul_f32 -> mhc_gather_pack_bf16
 *         -> mhc_pre_prenorm -> unpack_bf16                        (5 launches)
 *   post: pack_bf16 -> mhc_post -> mhc_unpack_scatter_bf16         (3 launches)
 * i.e. 16 launches per layer (10 once S2.3 folded the gather into the control
 * GEMM and the layer-end add into the post pack). Both groups are pure
 * compositions of work over the same rows, so each collapses into one kernel:
 *
 *   ig_mhc_fuse_pre  = slot gather (folded into the read) + control f32 GEMM
 *                      + bf16 residual mirror + residual sqrsum + rstd
 *                      + pre/post sigmoid gates + Sinkhorn + layer_input mix
 *   ig_mhc_fuse_post = bf16 pack of the block output + post map
 *                      + unpack+slot-scatter of the four streams
 *
 * Numerics: every per-element formula AND every reduction order is the one
 * the replaced kernels use, so both entries are BITWISE identical to the
 * sequences they replace:
 *   - the control GEMM body is matmul_f32_gather_mirror_bf16_kernel verbatim
 *     (DSV4_MATF_GRP split-K, per-lane ascending float4 accumulation, warp
 *     shuffle tree, fixed segment combine). The S2a selftest already pins that
 *     body byte for byte against ig_mhc_pool_gather + ig_matmul_f32_mirror_bf16,
 *     so reading pool[slots[tok]] here reproduces the gathered buffer's dots;
 *   - the sqrsum is residual_square_sum_vec8<128> + block_sum<128> from
 *     cuda/mhc-kernels/mhc_pre_big_fuse.cu verbatim (8 bf16 per thread step,
 *     1024-element stride, one f32 fma chain, four warp partials combined as
 *     (v0+v2)+(v1+v3));
 *   - the gates and Sinkhorn are write_token_metadata verbatim (warp 0 lanes
 *     0..3, the same butterfly column sums, the same eps placement);
 *   - the layer mix is write_layer_input verbatim (explicit fmaf chain over the
 *     four residual streams, bf16 RNE store);
 *   - the post map is mhc_post's chain (acc = x*post, then one fmaf per
 *     residual stream) over the bf16-rounded x, then the unpack rule
 *     (bits << 16) for the pool store.
 *
 * The only structural change is WHERE the work lives: the pre entry's phase 2
 * (sqrsum/gates/Sinkhorn/mix) runs in the LAST of the token's 12 control-GEMM
 * blocks -- the standard threadfence-reduction handshake. No block ever spins,
 * so it is deadlock-free at any block residency, and it stays one captured
 * launch with no alloc / sync / H2D inside the step loop. The ticket buffer is
 * reset by the finisher block itself, so a replayed CUDA graph sees exactly the
 * same state a fresh launch does.
 *
 * Two invariants carry the handshake, and both are structural (not incidental):
 *   (1) ONE derivation. `mhc_fuse_rows()` is the single place that turns a token
 *       index into its `mirror` / `mix` / `layer_bf16` / `post_mix` / `comb_mix`
 *       row bases, and `mhc_fuse_mirror_chunk()` is the single place that turns
 *       a block index into its slice of the mirror row. Phase 1 (every producer
 *       block) and phase 2 (the finisher) call the same two helpers, so the
 *       finisher cannot read a row the producers did not write.
 *   (2) RELEASE BEFORE PUBLISH. Each thread publishes its own phase-1 stores
 *       with a device-scope `__threadfence()` FIRST, a `__syncthreads()` after
 *       it guarantees no teammate's fence is still pending, and only then does
 *       thread 0 tick the counter. (Fencing after the barrier would let thread 0
 *       publish the ticket while a teammate's mirror/mix store was still in
 *       flight -- a stale read for the finisher, and a per-run nondeterminism
 *       that no A/B gate could attribute.) Every block of the token ticks
 *       exactly once, so the arrival count is exactly `gridDim.x`, the number of
 *       blocks that write that token.
 *
 * Gates: n_hc == 4 (in_dim == 4*H), H % 8 == 0, in_dim % 16 == 0, out_dim == 24,
 * sinkhorn_repeat >= 1. Anything else is refused by the C ABI (0 = refusal, the
 * caller Errors before any state changes; no silent fallback kernel). */
#define DSV4_MHC_MIX 24u /* n_hc * (2 + n_hc) = 4 * 6: pre[4] | post[4] | comb[16] */

/* One token's row bases (element counts, not bytes). Phase 1 and phase 2 both go
 * through this, and the engine's host twin replays the same derivation
 * (`tests::w1_host_twin::w1_mhc_fuse_arg_rows_agree_across_phases`), so a layout
 * change has exactly one place to move. */
struct MhcFuseRows {
    uint64_t res;   /* bf16 elements into `mirror` (== the residual the post half reads) */
    uint64_t mix;   /* f32 elements into `mix` */
    uint64_t layer; /* bf16 elements into `layer_bf16` */
    uint64_t post;  /* f32 elements into `post_mix` */
    uint64_t comb;  /* f32 elements into `comb_mix` */
};

__device__ static inline MhcFuseRows mhc_fuse_rows(
        uint64_t tok, uint64_t h, uint64_t out_dim) {
    MhcFuseRows r;
    r.res = tok * 4u * h;
    r.mix = tok * out_dim;
    r.layer = tok * h;
    r.post = tok * 4u;
    r.comb = tok * 16u;
    return r;
}

/* The gathered row a token's control GEMM reads: `pool[slots[tok]]`, folded into
 * the dot body exactly where the reference kernel reads its gathered copy. */
__device__ static inline uint64_t mhc_fuse_slot_row(
        const uint32_t *slots, uint64_t tok, uint64_t in_dim) {
    return (uint64_t)slots[tok] * in_dim;
}

/* The token's mirror row, split over its `nbx` producer blocks into contiguous
 * half-open chunks: full coverage of [0, in_dim), no overlap, every element
 * written exactly once (i.e. the rows end up with the bytes `pack_bf16` writes,
 * regardless of the chunk count). */
__device__ static inline void mhc_fuse_mirror_chunk(
        uint32_t blk, uint32_t nbx, uint64_t in_dim, uint64_t *m0, uint64_t *m1) {
    const uint64_t chunk = (in_dim + (uint64_t)nbx - 1u) / (uint64_t)nbx;
    *m0 = (uint64_t)blk * chunk;
    *m1 = *m0 + chunk;
    if (*m1 > in_dim) *m1 = in_dim;
}

/* Two consecutive bf16 (little endian u32) -> two f32 with the ig_unpack_bf16
 * rule (bits << 16), i.e. the exact values __bfloat1622float2 produces. */
__device__ static inline void mhc_bf16_pair(uint32_t w, float *lo, float *hi) {
    *lo = __uint_as_float(w << 16);
    *hi = __uint_as_float(w & 0xffff0000u);
}

/* residual_square_sum_vec8<128> (mhc_pre_big_fuse.cu) verbatim. */
__device__ static inline float mhc_sq_vec8_128(const uint16_t *res, int k) {
    float sum = 0.0f;
    for (int idx = (int)threadIdx.x * 8; idx < k; idx += 128 * 8) {
        const uint4 raw = __ldcg(reinterpret_cast<const uint4 *>(res + idx));
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float lo, hi;
            mhc_bf16_pair(w[i], &lo, &hi);
            sum = fmaf(lo, lo, sum);
            sum = fmaf(hi, hi, sum);
        }
    }
    return sum;
}

/* warp_sum (mhc_pre_big_fuse.cu) verbatim. */
__device__ static inline float mhc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* block_sum<128> (mhc_pre_big_fuse.cu) verbatim. Only warps 0..3 contribute, so
 * a 256-thread block reproduces the 128-thread block's value bit for bit. */
__device__ static inline float mhc_block_sum_128(float v, float *shared) {
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5u);
    v = mhc_warp_sum(v);
    if (lane == 0 && warp < 4) shared[warp] = v;
    __syncthreads();
    v = (warp == 0 && lane < 4) ? shared[lane] : 0.0f;
    if (warp == 0) v = mhc_warp_sum(v);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    return shared[0];
}

/* write_token_metadata (mhc_pre_big_fuse.cu) verbatim: rstd-scaled sigmoid
 * gates for pre/post and the Sinkhorn iteration on the 4x4 comb matrix. */
__device__ static inline void mhc_write_metadata(
        const float *y_local, float rstd, const float *scale, const float *base,
        float *post_mix, float *comb_mix, float *pre_mix,
        float pre_eps, float sinkhorn_eps, float post_mult, int repeat) {
    const int lane = (int)(threadIdx.x & 31u);
    const float scale_pre = scale[0];
    const float scale_post = scale[1];
    const float scale_comb = scale[2];
    float cm[4];

    float v = y_local[lane] * rstd * scale_pre + base[lane];
    pre_mix[lane] = 1.0f / (1.0f + expf(-v)) + pre_eps;

    v = y_local[4 + lane] * rstd * scale_post + base[4 + lane];
    post_mix[lane] = 1.0f / (1.0f + expf(-v)) * post_mult;

    #pragma unroll
    for (int k = 0; k < 4; ++k)
        cm[k] = y_local[8 + lane * 4 + k] * rstd * scale_comb + base[8 + lane * 4 + k];

    constexpr unsigned kLaneMask = (1u << 4) - 1;
    const float row_max = fmaxf(fmaxf(cm[0], cm[1]), fmaxf(cm[2], cm[3]));
    #pragma unroll
    for (int k = 0; k < 4; ++k) cm[k] = expf(cm[k] - row_max);
    float row_sum = cm[0] + cm[1] + cm[2] + cm[3];
    #pragma unroll
    for (int k = 0; k < 4; ++k) cm[k] = cm[k] / row_sum + sinkhorn_eps;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float col_sum = cm[k];
        col_sum += __shfl_xor_sync(kLaneMask, col_sum, 1);
        col_sum += __shfl_xor_sync(kLaneMask, col_sum, 2);
        cm[k] /= (col_sum + sinkhorn_eps);
    }
    for (int it = 1; it < repeat; ++it) {
        row_sum = cm[0] + cm[1] + cm[2] + cm[3] + sinkhorn_eps;
        #pragma unroll
        for (int k = 0; k < 4; ++k) cm[k] /= row_sum;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float col_sum = cm[k];
            col_sum += __shfl_xor_sync(kLaneMask, col_sum, 1);
            col_sum += __shfl_xor_sync(kLaneMask, col_sum, 2);
            cm[k] /= (col_sum + sinkhorn_eps);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) comb_mix[lane * 4 + k] = cm[k];
}

__global__ static void mhc_fuse_pre_kernel(
        float *mix, uint16_t *mirror, uint16_t *layer_bf16,
        float *post_mix, float *comb_mix,
        const float *w, const float *pool, const uint32_t *slots,
        const float *scale, const float *base, int32_t *ctr,
        uint64_t in_dim, uint32_t h, uint64_t n_tok, uint64_t out_dim,
        float rms_eps, float pre_eps, float sinkhorn_eps, float post_mult,
        int sinkhorn_repeat) {
    __shared__ float s_part[DSV4_MATF_ROWS * DSV4_MATF_GRP];
    __shared__ float s_pre[4];
    __shared__ float s_sq[4];
    __shared__ int s_finish;

    /* ---- phase 1: gather + control GEMM + bf16 mirror ------------------
     * matmul_f32_gather_mirror_bf16_kernel verbatim. The token is the grid's y
     * axis and the output-row block its x axis (which is also the ticket's
     * producer index); both halves of this kernel take the row bases from
     * mhc_fuse_rows(). */
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t tok = blockIdx.y;
    const MhcFuseRows rows = mhc_fuse_rows(tok, (uint64_t)h, out_dim);
    const uint64_t row_l = (uint64_t)blockIdx.x * DSV4_MATF_ROWS;
    const uint64_t row = row_l + (warp >> 2u);
    const uint32_t g = warp & (DSV4_MATF_GRP - 1u);
    const bool active = (row < out_dim) && (tok < n_tok);
    const uint64_t seg = (in_dim + DSV4_MATF_GRP - 1u) / DSV4_MATF_GRP;
    const float *xr =
            (tok < n_tok) ? pool + mhc_fuse_slot_row(slots, tok, in_dim) : pool;
    float sum = 0.0f;
    if (active) {
        const float *wr = w + row * in_dim;
        const uint64_t g0 = (uint64_t)g * seg;
        uint64_t g1 = g0 + seg;
        if (g1 > in_dim) g1 = in_dim;
        if ((in_dim & 15u) == 0u) { /* float4 main body, seg % 4 == 0 */
            uint64_t i = g0;
            for (; i + 128u <= g1; i += 128u) {
                const float4 a = *reinterpret_cast<const float4 *>(wr + i + 4u * lane);
                const float4 b = *reinterpret_cast<const float4 *>(xr + i + 4u * lane);
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            for (uint64_t j = i + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        } else {
            for (uint64_t j = g0 + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        }
    }
    /* mirror tail: identical bytes to pack_bf16_kernel over the gathered row.
     * The row is split over the token's producer blocks by the shared chunk
     * helper, so a change of block count can only move which block writes which
     * byte, never which bytes exist. */
    if (tok < n_tok && in_dim > 0u) {
        uint64_t m0, m1;
        mhc_fuse_mirror_chunk(blockIdx.x, gridDim.x, in_dim, &m0, &m1);
        uint16_t *mr = mirror + rows.res;
        for (uint64_t i = m0 + threadIdx.x; i < m1; i += blockDim.x)
            mr[i] = f32_to_bf16_rne(xr[i]);
    }
    /* warp-wide reduction, then fixed-order combine of the GRP segments */
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (active && lane == 0u) s_part[(warp >> 2u) * DSV4_MATF_GRP + g] = sum;
    __syncthreads();
    if (active && threadIdx.x < DSV4_MATF_ROWS && row_l + threadIdx.x < out_dim) {
        const uint64_t rr = row_l + threadIdx.x;
        float acc = 0.0f;
        for (uint32_t gg = 0u; gg < DSV4_MATF_GRP; gg++)
            acc += s_part[threadIdx.x * DSV4_MATF_GRP + gg];
        mix[rows.mix + rr] = acc;
    }

    /* ---- threadfence-reduction ticket: the token's last producer block runs
     * phase 2. Release BEFORE publish (the CUDA threadFenceReduction
     * discipline): every thread fences its own mirror/mix stores first, the
     * barrier after the fence guarantees no teammate's fence is still pending,
     * and only then does thread 0 tick the counter. Every block of the token
     * ticks exactly once, so the arrival count equals gridDim.x -- the number of
     * blocks that write this token. No block ever spins, so no residency
     * assumption. */
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        s_finish = (atomicAdd(&ctr[tok], 1) == (int)gridDim.x - 1) ? 1 : 0;
    __syncthreads();
    if (!s_finish) return;
    /* acquire side: the observed last ticket is the "every partial write is in"
     * signal, and this fence orders the phase-2 reads after it */
    __threadfence();

    /* ---- phase 2: sqrsum + gates + Sinkhorn + layer_input --------------- */
    const long long k4h = (long long)4u * (long long)h;
    const uint16_t *res = mirror + rows.res;
    float sq = 0.0f;
    if (threadIdx.x < 128u) sq = mhc_sq_vec8_128(res, (int)k4h);
    sq = mhc_block_sum_128(sq, s_sq);

    if (warp == 0u && lane < 4u) {
        const float *y_row = mix + rows.mix;
        float y_local[DSV4_MHC_MIX];
        #pragma unroll
        for (uint32_t c = 0; c < DSV4_MHC_MIX; ++c) y_local[c] = __ldcg(y_row + c);
        const float rstd = rsqrtf(sq / (float)k4h + rms_eps);
        mhc_write_metadata(y_local, rstd, scale, base,
                           post_mix + rows.post, comb_mix + rows.comb, s_pre,
                           pre_eps, sinkhorn_eps, post_mult, sinkhorn_repeat);
    }
    __syncthreads();

    /* layer_input[h] = bf16(sum_j pre[j] * residual[j][h]) -- the vendored
     * write_layer_input fmaf chain; every element is independent, so the
     * thread mapping only changes which thread writes which byte. */
    {
        const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
        uint16_t *lrow = layer_bf16 + rows.layer;
        for (uint32_t hh = threadIdx.x * 8u; hh < h; hh += blockDim.x * 8u) {
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float pj = j == 0 ? p0 : (j == 1 ? p1 : (j == 2 ? p2 : p3));
                const uint4 raw = __ldcg(reinterpret_cast<const uint4 *>(
                        res + (long long)j * (long long)h + hh));
                const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float lo, hi;
                    mhc_bf16_pair(w4[i], &lo, &hi);
                    acc[2 * i] = fmaf(pj, lo, acc[2 * i]);
                    acc[2 * i + 1] = fmaf(pj, hi, acc[2 * i + 1]);
                }
            }
            uint4 outv;
            uint32_t *o = reinterpret_cast<uint32_t *>(&outv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t b0 = f32_to_bf16_rne(acc[2 * i]);
                const uint16_t b1 = f32_to_bf16_rne(acc[2 * i + 1]);
                o[i] = (uint32_t)b0 | ((uint32_t)b1 << 16);
            }
            *reinterpret_cast<uint4 *>(lrow + hh) = outv;
        }
    }
    if (threadIdx.x == 0) ctr[tok] = 0; /* replay leaves the ticket pristine */
}

__global__ static void mhc_fuse_post_kernel(
        uint16_t *out_bf16, uint16_t *xmirror, const float *x,
        const uint16_t *residual, float *pool, const uint32_t *slots,
        const float *post_mix, const float *comb_mix,
        uint32_t h, uint32_t packed) {
    const uint64_t tok = blockIdx.y;
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= h) return;
    const uint64_t off = tok * h + e;
    float xq;
    if (packed) {
        xq = __uint_as_float((uint32_t)xmirror[off] << 16);
    } else {
        const float xv = x[off];
        const uint16_t b = f32_to_bf16_rne(xv);
        xmirror[off] = b;
        xq = __uint_as_float((uint32_t)b << 16);
    }
    const float *pm = post_mix + tok * 4u;
    const float *cb = comb_mix + tok * 16u;
    const uint16_t *res = residual + tok * 4u * h;
    uint16_t *orow = out_bf16 + tok * 4u * h;
    float *prow = pool + (uint64_t)slots[tok] * 4u * h;
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        float acc = xq * pm[j];
        #pragma unroll
        for (uint32_t jj = 0; jj < 4; ++jj)
            acc = fmaf(__uint_as_float((uint32_t)res[(uint64_t)jj * h + e] << 16),
                       cb[jj * 4u + j], acc);
        const uint16_t bo = f32_to_bf16_rne(acc);
        orow[(uint64_t)j * h + e] = bo;
        prow[(uint64_t)j * h + e] = __uint_as_float((uint32_t)bo << 16);
    }
}

extern "C" int ig_mhc_fuse_pre(
        void *mix, void *mirror, void *layer_bf16, void *post_mix, void *comb_mix,
        const void *w, const void *pool, const void *slots, const void *scale,
        const void *base, void *ctr, uint32_t in_dim, uint32_t h, uint32_t n_tok,
        uint32_t out_dim, float rms_eps, float pre_eps, float sinkhorn_eps,
        float post_mult, int32_t sinkhorn_repeat) {
    if (!mix || !mirror || !layer_bf16 || !post_mix || !comb_mix || !w || !pool
        || !slots || !scale || !base || !ctr) return 0;
    if (n_tok == 0) return 1; /* nothing to launch: ok */
    if (out_dim != DSV4_MHC_MIX) return 0;
    if (h < 1 || (h % 8u) != 0u) return 0;   /* vec8 phase-2 rows */
    if (in_dim != 4u * h) return 0;          /* n_hc == 4 contract */
    if ((in_dim & 15u) != 0u) return 0;      /* float4 GEMM body */
    if (sinkhorn_repeat < 1) return 0;
    dim3 grid((uint32_t)((out_dim + DSV4_MATF_ROWS - 1u) / DSV4_MATF_ROWS), n_tok, 1);
    mhc_fuse_pre_kernel<<<grid, 256>>>(
            (float *)mix, (uint16_t *)mirror, (uint16_t *)layer_bf16,
            (float *)post_mix, (float *)comb_mix, (const float *)w,
            (const float *)pool, (const uint32_t *)slots, (const float *)scale,
            (const float *)base, (int32_t *)ctr, (uint64_t)in_dim, h,
            (uint64_t)n_tok, (uint64_t)out_dim, rms_eps, pre_eps, sinkhorn_eps,
            post_mult, (int)sinkhorn_repeat);
    return cuda_ok(cudaGetLastError(), "mhc fuse pre launch");
}

extern "C" int ig_mhc_fuse_post(
        void *out_bf16, void *xmirror, const void *x, const void *residual,
        void *pool, const void *slots, const void *post_mix, const void *comb_mix,
        uint32_t h, uint32_t n_tok, uint32_t packed) {
    if (!out_bf16 || !xmirror || !residual || !pool || !slots || !post_mix
        || !comb_mix) return 0;
    if (!packed && !x) return 0;
    if (n_tok == 0) return 1;
    if (h < 1) return 0;
    dim3 grid((uint32_t)((h + 255u) / 256u), n_tok, 1);
    mhc_fuse_post_kernel<<<grid, 256>>>(
            (uint16_t *)out_bf16, (uint16_t *)xmirror, (const float *)x,
            (const uint16_t *)residual, (float *)pool, (const uint32_t *)slots,
            (const float *)post_mix, (const float *)comb_mix, h, packed);
    return cuda_ok(cudaGetLastError(), "mhc fuse post launch");
}

/* The ticket buffer contract is "all zeros before every ig_mhc_fuse_pre": the
 * finisher block restores it, so only the alloc site (once per process, outside
 * any capture) needs this clear. */
extern "C" int ig_mhc_fuse_ctr_clear(void *ctr, uint32_t n_tok) {
    if (!ctr) return 0;
    if (n_tok == 0) return 1;
    /* Synchronous on purpose: the build uses --default-stream=per-thread, so a
     * stream-0 async memset would not be ordered against the kernels this clear
     * must precede. Called once per process at pool construction. */
    return cuda_ok(cudaMemset(ctr, 0, (size_t)n_tok * 4u), "mhc fuse ctr clear");
}

/* -------- in-process device A/B gate for the two fused entries ------------
 * Both arms run the same synthetic inputs; the reference arm issues the exact
 * per-op sequences the engine issues today (gather + GEMM + gather_pack +
 * prenorm + unpack; then pack + post + scatter), the fused arm issues one call
 * per group, and every output byte is compared. No tolerance: the claim is
 * bitwise. */

/* The two reference entry points live in cuda/mhc_glue.cu (same archive). */
extern "C" int ig_mhc_pre_big_fuse_prenorm(
        void *post_mix, void *comb_mix, void *layer_input, const void *dot_mix,
        const void *residual, const void *mhc_scale, const void *mhc_base,
        int64_t total_tokens, int64_t h, double rms_eps, double pre_eps,
        double sinkhorn_eps, double post_mult, int64_t sinkhorn_repeat,
        int64_t block_size);
extern "C" int ig_mhc_post(void *out, const void *x, const void *residual,
                           const void *post_layer_mix, const void *comb_res_mix,
                           int64_t total_tokens, int64_t h);

/* Host-side bf16 round-to-nearest-even, the `f32_to_bf16_rne` rule, and its
 * inverse (`bits << 16`, the `ig_unpack_bf16` rule). The gate needs both to
 * derive the expected bytes on the host from the pool it uploaded. */
static uint16_t mhc_host_bf16_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 0x0040u);
    const uint32_t lsb = (x >> 16) & 1u;
    return (uint16_t)((x + 0x7fffu + lsb) >> 16);
}

static float mhc_host_bf16_value(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* One element of a compared tensor, formatted for a failure line: f32 tensors
 * print their value + raw bits, bf16 tensors print the widened value plus the
 * raw pattern (so a 1-ulp mantissa difference is still readable). */
static void mhc_fuse_fmt_elem(
        const unsigned char *p, size_t elem_bytes, char *buf, size_t cap) {
    if (elem_bytes == 4u) {
        uint32_t bits;
        float f;
        memcpy(&bits, p, 4);
        memcpy(&f, &bits, 4);
        snprintf(buf, cap, "%.9g [0x%08x]", (double)f, bits);
    } else {
        uint16_t hh;
        memcpy(&hh, p, 2);
        snprintf(buf, cap, "%.9g [bf16 0x%04x]", (double)mhc_host_bf16_value(hh),
                 (unsigned)hh);
    }
}

/* The pure fma/dot tensors (control vector, residual mirror, post x mirror,
 * post map, scattered pool) are byte-compared: their arithmetic is an ordered
 * fma/dot chain with no division, so any difference is a real bug. A failure
 * names the tensor's index in the gate (stable across runs), the first differing
 * byte, its element index, and both sides' values. */
static int mhc_fuse_cmp(
        int idx, const char *what, const void *a, const void *b, size_t bytes,
        size_t elem_bytes) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) {
            const size_t e = i / elem_bytes;
            char va[64], vb[64];
            mhc_fuse_fmt_elem(pa + e * elem_bytes, elem_bytes, va, sizeof va);
            mhc_fuse_fmt_elem(pb + e * elem_bytes, elem_bytes, vb, sizeof vb);
            printf("MHC_FUSE_SELFTEST_FAIL tensor[%d] %s byte %zu (elem %zu): "
                   "ref=%s fused=%s (0x%02x != 0x%02x)\n",
                   idx, what, i, e, va, vb, pa[i], pb[i]);
            return 0;
        }
    }
    return 1;
}

/* The three gate tensors go through `expf` and an f32 division. Under
 * --use_fast_math those lower to ex2.approx/div.approx, and while the fused
 * entry transcribes the reference expressions verbatim (so the lowering is the
 * same in practice), a 1-ulp codegen difference in one instantiation must not
 * read as a formula bug. Gate them at 4e-7 absolute -- three orders of magnitude
 * below any structural error -- and always print the observed max (and, on
 * failure, the worst element with both values), so a lease log carries the
 * number. */
static int mhc_fuse_gate_cmp(
        int idx, const char *what, const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > mx) {
            mx = d;
            at = i;
        }
    }
    printf("MHC_FUSE_SELFTEST delta tensor[%d] %s=%.3e (gate 4e-7)\n", idx, what,
           (double)mx);
    if (!(mx <= 4e-7f)) {
        printf("MHC_FUSE_SELFTEST_FAIL tensor[%d] %s elem %zu: ref=%.9g fused=%.9g "
               "max|d|=%.3e\n",
               idx, what, at, (double)a[at], (double)b[at], (double)mx);
        return 0;
    }
    return 1;
}

/* The ticket buffer is the handshake's only cross-block state: print it for every
 * case (it must read all zeros when the case ends, including after the last
 * launch of a replayed graph) and on demand from a failure path. */
static void mhc_fuse_print_tickets(const char *tag, const uint32_t *ctr, uint32_t n_tok) {
    printf("MHC_FUSE_SELFTEST tickets %s (n_tok=%u)", tag, n_tok);
    for (uint32_t i = 0; i < n_tok; i++) printf(" ctr[%u]=%u", i, ctr[i]);
    printf("\n");
}

/* The slot table is the gate's input contract: distinct rows, all inside the
 * pool. An out-of-range slot reads (and, through the scatter, writes) memory
 * that belongs to some other buffer, which is exactly the class of failure that
 * makes two arms disagree for reasons that have nothing to do with the kernels
 * being compared. */
static int mhc_fuse_check_slots(const uint32_t *hslots, uint32_t n_tok, uint32_t n_pool) {
    for (uint32_t i = 0; i < n_tok; i++) {
        if (hslots[i] >= n_pool) {
            printf("MHC_FUSE_SELFTEST_FAIL slots tok %u: slot %u >= pool rows %u\n", i,
                   hslots[i], n_pool);
            return 0;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (hslots[i] == hslots[j]) {
                printf("MHC_FUSE_SELFTEST_FAIL slots tok %u: slot %u repeated (tok %u)\n",
                       i, hslots[i], j);
                return 0;
            }
        }
    }
    return 1;
}

/* Host derivation of the folded gather, arm-independent: for every token the
 * fused entry's residual mirror row must be the bf16 of exactly the pool row its
 * slot names. Both arms derive their mirror from the same (slot -> row) mapping,
 * so a wrong-but-consistent mapping (a transposed slot token, a row stride off by
 * one, a gather that silently reads row `tok` instead of `slots[tok]`) would make
 * the two arms agree with each other and still both be wrong; only a derivation
 * that does not go through the kernel can say so. */
static int mhc_fuse_check_folded_gather(
        const float *hp, const uint32_t *hslots, uint32_t n_tok, uint32_t in_dim,
        const void *mirror_bytes) {
    const unsigned char *m = (const unsigned char *)mirror_bytes;
    for (uint32_t tok = 0; tok < n_tok; tok++) {
        const float *row = hp + (size_t)hslots[tok] * in_dim;
        for (uint32_t e = 0; e < in_dim; e++) {
            const uint16_t want = mhc_host_bf16_rne(row[e]);
            uint16_t got;
            memcpy(&got, m + ((size_t)tok * in_dim + e) * 2u, 2);
            if (got != want) {
                printf("MHC_FUSE_SELFTEST_FAIL gather tok %u (slot %u) elem %u: "
                       "host=%.9g [bf16 0x%04x] kernel=%.9g [bf16 0x%04x]\n",
                       tok, hslots[tok], e, (double)row[e], (unsigned)want,
                       (double)mhc_host_bf16_value(got), (unsigned)got);
                return 0;
            }
        }
    }
    return 1;
}

static int mhc_fuse_selftest_case(uint32_t h, uint32_t n_tok, int repeat, uint32_t seed) {
    const uint32_t in_dim = 4u * h, out_dim = DSV4_MHC_MIX;
    /* Pool geometry: the engine's hc_pool is `conc_max * batch_max` rows while a
     * batch holds at most `batch_max` tokens, i.e. slots address a pool that is
     * strictly larger than the token set and sparsely used. The gate keeps the
     * host twin's `t + 4` rows for the same reason -- a pool sized to exactly
     * `n_tok` rows would make every derived slot an out-of-bounds index. */
    const uint32_t n_pool = n_tok + 4u;
    const uint32_t producers = (out_dim + DSV4_MATF_ROWS - 1u) / DSV4_MATF_ROWS;
    const size_t res_elems = (size_t)n_tok * in_dim;   /* bf16 */
    const size_t mix_elems = (size_t)n_tok * out_dim;  /* f32 */
    const size_t lay_elems = (size_t)n_tok * h;        /* bf16 / f32 */
    const size_t res_bytes = res_elems * 2u;
    const size_t mix_bytes = mix_elems * 4u;
    const size_t lay_bytes = lay_elems * 2u;
    const size_t cur_bytes = lay_elems * 4u;
    const size_t gath_bytes = (size_t)n_tok * in_dim * 4u;      /* gather scratch */
    const size_t pool_bytes = (size_t)n_pool * in_dim * 4u;     /* slot pool */
    const size_t w_bytes = (size_t)out_dim * in_dim * 4u;
    const size_t post_bytes = (size_t)n_tok * 4u * 4u;
    const size_t comb_bytes = (size_t)n_tok * 16u * 4u;
    const size_t tok4 = (size_t)n_tok * 4u;

    uint32_t s = seed;
    int ok = 1;
    float scale_h[3];
    float base_h[24];
    float *hp = NULL, *hw = NULL, *hx = NULL;
    float *hmix1 = NULL, *hmix2 = NULL, *hpost1 = NULL, *hpost2 = NULL;
    float *hcomb1 = NULL, *hcomb2 = NULL, *hcur1 = NULL, *hcur2 = NULL;
    float *hres1 = NULL, *hres2 = NULL, *hlay1 = NULL, *hlay2 = NULL;
    float *hxm1 = NULL, *hxm2 = NULL, *hout1 = NULL, *hout2 = NULL;
    float *hpool1 = NULL, *hpool2 = NULL;
    uint32_t *hslots = NULL, *hctr = NULL;
    void *pool1_d = NULL, *pool2_d = NULL, *w_d = NULL, *slots_d = NULL;
    void *scale_d = NULL, *base_d = NULL;
    void *mix1_d = NULL, *mix2_d = NULL, *mir1_d = NULL, *mir2_d = NULL;
    void *lay1_d = NULL, *lay2_d = NULL, *post1_d = NULL, *post2_d = NULL;
    void *comb1_d = NULL, *comb2_d = NULL;
    void *gath_d = NULL, *x_d = NULL, *xm1_d = NULL, *xm2_d = NULL;
    void *out1_d = NULL, *out2_d = NULL, *ctr_d = NULL;

#define MHC_ALLOC(p, bytes) do { \
        if (cudaMalloc(&(p), (bytes)) != cudaSuccess) { \
            printf("MHC_FUSE_SELFTEST_FAIL alloc %s\n", #p); ok = 0; goto done; } \
    } while (0)

    hp = (float *)malloc(pool_bytes);
    hw = (float *)malloc(w_bytes);
    hx = (float *)malloc(cur_bytes);
    hslots = (uint32_t *)malloc(tok4);
    hmix1 = (float *)malloc(mix_bytes);
    hmix2 = (float *)malloc(mix_bytes);
    hpost1 = (float *)malloc(post_bytes);
    hpost2 = (float *)malloc(post_bytes);
    hcomb1 = (float *)malloc(comb_bytes);
    hcomb2 = (float *)malloc(comb_bytes);
    hcur1 = (float *)malloc(cur_bytes);
    hcur2 = (float *)malloc(cur_bytes);
    hres1 = (float *)malloc(res_bytes);
    hres2 = (float *)malloc(res_bytes);
    hlay1 = (float *)malloc(lay_bytes);
    hlay2 = (float *)malloc(lay_bytes);
    hxm1 = (float *)malloc(lay_bytes);
    hxm2 = (float *)malloc(lay_bytes);
    hout1 = (float *)malloc(res_bytes);
    hout2 = (float *)malloc(res_bytes);
    hpool1 = (float *)malloc(pool_bytes);
    hpool2 = (float *)malloc(pool_bytes);
    hctr = (uint32_t *)malloc(tok4);
    if (!hp || !hw || !hx || !hslots || !hmix1 || !hmix2 || !hpost1 || !hpost2
        || !hcomb1 || !hcomb2 || !hcur1 || !hcur2 || !hres1 || !hres2 || !hlay1
        || !hlay2 || !hxm1 || !hxm2 || !hout1 || !hout2 || !hpool1 || !hpool2
        || !hctr) {
        printf("MHC_FUSE_SELFTEST_FAIL host alloc\n");
        ok = 0;
        goto done;
    }

    MHC_ALLOC(pool1_d, pool_bytes);
    MHC_ALLOC(pool2_d, pool_bytes);
    MHC_ALLOC(w_d, w_bytes);
    MHC_ALLOC(slots_d, tok4);
    MHC_ALLOC(scale_d, 3u * 4u);
    MHC_ALLOC(base_d, 24u * 4u);
    MHC_ALLOC(mix1_d, mix_bytes);
    MHC_ALLOC(mix2_d, mix_bytes);
    MHC_ALLOC(mir1_d, res_bytes);
    MHC_ALLOC(mir2_d, res_bytes);
    MHC_ALLOC(lay1_d, lay_bytes);
    MHC_ALLOC(lay2_d, lay_bytes);
    MHC_ALLOC(post1_d, post_bytes);
    MHC_ALLOC(post2_d, post_bytes);
    MHC_ALLOC(comb1_d, comb_bytes);
    MHC_ALLOC(comb2_d, comb_bytes);
    MHC_ALLOC(gath_d, gath_bytes);
    MHC_ALLOC(x_d, cur_bytes);
    MHC_ALLOC(xm1_d, lay_bytes);
    MHC_ALLOC(xm2_d, lay_bytes);
    MHC_ALLOC(out1_d, res_bytes);
    MHC_ALLOC(out2_d, res_bytes);
    MHC_ALLOC(ctr_d, tok4);
#undef MHC_ALLOC

    /* synthetic inputs: pool rows in [-1.5, 1.5), weights in [-0.5, 0.5),
     * injective slots (the engine's slot contract). */
    for (size_t i = 0; i < (size_t)n_pool * in_dim; i++) {
        s = s * 1664525u + 1013904223u;
        hp[i] = ((float)(s >> 8) * (1.0f / 16777216.0f) * 3.0f) - 1.5f;
    }
    for (size_t i = 0; i < (size_t)out_dim * in_dim; i++) {
        s = s * 1664525u + 1013904223u;
        hw[i] = ((float)(s >> 8) * (1.0f / 16777216.0f)) - 0.5f;
    }
    for (size_t i = 0; i < lay_elems; i++) {
        s = s * 1664525u + 1013904223u;
        hx[i] = ((float)(s >> 8) * (1.0f / 16777216.0f)) - 0.5f;
    }
    for (uint32_t i = 0; i < n_tok; i++) hslots[i] = (i * 5u + 3u) % (n_tok + 4u);
    scale_h[0] = 0.75f;
    scale_h[1] = 1.25f;
    scale_h[2] = 1.0f;
    for (int i = 0; i < 24; i++) {
        s = s * 1664525u + 1013904223u;
        base_h[i] = (float)(s >> 8) * (1.0f / 16777216.0f);
    }
    if (cudaMemcpy(pool1_d, hp, pool_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(pool2_d, hp, pool_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(w_d, hw, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(slots_d, hslots, tok4, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(scale_d, scale_h, 12u, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(base_d, base_h, 96u, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(x_d, hx, cur_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemset(ctr_d, 0, tok4) != cudaSuccess) {
        printf("MHC_FUSE_SELFTEST_FAIL h2d\n");
        ok = 0;
        goto done;
    }

    /* Input contract first: a slot outside the pool would make both arms read
     * (and the scatters write) memory owned by other buffers, so any comparison
     * after it would describe the allocator's layout, not the kernels. */
    printf("MHC_FUSE_SELFTEST case h=%u t=%u repeat=%d seed=0x%08x pool_rows=%u "
           "producers=%u tensors=8\n",
           h, n_tok, repeat, seed, n_pool, producers);
    if (!mhc_fuse_check_slots(hslots, n_tok, n_pool)) {
        ok = 0;
        goto done;
    }

    /* ---- arm A: the shipped per-op sequences (5 + 3 launches per half) ---- */
    if (ig_mhc_pool_gather(gath_d, pool1_d, slots_d, (int64_t)in_dim, (int64_t)n_tok) == 0
        || ig_matmul_f32(mix1_d, w_d, gath_d, in_dim, out_dim, n_tok) == 0
        || ig_mhc_gather_pack_bf16(mir1_d, pool1_d, slots_d, (int64_t)in_dim,
                                   (int64_t)n_tok) == 0
        || ig_mhc_pre_big_fuse_prenorm(post1_d, comb1_d, lay1_d, mix1_d, mir1_d, scale_d,
                                       base_d, (int64_t)n_tok, (int64_t)h, (double)1e-6f,
                                       (double)1e-6f, (double)1e-6f, (double)2.0f,
                                       (int64_t)repeat, 0) == 0
        || ig_pack_bf16(xm1_d, x_d, n_tok * h) == 0
        || ig_mhc_post(out1_d, xm1_d, mir1_d, post1_d, comb1_d, (int64_t)n_tok,
                       (int64_t)h) == 0
        || ig_mhc_unpack_scatter_bf16(pool1_d, out1_d, slots_d, (int64_t)in_dim,
                                      (int64_t)n_tok) == 0) {
        printf("MHC_FUSE_SELFTEST_FAIL arm A launch\n");
        ok = 0;
        goto done;
    }

    /* ---- arm B: one fused launch per group ---- */
    if (ig_mhc_fuse_pre(mix2_d, mir2_d, lay2_d, post2_d, comb2_d, w_d, pool2_d, slots_d,
                        scale_d, base_d, ctr_d, in_dim, h, n_tok, out_dim, 1e-6f, 1e-6f,
                        1e-6f, 2.0f, (int32_t)repeat) == 0
        || ig_mhc_fuse_post(out2_d, xm2_d, x_d, mir2_d, pool2_d, slots_d, post2_d,
                            comb2_d, h, n_tok, 0u) == 0) {
        printf("MHC_FUSE_SELFTEST_FAIL arm B launch\n");
        ok = 0;
        goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        printf("MHC_FUSE_SELFTEST_FAIL sync\n");
        ok = 0;
        goto done;
    }

    /* ---- read back and compare: pure fma/dot tensors byte for byte, the
     * three gate tensors at 4e-7 with the observed max printed ---- */
    if (cudaMemcpy(hmix1, mix1_d, mix_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hmix2, mix2_d, mix_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hres1, mir1_d, res_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hres2, mir2_d, res_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hlay1, lay1_d, lay_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hlay2, lay2_d, lay_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hpost1, post1_d, post_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hpost2, post2_d, post_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hcomb1, comb1_d, comb_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hcomb2, comb2_d, comb_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hxm1, xm1_d, lay_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hxm2, xm2_d, lay_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hout1, out1_d, res_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hout2, out2_d, res_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hpool1, pool1_d, pool_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hpool2, pool2_d, pool_bytes, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(hctr, ctr_d, tok4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("MHC_FUSE_SELFTEST_FAIL d2h\n");
        ok = 0;
        goto done;
    }
    /* One line per compared tensor: `tensor[i]` is the i-th entry of this list, so
     * a failure line identifies the group without relying on the name text. */
    ok &= mhc_fuse_cmp(0, "mix", hmix1, hmix2, mix_bytes, 4u);
    ok &= mhc_fuse_cmp(1, "residual_mirror", hres1, hres2, res_bytes, 2u);
    ok &= mhc_fuse_cmp(2, "post_x_mirror", hxm1, hxm2, lay_bytes, 2u);
    ok &= mhc_fuse_cmp(3, "post_out", hout1, hout2, res_bytes, 2u);
    ok &= mhc_fuse_cmp(4, "post_pool", hpool1, hpool2, pool_bytes, 4u);
    /* The fused arm on its own, against a host derivation that never goes
     * through a kernel: the residual mirror must be the bf16 of exactly the pool
     * row its slot names. */
    ok &= mhc_fuse_check_folded_gather(hp, hslots, n_tok, in_dim, hres2);
    /* gate tensors go through expf + an f32 division: compare at 4e-7 and print
     * the observed max. layer_input is compared the same way after widening the
     * bf16 bytes back to f32 (that is exactly what the following norm launch's
     * unpack sees, and it keeps a 1-ulp f32 difference from hiding behind the
     * bf16 rounding). */
    ok &= mhc_fuse_gate_cmp(5, "post_mix", hpost1, hpost2, n_tok * 4u);
    ok &= mhc_fuse_gate_cmp(6, "comb_mix", hcomb1, hcomb2, n_tok * 16u);
    for (size_t i = 0; i < lay_elems; i++) {
        /* bf16 bits -> f32 (bits << 16) without a device intrinsic */
        const uint32_t b1 = (uint32_t)((const unsigned char *)hlay1)[2 * i]
                          | ((uint32_t)((const unsigned char *)hlay1)[2 * i + 1] << 8);
        const uint32_t b2 = (uint32_t)((const unsigned char *)hlay2)[2 * i]
                          | ((uint32_t)((const unsigned char *)hlay2)[2 * i + 1] << 8);
        const uint32_t f1 = b1 << 16, f2 = b2 << 16;
        memcpy(&hcur1[i], &f1, 4);
        memcpy(&hcur2[i], &f2, 4);
    }
    ok &= mhc_fuse_gate_cmp(7, "layer_input", hcur1, hcur2, lay_elems);
    /* The ticket must be replay-clean (all zeros) once the launches are done: the
     * finisher block restores it, which is what makes a captured graph replay see
     * the same state a fresh launch does. Always print it -- a nonzero counter is
     * the first thing to look at if a byte comparison ever fails. */
    mhc_fuse_print_tickets("after", hctr, n_tok);
    for (uint32_t i = 0; i < n_tok; i++) {
        if (hctr[i] != 0u) {
            printf("MHC_FUSE_SELFTEST_FAIL ticket[%u]=%u (not reset)\n", i, hctr[i]);
            ok = 0;
        }
    }
    if (!ok) {
        printf("MHC_FUSE_SELFTEST_FAIL case h=%u t=%u repeat=%d seed=0x%08x "
               "(first failing tensor above; tensors=8: 0 mix, 1 residual_mirror, "
               "2 post_x_mirror, 3 post_out, 4 post_pool, 5 post_mix, 6 comb_mix, "
               "7 layer_input)\n",
               h, n_tok, repeat, seed);
    }
done:
    cudaFree(pool1_d); cudaFree(pool2_d); cudaFree(w_d); cudaFree(slots_d);
    cudaFree(scale_d); cudaFree(base_d); cudaFree(mix1_d); cudaFree(mix2_d);
    cudaFree(mir1_d); cudaFree(mir2_d); cudaFree(lay1_d); cudaFree(lay2_d);
    cudaFree(post1_d); cudaFree(post2_d); cudaFree(comb1_d); cudaFree(comb2_d);
    cudaFree(gath_d); cudaFree(x_d);
    cudaFree(xm1_d); cudaFree(xm2_d); cudaFree(out1_d); cudaFree(out2_d);
    cudaFree(ctr_d);
    free(hp); free(hw); free(hx); free(hslots); free(hmix1); free(hmix2);
    free(hpost1); free(hpost2); free(hcomb1); free(hcomb2); free(hcur1);
    free(hcur2); free(hres1); free(hres2); free(hlay1); free(hlay2); free(hxm1);
    free(hxm2); free(hout1); free(hout2); free(hpool1); free(hpool2); free(hctr);
    return ok;
}

extern "C" int ig_mhc_fuse_selftest(void) {
    int ok = 1;
    /* 4 residual streams x H, the production geometry (n_hc == 4, H % 8 == 0)
     * at selftest size: a production-length Sinkhorn (repeat 20) with an odd
     * token count, a repeat = 1 pass, and the t = 1 degenerate. */
    ok &= mhc_fuse_selftest_case(64u, 3u, 20, 0x51F0C0DEu);
    ok &= mhc_fuse_selftest_case(128u, 5u, 1, 0x2BADC0DEu);
    ok &= mhc_fuse_selftest_case(8u, 1u, 4, 0x0F0F0F0Fu);
    if (ok) printf("MHC_FUSE_SELFTEST_OK\n");
    return ok ? 1 : 0;
}

/* Batched cross-device segment copy (DeepEP scatter/gather style):
 * ONE launch replaces N cudaMemcpyAsync host calls, killing the
 * per-call launch overhead that a distributed MoE layer pays for its
 * many small dispatch/combine rows. `segs` is a mapped-pinned
 * descriptor array (zero-copy, device-visible from any device); each
 * entry copies `bytes` from a UVA source pointer (`src`, any peer
 * device - requires peer access, see ig_kernels::peer_copy_ok) into
 * `dst` on the LAUNCH device's per-thread stream. One block per
 * segment; 16B-vectorized when both ends are aligned (the row-granular
 * dispatch/combine layout always is), byte-wise otherwise. */
typedef struct ig_copy_seg {
    const char *src;
    char *dst;
    uint64_t bytes;
} ig_copy_seg;

__global__ static void ig_copy_segs_kernel(const ig_copy_seg *segs, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const ig_copy_seg s = segs[i];
    const char *src = s.src;
    char *dst = s.dst;
    const uint64_t bytes = s.bytes;
    const bool aligned = (((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 15u) == 0u);
    if (!aligned) {
        for (uint64_t k = threadIdx.x; k < bytes; k += blockDim.x) {
            dst[k] = src[k];
        }
        return;
    }
    const uint64_t bulk = bytes & ~(uint64_t)15u;
    const float4 *s4 = (const float4 *)src;
    float4 *d4 = (float4 *)dst;
    for (uint64_t u = threadIdx.x; u < bulk / 16u; u += blockDim.x) {
        d4[u] = s4[u];
    }
    if (threadIdx.x == 0) {
        for (uint64_t k = bulk; k < bytes; k++) {
            dst[k] = src[k];
        }
    }
}

extern "C" int ig_copy_segs_on_stream(const void *segs, int n, cudaStream_t stream) {
    if (!segs || n <= 0 || !stream) return 1;
    ig_copy_segs_kernel<<<(uint32_t)n, 256, 0, stream>>>((const ig_copy_seg *)segs, n);
    return cuda_ok(cudaGetLastError(), "copy segs on stream");
}

extern "C" int ig_copy_segs(const void *segs, int n) {
    if (!segs || n <= 0) return 1;
    ig_copy_segs_kernel<<<(uint32_t)n, 256>>>((const ig_copy_seg *)segs, n);
    return cuda_ok(cudaGetLastError(), "copy segs");
}

/* M8-2 stage 3: symmetric UVA direct-access dispatch/combine (replaces the
 * driver D2D copy).
 *
 * Unlike `ig_copy_segs_kernel` (the D2D prototype, where the host resolves each
 * segment to absolute UVA pointers), this kernel addresses through "symmetric
 * allocation + peer UVA pointer table": `segs[i] = {src_card, src_slot, src_off,
 * dst_card, dst_slot, dst_off, bytes}`, and `ptrs` is `cards*4` u64 on the
 * device, `ptrs[card*4 + slot]` = the UVA base of card's symmetric allocation
 * slot (0=hidden 1=recv 2=oh 3=comb, the layout of InferGround's
 * `SymPlan::sym_bytes`). The kernel resolves `ptrs[card*4+slot] + off` to an
 * absolute UVA address and the SM loads/stores peer memory directly: no driver
 * copy engine and no per-segment host orchestration on the data path (DeepEP's
 * symmetric buffers, PyTorch SymmMem `torch.ops.symm_mem.*` style).
 *
 * One process, many cards: `ptrs` holds each card's cudaMalloc UVA addresses
 * (one address space for the whole process), built once and reused across
 * layers; the multi-process path (VMM POSIX_FD) maps peer UVA pointers into the
 * same table. As `ig_copy_segs`: one block per segment, 16 B vectorized (when
 * the row width is aligned); the D2D prototype stays for comparison. */
typedef struct ig_sym_seg {
    int src_card;
    int src_slot;
    uint64_t src_off;
    int dst_card;
    int dst_slot;
    uint64_t dst_off;
    uint64_t bytes;
} ig_sym_seg;

__global__ static void ig_sym_segs_kernel(const ig_sym_seg *segs, const uint64_t *ptrs, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const ig_sym_seg s = segs[i];
    const char *src = (const char *)(uintptr_t)ptrs[s.src_card * 4 + s.src_slot] + s.src_off;
    char *dst = (char *)(uintptr_t)ptrs[s.dst_card * 4 + s.dst_slot] + s.dst_off;
    const uint64_t bytes = s.bytes;
    const bool aligned = (((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 15u) == 0u);
    if (!aligned) {
        for (uint64_t k = threadIdx.x; k < bytes; k += blockDim.x) {
            dst[k] = src[k];
        }
        return;
    }
    const uint64_t bulk = bytes & ~(uint64_t)15u;
    const float4 *s4 = (const float4 *)src;
    float4 *d4 = (float4 *)dst;
    for (uint64_t u = threadIdx.x; u < bulk / 16u; u += blockDim.x) {
        d4[u] = s4[u];
    }
    if (threadIdx.x == 0) {
        for (uint64_t k = bulk; k < bytes; k++) {
            dst[k] = src[k];
        }
    }
}

extern "C" int ig_sym_copy_segs(const void *segs, const void *ptrs, int n) {
    if (!segs || !ptrs || n <= 0) return 1;
    ig_sym_segs_kernel<<<(uint32_t)n, 256>>>((const ig_sym_seg *)segs, (const uint64_t *)ptrs, n);
    return cuda_ok(cudaGetLastError(), "sym copy segs");
}

/* ============================================================================
 * M8-2: in-house device-side symmetric flag-poll barrier (independent validation lane;
 * **does not depend on NVSHMEM**).
 *
 * Modeled on DeepEP `barrier_block` (csrc/kernels/legacy/utils.cuh:515-544) and PyTorch
 * symm_mem `barrier_kernel`: across PEs it uses npes x npes symmetric uint32 slots (row = own
 * PE, column = peer PE). One barrier on PE r does: `slot[r][t] += 1` (tells peer t "r has
 * arrived"), `slot[t][r] -= 1` (consumes peer t's "arrived"); then it volatile-polls its own
 * `slot[r][t] <= 0` -- once both r and t have arrived the slot returns to zero, and when the
 * whole warp (__all_sync) sees zero the barrier is complete; each call has a net change of 0,
 * so the same signal area can be reused across many steps. On `clock64` timeout ->
 * printf + __trap as a fallback (a hang no longer spins forever).
 *
 * Compared with a host collective barrier: synchronization completes on the device via
 * system-scope atomics / volatile reads, with no MPI/PMI CPU collective, and no
 * collective-mismatch deadlock where "one PE enters one collective while another batch enters
 * a different one". Uses only CUDA system-scope atomics + UVA pointers (NVLink P2P; single
 * process with multiple GPUs accesses directly within one address space, multiple processes
 * map remote pointers via CUDA IPC); needs neither NVSHMEM nor -rdc.
 *
 * Two host entry points:
 *   - `ig_sym_dev_barrier`: launch + cudaDeviceSynchronize (synchronous; for multi-process
 *     with one GPU per process);
 *   - `ig_sym_dev_barrier_launch`: launch only (asynchronous; single process with multiple
 *     GPUs launches the kernel on every GPU first, then synchronizes all of them, avoiding the
 *     deadlock where the synchronous version waits for the other GPUs after launching only on
 *     the first one).
 * ========================================================================== */

/* Timeout fallback: about a few seconds (B200 clock ~1-2 GHz, using 3e9 cycles); too short
 * would falsely kill long synchronizations. */
#define DS_SYM_BAR_TIMEOUT_CYCLES 3000000000ULL

__global__ void ig_sym_dev_barrier_kernel(int **sig_ptrs, int rank, int npes,
                                           unsigned long long timeout_cycles) {
    int t = threadIdx.x;
    /* Release fence: make this device's earlier writes to symmetric memory (direct SM access
     * by dispatch/combine) visible at system scope, then publish "arrived" with a system
     * atomic. */
    __threadfence_system();
    __syncthreads();
    if (t < npes) {
        atomicAdd_system(sig_ptrs[rank] + t, 1);   /* peer t: r has arrived */
        atomicAdd_system(sig_ptrs[t] + rank, -1);  /* consume peer t's "arrived" */
    }
    unsigned long long start = clock64();
    while (true) {
        int v = (t < npes) ? *(volatile const int*)(sig_ptrs[rank] + t) : 0;
        bool ready = __all_sync(0xffffffffu, v <= 0);
        if (ready) break;
        bool timed_out = __all_sync(0xffffffffu, (clock64() - start) > timeout_cycles);
        if (timed_out) {
            if (t < npes) printf("[ig_sym] barrier timeout: rank=%d tid=%d val=%d\n", rank, t, v);
            __trap(); /* abort the kernel; host cudaDeviceSynchronize returns an error */
        }
        /* __nanosleep is an sm_70+ instruction (undefined at compile time on sm_61 Pascal);
         * the M8-2 symmetric barrier actually only runs on B200-class hardware, so on sm_61
         * degrading to a pure spin is fine (correctness unchanged). */
#if __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
    __syncthreads();
}

/* Host wrapper (synchronous): `sig_ptrs` is an array, in this device's memory, of npes resolved
 * peer base UVA pointers; launches a single 32-thread block (npes<=32) to run one symmetric
 * barrier and waits synchronously for completion. In the multi-process lane each process
 * drives one GPU and processes launch concurrently without waiting on each other, so this
 * synchronous version can be used. */
extern "C" int ig_sym_dev_barrier(int **sig_ptrs, int rank, int npes) {
    if (!sig_ptrs || npes <= 0 || npes > 32) return 0;
    ig_sym_dev_barrier_kernel<<<1, 32>>>(sig_ptrs, rank, npes, DS_SYM_BAR_TIMEOUT_CYCLES);
    cudaError_t e = cudaDeviceSynchronize();
    /* Return convention matches ig_sym_dev_barrier_launch (cuda_ok: 1=success 0=failure);
     * previously it returned `e==cudaSuccess ? 0 : 1` (0=success), the opposite of the
     * Rust-side check() convention of 1=success, so once IPC was fixed the multi-process lane
     * would be misjudged as FAIL in the first round (a latent second-stage bug exposed after
     * 203754). */
    return cuda_ok(e, "sym dev barrier");
}

/* Host wrapper (asynchronous): only launches the barrier kernel without waiting for
 * completion -- the single-process multi-GPU lane first launches on every GPU (each GPU's kernel
 * completes on its own once all have arrived concurrently), then calls cudaDeviceSynchronize on
 * each GPU. Calling the synchronous version GPU by GPU would launch only GPU 0's kernel and
 * wait, while the other GPUs have not arrived yet -> deadlock. */
extern "C" int ig_sym_dev_barrier_launch(int **sig_ptrs, int rank, int npes) {
    if (!sig_ptrs || npes <= 0 || npes > 32) return 1;
    ig_sym_dev_barrier_kernel<<<1, 32>>>(sig_ptrs, rank, npes, DS_SYM_BAR_TIMEOUT_CYCLES);
    return cuda_ok(cudaGetLastError(), "sym dev barrier launch");
}

/* ============================================================================
 * M8-2 multi-process barrier: VMM cross-process device memory sharing (replaces legacy CUDA
 * IPC).
 *
 * Measured on Blackwell (B200): the legacy `cudaMalloc` + `cudaIpcOpenMemHandle`
 * cross-process path returns cudaErrorInvalidValue at the open stage. Industry practice (PyTorch SymmMem / NCCL NVLS / NVSHMEM) on Hopper/Blackwell
 * switched to CUDA VMM device memory sharing:
 *
 *   Owning process: cuMemCreate (device-resident memory,
 *            requestedHandleTypes=CU_MEM_HANDLE_TYPE_*)
 *            -> cuMemAddressReserve / cuMemMap / cuMemSetAccess (R/W on this device)
 *            -> cuMemExportToShareableHandle exports the handle -> exchanged with peers over
 *            a host channel.
 *   Peer process: cuMemImportFromShareableHandle -> cuMemAddressReserve -> cuMemMap ->
 *            cuMemSetAccess (grants R/W to **this process's device**) -> yields a UVA pointer
 *            (VAs may differ between processes -- this lane's pointer array stores UVA
 *            pointers, so that is naturally tolerated).
 *
 * Handle types measured (8x B200 single node, full NVLink):
 *   * CU_MEM_HANDLE_TYPE_FABRIC: cuMemCreate fails right away with CUDA_ERROR_NOT_PERMITTED
 *     (800) -- the system does not provide the nvidia-caps-imex-channels character device
 *     (IMEX channel), so FABRIC handles are unavailable;
 *   * CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: can be created/exported, but the fd cannot be
 *     serialized into a byte blob and written to a file like FABRIC/cudaIpcMemHandle_t; it
 *     must be passed over a cross-process fd channel. v1.1 passed the fd directly via unix
 *     socket + SCM_RIGHTS, and the peer import was measured to return CUDA_ERROR_UNKNOWN
 *     (all 8 processes failed); v1.2 mirrors PyTorch
 *     CUDACachingAllocator::ExpandableSegment -- the socket only exchanges {pid, fd} as plain
 *     data, and the receiver uses pidfd_getfd to dup the fd out of the peer's fd table (see
 *     the ds_vmm_exchange_pidfd block comment).
 *
 * Flow: each process rank binds+listens on sock_<rank> under `<dir>` and writes a ready_<rank>
 * marker; once all are ready it exchanges {pid, fd} with every peer via ds_vmm_exchange_pidfd
 * (for p>rank it acts as client connecting to sock_p; for p<rank it acts as server accepting
 * on sock_rank; the message header carries the sender's rank, so the server does not depend
 * on accept order), and the receiver pulls the peer fd with pidfd_getfd.
 *
 * Return convention is the same as the other host wrappers (cuda_ok: 1=success 0=failure; on
 * failure the driver API error details are printed).
 * ========================================================================== */

static int cu_ok(CUresult r, const char *what) {
    if (r == CUDA_SUCCESS) return 1;
    const char *name = "?";
    const char *desc = "unknown";
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &desc);
    fprintf(stderr, "ig-kernels: %s: %s (%d: %s)\n", what, name, (int)r, desc);
    return 0;
}

/* Allocation handle registry (dptr -> {allocation handle, mapped size, shareable fd}): PyTorch
 * SymmMem likewise holds the CUmemGenericAllocationHandle at create/import time and calls
 * cuMemRelease at close. Does not rely on the version-dependent
 * cuMemGetHandleForAddressRange (in CUDA 13 its signature/enums drift between versions, and a
 * 3-argument call fails to compile). The fd is the POSIX_FD handle: in the owning process it is
 * the fd exported by cuMemExportToShareableHandle, in an importing process it is the fd pulled
 * by pidfd_getfd; both are closed at close time. This lane registers at most npes (<=32)+1
 * entries per process with single-threaded access, so a fixed-size array + linear scan is
 * enough. */
#define DS_VMM_MAX_ENTRIES 64
struct DsVmmEntry { CUdeviceptr dptr; CUmemGenericAllocationHandle mem; size_t size; int fd; };
static struct DsVmmEntry ig_vmm_slots[DS_VMM_MAX_ENTRIES];
static int ig_vmm_n = 0;

static int ig_vmm_register(CUdeviceptr dptr, CUmemGenericAllocationHandle mem, size_t size, int fd) {
    if (ig_vmm_n >= DS_VMM_MAX_ENTRIES) return 0;
    ig_vmm_slots[ig_vmm_n].dptr = dptr;
    ig_vmm_slots[ig_vmm_n].mem = mem;
    ig_vmm_slots[ig_vmm_n].size = size;
    ig_vmm_slots[ig_vmm_n].fd = fd;
    ig_vmm_n++;
    return 1;
}

static int ig_vmm_lookup(CUdeviceptr dptr, CUmemGenericAllocationHandle *mem, size_t *size, int *fd) {
    for (int i = 0; i < ig_vmm_n; i++) {
        if (ig_vmm_slots[i].dptr == dptr) {
            *mem = ig_vmm_slots[i].mem;
            *size = ig_vmm_slots[i].size;
            *fd = ig_vmm_slots[i].fd;
            return 1;
        }
    }
    return 0;
}

static void ig_vmm_erase(CUdeviceptr dptr) {
    for (int i = 0; i < ig_vmm_n; i++) {
        if (ig_vmm_slots[i].dptr == dptr) {
            ig_vmm_slots[i] = ig_vmm_slots[ig_vmm_n - 1];
            ig_vmm_n--;
            return;
        }
    }
}

static size_t ig_vmm_gran(void) {
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    prop.location.id = dev;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
        != CUDA_SUCCESS || gran == 0) {
        gran = 4096;
    }
    return gran;
}

/* Owning process: allocates `bytes` of device-resident memory, maps it on this device as an R/W
 * UVA pointer, and exports a POSIX_FD handle to `*out_fd`. `dev` is used for the allocation
 * properties; the driver API acts on the current context (caller has already done set_device).
 * Measured (20260901-224402): a FABRIC handle fails on this machine at cuMemCreate with
 * CUDA_ERROR_NOT_PERMITTED, so CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR is used instead (see
 * the block comment of this section for details). */
extern "C" int ig_vmm_alloc(int dev, uint64_t bytes, void **out_ptr, int *out_fd) {
    if (!out_ptr || !out_fd) return 0;
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t gran = ig_vmm_gran();
    size_t size = ((bytes + gran - 1) / gran) * gran;
    CUmemGenericAllocationHandle mem;
    if (!cu_ok(cuMemCreate(&mem, size, &prop, 0), "cuMemCreate")) return 0;
    CUdeviceptr dptr = 0;
    if (!cu_ok(cuMemAddressReserve(&dptr, size, 0, 0, 0), "cuMemAddressReserve")) {
        cuMemRelease(mem);
        return 0;
    }
    if (!cu_ok(cuMemMap(dptr, size, 0, mem, 0), "cuMemMap")) {
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!cu_ok(cuMemSetAccess(dptr, size, &access, 1), "cuMemSetAccess")) {
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    int fd = -1;
    if (!cu_ok(cuMemExportToShareableHandle(&fd, mem, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
               "cuMemExportToShareableHandle")) {
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    if (!ig_vmm_register(dptr, mem, size, fd)) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    *out_ptr = (void *)dptr;
    *out_fd = fd;
    return 1;
}

/* Peer process: maps the POSIX fd handle that was pulled from the owning process via
 * pidfd_getfd onto the **current device** `dev` as a UVA pointer usable for direct P2P access
 * (cuMemImportFromShareableHandle + cuMemMap + cuMemSetAccess). This function takes ownership
 * of the fd: it is closed inside this function on both success and failure paths (after a
 * successful import the driver already holds a reference, consistent with PyTorch SymmMem;
 * closing the fd does not affect the mapping's lifetime).
 *
 * Note (v1.3 final, root-cause fix): for CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
 * cuMemImportFromShareableHandle's osHandle argument must be **the fd value itself**
 * ((void*)(uintptr_t)fd, matching PyTorch ExpandableSegment::fromShared's
 * (void*)(uintptr_t)myfd), not the address of the fd variable. Previously passing &fd (an int*
 * stack address) left the driver unable to resolve the handle and it always reported
 * CUDA_ERROR_UNKNOWN (999), regardless of the fd passing mechanism (SCM_RIGHTS and
 * pidfd_getfd both hit the same bug). */
extern "C" int ig_vmm_open_fd(int dev, int fd, uint64_t bytes, void **out_ptr) {
    if (fd < 0 || !out_ptr) return 0;
    CUmemGenericAllocationHandle mem;
    if (!cu_ok(cuMemImportFromShareableHandle(&mem, (void *)(uintptr_t)fd,
                                              CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
               "cuMemImportFromShareableHandle")) {
        close(fd);
        return 0;
    }
    size_t gran = ig_vmm_gran();
    size_t size = ((bytes + gran - 1) / gran) * gran;
    CUdeviceptr dptr = 0;
    if (!cu_ok(cuMemAddressReserve(&dptr, size, 0, 0, 0), "cuMemAddressReserve")) {
        close(fd);
        cuMemRelease(mem);
        return 0;
    }
    if (!cu_ok(cuMemMap(dptr, size, 0, mem, 0), "cuMemMap")) {
        close(fd);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!cu_ok(cuMemSetAccess(dptr, size, &access, 1), "cuMemSetAccess")) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    if (!ig_vmm_register(dptr, mem, size, -1)) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return 0;
    }
    close(fd); // import done; this process no longer needs the original fd
    *out_ptr = (void *)dptr;
    return 1;
}

/* Close one VMM mapping: fetch the allocation handle from the registry -> cuMemUnmap ->
 * cuMemAddressFree -> cuMemRelease (must be in the current device context) -> close the
 * registered owned shareable fd. bytes is only a consistency check; the mapped size comes from
 * the registry. */
extern "C" int ig_vmm_close(void *ptr, uint64_t bytes) {
    if (!ptr) return 0;
    CUdeviceptr dptr = (CUdeviceptr)ptr;
    CUmemGenericAllocationHandle mem;
    size_t size = 0;
    int fd = -1;
    if (!ig_vmm_lookup(dptr, &mem, &size, &fd)) return 0; // unregistered mapping (unknown/already closed)
    (void)bytes;
    if (!cu_ok(cuMemUnmap(dptr, size), "cuMemUnmap")) return 0;
    if (!cu_ok(cuMemAddressFree(dptr, size), "cuMemAddressFree")) return 0;
    cu_ok(cuMemRelease(mem), "cuMemRelease");
    if (fd >= 0) close(fd);
    ig_vmm_erase(dptr);
    return 1;
}

/* ============================================================================
 * POSIX_FD handle all-to-all exchange (pidfd_getfd approach, Linux 5.6+).
 *
 * An fd is a process-local resource and cannot be serialized into a byte blob and written to a
 * file like FABRIC/cudaIpcMemHandle_t. v1.1 passed the fd directly via unix socket +
 * SCM_RIGHTS, and the peer's cuMemImportFromShareableHandle was measured to return
 * CUDA_ERROR_UNKNOWN (all 8 processes failed). Compare the IPC
 * import of PyTorch CUDACachingAllocator::ExpandableSegment (c10/cuda/CUDACachingAllocator.cpp):
 * the exporting process writes {pid, fd} into the IPC data area, and the importing process
 * uses syscall(SYS_pidfd_open, pid) + syscall(SYS_pidfd_getfd, pidfd, fd) to dup the fd out of
 * the peer's fd table, then calls cuMemImportFromShareableHandle -- no SCM_RIGHTS. This
 * implementation follows that approach (v1.2 final).
 *
 * pidfd_getfd requires the caller to have ptrace access to the target process
 * (PTRACE_MODE_ATTACH_REALCREDS). Sibling processes launched by mpirun do not satisfy this by
 * default (yama.ptrace_scope=1 only allows parent/child or explicit opt-in), so each process
 * first calls prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY) at this function's entry to declare
 * that any process may pull its fds (EPERM/EACCES means rejection by yama/container security
 * policy; the error hint follows PyTorch).
 *
 * Flow: each process rank, under `<dir>`:
 *   1) bind+listen on sock_<rank>, write a ready_<rank> marker;
 *   2) poll until all ready_* are present (60s timeout, a fallback for peers exiting early);
 *   3) all-to-all exchange: for p>rank act as client connecting to sock_p (send
 *      {own_pid, own_fd}, receive the peer's); for p<rank act as server accepting on
 *      sock_rank one by one (receive the peer's, send back our own); the message header
 *      carries the sender's rank, so the server side does not depend on accept order;
 *   4) the receiver calls pidfd_getfd(pid, fd) to dup the fd out of the peer's fd table and
 *      writes it to out_fds[p].
 * out_fds[p] (p!=rank) is this process's dup of the peer fd, out_fds[rank]=own_fd.
 * Host code only (host section), safe for mixed C++/CUDA compilation.
 * ========================================================================== */

/* pidfd_open/pidfd_getfd syscall numbers (434/438 on both x86-64 and aarch64); old libc
 * headers may not define the SYS_* macros, so provide a fallback here. */
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif

static int64_t ds_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* pidfd_getfd: using the peer pid + the peer's fd number as credentials, dup the peer fd into
 * this process (Linux 5.6+). The caller must have ptrace access to the target process (see the
 * PR_SET_PTRACER opt-in in the block comment above). Returns the dup'ed fd; on failure returns
 * -1 and prints an error (ENOSYS = kernel too old, EPERM|EACCES = security policy). */
static int ds_vmm_pidfd_getfd(pid_t pid, int fd) {
    int pidfd = (int)syscall(SYS_pidfd_open, (pid_t)pid, 0);
    if (pidfd < 0) {
        fprintf(stderr, "ig-kernels: pidfd_open(%d): %s\n", (int)pid, strerror(errno));
        return -1;
    }
    int myfd = (int)syscall(SYS_pidfd_getfd, pidfd, fd, 0);
    int err = errno;
    close(pidfd);
    if (myfd < 0) {
        fprintf(stderr, "ig-kernels: pidfd_getfd(pid=%d fd=%d): %s\n", (int)pid, fd, strerror(err));
        return -1;
    }
    return myfd;
}

/* Send one {rank, pid, fd} message over a unix socket (plain data, not SCM_RIGHTS; loops until
 * fully sent). Returns 1 on success. */
static int ds_vmm_send_pidfd(int sock, int rank, pid_t pid, int fd) {
    struct { int rank; pid_t pid; int fd; } msg;
    msg.rank = rank;
    msg.pid = pid;
    msg.fd = fd;
    const char *buf = (const char *)&msg;
    size_t left = sizeof(msg);
    while (left > 0) {
        ssize_t n = send(sock, buf, left, 0);
        if (n <= 0) return 0;
        buf += n;
        left -= (size_t)n;
    }
    return 1;
}

/* Receive one {rank, pid, fd} message from a unix socket (loops until fully read). Returns 1
 * on success. */
static int ds_vmm_recv_pidfd(int sock, int *rank_out, pid_t *pid_out, int *fd_out) {
    struct { int rank; pid_t pid; int fd; } msg;
    ssize_t got = 0;
    while (got < (ssize_t)sizeof(msg)) {
        ssize_t n = recv(sock, (char *)&msg + got, sizeof(msg) - (size_t)got, 0);
        if (n <= 0) return 0;
        got += n;
    }
    *rank_out = msg.rank;
    *pid_out = msg.pid;
    *fd_out = msg.fd;
    return 1;
}

extern "C" int ds_vmm_exchange_pidfd(int rank, int npes, const char *dir, pid_t own_pid, int own_fd, int *out_fds) {
    if (!dir || !out_fds || npes <= 0 || npes > 32) return 0;
    if (rank < 0 || rank >= npes) return 0;
    for (int i = 0; i < npes; i++) out_fds[i] = -1;
    out_fds[rank] = own_fd;

    /* pidfd_getfd needs ptrace access to the target process: sibling processes are rejected by
     * yama.ptrace_scope by default, so this process opts in to allow any process to pull its
     * fds (see the block comment). */
#ifdef PR_SET_PTRACER
    (void)prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif

    /* Map the (possibly very long) rendezvous dir to a fixed short /tmp path
     * before touching sun_path: a bare "<dir>/sock_<rank>" overflows the 108 B
     * sun_path and silently drops the rank suffix, so all ranks rendezvous on
     * one socket (P0 world8 hang, a measured run). Fail loud if the
     * mapped path still does not fit. Mirrors DeepEP A1 short_sock_dir. */
    char sdir[64];
    if (!ds_vmm_short_sock_dir(dir, sdir, sizeof(sdir))) return 0;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (!ds_vmm_sock_path(sdir, rank, addr.sun_path, sizeof(addr.sun_path))) return 0;
    // Clean up leftovers from a previous run (none expected in a mktemp dir; defensive).
    unlink(addr.sun_path);

    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) return 0;
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(lfd);
        unlink(addr.sun_path);
        return 0;
    }
    if (listen(lfd, npes) != 0) {
        close(lfd);
        unlink(addr.sun_path);
        return 0;
    }

    char ready[512];
    snprintf(ready, sizeof(ready), "%s/ready_%d", dir, rank);
    int rf = open(ready, O_CREAT | O_WRONLY, 0600);
    if (rf >= 0) close(rf);

    int64_t deadline = ds_now_ms() + 60000;
    int all_ready = 0;
    while (ds_now_ms() < deadline) {
        all_ready = 1;
        for (int p = 0; p < npes; p++) {
            char rp[512];
            snprintf(rp, sizeof(rp), "%s/ready_%d", dir, p);
            struct stat st;
            if (stat(rp, &st) != 0) {
                all_ready = 0;
                break;
            }
        }
        if (all_ready) break;
        usleep(20000);
    }
    if (!all_ready) {
        fprintf(stderr, "ig-kernels: ds_vmm_exchange_pidfd: timed out waiting for peers to be ready (under %s, not all %d ready_* markers present)\n",
                dir, npes);
        close(lfd);
        unlink(addr.sun_path);
        return 0;
    }

    /* client role: send {own_pid, own_fd} to each server p>rank, receive the peer's {pid, fd},
     * pull it with pidfd_getfd. */
    for (int p = rank + 1; p < npes; p++) {
        struct sockaddr_un pa;
        memset(&pa, 0, sizeof(pa));
        pa.sun_family = AF_UNIX;
        if (!ds_vmm_sock_path(sdir, p, pa.sun_path, sizeof(pa.sun_path))) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        int cfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (cfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        if (connect(cfd, (struct sockaddr *)&pa, sizeof(pa)) != 0) {
            fprintf(stderr, "ig-kernels: ds_vmm_exchange_pidfd: connect sock_%d: %s\n", p, strerror(errno));
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        if (!ds_vmm_send_pidfd(cfd, rank, own_pid, own_fd)) {
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        int pr = -1;
        pid_t pp = 0;
        int pf = -1;
        if (!ds_vmm_recv_pidfd(cfd, &pr, &pp, &pf) || pr != p) {
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        close(cfd);
        if (pf < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        int myfd = ds_vmm_pidfd_getfd(pp, pf);
        if (myfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        out_fds[p] = myfd;
    }

    /* server role: accept `rank` times (peers p<rank), identify the peer by message header,
     * independent of accept order. */
    for (int p = 0; p < rank; p++) {
        int afd = accept(lfd, NULL, NULL);
        if (afd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        int pr = -1;
        pid_t pp = 0;
        int pf = -1;
        if (!ds_vmm_recv_pidfd(afd, &pr, &pp, &pf) || pr < 0 || pr >= rank) {
            close(afd);
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        if (!ds_vmm_send_pidfd(afd, rank, own_pid, own_fd)) {
            close(afd);
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        close(afd);
        if (pf < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        int myfd = ds_vmm_pidfd_getfd(pp, pf);
        if (myfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return 0;
        }
        out_fds[pr] = myfd;
    }

    close(lfd);
    unlink(addr.sun_path);
    return 1;
}

/* =========== W-ING-2/3: decode launch-count fusions (opt-in) ==============
 * `IG_ATTN_FUSE=1` (default off) arms a set of fused entries that collapse
 * part of the single-token decode launch chain, where every kernel of the
 * serial attention/FFN spine pays its own launch latency. Each fused kernel
 * reproduces the arithmetic and the per-thread accumulation order of the
 * kernels it replaces, so an armed run is bitwise identical to the legacy
 * sequence (the payload's rank-0 ids hash is the equivalence gate). With the
 * switch unset none of these entries is called and the default lane is
 * byte-for-byte unchanged. */

extern "C" int ig_q8_0_quantize(
        void *xq_dev, void *xscale_dev, const void *x_dev,
        uint32_t in_dim, uint32_t n_tok) {
    if (!xq_dev || !xscale_dev || !x_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n_tok == 0) {
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    dim3 qgrid((unsigned)blocks, n_tok, 1);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
            (int8_t *)xq_dev, (float *)xscale_dev, (const float *)x_dev,
            in_dim, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 quantize launch");
}

/* Reuse of ig_q8_0_matmul's n_tok==1 route against an xq/xscale pair an
 * earlier kernel already produced: same kernel body and same dispatch, so the
 * output is bitwise identical to ig_q8_0_matmul(..., n_tok=1). */
extern "C" int ig_q8_0_matmul_preq(
        void *out_dev, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t out_dim) {
    if (!out_dev || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || out_dim == 0) {
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_preq")) return 0;
    /* Stage-2 W5-L4/L5 (IG_GEMV_FAST, default off): see ig_q8_0_matmul's
     * n_tok==1 branch; same bitwise-identical load re-cut and the same mode
     * gate (1 = all sites, 2 = big-K sites only). */
    if (!ig_batch_invariant() && ig_gemv_fast_ok(w_dev, in_dim, out_dim, blocks)) {
        ig_gemm_log(ig_gemv_fast_label(0), 1u);
        matmul_q8_0_preq_gemv_fast_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                out_dim, blocks, 0ull, 0ull);
        return cuda_ok(cudaGetLastError(), "q8_0 matmul preq fast launch");
    }
    const bool w8v5 = (blocks & 7u) == 0u && ig_device_cc_major() < 8 && !ig_batch_invariant();
    const bool win = !w8v5 && ig_proj_geom_win(DS_PGF_WARP8);
    if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_preq")) return 0;
    if (w8v5) {
        matmul_q8_0_preq_warp8v5_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                in_dim, out_dim, blocks);
    } else if (win) {
        matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                in_dim, out_dim, blocks);
    } else {
        matmul_q8_0_preq_warp8_kernel<<<(out_dim + 7u) / 8u, 256>>>(
                (float *)out_dev, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                in_dim, out_dim, blocks);
    }
    return cuda_ok(cudaGetLastError(), "q8_0 matmul preq launch");
}

/* Stage-2 S2a (IG_BATCH_FUSE_QUANT1=1, default off): multi-row counterpart of
 * ig_q8_0_matmul_preq. `ig_q8_0_matmul_preq` is the n_tok == 1 warp8 route
 * only; the batch lane runs its projections at t == 8, so sharing one q8_0
 * activation lane across several projections needs the whole `ig_q8_0_matmul`
 * dispatch against an externally produced (xq, xscale) pair.
 *
 * The dispatch below is the tail of ig_q8_0_matmul() with the quantization
 * launch removed and the two arena pointers passed in: same branch order, same
 * kernel selection, same launch geometry. Every consumer therefore runs the
 * kernel it would have run unarmed against the bytes it would have derived
 * itself, i.e. the output is bitwise identical to
 *   ig_q8_0_quantize(xq, xscale, x) ; ig_q8_0_matmul(out, w, x)
 * (ig_q8_0_quantize issues the very launch ig_q8_0_matmul issues internally).
 *
 * Scope: n_tok <= 8. n_tok >= 16 takes the MMA + stream-K split path, whose
 * k-split count and partial buffer are a per-call function of the shape; that
 * lane is out of this arm's envelope, so the entry REFUSES it instead of
 * guessing (the Rust wrapper turns the refusal into a loud error). Keep the
 * branch order in sync with ig_q8_0_matmul. */
/* IG_ATTN_AUX_STREAM=1 (default off): the launch stream comes from the
 * thread-local redirect (ig_launch_stream(), top of this TU), so the engine
 * can issue this whole dispatch on the auxiliary stream. With no redirect
 * armed the handle is the per-thread default stream the bare <<<>>> launch
 * configurations below used to compile to, i.e. the unarmed command stream is
 * unchanged. The n_tok >= 16 refusal and every branch are untouched. */
extern "C" int ig_q8_0_matmul_preqn(
        void *out_dev, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t out_dim,
        uint32_t n_tok) {
    if (!out_dev || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || out_dim == 0 || n_tok == 0) {
        return 0;
    }
    if (n_tok >= 16u) return 0; /* MMA/split-K lane: outside this arm */
    if (ig_proj_geom_refuse("ig_q8_0_matmul_preqn")) return 0;
    const uint64_t blocks = in_dim / 32u;
    if (n_tok >= 2u && (ig_t2_warp8() || ig_batch_invariant())) {
        ig_gemm_log(ig_batch_invariant() ? "q8_0/BI_warp8_pertoken" : "q8_0/warp8_per_token", n_tok);
        const bool win = ig_proj_geom_win(DS_PGF_WARP8);
        if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_preqn/per_token")) return 0;
        for (uint32_t tk = 0; tk < n_tok; tk++) {
            if (win)
                matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                        (float *)out_dev + (uint64_t)tk * out_dim,
                        (const unsigned char *)w_dev,
                        (const int8_t *)xq_dev + (uint64_t)tk * blocks * 32,
                        (const float *)xscale_dev + (uint64_t)tk * blocks,
                        in_dim, out_dim, blocks);
            else
                matmul_q8_0_preq_warp8_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                        (float *)out_dev + (uint64_t)tk * out_dim,
                        (const unsigned char *)w_dev,
                        (const int8_t *)xq_dev + (uint64_t)tk * blocks * 32,
                        (const float *)xscale_dev + (uint64_t)tk * blocks,
                        in_dim, out_dim, blocks);
        }
    } else if (n_tok == 1u) {
        ig_gemm_log(ig_batch_invariant() ? "q8_0/BI_warp8_pertoken"
                    : ((blocks & 7u) == 0u && ig_device_cc_major() < 8 ? "q8_0/warp8v5" : "q8_0/warp8"), n_tok);
        const bool w8v5 = (blocks & 7u) == 0u && ig_device_cc_major() < 8 && !ig_batch_invariant();
        const bool win = !w8v5 && ig_proj_geom_win(DS_PGF_WARP8);
        if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_preqn/n_tok1")) return 0;
        if (w8v5)
            matmul_q8_0_preq_warp8v5_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                    (float *)out_dev, (const unsigned char *)w_dev,
                    (const int8_t *)xq_dev, (const float *)xscale_dev,
                    in_dim, out_dim, blocks);
        else if (win)
            matmul_q8_0_preq_warp8_win_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                    (float *)out_dev, (const unsigned char *)w_dev,
                    (const int8_t *)xq_dev, (const float *)xscale_dev,
                    in_dim, out_dim, blocks);
        else
            matmul_q8_0_preq_warp8_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                    (float *)out_dev, (const unsigned char *)w_dev,
                    (const int8_t *)xq_dev, (const float *)xscale_dev,
                    in_dim, out_dim, blocks);
    } else if (n_tok == 2u && (blocks & 7u) == 0u) {
        ig_gemm_log("q8_0/warp8v7b", n_tok);
        matmul_q8_0_preq_warp8v7b_kernel<<<(out_dim + 7u) / 8u, 256, 0, ig_launch_stream()>>>(
                (float *)out_dev, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                out_dim, blocks);
    } else {
        ig_gemm_log("q8_0/tiled", n_tok);
        dim3 grid((unsigned)((out_dim + 7u) / 8u),
                  (unsigned)((n_tok + DS_Q8_TILE_TOK - 1u) / DS_Q8_TILE_TOK), 1);
        matmul_q8_0_preq_tiled_tmpl_kernel<false><<<grid, 256, 0, ig_launch_stream()>>>(
                (float *)out_dev, nullptr, 0u, (const unsigned char *)w_dev,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                out_dim, n_tok, blocks);
    }
    return cuda_ok(cudaGetLastError(), "q8_0 matmul preqn launch");
}

/* Stage-2 W4 (IG_HEAD_CUT2=1, default off): one warp per output row, and the
 * row's 34-byte q8_0 block is loaded ONCE and dotted against every one of the
 * TOK activations.
 *
 * Why: `matmul_q8_0_preqn`'s tiled body stages each warp's slab in shared
 * memory and then reads the weight bytes back with 32 LDS.U8 per token. An
 * R-token decode head therefore pays R x the byte-granular shared traffic per
 * weight byte (R = 8 on the short cell's batch lane), and the q8_0 head GEMM
 * measures ~2.08 ms/step at 529 MB of weights, i.e. it behaves like the old
 * 8 x per-sequence GEMV even though it reads the weights once. This entry
 * keeps the tiled body's per-row arithmetic but holds the block in registers:
 * 9 aligned 4-byte words for the aligned-window form (the same funnel-shift
 * reconstruction as `dot_i8x32_dp4a_win`, integer-exact), or 8 unaligned
 * 4-byte groups when the window mode is off.
 *
 * Bitwise contract: the tiled body computes, per lane and per 32-block slab,
 * `a = half*xscale*dot` followed by `acc += a`; ptxas contracts that into
 * FMUL(half, xscale) ; FFMA(., dot, +0) ; FADD(acc, .) -- both products are
 * rounded before the accumulation. The explicit __fmul_rn / __fmaf_rn /
 * __fadd_rn below reproduce exactly those three roundings (CUDA never merges
 * the _rn intrinsics into one FMA), so this kernel must produce the same
 * f32 bits as `matmul_q8_0_preqn` at the same shape. The q8_0 kernel selftest
 * (`q8_0_preq8_selftest_one`) checks that bitwise on device.
 *
 * The entry refuses n_tok outside 3..=8: n_tok == 1 is the warp8 GEMV (already
 * one weight read), n_tok == 2 is the warp8v7b kernel whose reduction order
 * differs, and n_tok >= 16 is the MMA/split-K lane -- none are this arm.
 *
 * Stage-2 W3b (IG_NMERGE_T8_PREQ, default off): SEG2 == true is the N-merged
 * twin of the W3 SEG2 epilogue. `w` is the same load-time concatenation of two
 * same-K q8_0 matrices (`[n0 + n1, in_dim]`, whole rows memcpy'd, no repack),
 * the body below is the SAME statements (so the per-element arithmetic and the
 * warp reduction tree are unchanged), and the epilogue writes row r < n0 to
 * out0[t * n0 + r] and the rest to out1[t * n1 + (r - n0)] -- the exact
 * offsets the two separate per-segment launches wrote. One warp per row still
 * loads the 34-byte weight block ONCE and dots it against all TOK activation
 * rows, so the merged launch replaces the two separate `preqn` launches with
 * per-output-element bitwise identity. SEG2 == false is the shipped W4 kernel
 * (the head path passes nullptr / 0 placeholders). */
template <int TOK, bool WIN, bool SEG2>
__global__ static void matmul_q8_0_preq8_kernel(
        float *out0, float *out1, uint32_t n0, const unsigned char *w,
        const int8_t *xq, const float *xscale, uint64_t out_dim,
        uint64_t blocks) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row = (uint64_t)blockIdx.x * 8u + warp;
    if (row >= out_dim) return;
    const unsigned char *wr = w + row * blocks * 34u;
    const int8_t *row_end = (const int8_t *)(wr + blocks * 34u);
    float acc[TOK];
#pragma unroll
    for (int t = 0; t < TOK; t++) acc[t] = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const unsigned char *blk = wr + b * 34u;
        const int8_t *qs = (const int8_t *)(blk + 2u);
        const __half scale = *(const __half *)blk;
        uint32_t wq[8];
        uint32_t hi7 = 0u;
        uint32_t sh = 0u;
        if constexpr (WIN) {
            const uintptr_t u = (uintptr_t)qs;
            const uint32_t *w32 = (const uint32_t *)(u & ~(uintptr_t)3u);
            sh = (uint32_t)((u & 3u) << 3);
#pragma unroll
            for (int k = 0; k < 8; k++) wq[k] = __ldg(w32 + k);
            const unsigned short *h8 = (const unsigned short *)(w32 + 8u);
            const unsigned short *hclamp = (const unsigned short *)(row_end - 2u);
            const bool h8_ok = ((const char *)h8 + 2u) <= (const char *)row_end;
            hi7 = (uint32_t)__ldg(h8_ok ? h8 : hclamp);
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                wq[k] = (uint32_t)load_i8x4_i32_unaligned(qs + 4 * k);
            }
        }
#pragma unroll
        for (int t = 0; t < TOK; t++) {
            const int8_t *xt = xq + (uint64_t)t * blocks * 32u + b * 32u;
            /* Two 16-byte vector loads instead of eight 4-byte ones: the
             * lane -> block mapping (lane L owns block L) makes every 4-byte
             * load span 8 cache lines, so the 8 scalar loads would touch the
             * same 8 lines eight times. The two uint4 words are the same 32
             * bytes in the same order, so the dp4a chain below is unchanged. */
            const uint4 a0 = __ldg((const uint4 *)xt);
            const uint4 a1 = __ldg((const uint4 *)(xt + 16u));
            const uint32_t xw[8] = {a0.x, a0.y, a0.z, a0.w,
                                    a1.x, a1.y, a1.z, a1.w};
            int32_t dot = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int32_t op;
                if constexpr (WIN) {
                    const uint32_t hi = (k == 7) ? hi7 : wq[k + 1];
                    op = (int32_t)__funnelshift_r(wq[k], hi, sh);
                } else {
                    op = (int32_t)wq[k];
                }
                dot = __dp4a(op, (int32_t)xw[k], dot);
            }
            const float xs = __ldg(xscale + (uint64_t)t * blocks + b);
            const float p = __fmul_rn(__half2float(scale), xs);
            const float term = __fmaf_rn(p, (float)dot, 0.0f);
            acc[t] = __fadd_rn(acc[t], term);
        }
    }
#pragma unroll
    for (int t = 0; t < TOK; t++) {
        const float v = warp_sum_f32(acc[t]);
        if (lane == 0u) {
            if constexpr (SEG2) {
                if (row < n0) out0[(uint64_t)t * n0 + row] = v;
                else out1[(uint64_t)t * (out_dim - n0) + (row - n0)] = v;
            } else {
                out0[(uint64_t)t * out_dim + row] = v;
            }
        }
    }
}

template <bool WIN, bool SEG2>
static void matmul_q8_0_preq8_launch(
        int n_tok, dim3 grid, float *out0, float *out1, uint32_t n0,
        const unsigned char *w, const int8_t *xq, const float *xscale,
        uint64_t out_dim, uint64_t blocks) {
    switch (n_tok) {
        case 3: matmul_q8_0_preq8_kernel<3, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        case 4: matmul_q8_0_preq8_kernel<4, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        case 5: matmul_q8_0_preq8_kernel<5, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        case 6: matmul_q8_0_preq8_kernel<6, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        case 7: matmul_q8_0_preq8_kernel<7, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        case 8: matmul_q8_0_preq8_kernel<8, WIN, SEG2><<<grid, 256>>>(out0, out1, n0, w, xq, xscale, out_dim, blocks); break;
        default: break;
    }
}

extern "C" int ig_q8_0_matmul_preq8(
        void *out_dev, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t out_dim,
        uint32_t n_tok) {
    if (!out_dev || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || out_dim == 0 || n_tok < 3u || n_tok > 8u) {
        return 0;
    }
    if (ig_proj_geom_refuse("ig_q8_0_matmul_preq8")) return 0;
    /* The activation block is read with two 16-byte vector loads. Refuse a
     * base that cannot support them (loud, no silent misaligned access). */
    if (((uintptr_t)xq_dev & 15u) != 0u) {
        fprintf(stderr,
                "ds: IG_HEAD_CUT2 q8_0/preq8 refused: xq base %p not 16-byte aligned\n",
                xq_dev);
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    const bool win = ig_proj_geom_win(DS_PGF_WARP8);
    if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_preq8")) return 0;
    ig_gemm_log("q8_0/preq8", n_tok);
    const dim3 grid((unsigned)((out_dim + 7u) / 8u), 1u, 1u);
    if (win) {
        matmul_q8_0_preq8_launch<true, false>(
                (int)n_tok, grid, (float *)out_dev, nullptr, 0u,
                (const unsigned char *)w_dev, (const int8_t *)xq_dev,
                (const float *)xscale_dev, out_dim, blocks);
    } else {
        matmul_q8_0_preq8_launch<false, false>(
                (int)n_tok, grid, (float *)out_dev, nullptr, 0u,
                (const unsigned char *)w_dev, (const int8_t *)xq_dev,
                (const float *)xscale_dev, out_dim, blocks);
    }
    /* Distinct from the precondition refusal (0): a failed launch must be
     * reported to the caller as an error, never silently replaced by the
     * shipped launch after the buffer was already half written. */
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 matmul preq8 launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* Stage-2 W4: bitwise gate for the one-weight-read M=3..=8 head GEMM against
 * the shipped `matmul_q8_0_preqn` launch it replaces. Both consume the same
 * q8_0 activation lane, so any difference is the GEMM body's rounding or
 * reduction order. Bit comparison (memcmp), not an epsilon: this arm's
 * contract is bitwise identity. */
static int q8_0_preq8_selftest_one(uint32_t in_dim, uint32_t n_tok, uint32_t out_dim) {
    const uint32_t blocks = in_dim / 32u;
    q8_0_block *w = (q8_0_block *)malloc((uint64_t)out_dim * blocks * sizeof(*w));
    float *x = (float *)malloc((uint64_t)n_tok * in_dim * sizeof(float));
    float *ref = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    float *got = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    if (!w || !x || !ref || !got) {
        free(w); free(x); free(ref); free(got);
        fprintf(stderr, "q8_0-preq8-selftest in_dim=%u n_tok=%u out_dim=%u: FAIL alloc\n",
                in_dim, n_tok, out_dim);
        return 0;
    }
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();
    for (uint32_t r = 0; r < out_dim; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            float amax = 0.0f, vals[32];
            for (int i = 0; i < 32; i++) {
                vals[i] = gqa_test_randf();
                const float a = fabsf(vals[i]);
                if (a > amax) amax = a;
            }
            const float scale = amax / 127.0f;
            q8_0_block *blk = &w[(uint64_t)r * blocks + b];
            blk->scale_f16 = f32_to_f16_bits(scale);
            for (int i = 0; i < 32; i++) {
                int qi = scale > 0.0f ? (int)lrintf(vals[i] / scale) : 0;
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                blk->q[i] = (int8_t)qi;
            }
        }
    }
    void *w_dev = NULL, *x_dev = NULL, *xq_dev = NULL, *xs_dev = NULL;
    void *ref_dev = NULL, *got_dev = NULL;
    const uint64_t w_bytes = (uint64_t)out_dim * blocks * sizeof(*w);
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "preq8 w alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "preq8 x alloc") &&
             cuda_ok(cudaMalloc(&xq_dev, (uint64_t)n_tok * in_dim), "preq8 xq alloc") &&
             cuda_ok(cudaMalloc(&xs_dev, (uint64_t)n_tok * blocks * sizeof(float)),
                     "preq8 xs alloc") &&
             cuda_ok(cudaMalloc(&ref_dev, o_bytes), "preq8 ref alloc") &&
             cuda_ok(cudaMalloc(&got_dev, o_bytes), "preq8 got alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "preq8 w h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "preq8 x h2d") &&
             ig_q8_0_quantize(xq_dev, xs_dev, x_dev, in_dim, n_tok) &&
             ig_q8_0_matmul_preqn(ref_dev, w_dev, xq_dev, xs_dev, in_dim, out_dim, n_tok) &&
             ig_q8_0_matmul_preq8(got_dev, w_dev, xq_dev, xs_dev, in_dim, out_dim, n_tok) == 1 &&
             cuda_ok(cudaDeviceSynchronize(), "preq8 sync") &&
             cuda_ok(cudaMemcpy(ref, ref_dev, o_bytes, cudaMemcpyDeviceToHost), "preq8 ref d2h") &&
             cuda_ok(cudaMemcpy(got, got_dev, o_bytes, cudaMemcpyDeviceToHost), "preq8 got d2h");
    int bit_ok = ok && memcmp(ref, got, o_bytes) == 0;
    int64_t first = -1;
    if (ok && !bit_ok) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            uint32_t a, b;
            memcpy(&a, &ref[i], 4);
            memcpy(&b, &got[i], 4);
            if (a != b) { first = (int64_t)i; break; }
        }
    }
    fprintf(stderr,
            "q8_0-preq8-selftest in_dim=%u n_tok=%u out_dim=%u: %s",
            in_dim, n_tok, out_dim, bit_ok ? "PASS (bitwise)" : "FAIL");
    if (first >= 0) fprintf(stderr, " first_diff=%lld", (long long)first);
    fprintf(stderr, "\n");
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (xq_dev) cudaFree(xq_dev);
    if (xs_dev) cudaFree(xs_dev);
    if (ref_dev) cudaFree(ref_dev);
    if (got_dev) cudaFree(got_dev);
    free(w); free(x); free(ref); free(got);
    return bit_ok;
}

/* Decode lever B, site lm_head: the repacked (qs | scale) split-plane head GEMM
 * with the multi-stage cp.async load path (IG_HEAD_PREQ8_REPACK=1, default off)
 * and its device gate. See the header of the included file. */
#include "q8_preq8_repack.cuh"

/* Two q8_0 GEMVs sharing one xq/xscale lane in a single launch: blockIdx.y
 * selects the (weights, out) pair and the body is the warp8 kernel unchanged,
 * so every output row keeps the identical reduction order. */
__global__ static void matmul_q8_0_preq_warp8_pair_kernel(
        float *out_a, float *out_b,
        const unsigned char *w_a, const unsigned char *w_b,
        const int8_t *xq, const float *xscale,
        uint64_t out_dim, uint64_t blocks) {
    const unsigned char *w = blockIdx.y ? w_b : w_a;
    float *out = blockIdx.y ? out_b : out_a;
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const unsigned char *wr = w + row * blocks * 34;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xq + b * 32);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

/* Stage-1.4 P1 (IG_PROJ_GEOM_MT): the reference pair kernel above with the
 * aligned-window weight read. Same per-lane order and reduction tree as the
 * reference pair kernel, hence bitwise identical output. */
__global__ static void matmul_q8_0_preq_warp8_pair_win_kernel(
        float *out_a, float *out_b,
        const unsigned char *w_a, const unsigned char *w_b,
        const int8_t *xq, const float *xscale,
        uint64_t out_dim, uint64_t blocks) {
    const unsigned char *w = blockIdx.y ? w_b : w_a;
    float *out = blockIdx.y ? out_b : out_a;
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const unsigned char *wr = w + row * blocks * 34;
    const int8_t *row_end = (const int8_t *)(wr + blocks * 34u);
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a_win(qs, xq + b * 32, row_end);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

extern "C" int ig_q8_0_matmul_preq2(
        void *out_a, void *out_b, const void *w_a, const void *w_b,
        const void *xq_dev, const void *xscale_dev,
        uint32_t in_dim, uint32_t out_dim) {
    if (!out_a || !out_b || !w_a || !w_b || !xq_dev || !xscale_dev ||
        in_dim == 0 || in_dim % 32u != 0 || out_dim == 0) {
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_preq2")) return 0;
    const bool win = ig_proj_geom_win(DS_PGF_WARP8);
    if (win && (!ig_proj_geom_align_ok(w_a, "ig_q8_0_matmul_preq2/a") ||
                !ig_proj_geom_align_ok(w_b, "ig_q8_0_matmul_preq2/b"))) {
        return 0;
    }
    dim3 grid((unsigned)((out_dim + 7u) / 8u), 2u, 1u);
    if (win)
        matmul_q8_0_preq_warp8_pair_win_kernel<<<grid, 256>>>(
                (float *)out_a, (float *)out_b,
                (const unsigned char *)w_a, (const unsigned char *)w_b,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                out_dim, blocks);
    else
        matmul_q8_0_preq_warp8_pair_kernel<<<grid, 256>>>(
                (float *)out_a, (float *)out_b,
                (const unsigned char *)w_a, (const unsigned char *)w_b,
                (const int8_t *)xq_dev, (const float *)xscale_dev,
                out_dim, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 matmul preq2 launch");
}

/* Stage-2 P4e3 (IG_DENSE_NMERGE): one GEMV over an N-merged q8_0 weight
 * matrix. The loader copies the rows of two same-K projections into one
 * contiguous [n0 + n1, in_dim] buffer -- a whole q8_0 row is an integral
 * number of 34-byte blocks (`scale half | 32 int8`), so the copy is the
 * identity on every block and no repack/rescale happens. Row r of the merged
 * matrix is therefore byte-identical to row r of the first source for
 * r < n0 and to row r - n0 of the second source after that.
 *
 * The body is the reference warp8 one-row-per-warp kernel verbatim (same
 * lane->block mapping, same per-lane ascending-K order and same warp
 * reduction tree), so every output element is bitwise identical to what the
 * two separate n_tok == 1 launches produced; only the epilogue differs: it
 * writes the row to the destination buffer of the projection it came from.
 * Blocks may straddle the split (n0 is not required to be a multiple of 8);
 * the branch is per warp and every row lands in exactly one segment. */
__global__ static void matmul_q8_0_preq_warp8_seg2_kernel(
        float *out0,
        float *out1,
        uint32_t n0,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const unsigned char *wr = w + row * blocks * 34;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xq + b * 32);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        if (row < n0) out0[row] = acc;
        else out1[row - n0] = acc;
    }
}

/* The bitwise contract above is stated against the reference warp8 body. On
 * cc < 8 the separate path dispatches warp8v5 (cooperative staging), whose
 * accumulation order is not proven identical, so the merged lane refuses
 * loudly instead of drifting silently. */
static bool dense_nmerge_device_ok(const char *what) {
    const int cc = ig_device_cc_major();
    if (cc >= 8) return true;
    fprintf(stderr,
            "ig-kernels: DENSE_NMERGE_REFUSED %s: cc=%d < 8 (the merged GEMV is "
            "bitwise only against the reference warp8 body; no silent fallback)\n",
            what, cc);
    return false;
}

/* Pre-quantized variant: the caller already holds the q8_0 lane of the shared
 * input row (fused norm/quant lanes), so only the merged GEMV is issued. */
extern "C" int ig_q8_0_matmul_seg2_preq(
        void *out0, void *out1, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t n0, uint32_t n1) {
    if (!out0 || !out1 || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2_preq")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    ig_gemm_log("q8_0/nmerge_preq", 1);
    matmul_q8_0_preq_warp8_seg2_kernel<<<(unsigned)((out_dim + 7u) / 8u), 256>>>(
            (float *)out0, (float *)out1, n0, (const unsigned char *)w_dev,
            (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 seg2 preq launch");
}

/* f32-activation variant: quantizes the single input row exactly like
 * ig_q8_0_matmul's n_tok == 1 route (same quantize kernel, same scratch lane)
 * and then issues the merged GEMV -- one quantize launch for the whole group
 * instead of one per projection. */
extern "C" int ig_q8_0_matmul_seg2(
        void *out0, void *out1, const void *w_dev, const void *x_dev,
        uint32_t in_dim, uint32_t n0, uint32_t n1) {
    if (!out0 || !out1 || !w_dev || !x_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t xq_bytes = blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    const uint64_t xscale_bytes = blocks * sizeof(float);
    void *tmp = preq_scratch(scale_off + xscale_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    dim3 qgrid((unsigned)blocks, 1u, 1u);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
            xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 seg2 prequant launch")) return 0;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    ig_gemm_log("q8_0/nmerge", 1);
    matmul_q8_0_preq_warp8_seg2_kernel<<<(unsigned)((out_dim + 7u) / 8u), 256>>>(
            (float *)out0, (float *)out1, n0, (const unsigned char *)w_dev,
            xq, xscale, out_dim, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 seg2 launch");
}

/* Stage-2 round-5 D5 step 1 (`IG_DENSE_T1_SEG2=1`, default OFF): merge the two
 * t == 1 dense calls that consume the SAME activation row (the compressor's
 * fused kv|score projection and the indexer kv_w|gate_w pair on the CSA
 * layers), so the fixed per-call cost (one activation-quantize launch plus one
 * GEMV launch, ~10.25 us measured for every latency-bound site) is paid once
 * instead of twice.
 *
 * Why two weight matrices instead of the E3 merged layout: the two calls
 * own separate buffers (`comp.fused_w`, already a load-time [2*width, n_embd]
 * concatenation, and `nm.idx_kv_sc`, the E3 load-time [2*width_idx, n_embd]
 * concatenation). This entry therefore generalizes the E3 seg2 epilogue to
 * three destination segments over two weight bases:
 *
 *   segment 0: w0 rows [0, n0)          -> out0
 *   segment 1: w1 rows [0, n1)          -> out1
 *   segment 2: w1 rows [n1, n1 + n2)    -> out2
 *
 * Every row is still one warp, the body is the reference warp8 one-row-per-warp
 * kernel verbatim (same lane->block mapping, same per-lane ascending-K order,
 * same `warp_sum_f32` tree, integer dp4a dots), and a row's weight bytes are
 * exactly the bytes its own projection reads today (the merged buffers are
 * whole-row memcpy products), so every output element is bitwise identical to
 * the two separate launches it replaces. Scheduling does not change: the
 * caller issues this launch at the first call site and writes the second
 * call's buffers early, and nothing between the two sites reads them.
 *
 * Scope is deliberately narrow and loud:
 *   * n_tok != 1 is REFUSED (the t == 1 serial lane only; prefill and the
 *     batch lane keep both separate launches, never clamped);
 *   * cc < 8 is refused by dense_nmerge_device_ok (the separate path would be
 *     warp8v5, whose accumulation order is not proven identical);
 *   * in_dim % 32 != 0, in_dim > DS_T1_SEG2_MAX_BLOCKS * 32, a zero segment or
 *     a null pointer are refused.
 * On refusal the caller keeps the separate launches (the Rust gate logs it). */
#define DS_T1_SEG2_MAX_BLOCKS 256u /* in_dim <= 8192: the t == 1 lane K ceiling */

static bool dense_t1_seg2_scope_ok(const char *what, uint32_t n_tok) {
    if (n_tok == 1u) return true;
    fprintf(stderr,
            "ig-kernels: DENSE_T1_SEG2_REFUSED %s: n_tok=%u != 1 (the merged "
            "pair is the single-row lane only; the caller keeps both separate "
            "launches; no clamping)\n",
            what, n_tok);
    return false;
}

static bool dense_t1_seg2_geom_ok(const char *what, uint32_t in_dim,
                                  uint32_t n0, uint32_t n1, uint32_t n2) {
    const uint64_t blocks = in_dim / 32u;
    if (in_dim == 0 || in_dim % 32u != 0 || n0 == 0 || n1 == 0 || n2 == 0 ||
        blocks > DS_T1_SEG2_MAX_BLOCKS) {
        fprintf(stderr,
                "ig-kernels: DENSE_T1_SEG2_REFUSED %s: outside the shape "
                "envelope (in_dim=%u n0=%u n1=%u n2=%u; blocks in 1..%u, "
                "n0/n1/n2 non-zero)\n",
                what, in_dim, n0, n1, n2, (unsigned)DS_T1_SEG2_MAX_BLOCKS);
        return false;
    }
    return true;
}

__global__ static void matmul_q8_0_preq_warp8_seg3_kernel(
        float *out0,
        float *out1,
        float *out2,
        uint32_t n0,
        uint32_t n1,
        const unsigned char *w0,
        const unsigned char *w1,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t blocks) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= out_dim) return;
    const unsigned char *wr;
    if (row < n0) wr = w0 + row * blocks * 34;
    else wr = w1 + (row - n0) * blocks * 34;
    float acc = 0.0f;
    for (uint64_t b = lane; b < blocks; b += 32u) {
        const __half *scale_h = (const __half *)(wr + b * 34);
        const int8_t *qs = (const int8_t *)(wr + b * 34 + 2);
        int dot = dot_i8x32_dp4a(qs, xq + b * 32);
        acc += __half2float(*scale_h) * xscale[b] * (float)dot;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        if (row < n0) out0[row] = acc;
        else if (row < n0 + n1) out1[row - n0] = acc;
        else out2[row - n0 - n1] = acc;
    }
}

/* Pre-quantized entry: `xq`/`xscale` hold the q8_0 lane of the shared single
 * activation row (the fused norm/quant lanes produce it), so the merged pair
 * costs exactly ONE launch. Returns 1 on a launch, 0 on a scope/shape refusal
 * (the caller keeps both separate launches), -1 on a failed launch (never a
 * silent replacement after a half-written output). */
extern "C" int ig_q8_0_matmul_seg3_t1_preq(
        void *out0, void *out1, void *out2,
        const void *w0_dev, const void *w1_dev,
        const void *xq_dev, const void *xscale_dev,
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n2,
        uint32_t n_tok) {
    if (!out0 || !out1 || !out2 || !w0_dev || !w1_dev || !xq_dev ||
        !xscale_dev) {
        return 0;
    }
    if (!dense_t1_seg2_scope_ok("ig_q8_0_matmul_seg3_t1_preq", n_tok)) return 0;
    if (!dense_t1_seg2_geom_ok("ig_q8_0_matmul_seg3_t1_preq", in_dim, n0, n1, n2)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg3_t1_preq")) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_seg3_t1_preq")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1 + (uint64_t)n2;
    ig_gemm_log("q8_0/t1_seg2_merge_preq", 1);
    matmul_q8_0_preq_warp8_seg3_kernel<<<(unsigned)((out_dim + 7u) / 8u), 256>>>(
            (float *)out0, (float *)out1, (float *)out2, n0, n1,
            (const unsigned char *)w0_dev, (const unsigned char *)w1_dev,
            (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 t1 seg3 preq launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* f32-activation twin: quantizes the single activation row exactly like
 * `ig_q8_0_matmul`'s n_tok == 1 route (same quantize kernel, same scratch
 * lane) and then issues the merged GEMV -- one quantize launch for the whole
 * group instead of one per call. */
extern "C" int ig_q8_0_matmul_seg3_t1(
        void *out0, void *out1, void *out2,
        const void *w0_dev, const void *w1_dev,
        const void *x_dev,
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n2,
        uint32_t n_tok) {
    if (!out0 || !out1 || !out2 || !w0_dev || !w1_dev || !x_dev) return 0;
    if (!dense_t1_seg2_scope_ok("ig_q8_0_matmul_seg3_t1", n_tok)) return 0;
    if (!dense_t1_seg2_geom_ok("ig_q8_0_matmul_seg3_t1", in_dim, n0, n1, n2)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg3_t1")) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_seg3_t1")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t xq_bytes = blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    const uint64_t xscale_bytes = blocks * sizeof(float);
    void *tmp = preq_scratch(scale_off + xscale_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    dim3 qgrid((unsigned)blocks, 1u, 1u);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
            xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 t1 seg3 prequant launch")) return 0;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1 + (uint64_t)n2;
    ig_gemm_log("q8_0/t1_seg2_merge", 1);
    matmul_q8_0_preq_warp8_seg3_kernel<<<(unsigned)((out_dim + 7u) / 8u), 256>>>(
            (float *)out0, (float *)out1, (float *)out2, n0, n1,
            (const unsigned char *)w0_dev, (const unsigned char *)w1_dev,
            xq, xscale, out_dim, blocks);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 t1 seg3 launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* Stage-2 W3 (IG_NMERGE_T8, default OFF): the t > 1 twin of the two entries
 * above. At t in 2..=16 the batch lane's dense projections run the 16-token
 * tiled q8_0 kernel; the merged entry runs the SAME tiled body over the
 * load-time merged weight matrix (concatenated output rows, no repack) and
 * splits the epilogue by segment, so one launch replaces the two separate
 * GEMMs with per-output-element identity (see the template comment above).
 *
 * The scope is deliberately narrow and loud:
 *   * n_tok outside 2..=16 is REFUSED (the t == 1 lane is the E3 seg2 entry;
 *     prefill blocks stay on the separate launches), never clamped;
 *   * cc < 8 is refused by dense_nmerge_device_ok (the separate path would be
 *     warp8v5, whose accumulation order is not proven identical);
 *   * in_dim % 32 != 0, n0/n1 == 0 are refused.
 * On refusal the caller keeps the separate launches (the Rust gate logs it). */
static bool dense_nmerge_rows_scope_ok(const char *what, uint32_t n_tok) {
    if (n_tok >= 2u && n_tok <= DS_Q8_TILE_TOK) return true;
    fprintf(stderr,
            "ig-kernels: NMERGE_T8_REFUSED %s: n_tok=%u outside 2..%u "
            "(the t==1 lane and prefill keep the separate launches; no clamping)\n",
            what, n_tok, (unsigned)DS_Q8_TILE_TOK);
    return false;
}

/* Pre-quantized twin: `xq`/`xscale` hold `n_tok` rows of the q8_0 activation
 * lane (the fused norm/quant kernels produce it), so the entry issues only the
 * merged GEMM -- no quantize launch of its own. */
extern "C" int ig_q8_0_matmul_seg2_rows_preq(
        void *out0, void *out1, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t n0, uint32_t n1,
        uint32_t n_tok) {
    if (!out0 || !out1 || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_rows_scope_ok("ig_q8_0_matmul_seg2_rows_preq", n_tok)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2_rows_preq")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    const dim3 grid((unsigned)((out_dim + 7u) / 8u),
                    (unsigned)((n_tok + DS_Q8_TILE_TOK - 1u) / DS_Q8_TILE_TOK), 1u);
    ig_gemm_log("q8_0/nmerge_rows_preq", n_tok);
    matmul_q8_0_preq_tiled_tmpl_kernel<true><<<grid, 256>>>(
            (float *)out0, (float *)out1, n0, (const unsigned char *)w_dev,
            (const int8_t *)xq_dev, (const float *)xscale_dev,
            out_dim, n_tok, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 nmerge rows preq launch");
}

/* f32-activation twin: quantizes all `n_tok` activation rows exactly like the
 * separate `ig_q8_0_matmul` route (same quantize kernel, same grid) into the
 * per-call scratch lane and then issues the merged GEMM. One quantize launch
 * and one GEMM for the whole pair instead of one of each per projection. */
extern "C" int ig_q8_0_matmul_seg2_rows(
        void *out0, void *out1, const void *w_dev, const void *x_dev,
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok) {
    if (!out0 || !out1 || !w_dev || !x_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_rows_scope_ok("ig_q8_0_matmul_seg2_rows", n_tok)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2_rows")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t xq_bytes = (uint64_t)n_tok * blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    const uint64_t xscale_bytes = (uint64_t)n_tok * blocks * sizeof(float);
    void *tmp = preq_scratch(scale_off + xscale_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    dim3 qgrid((unsigned)blocks, n_tok, 1u);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
            xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 nmerge rows prequant launch")) return 0;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    const dim3 grid((unsigned)((out_dim + 7u) / 8u),
                    (unsigned)((n_tok + DS_Q8_TILE_TOK - 1u) / DS_Q8_TILE_TOK), 1u);
    ig_gemm_log("q8_0/nmerge_rows", n_tok);
    matmul_q8_0_preq_tiled_tmpl_kernel<true><<<grid, 256>>>(
            (float *)out0, (float *)out1, n0, (const unsigned char *)w_dev,
            xq, xscale, out_dim, n_tok, blocks);
    return cuda_ok(cudaGetLastError(), "q8_0 nmerge rows launch");
}

/* Stage-2 W3b (IG_NMERGE_T8_PREQ, default OFF): the t = 3..8 N-merged pair on
 * the W4 `preq8` body instead of the legacy tiled body W3 used.
 *
 * Why: W3 measured a REGRESSION (43.99 -> 46.96 ms/step, front 17.5 -> 20.69)
 * because the merged launch's 16-token tiled body is slower than the two MMQ
 * GEMMs it replaced. W4 then showed the same arithmetic in a body that loads
 * each 34-byte weight block ONCE per warp and dots it against all TOK
 * activations (no shared-memory staging, no 8-way bank conflict), and measured
 * tail 2.324 -> 0.604 ms (-1.72) at n_tok = 8 on the 129280-row lm head. This
 * entry makes the pair merge use that body: one warp per merged output row,
 * one weight read, the same per-lane ascending-block accumulation and warp
 * reduction tree as the tiled body (explicit __fmul_rn / __fmaf_rn(+0) /
 * __fadd_rn reproduce its three roundings), and the W3 SEG2 epilogue.
 *
 * Layout and scope are E3/W3's, unchanged: the weight matrix is the load-time
 * `[n0 + n1, in_dim]` concatenation of whole q8_0 rows (no repack), the
 * epilogue writes rows below n0 to out0 and the rest to out1, and the row
 * count is 3..=8 -- t == 1 (E3 one-row entry), t == 2 (warp8v7b, different
 * reduction order) and t >= 9 (the tiled body's own wider envelope) stay on
 * the separate launches. Out-of-scope shapes are REFUSED loudly (return 0, the
 * caller keeps both separate launches), never clamped; cc < 8 is refused by
 * `dense_nmerge_device_ok`, and a failed launch returns -1 (never a silent
 * replacement after a half-written output). */
static bool dense_nmerge_rows8_scope_ok(const char *what, uint32_t n_tok) {
    if (n_tok >= 3u && n_tok <= 8u) return true;
    fprintf(stderr,
            "ig-kernels: NMERGE_T8_PREQ_REFUSED %s: n_tok=%u outside 3..8 "
            "(t==1/t==2 and prefill keep the separate launches; no clamping)\n",
            what, n_tok);
    return false;
}

/* Pre-quantized entry: `xq`/`xscale` hold the `n_tok` rows of the q8_0
 * activation lane the fused norm+quant launch already produced, so the pair
 * costs exactly ONE launch. */
extern "C" int ig_q8_0_matmul_seg2_rows8_preq(
        void *out0, void *out1, const void *w_dev, const void *xq_dev,
        const void *xscale_dev, uint32_t in_dim, uint32_t n0, uint32_t n1,
        uint32_t n_tok) {
    if (!out0 || !out1 || !w_dev || !xq_dev || !xscale_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_rows8_scope_ok("ig_q8_0_matmul_seg2_rows8_preq", n_tok)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2_rows8_preq")) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_seg2_rows8_preq")) return 0;
    /* The body reads the activation block with two 16-byte vector loads. */
    if (((uintptr_t)xq_dev & 15u) != 0u) {
        fprintf(stderr,
                "ds: NMERGE_T8_PREQ q8_0/seg2_rows8 refused: xq base %p not 16-byte aligned\n",
                xq_dev);
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    const bool win = ig_proj_geom_win(DS_PGF_WARP8);
    if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_seg2_rows8_preq")) return 0;
    ig_gemm_log("q8_0/nmerge_rows8_preq", n_tok);
    const dim3 grid((unsigned)((out_dim + 7u) / 8u), 1u, 1u);
    if (win) {
        matmul_q8_0_preq8_launch<true, true>(
                (int)n_tok, grid, (float *)out0, (float *)out1, n0,
                (const unsigned char *)w_dev, (const int8_t *)xq_dev,
                (const float *)xscale_dev, out_dim, blocks);
    } else {
        matmul_q8_0_preq8_launch<false, true>(
                (int)n_tok, grid, (float *)out0, (float *)out1, n0,
                (const unsigned char *)w_dev, (const int8_t *)xq_dev,
                (const float *)xscale_dev, out_dim, blocks);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 nmerge rows8 preq launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* f32-activation twin: quantizes all `n_tok` rows exactly like the separate
 * `ig_q8_0_matmul` route (same `quantize_q8_0_f32_kernel`, same grid) into the
 * per-call scratch lane, then issues the merged preq8 GEMM: two launches for
 * the whole pair instead of a quantize + GEMM per projection. */
extern "C" int ig_q8_0_matmul_seg2_rows8(
        void *out0, void *out1, const void *w_dev, const void *x_dev,
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok) {
    if (!out0 || !out1 || !w_dev || !x_dev || in_dim == 0 ||
        in_dim % 32u != 0 || n0 == 0 || n1 == 0) {
        return 0;
    }
    if (!dense_nmerge_rows8_scope_ok("ig_q8_0_matmul_seg2_rows8", n_tok)) return 0;
    if (!dense_nmerge_device_ok("ig_q8_0_matmul_seg2_rows8")) return 0;
    if (ig_proj_geom_refuse("ig_q8_0_matmul_seg2_rows8")) return 0;
    const bool win = ig_proj_geom_win(DS_PGF_WARP8);
    if (win && !ig_proj_geom_align_ok(w_dev, "ig_q8_0_matmul_seg2_rows8")) return 0;
    const uint64_t blocks = in_dim / 32u;
    const uint64_t xq_bytes = (uint64_t)n_tok * blocks * 32u;
    const uint64_t scale_off = (xq_bytes + 15u) & ~15ull;
    const uint64_t xscale_bytes = (uint64_t)n_tok * blocks * sizeof(float);
    void *tmp = preq_scratch(scale_off + xscale_bytes);
    if (!tmp) return 0;
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_off);
    /* The activation block is read with two 16-byte vector loads. */
    if (((uintptr_t)xq & 15u) != 0u) {
        fprintf(stderr,
                "ds: NMERGE_T8_PREQ q8_0/seg2_rows8 refused: scratch lane %p not 16-byte aligned\n",
                (void *)xq);
        return 0;
    }
    dim3 qgrid((unsigned)blocks, n_tok, 1u);
    quantize_q8_0_f32_kernel<<<qgrid, 32>>>(
            xq, xscale, (const float *)x_dev, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "q8_0 nmerge rows8 prequant launch")) return 0;
    const uint64_t out_dim = (uint64_t)n0 + (uint64_t)n1;
    ig_gemm_log("q8_0/nmerge_rows8", n_tok);
    const dim3 grid((unsigned)((out_dim + 7u) / 8u), 1u, 1u);
    if (win) {
        matmul_q8_0_preq8_launch<true, true>(
                (int)n_tok, grid, (float *)out0, (float *)out1, n0,
                (const unsigned char *)w_dev, xq, xscale, out_dim, blocks);
    } else {
        matmul_q8_0_preq8_launch<false, true>(
                (int)n_tok, grid, (float *)out0, (float *)out1, n0,
                (const unsigned char *)w_dev, xq, xscale, out_dim, blocks);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 nmerge rows8 launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* Stage-2 W3 device gate: the multi-row merged entry must be BITWISE identical
 * to the reference warp8 codec per output element, at the production shapes
 * and t values.
 *
 * Two references, because "the separate launch" depends on t:
 *   * the reference warp8 GEMV, one launch per token (`ig_q8_0_matmul_preq`).
 *     The 16-token tiled body is bitwise identical to it per element: each
 *     32-block slab contributes exactly one term per lane, so the flat
 *     ascending-block accumulation and the warp reduction tree are the same.
 *     This reference exists for every t in 2..16.
 *   * the tiled separate launch (`ig_q8_0_matmul_preqn`) at t in 3..15, which
 *     is the actual route the merged lane replaces at the production t=8.
 *     (t=2 routes to the warp8v7b two-token kernel and t>=16 to the MMA/
 *     split-K lane; those are documented lane changes, not bitwise claims.)
 * Two negative controls (swapped weight segments, one flipped q8_0 code byte)
 * must change at least one element or the comparison is not discriminative. */
static int q8_0_nmerge_rows_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok) {
    if (ig_device_cc_major() < 8) {
        fprintf(stderr, "q8_0-nmerge-rows-selftest in_dim=%u n0=%u n1=%u t=%u: SKIP (cc < 8)\n",
                in_dim, n0, n1, n_tok);
        return 1;
    }
    if (n_tok < 2u || n_tok > DS_Q8_TILE_TOK) {
        fprintf(stderr, "q8_0-nmerge-rows-selftest t=%u: SKIP (out of scope)\n", n_tok);
        return 1;
    }
    const uint64_t blocks = in_dim / 32u;
    const uint64_t rb = blocks * 34u;
    const uint64_t w0_bytes = (uint64_t)n0 * rb;
    const uint64_t w1_bytes = (uint64_t)n1 * rb;
    const uint64_t wm_bytes = w0_bytes + w1_bytes;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t o0_bytes = (uint64_t)n_tok * n0 * sizeof(float);
    const uint64_t o1_bytes = (uint64_t)n_tok * n1 * sizeof(float);
    const uint64_t xq_bytes = (uint64_t)n_tok * blocks * 32u;
    const uint64_t xs_bytes = (uint64_t)n_tok * blocks * sizeof(float);

    unsigned char *wm = (unsigned char *)malloc(wm_bytes);
    unsigned char *wbad = (unsigned char *)malloc(wm_bytes);
    unsigned char *fill = (unsigned char *)malloc(wm_bytes);
    float *x = (float *)malloc(x_bytes);
    float *ref0 = (float *)malloc(o0_bytes);
    float *ref1 = (float *)malloc(o1_bytes);
    float *got0 = (float *)malloc(o0_bytes);
    float *got1 = (float *)malloc(o1_bytes);
    int ok = wm && wbad && fill && x && ref0 && ref1 && got0 && got1;
    if (!ok) {
        free(wm); free(wbad); free(fill); free(x);
        free(ref0); free(ref1); free(got0); free(got1);
        fprintf(stderr, "q8_0-nmerge-rows-selftest t=%u: FAIL (malloc)\n", n_tok);
        return 0;
    }
    /* Valid q8_0 blocks only: a finite positive half scale + 32 codes. */
    for (uint64_t b = 0; b < wm_bytes / 34u; b++) {
        unsigned char *blk = fill + b * 34u;
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    /* The loader's layout: rows [0, n0) then rows [0, n1), nothing else. */
    memcpy(wm, fill, w0_bytes);
    memcpy(wm + w0_bytes, fill + w0_bytes, w1_bytes);
    /* Negative control A: the two segments swapped. */
    memcpy(wbad, fill + w0_bytes, w1_bytes);
    memcpy(wbad + w1_bytes, fill, w0_bytes);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();

    void *wmd = NULL, *wbadd = NULL, *xd = NULL;
    void *r0d = NULL, *r1d = NULL, *g0d = NULL, *g1d = NULL;
    void *xqd = NULL, *xsd = NULL;
    ok = cuda_ok(cudaMalloc(&wmd, wm_bytes), "wr alloc") &&
         cuda_ok(cudaMalloc(&wbadd, wm_bytes), "wrbad alloc") &&
         cuda_ok(cudaMalloc(&xd, x_bytes), "xr alloc") &&
         cuda_ok(cudaMalloc(&r0d, o0_bytes), "rr0 alloc") &&
         cuda_ok(cudaMalloc(&r1d, o1_bytes), "rr1 alloc") &&
         cuda_ok(cudaMalloc(&g0d, o0_bytes), "rg0 alloc") &&
         cuda_ok(cudaMalloc(&g1d, o1_bytes), "rg1 alloc") &&
         cuda_ok(cudaMalloc(&xqd, xq_bytes), "rxq alloc") &&
         cuda_ok(cudaMalloc(&xsd, xs_bytes), "rxs alloc");
    if (ok) {
        ok = cuda_ok(cudaMemcpy(wmd, wm, wm_bytes, cudaMemcpyHostToDevice), "wr h2d") &&
             cuda_ok(cudaMemcpy(wbadd, wbad, wm_bytes, cudaMemcpyHostToDevice), "wrbad h2d") &&
             cuda_ok(cudaMemcpy(xd, x, x_bytes, cudaMemcpyHostToDevice), "xr h2d") &&
             ig_q8_0_quantize(xqd, xsd, xd, in_dim, n_tok);
    }
    /* Golden: one reference warp8 GEMV per token, both segments. */
    int mismatched = 0;
    for (uint32_t tok = 0; ok && tok < n_tok; tok++) {
        const int8_t *xq_t = (const int8_t *)xqd + (uint64_t)tok * blocks * 32u;
        const float *xs_t = (const float *)xsd + (uint64_t)tok * blocks;
        ok = ig_q8_0_matmul_preq(r0d, wmd, xq_t, xs_t, in_dim, n0) &&
             ig_q8_0_matmul_preq(r1d, (const char *)wmd + w0_bytes, xq_t, xs_t, in_dim, n1) &&
             cuda_ok(cudaDeviceSynchronize(), "r sync golden") &&
             cuda_ok(cudaMemcpy(ref0, r0d, n0 * sizeof(float), cudaMemcpyDeviceToHost), "rr0 d2h") &&
             cuda_ok(cudaMemcpy(ref1, r1d, n1 * sizeof(float), cudaMemcpyDeviceToHost), "rr1 d2h");
        /* 1. merged f32-activation entry, then only token `tok`'s rows. */
        if (ok) {
            ok = ig_q8_0_matmul_seg2_rows(g0d, g1d, wmd, xd, in_dim, n0, n1, n_tok) &&
                 cuda_ok(cudaDeviceSynchronize(), "r sync f32") &&
                 cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "rg0 d2h") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "rg1 d2h");
        }
        if (ok) {
            mismatched += memcmp(got0 + (uint64_t)tok * n0, ref0, n0 * sizeof(float)) != 0;
            mismatched += memcmp(got1 + (uint64_t)tok * n1, ref1, n1 * sizeof(float)) != 0;
        }
        /* 2. merged pre-quantized entry against the same golden rows. */
        if (ok) {
            ok = ig_q8_0_matmul_seg2_rows_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1, n_tok) &&
                 cuda_ok(cudaDeviceSynchronize(), "r sync preq") &&
                 cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "rg0 d2h 2") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "rg1 d2h 2");
        }
        if (ok) {
            mismatched += memcmp(got0 + (uint64_t)tok * n0, ref0, n0 * sizeof(float)) != 0;
            mismatched += memcmp(got1 + (uint64_t)tok * n1, ref1, n1 * sizeof(float)) != 0;
        }
    }
    ok = ok && mismatched == 0;
    /* 3. The tiled separate route (production t=8) at t in 3..15: both
     * segments must be byte-identical to the merged pre-quantized output. */
    if (ok && n_tok >= 3u && n_tok <= 15u) {
        ok = ig_q8_0_matmul_seg2_rows_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1, n_tok) &&
             ig_q8_0_matmul_preqn(r0d, wmd, xqd, xsd, in_dim, n0, n_tok) &&
             ig_q8_0_matmul_preqn(r1d, (const char *)wmd + w0_bytes, xqd, xsd, in_dim, n1, n_tok) &&
             cuda_ok(cudaDeviceSynchronize(), "r sync preqn") &&
             cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "rg0 d2h 3") &&
             cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "rg1 d2h 3") &&
             cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "rr0 d2h 3") &&
             cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "rr1 d2h 3");
        if (ok) {
            ok = memcmp(ref0, got0, o0_bytes) == 0 && memcmp(ref1, got1, o1_bytes) == 0;
        }
    }
    /* 4. Negative controls against token 0's reference rows. */
    int differ_bad = 0, differ_code = 0;
    if (ok) {
        const int8_t *xq0 = (const int8_t *)xqd;
        const float *xs0 = (const float *)xsd;
        ok = ig_q8_0_matmul_preq(r0d, wmd, xq0, xs0, in_dim, n0) &&
             ig_q8_0_matmul_preq(r1d, (const char *)wmd + w0_bytes, xq0, xs0, in_dim, n1) &&
             cuda_ok(cudaDeviceSynchronize(), "r sync neg golden") &&
             cuda_ok(cudaMemcpy(ref0, r0d, n0 * sizeof(float), cudaMemcpyDeviceToHost), "rr0 d2h 4") &&
             cuda_ok(cudaMemcpy(ref1, r1d, n1 * sizeof(float), cudaMemcpyDeviceToHost), "rr1 d2h 4") &&
             ig_q8_0_matmul_seg2_rows_preq(g0d, g1d, wbadd, xqd, xsd, in_dim, n0, n1, n_tok) &&
             cuda_ok(cudaDeviceSynchronize(), "r sync negA") &&
             cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "rg0 d2h 4") &&
             cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "rg1 d2h 4");
        if (ok) {
            differ_bad = memcmp(got0, ref0, n0 * sizeof(float)) != 0 ||
                         memcmp(got1, ref1, n1 * sizeof(float)) != 0;
        }
        /* B: flip one q8_0 code byte in the first row of the second segment. */
        const uint64_t off = (uint64_t)n0 * rb + 2u;
        unsigned char saved = wm[off];
        wm[off] = (unsigned char)(saved ^ 0x5Au);
        if (ok) {
            ok = cuda_ok(cudaMemcpy(wmd, wm, wm_bytes, cudaMemcpyHostToDevice), "wr h2d 2") &&
                 ig_q8_0_matmul_seg2_rows_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1, n_tok) &&
                 cuda_ok(cudaDeviceSynchronize(), "r sync negB") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "rg1 d2h 5");
            if (ok) {
                differ_code = memcmp(got1, ref1, n1 * sizeof(float)) != 0;
            }
        }
        wm[off] = saved;
    }
    fprintf(stderr,
            "q8_0-nmerge-rows-selftest in_dim=%u n0=%u n1=%u t=%u: %s "
            "(merged vs per-token warp8 and vs preqn; neg_swap=%d neg_code=%d)\n",
            in_dim, n0, n1, n_tok,
            ok && differ_bad && differ_code ? "PASS" : "FAIL", differ_bad, differ_code);
    if (wmd) cudaFree(wmd);
    if (wbadd) cudaFree(wbadd);
    if (xd) cudaFree(xd);
    if (r0d) cudaFree(r0d);
    if (r1d) cudaFree(r1d);
    if (g0d) cudaFree(g0d);
    if (g1d) cudaFree(g1d);
    if (xqd) cudaFree(xqd);
    if (xsd) cudaFree(xsd);
    free(wm); free(wbad); free(fill); free(x);
    free(ref0); free(ref1); free(got0); free(got1);
    return ok && differ_bad && differ_code;
}

/* Stage-2 W3b device gate: the merged preq8 pair entry must be BITWISE
 * identical, per output element, to the two separate per-segment GEMMs it
 * replaces at t = 3..8.
 *
 * Two references, both launched once per segment over the same merged weight
 * rows:
 *   * `ig_q8_0_matmul_preqn` -- the pre-quantized separate route. At t = 8 on
 *     the production pairs this is the legacy q8_0 launch the merge replaces
 *     (q_a/gate/up currently route to MMQ, a different codec, so no bitwise
 *     claim there);
 *   * `ig_q8_0_matmul_preq8` -- the W4 one-weight-read kernel itself, so the
 *     merged body is pinned to the head kernel's output and not only to the
 *     tiled chain it claims to reproduce.
 * Both the pre-quantized and the f32-activation merged entries are compared
 * (memcmp of both segments, no tolerance). Two negative controls must change
 * at least one element: the two weight segments swapped, and one flipped q8_0
 * code byte in the first row of segment 1. */
static int q8_0_nmerge_rows8_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n_tok) {
    if (ig_device_cc_major() < 8) {
        fprintf(stderr, "q8_0-nmerge-rows8-selftest in_dim=%u n0=%u n1=%u t=%u: SKIP (cc < 8)\n",
                in_dim, n0, n1, n_tok);
        return 1;
    }
    if (n_tok < 3u || n_tok > 8u) {
        fprintf(stderr, "q8_0-nmerge-rows8-selftest t=%u: SKIP (out of scope)\n", n_tok);
        return 1;
    }
    const uint64_t blocks = in_dim / 32u;
    const uint64_t rb = blocks * 34u;
    const uint64_t w0_bytes = (uint64_t)n0 * rb;
    const uint64_t w1_bytes = (uint64_t)n1 * rb;
    const uint64_t wm_bytes = w0_bytes + w1_bytes;
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t o0_bytes = (uint64_t)n_tok * n0 * sizeof(float);
    const uint64_t o1_bytes = (uint64_t)n_tok * n1 * sizeof(float);
    const uint64_t xq_bytes = (uint64_t)n_tok * blocks * 32u;
    const uint64_t xs_bytes = (uint64_t)n_tok * blocks * sizeof(float);

    unsigned char *wm = (unsigned char *)malloc(wm_bytes);
    unsigned char *wbad = (unsigned char *)malloc(wm_bytes);
    float *x = (float *)malloc(x_bytes);
    float *ref0 = (float *)malloc(o0_bytes);
    float *ref1 = (float *)malloc(o1_bytes);
    float *got0 = (float *)malloc(o0_bytes);
    float *got1 = (float *)malloc(o1_bytes);
    int ok = wm && wbad && x && ref0 && ref1 && got0 && got1;
    if (!ok) {
        free(wm); free(wbad); free(x);
        free(ref0); free(ref1); free(got0); free(got1);
        fprintf(stderr, "q8_0-nmerge-rows8-selftest t=%u: FAIL (malloc)\n", n_tok);
        return 0;
    }
    /* Valid q8_0 blocks only: a finite positive half scale + 32 codes. */
    for (uint64_t b = 0; b < wm_bytes / 34u; b++) {
        unsigned char *blk = wm + b * 34u;
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    /* Negative control A's layout: the two segments swapped. */
    memcpy(wbad, wm + w0_bytes, w1_bytes);
    memcpy(wbad + w1_bytes, wm, w0_bytes);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();

    void *wmd = NULL, *wbadd = NULL, *xd = NULL;
    void *r0d = NULL, *r1d = NULL, *g0d = NULL, *g1d = NULL;
    void *xqd = NULL, *xsd = NULL;
    ok = cuda_ok(cudaMalloc(&wmd, wm_bytes), "r8 wr alloc") &&
         cuda_ok(cudaMalloc(&wbadd, wm_bytes), "r8 wrbad alloc") &&
         cuda_ok(cudaMalloc(&xd, x_bytes), "r8 xr alloc") &&
         cuda_ok(cudaMalloc(&r0d, o0_bytes), "r8 rr0 alloc") &&
         cuda_ok(cudaMalloc(&r1d, o1_bytes), "r8 rr1 alloc") &&
         cuda_ok(cudaMalloc(&g0d, o0_bytes), "r8 rg0 alloc") &&
         cuda_ok(cudaMalloc(&g1d, o1_bytes), "r8 rg1 alloc") &&
         cuda_ok(cudaMalloc(&xqd, xq_bytes), "r8 rxq alloc") &&
         cuda_ok(cudaMalloc(&xsd, xs_bytes), "r8 rxs alloc") &&
         cuda_ok(cudaMemcpy(wmd, wm, wm_bytes, cudaMemcpyHostToDevice), "r8 wr h2d") &&
         cuda_ok(cudaMemcpy(wbadd, wbad, wm_bytes, cudaMemcpyHostToDevice), "r8 wrbad h2d") &&
         cuda_ok(cudaMemcpy(xd, x, x_bytes, cudaMemcpyHostToDevice), "r8 xr h2d") &&
         ig_q8_0_quantize(xqd, xsd, xd, in_dim, n_tok);
    const char *w1d = (const char *)wmd + w0_bytes;
    int match_preqn = 0, match_preq8 = 0, match_f32 = 0;
    if (ok) {
        /* Reference 1: the separate pre-quantized launches, one per segment. */
        ok = ig_q8_0_matmul_preqn(r0d, wmd, xqd, xsd, in_dim, n0, n_tok) &&
             ig_q8_0_matmul_preqn(r1d, w1d, xqd, xsd, in_dim, n1, n_tok) &&
             cuda_ok(cudaDeviceSynchronize(), "r8 sync preqn") &&
             cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r8 rr0 d2h") &&
             cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rr1 d2h");
        /* Merged entry 1: pre-quantized. */
        if (ok) {
            ok = ig_q8_0_matmul_seg2_rows8_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1, n_tok) &&
                 cuda_ok(cudaDeviceSynchronize(), "r8 sync merged preq") &&
                 cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "r8 rg0 d2h") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rg1 d2h");
            if (ok) {
                match_preqn = memcmp(ref0, got0, o0_bytes) == 0 &&
                              memcmp(ref1, got1, o1_bytes) == 0;
            }
        }
        /* Reference 2: the W4 one-weight-read kernel, one launch per segment. */
        if (ok) {
            ok = ig_q8_0_matmul_preq8(r0d, wmd, xqd, xsd, in_dim, n0, n_tok) == 1 &&
                 ig_q8_0_matmul_preq8(r1d, w1d, xqd, xsd, in_dim, n1, n_tok) == 1 &&
                 cuda_ok(cudaDeviceSynchronize(), "r8 sync preq8") &&
                 cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r8 rr0 d2h 2") &&
                 cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rr1 d2h 2");
            if (ok) {
                match_preq8 = memcmp(ref0, got0, o0_bytes) == 0 &&
                              memcmp(ref1, got1, o1_bytes) == 0;
            }
        }
        /* Merged entry 2: f32 activations (quantize + merged GEMM). */
        if (ok) {
            ok = ig_q8_0_matmul_seg2_rows8(g0d, g1d, wmd, xd, in_dim, n0, n1, n_tok) == 1 &&
                 cuda_ok(cudaDeviceSynchronize(), "r8 sync merged f32") &&
                 cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "r8 rg0 d2h 2") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rg1 d2h 2");
            if (ok) {
                match_f32 = memcmp(ref0, got0, o0_bytes) == 0 &&
                            memcmp(ref1, got1, o1_bytes) == 0;
            }
        }
    }
    /* Negative controls against reference 2 (the preq8 golden). */
    int differ_bad = 0, differ_code = 0;
    if (ok) {
        ok = ig_q8_0_matmul_seg2_rows8_preq(g0d, g1d, wbadd, xqd, xsd, in_dim, n0, n1, n_tok) == 1 &&
             cuda_ok(cudaDeviceSynchronize(), "r8 sync negA") &&
             cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "r8 rg0 d2h 3") &&
             cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rg1 d2h 3");
        if (ok) {
            differ_bad = memcmp(got0, ref0, o0_bytes) != 0 ||
                         memcmp(got1, ref1, o1_bytes) != 0;
        }
        /* B: flip one q8_0 code byte in the first row of the second segment. */
        const uint64_t off = w0_bytes + 2u;
        unsigned char saved = wm[off];
        wm[off] = (unsigned char)(saved ^ 0x5Au);
        if (ok) {
            ok = cuda_ok(cudaMemcpy(wmd, wm, wm_bytes, cudaMemcpyHostToDevice), "r8 wr h2d 2") &&
                 ig_q8_0_matmul_seg2_rows8_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1, n_tok) == 1 &&
                 cuda_ok(cudaDeviceSynchronize(), "r8 sync negB") &&
                 cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "r8 rg1 d2h 4");
            if (ok) {
                differ_code = memcmp(got1, ref1, o1_bytes) != 0;
            }
        }
        wm[off] = saved;
    }
    fprintf(stderr,
            "q8_0-nmerge-rows8-selftest in_dim=%u n0=%u n1=%u t=%u: %s "
            "(merged vs separate preqn=%d vs separate preq8=%d; f32 entry=%d; "
            "neg_swap=%d neg_code=%d)\n",
            in_dim, n0, n1, n_tok,
            ok && match_preqn && match_preq8 && match_f32 && differ_bad && differ_code
                    ? "PASS" : "FAIL",
            match_preqn, match_preq8, match_f32, differ_bad, differ_code);
    if (wmd) cudaFree(wmd);
    if (wbadd) cudaFree(wbadd);
    if (xd) cudaFree(xd);
    if (r0d) cudaFree(r0d);
    if (r1d) cudaFree(r1d);
    if (g0d) cudaFree(g0d);
    if (g1d) cudaFree(g1d);
    if (xqd) cudaFree(xqd);
    if (xsd) cudaFree(xsd);
    free(wm); free(wbad); free(x);
    free(ref0); free(ref1); free(got0); free(got1);
    return ok && match_preqn && match_preq8 && match_f32 && differ_bad && differ_code;
}

/* Stage-2 P4e3 device gate: the merged entry must be BITWISE identical to the
 * two separate n_tok == 1 launches it replaces. Builds two random q8_0
 * matrices, merges them with the loader's memcpy layout, and compares both the
 * f32-activation and the pre-quantized entries segment by segment with
 * memcmp. The splits cover the production A1 shape (1024 + 512, a multiple of
 * the 8-warp block) and a boundary that is NOT a multiple of 8, so warps
 * straddling the split exercise both epilogue branches. */
static int q8_0_nmerge_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1) {
    if (ig_device_cc_major() < 8) {
        fprintf(stderr, "q8_0-nmerge-selftest in_dim=%u n0=%u n1=%u: SKIP (cc < 8)\n",
                in_dim, n0, n1);
        return 1;
    }
    const uint64_t blocks = in_dim / 32u;
    const uint64_t rb = blocks * 34u;
    const uint64_t w0_bytes = (uint64_t)n0 * rb;
    const uint64_t w1_bytes = (uint64_t)n1 * rb;
    const uint64_t wm_bytes = w0_bytes + w1_bytes;
    const uint64_t x_bytes = (uint64_t)in_dim * sizeof(float);
    const uint64_t o0_bytes = (uint64_t)n0 * sizeof(float);
    const uint64_t o1_bytes = (uint64_t)n1 * sizeof(float);
    const uint64_t xq_bytes = blocks * 32u;
    const uint64_t xs_bytes = blocks * sizeof(float);

    unsigned char *w0 = (unsigned char *)malloc(w0_bytes);
    unsigned char *w1 = (unsigned char *)malloc(w1_bytes);
    unsigned char *wm = (unsigned char *)malloc(wm_bytes);
    unsigned char *fill = (unsigned char *)malloc(wm_bytes);
    float *x = (float *)malloc(x_bytes);
    float *ref0 = (float *)malloc(o0_bytes);
    float *ref1 = (float *)malloc(o1_bytes);
    float *got0 = (float *)malloc(o0_bytes);
    float *got1 = (float *)malloc(o1_bytes);
    if (!w0 || !w1 || !wm || !fill || !x || !ref0 || !ref1 || !got0 || !got1) {
        free(w0); free(w1); free(wm); free(fill); free(x);
        free(ref0); free(ref1); free(got0); free(got1);
        fprintf(stderr, "q8_0-nmerge-selftest in_dim=%u n0=%u n1=%u: FAIL (malloc)\n",
                in_dim, n0, n1);
        return 0;
    }
    /* Valid q8_0 blocks only: a finite positive half scale + 32 codes. */
    for (uint64_t b = 0; b < wm_bytes / 34u; b++) {
        unsigned char *blk = fill + b * 34u;
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    memcpy(w0, fill, w0_bytes);
    memcpy(w1, fill + w0_bytes, w1_bytes);
    /* The loader's layout: the two row ranges concatenated, nothing else. */
    memcpy(wm, w0, w0_bytes);
    memcpy(wm + w0_bytes, w1, w1_bytes);
    for (uint64_t i = 0; i < in_dim; i++) x[i] = gqa_test_randf();

    void *w0d = NULL, *w1d = NULL, *wmd = NULL, *xd = NULL;
    void *r0d = NULL, *r1d = NULL, *g0d = NULL, *g1d = NULL;
    void *xqd = NULL, *xsd = NULL;
    int ok = cuda_ok(cudaMalloc(&w0d, w0_bytes), "w0 alloc") &&
             cuda_ok(cudaMalloc(&w1d, w1_bytes), "w1 alloc") &&
             cuda_ok(cudaMalloc(&wmd, wm_bytes), "wm alloc") &&
             cuda_ok(cudaMalloc(&xd, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&r0d, o0_bytes), "r0 alloc") &&
             cuda_ok(cudaMalloc(&r1d, o1_bytes), "r1 alloc") &&
             cuda_ok(cudaMalloc(&g0d, o0_bytes), "g0 alloc") &&
             cuda_ok(cudaMalloc(&g1d, o1_bytes), "g1 alloc") &&
             cuda_ok(cudaMalloc(&xqd, xq_bytes), "xq alloc") &&
             cuda_ok(cudaMalloc(&xsd, xs_bytes), "xs alloc") &&
             cuda_ok(cudaMemcpy(w0d, w0, w0_bytes, cudaMemcpyHostToDevice), "w0 h2d") &&
             cuda_ok(cudaMemcpy(w1d, w1, w1_bytes, cudaMemcpyHostToDevice), "w1 h2d") &&
             cuda_ok(cudaMemcpy(wmd, wm, wm_bytes, cudaMemcpyHostToDevice), "wm h2d") &&
             cuda_ok(cudaMemcpy(xd, x, x_bytes, cudaMemcpyHostToDevice), "x h2d");
    /* 1. f32-activation entry vs two separate n_tok == 1 launches. */
    if (ok) {
        ok = ig_q8_0_matmul(r0d, w0d, xd, in_dim, n0, 1u) &&
             ig_q8_0_matmul(r1d, w1d, xd, in_dim, n1, 1u) &&
             ig_q8_0_matmul_seg2(g0d, g1d, wmd, xd, in_dim, n0, n1);
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync f32") &&
         cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r0 d2h") &&
         cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r1 d2h") &&
         cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "g0 d2h") &&
         cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "g1 d2h") &&
         memcmp(ref0, got0, o0_bytes) == 0 &&
         memcmp(ref1, got1, o1_bytes) == 0;
    /* 2. pre-quantized entry vs two separate preq launches. */
    if (ok) {
        ok = ig_q8_0_quantize(xqd, xsd, xd, in_dim, 1u) &&
             ig_q8_0_matmul_preq(r0d, w0d, xqd, xsd, in_dim, n0) &&
             ig_q8_0_matmul_preq(r1d, w1d, xqd, xsd, in_dim, n1) &&
             ig_q8_0_matmul_seg2_preq(g0d, g1d, wmd, xqd, xsd, in_dim, n0, n1);
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync preq") &&
         cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r0 d2h 2") &&
         cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r1 d2h 2") &&
         cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "g0 d2h 2") &&
         cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "g1 d2h 2") &&
         memcmp(ref0, got0, o0_bytes) == 0 &&
         memcmp(ref1, got1, o1_bytes) == 0;
    fprintf(stderr,
            "q8_0-nmerge-selftest in_dim=%u n0=%u n1=%u: %s "
            "(merged vs separate, memcmp of both segments)\n",
            in_dim, n0, n1, ok ? "PASS" : "FAIL");
    if (w0d) cudaFree(w0d);
    if (w1d) cudaFree(w1d);
    if (wmd) cudaFree(wmd);
    if (xd) cudaFree(xd);
    if (r0d) cudaFree(r0d);
    if (r1d) cudaFree(r1d);
    if (g0d) cudaFree(g0d);
    if (g1d) cudaFree(g1d);
    if (xqd) cudaFree(xqd);
    if (xsd) cudaFree(xsd);
    free(w0); free(w1); free(wm); free(fill); free(x);
    free(ref0); free(ref1); free(got0); free(got1);
    return ok;
}

/* Stage-2 round-5 D5 step 1 (IG_DENSE_T1_SEG2): the three-segment t == 1 entry
 * must be byte-identical to the two launches it replaces. Both lanes are run:
 * the f32-activation entry against `ig_q8_0_matmul` (compressor fused) plus
 * `ig_q8_0_matmul_seg2` (the E3 indexer pair), and the pre-quantized entry
 * against `ig_q8_0_matmul_preq` plus `ig_q8_0_matmul_seg2_preq`. Those ARE the
 * production calls of the two lanes (non-fused norm and fused norm/quant), so
 * the gate pins the exact merged-vs-separate bytes, three memcmps per lane.
 *
 * Also pins the loud refusal: n_tok == 2 and an in_dim outside the envelope
 * must return 0 (never a clamped or partially written launch). */
static int q8_0_nmerge_seg3_selftest_one(
        uint32_t in_dim, uint32_t n0, uint32_t n1, uint32_t n2) {
    if (ig_device_cc_major() < 8) {
        fprintf(stderr,
                "q8_0-nmerge-seg3-selftest in_dim=%u n0=%u n1=%u n2=%u: SKIP (cc < 8)\n",
                in_dim, n0, n1, n2);
        return 1;
    }
    const uint64_t blocks = in_dim / 32u;
    const uint64_t rb = blocks * 34u;
    const uint64_t w0_bytes = (uint64_t)n0 * rb;
    const uint64_t w1_rows = (uint64_t)n1 + (uint64_t)n2;
    const uint64_t w1_bytes = w1_rows * rb;
    const uint64_t x_bytes = (uint64_t)in_dim * sizeof(float);
    const uint64_t o0_bytes = (uint64_t)n0 * sizeof(float);
    const uint64_t o1_bytes = (uint64_t)n1 * sizeof(float);
    const uint64_t o2_bytes = (uint64_t)n2 * sizeof(float);
    const uint64_t xq_bytes = blocks * 32u;
    const uint64_t xs_bytes = blocks * sizeof(float);

    unsigned char *w0 = (unsigned char *)malloc(w0_bytes);
    unsigned char *w1 = (unsigned char *)malloc(w1_bytes);
    float *x = (float *)malloc(x_bytes);
    float *ref0 = (float *)malloc(o0_bytes);
    float *ref1 = (float *)malloc(o1_bytes);
    float *ref2 = (float *)malloc(o2_bytes);
    float *got0 = (float *)malloc(o0_bytes);
    float *got1 = (float *)malloc(o1_bytes);
    float *got2 = (float *)malloc(o2_bytes);
    if (!w0 || !w1 || !x || !ref0 || !ref1 || !ref2 || !got0 || !got1 || !got2) {
        free(w0); free(w1); free(x);
        free(ref0); free(ref1); free(ref2);
        free(got0); free(got1); free(got2);
        fprintf(stderr,
                "q8_0-nmerge-seg3-selftest in_dim=%u n0=%u n1=%u n2=%u: FAIL (malloc)\n",
                in_dim, n0, n1, n2);
        return 0;
    }
    /* Valid q8_0 blocks only: a finite positive half scale + 32 codes. */
    for (uint64_t b = 0; b < (w0_bytes + w1_bytes) / 34u; b++) {
        unsigned char *blk = (b < w0_bytes / 34u) ? (w0 + b * 34u)
                                                  : (w1 + (b - w0_bytes / 34u) * 34u);
        uint16_t s = f32_to_f16_bits(gqa_test_randf() * 0.1f);
        blk[0] = (unsigned char)(s & 0xFF);
        blk[1] = (unsigned char)(s >> 8);
        for (int i = 0; i < 32; i++)
            blk[2 + i] = (unsigned char)(int8_t)lrintf(gqa_test_randf() * 127.0f);
    }
    for (uint64_t i = 0; i < in_dim; i++) x[i] = gqa_test_randf();

    void *w0d = NULL, *w1d = NULL, *xd = NULL;
    void *r0d = NULL, *r1d = NULL, *r2d = NULL;
    void *g0d = NULL, *g1d = NULL, *g2d = NULL;
    void *xqd = NULL, *xsd = NULL;
    int ok = cuda_ok(cudaMalloc(&w0d, w0_bytes), "w0 alloc") &&
             cuda_ok(cudaMalloc(&w1d, w1_bytes), "w1 alloc") &&
             cuda_ok(cudaMalloc(&xd, x_bytes), "x alloc") &&
             cuda_ok(cudaMalloc(&r0d, o0_bytes), "r0 alloc") &&
             cuda_ok(cudaMalloc(&r1d, o1_bytes), "r1 alloc") &&
             cuda_ok(cudaMalloc(&r2d, o2_bytes), "r2 alloc") &&
             cuda_ok(cudaMalloc(&g0d, o0_bytes), "g0 alloc") &&
             cuda_ok(cudaMalloc(&g1d, o1_bytes), "g1 alloc") &&
             cuda_ok(cudaMalloc(&g2d, o2_bytes), "g2 alloc") &&
             cuda_ok(cudaMalloc(&xqd, xq_bytes), "xq alloc") &&
             cuda_ok(cudaMalloc(&xsd, xs_bytes), "xs alloc") &&
             cuda_ok(cudaMemcpy(w0d, w0, w0_bytes, cudaMemcpyHostToDevice), "w0 h2d") &&
             cuda_ok(cudaMemcpy(w1d, w1, w1_bytes, cudaMemcpyHostToDevice), "w1 h2d") &&
             cuda_ok(cudaMemcpy(xd, x, x_bytes, cudaMemcpyHostToDevice), "x h2d");
    /* 1. f32-activation entry vs the two production launches it replaces:
     *    `ig_q8_0_matmul` (compressor fused) and `ig_q8_0_matmul_seg2` (the E3
     *    indexer pair). No pointer offset is needed: the pair entry takes w1
     *    whole and splits it at n1, exactly like the merged lane. */
    if (ok) {
        ok = ig_q8_0_matmul(r0d, w0d, xd, in_dim, n0, 1u) &&
             ig_q8_0_matmul_seg2(r1d, r2d, w1d, xd, in_dim, n1, n2) &&
             ig_q8_0_matmul_seg3_t1(g0d, g1d, g2d, w0d, w1d, xd,
                                    in_dim, n0, n1, n2, 1u) == 1;
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync f32") &&
         cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r0 d2h") &&
         cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r1 d2h") &&
         cuda_ok(cudaMemcpy(ref2, r2d, o2_bytes, cudaMemcpyDeviceToHost), "r2 d2h") &&
         cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "g0 d2h") &&
         cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "g1 d2h") &&
         cuda_ok(cudaMemcpy(got2, g2d, o2_bytes, cudaMemcpyDeviceToHost), "g2 d2h") &&
         memcmp(ref0, got0, o0_bytes) == 0 &&
         memcmp(ref1, got1, o1_bytes) == 0 &&
         memcmp(ref2, got2, o2_bytes) == 0;
    /* 2. pre-quantized entry vs the same two production launches on the
     *    already-quantized lane: `ig_q8_0_matmul_preq` (compressor fused) and
     *    `ig_q8_0_matmul_seg2_preq` (the E3 indexer pair). */
    if (ok) {
        ok = ig_q8_0_quantize(xqd, xsd, xd, in_dim, 1u) &&
             ig_q8_0_matmul_preq(r0d, w0d, xqd, xsd, in_dim, n0) &&
             ig_q8_0_matmul_seg2_preq(r1d, r2d, w1d, xqd, xsd, in_dim, n1, n2) &&
             ig_q8_0_matmul_seg3_t1_preq(g0d, g1d, g2d, w0d, w1d, xqd, xsd,
                                         in_dim, n0, n1, n2, 1u) == 1;
    }
    ok = ok &&
         cuda_ok(cudaDeviceSynchronize(), "sync preq") &&
         cuda_ok(cudaMemcpy(ref0, r0d, o0_bytes, cudaMemcpyDeviceToHost), "r0 d2h 2") &&
         cuda_ok(cudaMemcpy(ref1, r1d, o1_bytes, cudaMemcpyDeviceToHost), "r1 d2h 2") &&
         cuda_ok(cudaMemcpy(ref2, r2d, o2_bytes, cudaMemcpyDeviceToHost), "r2 d2h 2") &&
         cuda_ok(cudaMemcpy(got0, g0d, o0_bytes, cudaMemcpyDeviceToHost), "g0 d2h 2") &&
         cuda_ok(cudaMemcpy(got1, g1d, o1_bytes, cudaMemcpyDeviceToHost), "g1 d2h 2") &&
         cuda_ok(cudaMemcpy(got2, g2d, o2_bytes, cudaMemcpyDeviceToHost), "g2 d2h 2") &&
         memcmp(ref0, got0, o0_bytes) == 0 &&
         memcmp(ref1, got1, o1_bytes) == 0 &&
         memcmp(ref2, got2, o2_bytes) == 0;
    /* 3. Loud refusals: the row count outside {1} and an in_dim outside the
     *    envelope must return 0 without launching. */
    if (ok) {
        ok = ig_q8_0_matmul_seg3_t1(g0d, g1d, g2d, w0d, w1d, xd,
                                    in_dim, n0, n1, n2, 2u) == 0 &&
             ig_q8_0_matmul_seg3_t1_preq(g0d, g1d, g2d, w0d, w1d, xqd, xsd,
                                         in_dim, n0, n1, n2, 0u) == 0 &&
             ig_q8_0_matmul_seg3_t1(g0d, g1d, g2d, w0d, w1d, xd,
                                    in_dim, 0u, n1, n2, 1u) == 0 &&
             ig_q8_0_matmul_seg3_t1(g0d, g1d, g2d, w0d, w1d, xd,
                                    (DS_T1_SEG2_MAX_BLOCKS + 1u) * 32u,
                                    n0, n1, n2, 1u) == 0;
    }
    fprintf(stderr,
            "q8_0-nmerge-seg3-selftest in_dim=%u n0=%u n1=%u n2=%u: %s "
            "(merged vs the two production launches, memcmp of three segments "
            "in both lanes; refusals)\n",
            in_dim, n0, n1, n2, ok ? "PASS" : "FAIL");
    if (w0d) cudaFree(w0d);
    if (w1d) cudaFree(w1d);
    if (xd) cudaFree(xd);
    if (r0d) cudaFree(r0d);
    if (r1d) cudaFree(r1d);
    if (r2d) cudaFree(r2d);
    if (g0d) cudaFree(g0d);
    if (g1d) cudaFree(g1d);
    if (g2d) cudaFree(g2d);
    if (xqd) cudaFree(xqd);
    if (xsd) cudaFree(xsd);
    free(w0); free(w1); free(x);
    free(ref0); free(ref1); free(ref2);
    free(got0); free(got1); free(got2);
    return ok;
}

/* Stage-2 round-5 D5 step 1: the armed lane's on-device bitwise gate. The
 * production shapes are the CSA layers' compressor fused projection (2048 rows),
 * the other compressor width (1024 rows) with the same indexer split, and a
 * split off the 8-warp block. Exposed as its own entry so the engine can prove
 * the claim once at model init instead of only through `cargo test --ignored`. */
extern "C" int ig_q8_0_nmerge_seg3_selftest(void) {
    return q8_0_nmerge_seg3_selftest_one(4096, 2048, 256, 256) &&
           q8_0_nmerge_seg3_selftest_one(4096, 1024, 256, 256) &&
           q8_0_nmerge_seg3_selftest_one(4096, 13, 7, 5);
}

/* Fused rms_norm(out) + q8_0 quantize of the same normalized rows. The
 * quantization reads back the values the kernel just wrote (barrier-ordered
 * inside the block), so the xq/xscale bytes equal the pair
 * `ig_rms_norm(...); ig_q8_0_quantize(...)` exactly. One 256-thread block per
 * row; n % 256 == 0 keeps every 32-wide q8_0 block inside one warp. */
__global__ static void rms_norm_quant_q8_0_kernel(
        float *out, int8_t *xq, float *xscale,
        const float *x, const float *w,
        uint32_t n, uint32_t blocks, float eps) {
    const uint32_t row = blockIdx.x;
    const float *xr = x + (uint64_t)row * n;
    float *orow = out + (uint64_t)row * n;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = xr[i] * scale * w[i];
    }
    __syncthreads();
    __shared__ float lanes[8][32];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t blk = warp; blk < blocks; blk += (blockDim.x >> 5u)) {
        const float xv = orow[(uint64_t)blk * 32u + lane];
        lanes[warp][lane] = fabsf(xv);
        __syncwarp();
        for (uint32_t s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) lanes[warp][lane] = fmaxf(lanes[warp][lane], lanes[warp][lane + s]);
            __syncwarp();
        }
        const float d = lanes[warp][0] / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == 0u) xscale[(uint64_t)row * blocks + blk] = d;
        int v = (int)lrintf(xv * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        xq[((uint64_t)row * blocks + blk) * 32u + lane] = (int8_t)v;
    }
}

/* Round-6 close-out: the fused norm+quant entry's preconditions are refused
 * LOUD and BY NAME. Before this, a shape outside the contract returned a bare 0
 * that the engine mapped to `Error("rms_norm_quant_q8_0")` with nothing on
 * stderr, so a mis-armed lane read as a generic launch failure. The device gate
 * arms `nq_refusal_quiet` around its own contract probe, so an EXPECTED refusal
 * can never be mistaken for a lane failure; a forward never sets it. */
static int nq_refusal_quiet = 0;
static unsigned nq_refusals = 0;

static int nq_refuse(const char *why, uint32_t n, uint32_t rows) {
    nq_refusals++;
    if (!nq_refusal_quiet) {
        fprintf(stderr,
                "NORMQ_FUSE_REFUSED %s (n=%u rows=%u): the fused norm+quant entry returned 0 and "
                "launched nothing (contract: non-null buffers, n > 0, rows > 0, n %% 256 == 0 so every "
                "32-wide q8_0 block stays inside one warp; the lane never falls back silently)\n",
                why, n, rows);
    }
    return 0;
}

extern "C" int ig_rms_norm_quant_q8_0(
        void *out_dev, void *xq_dev, void *xscale_dev,
        const void *x_dev, const void *w_dev,
        uint32_t n, uint32_t rows, float eps) {
    if (!out_dev || !xq_dev || !xscale_dev || !x_dev || !w_dev) {
        return nq_refuse("null_buffer", n, rows);
    }
    if (n == 0 || rows == 0) return nq_refuse("zero_extent", n, rows);
    if (n % 256u != 0) return nq_refuse("n_not_multiple_of_256", n, rows);
    rms_norm_quant_q8_0_kernel<<<rows, 256>>>(
            (float *)out_dev, (int8_t *)xq_dev, (float *)xscale_dev,
            (const float *)x_dev, (const float *)w_dev, n, n / 32u, eps);
    return cuda_ok(cudaGetLastError(), "rms norm quant q8_0 launch");
}

/* Fused per-head rms_norm + rope tail for the q tensor (the legacy pair
 * ig_gqa_head_rms_norm + ig_dsv4_rope_tail_pos, forward rotation). Both
 * phases keep the original per-thread accumulation order and the original
 * rope expression, so the result is bitwise identical. One block per
 * (token, head) row. */
__global__ static void dsv4_q_head_rms_rope_kernel(
        float *q, const uint32_t *pos_arr,
        uint32_t n_head, uint32_t head_dim, uint32_t rot_dim, float eps,
        uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    const uint32_t row = blockIdx.x;
    float *v = q + (uint64_t)row * head_dim;
    float acc = 0.0f;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        acc += v[d] * v[d];
    }
    __shared__ float red[256];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2u; s != 0u; s >>= 1u) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)head_dim + eps);
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        v[d] = v[d] * inv * 1.0f;
    }
    __syncthreads();
    const uint32_t half_rot = rot_dim / 2u;
    const uint32_t pos = pos_arr ? pos_arr[row / n_head] : 0u;
    for (uint32_t pair = threadIdx.x; pair < half_rot; pair += blockDim.x) {
        const uint32_t i = pair * 2u;
        float corr0 = 0.0f, corr1 = 0.0f;
        if (ext_factor != 0.0f) {
            mla_rope_corr_dims(rot_dim, n_ctx_orig, freq_base,
                               beta_fast, beta_slow, &corr0, &corr1);
        }
        const float theta_extrap = (float)pos *
            powf(freq_base, -((float)i) / (float)rot_dim);
        float c, s;
        mla_rope_yarn(theta_extrap, freq_scale, corr0, corr1, (int)i,
                      ext_factor, attn_factor, &c, &s);
        float *rowp = v + (head_dim - rot_dim);
        const float x0 = rowp[i];
        const float x1 = rowp[i + 1u];
        rowp[i] = x0 * c - x1 * s;
        rowp[i + 1u] = x0 * s + x1 * c;
    }
}

extern "C" int ig_dsv4_q_head_rms_rope(
        void *q_dev, const void *pos_dev, uint32_t rows, uint32_t n_head,
        uint32_t head_dim, uint32_t rot_dim, float eps,
        uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    if (!q_dev || !pos_dev || rows == 0 || n_head == 0 || head_dim == 0 ||
        rot_dim == 0 || rot_dim > head_dim || (rot_dim & 1u) != 0) {
        return 0;
    }
    /* Shape contract: one block per (token, head) row. A caller that passes the
     * token count instead of t * n_head would otherwise normalize and rope only
     * the first head and silently emit wrong tokens (first W-ING-2/3 lease: 63
     * of 64 heads stayed raw). Refuse loudly instead. */
    if (rows % n_head != 0u) return 0;
    dsv4_q_head_rms_rope_kernel<<<rows, 256>>>(
            (float *)q_dev, (const uint32_t *)pos_dev, n_head, head_dim,
            rot_dim, eps, n_ctx_orig, freq_base, freq_scale, ext_factor,
            attn_factor, beta_fast, beta_slow);
    return cuda_ok(cudaGetLastError(), "dsv4 q head rms rope launch");
}

/* Fused V chain: rms_norm + rope tail + e4m3 round-trip on the non-rope dims
 * + optional f16 storage round-trip, the four launches the legacy lane issues
 * back to back on the same row. Every phase reproduces the corresponding
 * kernel's arithmetic (same block tree, same per-pair rope expression, same
 * 64-wide e4m3 blocks) so the row is bitwise identical. One block per token
 * row; <= 256 threads. */
__global__ static void dsv4_v_rms_rope_fp8_f16_kernel(
        float *v, const float *k, const float *w,
        const uint32_t *pos_arr, uint32_t head_dim, uint32_t rot_dim,
        float eps, uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow,
        uint32_t f16_round) {
    const uint32_t row = blockIdx.x;
    float *x = v + (uint64_t)row * head_dim;
    const float *xr = k + (uint64_t)row * head_dim;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float t = xr[i];
        sum += t * t;
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / (float)head_dim + eps);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        x[i] = xr[i] * scale * w[i];
    }
    __syncthreads();
    /* rope tail (forward rotation), same expression as mla_rope_tail_kernel */
    const uint32_t half_rot = rot_dim / 2u;
    const uint32_t pos = pos_arr ? pos_arr[row] : 0u;
    for (uint32_t pair = threadIdx.x; pair < half_rot; pair += blockDim.x) {
        const uint32_t i = pair * 2u;
        float corr0 = 0.0f, corr1 = 0.0f;
        if (ext_factor != 0.0f) {
            mla_rope_corr_dims(rot_dim, n_ctx_orig, freq_base,
                               beta_fast, beta_slow, &corr0, &corr1);
        }
        const float theta_extrap = (float)pos *
            powf(freq_base, -((float)i) / (float)rot_dim);
        float c, s;
        mla_rope_yarn(theta_extrap, freq_scale, corr0, corr1, (int)i,
                      ext_factor, attn_factor, &c, &s);
        float *rowp = x + (head_dim - rot_dim);
        const float x0 = rowp[i];
        const float x1 = rowp[i + 1u];
        rowp[i] = x0 * c - x1 * s;
        rowp[i + 1u] = x0 * s + x1 * c;
    }
    __syncthreads();
    /* e4m3 round-trip on the first head_dim-rot_dim dims, 64-wide blocks */
    const uint32_t n_nope = head_dim - rot_dim;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    for (uint32_t b = warp; b < n_nope / 64u; b += blockDim.x / 32u) {
        float *p = x + b * 64u;
        const float a0 = fabsf(p[lane]);
        const float a1 = fabsf(p[lane + 32u]);
        float amax = fmaxf(a0, a1);
        for (uint32_t o = 16u; o > 0u; o >>= 1u) {
            amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
        }
        amax = __shfl_sync(0xffffffffu, amax, 0u);
        if (amax < 1.0e-4f) amax = 1.0e-4f;
        const float fscale = exp2f(ceilf(log2f(amax / 448.0f)));
        for (uint32_t kk = 0; kk < 2u; kk++) {
            const uint32_t i = lane + kk * 32u;
            float val = p[i] / fscale;
            val = fminf(fmaxf(val, -448.0f), 448.0f);
            p[i] = e4m3_dec_common(e4m3_enc(val)) * fscale;
        }
    }
    if (f16_round) {
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            x[i] = __half2float(__float2half(x[i]));
        }
    }
}

extern "C" int ig_dsv4_v_rms_rope_fp8_f16(
        void *v_dev, const void *k_dev, const void *w_dev,
        const void *pos_dev, uint32_t rows, uint32_t head_dim,
        uint32_t rot_dim, float eps, uint32_t n_ctx_orig, float freq_base,
        float freq_scale, float ext_factor, float attn_factor,
        float beta_fast, float beta_slow, uint32_t f16_round) {
    if (!v_dev || !k_dev || !w_dev || !pos_dev || rows == 0 || head_dim == 0 ||
        rot_dim == 0 || rot_dim > head_dim || (rot_dim & 1u) != 0 ||
        ((head_dim - rot_dim) % 64u) != 0) {
        return 0;
    }
    dsv4_v_rms_rope_fp8_f16_kernel<<<rows, 256>>>(
            (float *)v_dev, (const float *)k_dev, (const float *)w_dev,
            (const uint32_t *)pos_dev, head_dim, rot_dim, eps, n_ctx_orig,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
            beta_slow, f16_round);
    return cuda_ok(cudaGetLastError(), "dsv4 v rms rope fp8 f16 launch");
}

/* Fused swiglu + q8_0 quantize of the gated-FFN middle rows (legacy pair
 * ig_swiglu + ig_q8_0_quantize). Same elementwise expression and same 32-wide
 * block maxima, hence bitwise identical. One block per row; n % 256 == 0. */
__global__ static void swiglu_quant_q8_0_kernel(
        float *out, int8_t *xq, float *xscale,
        const float *gate, const float *up,
        uint32_t n, uint32_t blocks, float clamp, float weight, uint32_t act_op) {
    const uint32_t row = blockIdx.x;
    const float *gr = gate + (uint64_t)row * n;
    const float *ur = up + (uint64_t)row * n;
    float *orow = out + (uint64_t)row * n;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float g = gr[i];
        float u = ur[i];
        if (clamp > 1.0e-6f) {
            g = fminf(g, clamp);
            u = fminf(fmaxf(u, -clamp), clamp);
        }
        orow[i] = ig_glu(g, u, act_op) * weight;
    }
    __syncthreads();
    __shared__ float lanes[8][32];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t blk = warp; blk < blocks; blk += (blockDim.x >> 5u)) {
        const float xv = orow[(uint64_t)blk * 32u + lane];
        lanes[warp][lane] = fabsf(xv);
        __syncwarp();
        for (uint32_t s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) lanes[warp][lane] = fmaxf(lanes[warp][lane], lanes[warp][lane + s]);
            __syncwarp();
        }
        const float d = lanes[warp][0] / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == 0u) xscale[(uint64_t)row * blocks + blk] = d;
        int v = (int)lrintf(xv * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        xq[((uint64_t)row * blocks + blk) * 32u + lane] = (int8_t)v;
    }
}

extern "C" int ig_swiglu_quant_q8_0(
        void *out_dev, void *xq_dev, void *xscale_dev,
        const void *gate_dev, const void *up_dev,
        uint32_t n, uint32_t rows, float clamp, float weight, uint32_t act_op) {
    if (!out_dev || !xq_dev || !xscale_dev || !gate_dev || !up_dev ||
        n == 0 || rows == 0 || n % 256u != 0) {
        return 0;
    }
    swiglu_quant_q8_0_kernel<<<rows, 256>>>(
            (float *)out_dev, (int8_t *)xq_dev, (float *)xscale_dev,
            (const float *)gate_dev, (const float *)up_dev,
            n, n / 32u, clamp, weight, act_op);
    return cuda_ok(cudaGetLastError(), "swiglu quant q8_0 launch");
}


/* =========== W-ING-2/3 fused-entry selftest (device vs legacy) =============
 * Machine gate for the fused launch chain (IG_ATTN_FUSE=1). Two things are
 * checked on the device, against the legacy kernels they replace:
 *   1. bitwise equality of every fused entry's outputs, and
 *   2. the (token, head) row-count shape contract of the q head/rope entry.
 * The first W-ING-2/3 lease failed its ids gate because the caller passed the
 * token count (1) instead of t * n_head (64) to that entry and 63 of 64 heads
 * silently skipped normalization and rope; this selftest makes that class of
 * mistake fail loudly and mechanically. */

static float wing23_randf(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
}

static int wing23_cmp(const char *what, const void *a, const void *b, size_t bytes) {
    if (memcmp(a, b, bytes) == 0) return 1;
    printf("WING23_FUSE_SELFTEST_FAIL %s\n", what);
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) {
            printf("WING23_FUSE_SELFTEST_DIFF %s byte=%zu fused=%02x legacy=%02x\n",
                   what, i, pa[i], pb[i]);
            break;
        }
    }
    return 0;
}

extern "C" int ig_wing23_fuse_selftest(void) {
    const uint32_t n_embd = 256u, n_ff_exp = 256u;
    const uint32_t head_dim = 128u, rot_dim = 64u, n_head = 4u;
    const uint32_t q_rows = n_head;               /* n_tok == 1 */
    const uint32_t n_ctx_orig = 128u;
    const float freq_base = 10000.0f, freq_scale = 1.0f;
    const float ext_factor = 0.0f, attn_factor = 1.0f;
    const float beta_fast = 32.0f, beta_slow = 1.0f;
    const float eps = 1.0e-6f;
    const float clamp_exp = 10.0f;
    const uint64_t w_bytes = (uint64_t)n_embd * (n_embd / 32u) * 34u;
    const size_t scratch = (size_t)n_embd * 8u + w_bytes + 4096u;
    int ok = 1;
    void *x = NULL, *k_in = NULL, *wnorm = NULL, *wrope = NULL, *wmat = NULL;
    void *norm_f = NULL, *norm_r = NULL, *xq_f = NULL, *xs_f = NULL, *xq_r = NULL, *xs_r = NULL;
    void *o_f = NULL, *o_r = NULL, *q_f = NULL, *q_r = NULL, *v_f = NULL, *v_r = NULL;
    void *gate = NULL, *up = NULL, *mid_f = NULL, *mid_r = NULL, *pos = NULL;
    unsigned char *hs = NULL;
    float *fx = NULL, *fw = NULL, *fr = NULL;
    unsigned char *wq = NULL;
    uint32_t seed = 12345u;

#define W23_ALLOC(dst, bytes) do { \
        if (cudaMalloc(&(dst), (bytes)) != cudaSuccess) { \
            printf("WING23_FUSE_SELFTEST_FAIL alloc %s\n", #dst); \
            ok = 0; goto done; } } while (0)
    W23_ALLOC(x, n_embd * 4);
    W23_ALLOC(k_in, head_dim * 4);
    W23_ALLOC(wnorm, n_embd * 4);
    W23_ALLOC(wrope, head_dim * 4);
    W23_ALLOC(wmat, w_bytes);
    W23_ALLOC(norm_f, n_embd * 4);
    W23_ALLOC(norm_r, n_embd * 4);
    W23_ALLOC(xq_f, n_embd);
    W23_ALLOC(xs_f, (n_embd / 32u) * 4);
    W23_ALLOC(xq_r, n_embd);
    W23_ALLOC(xs_r, (n_embd / 32u) * 4);
    W23_ALLOC(o_f, n_embd * 4);
    W23_ALLOC(o_r, n_embd * 4);
    W23_ALLOC(q_f, q_rows * head_dim * 4);
    W23_ALLOC(q_r, q_rows * head_dim * 4);
    W23_ALLOC(v_f, head_dim * 4);
    W23_ALLOC(v_r, head_dim * 4);
    W23_ALLOC(gate, n_ff_exp * 4);
    W23_ALLOC(up, n_ff_exp * 4);
    W23_ALLOC(mid_f, n_ff_exp * 4);
    W23_ALLOC(mid_r, n_ff_exp * 4);
    W23_ALLOC(pos, 4);
#undef W23_ALLOC
    hs = (unsigned char *)malloc(scratch);
    if (!hs) { printf("WING23_FUSE_SELFTEST_FAIL host alloc\n"); ok = 0; goto done; }
    fx = (float *)hs;                              /* n_embd floats */
    fw = fx + n_embd;                              /* n_embd floats */
    fr = fw + n_embd;                              /* head_dim floats */
    for (uint32_t i = 0; i < n_embd; i++) {
        fx[i] = wing23_randf(&seed);
        fw[i] = 1.0f + 0.1f * wing23_randf(&seed);
    }
    for (uint32_t i = 0; i < head_dim; i++) fr[i] = 1.0f + 0.1f * wing23_randf(&seed);
    wq = hs + (size_t)(n_embd * 2 + head_dim) * 4u;
    for (uint64_t b = 0; b < w_bytes / 34u; b++) {
        wq[b * 34u + 0u] = 0x00u;                  /* f16 0.125 scale */
        wq[b * 34u + 1u] = 0x20u;
        for (uint32_t j = 2u; j < 34u; j++) {
            wq[b * 34u + j] = (unsigned char)(wing23_randf(&seed) * 100.0f);
        }
    }
    {
        uint32_t posv = 37u;
        if (cudaMemcpy(pos, &posv, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(x, fx, n_embd * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(k_in, fx, head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wnorm, fw, n_embd * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wrope, fr, head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wmat, wq, w_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            printf("WING23_FUSE_SELFTEST_FAIL upload\n");
            ok = 0; goto done;
        }
    }
    /* 1. rms_norm + q8_0 quantize (attn / q_rank / ffn lanes) */
    if (ig_rms_norm_quant_q8_0(norm_f, xq_f, xs_f, x, wnorm, n_embd, 1u, eps) == 0 ||
        ig_rms_norm(norm_r, x, wnorm, n_embd, 1u, eps) == 0 ||
        ig_q8_0_quantize(xq_r, xs_r, norm_r, n_embd, 1u) == 0) {
        printf("WING23_FUSE_SELFTEST_FAIL launch rms_norm_quant\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("WING23_FUSE_SELFTEST_FAIL sync1\n"); ok = 0; goto done; }
    if (cudaMemcpy(hs, norm_f, n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 4, norm_r, n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 8, xq_f, n_embd, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 8 + n_embd, xq_r, n_embd, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 8 + 2 * n_embd, xs_f, (n_embd / 32u) * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 8 + 2 * n_embd + (n_embd / 32u) * 4, xs_r, (n_embd / 32u) * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL read1\n"); ok = 0; goto done;
    }
    ok &= wing23_cmp("rms_norm(normed)", hs, hs + n_embd * 4, n_embd * 4);
    ok &= wing23_cmp("q8_0 xq", hs + n_embd * 8, hs + n_embd * 8 + n_embd, n_embd);
    ok &= wing23_cmp("q8_0 xscale", hs + n_embd * 8 + 2 * n_embd,
                     hs + n_embd * 8 + 2 * n_embd + (n_embd / 32u) * 4, (n_embd / 32u) * 4);
    /* 2. pre-quantized GEMV vs the legacy entry (n_tok == 1) */
    if (ig_q8_0_matmul_preq(o_f, wmat, xq_f, xs_f, n_embd, n_embd) == 0 ||
        ig_q8_0_matmul(o_r, wmat, norm_r, n_embd, n_embd, 1u) == 0) {
        printf("WING23_FUSE_SELFTEST_FAIL launch gemv\n"); ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("WING23_FUSE_SELFTEST_FAIL sync2\n"); ok = 0; goto done; }
    if (cudaMemcpy(hs, o_f, n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_embd * 4, o_r, n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL read2\n"); ok = 0; goto done;
    }
    ok &= wing23_cmp("matmul_q8_0_preq", hs, hs + n_embd * 4, n_embd * 4);
    /* 3. q head rms + rope; rows == t * n_head */
    if (cudaMemcpy(q_f, fx, q_rows * head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(q_r, fx, q_rows * head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL upload_q\n"); ok = 0; goto done;
    }
    if (ig_dsv4_q_head_rms_rope(q_f, pos, q_rows, n_head, head_dim, rot_dim, eps,
                                n_ctx_orig, freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow) == 0 ||
        ig_gqa_head_rms_norm(q_r, NULL, q_rows, head_dim, eps) == 0 ||
        ig_dsv4_rope_tail_pos(q_r, pos, 1u, n_head, head_dim, rot_dim, n_ctx_orig,
                              freq_base, freq_scale, ext_factor, attn_factor,
                              beta_fast, beta_slow, 0u) == 0) {
        printf("WING23_FUSE_SELFTEST_FAIL launch q_head\n"); ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("WING23_FUSE_SELFTEST_FAIL sync3\n"); ok = 0; goto done; }
    if (cudaMemcpy(hs, q_f, q_rows * head_dim * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + q_rows * head_dim * 4, q_r, q_rows * head_dim * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL read3\n"); ok = 0; goto done;
    }
    ok &= wing23_cmp("q_head_rms_rope", hs, hs + q_rows * head_dim * 4, q_rows * head_dim * 4);
    /* 3b. shape contract: a row count that is not a multiple of n_head refuses */
    if (ig_dsv4_q_head_rms_rope(q_f, pos, q_rows - 1u, n_head, head_dim, rot_dim, eps,
                                n_ctx_orig, freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow) != 0) {
        printf("WING23_FUSE_SELFTEST_FAIL q_head accepted rows=%u n_head=%u\n",
               q_rows - 1u, n_head);
        ok = 0;
    }
    /* 4. V chain: rms + rope + e4m3 round-trip + f16 storage round-trip */
    if (cudaMemcpy(v_f, fx, head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(v_r, fx, head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL upload_v\n"); ok = 0; goto done;
    }
    if (ig_dsv4_v_rms_rope_fp8_f16(v_f, k_in, wrope, pos, 1u, head_dim, rot_dim,
                                   eps, n_ctx_orig, freq_base, freq_scale,
                                   ext_factor, attn_factor, beta_fast, beta_slow,
                                   1u) == 0 ||
        ig_rms_norm(v_r, k_in, wrope, head_dim, 1u, eps) == 0 ||
        ig_dsv4_rope_tail_pos(v_r, pos, 1u, 1u, head_dim, rot_dim, n_ctx_orig,
                              freq_base, freq_scale, ext_factor, attn_factor,
                              beta_fast, beta_slow, 0u) == 0 ||
        ig_dsv4_fp8_sim(v_r, 1u, head_dim, rot_dim) == 0 ||
        ig_dsv4_f16_round(v_r, head_dim) == 0) {
        printf("WING23_FUSE_SELFTEST_FAIL launch v_chain\n"); ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("WING23_FUSE_SELFTEST_FAIL sync4\n"); ok = 0; goto done; }
    if (cudaMemcpy(hs, v_f, head_dim * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + head_dim * 4, v_r, head_dim * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL read4\n"); ok = 0; goto done;
    }
    ok &= wing23_cmp("v_rms_rope_fp8_f16", hs, hs + head_dim * 4, head_dim * 4);
    /* 5. swiglu + q8_0 quantize */
    if (cudaMemcpy(gate, fx, n_ff_exp * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(up, fx, n_ff_exp * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        ig_swiglu_quant_q8_0(mid_f, xq_f, xs_f, gate, up, n_ff_exp, 1u, clamp_exp,
                             1.0f, 0u) == 0 ||
        ig_swiglu(mid_r, gate, up, n_ff_exp, clamp_exp, 1.0f, 0u) == 0 ||
        ig_q8_0_quantize(xq_r, xs_r, mid_r, n_ff_exp, 1u) == 0) {
        printf("WING23_FUSE_SELFTEST_FAIL launch swiglu_quant\n"); ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("WING23_FUSE_SELFTEST_FAIL sync5\n"); ok = 0; goto done; }
    if (cudaMemcpy(hs, mid_f, n_ff_exp * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_ff_exp * 4, mid_r, n_ff_exp * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_ff_exp * 8, xq_f, n_ff_exp, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_ff_exp * 8 + n_ff_exp, xq_r, n_ff_exp, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_ff_exp * 8 + 2 * n_ff_exp, xs_f, (n_ff_exp / 32u) * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hs + n_ff_exp * 8 + 2 * n_ff_exp + (n_ff_exp / 32u) * 4, xs_r, (n_ff_exp / 32u) * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("WING23_FUSE_SELFTEST_FAIL read5\n"); ok = 0; goto done;
    }
    ok &= wing23_cmp("swiglu(ffn_mid)", hs, hs + n_ff_exp * 4, n_ff_exp * 4);
    ok &= wing23_cmp("swiglu xq", hs + n_ff_exp * 8, hs + n_ff_exp * 8 + n_ff_exp, n_ff_exp);
    ok &= wing23_cmp("swiglu xscale", hs + n_ff_exp * 8 + 2 * n_ff_exp,
                     hs + n_ff_exp * 8 + 2 * n_ff_exp + (n_ff_exp / 32u) * 4,
                     (n_ff_exp / 32u) * 4);
done:
    if (x) cudaFree(x);
    if (k_in) cudaFree(k_in);
    if (wnorm) cudaFree(wnorm);
    if (wrope) cudaFree(wrope);
    if (wmat) cudaFree(wmat);
    if (norm_f) cudaFree(norm_f);
    if (norm_r) cudaFree(norm_r);
    if (xq_f) cudaFree(xq_f);
    if (xs_f) cudaFree(xs_f);
    if (xq_r) cudaFree(xq_r);
    if (xs_r) cudaFree(xs_r);
    if (o_f) cudaFree(o_f);
    if (o_r) cudaFree(o_r);
    if (q_f) cudaFree(q_f);
    if (q_r) cudaFree(q_r);
    if (v_f) cudaFree(v_f);
    if (v_r) cudaFree(v_r);
    if (gate) cudaFree(gate);
    if (up) cudaFree(up);
    if (mid_f) cudaFree(mid_f);
    if (mid_r) cudaFree(mid_r);
    if (pos) cudaFree(pos);
    free(hs);
    if (ok) printf("WING23_FUSE_SELFTEST_OK\n");
    return ok ? 1 : 0;
}

/* ===== Stage-1.4 catch-up (3): IG_FUSE_EW=1 launch merges (default off) ====
 * Plan item 3 of the Stage-1.4 device-side comparison matrix (row 5.1) chases
 * the
 * elementwise/norm/quant launch family: every conversion of the decode spine
 * still pays one launch of its own. The entries below merge exactly the pairs
 * the engine already issues back to back on the same rows, and each one
 * reproduces the arithmetic and the per-thread/segment order of the kernels it
 * replaces, so an armed run is bitwise identical to the legacy sequence:
 *   ig_add_pack_bf16                = ig_add + ig_pack_bf16
 *   ig_matmul_f32_mirror_bf16       = ig_matmul_f32 + ig_pack_bf16(x)
 *   ig_unpack_rms_norm              = ig_unpack_bf16 + ig_rms_norm
 *   ig_unpack_rms_norm_quant_q8_0   = ig_unpack_bf16 + ig_rms_norm_quant_q8_0
 * With IG_FUSE_EW unset no entry is called and the default lane is unchanged.
 */

/* E1: out[i] = a[i] + b[i] and mirror[i] = bf16_rne(out[i]). Same index, same
 * conversion as ig_pack_bf16(out) issued after ig_add(a, b). */
__global__ static void add_pack_bf16_kernel(
        float *out, uint16_t *mirror, const float *a, const float *b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = a[i] + b[i];
    out[i] = v;
    mirror[i] = f32_to_bf16_rne(v);
}

extern "C" int ig_add_pack_bf16(
        void *out_dev, void *mirror_dev, const void *a_dev, const void *b_dev,
        uint32_t n) {
    if (!out_dev || !mirror_dev || !a_dev || !b_dev || n == 0) return 0;
    add_pack_bf16_kernel<<<(n + 255u) / 256u, 256>>>(
            (float *)out_dev, (uint16_t *)mirror_dev,
            (const float *)a_dev, (const float *)b_dev, n);
    return cuda_ok(cudaGetLastError(), "add pack bf16 launch");
}

/* E2: ig_matmul_f32 plus the bf16 mirror of x in one launch. The dot-product
 * body (GRP split-K, warp shuffle, fixed segment combine) is the
 * matmul_f32_kernel body verbatim, so the out rows are bitwise identical.
 * Blocks sharing blockIdx.y (one token) split that token's x row into
 * gridDim.x disjoint ranges, so the mirror covers t * in_dim elements exactly
 * once with the ig_pack_bf16 conversion. */
__global__ static void matmul_f32_mirror_bf16_kernel(
        float *out, uint16_t *mirror, const float *w, const float *x,
        uint64_t in_dim, uint64_t out_dim, uint64_t n_tok) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t tok = blockIdx.y;
    const uint64_t row_l = (uint64_t)blockIdx.x * DSV4_MATF_ROWS;
    const uint64_t row = row_l + (warp >> 2u);
    const uint32_t g = warp & (DSV4_MATF_GRP - 1u);
    const bool active = (row < out_dim) && (tok < n_tok);
    const uint64_t seg = (in_dim + DSV4_MATF_GRP - 1u) / DSV4_MATF_GRP;
    float sum = 0.0f;
    if (active) {
        const float *wr = w + row * in_dim;
        const float *xr = x + tok * in_dim;
        const uint64_t g0 = (uint64_t)g * seg;
        uint64_t g1 = g0 + seg;
        if (g1 > in_dim) g1 = in_dim;
        if ((in_dim & 15u) == 0u) { /* float4 main body, seg % 4 == 0 */
            uint64_t i = g0;
            for (; i + 128u <= g1; i += 128u) {
                const float4 a = *reinterpret_cast<const float4 *>(wr + i + 4u * lane);
                const float4 b = *reinterpret_cast<const float4 *>(xr + i + 4u * lane);
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            for (uint64_t j = i + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        } else {
            for (uint64_t j = g0 + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        }
    }
    /* mirror tail: identical bytes to pack_bf16_kernel over x's row tok */
    if (tok < n_tok && in_dim > 0u) {
        const uint64_t nbx = (uint64_t)gridDim.x;
        const uint64_t chunk = (in_dim + nbx - 1u) / nbx;
        const uint64_t m0 = (uint64_t)blockIdx.x * chunk;
        uint64_t m1 = m0 + chunk;
        if (m1 > in_dim) m1 = in_dim;
        const float *xr = x + tok * in_dim;
        uint16_t *mr = mirror + tok * in_dim;
        for (uint64_t i = m0 + threadIdx.x; i < m1; i += blockDim.x)
            mr[i] = f32_to_bf16_rne(xr[i]);
    }
    /* warp-wide reduction, then fixed-order combine of the GRP segments */
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float s_part[DSV4_MATF_ROWS * DSV4_MATF_GRP];
    if (active && lane == 0u) s_part[(warp >> 2u) * DSV4_MATF_GRP + g] = sum;
    __syncthreads();
    if (active && threadIdx.x < DSV4_MATF_ROWS && row_l + threadIdx.x < out_dim) {
        const uint64_t rr = row_l + threadIdx.x;
        float acc = 0.0f;
        for (uint32_t gg = 0u; gg < DSV4_MATF_GRP; gg++)
            acc += s_part[threadIdx.x * DSV4_MATF_GRP + gg];
        out[tok * out_dim + rr] = acc;
    }
}

extern "C" int ig_matmul_f32_mirror_bf16(
        void *out_dev, void *mirror_dev, const void *w_dev, const void *x_dev,
        uint32_t in_dim, uint32_t out_dim, uint32_t n_tok) {
    if (!out_dev || !mirror_dev || !w_dev || !x_dev ||
        in_dim == 0 || out_dim == 0 || n_tok == 0) {
        return 0;
    }
    dim3 grid((out_dim + DSV4_MATF_ROWS - 1u) / DSV4_MATF_ROWS, n_tok, 1);
    matmul_f32_mirror_bf16_kernel<<<grid, 256>>>(
            (float *)out_dev, (uint16_t *)mirror_dev, (const float *)w_dev,
            (const float *)x_dev, in_dim, out_dim, n_tok);
    return cuda_ok(cudaGetLastError(), "matmul f32 mirror bf16 launch");
}

/* Stage-2 S2a (IG_BATCH_FUSE_HC=1, default off): the hc_pre control projection
 * with the slot-pool gather folded into its input read.
 *
 * The batch lane's hc_pre issues `mhc_pool_gather` (slot-addressed f32 pool ->
 * compact token-major rows) and then this very GEMM, which is a pure copy of
 * the same f32 values plus a bf16 pack of them. Reading `pool[slots[tok]]`
 * directly in the GEMM body is therefore the identity on every input value,
 * and the mirror phase packs the same rows: the launch is bitwise identical to
 * `ig_mhc_pool_gather(...)` + `ig_matmul_f32_mirror_bf16(...)` over the
 * gathered buffer (which is what the selftest compares byte for byte).
 * The GEMM body (GRP split-K, per-lane ascending order, fixed segment combine)
 * and the mirror conversion are the matmul_f32_mirror_bf16 body verbatim. */
__global__ static void matmul_f32_gather_mirror_bf16_kernel(
        float *out, uint16_t *mirror, const float *w, const float *pool,
        const uint32_t *slots, uint64_t in_dim, uint64_t out_dim,
        uint64_t n_tok) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t tok = blockIdx.y;
    const uint64_t row_l = (uint64_t)blockIdx.x * DSV4_MATF_ROWS;
    const uint64_t row = row_l + (warp >> 2u);
    const uint32_t g = warp & (DSV4_MATF_GRP - 1u);
    const bool active = (row < out_dim) && (tok < n_tok);
    const uint64_t seg = (in_dim + DSV4_MATF_GRP - 1u) / DSV4_MATF_GRP;
    const float *xr = (tok < n_tok) ? pool + (uint64_t)slots[tok] * in_dim : pool;
    float sum = 0.0f;
    if (active) {
        const float *wr = w + row * in_dim;
        const uint64_t g0 = (uint64_t)g * seg;
        uint64_t g1 = g0 + seg;
        if (g1 > in_dim) g1 = in_dim;
        if ((in_dim & 15u) == 0u) { /* float4 main body, seg % 4 == 0 */
            uint64_t i = g0;
            for (; i + 128u <= g1; i += 128u) {
                const float4 a = *reinterpret_cast<const float4 *>(wr + i + 4u * lane);
                const float4 b = *reinterpret_cast<const float4 *>(xr + i + 4u * lane);
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            for (uint64_t j = i + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        } else {
            for (uint64_t j = g0 + lane; j < g1; j += 32u) sum += wr[j] * xr[j];
        }
    }
    /* mirror tail: identical bytes to pack_bf16_kernel over the gathered row */
    if (tok < n_tok && in_dim > 0u) {
        const uint64_t nbx = (uint64_t)gridDim.x;
        const uint64_t chunk = (in_dim + nbx - 1u) / nbx;
        const uint64_t m0 = (uint64_t)blockIdx.x * chunk;
        uint64_t m1 = m0 + chunk;
        if (m1 > in_dim) m1 = in_dim;
        uint16_t *mr = mirror + tok * in_dim;
        for (uint64_t i = m0 + threadIdx.x; i < m1; i += blockDim.x)
            mr[i] = f32_to_bf16_rne(xr[i]);
    }
    /* warp-wide reduction, then fixed-order combine of the GRP segments */
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    __shared__ float s_part[DSV4_MATF_ROWS * DSV4_MATF_GRP];
    if (active && lane == 0u) s_part[(warp >> 2u) * DSV4_MATF_GRP + g] = sum;
    __syncthreads();
    if (active && threadIdx.x < DSV4_MATF_ROWS && row_l + threadIdx.x < out_dim) {
        const uint64_t rr = row_l + threadIdx.x;
        float acc = 0.0f;
        for (uint32_t gg = 0u; gg < DSV4_MATF_GRP; gg++)
            acc += s_part[threadIdx.x * DSV4_MATF_GRP + gg];
        out[tok * out_dim + rr] = acc;
    }
}

extern "C" int ig_matmul_f32_gather_mirror_bf16(
        void *out_dev, void *mirror_dev, const void *w_dev, const void *pool_dev,
        const void *slots_dev, uint32_t in_dim, uint32_t out_dim,
        uint32_t n_tok) {
    if (!out_dev || !mirror_dev || !w_dev || !pool_dev || !slots_dev ||
        in_dim == 0 || out_dim == 0 || n_tok == 0) {
        return 0;
    }
    dim3 grid((out_dim + DSV4_MATF_ROWS - 1u) / DSV4_MATF_ROWS, n_tok, 1);
    matmul_f32_gather_mirror_bf16_kernel<<<grid, 256>>>(
            (float *)out_dev, (uint16_t *)mirror_dev, (const float *)w_dev,
            (const float *)pool_dev, (const uint32_t *)slots_dev, in_dim,
            out_dim, n_tok);
    return cuda_ok(cudaGetLastError(), "matmul f32 gather mirror bf16 launch");
}

/* E4/E5 shared prologue: read the bf16 row with the ig_unpack_bf16 rule
 * (left shift by 16), write the same f32 mirror, and accumulate the sum of
 * squares in the rms_norm_weight_kernel order. Per-row block, 256 threads. */
__device__ static __forceinline__ void unpack_row_sum(
        const uint16_t *xr16, float *mrow, uint32_t n, float *sum_out) {
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __uint_as_float((uint32_t)xr16[i] << 16);
        mrow[i] = v;
        sum += v * v;
    }
    *sum_out = sum;
}

/* E4: ig_unpack_bf16 into mirror fused with the following ig_rms_norm into
 * out (same rows). Both outputs are byte-identical to the legacy pair. */
__global__ static void unpack_rms_norm_kernel(
        float *out, float *mirror, const uint16_t *x, const float *w,
        uint32_t n, uint32_t rows, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t *xr16 = x + (uint64_t)row * n;
    float *mrow = mirror + (uint64_t)row * n;
    float *orow = out + (uint64_t)row * n;
    float sum = 0.0f;
    unpack_row_sum(xr16, mrow, n, &sum);
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = mrow[i] * scale * w[i];
    }
}

extern "C" int ig_unpack_rms_norm(
        void *out_dev, void *mirror_dev, const void *x_dev, const void *w_dev,
        uint32_t n, uint32_t rows, float eps) {
    if (!out_dev || !mirror_dev || !x_dev || !w_dev || n == 0 || rows == 0) return 0;
    unpack_rms_norm_kernel<<<rows, 256>>>(
            (float *)out_dev, (float *)mirror_dev, (const uint16_t *)x_dev,
            (const float *)w_dev, n, rows, eps);
    return cuda_ok(cudaGetLastError(), "unpack rms norm launch");
}

/* E5: the same fusion against the W-ING-2/3 fused norm+quantize lane
 * (ig_rms_norm_quant_q8_0). The quantize phase is that kernel's body verbatim,
 * reading back the rows this block just wrote, so the q8_0 bytes are
 * byte-identical. */
__global__ static void unpack_rms_norm_quant_q8_0_kernel(
        float *out, int8_t *xq, float *xscale, float *mirror,
        const uint16_t *x, const float *w,
        uint32_t n, uint32_t blocks, float eps) {
    const uint32_t row = blockIdx.x;
    const uint16_t *xr16 = x + (uint64_t)row * n;
    float *mrow = mirror + (uint64_t)row * n;
    float *orow = out + (uint64_t)row * n;
    float sum = 0.0f;
    unpack_row_sum(xr16, mrow, n, &sum);
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = mrow[i] * scale * w[i];
    }
    __syncthreads();
    __shared__ float lanes[8][32];
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t blk = warp; blk < blocks; blk += (blockDim.x >> 5u)) {
        const float xv = orow[(uint64_t)blk * 32u + lane];
        lanes[warp][lane] = fabsf(xv);
        __syncwarp();
        for (uint32_t s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) lanes[warp][lane] = fmaxf(lanes[warp][lane], lanes[warp][lane + s]);
            __syncwarp();
        }
        const float d = lanes[warp][0] / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        if (lane == 0u) xscale[(uint64_t)row * blocks + blk] = d;
        int v = (int)lrintf(xv * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        xq[((uint64_t)row * blocks + blk) * 32u + lane] = (int8_t)v;
    }
}

extern "C" int ig_unpack_rms_norm_quant_q8_0(
        void *out_dev, void *xq_dev, void *xscale_dev, void *mirror_dev,
        const void *x_dev, const void *w_dev,
        uint32_t n, uint32_t rows, float eps) {
    if (!out_dev || !xq_dev || !xscale_dev || !mirror_dev || !x_dev || !w_dev) {
        return nq_refuse("null_buffer", n, rows);
    }
    if (n == 0 || rows == 0) return nq_refuse("zero_extent", n, rows);
    if (n % 256u != 0) return nq_refuse("n_not_multiple_of_256", n, rows);
    unpack_rms_norm_quant_q8_0_kernel<<<rows, 256>>>(
            (float *)out_dev, (int8_t *)xq_dev, (float *)xscale_dev,
            (float *)mirror_dev, (const uint16_t *)x_dev, (const float *)w_dev,
            n, n / 32u, eps);
    return cuda_ok(cudaGetLastError(), "unpack rms norm quant q8_0 launch");
}

/* Device-vs-legacy gate for the four merged entries: byte comparison against
 * the exact launch pair they replace (no tolerance: the claim is bitwise). */
static int fuse_ew_cmp(const char *what, const void *a, const void *b, size_t bytes) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) {
            printf("FUSE_EW_SELFTEST_FAIL %s byte %zu: %02x != %02x\n",
                   what, i, pa[i], pb[i]);
            return 0;
        }
    }
    return 1;
}

extern "C" int ig_fuse_ew_selftest(void) {
    const uint32_t n = 1024;          /* E1 element count, E4/E5 row width */
    const uint32_t rows = 2;          /* E4/E5 row count */
    const uint32_t in_dim = 1024;     /* E2 in_dim (multiple of 16) */
    const uint32_t out_dim = 24;      /* E2 out_dim (hc_attn/hc_ffn shape) */
    const uint32_t n_tok = 2;
    const float eps = 1e-5f;
    int ok = 1;
    uint32_t seed = 0x51ED2701u;
    const size_t nbytes = (size_t)n * 4u;
    const size_t ebytes = (size_t)n * 2u;
    const size_t oblk = (size_t)out_dim * in_dim * 4u;
    const size_t xblk = (size_t)n_tok * in_dim * 4u;
    const size_t omir = (size_t)n_tok * out_dim * 4u;
    const size_t mmir = (size_t)n_tok * in_dim * 2u;
    const size_t rowbytes = (size_t)n * rows * 4u;
    const size_t qblk = (size_t)rows * (n / 32u) * 4u;   /* xscale floats */
    const size_t xqbytes = (size_t)n * rows;             /* q8_0: n bytes per row */
    float *a = (float *)malloc(nbytes);
    float *b = (float *)malloc(nbytes);
    float *w = (float *)malloc(nbytes);
    float *wmat = (float *)malloc(oblk);
    float *xh = (float *)malloc(xblk);
    /* h1/h2 hold, in the E4/E5 phases: two row-sized f32 blocks, then the xq
     * bytes and the xscale block. Size them for that worst case. */
    const size_t host_bytes = 2u * rowbytes + xqbytes + 2u * qblk + 64u;
    unsigned char *h1 = (unsigned char *)malloc(host_bytes);
    unsigned char *h2 = (unsigned char *)malloc(host_bytes);
    void *a_d = NULL, *b_d = NULL, *w_d = NULL, *wmat_d = NULL, *x_d = NULL;
    void *o1_d = NULL, *o2_d = NULL, *m1_d = NULL, *m2_d = NULL;
    void *mm1_d = NULL, *mm2_d = NULL, *xb_d = NULL;
    void *q1_d = NULL, *q2_d = NULL, *s1_d = NULL, *s2_d = NULL;
    void *mm_d = NULL, *o_r_d = NULL, *mm_r_d = NULL;
    if (!a || !b || !w || !wmat || !xh || !h1 || !h2) {
        printf("FUSE_EW_SELFTEST_FAIL host alloc\n");
        ok = 0; goto done;
    }
    for (uint32_t i = 0; i < n; i++) {
        a[i] = (float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f;
        b[i] = (float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f;
        w[i] = 1.0f + 0.1f * ((float)(seed >> 8) / 8388608.0f);
    }
    for (size_t i = 0; i < oblk / 4u; i++)
        wmat[i] = 0.05f * ((float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f);
    for (size_t i = 0; i < xblk / 4u; i++)
        xh[i] = 0.2f * ((float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f);
#define EW_ALLOC(p, bytes) cuda_ok(cudaMalloc(&(p), (bytes)), "ew alloc")
    if (!EW_ALLOC(a_d, nbytes) || !EW_ALLOC(b_d, nbytes) || !EW_ALLOC(w_d, nbytes) ||
        !EW_ALLOC(wmat_d, oblk) || !EW_ALLOC(x_d, xblk) ||
        !EW_ALLOC(o1_d, rowbytes) || !EW_ALLOC(o2_d, rowbytes) ||
        !EW_ALLOC(m1_d, ebytes) || !EW_ALLOC(m2_d, ebytes) ||
        !EW_ALLOC(mm1_d, rowbytes) || !EW_ALLOC(mm2_d, rowbytes) ||
        !EW_ALLOC(xb_d, mmir) || !EW_ALLOC(q1_d, xqbytes) || !EW_ALLOC(q2_d, xqbytes) ||
        !EW_ALLOC(s1_d, qblk) || !EW_ALLOC(s2_d, qblk) ||
        !EW_ALLOC(mm_d, mmir) || !EW_ALLOC(o_r_d, rowbytes) || !EW_ALLOC(mm_r_d, mmir)) {
        printf("FUSE_EW_SELFTEST_FAIL device alloc\n");
        ok = 0; goto done;
    }
    if (cudaMemcpy(a_d, a, nbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(b_d, b, nbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w_d, w, nbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(wmat_d, wmat, oblk, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(x_d, xh, xblk, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("FUSE_EW_SELFTEST_FAIL upload\n");
        ok = 0; goto done;
    }
    /* 1. add + pack: fused vs ig_add then ig_pack_bf16 */
    if (ig_add_pack_bf16(o1_d, m1_d, a_d, b_d, n) == 0 ||
        ig_add(o2_d, a_d, b_d, n) == 0 ||
        ig_pack_bf16(m2_d, o2_d, n) == 0) {
        printf("FUSE_EW_SELFTEST_FAIL launch add_pack\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("FUSE_EW_SELFTEST_FAIL sync1\n"); ok = 0; goto done; }
    if (cudaMemcpy(h1, o1_d, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, o2_d, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + nbytes, m1_d, ebytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + nbytes, m2_d, ebytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("FUSE_EW_SELFTEST_FAIL read1\n");
        ok = 0; goto done;
    }
    ok &= fuse_ew_cmp("add_pack.add", h1, h2, nbytes);
    ok &= fuse_ew_cmp("add_pack.mirror", h1 + nbytes, h2 + nbytes, ebytes);
    /* 2. matmul_f32 + mirror vs ig_matmul_f32 then ig_pack_bf16(x) */
    if (ig_matmul_f32_mirror_bf16(mm1_d, mm_r_d, wmat_d, x_d, in_dim, out_dim, n_tok) == 0 ||
        ig_matmul_f32(mm2_d, wmat_d, x_d, in_dim, out_dim, n_tok) == 0 ||
        ig_pack_bf16(mm_d, x_d, n_tok * in_dim) == 0) {
        printf("FUSE_EW_SELFTEST_FAIL launch matmul_mirror\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("FUSE_EW_SELFTEST_FAIL sync2\n"); ok = 0; goto done; }
    if (cudaMemcpy(h1, mm1_d, omir, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, mm2_d, omir, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + rowbytes, mm_r_d, mmir, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + rowbytes, mm_d, mmir, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("FUSE_EW_SELFTEST_FAIL read2\n");
        ok = 0; goto done;
    }
    ok &= fuse_ew_cmp("matmul_mirror.out", h1, h2, omir);
    ok &= fuse_ew_cmp("matmul_mirror.mirror", h1 + rowbytes, h2 + rowbytes, mmir);
    /* 3. unpack + rms_norm: fused vs ig_unpack_bf16 then ig_rms_norm */
    if (ig_unpack_bf16(o2_d, xb_d, n * rows) == 0 ||
        ig_rms_norm(o1_d, o2_d, w_d, n, rows, eps) == 0 ||
        ig_unpack_rms_norm(mm1_d, o_r_d, xb_d, w_d, n, rows, eps) == 0) {
        printf("FUSE_EW_SELFTEST_FAIL launch unpack_norm\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("FUSE_EW_SELFTEST_FAIL sync3\n"); ok = 0; goto done; }
    if (cudaMemcpy(h1, o1_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, mm1_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + rowbytes, o_r_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + rowbytes, o2_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("FUSE_EW_SELFTEST_FAIL read3\n");
        ok = 0; goto done;
    }
    ok &= fuse_ew_cmp("unpack_norm.normed", h1, h2, rowbytes);
    ok &= fuse_ew_cmp("unpack_norm.mirror", h1 + rowbytes, h2 + rowbytes, rowbytes);
    /* 4. unpack + rms_norm + q8_0 vs ig_unpack_bf16 then ig_rms_norm_quant_q8_0 */
    if (ig_unpack_bf16(o2_d, xb_d, n * rows) == 0 ||
        ig_rms_norm_quant_q8_0(o1_d, q1_d, s1_d, o2_d, w_d, n, rows, eps) == 0 ||
        ig_unpack_rms_norm_quant_q8_0(mm1_d, q2_d, s2_d, o_r_d, xb_d, w_d, n, rows, eps) == 0) {
        printf("FUSE_EW_SELFTEST_FAIL launch unpack_norm_quant\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("FUSE_EW_SELFTEST_FAIL sync4\n"); ok = 0; goto done; }
    if (cudaMemcpy(h1, o1_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, mm1_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + rowbytes, o_r_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + rowbytes, o2_d, rowbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + 2u * rowbytes, q1_d, xqbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + 2u * rowbytes, q2_d, xqbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h1 + 2u * rowbytes + xqbytes, s1_d, qblk, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2 + 2u * rowbytes + xqbytes, s2_d, qblk, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("FUSE_EW_SELFTEST_FAIL read4\n");
        ok = 0; goto done;
    }
    ok &= fuse_ew_cmp("unpack_norm_quant.normed", h1, h2, rowbytes);
    ok &= fuse_ew_cmp("unpack_norm_quant.mirror", h1 + rowbytes, h2 + rowbytes, rowbytes);
    ok &= fuse_ew_cmp("unpack_norm_quant.xq", h1 + 2u * rowbytes, h2 + 2u * rowbytes, xqbytes);
    ok &= fuse_ew_cmp("unpack_norm_quant.xscale", h1 + 2u * rowbytes + xqbytes,
                      h2 + 2u * rowbytes + xqbytes, qblk);
    /* 5. shape contract: the norm+quant lane keeps the n % 256 == 0 rule */
    if (ig_unpack_rms_norm_quant_q8_0(mm1_d, q2_d, s2_d, o_r_d, xb_d, w_d, n + 1u, rows, eps) != 0) {
        printf("FUSE_EW_SELFTEST_FAIL n mod 256 contract\n");
        ok = 0;
    }
#undef EW_ALLOC
done:
    cudaFree(a_d); cudaFree(b_d); cudaFree(w_d); cudaFree(wmat_d); cudaFree(x_d);
    cudaFree(o1_d); cudaFree(o2_d); cudaFree(m1_d); cudaFree(m2_d);
    cudaFree(mm1_d); cudaFree(mm2_d); cudaFree(xb_d);
    cudaFree(q1_d); cudaFree(q2_d); cudaFree(s1_d); cudaFree(s2_d);
    cudaFree(mm_d); cudaFree(o_r_d); cudaFree(mm_r_d);
    free(a); free(b); free(w); free(wmat); free(xh); free(h1); free(h2);
    if (ok) printf("FUSE_EW_SELFTEST_OK\n");
    return ok ? 1 : 0;
}

/* ===== Stage-2 S2a batch-lane launch merges (IG_BATCH_FUSE_*=1) ============
 * Default off. The three entries below are launch merges of launches the
 * batch lane already issues back to back on the same data, so each one must be
 * bitwise identical to the pair/group it replaces. This selftest is the
 * in-process device gate: it runs both arms on the same synthetic inputs and
 * byte-compares the outputs (no tolerance -- the claim is bitwise). The engine
 * runs it once at load, before any capture, when any S2a switch is armed.
 *
 *   A. ig_matmul_f32_gather_mirror_bf16
 *        == ig_mhc_pool_gather + ig_matmul_f32_mirror_bf16
 *   B. ig_paged_kv_store_bf16_rows (n rows, per-row seq/pos)
 *        == n x ig_paged_kv_store_bf16
 *   C. ig_q8_0_quantize + ig_q8_0_matmul_preqn (n_tok 1/2/8)
 *        == ig_q8_0_matmul (the same dispatch against the same bytes)
 *   D. contracts: preqn refuses n_tok >= 16 (MMA/split-K lane, out of scope).
 */
static int s2a_cmp(const char *what, const void *a, const void *b, size_t bytes) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) {
            printf("BATCH_FUSE_SELFTEST_FAIL %s byte %zu: %02x != %02x\n",
                   what, i, pa[i], pb[i]);
            return 0;
        }
    }
    return 1;
}

extern "C" int ig_batch_fuse_selftest(void) {
    int ok = 1;
    uint32_t seed = 0xB2A5EED1u;
    /* A: hc control projection shape family (in_dim = n_hc * n_embd). */
    const uint32_t a_in = 1024u, a_out = 24u, a_tok = 2u;
    /* B: paged-store rows. */
    const uint32_t b_hd = 128u, b_rows = 2u, b_swa = 128u;
    const uint32_t b_seq[2] = {1u, 0u};
    const uint32_t b_pos[2] = {37u, 200u};
    /* C: q8_0 pre-quantized GEMV, n_tok in {1,2,8}. */
    const uint32_t c_in = 1024u, c_out = 64u, c_tok_max = 8u;
    const uint64_t c_wbytes = (uint64_t)c_out * (c_in / 32u) * 34u;

    float *hx = NULL, *hpool = NULL, *hw = NULL, *h1 = NULL, *h2 = NULL;
    uint32_t *hslots = NULL;
    void *slots_d = NULL, *pool_d = NULL, *w_d = NULL, *mix_d = NULL, *mir_d = NULL;
    void *mix2_d = NULL, *mir2_d = NULL, *norm_d = NULL;
    void *src_d = NULL, *swa1_d = NULL, *swa2_d = NULL, *seq_d = NULL, *pos_d = NULL;
    void *cq_w_d = NULL, *cq_x_d = NULL, *cq_xq_d = NULL, *cq_xs_d = NULL;
    void *cq_o1_d = NULL, *cq_o2_d = NULL;

    const size_t a_wbytes = (size_t)a_out * a_in * 4u;
    const size_t a_pool = (size_t)2u * a_in * 4u;
    const size_t a_outb = (size_t)a_tok * a_out * 4u;
    const size_t a_mirb = (size_t)a_tok * a_in * 2u;
    const size_t a_normb = (size_t)a_tok * a_in * 4u;
    const size_t b_srcb = (size_t)b_rows * b_hd * 4u;
    const size_t b_swab = (size_t)2u * b_swa * b_hd * 2u; /* 2 seq slots */
    const size_t c_xb = (size_t)c_tok_max * c_in * 4u;
    const size_t c_xqb = (size_t)c_tok_max * c_in;
    const size_t c_xsb = (size_t)c_tok_max * (c_in / 32u) * 4u;
    const size_t c_ob = (size_t)c_tok_max * c_out * 4u;
    const size_t hx_floats = (c_xb > b_srcb ? c_xb : b_srcb) / 4u;

    size_t hcmp = a_outb;
    if (a_mirb > hcmp) hcmp = a_mirb;
    if (b_swab > hcmp) hcmp = b_swab;
    if (c_ob > hcmp) hcmp = c_ob;
    hx = (float *)malloc(c_xb > b_srcb ? c_xb : b_srcb);
    hpool = (float *)malloc(a_pool);
    hw = (float *)malloc(a_wbytes);
    hslots = (uint32_t *)malloc(8u * 4u);
    h1 = (float *)malloc(hcmp);
    h2 = (float *)malloc(hcmp);
    if (!hx || !hpool || !hw || !hslots || !h1 || !h2) {
        printf("BATCH_FUSE_SELFTEST_FAIL host alloc\n");
        ok = 0;
        goto done;
    }
    /* hx backs the A/B source rows AND the q8_0 lane: initialize all of it so
     * no arm ever quantizes uninitialized memory (hx_floats is declared with
     * the other sizes above, before any `goto done`). */
    for (size_t i = 0; i < hx_floats; i++)
        hx[i] = 0.3f * ((float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f);
    for (size_t i = 0; i < a_pool / 4u; i++)
        hpool[i] = 0.4f * ((float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f);
    for (size_t i = 0; i < a_wbytes / 4u; i++)
        hw[i] = 0.05f * ((float)((int)(seed = seed * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f);
    hslots[0] = 1u;
    hslots[1] = 0u;

#define S2A_ALLOC(dst, bytes) do { \
        if (cudaMalloc(&(dst), (bytes)) != cudaSuccess) { \
            printf("BATCH_FUSE_SELFTEST_FAIL alloc %s\n", #dst); ok = 0; goto done; } } while (0)
    S2A_ALLOC(slots_d, 8u * 4u);
    S2A_ALLOC(pool_d, a_pool);
    S2A_ALLOC(w_d, a_wbytes);
    S2A_ALLOC(mix_d, a_outb);
    S2A_ALLOC(mir_d, a_mirb);
    S2A_ALLOC(mix2_d, a_outb);
    S2A_ALLOC(mir2_d, a_mirb);
    S2A_ALLOC(norm_d, a_normb);
    S2A_ALLOC(src_d, b_srcb);
    S2A_ALLOC(swa1_d, b_swab);
    S2A_ALLOC(swa2_d, b_swab);
    S2A_ALLOC(seq_d, 8u * 4u);
    S2A_ALLOC(pos_d, 8u * 4u);
    S2A_ALLOC(cq_w_d, c_wbytes);
    S2A_ALLOC(cq_x_d, c_xb);
    S2A_ALLOC(cq_xq_d, c_xqb);
    S2A_ALLOC(cq_xs_d, c_xsb);
    S2A_ALLOC(cq_o1_d, c_ob);
    S2A_ALLOC(cq_o2_d, c_ob);
#undef S2A_ALLOC

    if (cudaMemcpy(pool_d, hpool, a_pool, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w_d, hw, a_wbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(slots_d, hslots, 8u * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("BATCH_FUSE_SELFTEST_FAIL upload A\n");
        ok = 0; goto done;
    }
    /* A: fused vs gather + GEMM(+mirror). */
    if (ig_matmul_f32_gather_mirror_bf16(mix_d, mir_d, w_d, pool_d, slots_d,
                                         a_in, a_out, a_tok) == 0 ||
        ig_mhc_pool_gather(norm_d, pool_d, slots_d, a_in, a_tok) == 0 ||
        ig_matmul_f32_mirror_bf16(mix2_d, mir2_d, w_d, norm_d, a_in, a_out, a_tok) == 0) {
        printf("BATCH_FUSE_SELFTEST_FAIL launch A\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("BATCH_FUSE_SELFTEST_FAIL syncA\n"); ok = 0; goto done; }
    if (cudaMemcpy(h1, mix_d, a_outb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, mix2_d, a_outb, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("BATCH_FUSE_SELFTEST_FAIL readA1\n"); ok = 0; goto done;
    }
    ok &= s2a_cmp("hc_pre_gemm.mix", h1, h2, a_outb);
    if (cudaMemcpy(h1, mir_d, a_mirb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h2, mir2_d, a_mirb, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("BATCH_FUSE_SELFTEST_FAIL readA2\n"); ok = 0; goto done;
    }
    ok &= s2a_cmp("hc_pre_gemm.mirror", h1, h2, a_mirb);

    /* B: fused rows vs n single-row launches. */
    if (cudaMemcpy(src_d, hx, b_srcb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(seq_d, b_seq, b_rows * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(pos_d, b_pos, b_rows * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(swa1_d, 0, b_swab) != cudaSuccess ||
        cudaMemset(swa2_d, 0, b_swab) != cudaSuccess) {
        printf("BATCH_FUSE_SELFTEST_FAIL upload B\n"); ok = 0; goto done;
    }
    if (ig_paged_kv_store_bf16_rows(swa1_d, src_d, 0u, b_hd,
                                    (const uint32_t *)seq_d,
                                    (const uint32_t *)pos_d, 0u, b_swa,
                                    b_rows) == 0 ||
        ig_paged_kv_store_bf16(swa2_d, src_d, b_hd, b_seq[0],
                               (const uint32_t *)pos_d, 0u, b_swa) == 0 ||
        ig_paged_kv_store_bf16(swa2_d,
                               (const char *)src_d + (size_t)b_hd * 4u, b_hd,
                               b_seq[1], (const uint32_t *)pos_d, 1u,
                               b_swa) == 0) {
        printf("BATCH_FUSE_SELFTEST_FAIL launch B\n"); ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("BATCH_FUSE_SELFTEST_FAIL syncB\n"); ok = 0; goto done; }
    {
        unsigned char *hb1 = (unsigned char *)h1, *hb2 = (unsigned char *)h2;
        /* reuse the f32 host buffers: b_swab is small and h1/h2 are >= c_ob. */
        if (cudaMemcpy(hb1, swa1_d, b_swab, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hb2, swa2_d, b_swab, cudaMemcpyDeviceToHost) != cudaSuccess) {
            printf("BATCH_FUSE_SELFTEST_FAIL readB\n"); ok = 0; goto done;
        }
        ok &= s2a_cmp("paged_kv_store_rows", hb1, hb2, b_swab);
    }

    /* C: shared q8_0 lane + preqn vs ig_q8_0_matmul, n_tok in {1,2,8}. */
    if (cudaMemcpy(cq_w_d, hw, c_wbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(cq_x_d, hx, c_xb, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("BATCH_FUSE_SELFTEST_FAIL upload C\n"); ok = 0; goto done;
    }
    {
        const uint32_t toks[3] = {1u, 2u, 8u};
        for (uint32_t ti = 0; ti < 3u; ti++) {
            const uint32_t n_tok = toks[ti];
            const size_t ob = (size_t)n_tok * c_out * 4u;
            if (ig_q8_0_quantize(cq_xq_d, cq_xs_d, cq_x_d, c_in, n_tok) == 0 ||
                ig_q8_0_matmul_preqn(cq_o1_d, cq_w_d, cq_xq_d, cq_xs_d,
                                     c_in, c_out, n_tok) == 0 ||
                ig_q8_0_matmul(cq_o2_d, cq_w_d, cq_x_d, c_in, c_out, n_tok) == 0) {
                printf("BATCH_FUSE_SELFTEST_FAIL launch C n_tok=%u\n", n_tok);
                ok = 0; goto done;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                printf("BATCH_FUSE_SELFTEST_FAIL syncC n_tok=%u\n", n_tok);
                ok = 0; goto done;
            }
            if (cudaMemcpy(h1, cq_o1_d, ob, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h2, cq_o2_d, ob, cudaMemcpyDeviceToHost) != cudaSuccess) {
                printf("BATCH_FUSE_SELFTEST_FAIL readC n_tok=%u\n", n_tok);
                ok = 0; goto done;
            }
            if (!s2a_cmp(n_tok == 1u ? "preqn.n_tok1"
                         : (n_tok == 2u ? "preqn.n_tok2" : "preqn.n_tok8"),
                         h1, h2, ob)) {
                printf("BATCH_FUSE_SELFTEST_FAIL preqn n_tok=%u mismatch\n", n_tok);
                ok = 0;
            }
        }
    }
    /* D: contract -- the MMA/split-K lane is refused, never guessed. */
    if (ig_q8_0_matmul_preqn(cq_o1_d, cq_w_d, cq_xq_d, cq_xs_d,
                             c_in, c_out, 16u) != 0) {
        printf("BATCH_FUSE_SELFTEST_FAIL preqn accepted n_tok=16\n");
        ok = 0;
    }
done:
    cudaFree(slots_d); cudaFree(pool_d); cudaFree(w_d);
    cudaFree(mix_d); cudaFree(mir_d); cudaFree(mix2_d); cudaFree(mir2_d);
    cudaFree(norm_d); cudaFree(src_d); cudaFree(swa1_d); cudaFree(swa2_d);
    cudaFree(seq_d); cudaFree(pos_d);
    cudaFree(cq_w_d); cudaFree(cq_x_d); cudaFree(cq_xq_d); cudaFree(cq_xs_d);
    cudaFree(cq_o1_d); cudaFree(cq_o2_d);
    free(hx); free(hpool); free(hw); free(hslots); free(h1); free(h2);
    if (ok) printf("BATCH_FUSE_SELFTEST_OK\n");
    return ok ? 1 : 0;
}

/* ===== Stage-2 round-5 D1: fused norm+quant device gate (IG_NORMQ_FUSE=1) ===
 * Default off. `ig_rms_norm_quant_q8_0` must reproduce `ig_rms_norm` followed
 * by `ig_q8_0_quantize` BYTE FOR BYTE: the normalized f32 rows, the q8_0 codes
 * and the f32 block scales. Both arms run on the same synthetic rows for
 * several (n, rows) pairs -- including a zero row, a tiny-magnitude row and a
 * single-spike row -- and the negative controls must DIFFER, so a green run
 * cannot come from a comparison that never sees a difference.
 *
 * The engine calls this once at model init when the switch is armed
 * (`NORMQ_FUSE_SELFTEST_OK`), before any capture; a mismatch is fatal there.
 *
 * BOTH comparators below are HOST code: `a` and `b` must be host allocations.
 * Handing one a `cudaMalloc` pointer does not compare anything -- it faults the
 * host process (SIGSEGV / core dump), which is the round-6 close-out crash: the
 * third negative control used to pass the device-side `sbad_d` in here, so a
 * `IG_NORMQ_FUSE=1` run died at model init, right after `NORMQ_FUSE_ARMED` and
 * before any forward. A device-side artefact must be copied back first (see
 * `nq_one`'s control 3), and `tests/normq_gate_source.rs` pins that invariant on
 * the shipped source.
 */
static int nq_cmp(const char *what, const void *a, const void *b, size_t bytes) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) {
            printf("NORMQ_FUSE_SELFTEST_FAIL %s byte %zu: %02x != %02x\n",
                   what, i, pa[i], pb[i]);
            return 0;
        }
    }
    return 1;
}

/* Negative-control twin: "the comparison sees this difference". Host pointers
 * only (see the header comment above). */
static int nq_differs(const char *what, const void *a, const void *b, size_t bytes) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < bytes; i++) {
        if (pa[i] != pb[i]) return 1;
    }
    printf("NORMQ_FUSE_SELFTEST_FAIL %s: the negative control did not differ (the comparison is vacuous)\n",
           what);
    return 0;
}

static int nq_one(uint32_t n, uint32_t rows, uint32_t *seed) {
    const uint32_t blocks = n / 32u;
    const size_t xb = (size_t)rows * n * 4u;
    const size_t nb = (size_t)rows * n * 4u;
    const size_t qb = (size_t)rows * blocks * 32u;
    const size_t sb = (size_t)rows * blocks * 4u;
    const float eps = 1.0e-6f;
    float *hx = NULL, *hw = NULL;
    float *h_nf = NULL, *h_nr = NULL;      /* normed: fused / separate */
    float *h_qa = NULL, *h_qb = NULL;      /* xq:     fused / separate */
    float *h_sa = NULL, *h_sb = NULL;      /* xscale: fused / separate */
    float *h_sc = NULL;                    /* xscale: device round-trip of the
                                            * flipped reference (host copy) */
    void *x_d = NULL, *w_d = NULL, *nf_d = NULL, *nq_d = NULL;
    void *q1_d = NULL, *s1_d = NULL, *n2_d = NULL, *q2_d = NULL, *s2_d = NULL;
    void *sbad_d = NULL;
    int ok = 1;

    hx = (float *)malloc(xb);
    hw = (float *)malloc((size_t)(n + 1u) * 4u);   /* +1 for the shift control */
    h_nf = (float *)malloc(nb);
    h_nr = (float *)malloc(nb);
    h_qa = (float *)malloc(qb);
    h_qb = (float *)malloc(qb);
    h_sa = (float *)malloc(sb);
    h_sb = (float *)malloc(sb);
    h_sc = (float *)malloc(sb);
    if (!hx || !hw || !h_nf || !h_nr || !h_qa || !h_qb || !h_sa || !h_sb || !h_sc) {
        printf("NORMQ_FUSE_SELFTEST_FAIL host alloc\n");
        free(hx); free(hw); free(h_nf); free(h_nr);
        free(h_qa); free(h_qb); free(h_sa); free(h_sb); free(h_sc);
        return 0;
    }
    /* Rows: 0 = plain random, 1 = all zeros, 2 = tiny magnitudes, every later
     * one = a single spike over a small random floor. */
    for (uint32_t t = 0; t < rows; t++) {
        for (uint32_t i = 0; i < n; i++) {
            float v;
            if (t == 1u) {
                v = 0.0f;
            } else if (t == 2u) {
                v = 1.0e-30f * (wing23_randf(seed) - 0.5f);
            } else if (t >= 3u) {
                v = 1.0e-3f * (wing23_randf(seed) - 0.5f);
                if (i == (n / 3u)) v = 9.5f;
            } else {
                v = wing23_randf(seed) - 0.5f;
            }
            hx[(size_t)t * n + i] = v;
        }
    }
    for (uint32_t i = 0; i < n; i++) hw[i] = 1.0f + 0.1f * (wing23_randf(seed) - 0.5f);
    hw[n] = hw[0] + 0.25f;   /* the shifted window's first weight */

#define NQ_ALLOC(dst, bytes) do { \
        if (cudaMalloc(&(dst), (bytes)) != cudaSuccess) { \
            printf("NORMQ_FUSE_SELFTEST_FAIL alloc %s\n", #dst); ok = 0; goto done; } } while (0)
    NQ_ALLOC(x_d, xb);
    NQ_ALLOC(w_d, (size_t)(n + 1u) * 4u);
    NQ_ALLOC(nf_d, nb);
    NQ_ALLOC(nq_d, nb);
    NQ_ALLOC(q1_d, qb);
    NQ_ALLOC(s1_d, sb);
    NQ_ALLOC(n2_d, nb);
    NQ_ALLOC(q2_d, qb);
    NQ_ALLOC(s2_d, sb);
    NQ_ALLOC(sbad_d, sb);
#undef NQ_ALLOC
    if (cudaMemcpy(x_d, hx, xb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w_d, hw, (size_t)(n + 1u) * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
        printf("NORMQ_FUSE_SELFTEST_FAIL upload n=%u rows=%u\n", n, rows);
        ok = 0; goto done;
    }
    /* A: the fused entry. B: the separate pair it replaces. */
    if (ig_rms_norm_quant_q8_0(nf_d, q1_d, s1_d, x_d, w_d, n, rows, eps) == 0 ||
        ig_rms_norm(nq_d, x_d, w_d, n, rows, eps) == 0 ||
        ig_q8_0_quantize(q2_d, s2_d, nq_d, n, rows) == 0) {
        printf("NORMQ_FUSE_SELFTEST_FAIL launch n=%u rows=%u\n", n, rows);
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        printf("NORMQ_FUSE_SELFTEST_FAIL sync n=%u rows=%u\n", n, rows);
        ok = 0; goto done;
    }
    if (cudaMemcpy(h_nf, nf_d, nb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_nr, nq_d, nb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_qa, q1_d, qb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_qb, q2_d, qb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_sa, s1_d, sb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_sb, s2_d, sb, cudaMemcpyDeviceToHost) != cudaSuccess) {
        printf("NORMQ_FUSE_SELFTEST_FAIL read n=%u rows=%u\n", n, rows);
        ok = 0; goto done;
    }
    ok &= nq_cmp("normed", h_nf, h_nr, nb);
    ok &= nq_cmp("xq", h_qa, h_qb, qb);
    ok &= nq_cmp("xscale", h_sa, h_sb, sb);
    /* The zero row must quantize to a zero scale (and therefore zero codes):
     * the two arms agreeing on garbage would still be a bug. */
    if (rows > 1u) {
        if (((const float *)h_sb)[(size_t)1 * blocks] != 0.0f) {
            printf("NORMQ_FUSE_SELFTEST_FAIL zero row xscale %g != 0\n",
                   (double)((const float *)h_sb)[(size_t)1 * blocks]);
            ok = 0;
        }
    }
    /* Negative controls: each one MUST be seen as a difference. */
    {
        /* 1: a perturbed eps must change the normalized f32 rows. */
        if (ig_rms_norm(n2_d, x_d, w_d, n, rows, 1.0f) == 0 ||
            cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_nr, n2_d, nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            printf("NORMQ_FUSE_SELFTEST_FAIL neg eps launch n=%u rows=%u\n", n, rows);
            ok = 0; goto done;
        }
        ok &= nq_differs("neg.eps", h_nf, h_nr, nb);
        /* 2: an off-by-one weight window must change the normalized rows. */
        if (ig_rms_norm(n2_d, x_d, (const char *)w_d + 4, n, rows, eps) == 0 ||
            cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(h_nr, n2_d, nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            printf("NORMQ_FUSE_SELFTEST_FAIL neg wshift launch n=%u rows=%u\n", n, rows);
            ok = 0; goto done;
        }
        ok &= nq_differs("neg.wshift", h_nf, h_nr, nb);
        /* 3: one flipped byte in the reference xscale must be seen. The flip
         * travels through the device (`sbad_d`) and is read BACK into a host
         * buffer before the comparison: `nq_differs` is host code, so handing
         * it `sbad_d` was the round-6 close-out SIGSEGV (core dump at model
         * init, before any forward). A host-vs-host compare still proves the
         * flipped byte survived the round trip, so the control is not vacuous. */
        memcpy(h_sb, h_sa, sb);
        ((unsigned char *)h_sb)[0] ^= 0x01u;
        if (cudaMemcpy(sbad_d, h_sb, sb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(h_sc, sbad_d, sb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            printf("NORMQ_FUSE_SELFTEST_FAIL neg xscale round trip n=%u rows=%u\n", n, rows);
            ok = 0; goto done;
        }
        ok &= nq_differs("neg.xscale", h_sa, h_sc, sb);
    }
done:
    cudaFree(x_d); cudaFree(w_d); cudaFree(nf_d); cudaFree(nq_d);
    cudaFree(q1_d); cudaFree(s1_d); cudaFree(n2_d); cudaFree(q2_d); cudaFree(s2_d);
    cudaFree(sbad_d);
    free(hx); free(hw); free(h_nf); free(h_nr);
    free(h_qa); free(h_qb); free(h_sa); free(h_sb); free(h_sc);
    return ok;
}

extern "C" int ig_normq_fuse_selftest(void) {
    /* Every n is a multiple of 256 (the entry's contract); the row counts cover
     * a single row, the zero/tiny pair, the spike rows and the eight-row decode
     * width. */
    static const uint32_t shapes[3][2] = {{256u, 2u}, {1024u, 8u}, {4096u, 3u}};
    uint32_t seed = 0xD1F05E7u;
    int ok = 1;
    for (uint32_t s = 0; s < 3u; s++) {
        ok &= nq_one(shapes[s][0], shapes[s][1], &seed);
    }
    /* Contract: an n that is not a multiple of 256 is refused, never guessed.
     * The probe arms `nq_refusal_quiet` so the refusal it asks for cannot be
     * mistaken for a lane failure, and it witnesses the refusal through the
     * counter (a bare `== 0` could come from any other early return). */
    {
        void *a = NULL, *b = NULL, *c = NULL, *x = NULL, *w = NULL;
        int refused = 1;
        if (cudaMalloc(&a, 4096) == cudaSuccess && cudaMalloc(&b, 4096) == cudaSuccess &&
            cudaMalloc(&c, 4096) == cudaSuccess && cudaMalloc(&x, 4096) == cudaSuccess &&
            cudaMalloc(&w, 4096) == cudaSuccess) {
            const unsigned before = nq_refusals;
            nq_refusal_quiet = 1;
            refused = (ig_rms_norm_quant_q8_0(a, b, c, x, w, 250u, 1u, 1.0e-6f) == 0) &&
                      (nq_refusals == before + 1u);
            nq_refusal_quiet = 0;
        }
        if (!refused) {
            printf("NORMQ_FUSE_SELFTEST_FAIL n mod 256 contract\n");
            ok = 0;
        }
        cudaFree(a); cudaFree(b); cudaFree(c); cudaFree(x); cudaFree(w);
    }
    if (ok) printf("NORMQ_FUSE_SELFTEST_OK\n");
    return ok ? 1 : 0;
}
