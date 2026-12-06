/* dense_lt_cabi.cu - cuBLASLt fp8 (e4m3) dense GEMM C ABI for the SO-4 batch
 * lane. See dense_lt_cabi.h for the contract and dense_lt_plan.h for the
 * descriptor derivation / quantization reference this TU executes.
 *
 * Numeric shape of the path (the bench's, bench/so4-dense-fp8-bench.cu):
 *   A activation fp8 e4m3, row-major [M][K] (row stride lda)
 *   B weight     fp8 e4m3, row-major [N][K] (ld = K), op T
 *   C/D          bf16 [M][N] (row stride ldd), beta = 0
 *   accumulation fp32, epilogue alpha (host scalar), output bf16
 * The per-tensor scales are folded into alpha = act_scale * weight_scale, so
 * the cuBLASLt descriptors carry no scale attributes (the bench validated this
 * exact wiring; the scale only changes the host alpha value).
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include "dense_lt_cabi.h"
#include "dense_lt_plan.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#if defined(__has_include)
#  if __has_include(<cublasLt.h>)
#    include <cublasLt.h>
#    define DS_LT_HAVE_CUBLASLT 1
#  endif
#endif
#ifndef DS_LT_HAVE_CUBLASLT
#  define DS_LT_HAVE_CUBLASLT 0
#endif

namespace {

// The bench's single fixed workspace (--ws-mb=64 default). One buffer serves
// every plan because the calls are stream-ordered; the ABI refuses a plan whose
// heuristic algorithm needs more instead of growing it (growth would have to
// happen inside the recorded region on a cache miss).
constexpr size_t kWsBytes = 64ull << 20;

thread_local char g_err[512] = {0};
// Status symbol of the last failed cuBLASLt call on this thread, published in
// the device gate's FAIL line (nullptr when the last failure was not cuBLASLt).
thread_local const char* g_lt_symbol = nullptr;

int fail(int code, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
    return code;
}

// Same storage as fail(), but for paths that already have a return code of
// their own (the device gate keeps the ABI rc and wants last_error() to carry
// the diagnostic for the engine's DENSE_LT_GATE_FAIL line).
void set_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
}

void clear_err() {
    g_err[0] = '\0';
    g_lt_symbol = nullptr;
}

const char* lt_status_name(cublasStatus_t s) {
#if DS_LT_HAVE_CUBLASLT
    switch (s) {
        case CUBLAS_STATUS_SUCCESS: return "SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "LICENSE_ERROR";
        default: return "UNKNOWN";
    }
#else
    (void)s;
    return "NO_CUBLASLT";
#endif
}

// cuBLASLt-call failure: keep the status symbol both in the message (as before)
// and in g_lt_symbol, so the gate can print `lt_status=<SYMBOL>` as its own
// field instead of only embedding it in the free-form error text.
int fail_lt(int code, cublasStatus_t st, const char* fmt, ...) {
    char msg[192];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    g_lt_symbol = lt_status_name(st);
    return fail(code, "%s: %s", msg, g_lt_symbol);
}

const char* cuda_status_name(cudaError_t e) { return cudaGetErrorString(e); }

// Symbol form for the gate line (cudaErrorInvalidValue, ...); cudaGetErrorName
// is the API that publishes the enum spelling, cudaGetErrorString the sentence.
const char* cuda_status_symbol(cudaError_t e) {
#if CUDART_VERSION >= 10000
    const char* name = cudaGetErrorName(e);
    return name != nullptr ? name : "cudaErrorUnknown";
#else
    (void)e;
    return "cudaErrorUnknown";
#endif
}

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// e4m3 encode of x*scale (saturating). One element per thread is enough for
// the activation sizes here (<= 32K rows x 4K) and keeps the kernel portable
// across every arch build.rs emits (the header has a software fallback below
// sm_89, where this path is never armed).
__global__ void lt_act_quant_kernel(unsigned char* out, const float* src,
                                    unsigned long long n, float scale) {
    const unsigned long long i =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (unsigned char)__nv_cvt_float_to_fp8(src[i] * scale,
                                                  __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float warp_max_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(~0u, v, off));
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(~0u, v, off);
    return v;
}

__device__ __forceinline__ unsigned int warp_sum_u(unsigned int v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(~0u, v, off);
    return v;
}

__device__ __forceinline__ unsigned long long warp_sum_ull(unsigned long long v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(~0u, v, off);
    return v;
}

// Block reductions used by the per-row weight kernels: one block owns one
// output row, so every reduction here is intra-row by construction (no atomics,
// no cross-row coupling). Every thread of the block must reach each call, and
// each shared buffer serves exactly one call (the barrier that publishes round
// 1's partials is also what a second call on the same buffer would need).
__device__ __forceinline__ float block_max_f(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_max_f(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float m = smem[0];
    for (int w = 1; w < nw; w++) m = fmaxf(m, smem[w]);
    return m;
}

__device__ __forceinline__ unsigned int block_sum_u(unsigned int v, unsigned int* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum_u(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    unsigned int s = smem[0];
    for (int w = 1; w < nw; w++) s += smem[w];
    return s;
}

__device__ __forceinline__ double block_sum_d(double v, double* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    double s = smem[0];
    for (int w = 1; w < nw; w++) s += smem[w];
    return s;
}

__device__ __forceinline__ unsigned long long block_sum_ull(unsigned long long v,
                                                            unsigned long long* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum_ull(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    unsigned long long s = smem[0];
    for (int w = 1; w < nw; w++) s += smem[w];
    return s;
}

// Per-output-channel weight scaling, pass 1: one block per output row decodes
// the row's q8_0 blocks and reduces that row's amax (over all k). Rows never
// share a scale, which is the whole point of the v2 change: a single
// per-tensor scale spends the range on the loudest row and pushes every
// quieter row toward the e4m3 subnormal floor. Non-finite values are counted so
// the load path can refuse the tensor instead of quantizing garbage.
__global__ void lt_w_row_amax_kernel(const unsigned char* __restrict__ q8,
                                     unsigned int blocks_per_row,
                                     float* __restrict__ amax_out,
                                     unsigned int* __restrict__ bad_out) {
    __shared__ float smax[32];
    __shared__ unsigned int sbad[32];
    const unsigned int row = blockIdx.x;
    const unsigned char* rp =
        q8 + (size_t)row * blocks_per_row * ig_lt::kQ8BlockBytes;
    float mx = 0.0f;
    unsigned int bad = 0;
    for (unsigned int b = threadIdx.x; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = rp + (size_t)b * ig_lt::kQ8BlockBytes;
        const float s = __half2float(__ushort_as_half(*(const unsigned short*)blk));
        for (int i = 0; i < 32; i++) {
            const float v = s * (float)((const signed char*)blk)[2 + i];
            if (!isfinite(v)) bad++;
            mx = fmaxf(mx, fabsf(v));
        }
    }
    mx = block_max_f(mx, smax);
    bad = block_sum_u(bad, sbad);
    if (threadIdx.x == 0) {
        amax_out[row] = mx;
        if (bad) atomicAdd(bad_out, bad);
    }
}

// Per-output-channel weight scaling, pass 2: one block per output row encodes
// the row with its own multiplier (enc[row]), writes the e4m3 codes and
// accumulates the row's quantize/dequantize statistics. The per-row sums are
// written (not atomically added) so the host can report the worst row as well
// as the whole-tensor number: a row that fell into the subnormal range shows up
// in the row figure long before it moves the global one.
__global__ void lt_w_row_quant_kernel(unsigned char* __restrict__ out,
                                      const unsigned char* __restrict__ q8,
                                      unsigned int blocks_per_row,
                                      const float* __restrict__ enc,
                                      double* __restrict__ row_sq,
                                      double* __restrict__ row_err,
                                      unsigned long long* __restrict__ row_sat) {
    __shared__ double ssq[32];
    __shared__ double serr[32];
    __shared__ unsigned long long ssat[32];
    const unsigned int row = blockIdx.x;
    const float e = enc[row];
    const unsigned char* rp =
        q8 + (size_t)row * blocks_per_row * ig_lt::kQ8BlockBytes;
    unsigned char* op = out + (size_t)row * blocks_per_row * ig_lt::kQ8Block;
    double sq = 0.0;
    double err = 0.0;
    unsigned long long sat = 0;
    for (unsigned int b = threadIdx.x; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = rp + (size_t)b * ig_lt::kQ8BlockBytes;
        unsigned char* dst = op + (size_t)b * ig_lt::kQ8Block;
        const float s = __half2float(__ushort_as_half(*(const unsigned short*)blk));
        for (int i = 0; i < 32; i++) {
            const float x = s * (float)((const signed char*)blk)[2 + i];
            const float scaled = x * e;
            if (fabsf(scaled) > ig_lt::kE4M3Max) sat++;
            const unsigned char code = (unsigned char)__nv_cvt_float_to_fp8(
                scaled, __NV_SATFINITE, __NV_E4M3);
            dst[i] = code;
            const float back =
                __half2float(__ushort_as_half(__nv_cvt_fp8_to_halfraw(
                    (__nv_fp8_storage_t)code, __NV_E4M3).x)) /
                e;
            const double d = (double)back - (double)x;
            sq += (double)x * (double)x;
            err += d * d;
        }
    }
    sq = block_sum_d(sq, ssq);
    err = block_sum_d(err, serr);
    sat = block_sum_ull(sat, ssat);
    if (threadIdx.x == 0) {
        row_sq[row] = sq;
        row_err[row] = err;
        row_sat[row] = sat;
    }
}

// Post-scale epilogue: one thread per output element, in place, in the same
// stream as the GEMM that produced it. D is bf16 (the bench-validated cuBLASLt
// output type), so the kernel rounds once: read bf16, multiply by the value's
// output-channel factor in f32, round back to bf16. The padding columns
// [n, ldd) of a strided view are skipped and never written (the 2026-10-20
// out-of-bounds epilogue incident is the reason this is spelled out).
__global__ void lt_post_scale_kernel(__nv_bfloat16* __restrict__ d,
                                     const float* __restrict__ w_scale,
                                     unsigned int n, unsigned int ldd) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y;
    if (j >= n) return;
    const size_t off = (size_t)i * ldd + j;
    d[off] = __float2bfloat16(__bfloat162float(d[off]) * w_scale[j]);
}

// ---------------------------------------------------------------------------
// W0: int8 (s8 x s8 -> s32) path kernels
// ---------------------------------------------------------------------------

// Int8 weight conversion, pass 2: one block per output row encodes the decoded
// q8_0 row with that row's factor (per-row mode) or with the single tensor
// factor (per-tensor mode -- the caller fills enc[] with n copies, so this
// kernel has exactly one addressing rule). The row's quantize/dequantize sums
// are written, not atomically added, so the load path can report the worst
// output channel as well as the whole-tensor number.
__global__ void lt_i8_w_pack_kernel(signed char* __restrict__ out,
                                    const unsigned char* __restrict__ q8,
                                    unsigned int blocks_per_row,
                                    const float* __restrict__ enc,
                                    double* __restrict__ row_sq,
                                    double* __restrict__ row_err,
                                    unsigned long long* __restrict__ row_sat) {
    __shared__ double ssq[32];
    __shared__ double serr[32];
    __shared__ unsigned long long ssat[32];
    const unsigned int row = blockIdx.x;
    const float e = enc[row];
    const float deq = 1.0f / e;
    const unsigned char* rp =
        q8 + (size_t)row * blocks_per_row * ig_lt::kQ8BlockBytes;
    signed char* op = out + (size_t)row * blocks_per_row * ig_lt::kQ8Block;
    double sq = 0.0;
    double err = 0.0;
    unsigned long long sat = 0;
    for (unsigned int b = threadIdx.x; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = rp + (size_t)b * ig_lt::kQ8BlockBytes;
        signed char* dst = op + (size_t)b * ig_lt::kQ8Block;
        const float s = __half2float(__ushort_as_half(*(const unsigned short*)blk));
        for (int i = 0; i < 32; i++) {
            const float x = s * (float)((const signed char*)blk)[2 + i];
            const float scaled = x * e;
            if (fabsf(scaled) > ig_lt::kI8Max) sat++;
            const signed char code = (signed char)ig_lt::i8_code(scaled);
            dst[i] = code;
            const double d = (double)((float)code * deq) - (double)x;
            sq += (double)x * (double)x;
            err += d * d;
        }
    }
    sq = block_sum_d(sq, ssq);
    err = block_sum_d(err, serr);
    sat = block_sum_ull(sat, ssat);
    if (threadIdx.x == 0) {
        row_sq[row] = sq;
        row_err[row] = err;
        row_sat[row] = sat;
    }
}

// Activation quantization, pass 1: one partial max per block. A max reduction is
// order-independent, so the sequence is deterministic without atomics and needs
// no zeroed accumulator (the fp8 path's fixed-scale quantizer needs neither).
__global__ void lt_i8_act_amax_kernel(const float* __restrict__ src,
                                      unsigned long long n,
                                      float* __restrict__ part) {
    __shared__ float smax[32];
    float mx = 0.0f;
    for (unsigned long long i =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x)
        mx = fmaxf(mx, fabsf(src[i]));
    mx = block_max_f(mx, smax);
    if (threadIdx.x == 0) part[blockIdx.x] = mx;
}

// Activation quantization, pass 2: every block re-reduces the (<= 256) partial
// maxima to the SAME tile amax -- identical arithmetic order, so every block
// derives the same bit pattern -- block 0 publishes the DEQUANTIZATION factor in
// `scale_out[0]` (what the epilogue multiplies by, never the encoder; see
// ig_lt::i8_act_factors), and the grid quantizes its own chunk with the encoder.
// Block 0 writing the slot while others never read it is safe; the consumer of
// that slot is a later kernel in the same stream.
__global__ void lt_i8_act_quant_kernel(signed char* __restrict__ out,
                                       const float* __restrict__ src,
                                       unsigned long long n,
                                       const float* __restrict__ part,
                                       unsigned int npart,
                                       float* __restrict__ scale_out) {
    const ig_lt::I8ActFactors f = ig_lt::i8_act_factors(part, npart);
    if (blockIdx.x == 0 && threadIdx.x == 0) scale_out[0] = f.slot;
    for (unsigned long long i =
             (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x)
        out[i] = (signed char)ig_lt::i8_code(src[i] * f.enc);
}

// The int8 epilogue: s32 accumulator -> f32 output with the dequantization
// product applied. One thread per output element, D addressed as [m][ldd] row
// major (the caller's view) and the scratch s32 as [m][n] tight. Columns
// [n, ldd) are never written (the 2026-10-20 out-of-bounds epilogue incident is
// the reason the int8 path keeps the same spelling).
__global__ void lt_i8_epilogue_kernel(float* __restrict__ d_f32,
                                     const int* __restrict__ c_i32,
                                     const float* __restrict__ a_scale,
                                     const float* __restrict__ w_scale,
                                     unsigned int n, unsigned int ldd) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y;
    if (j >= n) return;
    const float s = a_scale[0] * w_scale[j];
    d_f32[(size_t)i * ldd + j] = (float)c_i32[(size_t)i * n + j] * s;
}

// ---------------------------------------------------------------------------
// S-Fr3: bf16 (bf16 x bf16 -> f32) path kernels
// ---------------------------------------------------------------------------

// One bf16 round, shared by both weight packers and the activation cast. The
// device conversion is CUDA's own round-nearest-even (`__float2bfloat16`); the
// host reference in dense_lt_plan.h reproduces it bit-exactly (bf16_bits) and
// selftest_bf16 pins the two against each other over the whole encoding range,
// so the reported rel-RMS and the device bytes cannot drift apart.
__device__ __forceinline__ float bf16_rne(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// Weight conversion, q8_0 container -> bf16: one block per output row decodes
// that row's q8_0 blocks (f16 block scale * int8 code, the container's own f32
// dequant), rounds each value once to bf16 and accumulates the row's error
// against the f32 value it came from. No per-row factor exists here -- the
// block scales are already inside the decoded value -- so the whole conversion
// is ONE pass (unlike the fp8/int8 arms, which need an amax pass first).
__global__ void lt_bf16_q8_pack_kernel(__nv_bfloat16* __restrict__ out,
                                       const unsigned char* __restrict__ q8,
                                       unsigned int blocks_per_row,
                                       double* __restrict__ row_sq,
                                       double* __restrict__ row_err,
                                       float* __restrict__ row_abs,
                                       unsigned int* __restrict__ bad_out) {
    __shared__ double ssq[32];
    __shared__ double serr[32];
    __shared__ float sabs[32];
    __shared__ unsigned int sbad[32];
    const unsigned int row = blockIdx.x;
    const unsigned char* rp =
        q8 + (size_t)row * blocks_per_row * ig_lt::kQ8BlockBytes;
    __nv_bfloat16* op = out + (size_t)row * blocks_per_row * ig_lt::kQ8Block;
    double sq = 0.0;
    double err = 0.0;
    float amax_err = 0.0f;
    unsigned int bad = 0;
    for (unsigned int b = threadIdx.x; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = rp + (size_t)b * ig_lt::kQ8BlockBytes;
        __nv_bfloat16* dst = op + (size_t)b * ig_lt::kQ8Block;
        const float s = __half2float(__ushort_as_half(*(const unsigned short*)blk));
        for (int i = 0; i < 32; i++) {
            const float x = s * (float)((const signed char*)blk)[2 + i];
            if (!isfinite(x)) bad++;
            const float back = bf16_rne(x);
            dst[i] = __float2bfloat16(x);
            const double d = (double)back - (double)x;
            sq += (double)x * (double)x;
            err += d * d;
            amax_err = fmaxf(amax_err, fabsf((float)d));
        }
    }
    sq = block_sum_d(sq, ssq);
    err = block_sum_d(err, serr);
    amax_err = block_max_f(amax_err, sabs);
    bad = block_sum_u(bad, sbad);
    if (threadIdx.x == 0) {
        row_sq[row] = sq;
        row_err[row] = err;
        row_abs[row] = amax_err;
        if (bad) atomicAdd(bad_out, bad);
    }
}

// Weight conversion, f32 tensor -> bf16: the idx_proj site's real dtype. Same
// per-row block shape and the same statistics as the q8_0 packer, so the two
// report comparable numbers (the only difference is where the f32 value came
// from).
__global__ void lt_bf16_f32_pack_kernel(__nv_bfloat16* __restrict__ out,
                                        const float* __restrict__ src,
                                        unsigned int k,
                                        double* __restrict__ row_sq,
                                        double* __restrict__ row_err,
                                        float* __restrict__ row_abs,
                                        unsigned int* __restrict__ bad_out) {
    __shared__ double ssq[32];
    __shared__ double serr[32];
    __shared__ float sabs[32];
    __shared__ unsigned int sbad[32];
    const unsigned int row = blockIdx.x;
    const float* rp = src + (size_t)row * k;
    __nv_bfloat16* op = out + (size_t)row * k;
    double sq = 0.0;
    double err = 0.0;
    float amax_err = 0.0f;
    unsigned int bad = 0;
    for (unsigned int i = threadIdx.x; i < k; i += blockDim.x) {
        const float x = rp[i];
        if (!isfinite(x)) bad++;
        const float back = bf16_rne(x);
        op[i] = __float2bfloat16(x);
        const double d = (double)back - (double)x;
        sq += (double)x * (double)x;
        err += d * d;
        amax_err = fmaxf(amax_err, fabsf((float)d));
    }
    sq = block_sum_d(sq, ssq);
    err = block_sum_d(err, serr);
    amax_err = block_max_f(amax_err, sabs);
    bad = block_sum_u(bad, sbad);
    if (threadIdx.x == 0) {
        row_sq[row] = sq;
        row_err[row] = err;
        row_abs[row] = amax_err;
        if (bad) atomicAdd(bad_out, bad);
    }
}

// Per-call activation cast: f32 [rows][k] -> bf16, one thread per element over a
// flat grid (the tile is <= 16x4096 elements, so a per-row grid would leave most
// of the device idle). Elementwise, deterministic, no reduction: a replayed
// graph re-derives exactly the same bytes from the replayed data.
__global__ void lt_bf16_cast_kernel(__nv_bfloat16* __restrict__ out,
                                    const float* __restrict__ src,
                                    unsigned long long n) {
    const unsigned long long i =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(src[i]);
}

// ---------------------------------------------------------------------------
// Plan cache: descriptors + heuristic algorithm + workspace, all resolved at
// warm time (outside any capture)
// ---------------------------------------------------------------------------

struct LtPlan {
    ig_lt::Plan p;
#if DS_LT_HAVE_CUBLASLT
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo;
#endif
    size_t ws = 0;
    uint64_t key = 0;
};

std::mutex g_mu;
std::unordered_map<uint64_t, LtPlan*> g_plans;
#if DS_LT_HAVE_CUBLASLT
cublasLtHandle_t g_lt = nullptr;
#endif
// The device the handle/workspace were created on. The batch lane is one GPU
// per process; a call from a different device is a wiring error, refused
// loudly rather than run against the wrong context.
int g_dev = -1;
void* g_ws = nullptr;
uint64_t g_cache_bytes = 0;
int g_plan_count = 0;

// Load-time scratch of the per-output-channel weight quantizer. One buffer set
// serves every tensor the load converts; it grows on demand (the widest served
// projection is q_b with 32768 output rows) and is only ever touched from
// quant_w, which refuses to run inside a capture.
struct WqScratch {
    float* d_amax = nullptr;              // [cap] row amax
    float* d_enc = nullptr;               // [cap] row encoding multiplier
    double* d_rows = nullptr;             // [2*cap] row sum_sq | row sum_err
    unsigned long long* d_sat = nullptr;  // [cap] row saturated count
    unsigned int* d_bad = nullptr;        // [1] non-finite counter
    unsigned int cap = 0;
};
WqScratch g_wq;
std::mutex g_wq_mu;

void wq_free_locked() {
    if (g_wq.d_amax) cudaFree(g_wq.d_amax);
    if (g_wq.d_enc) cudaFree(g_wq.d_enc);
    if (g_wq.d_rows) cudaFree(g_wq.d_rows);
    if (g_wq.d_sat) cudaFree(g_wq.d_sat);
    if (g_wq.d_bad) cudaFree(g_wq.d_bad);
    g_wq = WqScratch{};
    cudaGetLastError();  // a failed free must not leak into the caller's check
}

int wq_reserve_locked(unsigned int rows) {
    if (g_wq.cap >= rows) return DS_LT_OK;
    unsigned int cap = g_wq.cap ? g_wq.cap : 1024;
    while (cap < rows) cap *= 2;
    wq_free_locked();
    if (cudaMalloc(&g_wq.d_amax, (size_t)cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_wq.d_enc, (size_t)cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_wq.d_rows, (size_t)2 * cap * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&g_wq.d_sat, (size_t)cap * sizeof(unsigned long long)) !=
            cudaSuccess ||
        cudaMalloc(&g_wq.d_bad, sizeof(unsigned int)) != cudaSuccess) {
        wq_free_locked();
        return fail(DS_LT_ERR_CUDA, "quant_w scratch alloc rows=%u", cap);
    }
    g_wq.cap = cap;
    return DS_LT_OK;
}

uint64_t plan_key(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd) {
    // FNV-1a over the five extents; a collision is impossible in practice but
    // harmless because the plan stores its own extents and warm/gemm compare
    // them before use.
    uint64_t h = 1469598103934665603ull;
    const uint32_t vals[5] = {m, n, k, lda, ldd};
    for (uint32_t v : vals) {
        for (int i = 0; i < 4; i++) {
            h ^= (uint8_t)(v >> (8 * i));
            h *= 1099511628211ull;
        }
    }
    return h;
}

bool stream_capturing() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

int ensure_lt_locked() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "cudaGetDevice before cuBLASLt create");
    }
    if (g_lt != nullptr) {
        if (g_dev != dev)
            return fail(DS_LT_ERR_LT,
                        "cuBLASLt state was created on device %d, current device is %d "
                        "(one device per process is required)",
                        g_dev, dev);
        return DS_LT_OK;
    }
#if DS_LT_HAVE_CUBLASLT
    const cublasStatus_t st = cublasLtCreate(&g_lt);
    if (st != CUBLAS_STATUS_SUCCESS) {
        g_lt = nullptr;
        return fail_lt(DS_LT_ERR_LT, st, "cublasLtCreate");
    }
    const cudaError_t ce = cudaMalloc(&g_ws, kWsBytes);
    if (ce != cudaSuccess) {
        cublasLtDestroy(g_lt);
        g_lt = nullptr;
        return fail(DS_LT_ERR_CUDA, "workspace cudaMalloc(%zu): %s", kWsBytes,
                    cuda_status_name(ce));
    }
    g_cache_bytes += kWsBytes;
    g_dev = dev;
    return DS_LT_OK;
#else
    (void)g_ws;
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#endif
}

#if DS_LT_HAVE_CUBLASLT
void destroy_plan(LtPlan* p) {
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    if (p->a) cublasLtMatrixLayoutDestroy(p->a);
    if (p->b) cublasLtMatrixLayoutDestroy(p->b);
    if (p->c) cublasLtMatrixLayoutDestroy(p->c);
    if (p->d) cublasLtMatrixLayoutDestroy(p->d);
    delete p;
}

bool set_order(cublasLtMatrixLayout_t lay, const ig_lt::Layout& L, const char* what) {
    if (!L.row_major) return true;  // CUBLASLT_ORDER_COL is the default
    const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    const cublasStatus_t st = cublasLtMatrixLayoutSetAttribute(
        lay, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
    if (st != CUBLAS_STATUS_SUCCESS) {
        fail_lt(DS_LT_ERR_LT, st, "layout order %s", what);
        return false;
    }
    return true;
}
#endif

int warm_impl(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd) {
    const char* why = ig_lt::shape_refusal(m, n, k, lda, ldd);
    if (why) return fail(DS_LT_ERR_SHAPE, "shape m=%u n=%u k=%u lda=%u ldd=%u: %s",
                         m, n, k, lda, ldd, why);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "warm inside a capture (m=%u n=%u k=%u)", m, n, k);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    const uint64_t key = plan_key(m, n, k, lda, ldd);
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_plans.find(key) != g_plans.end()) return DS_LT_OK;
    {
        const int rc = ensure_lt_locked();
        if (rc != DS_LT_OK) return rc;
    }

    const ig_lt::Plan pp = ig_lt::plan_for(m, n, k, lda, ldd);
    const uint64_t a_elems = (uint64_t)m * lda;
    const uint64_t b_elems = (uint64_t)n * k;
    const uint64_t d_elems = (uint64_t)m * ldd;
    const char* bad = nullptr;
    if (!ig_lt::plan_fits(pp, a_elems, b_elems, d_elems, &bad))
        return fail(DS_LT_ERR_SHAPE,
                    "descriptor %s spans outside its buffer (m=%u n=%u k=%u lda=%u ldd=%u)",
                    bad, m, n, k, lda, ldd);

    LtPlan* plan = new LtPlan();
    plan->p = pp;
    plan->key = key;
    cublasStatus_t st = cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F,
                                                 CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete plan;
        return fail_lt(DS_LT_ERR_LT, st, "matmul desc create");
    }
    const cudaDataType_t ty = CUDA_R_8F_E4M3;
    const cudaDataType_t ty_out = CUDA_R_16BF;
    st = cublasLtMatrixLayoutCreate(&plan->a, ty, pp.a.rows, pp.a.cols, pp.a.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->b, ty, pp.b.rows, pp.b.cols, pp.b.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->c, ty_out, pp.c.rows, pp.c.cols, pp.c.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->d, ty_out, pp.d.rows, pp.d.cols, pp.d.ld);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "layout create");
    }
    if (!set_order(plan->a, pp.a, "a") || !set_order(plan->b, pp.b, "b") ||
        !set_order(plan->c, pp.c, "c") || !set_order(plan->d, pp.d, "d")) {
        destroy_plan(plan);
        return DS_LT_ERR_LT;
    }
    cublasOperation_t ta = pp.a.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = pp.b.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta,
                                        sizeof(ta));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB,
                                            &tb, sizeof(tb));
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "transpose attribute");
    }

    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWsBytes,
            sizeof(kWsBytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "preference");
    }
    cublasLtMatmulHeuristicResult_t res[4];
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(g_lt, plan->op, plan->a, plan->b, plan->c,
                                        plan->d, pref, 4, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan(plan);
        return fail_lt(DS_LT_ERR_ALGO, st, "algo heuristic");
    }
    bool have = false;
    for (int i = 0; i < returned; i++) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kWsBytes) {
            plan->algo = res[i].algo;
            plan->ws = res[i].workspaceSize;
            have = true;
            break;
        }
    }
    if (!have) {
        destroy_plan(plan);
        return fail(DS_LT_ERR_ALGO,
                    "no heuristic algo within %zu bytes (m=%u n=%u k=%u)", kWsBytes,
                    m, n, k);
    }
    g_cache_bytes += sizeof(LtPlan) + 1024;  // descriptors/attribute bookkeeping
    g_plans.emplace(key, plan);
    g_plan_count++;
    return DS_LT_OK;
#endif
}

// One-line descriptor set for the gate diagnostics: dtype / order / ld / op of
// every operand plus the fixed compute/scale/epilogue choices. The bench's
// tested v1 shape is A/B e4m3 row-major (A op N, B op T), C/D bf16 row-major,
// CUBLAS_COMPUTE_32F with a CUDA_R_32F scale and the default epilogue.
void plan_text(const ig_lt::Plan& p, char* buf, size_t cap) {
    char a[64];
    char b[64];
    char c[64];
    char d[64];
    ig_lt::layout_summary(p.a, a, sizeof(a));
    ig_lt::layout_summary(p.b, b, sizeof(b));
    ig_lt::layout_summary(p.c, c, sizeof(c));
    ig_lt::layout_summary(p.d, d, sizeof(d));
    std::snprintf(buf, cap,
                  "A=%s B=%s C=%s D=%s dt_in=e4m3 dt_out=bf16 "
                  "compute=32F scale=32F epilogue=default",
                  a, b, c, d);
}

#if DS_LT_HAVE_CUBLASLT
// Warmed plan facts for the gate line. `warmed == false` means the failure
// happened before the plan was cached (warm/algo/workspace); the descriptor
// fields still come from the pure derivation, but algo/workspace are unknown.
struct GatePlanDiag {
    bool warmed = false;
    size_t ws = 0;  // heuristic algo requirement (bytes)
    int algo_id = -1;
};

GatePlanDiag gate_plan_diag(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                            uint32_t ldd) {
    GatePlanDiag out;
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_plans.find(plan_key(m, n, k, lda, ldd));
    if (it == g_plans.end()) return out;
    const LtPlan* p = it->second;
    out.warmed = true;
    out.ws = p->ws;
    int id = -1;
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_ID, &id,
                                             sizeof(id), &written) ==
        CUBLAS_STATUS_SUCCESS)
        out.algo_id = id;
    return out;
}
#endif

// ---------------------------------------------------------------------------
// W0: int8 plan cache (descriptors, heuristic algorithm, s32 staging scratch,
// activation amax partials). Same contract as the fp8 cache: everything that
// allocates or calls a cuBLASLt heuristic happens at warm time, outside any
// recorded region; `i8_gemm` only ever looks a warmed plan up.
// ---------------------------------------------------------------------------

#if DS_LT_HAVE_CUBLASLT
struct LtI8Plan {
    ig_lt::Plan p;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t ws = 0;
    uint64_t key = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t lda = 0;
    uint32_t ldd = 0;
};
#endif

std::mutex g_i8_mu;
#if DS_LT_HAVE_CUBLASLT
std::unordered_map<uint64_t, LtI8Plan*> g_i8_plans;
#endif
int g_i8_plan_count = 0;
uint64_t g_i8_cache_bytes = 0;
// s32 GEMM output scratch: one buffer serves every int8 plan (calls are
// stream-ordered), grown only at warm time. `i8_gemm` refuses a call whose
// m*n would not fit instead of allocating inside a capture.
void* g_i8_scratch = nullptr;
uint64_t g_i8_scratch_bytes = 0;
// Activation amax partial maxima (<= ig_lt::kI8ActPartMax floats). Allocated by
// the first int8 warm, which is load time; quant_act refuses before that.
float* g_i8_part = nullptr;

#if DS_LT_HAVE_CUBLASLT
void i8_destroy_plan(LtI8Plan* p) {
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    if (p->a) cublasLtMatrixLayoutDestroy(p->a);
    if (p->b) cublasLtMatrixLayoutDestroy(p->b);
    if (p->c) cublasLtMatrixLayoutDestroy(p->c);
    if (p->d) cublasLtMatrixLayoutDestroy(p->d);
    delete p;
}
#endif

// Grow the scratch buffers the int8 path owns. Warm-time only: the caller holds
// g_i8_mu and warm_impl_i8 has already refused a capturing stream.
int i8_reserve_scratch_locked(uint64_t s32_bytes) {
    if (g_i8_scratch_bytes < s32_bytes) {
        if (g_i8_scratch) {
            cudaFree(g_i8_scratch);
            g_i8_scratch = nullptr;
            g_i8_scratch_bytes = 0;
        }
        // 256-byte alignment keeps the s32 buffer a valid GEMM destination on
        // every arch the path runs on.
        const uint64_t want = (s32_bytes + 255ull) & ~255ull;
        const cudaError_t ce = cudaMalloc(&g_i8_scratch, (size_t)want);
        if (ce != cudaSuccess) {
            cudaGetLastError();
            return fail(DS_LT_ERR_CUDA, "int8 s32 scratch cudaMalloc(%llu): %s",
                        (unsigned long long)want, cuda_status_name(ce));
        }
        g_i8_scratch_bytes = want;
        g_i8_cache_bytes += want;
    }
    if (g_i8_part == nullptr) {
        const cudaError_t ce =
            cudaMalloc(&g_i8_part, (size_t)ig_lt::kI8ActPartMax * sizeof(float));
        if (ce != cudaSuccess) {
            cudaGetLastError();
            return fail(DS_LT_ERR_CUDA, "int8 amax partials cudaMalloc: %s",
                        cuda_status_name(ce));
        }
        g_i8_cache_bytes += (uint64_t)ig_lt::kI8ActPartMax * sizeof(float);
    }
    return DS_LT_OK;
}

int warm_impl_i8(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd) {
    const char* why = ig_lt::i8_shape_refusal(m, n, k, lda, ldd);
    if (why)
        return fail(DS_LT_ERR_SHAPE, "int8 shape m=%u n=%u k=%u lda=%u ldd=%u: %s", m, n,
                    k, lda, ldd, why);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "int8 warm inside a capture (m=%u n=%u k=%u)", m,
                    n, k);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    const uint64_t key = plan_key(m, n, k, lda, ldd);
    std::lock_guard<std::mutex> lock(g_i8_mu);
    if (g_i8_plans.find(key) != g_i8_plans.end()) return DS_LT_OK;
    {
        const int rc = ensure_lt_locked();
        if (rc != DS_LT_OK) return rc;
    }
    const ig_lt::Plan pp = ig_lt::i8_plan_for(m, n, k, lda);
    const uint64_t a_elems = (uint64_t)m * lda;
    const uint64_t b_elems = (uint64_t)n * k;
    const uint64_t d_elems = (uint64_t)m * n;
    const char* bad = nullptr;
    if (!ig_lt::plan_fits(pp, a_elems, b_elems, d_elems, &bad))
        return fail(DS_LT_ERR_SHAPE,
                    "int8 descriptor %s spans outside its buffer (m=%u n=%u k=%u lda=%u ldd=%u)",
                    bad, m, n, k, lda, ldd);
    {
        const int rc = i8_reserve_scratch_locked(d_elems * sizeof(int32_t));
        if (rc != DS_LT_OK) return rc;
    }

    LtI8Plan* plan = new LtI8Plan();
    plan->p = pp;
    plan->key = key;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldd = ldd;
    cublasStatus_t st = cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32I,
                                                 CUDA_R_32I);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete plan;
        return fail_lt(DS_LT_ERR_LT, st, "int8 matmul desc create");
    }
    const cudaDataType_t ty = CUDA_R_8I;
    const cudaDataType_t ty_acc = CUDA_R_32I;
    st = cublasLtMatrixLayoutCreate(&plan->a, ty, pp.a.rows, pp.a.cols, pp.a.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->b, ty, pp.b.rows, pp.b.cols, pp.b.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->c, ty_acc, pp.c.rows, pp.c.cols, pp.c.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->d, ty_acc, pp.d.rows, pp.d.cols, pp.d.ld);
    if (st != CUBLAS_STATUS_SUCCESS) {
        i8_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "int8 layout create");
    }
    if (!set_order(plan->a, pp.a, "int8 a") || !set_order(plan->b, pp.b, "int8 b") ||
        !set_order(plan->c, pp.c, "int8 c") || !set_order(plan->d, pp.d, "int8 d")) {
        i8_destroy_plan(plan);
        return DS_LT_ERR_LT;
    }
    cublasOperation_t ta = pp.a.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = pp.b.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta,
                                        sizeof(ta));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb,
                                            sizeof(tb));
    if (st != CUBLAS_STATUS_SUCCESS) {
        i8_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "int8 transpose attribute");
    }
    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWsBytes, sizeof(kWsBytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        i8_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "int8 preference");
    }
    cublasLtMatmulHeuristicResult_t res[4];
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(g_lt, plan->op, plan->a, plan->b, plan->c,
                                        plan->d, pref, 4, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        i8_destroy_plan(plan);
        // No int8 algo means "this type/arch combination is not served": the
        // engine keeps the legacy kernel for the whole site (loud refusal).
        return fail_lt(DS_LT_ERR_ALGO, st, "int8 algo heuristic");
    }
    bool have = false;
    for (int i = 0; i < returned; i++) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kWsBytes) {
            plan->algo = res[i].algo;
            plan->ws = res[i].workspaceSize;
            have = true;
            break;
        }
    }
    if (!have) {
        i8_destroy_plan(plan);
        return fail(DS_LT_ERR_ALGO,
                    "no int8 heuristic algo within %zu bytes (m=%u n=%u k=%u)", kWsBytes,
                    m, n, k);
    }
    g_i8_cache_bytes += sizeof(LtI8Plan) + 1024;
    g_i8_plans.emplace(key, plan);
    g_i8_plan_count++;
    return DS_LT_OK;
#endif
}

// One-line descriptor set for the int8 gate diagnostics (same fields the fp8
// plan_text prints, with the int8/s32 types and the integer alpha).
void i8_plan_text(const ig_lt::Plan& p, char* buf, size_t cap) {
    char a[64];
    char b[64];
    char d[64];
    ig_lt::layout_summary(p.a, a, sizeof(a));
    ig_lt::layout_summary(p.b, b, sizeof(b));
    ig_lt::layout_summary(p.d, d, sizeof(d));
    std::snprintf(buf, cap,
                  "A=%s B=%s D=%s dt_in=s8 dt_acc=s32 dt_out=f32 compute=32I "
                  "alpha=int32(1) beta=int32(0) epilogue=fused-s32-to-f32",
                  a, b, d);
}

#if DS_LT_HAVE_CUBLASLT
GatePlanDiag i8_gate_plan_diag(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                               uint32_t ldd) {
    GatePlanDiag out;
    std::lock_guard<std::mutex> lock(g_i8_mu);
    const auto it = g_i8_plans.find(plan_key(m, n, k, lda, ldd));
    if (it == g_i8_plans.end()) return out;
    const LtI8Plan* p = it->second;
    out.warmed = true;
    out.ws = p->ws;
    int id = -1;
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_ID, &id,
                                             sizeof(id), &written) ==
        CUBLAS_STATUS_SUCCESS)
        out.algo_id = id;
    return out;
}
#endif

// ---------------------------------------------------------------------------
// CPU-only selftest (no device calls at all)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S-Fr3: bf16 plan cache (descriptors, heuristic algorithm). A SEPARATE map
// from the fp8 one: kv_a's (m,n,k,lda,ldd) key is identical for both entries,
// so a shared map would hand an e4m3 descriptor set to a bf16 call (silently
// wrong results). Nothing here allocates per plan except the descriptors; the
// cuBLASLt handle and the 64 MiB workspace are the shared ones `ensure_lt_locked`
// created, which is why the bf16 path adds no per-call memory of its own.
// ---------------------------------------------------------------------------

#if DS_LT_HAVE_CUBLASLT
struct LtBf16Plan {
    ig_lt::Plan p;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatrixLayout_t d = nullptr;
    cublasLtMatmulAlgo_t algo;
    size_t ws = 0;
    uint64_t key = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t lda = 0;
    uint32_t ldd = 0;
};
#endif

std::mutex g_bf16_mu;
#if DS_LT_HAVE_CUBLASLT
std::unordered_map<uint64_t, LtBf16Plan*> g_bf16_plans;
std::unordered_map<uint64_t, LtBf16Plan*> g_pro_head_plans;
#endif
int g_bf16_plan_count = 0;
uint64_t g_bf16_cache_bytes = 0;

#if DS_LT_HAVE_CUBLASLT
void bf16_destroy_plan(LtBf16Plan* p) {
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    if (p->a) cublasLtMatrixLayoutDestroy(p->a);
    if (p->b) cublasLtMatrixLayoutDestroy(p->b);
    if (p->c) cublasLtMatrixLayoutDestroy(p->c);
    if (p->d) cublasLtMatrixLayoutDestroy(p->d);
    delete p;
}
#endif

constexpr uint32_t kProHeadK = 7168;
constexpr uint32_t kProHeadN = 16160;
// R2 E-21: 512 global rows for the 64-row MTP verify head; R3 9.38: 1024 for the 128-row head.
constexpr uint32_t kProHeadM = 1024;
constexpr bool pro_router_rows(uint32_t rows) {
    switch (rows) {
        // R2 E-10b: 64 is the MTP verify graph's single-pass router gate (both lanes);
        // R3 9.38: 128 the four-lane graph's.
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: case 64: case 128: return true;
        default: return false;
    }
}
constexpr uint32_t kProRouterN = 384;
constexpr uint32_t kProRouterK = 7168;

const char* bf16_shape_refusal(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                              uint32_t ldd, bool pro_head) {
    if (!pro_head) {
        if (pro_router_rows(m) && n == kProRouterN && k == kProRouterK && lda == k && ldd == n)
            return nullptr;
        return ig_lt::shape_refusal(m, n, k, lda, ldd);
    }
    if (m == 0 || m > kProHeadM || n != kProHeadN || k != kProHeadK ||
        lda != k || ldd != n)
        return "expected a tight Pro TP8 vocabulary shard with 1..1024 rows";
    return nullptr;
}

int warm_impl_bf16(uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd,
                   bool pro_head = false) {
    const char* why = bf16_shape_refusal(m, n, k, lda, ldd, pro_head);
    if (why)
        return fail(DS_LT_ERR_SHAPE, "bf16 shape m=%u n=%u k=%u lda=%u ldd=%u: %s", m, n,
                    k, lda, ldd, why);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "bf16 warm inside a capture (m=%u n=%u k=%u)", m, n,
                    k);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    const uint64_t key = plan_key(m, n, k, lda, ldd);
    std::lock_guard<std::mutex> lock(g_bf16_mu);
    auto& plans = pro_head ? g_pro_head_plans : g_bf16_plans;
    if (plans.find(key) != plans.end()) return DS_LT_OK;
    {
        const int rc = ensure_lt_locked();
        if (rc != DS_LT_OK) return rc;
    }
    const ig_lt::Plan pp = ig_lt::bf16_plan_for(m, n, k, lda, ldd);
    const uint64_t a_elems = (uint64_t)m * lda;
    const uint64_t b_elems = (uint64_t)n * k;
    const uint64_t d_elems = (uint64_t)m * ldd;
    const char* bad = nullptr;
    if (!ig_lt::plan_fits(pp, a_elems, b_elems, d_elems, &bad))
        return fail(DS_LT_ERR_SHAPE,
                    "bf16 descriptor %s spans outside its buffer (m=%u n=%u k=%u lda=%u ldd=%u)",
                    bad, m, n, k, lda, ldd);
    LtBf16Plan* plan = new LtBf16Plan();
    plan->p = pp;
    plan->key = key;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldd = ldd;
    // The Pro head rounds the FP32 accumulation to BF16 before TP gather.
    // The existing dense projections retain their FP32 destination.
    cublasStatus_t st = cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F,
                                                 CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete plan;
        return fail_lt(DS_LT_ERR_LT, st, "bf16 matmul desc create");
    }
    const cudaDataType_t ty = CUDA_R_16BF;
    const cudaDataType_t ty_out = pro_head ? CUDA_R_16BF : CUDA_R_32F;
    st = cublasLtMatrixLayoutCreate(&plan->a, ty, pp.a.rows, pp.a.cols, pp.a.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->b, ty, pp.b.rows, pp.b.cols, pp.b.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->c, ty_out, pp.c.rows, pp.c.cols, pp.c.ld);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatrixLayoutCreate(&plan->d, ty_out, pp.d.rows, pp.d.cols, pp.d.ld);
    if (st != CUBLAS_STATUS_SUCCESS) {
        bf16_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "bf16 layout create");
    }
    if (!set_order(plan->a, pp.a, "bf16 a") || !set_order(plan->b, pp.b, "bf16 b") ||
        !set_order(plan->c, pp.c, "bf16 c") || !set_order(plan->d, pp.d, "bf16 d")) {
        bf16_destroy_plan(plan);
        return DS_LT_ERR_LT;
    }
    cublasOperation_t ta = pp.a.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = pp.b.op == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta,
                                       sizeof(ta));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb,
                                            sizeof(tb));
    if (st != CUBLAS_STATUS_SUCCESS) {
        bf16_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "bf16 transpose attribute");
    }
    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWsBytes, sizeof(kWsBytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        bf16_destroy_plan(plan);
        return fail_lt(DS_LT_ERR_LT, st, "bf16 preference");
    }
    cublasLtMatmulHeuristicResult_t res[4];
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(g_lt, plan->op, plan->a, plan->b, plan->c,
                                        plan->d, pref, 4, res, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        bf16_destroy_plan(plan);
        // No bf16 algo means this type/arch combination is not served: the
        // engine keeps the legacy kernel for the whole site (loud refusal).
        return fail_lt(DS_LT_ERR_ALGO, st, "bf16 algo heuristic");
    }
    bool have = false;
    for (int i = 0; i < returned; i++) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kWsBytes) {
            plan->algo = res[i].algo;
            plan->ws = res[i].workspaceSize;
            have = true;
            break;
        }
    }
    if (!have) {
        bf16_destroy_plan(plan);
        return fail(DS_LT_ERR_ALGO,
                    "no bf16 heuristic algo within %zu bytes (m=%u n=%u k=%u)", kWsBytes, m,
                    n, k);
    }
    plans.emplace(key, plan);
    if (!pro_head) {
        g_bf16_cache_bytes += sizeof(LtBf16Plan) + 1024;
        g_bf16_plan_count++;
    }
    return DS_LT_OK;
#endif
}

// One-line descriptor set for the bf16 gate diagnostics.
void bf16_plan_text(const ig_lt::Plan& p, char* buf, size_t cap) {
    char a[64];
    char b[64];
    char d[64];
    ig_lt::layout_summary(p.a, a, sizeof(a));
    ig_lt::layout_summary(p.b, b, sizeof(b));
    ig_lt::layout_summary(p.d, d, sizeof(d));
    std::snprintf(buf, cap,
                  "A=%s B=%s D=%s dt_in=bf16 dt_out=f32 compute=32F alpha=1 beta=0 "
                  "epilogue=default(no scaling)",
                  a, b, d);
}

#if DS_LT_HAVE_CUBLASLT
GatePlanDiag bf16_gate_plan_diag(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                                 uint32_t ldd) {
    GatePlanDiag out;
    std::lock_guard<std::mutex> lock(g_bf16_mu);
    const auto it = g_bf16_plans.find(plan_key(m, n, k, lda, ldd));
    if (it == g_bf16_plans.end()) return out;
    const LtBf16Plan* p = it->second;
    out.warmed = true;
    out.ws = p->ws;
    int id = -1;
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&p->algo, CUBLASLT_ALGO_CONFIG_ID, &id,
                                            sizeof(id), &written) == CUBLAS_STATUS_SUCCESS)
        out.algo_id = id;
    return out;
}
#endif

int g_selftest_failures = 0;

void st_line(const char* what, bool ok, const char* detail = nullptr) {
    std::fprintf(stderr, "IG_LT_SELFTEST %-28s %s%s%s\n", what, ok ? "OK" : "FAIL",
                 detail && detail[0] ? " " : "", detail ? detail : "");
    if (!ok) g_selftest_failures++;
}

void st_num(const char* what, double got, bool ok, const char* detail) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "got=%.6g %s", got, detail ? detail : "");
    st_line(what, ok, buf);
}

bool st_eq(const ig_lt::Layout& L, uint64_t rows, uint64_t cols, int64_t ld,
           bool row_major, int op) {
    return L.rows == rows && L.cols == cols && L.ld == ld && L.row_major == row_major &&
           L.op == op;
}

// Replay the GEMM through the derived descriptors: every read/write must stay
// inside the caller's buffers (the 2026-10-20 bug was an out-of-bounds epilogue
// store that poisoned the CUDA context), and the values must match a direct
// reference.
bool simulate_gemm(const ig_lt::Plan& p, uint64_t a_elems, uint64_t b_elems,
                   uint64_t d_elems, const float* abuf, const float* bbuf,
                   std::vector<float>* dbuf) {
    if (!ig_lt::plan_fits(p, a_elems, b_elems, d_elems, nullptr)) return false;
    dbuf->assign((size_t)d_elems, 0.0f);
    for (uint32_t i = 0; i < p.m; i++) {
        for (uint32_t j = 0; j < p.n; j++) {
            double acc = 0.0;
            for (uint32_t t = 0; t < p.k; t++) {
                const int64_t ao = ig_lt::logical_offset(p.a, i, t);
                const int64_t bo = ig_lt::logical_offset(p.b, t, j);
                if (ao < 0 || (uint64_t)ao >= a_elems) return false;
                if (bo < 0 || (uint64_t)bo >= b_elems) return false;
                acc += (double)abuf[ao] * (double)bbuf[bo];
            }
            const int64_t doff = ig_lt::logical_offset(p.d, i, j);
            if (doff < 0 || (uint64_t)doff >= d_elems) return false;
            (*dbuf)[(size_t)doff] = (float)acc;
        }
    }
    return true;
}

void selftest_layouts() {
    // Hand-computed expectations for m=3, n=5, k=7 (every extent distinct and
    // not a power of two, so a swapped ld or a missing ORDER_ROW cannot pass by
    // symmetry), first tight then strided.
    const ig_lt::Plan tight = ig_lt::plan_for(3, 5, 7, 7, 5);
    st_line("a_layout_tight", st_eq(tight.a, 3, 7, 7, true, 0));
    st_line("b_layout_tight", st_eq(tight.b, 5, 7, 7, true, 1));
    st_line("d_layout_tight", st_eq(tight.d, 3, 5, 5, true, 0));
    const char* bad = nullptr;
    st_line("plan_tight_fits",
            ig_lt::plan_tight(tight, 21, 35, 15) && ig_lt::plan_fits(tight, 21, 35, 15, &bad));

    const ig_lt::Plan strided = ig_lt::plan_for(3, 5, 7, 13, 8);
    st_line("a_layout_strided", st_eq(strided.a, 3, 7, 13, true, 0));
    st_line("d_layout_strided", st_eq(strided.d, 3, 5, 8, true, 0));
    st_line("strided_offsets",
            ig_lt::logical_offset(strided.a, 2, 6) == 32 &&
                ig_lt::logical_offset(strided.b, 6, 4) == 34 &&
                ig_lt::logical_offset(strided.d, 2, 4) == 20);
    st_line("strided_fits",
            ig_lt::plan_fits(strided, 39, 35, 24, &bad) &&
                !ig_lt::plan_fits(strided, 38, 35, 24, &bad) && bad &&
                std::strcmp(bad, "a") == 0);

    // Values through the descriptors (tight + strided) vs a direct reference.
    float abuf[64];
    float bbuf[64];
    for (int i = 0; i < 3 * 13; i++) abuf[i] = (float)(1 + (i * 7) % 11);
    for (int i = 0; i < 5 * 7; i++) bbuf[i] = (float)(1 + (i * 5) % 7);
    for (int variant = 0; variant < 2; variant++) {
        const ig_lt::Plan& p = variant ? strided : tight;
        const uint64_t a_elems = variant ? 39 : 21;
        const uint64_t d_elems = variant ? 24 : 15;
        std::vector<float> dbuf;
        const bool ran = simulate_gemm(p, a_elems, 35, d_elems, abuf, bbuf, &dbuf);
        st_line(variant ? "simulate_strided" : "simulate_tight", ran);
        if (!ran) continue;
        double worst = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 5; j++) {
                double acc = 0.0;
                for (int t = 0; t < 7; t++) {
                    const int64_t ao = ig_lt::logical_offset(p.a, i, t);
                    const int64_t bo = ig_lt::logical_offset(p.b, t, j);
                    acc += (double)abuf[ao] * (double)bbuf[bo];
                }
                const int64_t off = ig_lt::logical_offset(p.d, i, j);
                worst = std::fmax(worst, std::fabs((double)dbuf[(size_t)off] - acc));
            }
        st_line(variant ? "simulate_values_strided" : "simulate_values_tight",
                worst == 0.0);
    }

    // Regression pin for the 2026-10-20 out-of-bounds D descriptor
    // (ORDER_COL, rows=M, cols=N, ld=N): it must be rejected and its last
    // epilogue address must fall outside the M*N buffer.
    ig_lt::Plan bug = ig_lt::plan_for(3, 5, 7, 7, 5);
    bug.d = ig_lt::Layout{3, 5, 5, false, 0};
    st_line("reject_col_d_ld_n", !ig_lt::plan_fits(bug, 21, 35, 15, nullptr));
    st_line("col_d_ld_n_overflows",
            ig_lt::logical_offset(bug.d, 2, 4) >= 15);

    // Real tight shapes and the banked o_a view.
    const ig_lt::Plan qa = ig_lt::plan_for(8, 1024, 4096, 4096, 1024);
    st_line("qa_fits", ig_lt::plan_tight(qa, 8ull * 4096, 1024ull * 4096, 8ull * 1024));
    const ig_lt::Plan qb = ig_lt::plan_for(8, 32768, 1024, 1024, 32768);
    st_line("qb_fits", ig_lt::plan_tight(qb, 8ull * 1024, 32768ull * 1024, 8ull * 32768));
    const ig_lt::Plan oa = ig_lt::plan_for(8, 1024, 4096, 8 * 4096, 8 * 1024);
    st_line("oa_bank_fits",
            ig_lt::plan_fits(oa, 8ull * 8 * 4096, 1024ull * 4096, 8ull * 8 * 1024) &&
                ig_lt::logical_offset(oa.a, 3, 5) == 3 * 8 * 4096 + 5 &&
                ig_lt::logical_offset(oa.d, 3, 5) == 3 * 8 * 1024 + 5);
    // The bank view is strided in A and D, yet exactly tight for the buffers it
    // is given (the buffer is m*lda / m*ldd); both facts matter.
    st_line("oa_bank_strided_tight",
            oa.a.ld == 8 * 4096 && oa.d.ld == 8 * 1024 &&
                ig_lt::plan_tight(oa, 8ull * 8 * 4096, 1024ull * 4096, 8ull * 8 * 1024));

    // Refusal table (must be identical at load and at the ABI).
    st_line("refuse_k_align", ig_lt::shape_refusal(8, 1024, 4008, 4008, 1024) != nullptr);
    st_line("refuse_m_range", ig_lt::shape_refusal(17, 1024, 4096, 4096, 1024) != nullptr);
    st_line("pro_bf16_b32_router_only",
            bf16_shape_refusal(32, 384, 7168, 7168, 384, false) == nullptr &&
                bf16_shape_refusal(32, 384, 7168, 7168, 400, false) != nullptr &&
                bf16_shape_refusal(32, 512, 7168, 7168, 512, false) != nullptr &&
                bf16_shape_refusal(31, 384, 7168, 7168, 384, false) != nullptr &&
                ig_lt::shape_refusal(32, 384, 7168, 7168, 384) != nullptr);
    st_line("refuse_lda", ig_lt::shape_refusal(8, 1024, 4096, 4095, 1024) != nullptr);
    st_line("refuse_ldd", ig_lt::shape_refusal(8, 1024, 4096, 4096, 1023) != nullptr);
    st_line("refuse_n_zero", ig_lt::shape_refusal(8, 0, 4096, 4096, 0) != nullptr);
    st_line("accept_real", ig_lt::shape_refusal(8, 1024, 4096, 4096, 1024) == nullptr &&
                              ig_lt::shape_refusal(8, 512, 4096, 4096, 512) == nullptr &&
                              ig_lt::shape_refusal(8, 8192, 1024, 1024, 8192) == nullptr);
}

// Staging-byte contract of the device gate. The 2026-10-21 lease failure was
// an a_dev allocation of a_elems*2 bytes (a 2-byte-per-element spelling)
// followed by an a_elems*sizeof(float) copy, so every shape returned
// DS_LT_ERR_CUDA=7 before
// the matmul. Pinned for a tight shape (q_a) and the strided bank view
// (o_a_bank), with the exact wrong spelling as a negative so it cannot return.
void selftest_gate_buffers() {
    const ig_lt::GateStagingBytes qa =
        ig_lt::gate_staging_bytes(8, 1024, 4096, 4096, 1024);
    st_num("gate_qa_a_f32_bytes", (double)qa.a_f32, qa.a_f32 == 8ull * 4096 * 4,
           "(m*lda*4)");
    st_num("gate_qa_b_fp8_bytes", (double)qa.b_fp8, qa.b_fp8 == 1024ull * 4096,
           "(n*k)");
    st_num("gate_qa_d_bf16_bytes", (double)qa.d_bf16, qa.d_bf16 == 8ull * 1024 * 2,
           "(m*ldd*2)");
    st_num("gate_qa_aq_fp8_bytes", (double)qa.aq_fp8, qa.aq_fp8 == 8ull * 4096,
           "(m*lda)");
    st_line("gate_qa_a_f32_is_f32", qa.a_f32 == 4ull * qa.aq_fp8);
    st_line("gate_qa_a_f32_not_bf16_sized", qa.a_f32 != 2ull * qa.aq_fp8);

    const ig_lt::GateStagingBytes bank =
        ig_lt::gate_staging_bytes(8, 1024, 4096, 8 * 4096, 8 * 1024);
    st_num("gate_bank_a_f32_bytes", (double)bank.a_f32,
           bank.a_f32 == 8ull * 32768 * 4, "(m*lda*4)");
    st_num("gate_bank_d_bf16_bytes", (double)bank.d_bf16,
           bank.d_bf16 == 8ull * 8192 * 2, "(m*ldd*2)");
    st_line("gate_bank_strides",
            bank.aq_fp8 == 8ull * 32768 && bank.b_fp8 == 1024ull * 4096 &&
                bank.a_f32 == 4ull * bank.aq_fp8);

    // SO-4 v2: the per-output-channel scale array the epilogue reads. The gate
    // allocates it from the same struct the copies use, and the banked case
    // stacks all eight banks into ONE array (the engine issues a single
    // epilogue over n = ldd = 8*rank), so the byte count must be rows*banks*4.
    const ig_lt::GateStagingBytes qaS =
        ig_lt::gate_staging_bytes(8, 1024, 4096, 4096, 1024);
    st_num("gate_qa_scale_f32_bytes", (double)qaS.scale_f32,
           qaS.scale_f32 == 1024ull * 4, "(n*4, one row per output channel)");
    const ig_lt::GateStagingBytes bankS =
        ig_lt::gate_staging_bytes(8, 1024, 4096, 8 * 4096, 8 * 1024, 8);
    st_num("gate_bank_scale_f32_bytes", (double)bankS.scale_f32,
           bankS.scale_f32 == 8ull * 1024 * 4, "(banks*n*4)");
    st_line("gate_bank_b_fp8_bytes", bankS.b_fp8 == 8ull * 1024 * 4096,
            "(banks*n*k)");
}

// The gate's FAIL diagnostics are the deliverable for the next device run, so
// pin their plumbing on the host (pure formatting, no device calls).
void selftest_gate_diagnostics() {
    const int rc = fail_lt(DS_LT_ERR_LT, CUBLAS_STATUS_INTERNAL_ERROR, "unit call");
    st_line("error_lt_status_symbol",
            rc == DS_LT_ERR_LT && g_lt_symbol != nullptr &&
                std::strcmp(g_lt_symbol, "INTERNAL_ERROR") == 0 &&
                std::strstr(g_err, "unit call: INTERNAL_ERROR") != nullptr);
    clear_err();
    st_line("error_lt_clear", g_lt_symbol == nullptr && g_err[0] == '\0');
    st_line("cuda_status_symbol_enum",
            std::strcmp(cuda_status_symbol(cudaErrorInvalidValue),
                        "cudaErrorInvalidValue") == 0);
}

void selftest_quant() {
#if !DS_LT_HAVE_FP8_HEADER
    st_line("fp8_header", false, "cuda_fp8.h unavailable");
    return;
#else
    // Known e4m3 codes (pinned against __nv_cvt_float_to_fp8 in the toolchain;
    // the same call the device kernel uses).
    struct Pin {
        float x;
        uint8_t code;
    } pins[] = {{0.0f, 0x00},  {1.0f, 0x38},   {-1.0f, 0xb8},   {0.5f, 0x30},
                {448.0f, 0x7e}, {449.0f, 0x7e}, {1.0e9f, 0x7e},  {0.001953125f, 0x01},
                {3.14159f, 0x45}, {-2.71828f, 0xc3}};
    bool ok = true;
    for (const auto& p : pins) ok = ok && ig_lt::e4m3_byte(p.x) == p.code;
    st_line("e4m3_code_pins", ok);
    st_line("e4m3_roundtrip",
            ig_lt::e4m3_value(0x38) == 1.0f && ig_lt::e4m3_value(0x30) == 0.5f &&
                ig_lt::e4m3_value(0x7e) == 448.0f && ig_lt::e4m3_value(0x01) == 0.001953125f);
    st_line("e4m3_saturates", ig_lt::e4m3_value(ig_lt::e4m3_byte(1.0e30f)) == 448.0f &&
                                  ig_lt::e4m3_value(ig_lt::e4m3_byte(-1.0e30f)) == -448.0f);

    // Quantization error floor of an unscaled U(-1,1) payload (the bench's A
    // distribution): e4m3 relative precision 2^-4 makes this land near 1.5e-2.
    const int n = 1 << 16;
    std::vector<float> src((size_t)n);
    std::vector<uint8_t> dst((size_t)n);
    uint32_t s = 0x9e3779b9u;
    for (int i = 0; i < n; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        src[(size_t)i] = (float)(s >> 8) / 8388608.0f - 1.0f;
    }
    ig_lt::quant_ref(src.data(), dst.data(), (uint64_t)n, ig_lt::kActEncode);
    ig_lt::QuantStats st;
    for (int i = 0; i < n; i++) {
        const float back = ig_lt::e4m3_value(dst[(size_t)i]) / ig_lt::kActEncode;
        const double d = (double)back - (double)src[(size_t)i];
        st.sum_sq += (double)src[(size_t)i] * (double)src[(size_t)i];
        st.sum_err += d * d;
    }
    double rel = ig_lt::rel_rms(st);
    st_num("act_quant_elem_rel_rms", rel, rel > 0.015 && rel < 0.035,
           "(band [0.015, 0.035], per element)");

    // Weight quantization reference: per-tensor scale = amax/448 on a
    // q8_0-shaped payload (block scales 2^-7..2^-5, int8 codes), pinned
    // under the 4% ceiling with zero saturation.
    const int wn = 64;
    const int wk = 4096;
    std::vector<uint8_t> q8((size_t)wn * ig_lt::q8_row_bytes((uint64_t)wk));
    std::vector<float> wf((size_t)wn * wk);
    for (int r = 0; r < wn; r++) {
        uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes((uint64_t)wk);
        for (int b = 0; b < wk / 32; b++) {
            const float scale = std::ldexp(1.0f, -6);
            const __half h = __float2half(scale);
            uint16_t u;
            std::memcpy(&u, &h, sizeof(u));
            std::memcpy(row + b * 34, &u, 2);
            for (int i = 0; i < 32; i++) {
                const int v = (int)((r * 131 + b * 17 + i * 7) % 255) - 127;
                ((int8_t*)(row + b * 34 + 2))[i] = (int8_t)v;
            }
        }
        for (int b = 0; b < wk / 32; b++)
            for (int i = 0; i < 32; i++)
                wf[(size_t)r * wk + b * 32 + i] =
                    ig_lt::q8_value(row, (uint64_t)b, (uint64_t)i);
    }
    float amax = 0.0f;
    for (float v : wf) amax = std::fmax(amax, std::fabs(v));
    const float wenc = ig_lt::weight_encode_from_amax(amax);
    const float wdeq = ig_lt::weight_dequant_from_amax(amax);
    st_line("weight_scale_roundtrip",
            std::fabs(wenc * wdeq - 1.0f) < 1.0e-6f && wenc > 0.0f &&
                wdeq >= amax / 448.0f && wdeq <= amax / 448.0f * 1.001f);
    std::vector<uint8_t> wq((size_t)wn * wk);
    ig_lt::quant_ref(wf.data(), wq.data(), wf.size(), wenc);
    ig_lt::QuantStats ws = ig_lt::quant_stats_ref(wf.data(), wf.size(), wenc);
    const double wrel = ig_lt::rel_rms(ws);
    st_num("weight_quant_rel_rms", wrel,
           wrel > 0.015 && wrel < ig_lt::kWeightQuantCeilingRelRms,
           "(single-scale payload, band [0.015, 0.040]");
    // Harsh mixed-magnitude payload (4x spread between halves of each row):
    // per-tensor scaling spends range on the loud half, so the quiet half's
    // codes coarsen. Still under the documented 6% mixed-scale ceiling.
    std::vector<float> wmix((size_t)wn * wk);
    for (int r = 0; r < wn; r++)
        for (int c = 0; c < wk; c++)
            wmix[(size_t)r * wk + c] =
                ((float)((r * 37 + c * 11) % 1000) / 999.0f - 0.5f) *
                ((c % 2) ? 1.0f : 0.25f);
    float mmax = 0.0f;
    for (float v : wmix) mmax = std::fmax(mmax, std::fabs(v));
    const ig_lt::QuantStats mst =
        ig_lt::quant_stats_ref(wmix.data(), wmix.size(),
                               ig_lt::weight_encode_from_amax(mmax));
    st_num("weight_quant_mixed_scale_rel_rms", ig_lt::rel_rms(mst),
           ig_lt::rel_rms(mst) < 6.0e-2, "(mixed 4x payload, ceiling 6.0e-2)");
    st_num("weight_quant_saturated", (double)ws.saturated, ws.saturated == 0,
           "(must be 0)");
    st_num("weight_dequant_scale", (double)wdeq, wdeq > 0.0f, "(alpha factor)");
    // Decoded round trip of the reference encoder must equal the codec.
    bool codes_match = true;
    for (size_t i = 0; i < wq.size(); i += 4093)
        codes_match = codes_match && wq[i] == ig_lt::e4m3_byte(wf[i] * wenc);
    st_line("weight_codes_match", codes_match);

    // All-zero weight: scale 1.0 and zero rel-RMS (no 0/0 alpha).
    st_line("weight_scale_zero", ig_lt::weight_dequant_from_amax(0.0f) == 1.0f &&
                                      ig_lt::weight_encode_from_amax(0.0f) == 1.0f);
    // Non-finite amax: framed at 1.0 (the device amax kernel flags the tensor
    // separately and the ABI refuses it).
    st_line("weight_scale_nonfinite",
            ig_lt::weight_encode_from_amax(INFINITY) == 1.0f &&
                ig_lt::weight_dequant_from_amax(INFINITY) == 1.0f);

    // ---- SO-4 v2: per-output-channel scales ----
    // Same q8_0-shaped payload, but every row is rescaled by its own power of
    // two so row r's amax sits 2^-(r%17) below the tensor amax. That is the
    // shape a single scale cannot serve: below 2^-15 the quiet row's largest
    // value is already subnormal under the tensor scale (2^-6 in scaled units),
    // so its whole row rounds to a handful of subnormal codes. The per-row scale
    // must give it back its own mantissa.
    const int row_shift = 17;
    std::vector<float> wrow((size_t)wn * wk);
    for (int r = 0; r < wn; r++)
        for (int c = 0; c < wk; c++)
            wrow[(size_t)r * wk + c] = std::ldexp(wf[(size_t)r * wk + c],
                                                  -(r % row_shift));
    std::vector<float> enc_row((size_t)wn);
    float row_amax_max = 0.0f;
    for (int r = 0; r < wn; r++) {
        float a = 0.0f;
        for (int c = 0; c < wk; c++)
            a = std::fmax(a, std::fabs(wrow[(size_t)r * wk + c]));
        enc_row[(size_t)r] = ig_lt::weight_row_encode(a);
        row_amax_max = std::fmax(row_amax_max, a);
    }
    std::vector<uint8_t> wq_row((size_t)wn * wk);
    const ig_lt::RowQuantStats rst = ig_lt::quant_rows_ref(
        wrow.data(), (uint64_t)wn, (uint64_t)wk, enc_row.data(), wq_row.data());
    const double row_rel_got = std::sqrt(rst.sum_err / rst.sum_sq);
    st_num("weight_row_quant_rel_rms", row_rel_got,
           row_rel_got > 0.015 && row_rel_got < ig_lt::kWeightRowQuantCeilingRelRms,
           "(per-row payload, band [0.015, 0.040])");
    // The whole-tensor rel-RMS is dominated by the loud rows (the quiet rows
    // contribute their squared error *and* their squared signal at 2^-24 of the
    // loud ones), so a per-row scale does NOT move the global number much --
    // e4m3's relative precision is scale-invariant. What a single scale destroys
    // is the QUIET rows, i.e. exactly what the per-row figure reports.
    std::vector<float> enc_tensor((size_t)wn,
                                  ig_lt::weight_encode_from_amax(row_amax_max));
    std::vector<uint8_t> wq_tensor((size_t)wn * wk);
    const ig_lt::RowQuantStats tst = ig_lt::quant_rows_ref(
        wrow.data(), (uint64_t)wn, (uint64_t)wk, enc_tensor.data(), wq_tensor.data());
    const double tensor_rel = std::sqrt(tst.sum_err / tst.sum_sq);
    st_num("weight_row_quant_tensor_rel_rms", tensor_rel,
           std::fabs(tensor_rel - row_rel_got) < 0.05 * row_rel_got,
           "(same payload, ONE scale: global number is loud-row dominated)");
    st_num("weight_row_quant_worst_row", rst.worst_row_rel,
           rst.worst_row_rel < ig_lt::kWeightRowQuantCeilingRelRms,
           "(worst single output channel, per-row scale)");
    st_num("weight_row_quant_tensor_worst_row", tst.worst_row_rel,
           tst.worst_row_rel > 3.0 * rst.worst_row_rel,
           "(same payload, ONE scale: the rows it destroys)");
    st_num("weight_row_quant_saturated", (double)rst.saturated, rst.saturated == 0,
           "(must be 0: enc is derived from the row's own amax)");
    // Per-row codes must be the codec's bytes for that row's own multiplier.
    bool row_codes_match = true;
    for (int r = 0; r < wn; r += 7)
        for (int c = 0; c < wk; c += 97)
            row_codes_match = row_codes_match &&
                              wq_row[(size_t)r * wk + c] ==
                                  ig_lt::e4m3_byte(wrow[(size_t)r * wk + c] *
                                                   enc_row[(size_t)r]);
    st_line("weight_row_codes_match", row_codes_match);
    // Every row's own amax must be exactly representable after encoding (no
    // saturation, and the row maximum is inside the e4m3 ceiling).
    bool row_range_ok = true;
    for (int r = 0; r < wn; r++) {
        float a = 0.0f;
        for (int c = 0; c < wk; c++)
            a = std::fmax(a, std::fabs(wrow[(size_t)r * wk + c]));
        row_range_ok = row_range_ok && a * enc_row[(size_t)r] <= ig_lt::kE4M3Max;
    }
    st_line("weight_row_range_ok", row_range_ok);
    // A row with a single value must survive exactly (enc maps it to 448*(1-1e-4)
    // and e4m3 keeps 448 as a code).
    {
        float one[8];
        for (int i = 0; i < 8; i++) one[i] = 0.0f;
        one[3] = 1.2345f;
        const float e = ig_lt::weight_row_encode(1.2345f);
        st_line("weight_row_single_value", ig_lt::e4m3_byte(one[3] * e) == 0x7e &&
                                              e > 0.0f);
    }
    // Power-of-two policy: the multiplier is a power of two <= the exact one,
    // so no row can saturate, and the dequantization factor is exact (1/2^e).
    bool pow2_ok = true;
    bool pow2_exact = true;
    for (int r = 0; r < wn; r += 5) {
        float a = 0.0f;
        for (int c = 0; c < wk; c++)
            a = std::fmax(a, std::fabs(wrow[(size_t)r * wk + c]));
        const float exact = ig_lt::weight_row_encode(a, false);
        const float p2 = ig_lt::weight_row_encode(a, true);
        int expo = 0;
        const float m = std::frexp(p2, &expo);
        pow2_ok = pow2_ok && m == 0.5f && p2 <= exact * (1.0f + 1e-6f) &&
                  a * p2 <= ig_lt::kE4M3Max;
        pow2_exact = pow2_exact &&
                     ig_lt::weight_row_dequant(a, true) == std::ldexp(1.0f, -expo + 1);
    }
    st_line("weight_row_pow2_is_pow2", pow2_ok);
    st_line("weight_row_pow2_dequant_exact", pow2_exact);
    std::vector<float> enc_p2((size_t)wn);
    for (int r = 0; r < wn; r++) {
        float a = 0.0f;
        for (int c = 0; c < wk; c++)
            a = std::fmax(a, std::fabs(wrow[(size_t)r * wk + c]));
        enc_p2[(size_t)r] = ig_lt::weight_row_encode(a, true);
    }
    std::vector<uint8_t> wq_p2((size_t)wn * wk);
    const ig_lt::RowQuantStats pst = ig_lt::quant_rows_ref(
        wrow.data(), (uint64_t)wn, (uint64_t)wk, enc_p2.data(), wq_p2.data());
    st_num("weight_row_pow2_rel_rms", std::sqrt(pst.sum_err / pst.sum_sq),
           std::sqrt(pst.sum_err / pst.sum_sq) <
                   ig_lt::kWeightRowQuantCeilingRelRms &&
               pst.saturated == 0,
           "(same payload, power-of-two policy, ceiling 0.040)");
#endif
}

// SO-4 v2 post-scale epilogue: the bf16 encoder parity, the addressing rule
// (including a strided view and the banked o_a stack) and the cost of the
// second bf16 rounding. Host-only: it replays the kernel's arithmetic through
// ig_lt::post_scale_* and compares with the CUDA conversions directly.
void selftest_post_scale() {
#if !DS_LT_HAVE_FP8_HEADER
    st_line("post_scale", false, "cuda_fp8.h unavailable");
    return;
#else
    // 1. bf16 encode parity: the kernel calls __float2bfloat16, the reference
    //    calls bf16_round, and they must agree bit for bit over the encoding.
    bool bf_ok = true;
    uint32_t s = 0x12345678u;
    for (int i = 0; i < 4096; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        const float mant = (float)(s >> 8) / 8388608.0f - 1.0f;
        const float x = std::ldexp(mant, (int)(s % 40) - 20);
        bf_ok = bf_ok && ig_lt::bf16_value(ig_lt::bf16_bits(x)) ==
                             __bfloat162float(__float2bfloat16(x));
    }
    st_line("post_scale_bf16_parity", bf_ok);
    st_line("post_scale_bf16_specials",
            ig_lt::bf16_value(ig_lt::bf16_bits(0.0f)) == 0.0f &&
                ig_lt::bf16_bits(1.0f) == 0x3f80 && ig_lt::bf16_bits(-2.0f) == 0xc000 &&
                std::isinf(ig_lt::bf16_value(ig_lt::bf16_bits(INFINITY))));

    // 2. Addressing: rows=3, n=5, ldd=8 (three padding columns). The replay must
    //    write exactly rows*n elements at i*ldd+j, leave the padding at its
    //    sentinel, and match the kernel's arithmetic element by element.
    const uint64_t rows = 3;
    const uint64_t cols = 5;
    const uint64_t ld = 8;
    const uint16_t kSentinel = 0x3f80;  // bf16 1.0
    std::vector<uint16_t> buf((size_t)(rows * ld), kSentinel);
    const float scale[5] = {1.0f, 2.0f, 0.5f, -1.0f, 0.25f};
    for (uint64_t i = 0; i < rows; i++)
        for (uint64_t j = 0; j < cols; j++)
            buf[(size_t)ig_lt::post_scale_offset(i, j, ld)] =
                ig_lt::bf16_bits(0.5f * (float)(i + 1) + 0.125f * (float)j);
    std::vector<uint16_t> before = buf;
    const uint64_t written = ig_lt::post_scale_ref(buf.data(), rows, cols, ld, scale);
    st_num("post_scale_written", (double)written, written == rows * cols,
           "(rows*n, no padding element)");
    bool values_ok = true;
    bool padding_ok = true;
    for (uint64_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < ld; j++) {
            const uint64_t off = ig_lt::post_scale_offset(i, j, ld);
            if (j < cols) {
                values_ok = values_ok && buf[(size_t)off] == ig_lt::bf16_bits(
                                                            ig_lt::post_scale_elem(
                                                                ig_lt::bf16_value(before[(size_t)off]),
                                                                scale[j]));
            } else {
                padding_ok = padding_ok && buf[(size_t)off] == kSentinel;
            }
        }
    }
    st_line("post_scale_values", values_ok);
    st_line("post_scale_padding_untouched", padding_ok);

    // 3. Banked o_a: bank b's GEMM writes column b*rank + j of the stacked view,
    //    and the epilogue's stacked scale array is indexed by that same column,
    //    so the two addressing rules must agree exactly.
    const uint32_t bank_rank = 1024;
    const ig_lt::Plan oa = ig_lt::plan_for(8, bank_rank, 4096, 8 * 4096, 8 * 1024);
    const uint64_t d_view = (uint64_t)ig_lt::logical_offset(oa.d, 3, 5);
    const uint64_t bank_col = 2ull * bank_rank + 5;
    st_line("post_scale_bank_offset",
            d_view + 2ull * bank_rank == ig_lt::post_scale_offset(3, bank_col, 8 * 1024));
    st_line("post_scale_bank_scale_index", bank_col == 2ull * bank_rank + 5);
    // The stacked array covers every bank column of the row exactly once.
    st_line("post_scale_bank_covers_row",
            ig_lt::post_scale_offset(0, 8 * 1024 - 1, 8 * 1024) == 8 * 1024 - 1);

    // 4. Cost of the epilogue's rounding. The GEMM alpha carries only the
    //    activation dequantization, so the accumulator holds
    //    (true output / per-row factor); the epilogue multiplies the bf16
    //    result back up. With a power-of-two factor that multiply is exact and
    //    the epilogue adds nothing; with the exact (fractional) factor it adds
    //    a second bf16 rounding, ~sqrt(2) on the rel-RMS. Both stay far under
    //    the gate's 2e-2.
    const int m = 4;
    const int n = 64;
    const int k = 256;
    std::vector<float> a((size_t)m * k), w((size_t)n * k);
    std::vector<float> dq((size_t)n);
    s = 0x9e3779b9u;
    auto next_f = [&s]() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (float)(s >> 8) / 8388608.0f - 1.0f;
    };
    for (auto& v : a) v = next_f();
    for (auto& v : w) v = 0.03f * next_f();
    for (int j = 0; j < n; j++) {
        float amax = 0.0f;
        for (int t = 0; t < k; t++)
            amax = std::fmax(amax, std::fabs(w[(size_t)j * k + t]));
        dq[(size_t)j] = ig_lt::weight_row_dequant(amax);
    }
    double num_single = 0.0;
    double num_double = 0.0;
    double den = 0.0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double acc = 0.0;
            for (int t = 0; t < k; t++)
                acc += (double)a[(size_t)i * k + t] * (double)w[(size_t)j * k + t];
            const float y = (float)(acc / dq[(size_t)j]);  // fp32 accumulator
            const float gemm_out = ig_lt::bf16_round(y);   // cuBLASLt bf16 D
            const double single = (double)gemm_out * dq[(size_t)j];
            const double dbl =
                (double)ig_lt::bf16_round(gemm_out * dq[(size_t)j]);  // epilogue
            num_single += (single - acc) * (single - acc);
            num_double += (dbl - acc) * (dbl - acc);
            den += acc * acc;
        }
    }
    const double rel_single = std::sqrt(num_single / den);
    const double rel_double = std::sqrt(num_double / den);
    st_num("post_scale_round_single", rel_single, rel_single < 4.0e-3,
           "(bf16 GEMM output, one rounding)");
    st_num("post_scale_round_double", rel_double, rel_double < 5.0e-3,
           "(GEMM output + the epilogue's second rounding)");
    st_num("post_scale_round_ratio", rel_double / rel_single,
           rel_double / rel_single > 1.2 && rel_double / rel_single < 1.6,
           "(~sqrt(2): the second rounding is independent)");
    // Exactness of a power-of-two multiply in bf16: the epilogue's multiply can
    // never move a representable value off its own bf16 grid.
    bool pow2_exact = true;
    for (int i = 0; i < 4096; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        const float x = ((float)(s >> 8) / 8388608.0f - 1.0f) * 4.0f;
        const float b = ig_lt::bf16_round(x);
        if (!std::isfinite(b) || b == 0.0f) continue;
        for (int e = -6; e <= 6; e += 3) {
            const float want = b * std::ldexp(1.0f, e);
            pow2_exact = pow2_exact && ig_lt::bf16_round(want) == want;
        }
    }
    st_line("post_scale_pow2_multiply_exact", pow2_exact);
#endif
}

// Defined after selftest_bf16 (it is the heavier per-shape measurement) and
// called at its end.
void selftest_bf16_shapes();

// S-Fr3: the bf16 path's pure core -- descriptor derivation on the four real
// shapes (kv_a, idx_kv, idx_sc, idx_proj), the strided A/D views, the bf16
// round-nearest-even reference against the q8_0 container decode, the fp64 GEMM
// reference and its rel-RMS, and the numeric justification of both gate
// ceilings. Host only: no device call, so the sandbox gates this path before a
// lease.
void selftest_bf16() {
    // ---- 1. descriptor derivation on the four served shapes ----
    struct Site {
        const char* name;
        uint32_t n;
        uint32_t k;
    };
    const Site sites[] = {
        {"kv_a", 512, 4096},
        {"idx_kv", 256, 4096},
        {"idx_sc", 256, 4096},
        {"idx_proj", 64, 4096},
    };
    const uint32_t m = ig_lt::kM;
    bool tight_ok = true;
    bool layout_ok = true;
    for (const Site& st : sites) {
        const ig_lt::Plan p = ig_lt::bf16_plan_for(m, st.n, st.k, st.k, st.n);
        layout_ok = layout_ok && st_eq(p.a, m, st.k, st.k, true, 0) &&
                    st_eq(p.b, st.n, st.k, st.k, true, 1) &&
                    st_eq(p.d, m, st.n, st.n, true, 0) &&
                    st_eq(p.c, m, st.n, st.n, true, 0);
        tight_ok = tight_ok && ig_lt::plan_tight(p, (uint64_t)m * st.k,
                                                 (uint64_t)st.n * st.k,
                                                 (uint64_t)m * st.n);
    }
    st_line("bf16_site_layouts", layout_ok, "(A R m x k ld=lda N, B R n x k ld=k T, C/D R m x n)");
    st_line("bf16_site_tight_spans", tight_ok, "(all four shapes span exactly their buffers)");

    // Strided views: a bank-style A row stride and a padded D row. plan_fits must
    // accept the padded footprint and reject a buffer that only covers the tight
    // one, which is the mistake a call site actually makes.
    const ig_lt::Plan pad = ig_lt::bf16_plan_for(m, 512, 4096, 2 * 4096, 1024);
    st_line("bf16_padded_spans",
            ig_lt::plan_fits(pad, (uint64_t)m * 2 * 4096, (uint64_t)512 * 4096,
                             (uint64_t)m * 1024, nullptr));
    st_line("bf16_padded_rejects_tight_buffers",
            !ig_lt::plan_fits(pad, (uint64_t)m * 4096, (uint64_t)512 * 4096,
                              (uint64_t)m * 512, nullptr));

    // Refusals the engine relies on when it decides not to arm a site: a prefill
    // block (m > 16), an unaligned K, and the two leading-dimension guards.
    st_line("bf16_refuse_m_over_max",
            ig_lt::shape_refusal(17, 512, 4096, 4096, 512) != nullptr);
    st_line("bf16_refuse_k_unaligned",
            ig_lt::shape_refusal(8, 512, 4100, 4100, 512) != nullptr);
    st_line("bf16_refuse_lda_below_k",
            ig_lt::shape_refusal(8, 512, 4096, 4000, 512) != nullptr);
    st_line("bf16_refuse_ldd_below_n",
            ig_lt::shape_refusal(8, 512, 4096, 4096, 500) != nullptr);

    // ---- 1b. W5-L1: the long cell's m == 1 plan --------------------------
    // The t==1 sub-switch serves the same four sites at m == 1 (nvjet has an
    // M=1 tile). The shape gate must accept that row and the descriptors must
    // be the same tight derivation, or the engine's load-time warm and the
    // decode call site would disagree. m == 0 stays refused.
    const ig_lt::Plan t1 = ig_lt::bf16_plan_for(1, 512, 4096, 4096, 512);
    st_line("bf16_t1_m1_plan",
            ig_lt::shape_refusal(1, 512, 4096, 4096, 512) == nullptr &&
                st_eq(t1.a, 1, 4096, 4096, true, 0) &&
                st_eq(t1.b, 512, 4096, 4096, true, 1) &&
                st_eq(t1.d, 1, 512, 512, true, 0) &&
                st_eq(t1.c, 1, 512, 512, true, 0) &&
                ig_lt::plan_tight(t1, 4096, (uint64_t)512 * 4096, 512),
            "(m == 1 accepted: A R 1 x k, D/C R 1 x n, tight spans)");
    st_line("bf16_t1_m0_refused",
            ig_lt::shape_refusal(0, 512, 4096, 4096, 512) != nullptr);

    // ---- 2. the fp64 GEMM reference's addressing (strided A and D) ----
    // A is m x k with a row stride larger than k and garbage in the padding
    // columns; B is n x k tight; D is m x n with a padded row stride. The
    // reference must (a) equal a logical-offset replay of the same operand
    // values and (b) never read A's padding.
    const uint32_t rm = 3;
    const uint32_t rn = 5;
    const uint32_t rk = 64;
    const uint32_t rlda = 80;
    const uint32_t rldd = 7;
    std::vector<uint16_t> abuf((size_t)rm * rlda, 0x7fc0);  // bf16 NaN in padding
    std::vector<uint16_t> bbuf((size_t)rn * rk);
    std::vector<uint16_t> dbuf((size_t)rm * rldd, 0x7fc0);
    uint32_t s = 0x9e3779b9u;
    auto next_u = [&s]() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (float)((s >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    for (uint32_t i = 0; i < rm; i++)
        for (uint32_t t = 0; t < rk; t++)
            abuf[(size_t)i * rlda + t] = ig_lt::bf16_bits(next_u() * 2.0f - 1.0f);
    for (uint32_t j = 0; j < rn; j++)
        for (uint32_t t = 0; t < rk; t++)
            bbuf[(size_t)j * rk + t] = ig_lt::bf16_bits(next_u() * 2.0f - 1.0f);
    std::vector<double> got((size_t)rm * rldd, 0.0);
    ig_lt::bf16_gemm_ref(abuf.data(), bbuf.data(), rm, rn, rk, rlda, rldd, got.data());
    bool addr_ok = true;
    bool padding_ok = true;
    for (uint32_t i = 0; i < rm; i++) {
        for (uint32_t j = 0; j < rn; j++) {
            double acc = 0.0;
            for (uint32_t t = 0; t < rk; t++)
                acc += (double)ig_lt::bf16_value(abuf[(size_t)i * rlda + t]) *
                       (double)ig_lt::bf16_value(bbuf[(size_t)j * rk + t]);
            addr_ok = addr_ok && acc == got[(size_t)i * rldd + j];
        }
        padding_ok = padding_ok && got[(size_t)i * rldd + rn] == 0.0;
    }
    st_line("bf16_gemm_ref_strided_addr", addr_ok, "(i*lda reads, i*ldd writes)");
    st_line("bf16_gemm_ref_padding_untouched", padding_ok, "(columns [n, ldd) never written)");

    // ---- 3. rel-RMS of the fp64 reference against a device-shaped output ----
    std::vector<float> fout((size_t)rm * rldd, 0.0f);
    for (uint32_t i = 0; i < rm; i++)
        for (uint32_t j = 0; j < rn; j++)
            fout[(size_t)i * rldd + j] = (float)got[(size_t)i * rldd + j];
    // An f32 output built from the fp64 reference differs only by f32's own
    // rounding (2^-24), which pins the helper's denominator as well as the
    // absence of an off-by-one in its addressing.
    const double exact_rel = ig_lt::bf16_gemm_rel_rms(got.data(), fout.data(), rm, rn, rldd);
    st_num("bf16_rel_rms_f32_rounding", exact_rel, exact_rel < 1.0e-7,
           "(f32 output of the fp64 reference: float epsilon only)");
    for (uint32_t i = 0; i < rm; i++)
        for (uint32_t j = 0; j < rn; j++)
            fout[(size_t)i * rldd + j] *= 1.0f + 1.0e-3f;
    const double scaled = ig_lt::bf16_gemm_rel_rms(got.data(), fout.data(), rm, rn, rldd);
    st_num("bf16_rel_rms_one_permille", scaled,
           scaled > 9.0e-4 && scaled < 1.1e-3, "(a 1e-3 relative gain reads back as 1e-3)");

    // ---- 4. the conversion reference (f32 -> bf16, RNE) ----
    // 4a. exactness on the bf16 grid and the two specials the path can meet.
    const float exact[] = {0.0f, 1.0f, -2.0f, 1.5f, 0.125f, -0.0625f, 3.0f};
    bool exact_ok = true;
    for (float x : exact) exact_ok = exact_ok && ig_lt::bf16_round(x) == x;
    st_line("bf16_ref_grid_exact", exact_ok, "(values already on the bf16 grid round to themselves)");
    std::vector<float> one(1, 1.0f);
    std::vector<uint16_t> one_b(1, 0);
    const ig_lt::Bf16QuantStats one_st = ig_lt::bf16_quant_ref(one.data(), 1, 1, one_b.data());
    st_line("bf16_ref_one_is_0x3f80", one_b[0] == 0x3f80 && ig_lt::bf16_rel_rms(one_st) == 0.0);

    // 4b. the error band on a random payload: bf16's relative step is 2^-7, so
    // round-to-nearest-even gives 2^-8/sqrt(3) = 2.26e-3 at worst and 1.6e-3 on a
    // Gaussian payload. A correct pass therefore lands inside [1.2e-3, 2.6e-3],
    // and a truncating implementation (always rounding down) lands at ~3.2e-3
    // AND is biased, which the bias check below catches.
    const uint64_t rows = 6;
    const uint64_t k = 4096;
    std::vector<float> src((size_t)rows * k);
    for (size_t i = 0; i < src.size(); i++) {
        // Gaussian in [-4, 4] with a per-row gain spread, like a real tensor.
        const double u1 = (double)next_u();
        const double u2 = (double)next_u();
        const double g = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307 * u2);
        src[i] = (float)(g * std::ldexp(1.0, (int)(i / k) % 4));
    }
    std::vector<uint16_t> enc((size_t)rows * k, 0);
    const ig_lt::Bf16QuantStats cst = ig_lt::bf16_quant_ref(src.data(), rows, k, enc.data());
    const double conv_rel = ig_lt::bf16_rel_rms(cst);
    st_num("bf16_conv_rel_rms", conv_rel,
           conv_rel > 1.2e-3 && conv_rel < ig_lt::kBF16WeightQuantCeilingRelRms,
           "(2^-8/sqrt(3) band, under the 2.6e-3 ceiling)");
    st_num("bf16_conv_worst_row", cst.worst_row_rel,
           cst.worst_row_rel < ig_lt::kBF16WeightQuantCeilingRelRms,
           "(the worst output channel is also under the ceiling)");
    st_line("bf16_conv_no_nonfinite", cst.nonfinite == 0);
    // Round-to-nearest-EVEN is unbiased: the signed error sum over a random
    // payload is orders of magnitude below the absolute error sum, whereas a
    // truncating conversion would show a full half-step bias.
    double signed_err = 0.0;
    double abs_err = 0.0;
    for (size_t i = 0; i < src.size(); i++) {
        const double d = (double)ig_lt::bf16_value(enc[i]) - (double)src[i];
        signed_err += d;
        abs_err += std::fabs(d);
    }
    st_num("bf16_conv_unbiased", std::fabs(signed_err) / (abs_err > 0.0 ? abs_err : 1.0),
           std::fabs(signed_err) / (abs_err > 0.0 ? abs_err : 1.0) < 5.0e-2,
           "(|signed|/|abs| error sum: RNE ~1/sqrt(N), truncation ~1)");

    // ---- 5. the same conversion through a REAL q8_0 container ----
    // The engine's three q8_0 sites (kv_a, idx_kv, idx_sc) hand the ABI the
    // container, so the reference's denominator is the container's own f32
    // decode, not the f32 tensor the container was built from. One row is
    // enough to pin the path (the errors are per-element and independent).
    {
        const uint64_t qk = 4096;
        const uint64_t qrow_bytes = ig_lt::q8_row_bytes(qk);
        std::vector<uint8_t> q8((size_t)qrow_bytes, 0);
        std::vector<float> dec((size_t)qk, 0.0f);
        const uint32_t nblocks = (uint32_t)(qk / ig_lt::kQ8Block);
        for (uint32_t b = 0; b < nblocks; b++) {
            float blk[ig_lt::kQ8Block];
            float amax = 0.0f;
            for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                const double u1 = (double)next_u();
                const double u2 = (double)next_u();
                blk[i] = (float)(std::sqrt(-2.0 * std::log(u1)) *
                                 std::cos(6.283185307 * u2));
                amax = std::fmax(amax, std::fabs(blk[i]));
            }
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            const __half h = __float2half(sc);
            uint16_t u = 0;
            std::memcpy(&u, &h, sizeof(u));
            std::memcpy(q8.data() + (size_t)b * ig_lt::kQ8BlockBytes, &u, 2);
            for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                const float c = ig_lt::i8_code(sc > 0.0f ? blk[i] / sc : 0.0f);
                ((int8_t*)(q8.data() + (size_t)b * ig_lt::kQ8BlockBytes + 2))[i] =
                    (int8_t)c;
                dec[(size_t)b * ig_lt::kQ8Block + i] = ig_lt::q8_value(q8.data(), b, i);
            }
        }
        std::vector<uint16_t> qenc((size_t)qk, 0);
        const ig_lt::Bf16QuantStats qst =
            ig_lt::bf16_quant_ref(dec.data(), 1, qk, qenc.data());
        const double qrel = ig_lt::bf16_rel_rms(qst);
        st_num("bf16_q8_container_rel_rms", qrel,
               qrel > 1.2e-3 && qrel < ig_lt::kBF16WeightQuantCeilingRelRms,
               "(vs the container's f32 decode: same floor, no extra loss)");
        st_line("bf16_q8_container_nonfinite", qst.nonfinite == 0);
    }

    // ---- 6. the format / wire ceilings are justified by the arithmetic ----
    // The wire gate compares f32 accumulation against the fp64 reference: the
    // worst case over K=4096 random-sign products is ~sqrt(K)*2^-24, and the
    // ceiling must sit above it by a wide margin (it must catch a wiring bug,
    // not a rounding order).
    const double acc_floor = std::sqrt(4096.0) * 5.9604644775390625e-8;
    st_line("bf16_wire_ceiling_above_accum", ig_lt::kBF16WireGateRelRms > 8.0 * acc_floor);
    // The format gate compares against the f32 operands: a bf16 round on each of
    // the two is sqrt(2)*2^-8/sqrt(3) = 3.19e-3 in the WORST binade, so the
    // ceiling must cover that (a correct pass cannot exceed it) while staying
    // below the ~2x a truncating conversion would produce.
    const double per_operand_worst = std::ldexp(1.0, -8) / std::sqrt(3.0);
    const double fmt_floor = std::sqrt(2.0) * per_operand_worst;
    st_line("bf16_format_ceiling_above_floor",
            ig_lt::kBF16FormatGateRelRms > 1.5 * fmt_floor);
    st_line("bf16_weight_ceiling_above_floor",
            ig_lt::kBF16WeightQuantCeilingRelRms > 1.1 * per_operand_worst);
    st_line("bf16_act_ceiling_above_floor",
            ig_lt::kBF16ActQuantCeilingRelRms > 1.1 * per_operand_worst);
    st_line("bf16_min_arch_is_ampere", ig_lt::kBF16MinArch == 80);

    // ---- 7. the staging contract (gate allocation vs descriptor spans) ----
    const ig_lt::Bf16StagingBytes sb = ig_lt::bf16_staging_bytes(m, 512, 4096, 4096, 512);
    st_line("bf16_staging_bytes",
            sb.a_f32 == (uint64_t)m * 4096 * 4 && sb.a_bf16 == (uint64_t)m * 4096 * 2 &&
                sb.b_bf16 == (uint64_t)512 * 4096 * 2 &&
                sb.b_f32 == (uint64_t)512 * 4096 * 4 &&
                sb.d_f32 == (uint64_t)m * 512 * 4);
    // The f32 weight source can never be the activation tile: n*k*4 is strictly
    // larger than m*lda*4 for every served shape, so a gate that staged the
    // tile there would read past it (this is the assertion that keeps the two
    // apart).
    st_line("bf16_b_f32_larger_than_activation", sb.b_f32 > sb.a_f32);

    // The report's per-projection numbers (host, same arithmetic as the device
    // gate), so the sandbox can quote them before a lease.
    selftest_bf16_shapes();
}

// S-Fr3: per-served-shape host measurement. What the device gate measures ON
// THE LEASE, measured HERE with the same arithmetic the device runs (bf16_bits
// for the conversion, q8_value for the container decode, an fp64 GEMM for the
// reference, and bf16_gemm_ref over the rounded operands for the pipeline):
//   * the weight conversion rel-RMS against the container's own f32 decode,
//   * the activation cast rel-RMS on a unit-RMS tile,
//   * the END-TO-END rel-RMS of the bf16 pipeline against the fp64 GEMM of the
//     f32 operands -- the number the drift gate has to accept.
// m = 8 (the R=8 lane's width) because the error is an average over
// k-length dots and does not depend on the row count.
void selftest_bf16_shapes() {
    struct Shape {
        const char* name;
        uint32_t n;
    };
    // Exactly the four the engine serves (same table as the device gate).
    const Shape shapes[] = {
        {"kv_a", 512},
        {"idx_kv", 256},
        {"idx_sc", 256},
        {"idx_proj", 64},
    };
    const uint32_t m = ig_lt::kM;
    const uint32_t k = 4096;
    uint32_t seed = 0x7f4a7c15u;
    auto next_u = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)((seed >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    auto normal = [&next_u]() {
        const float u1 = next_u();
        const float u2 = next_u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    };
    for (const Shape& sh : shapes) {
        // Weights: a real q8_0 container (32-value blocks, one f16 scale each)
        // with a per-output-channel gain spread, then that container's own f32
        // decode -- the reference every number here is measured against.
        const uint32_t wblocks = k / ig_lt::kQ8Block;
        std::vector<uint8_t> q8((size_t)sh.n * ig_lt::q8_row_bytes(k));
        std::vector<float> wf32((size_t)sh.n * k);
        for (uint32_t r = 0; r < sh.n; r++) {
            const float gain = std::ldexp(1.0f, -(int)(r % 5));
            uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes(k);
            for (uint32_t b = 0; b < wblocks; b++) {
                float blk[ig_lt::kQ8Block];
                float amax = 0.0f;
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    blk[i] = gain * normal();
                    amax = std::fmax(amax, std::fabs(blk[i]));
                }
                const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
                const __half h = __float2half(sc);
                uint16_t u = 0;
                std::memcpy(&u, &h, sizeof(u));
                std::memcpy(row + b * ig_lt::kQ8BlockBytes, &u, 2);
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    const float c = ig_lt::i8_code(sc > 0.0f ? blk[i] / sc : 0.0f);
                    ((int8_t*)(row + b * ig_lt::kQ8BlockBytes + 2))[i] = (int8_t)c;
                    wf32[(size_t)r * k + b * ig_lt::kQ8Block + i] =
                        ig_lt::q8_value(row, b, i);
                }
            }
        }
        std::vector<uint16_t> wbf((size_t)sh.n * k);
        const ig_lt::Bf16QuantStats wst =
            ig_lt::bf16_quant_ref(wf32.data(), sh.n, k, wbf.data());
        // Activations: unit-RMS rows, i.e. what the batch lane hands a
        // projection after the attention RMS norm.
        std::vector<float> af((size_t)m * k);
        for (size_t i = 0; i < af.size(); i++) af[i] = normal();
        std::vector<uint16_t> abf((size_t)m * k);
        const ig_lt::Bf16QuantStats ast =
            ig_lt::bf16_quant_ref(af.data(), m, k, abf.data());
        // The bf16 pipeline's output (fp64 GEMM of the rounded operands) against
        // the fp64 GEMM of the f32 operands the conversion consumed.
        std::vector<double> ref_bf((size_t)m * sh.n, 0.0);
        ig_lt::bf16_gemm_ref(abf.data(), wbf.data(), m, sh.n, k, k, sh.n, ref_bf.data());
        double num = 0.0;
        double den = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < sh.n; j++) {
                double f = 0.0;
                for (uint32_t t = 0; t < k; t++)
                    f += (double)af[(size_t)i * k + t] * (double)wf32[(size_t)j * k + t];
                const double g = ref_bf[(size_t)i * sh.n + j];
                num += (g - f) * (g - f);
                den += f * f;
            }
        }
        const double total = den > 0.0 ? std::sqrt(num / den) : -1.0;
        const double wrel = ig_lt::bf16_rel_rms(wst);
        const double arel = ig_lt::bf16_rel_rms(ast);
        char what[192];
        std::snprintf(what, sizeof(what), "n=%u k=%u m=%u", sh.n, k, m);
        char wname[64];
        char aname[64];
        char tname[64];
        std::snprintf(wname, sizeof(wname), "bf16_shape_%s_w_rel", sh.name);
        std::snprintf(aname, sizeof(aname), "bf16_shape_%s_act_rel", sh.name);
        std::snprintf(tname, sizeof(tname), "bf16_shape_%s_total_rel", sh.name);
        st_num(wname, wrel, wrel > 0.0 && wrel < ig_lt::kBF16WeightQuantCeilingRelRms,
               "(q8_0 container -> bf16, vs its own f32 decode)");
        st_num(aname, arel, arel > 0.0 && arel < ig_lt::kBF16ActQuantCeilingRelRms,
               "(unit-RMS f32 tile -> bf16)");
        st_num(tname, total, total > 0.0 && total < ig_lt::kBF16FormatGateRelRms,
               "(bf16 pipeline vs the q8_0-container fp64 GEMM: the drift-gate risk)");
        (void)what;
    }
}

// Defined after selftest_i8 (it is the heavier per-shape measurement) and
// called at its end.
void selftest_i8_shapes();

// W0: the int8 path's pure core -- descriptor derivation, rounding rule,
// per-tensor / per-row weight scales, the exact integer GEMM reference, the
// fused epilogue's addressing and multiply order, and the staging contract.
// Host only: no device call, so the build can be gated before a lease.
void selftest_i8() {
    // ---- 1. descriptor derivation (the bench's measured lt8 wiring) ----
    const ig_lt::Plan p = ig_lt::i8_plan_for(3, 5, 64, 64);
    st_line("i8_a_layout", st_eq(p.a, 64, 3, 64, false, 1));
    st_line("i8_b_layout", st_eq(p.b, 64, 5, 64, false, 0));
    st_line("i8_d_layout", st_eq(p.d, 3, 5, 5, true, 0));
    // Every logical (i, j) must land on the row-major index of the buffer the
    // caller fills: A[i][t] = i*lda + t, B[j][t] = j*k + t, D[i][j] = i*n + j.
    bool addr_ok = true;
    for (uint32_t i = 0; i < 3; i++)
        for (uint32_t t = 0; t < 64; t++)
            addr_ok = addr_ok && ig_lt::logical_offset(p.a, i, t) == (int64_t)i * 64 + t;
    for (uint32_t t = 0; t < 64; t++)
        for (uint32_t j = 0; j < 5; j++)
            addr_ok = addr_ok && ig_lt::logical_offset(p.b, t, j) == (int64_t)j * 64 + t;
    for (uint32_t i = 0; i < 3; i++)
        for (uint32_t j = 0; j < 5; j++)
            addr_ok = addr_ok && ig_lt::logical_offset(p.d, i, j) == (int64_t)i * 5 + j;
    st_line("i8_addressing_replay", addr_ok);
    // Strided A (lda > k) must move the row without moving the column.
    const ig_lt::Plan pa = ig_lt::i8_plan_for(4, 8, 128, 160);
    st_line("i8_a_stride",
            ig_lt::logical_offset(pa.a, 3, 7) == 3 * 160 + 7 &&
                ig_lt::logical_offset(pa.a, 0, 7) == 7);
    // The three served shapes: tight everywhere (lda == k, ldd == n) and the
    // descriptors address exactly the buffers the engine hands over.
    const ig_lt::Plan kv = ig_lt::i8_plan_for(8, 512, 4096, 4096);
    st_line("i8_kv_a_fits",
            ig_lt::plan_fits(kv, 8ull * 4096, 512ull * 4096, 8ull * 512, nullptr) &&
                ig_lt::plan_tight(kv, 8ull * 4096, 512ull * 4096, 8ull * 512));
    const ig_lt::Plan ikv = ig_lt::i8_plan_for(8, 256, 4096, 4096);
    const ig_lt::Plan isc = ig_lt::i8_plan_for(8, 256, 4096, 4096);
    st_line("i8_idx_fits",
            ig_lt::plan_fits(ikv, 8ull * 4096, 256ull * 4096, 8ull * 256, nullptr) &&
                ig_lt::plan_fits(isc, 8ull * 4096, 256ull * 4096, 8ull * 256, nullptr) &&
                ikv.d.ld == 256 && isc.d.ld == 256);
    // Negative: a COL-major D descriptor with ld=n is the 2026-10-20 OOB bug.
    ig_lt::Plan bug = ig_lt::i8_plan_for(8, 512, 4096, 4096);
    bug.d = ig_lt::Layout{8, 512, 512, false, 0};
    st_line("i8_reject_col_d", !ig_lt::plan_fits(bug, 8ull * 4096, 512ull * 4096,
                                                 8ull * 512, nullptr));
    // Refusal table (must match the engine's pre-checks).
    st_line("i8_refuse_k_align", ig_lt::i8_shape_refusal(8, 512, 4008, 4008, 512) != nullptr);
    st_line("i8_refuse_m", ig_lt::i8_shape_refusal(17, 512, 4096, 4096, 512) != nullptr);
    st_line("i8_refuse_lda", ig_lt::i8_shape_refusal(8, 512, 4096, 4095, 512) != nullptr);
    st_line("i8_refuse_ldd", ig_lt::i8_shape_refusal(8, 512, 4096, 4096, 511) != nullptr);
    st_line("i8_accept_served",
            ig_lt::i8_shape_refusal(8, 512, 4096, 4096, 512) == nullptr &&
                ig_lt::i8_shape_refusal(8, 256, 4096, 4096, 256) == nullptr &&
                ig_lt::i8_shape_refusal(2, 256, 4096, 4096, 256) == nullptr);

    // ---- 2. the rounding rule (round-nearest-EVEN, saturating) ----
    st_line("i8_code_ties_even",
            ig_lt::i8_code(0.5f) == 0 && ig_lt::i8_code(1.5f) == 2 &&
                ig_lt::i8_code(2.5f) == 2 && ig_lt::i8_code(3.5f) == 4 &&
                ig_lt::i8_code(-0.5f) == 0 && ig_lt::i8_code(-1.5f) == -2 &&
                ig_lt::i8_code(-2.5f) == -2);
    st_line("i8_code_exact", ig_lt::i8_code(0.0f) == 0 && ig_lt::i8_code(1.4f) == 1 &&
                                 ig_lt::i8_code(-1.4f) == -1 &&
                                 ig_lt::i8_code(127.0f) == 127 &&
                                 ig_lt::i8_code(-127.0f) == -127);
    st_line("i8_code_saturates",
            ig_lt::i8_code(127.4f) == 127 && ig_lt::i8_code(-127.4f) == -127 &&
                ig_lt::i8_code(1.0e9f) == 127 && ig_lt::i8_code(-1.0e9f) == -127 &&
                ig_lt::i8_code(INFINITY) == 127 && ig_lt::i8_code(-INFINITY) == -127);

    // ---- 3. the encode/dequantization pair ----
    const float amax_pin = 3.75f;
    const float enc_pin = ig_lt::i8_encode_from_amax(amax_pin);
    const float deq_pin = ig_lt::i8_dequant_from_amax(amax_pin);
    st_line("i8_encode_roundtrip",
            std::fabs(enc_pin * deq_pin - 1.0f) < 1.0e-6f && enc_pin > 0.0f &&
                amax_pin * enc_pin <= ig_lt::kI8Max &&
                amax_pin * enc_pin > ig_lt::kI8Max * 0.999f);
    // The largest element must land on code 127 exactly (full range used, no
    // saturation counted).
    st_line("i8_encode_amax_is_127", ig_lt::i8_code(amax_pin * enc_pin) == 127);
    st_line("i8_encode_zero", ig_lt::i8_encode_from_amax(0.0f) == 1.0f &&
                                  ig_lt::i8_dequant_from_amax(0.0f) == 1.0f);
    st_line("i8_encode_nonfinite", ig_lt::i8_encode_from_amax(INFINITY) == 1.0f &&
                                       ig_lt::i8_encode_from_amax(NAN) == 1.0f);

    // ---- 4. weight reference: per-tensor vs per-row on one payload ----
#if !DS_LT_HAVE_FP8_HEADER
    st_line("i8_fp8_header", false, "cuda_fp8.h unavailable");
    return;
#else
    // A REAL q8_0 container built from approximately-Gaussian values: 32-value
    // blocks with one f16 scale per block, rows scaled by their own power of two
    // so the per-tensor policy has to spend its range on the loudest row (the
    // shape that made the fp8 path go per-output-channel). Raw integer codes
    // would be re-quantized losslessly against a per-row factor and would hide
    // the mechanism this reference exists to measure.
    const int wn = 48;
    const int wk = 4096;
    std::vector<uint8_t> q8((size_t)wn * ig_lt::q8_row_bytes((uint64_t)wk));
    std::vector<float> wf((size_t)wn * wk);
    uint32_t wseed = 0x7f4a7c15u;
    auto wnext = [&wseed]() {
        wseed ^= wseed << 13;
        wseed ^= wseed >> 17;
        wseed ^= wseed << 5;
        return (float)(wseed >> 8) / 8388608.0f - 1.0f;  // uniform (-1, 1]
    };
    // Sum of three uniforms: approximately Gaussian (sigma = 0.5), which is the
    // shape the real decoded weights have.
    auto wnormal = [&wnext]() { return wnext() + wnext() + wnext(); };
    for (int r = 0; r < wn; r++) {
        uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes((uint64_t)wk);
        const float row_gain = std::ldexp(1.0f, -(r % 17));
        for (int b = 0; b < wk / 32; b++) {
            float blk[32];
            float amax_blk = 0.0f;
            for (int i = 0; i < 32; i++) {
                blk[i] = row_gain * wnormal();
                amax_blk = std::fmax(amax_blk, std::fabs(blk[i]));
            }
            const float scale = amax_blk > 0.0f ? amax_blk / ig_lt::kI8Max : 0.0f;
            const __half h = __float2half(scale);
            uint16_t u;
            std::memcpy(&u, &h, sizeof(u));
            std::memcpy(row + b * 34, &u, 2);
            for (int i = 0; i < 32; i++)
                ((int8_t*)(row + b * 34 + 2))[i] = ig_lt::i8_code(
                    scale > 0.0f ? blk[i] / scale : 0.0f);
        }
        for (int b = 0; b < wk / 32; b++)
            for (int i = 0; i < 32; i++)
                wf[(size_t)r * wk + b * 32 + i] =
                    ig_lt::q8_value(row, (uint64_t)b, (uint64_t)i);
    }
    // Per-row factors from each row's own amax.
    float tensor_amax = 0.0f;
    std::vector<float> enc_row((size_t)wn);
    for (int r = 0; r < wn; r++) {
        float a = 0.0f;
        for (int c = 0; c < wk; c++)
            a = std::fmax(a, std::fabs(wf[(size_t)r * wk + c]));
        enc_row[(size_t)r] = ig_lt::i8_encode_from_amax(a);
        tensor_amax = std::fmax(tensor_amax, a);
    }
    std::vector<int8_t> wq_row((size_t)wn * wk);
    const ig_lt::I8QuantStats row_st = ig_lt::i8_quant_rows_ref(
        wf.data(), (uint64_t)wn, (uint64_t)wk, enc_row.data(), wq_row.data());
    const double row_rel = std::sqrt(row_st.sum_err / row_st.sum_sq);
    st_num("i8_weight_row_rel_rms", row_rel,
           row_rel > 0.005 && row_rel < ig_lt::kI8WeightQuantCeilingRelRms,
           "(per-row payload, band [0.005, 0.020])");
    st_num("i8_weight_row_worst_row", row_st.worst_row_rel,
           row_st.worst_row_rel > 0.005 &&
               row_st.worst_row_rel < ig_lt::kI8WeightQuantCeilingRelRms,
           "(worst output channel, per-row scale)");
    st_num("i8_weight_row_saturated", (double)row_st.saturated,
           row_st.saturated == 0, "(must be 0: enc comes from the row's amax)");
    // Same payload, ONE factor: the global number barely moves (loud rows
    // dominate both sums) but the quiet rows are destroyed -- that is the
    // per-tensor policy the bench's lt8 arm timed, and the reason the shipped
    // path is per-row.
    const float enc_t = ig_lt::i8_encode_from_amax(tensor_amax);
    std::vector<int8_t> wq_t((size_t)wn * wk);
    const ig_lt::I8QuantStats t_st = ig_lt::i8_quant_tensor_ref(
        wf.data(), (uint64_t)wn, (uint64_t)wk, enc_t, wq_t.data());
    const double t_rel = std::sqrt(t_st.sum_err / t_st.sum_sq);
    st_num("i8_weight_tensor_rel_rms", t_rel,
           t_rel > 0.005 && t_rel < ig_lt::kI8WeightQuantCeilingRelRms,
           "(same payload, ONE factor: loud-row dominated)");
    st_num("i8_weight_tensor_worst_row", t_st.worst_row_rel,
           t_st.worst_row_rel > 3.0 * row_st.worst_row_rel,
           "(ONE factor: the quiet rows it destroys)");
    st_num("i8_weight_tensor_saturated", (double)t_st.saturated,
           t_st.saturated == 0, "(must be 0: enc comes from the tensor amax)");
    // Codes must be the shared rounding rule for that row's own factor.
    bool codes_ok = true;
    for (int r = 0; r < wn; r += 5)
        for (int c = 0; c < wk; c += 97)
            codes_ok = codes_ok && wq_row[(size_t)r * wk + c] ==
                                       ig_lt::i8_code(wf[(size_t)r * wk + c] *
                                                      enc_row[(size_t)r]);
    st_line("i8_weight_codes_match", codes_ok);
    // int8 cells little enough of the range that a real Gaussian row is well
    // inside the ceiling; the decoded round trip must also be dequant-consistent.
    st_line("i8_weight_dequant",
            ig_lt::i8_code_value(wq_row[0], 1.0f / enc_row[0]) ==
                (float)wq_row[0] / enc_row[0]);

    // ---- 5. the exact integer GEMM reference ----
    // Hand-computed: k=4, A = [[1,2,3,4],[0,-1,2,-3]], B = [[1,0,0,1],[2,2,0,0],
    // [0,0,3,0]] -> row0 = [1+4, 4, 9, 1] = [5, 4, 9, 1]; row1 = [-2, -2, 6, -3].
    // A = [[1,2,3,4],[0,-1,2,-3]];
    // B0 = [1,0,0,1], B1 = [2,2,0,0], B2 = [0,0,3,0].
    // row0 = [1+4, 2+4, 9] = [5, 6, 9];
    // row1 = [-3, -2, 2*3] = [-3, -2, 6].
    const int8_t a8[8] = {1, 2, 3, 4, 0, -1, 2, -3};
    const int8_t b8[12] = {1, 0, 0, 1, 2, 2, 0, 0, 0, 0, 3, 0};
    int64_t d8[6] = {0, 0, 0, 0, 0, 0};
    ig_lt::i8_gemm_ref(a8, b8, 2, 3, 4, 4, d8);
    st_line("i8_gemm_ref_exact", d8[0] == 5 && d8[1] == 6 && d8[2] == 9 &&
                                     d8[3] == -3 && d8[4] == -2 && d8[5] == 6);
    // k=4096 int8 dot cannot overflow s32: max |acc| = 4096*127*127 = 6.6e7.
    st_line("i8_gemm_no_overflow", 4096.0 * 127.0 * 127.0 < 2147483647.0);

    // ---- 6. the fused epilogue ----
    const uint64_t rows = 3;
    const uint64_t cols = 5;
    const uint64_t ldd = 8;
    const int64_t cbuf[15] = {1, -2, 3, -4, 5, 6, -7, 8, -9, 10, 11, 12, -13, 14, -15};
    const float ascale[1] = {0.03125f};
    const float wscale[5] = {1.0f, 2.0f, 0.5f, -1.0f, 0.25f};
    const float pad = 1234.5f;
    std::vector<float> d((size_t)(rows * ldd), pad);
    const uint64_t written = ig_lt::i8_epilogue_ref(cbuf, d.data(), rows, cols, ldd,
                                                    ascale, wscale);
    st_num("i8_epilogue_written", (double)written, written == rows * cols,
           "(rows*cols, no padding element)");
    bool epi_ok = true;
    bool pad_ok = true;
    for (uint64_t i = 0; i < rows; i++) {
        for (uint64_t j = 0; j < ldd; j++) {
            const uint64_t off = ig_lt::i8_epilogue_offset(i, j, ldd);
            if (j < cols) {
                const float want = (float)(int32_t)cbuf[(size_t)(i * cols + j)] *
                                   (ascale[0] * wscale[j]);
                epi_ok = epi_ok && d[(size_t)off] == want;
            } else {
                pad_ok = pad_ok && d[(size_t)off] == pad;
            }
        }
    }
    st_line("i8_epilogue_values", epi_ok);
    st_line("i8_epilogue_padding_untouched", pad_ok);
    // The s32 -> f32 conversion is a single rounding, so it cannot move the
    // result by more than 2^-24 relative -- five orders below the int8 step.
    st_line("i8_epilogue_conversion_bounded",
            std::fabs(ig_lt::i8_epilogue_elem(16777217, 1.0f, 1.0f) - 16777216.0f) <=
                1.0f);

    // ---- 7. activation quantization (per call, per tensor) ----
    // Unit-RMS tile (the batch lane's attention-norm output): the derived factor
    // must land the element rel-RMS near the int8 floor
    // (amax/127/sqrt(12)/rms), and the published factor must be the one the
    // reference derives. A second tile carries one 4x loud row -- the per-tensor
    // policy is dominated by it, which is the drift-gate risk this path carries
    // and the reason the number is reported instead of assumed.
    const int am = 8;
    const int ak = 4096;
    uint32_t seed = 0x1f2e3d4cu;
    auto next_u = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)((seed >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    auto unit_normal = [&next_u]() {
        // Box-Muller: unit-variance Gaussian, the shape of an RMS-normed row.
        const float u1 = next_u();
        const float u2 = next_u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    };
    auto act_tile_rel = [&](bool loud_row, float* enc_out, float* deq_out,
                            uint64_t* sat_out) {
        std::vector<float> tile((size_t)am * ak);
        for (int i = 0; i < am; i++) {
            const float g = (loud_row && i == 3) ? 4.0f : 1.0f;
            for (int t = 0; t < ak; t++) tile[(size_t)i * ak + t] = g * unit_normal();
        }
        float a_amax = 0.0f;
        float a_enc = 0.0f;
        float a_deq = 0.0f;
        ig_lt::i8_act_amax_ref(tile.data(), tile.size(), &a_amax, &a_enc, &a_deq);
        st_line("i8_act_encode_is_amax_rule",
                a_enc == ig_lt::i8_encode_from_amax(a_amax) && a_amax > 0.0f);
        std::vector<int8_t> tile_q(tile.size());
        const ig_lt::I8QuantStats st = ig_lt::i8_quant_tensor_ref(
            tile.data(), (uint64_t)am, (uint64_t)ak, a_enc, tile_q.data());
        st_line("i8_act_codes_match",
                tile_q[0] == ig_lt::i8_code(tile[0] * a_enc) &&
                    tile_q[tile.size() - 1] ==
                        ig_lt::i8_code(tile[tile.size() - 1] * a_enc));
        *enc_out = a_enc;
        *deq_out = a_deq;
        *sat_out = st.saturated;
        return std::sqrt(st.sum_err / st.sum_sq);
    };
    float act_enc = 0.0f;
    float act_deq = 0.0f;
    uint64_t act_sat = 0;
    const double a_rel = act_tile_rel(false, &act_enc, &act_deq, &act_sat);
    st_num("i8_act_rel_rms", a_rel, a_rel > 0.005 && a_rel < 0.015,
           "(unit-RMS tile, band [0.005, 0.015])");
    st_num("i8_act_saturated", (double)act_sat, act_sat == 0,
           "(must be 0: the factor comes from this tile's amax)");
    float loud_enc = 0.0f;
    float loud_deq = 0.0f;
    uint64_t loud_sat = 0;
    const double a_rel_loud = act_tile_rel(true, &loud_enc, &loud_deq, &loud_sat);
    st_num("i8_act_rel_rms_one_loud_row", a_rel_loud,
           a_rel_loud > a_rel && a_rel_loud < ig_lt::kI8FormatGateRelRms,
           "(one 4x row: the per-tensor factor follows it -- the drift risk)");
    st_num("i8_act_loud_saturated", (double)loud_sat, loud_sat == 0,
           "(the tile amax still maps under the ceiling)");
    (void)act_deq;
    (void)loud_enc;
    (void)loud_deq;

    // ---- 7b. the activation factor slot (the 2026-10-21 device failure) ----
    // The ABI's per-call quantizer publishes its factor in `scale_dev[0]` and the
    // epilogue multiplies by it, so the slot must hold the DEQUANT factor. The
    // lease published the ENCODER instead: every dequantized activation came out
    // enc^2 (~1e3) too large, while the wire check stayed bit-exact because it
    // multiplies by whatever the slot holds. A CPU-only gate cannot execute the
    // __global__ kernels, so this replays the ABI's OWN two-launch argument tuple
    // (ig_lt::I8ActArgs: pass 1 partial maxima -> pass 2 re-reduce + publish +
    // encode). It pins the slot's direction, the pass-2 grid/partial coverage and
    // the round trip through the published factor.
    const uint32_t rn = 8u * 1024u;  // rows*k of the small served-like tile
    std::vector<float> rsrc((size_t)rn);
    for (uint32_t i = 0; i < rn; i++) rsrc[i] = unit_normal();
    std::vector<float> rpart(ig_lt::kI8ActPartMax, 0.0f);
    std::vector<int8_t> rcode((size_t)rn, 0);
    float rslot = 0.0f;
    const ig_lt::I8ActArgs rargs = ig_lt::i8_act_args(
        rsrc.data(), (unsigned long long)rn, rpart.data(), rcode.data(), &rslot);
    st_line("i8_act_args_one_tuple",
            rargs.npart == ig_lt::i8_act_partial_count(rn) &&
                rargs.npart == (rn + ig_lt::kI8ActThreads - 1) / ig_lt::kI8ActThreads &&
                rargs.npart <= ig_lt::kI8ActPartMax && rargs.part == rpart.data() &&
                rargs.out == rcode.data() && rargs.scale == &rslot &&
                rargs.n == (unsigned long long)rn,
            "(both launches take the same grid/partials/slot)");
    ig_lt::i8_act_quant_replay(rargs);
    float r_amax = 0.0f;
    for (uint32_t i = 0; i < rn; i++) r_amax = std::fmax(r_amax, std::fabs(rsrc[i]));
    const ig_lt::I8ActFactors rf = ig_lt::i8_act_factors_from_amax(r_amax);
    const float r_enc = rf.enc;
    // Direction: the slot holds the dequantization factor, never the encoder. A
    // unit-RMS tile makes the two differ by enc^2 (~1.6e3), so they can never be
    // mistaken for one another.
    st_line("i8_act_slot_is_dequant",
            rslot == rf.slot && rslot == ig_lt::i8_dequant_from_amax(r_amax) &&
                rslot != ig_lt::i8_encode_from_amax(r_amax) && rf.slot != rf.enc &&
                std::fabs(rf.slot * rf.enc - 1.0f) < 1.0e-6f,
            "(the epilogue multiplies by this slot)");
    // Round trip through the published slot: codes times the slot must rebuild the
    // tile to the int8 floor. The same computation with the encoder in the slot is
    // the negative: it is the lease's failure, orders of magnitude worse.
    double rt_num = 0.0;
    double rt_enc_num = 0.0;
    double rt_den = 0.0;
    for (uint32_t i = 0; i < rn; i++) {
        const double want = (double)rsrc[i];
        const double got = (double)rcode[i] * (double)rslot;
        const double got_enc = (double)rcode[i] * (double)r_enc;
        rt_num += (got - want) * (got - want);
        rt_enc_num += (got_enc - want) * (got_enc - want);
        rt_den += want * want;
    }
    const double rt_rel = std::sqrt(rt_num / rt_den);
    const double rt_enc_rel = std::sqrt(rt_enc_num / rt_den);
    st_num("i8_act_slot_roundtrip_rel", rt_rel, rt_rel > 0.005 && rt_rel < 0.015,
           "(codes * published slot vs the f32 tile: the int8 floor)");
    st_num("i8_act_slot_encoder_red", rt_enc_rel, rt_enc_rel > 100.0 * rt_rel,
           "(negative: the encoder in the slot is the lease's enc^2 failure)");
    {
        // Pass 2 must re-reduce EVERY partial: a short `npart` drops the loudest
        // block and encodes the whole tile against a too-small amax. Put the amax
        // in the LAST block (n = npart*threads, so block npart-1 owns the last
        // element) and in the tail of a grid-strided second sweep.
        const unsigned int np = ig_lt::i8_act_partial_count(rn);
        std::vector<float> tail_src((size_t)rn, 1.0f);
        tail_src[(size_t)rn - 1] = 5.0f;
        // A huge stale value in every slot: if pass 1 skipped one, the re-reduction
        // picks it up and the published slot is wrong.
        std::vector<float> tail_part(ig_lt::kI8ActPartMax, 1.0e30f);
        std::vector<int8_t> tail_code((size_t)rn, 0);
        float tail_slot = 0.0f;
        const ig_lt::I8ActArgs ta =
            ig_lt::i8_act_args(tail_src.data(), (unsigned long long)rn,
                               tail_part.data(), tail_code.data(), &tail_slot);
        ig_lt::i8_act_quant_replay(ta);
        st_line("i8_act_pass2_sees_last_partial",
                ta.npart == np && tail_slot == ig_lt::i8_act_scale_from_amax(5.0f) &&
                    tail_code[0] ==
                        ig_lt::i8_code(1.0f * ig_lt::i8_encode_from_amax(5.0f)),
                "(the loud block is the last one; stale partials would show)");
        // Grid-stride tail: the grid is capped at kI8ActPartMax blocks, so a tile
        // larger than kI8ActPartMax*kI8ActThreads elements needs a second sweep.
        // n = cap*threads + 1 puts the amax in block 0's SECOND iteration (a
        // pass-1 loop without the grid-stride step would miss it and publish a
        // too-large factor).
        const uint32_t stride_n = ig_lt::kI8ActPartMax * ig_lt::kI8ActThreads + 1u;
        std::vector<float> gsrc((size_t)stride_n, 1.0f);
        gsrc[(size_t)stride_n - 1] = 7.0f;
        std::vector<float> gpart(ig_lt::kI8ActPartMax, 1.0e30f);
        std::vector<int8_t> gcode((size_t)stride_n, 0);
        float gslot = 0.0f;
        const ig_lt::I8ActArgs ga =
            ig_lt::i8_act_args(gsrc.data(), (unsigned long long)stride_n,
                               gpart.data(), gcode.data(), &gslot);
        ig_lt::i8_act_quant_replay(ga);
        st_line("i8_act_grid_stride_covers",
                ga.npart == ig_lt::kI8ActPartMax &&
                    gslot == ig_lt::i8_act_scale_from_amax(7.0f) &&
                    gcode[0] ==
                        ig_lt::i8_code(1.0f * ig_lt::i8_encode_from_amax(7.0f)),
                "(the amax is in block 0's second strided step)");
    }

    // ---- 8. end-to-end int8 wire + format error (host, small shape) ----
    // The device gate proves the wire on the real shapes; this pins it on the
    // host so a broken epilogue or reference cannot pass unnoticed. The exact
    // s32 dot + the epilogue must reproduce the dequantized-operand fp64
    // reference to float-rounding (the "wire" number), while the same pipeline
    // differs from the UN-quantized payload by the int8 format floor (the number
    // the drift gate has to accept).
    const int gm = 8;
    const int gn = 64;
    const int gk = 1024;
    std::vector<float> ga((size_t)gm * gk);
    std::vector<float> gw((size_t)gn * gk);
    for (size_t i = 0; i < ga.size(); i++) ga[i] = unit_normal();
    for (size_t i = 0; i < gw.size(); i++) gw[i] = 0.03f * unit_normal();
    float ga_amax = 0.0f;
    float ga_enc = 0.0f;
    float ga_deq = 0.0f;
    ig_lt::i8_act_amax_ref(ga.data(), ga.size(), &ga_amax, &ga_enc, &ga_deq);
    std::vector<int8_t> gaq(ga.size());
    ig_lt::i8_quant_tensor_ref(ga.data(), (uint64_t)gm, (uint64_t)gk, ga_enc, gaq.data());
    std::vector<float> gw_enc((size_t)gn);
    for (int j = 0; j < gn; j++) {
        float a = 0.0f;
        for (int t = 0; t < gk; t++)
            a = std::fmax(a, std::fabs(gw[(size_t)j * gk + t]));
        gw_enc[(size_t)j] = ig_lt::i8_encode_from_amax(a);
    }
    std::vector<int8_t> gwq((size_t)gn * gk);
    const ig_lt::I8QuantStats gst = ig_lt::i8_quant_rows_ref(
        gw.data(), (uint64_t)gn, (uint64_t)gk, gw_enc.data(), gwq.data());
    const double gw_rel = std::sqrt(gst.sum_err / gst.sum_sq);
    std::vector<float> gw_deq((size_t)gn);
    for (int j = 0; j < gn; j++) gw_deq[(size_t)j] = 1.0f / gw_enc[(size_t)j];
    std::vector<int64_t> gc((size_t)gm * gn);
    ig_lt::i8_gemm_ref(gaq.data(), gwq.data(), (uint32_t)gm, (uint32_t)gn, (uint32_t)gk,
                       (uint32_t)gk, gc.data());
    std::vector<float> gd((size_t)gm * gn, 0.0f);
    const float ga_scale[1] = {ga_deq};
    ig_lt::i8_epilogue_ref(gc.data(), gd.data(), (uint64_t)gm, (uint64_t)gn,
                           (uint64_t)gn, ga_scale, gw_deq.data());
    double num_wire = 0.0;
    double num_fmt = 0.0;
    double den = 0.0;
    for (int i = 0; i < gm; i++) {
        for (int j = 0; j < gn; j++) {
            double ref_wire = 0.0;
            double ref_full = 0.0;
            for (int t = 0; t < gk; t++) {
                const double av = (double)gaq[(size_t)i * gk + t] * ga_deq;
                const double wv = (double)gwq[(size_t)j * gk + t] * gw_deq[(size_t)j];
                ref_wire += av * wv;
                ref_full += (double)ga[(size_t)i * gk + t] * (double)gw[(size_t)j * gk + t];
            }
            const double got = (double)gd[(size_t)i * gn + j];
            num_wire += (got - ref_wire) * (got - ref_wire);
            num_fmt += (got - ref_full) * (got - ref_full);
            den += ref_full * ref_full;
        }
    }
    const double wire_rel = std::sqrt(num_wire / den);
    const double fmt_rel = std::sqrt(num_fmt / den);
    st_num("i8_wire_rel_rms", wire_rel, wire_rel < ig_lt::kI8WireGateRelRms,
           "(exact s32 dot + epilogue vs dequantized-operand fp64 reference)");
    st_num("i8_format_rel_rms", fmt_rel,
           fmt_rel > 0.005 && fmt_rel < ig_lt::kI8FormatGateRelRms,
           "(int8 pipeline vs the un-quantized f32 payload: the drift-gate risk)");
    st_num("i8_weight_rel_rms_gate", gw_rel,
           gw_rel < ig_lt::kI8WeightQuantCeilingRelRms, "(gaussian rows, per-row)");

    // ---- 9. staging contract (byte counts the gate allocates from) ----
    const ig_lt::I8StagingBytes sb =
        ig_lt::i8_staging_bytes(8, 512, 4096, 4096, 512);
    st_num("i8_stage_a_f32", (double)sb.a_f32, sb.a_f32 == 8ull * 4096 * 4, "(m*lda*4)");
    st_num("i8_stage_a_i8", (double)sb.a_i8, sb.a_i8 == 8ull * 4096, "(m*lda)");
    st_num("i8_stage_b_i8", (double)sb.b_i8, sb.b_i8 == 512ull * 4096, "(n*k)");
    st_num("i8_stage_c_i32", (double)sb.c_i32, sb.c_i32 == 8ull * 512 * 4, "(m*n*4)");
    st_num("i8_stage_d_f32", (double)sb.d_f32, sb.d_f32 == 8ull * 512 * 4, "(m*ldd*4)");
    st_line("i8_stage_scale", sb.a_scale == 4 && sb.w_scale == 512ull * 4);
    // The 2026-10-21 class bug (a buffer spelled with the wrong element size) as
    // an explicit negative: the f32 payload is 4 bytes, the code tile is 1.
    st_line("i8_stage_a_f32_not_code_sized", sb.a_f32 == 4ull * sb.a_i8 &&
                                                 sb.a_f32 != sb.a_i8);
    st_line("i8_stage_scratch_is_s32", sb.c_i32 == 4ull * 8ull * 512);
#endif
    // The report's per-projection numbers (host, same arithmetic as the device
    // gate). Runs without a device, which is what lets the sandbox quote them
    // before a lease.
    selftest_i8_shapes();
}

// Per-served-shape host measurement: the report's per-projection numbers, on the
// same arithmetic the device gate runs -- a real q8_0 container built from
// Gaussian values, the exact integer dot, the fused epilogue -- but with no
// device involved, so the sandbox can quote them before a lease. m = 4: the
// rel-RMS is an average over rows and does not depend on the row count, so four
// rows are representative.
void selftest_i8_shapes() {
    struct Shape {
        const char* name;
        uint32_t n;
        uint32_t k;
    };
    // Exactly the three the engine serves (same table as the device gate).
    const Shape shapes[] = {
        {"kv_a", 512, 4096},
        {"idx_kv", 256, 4096},
        {"idx_sc", 256, 4096},
    };
    const uint32_t m = 4;
    uint32_t seed = 0x51ed270bu;
    auto next_u = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)((seed >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    auto normal = [&next_u]() {
        const float u1 = next_u();
        const float u2 = next_u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    };
    for (const Shape& sh : shapes) {
        const uint64_t b_elems = (uint64_t)sh.n * sh.k;
        const uint64_t a_elems = (uint64_t)m * sh.k;
        // A real q8_0 container: 32-value blocks with one f16 scale per block and
        // per-output-channel gains, i.e. the structure the int8 conversion sees.
        std::vector<uint8_t> q8((size_t)sh.n * ig_lt::q8_row_bytes(sh.k));
        std::vector<float> wq8((size_t)b_elems);
        for (uint32_t r = 0; r < sh.n; r++) {
            const float gain = std::ldexp(1.0f, -(int)(r % 5));
            uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes(sh.k);
            for (uint32_t b = 0; b < sh.k / 32; b++) {
                float blk[ig_lt::kQ8Block];
                float amax_blk = 0.0f;
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    blk[i] = gain * normal();
                    amax_blk = std::fmax(amax_blk, std::fabs(blk[i]));
                }
                const float s = amax_blk > 0.0f ? amax_blk / ig_lt::kI8Max : 0.0f;
                const __half h = __float2half(s);
                uint16_t u;
                std::memcpy(&u, &h, sizeof(u));
                std::memcpy(row + b * ig_lt::kQ8BlockBytes, &u, 2);
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    ((int8_t*)(row + b * ig_lt::kQ8BlockBytes + 2))[i] = ig_lt::i8_code(
                        s > 0.0f ? blk[i] / s : 0.0f);
                    wq8[(size_t)r * sh.k + b * ig_lt::kQ8Block + i] =
                        ig_lt::q8_value(row, b, i);
                }
            }
        }
        // Both weight policies on that container.
        float tensor_amax = 0.0f;
        std::vector<float> enc_row((size_t)sh.n);
        std::vector<float> deq_row((size_t)sh.n);
        for (uint32_t r = 0; r < sh.n; r++) {
            float a = 0.0f;
            for (uint32_t t = 0; t < sh.k; t++)
                a = std::fmax(a, std::fabs(wq8[(size_t)r * sh.k + t]));
            enc_row[(size_t)r] = ig_lt::i8_encode_from_amax(a);
            deq_row[(size_t)r] = ig_lt::i8_dequant_from_amax(a);
            tensor_amax = std::fmax(tensor_amax, a);
        }
        std::vector<float> enc_t((size_t)sh.n, ig_lt::i8_encode_from_amax(tensor_amax));
        std::vector<int8_t> w_row((size_t)b_elems);
        std::vector<int8_t> w_tensor((size_t)b_elems);
        const ig_lt::I8QuantStats wr = ig_lt::i8_quant_rows_ref(
            wq8.data(), (uint64_t)sh.n, (uint64_t)sh.k, enc_row.data(), w_row.data());
        const ig_lt::I8QuantStats wt = ig_lt::i8_quant_rows_ref(
            wq8.data(), (uint64_t)sh.n, (uint64_t)sh.k, enc_t.data(), w_tensor.data());
        const double w_row_rel = std::sqrt(wr.sum_err / wr.sum_sq);
        const double w_tensor_rel = std::sqrt(wt.sum_err / wt.sum_sq);
        // Activation: unit-RMS rows (the attention-norm output) and the per-call
        // per-tensor factor the ABI derives on the device.
        std::vector<float> af((size_t)a_elems);
        for (uint32_t i = 0; i < m; i++)
            for (uint32_t t = 0; t < sh.k; t++) af[(size_t)i * sh.k + t] = normal();
        float a_amax = 0.0f;
        float a_enc = 0.0f;
        float a_deq = 0.0f;
        ig_lt::i8_act_amax_ref(af.data(), af.size(), &a_amax, &a_enc, &a_deq);
        std::vector<int8_t> ai((size_t)a_elems);
        const ig_lt::I8QuantStats ast = ig_lt::i8_quant_tensor_ref(
            af.data(), (uint64_t)m, (uint64_t)sh.k, a_enc, ai.data());
        const double act_rel = std::sqrt(ast.sum_err / ast.sum_sq);
        // The exact pipeline: integer dot + fused epilogue.
        std::vector<int64_t> acc((size_t)m * sh.n);
        ig_lt::i8_gemm_ref(ai.data(), w_row.data(), m, sh.n, sh.k, sh.k, acc.data());
        std::vector<float> d((size_t)m * sh.n, 0.0f);
        const float ascale[1] = {a_deq};
        ig_lt::i8_epilogue_ref(acc.data(), d.data(), (uint64_t)m, (uint64_t)sh.n,
                               (uint64_t)sh.n, ascale, deq_row.data());
        // Reference: the fp64 GEMM of the operands the shipped arm consumes.
        double num = 0.0;
        double den = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < sh.n; j++) {
                double ref = 0.0;
                for (uint32_t t = 0; t < sh.k; t++)
                    ref += (double)af[(size_t)i * sh.k + t] *
                           (double)wq8[(size_t)j * sh.k + t];
                const double got = (double)d[(size_t)i * sh.n + j];
                num += (got - ref) * (got - ref);
                den += ref * ref;
            }
        }
        const double total_rel = den > 0.0 ? std::sqrt(num / den) : -1.0;
        char nm[96];
        char detail[160];
        std::snprintf(nm, sizeof(nm), "i8_shape_%s_w_rel_row", sh.name);
        std::snprintf(detail, sizeof(detail), "(n=%u k=%u m=%u, per-output-channel factor)",
                      sh.n, sh.k, m);
        st_num(nm, w_row_rel,
               w_row_rel > 0.005 && w_row_rel < ig_lt::kI8WeightQuantCeilingRelRms, detail);
        std::snprintf(nm, sizeof(nm), "i8_shape_%s_w_rel_tensor", sh.name);
        std::snprintf(detail, sizeof(detail), "(same tensor, ONE factor)");
        st_num(nm, w_tensor_rel,
               w_tensor_rel >= w_row_rel &&
                   w_tensor_rel < ig_lt::kI8WeightTensorQuantCeilingRelRms,
               detail);
        std::snprintf(nm, sizeof(nm), "i8_shape_%s_w_worst_row", sh.name);
        std::snprintf(detail, sizeof(detail), "(worst output channel, per-row factor)");
        st_num(nm, wr.worst_row_rel,
               wr.worst_row_rel < ig_lt::kI8WeightQuantCeilingRelRms, detail);
        std::snprintf(nm, sizeof(nm), "i8_shape_%s_act_rel", sh.name);
        std::snprintf(detail, sizeof(detail), "(unit-RMS tile, per-call per-tensor factor)");
        st_num(nm, act_rel, act_rel > 0.005 && act_rel < 0.015, detail);
        std::snprintf(nm, sizeof(nm), "i8_shape_%s_total_rel", sh.name);
        std::snprintf(detail, sizeof(detail),
                      "(int8 pipeline vs the q8_0-container fp64 GEMM: the drift risk)");
        st_num(nm, total_rel,
               total_rel > 0.005 && total_rel < ig_lt::kI8FormatGateRelRms, detail);
    }
}

void selftest_q8_decode() {
#if !DS_LT_HAVE_FP8_HEADER
    st_line("q8_decode", false, "cuda_fp8.h unavailable");
    return;
#else
    st_line("q8_row_bytes", ig_lt::q8_row_bytes(4096) == 128ull * 34 &&
                                ig_lt::q8_row_bytes(32) == 34);
    uint8_t blk[34];
    const __half h = __float2half(0.5f);
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    std::memcpy(blk, &u, 2);
    for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)(i - 16);
    bool ok = true;
    for (int i = 0; i < 32; i ++) ok = ok && ig_lt::q8_value(blk, 0, (uint64_t)i) == 0.5f * (float)(i - 16);
    st_line("q8_decode_values", ok);
    st_line("q8_decode_negative", ig_lt::q8_value(blk, 0, 0) == -8.0f);
#endif
}

}  // namespace

extern "C" {

int ig_dense_lt_available(void) {
#if !DS_LT_HAVE_CUBLASLT
    return 0;
#else
    if (ig_dense_lt_arch() < 89) return 0;
    return 1;
#endif
}

int ig_dense_lt_arch(void) {
    static std::mutex mu;
    static int cached = -2;
    std::lock_guard<std::mutex> lock(mu);
    if (cached != -2) return cached;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        cached = 0;
        return cached;
    }
    cudaDeviceProp prop;
    std::memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        cudaGetLastError();
        cached = 0;
        return cached;
    }
    cached = prop.major * 10 + prop.minor;
    return cached;
}

const char* ig_dense_lt_last_error(void) { return g_err; }

int ig_dense_lt_quant_act(void* aq_out, const void* a_f32, uint32_t rows,
                          uint32_t k, float enc) {
    clear_err();
    if (!aq_out || !a_f32 || rows == 0 || k == 0)
        return fail(DS_LT_ERR_ARG, "quant_act null/zero (rows=%u k=%u)", rows, k);
    if ((k % 2u) != 0)
        return fail(DS_LT_ERR_SHAPE, "quant_act k=%u is not even", k);
    if (!(enc > 0.0f) || !std::isfinite(enc))
        return fail(DS_LT_ERR_ARG, "quant_act encode=%g", (double)enc);
    const unsigned long long n = (unsigned long long)rows * k;
    const unsigned threads = 256;
    const unsigned blocks = (unsigned)((n + threads - 1) / threads);
    lt_act_quant_kernel<<<blocks, threads>>>((unsigned char*)aq_out,
                                             (const float*)a_f32, n, enc);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "quant_act launch: %s", cuda_status_name(ce));
    return DS_LT_OK;
}

int ig_dense_lt_quant_w(void* wq_out, const void* w_q8_0, unsigned int k,
                        unsigned int n, void* scale_dev,
                        ig_dense_lt_wq_stats* stats) {
    clear_err();
    if (!wq_out || !w_q8_0 || !scale_dev || !stats)
        return fail(DS_LT_ERR_ARG, "quant_w null (k=%u n=%u)", k, n);
    if (k == 0 || n == 0)
        return fail(DS_LT_ERR_ARG, "quant_w zero extent (k=%u n=%u)", k, n);
    if ((k % ig_lt::kKAlign) != 0)
        return fail(DS_LT_ERR_SHAPE, "quant_w k=%u is not a multiple of 32", k);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "quant_w inside a capture (k=%u n=%u)", k, n);

    {
        std::lock_guard<std::mutex> lock(g_wq_mu);
        const int rc = wq_reserve_locked(n);
        if (rc != DS_LT_OK) return rc;
    }
    const unsigned int blocks_per_row = k / ig_lt::kQ8Block;
    const unsigned threads = 256;

    // Pass 1: per-output-row amax over the real tensor (device decode).
    if (cudaMemsetAsync(g_wq.d_bad, 0, sizeof(unsigned int), cudaStreamPerThread) !=
        cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "quant_w bad-counter clear");
    }
    lt_w_row_amax_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (const unsigned char*)w_q8_0, blocks_per_row, g_wq.d_amax, g_wq.d_bad);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "quant_w row amax launch (k=%u n=%u)", k, n);
    std::vector<float> amax((size_t)n);
    unsigned int bad = 0;
    if (cudaMemcpyAsync(amax.data(), g_wq.d_amax, (size_t)n * sizeof(float),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(&bad, g_wq.d_bad, sizeof(bad), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "quant_w row amax readback (k=%u n=%u)", k, n);
    }
    if (bad != 0)
        return fail(DS_LT_ERR_NONFINITE, "quant_w source has %u non-finite values", bad);

    // Per-row encode / dequant pairs on the host: the same pure functions the
    // CPU selftest replays, so the device and the host cannot drift apart.
    std::vector<float> enc((size_t)n);
    std::vector<float> deq((size_t)n);
    float smin = INFINITY;
    float smax = 0.0f;
    for (unsigned int r = 0; r < n; r++) {
        if (!std::isfinite(amax[r]))
            return fail(DS_LT_ERR_NONFINITE, "quant_w amax of row %u is not finite", r);
        enc[r] = ig_lt::weight_row_encode(amax[r]);
        deq[r] = ig_lt::weight_row_dequant(amax[r]);
        smin = std::fmin(smin, deq[r]);
        smax = std::fmax(smax, deq[r]);
    }
    if (cudaMemcpyAsync(g_wq.d_enc, enc.data(), (size_t)n * sizeof(float),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "quant_w row scale upload");
    }

    // Pass 2: encode with the row factor and accumulate the row statistics.
    lt_w_row_quant_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (unsigned char*)wq_out, (const unsigned char*)w_q8_0, blocks_per_row,
        g_wq.d_enc, g_wq.d_rows, g_wq.d_rows + n, g_wq.d_sat);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "quant_w row pack launch (k=%u n=%u)", k, n);

    std::vector<double> rows((size_t)2 * n);
    std::vector<unsigned long long> sat((size_t)n);
    if (cudaMemcpyAsync(rows.data(), g_wq.d_rows, (size_t)2 * n * sizeof(double),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(sat.data(), g_wq.d_sat, (size_t)n * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "quant_w row stats copy (k=%u n=%u)", k, n);
    }
    // The array the epilogue reads: written only now, after the codes exist.
    if (cudaMemcpyAsync(scale_dev, deq.data(), (size_t)n * sizeof(float),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "quant_w scale upload (k=%u n=%u)", k, n);
    }

    double sq = 0.0;
    double err = 0.0;
    double worst = 0.0;
    unsigned int worst_row = 0;
    unsigned long long sat_total = 0;
    for (unsigned int r = 0; r < n; r++) {
        sq += rows[(size_t)r];
        err += rows[(size_t)n + r];
        sat_total += sat[(size_t)r];
        if (rows[(size_t)r] > 0.0) {
            const double rel = std::sqrt(rows[(size_t)n + r] / rows[(size_t)r]);
            if (rel > worst) {
                worst = rel;
                worst_row = r;
            }
        }
    }
    stats->rel_rms = sq > 0.0 ? (float)std::sqrt(err / sq) : 0.0f;
    stats->rel_rms_worst_row = (float)worst;
    stats->scale_min = std::isfinite(smin) ? smin : 1.0f;
    stats->scale_max = smax;
    stats->saturated = sat_total;
    stats->rows = n;
    stats->k = k;
    stats->worst_row = worst_row;
    return DS_LT_OK;
}

// ABI pin: the Rust mirror (ig-kernels/src/lib.rs `WqStats`) is a repr(C)
// struct with this exact field order, so the C layout is part of the contract
// (a drift here would corrupt the load-time report instead of failing).
static_assert(sizeof(ig_dense_lt_wq_stats) == 40, "ig_dense_lt_wq_stats size");
static_assert(offsetof(ig_dense_lt_wq_stats, saturated) == 16,
              "ig_dense_lt_wq_stats.saturated offset");
static_assert(offsetof(ig_dense_lt_wq_stats, worst_row) == 32,
              "ig_dense_lt_wq_stats.worst_row offset");

int ig_dense_lt_post_scale(void* d_bf16, const void* w_scale, unsigned int rows,
                           unsigned int n, unsigned int ldd) {
    clear_err();
    if (!d_bf16 || !w_scale)
        return fail(DS_LT_ERR_ARG, "post_scale null (rows=%u n=%u)", rows, n);
    if (rows == 0 || n == 0) return fail(DS_LT_ERR_ARG, "post_scale zero extent");
    if (ldd < n)
        return fail(DS_LT_ERR_ARG, "post_scale ldd=%u below n=%u", ldd, n);
    const unsigned int threads = 256;
    const dim3 grid((n + threads - 1) / threads, rows);
    lt_post_scale_kernel<<<grid, threads, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16*)d_bf16, (const float*)w_scale, n, ldd);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "post_scale launch rows=%u n=%u ldd=%u: %s", rows, n,
                    ldd, cuda_status_name(ce));
    return DS_LT_OK;
}

int ig_dense_lt_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                     uint32_t ldd) {
    clear_err();
    return warm_impl(m, n, k, lda, ldd);
}

int ig_dense_lt_gemm(void* d_bf16, const void* a_fp8, const void* b_fp8,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                     uint32_t ldd, float alpha) {
    clear_err();
    if (!d_bf16 || !a_fp8 || !b_fp8)
        return fail(DS_LT_ERR_ARG, "gemm null buffer");
    const char* why = ig_lt::shape_refusal(m, n, k, lda, ldd);
    if (why)
        return fail(DS_LT_ERR_SHAPE, "gemm m=%u n=%u k=%u: %s", m, n, k, why);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    LtPlan* plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto it = g_plans.find(plan_key(m, n, k, lda, ldd));
        if (it != g_plans.end()) plan = it->second;
    }
    if (!plan)
        return fail(DS_LT_ERR_PLAN,
                    "gemm on an unwarmed shape m=%u n=%u k=%u lda=%u ldd=%u (warm "
                    "outside the capture)",
                    m, n, k, lda, ldd);
    if (plan->p.m != m || plan->p.n != n || plan->p.k != k || plan->p.a.ld != (int64_t)lda ||
        plan->p.d.ld != (int64_t)ldd)
        return fail(DS_LT_ERR_PLAN, "gemm plan key collision");
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return fail(DS_LT_ERR_CUDA, "cudaGetDevice before matmul");
        }
        if (dev != g_dev)
            return fail(DS_LT_ERR_LT,
                        "gemm on device %d but the cuBLASLt state belongs to device %d",
                        dev, g_dev);
    }
    const float beta = 0.0f;
    // Workspace argument parity with the bench's working numeric path: the
    // bench advertises its fixed 64 MiB buffer in full to cublasLtMatmul (the
    // heuristic's per-algo workspaceSize is only the minimum requirement), and
    // the ABI passes the same full buffer. `plan->ws` is kept for accounting
    // and for the gate's diagnostic line.
    const cublasStatus_t st = cublasLtMatmul(
        g_lt, plan->op, &alpha, a_fp8, plan->a, b_fp8, plan->b, &beta, d_bf16,
        plan->c, d_bf16, plan->d, &plan->algo, g_ws, kWsBytes, cudaStreamPerThread);
    if (st != CUBLAS_STATUS_SUCCESS)
        return fail_lt(DS_LT_ERR_LT, st, "cublasLtMatmul m=%u n=%u k=%u", m, n, k);
    return DS_LT_OK;
#endif
}

int ig_dense_lt_plan_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_plan_count;
}

uint64_t ig_dense_lt_cache_bytes(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_cache_bytes;
}

// ---------------------------------------------------------------------------
// W0: int8 ABI entries
// ---------------------------------------------------------------------------

int ig_dense_lt_i8_min_arch(void) { return ig_lt::kI8MinArch; }

int ig_dense_lt_i8_available(void) {
#if !DS_LT_HAVE_CUBLASLT
    return 0;
#else
    if (ig_dense_lt_arch() < ig_lt::kI8MinArch) return 0;
    return 1;
#endif
}

int ig_dense_lt_i8_quant_w(void* wi8_out, const void* w_q8_0, unsigned int k,
                           unsigned int n, void* scale_dev, unsigned int mode,
                           ig_dense_lt_i8_stats* stats) {
    clear_err();
    if (!wi8_out || !w_q8_0 || !scale_dev || !stats)
        return fail(DS_LT_ERR_ARG, "i8_quant_w null (k=%u n=%u)", k, n);
    if (k == 0 || n == 0)
        return fail(DS_LT_ERR_ARG, "i8_quant_w zero extent (k=%u n=%u)", k, n);
    if ((k % ig_lt::kKAlign) != 0)
        return fail(DS_LT_ERR_SHAPE, "i8_quant_w k=%u is not a multiple of 32", k);
    if (mode != (unsigned int)ig_lt::kI8WeightModePerTensor &&
        mode != (unsigned int)ig_lt::kI8WeightModePerRow)
        return fail(DS_LT_ERR_ARG, "i8_quant_w mode=%u (0 = per-tensor, 1 = per-row)",
                    mode);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "i8_quant_w inside a capture (k=%u n=%u)", k, n);
    {
        std::lock_guard<std::mutex> lock(g_wq_mu);
        const int rc = wq_reserve_locked(n);
        if (rc != DS_LT_OK) return rc;
    }
    const unsigned int blocks_per_row = k / ig_lt::kQ8Block;
    const unsigned threads = 256;

    // Pass 1: per-output-row amax over the real tensor (device decode). The
    // kernel is the fp8 path's -- the q8_0 decode and the row reduction are
    // identical work, so there is one implementation, not two.
    if (cudaMemsetAsync(g_wq.d_bad, 0, sizeof(unsigned int), cudaStreamPerThread) !=
        cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "i8_quant_w bad-counter clear");
    }
    lt_w_row_amax_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (const unsigned char*)w_q8_0, blocks_per_row, g_wq.d_amax, g_wq.d_bad);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "i8_quant_w row amax launch (k=%u n=%u)", k, n);
    std::vector<float> amax((size_t)n);
    unsigned int bad = 0;
    if (cudaMemcpyAsync(amax.data(), g_wq.d_amax, (size_t)n * sizeof(float),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(&bad, g_wq.d_bad, sizeof(bad), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "i8_quant_w row amax readback (k=%u n=%u)", k, n);
    }
    if (bad != 0)
        return fail(DS_LT_ERR_NONFINITE, "i8_quant_w source has %u non-finite values", bad);

    // The encode factors: one per row, or the tensor amax broadcast to every
    // row. Broadcasting keeps ONE epilogue addressing rule (w_scale is always an
    // n-element per-output-channel array), so per-tensor vs per-row is a pure
    // load-time policy choice and cannot change the GEMM or the kernel.
    std::vector<float> enc((size_t)n);
    std::vector<float> deq((size_t)n);
    float smin = INFINITY;
    float smax = 0.0f;
    double smean = 0.0;
    float tensor_amax = 0.0f;
    for (unsigned int r = 0; r < n; r++) {
        if (!std::isfinite(amax[r]))
            return fail(DS_LT_ERR_NONFINITE, "i8_quant_w amax of row %u is not finite", r);
        tensor_amax = std::fmax(tensor_amax, amax[r]);
    }
    for (unsigned int r = 0; r < n; r++) {
        const float a = mode == (unsigned int)ig_lt::kI8WeightModePerRow ? amax[r]
                                                                        : tensor_amax;
        enc[r] = ig_lt::i8_encode_from_amax(a);
        deq[r] = ig_lt::i8_dequant_from_amax(a);
        smin = std::fmin(smin, deq[r]);
        smax = std::fmax(smax, deq[r]);
        smean += (double)deq[r];
    }
    if (cudaMemcpyAsync(g_wq.d_enc, enc.data(), (size_t)n * sizeof(float),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "i8_quant_w row scale upload");
    }

    // Pass 2: encode the int8 codes and accumulate the row statistics.
    lt_i8_w_pack_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (signed char*)wi8_out, (const unsigned char*)w_q8_0, blocks_per_row,
        g_wq.d_enc, g_wq.d_rows, g_wq.d_rows + n, g_wq.d_sat);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "i8_quant_w pack launch (k=%u n=%u)", k, n);

    std::vector<double> rows((size_t)2 * n);
    std::vector<unsigned long long> sat((size_t)n);
    if (cudaMemcpyAsync(rows.data(), g_wq.d_rows, (size_t)2 * n * sizeof(double),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(sat.data(), g_wq.d_sat,
                        (size_t)n * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "i8_quant_w row stats copy (k=%u n=%u)", k, n);
    }
    if (cudaMemcpyAsync(scale_dev, deq.data(), (size_t)n * sizeof(float),
                        cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "i8_quant_w scale upload (k=%u n=%u)", k, n);
    }

    double sq = 0.0;
    double err = 0.0;
    double worst = 0.0;
    unsigned int worst_row = 0;
    unsigned long long sat_total = 0;
    for (unsigned int r = 0; r < n; r++) {
        sq += rows[(size_t)r];
        err += rows[(size_t)n + r];
        sat_total += sat[(size_t)r];
        if (rows[(size_t)r] > 0.0) {
            const double rel = std::sqrt(rows[(size_t)n + r] / rows[(size_t)r]);
            if (rel > worst) {
                worst = rel;
                worst_row = r;
            }
        }
    }
    stats->rel_rms = sq > 0.0 ? (float)std::sqrt(err / sq) : 0.0f;
    stats->rel_rms_worst_row = (float)worst;
    stats->w_dequant = n > 0 ? (float)(smean / (double)n) : 0.0f;
    stats->w_dequant_min = std::isfinite(smin) ? smin : 1.0f;
    stats->w_dequant_max = smax;
    stats->saturated = sat_total;
    stats->mode = mode;
    stats->rows = n;
    stats->k = k;
    stats->worst_row = worst_row;
    return DS_LT_OK;
}

// ABI pin: the Rust mirror (ig-kernels' `I8WqStats`) is a repr(C) struct with
// this exact field order, so the C layout is part of the contract.
static_assert(sizeof(ig_dense_lt_i8_stats) == 48, "ig_dense_lt_i8_stats size");
static_assert(offsetof(ig_dense_lt_i8_stats, saturated) == 24,
              "ig_dense_lt_i8_stats.saturated offset");
static_assert(offsetof(ig_dense_lt_i8_stats, mode) == 32,
              "ig_dense_lt_i8_stats.mode offset");
static_assert(offsetof(ig_dense_lt_i8_stats, worst_row) == 44,
              "ig_dense_lt_i8_stats.worst_row offset");

int ig_dense_lt_i8_quant_act(void* ai8_out, const void* a_f32, unsigned int rows,
                             unsigned int k, void* scale_dev) {
    clear_err();
    if (!ai8_out || !a_f32 || !scale_dev)
        return fail(DS_LT_ERR_ARG, "i8_quant_act null (rows=%u k=%u)", rows, k);
    if (rows == 0 || k == 0)
        return fail(DS_LT_ERR_ARG, "i8_quant_act zero extent (rows=%u k=%u)", rows, k);
    if (g_i8_part == nullptr)
        return fail(DS_LT_ERR_PLAN,
                    "i8_quant_act before any int8 warm (the amax partials are warm-owned; "
                    "warm outside the capture, rows=%u k=%u)",
                    rows, k);
    const unsigned long long n = (unsigned long long)rows * k;
    // One tuple feeds both launches, so the pass-2 grid, the partials buffer and
    // the published slot are the ones pass 1 wrote -- and selftest_i8 can replay
    // this exact tuple on the host (see ig_lt::i8_act_quant_replay).
    const ig_lt::I8ActArgs args = ig_lt::i8_act_args(
        (const float*)a_f32, n, g_i8_part, (signed char*)ai8_out, (float*)scale_dev);
    lt_i8_act_amax_kernel<<<args.npart, ig_lt::kI8ActThreads, 0, cudaStreamPerThread>>>(
        args.src, args.n, args.part);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "i8_quant_act amax launch rows=%u k=%u", rows, k);
    lt_i8_act_quant_kernel<<<args.npart, ig_lt::kI8ActThreads, 0, cudaStreamPerThread>>>(
        args.out, args.src, args.n, args.part, args.npart, args.scale);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "i8_quant_act pack launch rows=%u k=%u", rows, k);
    return DS_LT_OK;
}

int ig_dense_lt_i8_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                        uint32_t ldd) {
    clear_err();
    return warm_impl_i8(m, n, k, lda, ldd);
}

int ig_dense_lt_i8_gemm(void* d_f32, const void* a_i8, const void* b_i8, uint32_t m,
                        uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd,
                        const void* a_scale, const void* w_scale) {
    clear_err();
    if (!d_f32 || !a_i8 || !b_i8 || !a_scale || !w_scale)
        return fail(DS_LT_ERR_ARG, "i8_gemm null buffer");
    const char* why = ig_lt::i8_shape_refusal(m, n, k, lda, ldd);
    if (why) return fail(DS_LT_ERR_SHAPE, "i8_gemm m=%u n=%u k=%u: %s", m, n, k, why);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    LtI8Plan* plan = nullptr;
    void* scratch = nullptr;
    uint64_t scratch_bytes = 0;
    {
        // The mutex also guards the warm-time scratch pointer, so the GEMM reads
        // both facts under one lock and never allocates.
        std::lock_guard<std::mutex> lock(g_i8_mu);
        const auto it = g_i8_plans.find(plan_key(m, n, k, lda, ldd));
        if (it != g_i8_plans.end()) plan = it->second;
        scratch = g_i8_scratch;
        scratch_bytes = g_i8_scratch_bytes;
    }
    if (!plan)
        return fail(DS_LT_ERR_PLAN,
                    "i8_gemm on an unwarmed shape m=%u n=%u k=%u lda=%u ldd=%u (warm "
                    "outside the capture)",
                    m, n, k, lda, ldd);
    if (plan->m != m || plan->n != n || plan->k != k || plan->lda != lda ||
        plan->ldd != ldd)
        return fail(DS_LT_ERR_PLAN, "i8_gemm plan key collision");
    const uint64_t need = (uint64_t)m * (uint64_t)n * sizeof(int32_t);
    if (scratch == nullptr || scratch_bytes < need)
        return fail(DS_LT_ERR_PLAN,
                    "i8_gemm s32 scratch too small (need %llu, have %llu; m=%u n=%u)",
                    (unsigned long long)need, (unsigned long long)scratch_bytes, m, n);
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return fail(DS_LT_ERR_CUDA, "cudaGetDevice before int8 matmul");
        }
        if (dev != g_dev)
            return fail(DS_LT_ERR_LT,
                        "i8_gemm on device %d but the cuBLASLt state belongs to device %d",
                        dev, g_dev);
    }
    // Integer alpha/beta: the s32 accumulator is the plain code dot (no scaling
    // in the GEMM), which is what makes the wire check exact. The dequantization
    // product is applied by the epilogue below.
    int32_t alpha = 1;
    int32_t beta = 0;
    const cublasStatus_t st = cublasLtMatmul(
        g_lt, plan->op, &alpha, a_i8, plan->a, b_i8, plan->b, &beta, scratch, plan->c,
        scratch, plan->d, &plan->algo, g_ws, kWsBytes, cudaStreamPerThread);
    if (st != CUBLAS_STATUS_SUCCESS)
        return fail_lt(DS_LT_ERR_LT, st, "cublasLtMatmul int8 m=%u n=%u k=%u", m, n, k);
    const unsigned int threads = 256;
    const dim3 grid((n + threads - 1) / threads, m);
    lt_i8_epilogue_kernel<<<grid, threads, 0, cudaStreamPerThread>>>(
        (float*)d_f32, (const int*)scratch, (const float*)a_scale,
        (const float*)w_scale, n, ldd);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "i8_epilogue launch m=%u n=%u ldd=%u: %s", m, n, ldd,
                    cuda_status_name(ce));
    return DS_LT_OK;
#endif
}

int ig_dense_lt_i8_plan_count(void) {
    std::lock_guard<std::mutex> lock(g_i8_mu);
    return g_i8_plan_count;
}

uint64_t ig_dense_lt_i8_cache_bytes(void) {
    std::lock_guard<std::mutex> lock(g_i8_mu);
    return g_i8_cache_bytes;
}

// ===========================================================================
// S-Fr3: bf16 (bf16 x bf16 -> f32) entry for the four legacy projections
// ===========================================================================

int ig_dense_lt_bf16_min_arch(void) { return ig_lt::kBF16MinArch; }

float ig_dense_lt_bf16_weight_ceiling(void) {
    return (float)ig_lt::kBF16WeightQuantCeilingRelRms;
}

int ig_dense_lt_bf16_available(void) {
#if !DS_LT_HAVE_CUBLASLT
    return 0;
#else
    if (ig_dense_lt_arch() < ig_lt::kBF16MinArch) return 0;
    return 1;
#endif
}

// ABI pin: the Rust mirror (ig-kernels' `Bf16WqStats`) is a repr(C) struct with
// this exact field order, so the C layout is part of the contract.
static_assert(sizeof(ig_dense_lt_bf16_stats) == 40, "ig_dense_lt_bf16_stats size");
static_assert(offsetof(ig_dense_lt_bf16_stats, nonfinite) == 16,
              "ig_dense_lt_bf16_stats.nonfinite offset");
static_assert(offsetof(ig_dense_lt_bf16_stats, rows) == 24,
              "ig_dense_lt_bf16_stats.rows offset");
static_assert(offsetof(ig_dense_lt_bf16_stats, worst_row) == 32,
              "ig_dense_lt_bf16_stats.worst_row offset");

// Load-time scratch of the bf16 converters: one row triple per output channel,
// plus the shared non-finite counter. Grown on demand and only ever touched
// from quant_w / cast_w, which refuse to run inside a capture.
struct Bf16PackScratch {
    double* d_rows = nullptr;            // [2*cap] row sum_sq | row sum_err
    float* d_abs = nullptr;              // [cap] row max abs error
    unsigned int* d_bad = nullptr;       // [1] non-finite counter
    unsigned int cap = 0;
};
Bf16PackScratch g_bf16_pack;
std::mutex g_bf16_pack_mu;

void bf16_pack_free_locked() {
    if (g_bf16_pack.d_rows) cudaFree(g_bf16_pack.d_rows);
    if (g_bf16_pack.d_abs) cudaFree(g_bf16_pack.d_abs);
    if (g_bf16_pack.d_bad) cudaFree(g_bf16_pack.d_bad);
    g_bf16_pack = Bf16PackScratch{};
    cudaGetLastError();  // a failed free must not leak into the caller's check
}

int bf16_pack_reserve_locked(unsigned int rows) {
    if (g_bf16_pack.cap >= rows) return DS_LT_OK;
    unsigned int cap = g_bf16_pack.cap ? g_bf16_pack.cap : 1024;
    while (cap < rows) cap *= 2;
    bf16_pack_free_locked();
    if (cudaMalloc(&g_bf16_pack.d_rows, (size_t)2 * cap * sizeof(double)) !=
            cudaSuccess ||
        cudaMalloc(&g_bf16_pack.d_abs, (size_t)cap * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_bf16_pack.d_bad, sizeof(unsigned int)) != cudaSuccess) {
        bf16_pack_free_locked();
        return fail(DS_LT_ERR_CUDA, "bf16 pack scratch alloc rows=%u", cap);
    }
    g_bf16_pack.cap = cap;
    return DS_LT_OK;
}

// Shared tail of both weight converters: read the per-row statistics back,
// reduce them into the ABI's stats struct, and report the non-finite count.
int bf16_pack_finish(unsigned int k, unsigned int n, ig_dense_lt_bf16_stats* stats) {
    std::vector<double> rows((size_t)2 * n);
    std::vector<float> absr((size_t)n);
    unsigned int bad = 0;
    if (cudaMemcpyAsync(rows.data(), g_bf16_pack.d_rows, (size_t)2 * n * sizeof(double),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(absr.data(), g_bf16_pack.d_abs, (size_t)n * sizeof(float),
                        cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaMemcpyAsync(&bad, g_bf16_pack.d_bad, sizeof(bad), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "bf16 pack stats readback (k=%u n=%u)", k, n);
    }
    double sq = 0.0;
    double err = 0.0;
    double worst = 0.0;
    float amax = 0.0f;
    unsigned int worst_row = 0;
    for (unsigned int r = 0; r < n; r++) {
        sq += rows[(size_t)r];
        err += rows[(size_t)n + r];
        amax = std::fmax(amax, absr[(size_t)r]);
        if (rows[(size_t)r] > 0.0) {
            const double rel = std::sqrt(rows[(size_t)n + r] / rows[(size_t)r]);
            if (rel > worst) {
                worst = rel;
                worst_row = r;
            }
        }
    }
    stats->rel_rms = sq > 0.0 ? (float)std::sqrt(err / sq) : 0.0f;
    stats->rel_rms_worst_row = (float)worst;
    stats->max_abs_err = amax;
    stats->nonfinite = bad;
    stats->rows = n;
    stats->k = k;
    stats->worst_row = worst_row;
    if (bad != 0)
        return fail(DS_LT_ERR_NONFINITE, "bf16 conversion source has %u non-finite values",
                    bad);
    return DS_LT_OK;
}

int ig_dense_lt_bf16_quant_w(void* wbf16_out, const void* w_q8_0, unsigned int k,
                             unsigned int n, ig_dense_lt_bf16_stats* stats) {
    clear_err();
    if (!wbf16_out || !w_q8_0 || !stats)
        return fail(DS_LT_ERR_ARG, "bf16_quant_w null (k=%u n=%u)", k, n);
    if (k == 0 || n == 0)
        return fail(DS_LT_ERR_ARG, "bf16_quant_w zero extent (k=%u n=%u)", k, n);
    if ((k % ig_lt::kQ8Block) != 0)
        return fail(DS_LT_ERR_SHAPE, "bf16_quant_w k=%u is not a multiple of 32", k);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "bf16_quant_w inside a capture (k=%u n=%u)", k, n);
    {
        std::lock_guard<std::mutex> lock(g_bf16_pack_mu);
        const int rc = bf16_pack_reserve_locked(n);
        if (rc != DS_LT_OK) return rc;
    }
    if (cudaMemsetAsync(g_bf16_pack.d_bad, 0, sizeof(unsigned int), cudaStreamPerThread) !=
        cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "bf16_quant_w bad-counter clear");
    }
    const unsigned int blocks_per_row = k / ig_lt::kQ8Block;
    const unsigned threads = 256;
    lt_bf16_q8_pack_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16*)wbf16_out, (const unsigned char*)w_q8_0, blocks_per_row,
        g_bf16_pack.d_rows, g_bf16_pack.d_rows + n, g_bf16_pack.d_abs,
        g_bf16_pack.d_bad);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "bf16_quant_w pack launch (k=%u n=%u)", k, n);
    return bf16_pack_finish(k, n, stats);
}

int ig_dense_lt_bf16_cast_w(void* wbf16_out, const void* w_f32, unsigned int k,
                            unsigned int n, ig_dense_lt_bf16_stats* stats) {
    clear_err();
    if (!wbf16_out || !w_f32 || !stats)
        return fail(DS_LT_ERR_ARG, "bf16_cast_w null (k=%u n=%u)", k, n);
    if (k == 0 || n == 0)
        return fail(DS_LT_ERR_ARG, "bf16_cast_w zero extent (k=%u n=%u)", k, n);
    if (stream_capturing())
        return fail(DS_LT_ERR_CAPTURE, "bf16_cast_w inside a capture (k=%u n=%u)", k, n);
    {
        std::lock_guard<std::mutex> lock(g_bf16_pack_mu);
        const int rc = bf16_pack_reserve_locked(n);
        if (rc != DS_LT_OK) return rc;
    }
    if (cudaMemsetAsync(g_bf16_pack.d_bad, 0, sizeof(unsigned int), cudaStreamPerThread) !=
        cudaSuccess) {
        cudaGetLastError();
        return fail(DS_LT_ERR_CUDA, "bf16_cast_w bad-counter clear");
    }
    const unsigned threads = 256;
    lt_bf16_f32_pack_kernel<<<n, threads, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16*)wbf16_out, (const float*)w_f32, k, g_bf16_pack.d_rows,
        g_bf16_pack.d_rows + n, g_bf16_pack.d_abs, g_bf16_pack.d_bad);
    if (cudaGetLastError() != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "bf16_cast_w pack launch (k=%u n=%u)", k, n);
    return bf16_pack_finish(k, n, stats);
}

int ig_dense_lt_bf16_cast_act(void* a_bf16, const void* a_f32, unsigned int rows,
                              unsigned int k) {
    clear_err();
    if (!a_bf16 || !a_f32)
        return fail(DS_LT_ERR_ARG, "bf16_cast_act null (rows=%u k=%u)", rows, k);
    if (rows == 0 || k == 0)
        return fail(DS_LT_ERR_ARG, "bf16_cast_act zero extent (rows=%u k=%u)", rows, k);
    const unsigned long long n = (unsigned long long)rows * k;
    const unsigned threads = 256;
    const unsigned blocks = (unsigned)((n + threads - 1) / threads);
    lt_bf16_cast_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        (__nv_bfloat16*)a_bf16, (const float*)a_f32, n);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "bf16_cast_act launch rows=%u k=%u: %s", rows, k,
                    cuda_status_name(ce));
    return DS_LT_OK;
}

// Stage-2 W5-L2: merge split. One thread per output element; the kernel is
// elementwise and deterministic, so a replayed graph re-derives the same bytes.
__global__ void lt_bf16_split2_kernel(float* __restrict__ d0, float* __restrict__ d1,
                                      const float* __restrict__ src, uint32_t n0,
                                      uint32_t n1) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0)
        d0[i] = src[i];
    else if (i < n0 + n1)
        d1[i - n0] = src[i];
}

int ig_dense_lt_bf16_split2(void* d0, void* d1, const void* src, uint32_t n0,
                            uint32_t n1) {
    clear_err();
    if (!d0 || !d1 || !src)
        return fail(DS_LT_ERR_ARG, "bf16_split2 null buffer (n0=%u n1=%u)", n0, n1);
    if (n0 == 0 || n1 == 0)
        return fail(DS_LT_ERR_ARG, "bf16_split2 zero extent (n0=%u n1=%u)", n0, n1);
    const uint32_t n = n0 + n1;
    const unsigned threads = 256;
    const unsigned blocks = (n + threads - 1) / threads;
    lt_bf16_split2_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        (float*)d0, (float*)d1, (const float*)src, n0, n1);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        return fail(DS_LT_ERR_CUDA, "bf16_split2 launch n0=%u n1=%u: %s", n0, n1,
                    cuda_status_name(ce));
    return DS_LT_OK;
}

int ig_dense_lt_bf16_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                          uint32_t ldd) {
    clear_err();
    return warm_impl_bf16(m, n, k, lda, ldd);
}

static int launch_bf16_gemm(void* output, const void* a_bf16, const void* b_bf16,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                            uint32_t ldd, bool pro_head, cudaStream_t stream) {
    clear_err();
    if (!output || !a_bf16 || !b_bf16)
        return fail(DS_LT_ERR_ARG, "bf16_gemm null buffer");
    const char* why = bf16_shape_refusal(m, n, k, lda, ldd, pro_head);
    if (why) return fail(DS_LT_ERR_SHAPE, "bf16_gemm m=%u n=%u k=%u: %s", m, n, k, why);
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "built without cuBLASLt headers");
#else
    LtBf16Plan* plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_bf16_mu);
        const auto& plans = pro_head ? g_pro_head_plans : g_bf16_plans;
        const auto it = plans.find(plan_key(m, n, k, lda, ldd));
        if (it != plans.end()) plan = it->second;
    }
    if (!plan)
        return fail(DS_LT_ERR_PLAN,
                    "bf16_gemm on an unwarmed shape m=%u n=%u k=%u lda=%u ldd=%u (warm "
                    "outside the capture)",
                    m, n, k, lda, ldd);
    if (plan->m != m || plan->n != n || plan->k != k || plan->lda != lda ||
        plan->ldd != ldd)
        return fail(DS_LT_ERR_PLAN, "bf16_gemm plan key collision");
    {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return fail(DS_LT_ERR_CUDA, "cudaGetDevice before bf16 matmul");
        }
        if (dev != g_dev)
            return fail(DS_LT_ERR_LT,
                        "bf16_gemm on device %d but the cuBLASLt state belongs to device %d",
                        dev, g_dev);
    }
    // No scale anywhere: alpha = 1, beta = 0. The q8_0 block scales were folded
    // into the bf16 values at load, which is exactly why this entry needs no
    // epilogue and no scale argument.
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasLtMatmul(
        g_lt, plan->op, &alpha, a_bf16, plan->a, b_bf16, plan->b, &beta, output,
        plan->c, output, plan->d, &plan->algo, g_ws, kWsBytes, stream);
    if (st != CUBLAS_STATUS_SUCCESS)
        return fail_lt(DS_LT_ERR_LT, st, "cublasLtMatmul bf16 m=%u n=%u k=%u", m, n, k);
    return DS_LT_OK;
#endif
}

int ig_dense_lt_bf16_gemm(void* d_f32, const void* a_bf16, const void* b_bf16,
                          uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                          uint32_t ldd) {
    return launch_bf16_gemm(d_f32, a_bf16, b_bf16, m, n, k, lda, ldd, false, cudaStreamPerThread);
}

int ig_dense_lt_pro_head_warm(uint32_t m) {
    clear_err();
    return warm_impl_bf16(m, kProHeadN, kProHeadK, kProHeadK, kProHeadN, true);
}

extern "C" int ig_dense_lt_pro_head_gemm_on_stream(void* d_bf16, const void* a_bf16,
                                                  const void* b_bf16, uint32_t m,
                                                  cudaStream_t stream) {
    if (!stream)
        return fail(DS_LT_ERR_ARG, "Pro TP8 head requires a CUDA stream");
    return launch_bf16_gemm(d_bf16, a_bf16, b_bf16, m, kProHeadN, kProHeadK,
                            kProHeadK, kProHeadN, true, stream);
}

int ig_dense_lt_pro_head_gemm(void* d_bf16, const void* a_bf16,
                              const void* b_bf16, uint32_t m) {
    return ig_dense_lt_pro_head_gemm_on_stream(d_bf16, a_bf16, b_bf16, m, cudaStreamPerThread);
}

extern "C" int ig_dense_lt_pro_decode_gate_on_stream(void* out, const void* input,
                                       const void* weight, uint32_t rows, cudaStream_t stream) {
    if (!out || !input || !weight || !stream || !pro_router_rows(rows))
        return fail(DS_LT_ERR_ARG, "Pro decode router invalid rows, operand or stream");
    return launch_bf16_gemm(out, input, weight, rows, kProRouterN, kProRouterK,
                            kProRouterK, kProRouterN, false, stream);
}

extern "C" int ig_dense_lt_pro_b32_hash_gate_on_stream(void* out, const void* input,
                                           const void* weight, cudaStream_t stream) {
    return ig_dense_lt_pro_decode_gate_on_stream(out, input, weight, 32, stream);
}

int ig_dense_lt_bf16_plan_count(void) {
    std::lock_guard<std::mutex> lock(g_bf16_mu);
    return g_bf16_plan_count;
}

uint64_t ig_dense_lt_bf16_cache_bytes(void) {
    std::lock_guard<std::mutex> lock(g_bf16_mu);
    return g_bf16_cache_bytes;
}

int ig_dense_lt_selftest(int verbose) {
    (void)verbose;
    g_selftest_failures = 0;
    std::fprintf(stderr, "IG_LT_SELFTEST begin (cpu-only, no device calls)\n");
    selftest_layouts();
    selftest_gate_buffers();
    selftest_gate_diagnostics();
    selftest_q8_decode();
    selftest_quant();
    selftest_post_scale();
    selftest_bf16();
    selftest_i8();
    std::fprintf(stderr, "IG_LT_SELFTEST_%s failures=%d\n",
                 g_selftest_failures == 0 ? "OK" : "FAIL", g_selftest_failures);
    return g_selftest_failures;
}

// ---------------------------------------------------------------------------
// Device numeric gate: the bench's rel-RMS check per real projection shape
// ---------------------------------------------------------------------------

float g_gate_worst_rel = 0.0f;

int ig_dense_lt_device_gate(int verbose) {
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "device gate without cuBLASLt");
#else
    struct Shape {
        const char* name;
        uint32_t n;      // output channels per bank
        uint32_t k;
        uint32_t lda;
        uint32_t ldd;
        uint32_t banks;  // 1 = one GEMM; 8 = the banked o_a ladder
    };
    // The real t=8 projections. Tight lda=k / ldd=n everywhere except the
    // banked o_a view, whose A row is the heads row (n_out_group*group_dim) and
    // whose D row is the low row (n_out_group*rank). o_a runs the engine's exact
    // ladder: eight GEMMs, then ONE post-scale over n = ldd = 8*rank against the
    // stacked eight-bank scale array.
    const Shape shapes[] = {
        {"q_a", 1024, 4096, 4096, 1024, 1},
        {"kv_a", 512, 4096, 4096, 512, 1},
        {"q_b", 32768, 1024, 1024, 32768, 1},
        {"o_a_bank", 1024, 4096, 8 * 4096, 8 * 1024, 8},
        {"o_b", 4096, 8192, 8192, 4096, 1},
        {"gate", 2048, 4096, 4096, 2048, 1},
        {"up", 2048, 4096, 4096, 2048, 1},
        {"down", 4096, 2048, 2048, 4096, 1},
        {"kv_score_r128", 1024, 4096, 4096, 1024, 1},
        {"kv_score_r4", 2048, 4096, 4096, 2048, 1},
        {"idx_kv", 256, 4096, 4096, 256, 1},
        {"idx_sc", 256, 4096, 4096, 256, 1},
        {"idx_q_b", 8192, 1024, 1024, 8192, 1},
    };
    const uint32_t m = ig_lt::kM;
    const float act_enc = ig_lt::kActEncode;
    const float act_deq = ig_lt::kActDequant;
    int failures = 0;
    float worst_rel = 0.0f;
    float worst_w_rel = 0.0f;
    uint32_t seed = 0x5eed1234u;
    auto next_f = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)(seed >> 8) / 8388608.0f - 1.0f;
    };
    // Per-output-channel amax heterogeneity of the synthetic weights: channel c
    // is scaled by 2^-(c%7), so the payload spans the range spread a real
    // projection shows. A single per-tensor scale would spend its whole range
    // on the loudest channel; every channel now quantizes against its own amax.
    auto row_scale = [](uint32_t c) { return std::ldexp(1.0f, -(int)(c % 7)); };
    bool first_failure = true;
    // The successful ABI entries below call clear_err(), so the first failure's
    // text is kept here and re-published after the loop for DENSE_LT_GATE_FAIL.
    char first_err[1024] = {0};
    for (const Shape& sh : shapes) {
        // A stale non-sticky error from the previous shape must not be blamed
        // on this one; a sticky context error still surfaces in the calls below.
        (void)cudaGetLastError();
        clear_err();  // also drops the previous shape's cuBLASLt status symbol

        const uint32_t cols = sh.n * sh.banks;  // columns the epilogue scales
        const uint64_t a_elems = (uint64_t)m * sh.lda;
        const uint64_t b_elems = (uint64_t)cols * sh.k;
        const uint64_t d_elems = (uint64_t)m * sh.ldd;
        // The descriptor set is pure host derivation, so it can be printed even
        // when warm() (and therefore the cached plan) never succeeds.
        const ig_lt::Plan pp = ig_lt::plan_for(m, sh.n, sh.k, sh.lda, sh.ldd);
        const ig_lt::GateStagingBytes bytes =
            ig_lt::gate_staging_bytes(m, sh.n, sh.k, sh.lda, sh.ldd, sh.banks);
        char plan_buf[320];
        plan_text(pp, plan_buf, sizeof(plan_buf));

        std::vector<float> af((size_t)a_elems);
        std::vector<float> bf((size_t)b_elems);
        for (auto& v : af) v = next_f();
        for (uint32_t c = 0; c < cols; c++) {
            const float rs = row_scale(c);
            for (uint32_t t = 0; t < sh.k; t++)
                bf[(size_t)c * sh.k + t] = rs * 0.5f * next_f();
        }
        // Per-output-channel scales, codes and the dequantized reference the
        // fp8 pipeline must reproduce in exact arithmetic.
        std::vector<float> enc((size_t)cols);
        std::vector<float> deq((size_t)cols);
        for (uint32_t c = 0; c < cols; c++) {
            float amax = 0.0f;
            for (uint32_t t = 0; t < sh.k; t++)
                amax = std::fmax(amax, std::fabs(bf[(size_t)c * sh.k + t]));
            enc[(size_t)c] = ig_lt::weight_row_encode(amax);
            deq[(size_t)c] = ig_lt::weight_row_dequant(amax);
        }
        std::vector<uint8_t> bq((size_t)b_elems);
        const ig_lt::RowQuantStats wst =
            ig_lt::quant_rows_ref(bf.data(), (uint64_t)cols, (uint64_t)sh.k,
                                  enc.data(), bq.data());
        const double w_rel = std::sqrt(wst.sum_err / wst.sum_sq);
        std::vector<float> ad((size_t)a_elems);
        std::vector<float> bd((size_t)b_elems);
        for (uint64_t i = 0; i < a_elems; i++)
            ad[(size_t)i] =
                ig_lt::e4m3_value(ig_lt::e4m3_byte(af[(size_t)i] * act_enc)) / act_enc;
        for (uint32_t c = 0; c < cols; c++)
            for (uint32_t t = 0; t < sh.k; t++)
                bd[(size_t)c * sh.k + t] =
                    ig_lt::e4m3_value(bq[(size_t)c * sh.k + t]) / enc[(size_t)c];

        // alpha carries the ACTIVATION dequantization only: the per-output-
        // channel weight factor is the device array the epilogue applies, so a
        // bug there shows up as a bitwise epilogue mismatch instead of hiding in
        // a scalar.
        const float alpha = act_deq;
        const float beta = 0.0f;

        void* a_dev = nullptr;
        void* b_dev = nullptr;
        void* d_dev = nullptr;
        void* aq_dev = nullptr;
        void* s_dev = nullptr;

        const char* stage = "staging-contract";
        cudaError_t cerr = cudaSuccess;
        const char* call = "-";
        int rc = DS_LT_OK;
        char abi_err[512] = {0};
        // Record the first failing CUDART call of this shape: stage (which
        // buffer/copy), the exact call spelling and the error enum, so the FAIL
        // line is self-explanatory without a debugger.
        auto ck = [&](cudaError_t e, const char* st, const char* what) -> bool {
            if (e == cudaSuccess) return true;
            stage = st;
            cerr = e;
            call = what;
            return false;
        };

        bool ok = true;
        // One staging contract for the five buffers. The 2026-10-21 failure was
        // a_dev sized a_elems*2 while the copy moved a_elems*4; refuse a future
        // mismatch here, before any device work, instead of turning it into an
        // opaque rc=7 at the copy.
        if (bytes.a_f32 != (uint64_t)af.size() * sizeof(float) ||
            bytes.b_fp8 != (uint64_t)bq.size() ||
            bytes.d_bf16 != d_elems * sizeof(__nv_bfloat16) ||
            bytes.aq_fp8 != a_elems ||
            bytes.scale_f32 != (uint64_t)deq.size() * sizeof(float)) {
            ok = false;
            rc = DS_LT_ERR_ARG;
            std::snprintf(abi_err, sizeof(abi_err),
                          "staging contract a_f32=%llu b_fp8=%llu d_bf16=%llu "
                          "aq_fp8=%llu scale_f32=%llu (payload a=%llu b=%llu d=%llu "
                          "aq=%llu scale=%llu)",
                          (unsigned long long)bytes.a_f32,
                          (unsigned long long)bytes.b_fp8,
                          (unsigned long long)bytes.d_bf16,
                          (unsigned long long)bytes.aq_fp8,
                          (unsigned long long)bytes.scale_f32,
                          (unsigned long long)((uint64_t)af.size() * sizeof(float)),
                          (unsigned long long)bq.size(),
                          (unsigned long long)(d_elems * sizeof(__nv_bfloat16)),
                          (unsigned long long)a_elems,
                          (unsigned long long)((uint64_t)deq.size() * sizeof(float)));
        }
        if (ok) ok = ck(cudaMalloc(&a_dev, (size_t)bytes.a_f32), "alloc-a-f32",
                        "cudaMalloc(a_dev, m*lda*sizeof(float))");
        if (ok) ok = ck(cudaMalloc(&b_dev, (size_t)bytes.b_fp8), "alloc-b-fp8",
                        "cudaMalloc(b_dev, banks*n*k)");
        if (ok) ok = ck(cudaMalloc(&d_dev, (size_t)bytes.d_bf16), "alloc-d-bf16",
                        "cudaMalloc(d_dev, m*ldd*sizeof(bf16))");
        if (ok) ok = ck(cudaMalloc(&aq_dev, (size_t)bytes.aq_fp8), "alloc-aq-fp8",
                        "cudaMalloc(aq_dev, m*lda)");
        if (ok) ok = ck(cudaMalloc(&s_dev, (size_t)bytes.scale_f32), "alloc-scale-f32",
                        "cudaMalloc(s_dev, banks*n*sizeof(float))");
        if (ok)
            ok = ck(cudaMemcpyAsync(a_dev, af.data(), (size_t)bytes.a_f32,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-a-f32",
                    "cudaMemcpyAsync(a_dev, af, m*lda*sizeof(float), H2D)");
        if (ok)
            ok = ck(cudaMemcpyAsync(b_dev, bq.data(), (size_t)bytes.b_fp8,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-b-fp8", "cudaMemcpyAsync(b_dev, bq, banks*n*k, H2D)");
        if (ok)
            ok = ck(cudaMemcpyAsync(s_dev, deq.data(), (size_t)bytes.scale_f32,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-scale-f32", "cudaMemcpyAsync(s_dev, deq, banks*n*4, H2D)");
        if (!ok && rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;

        if (ok && rc == DS_LT_OK) {
            stage = "quant-act";
            rc = ig_dense_lt_quant_act(aq_dev, a_dev, m, sh.lda, act_enc);
            if (rc != DS_LT_OK)
                std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "warm";
            rc = ig_dense_lt_warm(m, sh.n, sh.k, sh.lda, sh.ldd);
            if (rc != DS_LT_OK)
                std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "matmul";
            for (uint32_t b = 0; b < sh.banks && rc == DS_LT_OK; b++) {
                // Bank b at element offset b*k in the activation row and b*n in
                // the output row -- exactly the offsets the engine passes.
                void* d_b = (void*)((uint8_t*)d_dev +
                                    (size_t)b * sh.n * sizeof(__nv_bfloat16));
                const void* a_b = (const void*)((const uint8_t*)aq_dev + (size_t)b * sh.k);
                const void* b_b =
                    (const void*)((const uint8_t*)b_dev + (size_t)b * sh.n * sh.k);
                rc = ig_dense_lt_gemm(d_b, a_b, b_b, m, sh.n, sh.k, sh.lda, sh.ldd,
                                      alpha);
            }
            if (rc != DS_LT_OK)
                std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "sync-after-matmul";
            if (!ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-matmul",
                    "cudaStreamSynchronize(per-thread stream)"))
                rc = DS_LT_ERR_CUDA;
        }

        double num = 0.0;
        double den = 0.0;
        double num_orig = 0.0;
        double den_orig = 0.0;
        uint64_t epi_bad = 0;
        uint64_t pad_bad = 0;
        if (rc == DS_LT_OK) {
            // bf16 output on both sides of the epilogue, so the gate can prove
            // the kernel applied exactly f32(bf16_out)*scale[column].
            std::vector<uint16_t> pre((size_t)d_elems);
            std::vector<uint16_t> post((size_t)d_elems);
            if (!ck(cudaMemcpyAsync(pre.data(), d_dev, (size_t)bytes.d_bf16,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-d-pre", "cudaMemcpyAsync(pre, d_dev, m*ldd*2, D2H)")) {
                rc = DS_LT_ERR_CUDA;
            }
            if (rc == DS_LT_OK) {
                stage = "post-scale";
                rc = ig_dense_lt_post_scale(d_dev, s_dev, m, cols, sh.ldd);
                if (rc != DS_LT_OK)
                    std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
            }
            if (rc == DS_LT_OK)
                ok = ck(cudaMemcpyAsync(post.data(), d_dev, (size_t)bytes.d_bf16,
                                        cudaMemcpyDeviceToHost, cudaStreamPerThread),
                        "copy-d-post", "cudaMemcpyAsync(post, d_dev, m*ldd*2, D2H)");
            if (ok && rc == DS_LT_OK)
                ok = ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-d2h",
                        "cudaStreamSynchronize(per-thread stream)");
            if (!ok && rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;
            if (rc == DS_LT_OK) {
                for (uint32_t i = 0; i < m; i++) {
                    for (uint32_t col = 0; col < cols; col++) {
                        const uint32_t bank = col / sh.n;
                        const size_t off =
                            (size_t)ig_lt::post_scale_offset(i, col, sh.ldd);
                        const uint16_t want = ig_lt::bf16_bits(ig_lt::post_scale_elem(
                            ig_lt::bf16_value(pre[(size_t)off]), deq[(size_t)col]));
                        if (post[(size_t)off] != want) epi_bad++;
                        double acc = 0.0;
                        double acc_orig = 0.0;
                        const uint32_t a_col = bank * sh.k;
                        for (uint32_t t = 0; t < sh.k; t++) {
                            acc += (double)ad[(size_t)i * sh.lda + a_col + t] *
                                   (double)bd[(size_t)col * sh.k + t];
                            acc_orig += (double)af[(size_t)i * sh.lda + a_col + t] *
                                        (double)bf[(size_t)col * sh.k + t];
                        }
                        const double got = (double)ig_lt::bf16_value(post[(size_t)off]);
                        num += (got - acc) * (got - acc);
                        den += acc * acc;
                        num_orig += (got - acc_orig) * (got - acc_orig);
                        den_orig += acc_orig * acc_orig;
                    }
                    // Columns [cols, ldd) are padding: the epilogue must leave
                    // them alone (the 2026-10-20 out-of-bounds epilogue store
                    // and its negative test are the reason this is checked).
                    for (uint32_t col = cols; col < sh.ldd; col++) {
                        const size_t off =
                            (size_t)ig_lt::post_scale_offset(i, col, sh.ldd);
                        if (post[(size_t)off] != pre[(size_t)off]) pad_bad++;
                    }
                }
            }
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : -1.0;
        const double rel_orig = den_orig > 0.0 ? std::sqrt(num_orig / den_orig) : -1.0;

        // Warmed-plan facts: -1/0 when the failure happened before the plan was
        // cached (warm/algo/workspace), the real algo id and the heuristic
        // workspace requirement otherwise. The matmul is given the full fixed
        // buffer (the bench's argument), reported as ws_arg.
        const GatePlanDiag pd = gate_plan_diag(m, sh.n, sh.k, sh.lda, sh.ldd);
        char algo_buf[80];
        if (pd.warmed)
            std::snprintf(algo_buf, sizeof(algo_buf), "id=%d ws_heur=%zu", pd.algo_id,
                          pd.ws);
        else
            std::snprintf(algo_buf, sizeof(algo_buf), "unwarmed");
        char cuda_buf[80];
        if (cerr == cudaSuccess)
            std::snprintf(cuda_buf, sizeof(cuda_buf), "-");
        else
            std::snprintf(cuda_buf, sizeof(cuda_buf), "%s(%d)",
                          cuda_status_symbol(cerr), (int)cerr);
        char lt_buf[48];
        if (g_lt_symbol != nullptr)
            std::snprintf(lt_buf, sizeof(lt_buf), "%s", g_lt_symbol);
        else
            std::snprintf(lt_buf, sizeof(lt_buf), "-");

        const bool pass = rel > 0.0 && rel < ig_lt::kNumericGateRelRms && epi_bad == 0 &&
                          pad_bad == 0;
        if (pass) {
            if (verbose)
                std::fprintf(stderr,
                             "IG_LT_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u "
                             "banks=%u rel_rms=%.6g PASS w_rel_rms=%.6g "
                             "total_rel_rms=%.6g epi=match algo=%s ws_arg=%zu "
                             "alpha=%.6e\n",
                             sh.name, m, sh.n, sh.k, sh.lda, sh.ldd, sh.banks, rel,
                             w_rel, rel_orig, algo_buf, kWsBytes, (double)alpha);
        } else {
            std::fprintf(stderr,
                         "IG_LT_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u banks=%u "
                         "rel_rms=%.6g FAIL rc=%d stage=%s call=\"%s\" cuda=%s "
                         "lt_status=%s epi_mismatch=%llu pad_mismatch=%llu "
                         "w_rel_rms=%.6g total_rel_rms=%.6g abi_err=\"%s\" plan={%s} "
                         "alpha=%.6e beta=%.1f algo=%s ws_arg=%zu\n",
                         sh.name, m, sh.n, sh.k, sh.lda, sh.ldd, sh.banks, rel, rc,
                         stage, call, cuda_buf, lt_buf, (unsigned long long)epi_bad,
                         (unsigned long long)pad_bad, w_rel, rel_orig,
                         abi_err[0] ? abi_err : "-", plan_buf, (double)alpha,
                         (double)beta, algo_buf, kWsBytes);
            if (first_failure) {
                // Leave last_error() carrying the first failing shape so the
                // engine's DENSE_LT_GATE_FAIL line is actionable on its own.
                std::snprintf(first_err, sizeof(first_err),
                              "gate shape=%s m=%u n=%u k=%u lda=%u ldd=%u stage=%s "
                              "call=\"%s\" cuda=%s lt_status=%s epi_mismatch=%llu "
                              "pad_mismatch=%llu abi_err=%s",
                              sh.name, m, sh.n, sh.k, sh.lda, sh.ldd, stage, call,
                              cuda_buf, lt_buf, (unsigned long long)epi_bad,
                              (unsigned long long)pad_bad,
                              abi_err[0] ? abi_err : "-");
                set_err("%s", first_err);
                first_failure = false;
            }
            failures++;
        }
        if (rel > (double)worst_rel) worst_rel = (float)rel;
        if (w_rel > (double)worst_w_rel) worst_w_rel = (float)w_rel;
        if (a_dev) cudaFree(a_dev);
        if (b_dev) cudaFree(b_dev);
        if (d_dev) cudaFree(d_dev);
        if (aq_dev) cudaFree(aq_dev);
        if (s_dev) cudaFree(s_dev);
    }
    g_gate_worst_rel = worst_rel;
    std::fprintf(stderr,
                 "IG_LT_GATE_SUMMARY shapes=%zu worst_rel_rms=%.6g "
                 "worst_w_rel_rms=%.6g failures=%d\n",
                 sizeof(shapes) / sizeof(shapes[0]), worst_rel, worst_w_rel,
                 failures);
    if (first_err[0]) set_err("%s", first_err);
    if (failures) return DS_LT_ERR_NUMERIC;
    return DS_LT_OK;
#endif
}

float ig_dense_lt_device_gate_rel_rms(void) { return g_gate_worst_rel; }

// ---------------------------------------------------------------------------
// W0: int8 device numeric gate -- the three served shapes, end to end
// ---------------------------------------------------------------------------
//
// What is proven, per shape:
//   * the WIRE: the device output equals, BIT FOR BIT, fp32(int64 dot) *
//     (a_scale * w_scale[j]) computed on the host from the exact code bytes and
//     factors the device consumed. The s32 accumulator is an exact integer dot,
//     so any deviation here is a wiring bug (descriptor, dtype, alpha, epilogue
//     addressing, scale slot), not a format floor.
//   * the FORMAT: the same pipeline against an fp64 reference GEMM of the
//     operands the shipped arm consumes (the q8_0-decoded weights and the f32
//     activation). This is the error the drift gate has to accept, and the
//     number the lease report quotes.
//   * the weight conversion rel-RMS of BOTH policies on the same real container
//     (per-row shipped, per-tensor as the bench's timed arm), so the choice is
//     backed by numbers instead of preference.

float g_i8_gate_worst_rel = 0.0f;

int ig_dense_lt_i8_device_gate(int verbose) {
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "int8 device gate without cuBLASLt");
#else
    struct Shape {
        const char* name;
        uint32_t n;
        uint32_t k;
        uint32_t lda;
        uint32_t ldd;
    };
    // Exactly the shapes the engine serves (the bench's three winners). IDX_PROJ
    // [64,4096] is deliberately absent: it gains nothing from int8, so the engine
    // keeps the tiled kernel for it.
    const Shape shapes[] = {
        {"kv_a", 512, 4096, 4096, 512},
        {"idx_kv", 256, 4096, 4096, 256},
        {"idx_sc", 256, 4096, 4096, 256},
    };
    const uint32_t m = ig_lt::kM;
    int failures = 0;
    // Counted separately: the wire check is blind to the activation slot's
    // direction, so the summary has to carry the verdict that is not blind to it.
    int a_scale_failures = 0;
    float worst_fmt = 0.0f;
    float worst_w_row = 0.0f;
    float worst_w_tensor = 0.0f;
    uint32_t seed = 0x8badf00du;
    auto next_u = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)((seed >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    auto normal = [&next_u]() {
        const float u1 = next_u();
        const float u2 = next_u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    };
    bool first_failure = true;
    char first_err[1024] = {0};
    for (const Shape& sh : shapes) {
        // A stale non-sticky error from the previous shape must not be blamed on
        // this one; a sticky context error still surfaces in the calls below.
        (void)cudaGetLastError();
        clear_err();
        const uint64_t a_elems = (uint64_t)m * sh.lda;
        const uint64_t b_elems = (uint64_t)sh.n * sh.k;
        const uint64_t d_elems = (uint64_t)m * sh.ldd;
        const ig_lt::I8StagingBytes bytes =
            ig_lt::i8_staging_bytes(m, sh.n, sh.k, sh.lda, sh.ldd);
        const ig_lt::Plan pp = ig_lt::i8_plan_for(m, sh.n, sh.k, sh.lda);
        char plan_buf[320];
        i8_plan_text(pp, plan_buf, sizeof(plan_buf));

        // ---- payloads -------------------------------------------------------
        // Weights: a REAL q8_0 container built from Gaussian values (32-value
        // blocks, one f16 scale per block), with a per-output-channel gain spread
        // so the per-tensor policy has a loud row to spend its range on. A
        // payload of raw integer codes would re-quantize losslessly
        // (code/127*127 round-trips exactly) and hide the mechanism this gate
        // measures, so the container is built from the f32 values.
        std::vector<uint8_t> q8((size_t)sh.n * ig_lt::q8_row_bytes(sh.k));
        std::vector<float> wq8((size_t)b_elems);  // the container's own decode
        const uint32_t wblocks = sh.k / ig_lt::kQ8Block;
        for (uint32_t r = 0; r < sh.n; r++) {
            const float gain = std::ldexp(1.0f, -(int)(r % 5));
            uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes(sh.k);
            for (uint32_t b = 0; b < wblocks; b++) {
                float blk[ig_lt::kQ8Block];
                float amax_blk = 0.0f;
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    blk[i] = gain * normal();
                    amax_blk = std::fmax(amax_blk, std::fabs(blk[i]));
                }
                const float s = amax_blk > 0.0f ? amax_blk / 127.0f : 0.0f;
                const __half h = __float2half(s);
                uint16_t u;
                std::memcpy(&u, &h, sizeof(u));
                std::memcpy(row + b * ig_lt::kQ8BlockBytes, &u, 2);
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    const float c = ig_lt::i8_code(s > 0.0f ? blk[i] / s : 0.0f);
                    ((int8_t*)(row + b * ig_lt::kQ8BlockBytes + 2))[i] = (int8_t)c;
                    wq8[(size_t)r * sh.k + b * ig_lt::kQ8Block + i] =
                        ig_lt::q8_value(row, b, i);
                }
            }
        }
        // Activations: unit-RMS rows, i.e. exactly what the batch lane hands the
        // projection after the attention RMS norm (every token row is normalized,
        // so every row carries the same energy). The ONE per-tensor factor this
        // path derives is therefore measured on the payload it is deployed on.
        // The per-tensor worst case (one 4x loud row) is pinned by selftest_i8's
        // i8_act_rel_rms_one_loud_row, not by making the gate's payload something
        // the engine never produces: the earlier 2^-i row decay here inflated the
        // format number to ~2.4e-2 while the gate ceiling's own justification
        // quotes the ~1.3e-2 floor this realistic tile measures.
        std::vector<float> af((size_t)a_elems);
        for (uint32_t i = 0; i < m; i++)
            for (uint32_t t = 0; t < sh.lda; t++)
                af[(size_t)i * sh.lda + t] = normal();

        void* q8_dev = nullptr;
        void* a_dev = nullptr;
        void* ai8_dev = nullptr;
        void* b_dev = nullptr;
        void* c_dev = nullptr;
        void* ascale_dev = nullptr;
        void* wscale_dev = nullptr;
        const char* stage = "staging-contract";
        cudaError_t cerr = cudaSuccess;
        const char* call = "-";
        int rc = DS_LT_OK;
        char abi_err[512] = {0};
        auto ck = [&](cudaError_t e, const char* st, const char* what) -> bool {
            if (e == cudaSuccess) return true;
            stage = st;
            cerr = e;
            call = what;
            return false;
        };
        bool ok = true;
        // One staging contract: the byte counts the gate allocates and copies
        // come from the same struct the descriptor spans are derived from, so a
        // wrong element size cannot turn into an opaque rc at a copy.
        if (bytes.a_f32 != (uint64_t)af.size() * sizeof(float) ||
            bytes.a_i8 != (uint64_t)a_elems || bytes.b_i8 != (uint64_t)wq8.size() ||
            bytes.c_i32 != (uint64_t)m * sh.n * sizeof(int32_t) ||
            bytes.d_f32 != d_elems * sizeof(float) ||
            bytes.w_scale != (uint64_t)sh.n * sizeof(float)) {
            ok = false;
            rc = DS_LT_ERR_ARG;
            std::snprintf(abi_err, sizeof(abi_err),
                          "staging contract a_f32=%llu a_i8=%llu b_i8=%llu c_i32=%llu "
                          "d_f32=%llu w_scale=%llu",
                          (unsigned long long)bytes.a_f32, (unsigned long long)bytes.a_i8,
                          (unsigned long long)bytes.b_i8,
                          (unsigned long long)bytes.c_i32,
                          (unsigned long long)bytes.d_f32,
                          (unsigned long long)bytes.w_scale);
        }
        if (ok)
            ok = ck(cudaMalloc(&q8_dev, q8.size()), "alloc-q8",
                    "cudaMalloc(q8_dev, n*(k/32)*34)");
        if (ok)
            ok = ck(cudaMalloc(&a_dev, (size_t)bytes.a_f32), "alloc-a-f32",
                    "cudaMalloc(a_dev, m*lda*4)");
        if (ok)
            ok = ck(cudaMalloc(&ai8_dev, (size_t)bytes.a_i8), "alloc-a-i8",
                    "cudaMalloc(ai8_dev, m*lda)");
        if (ok)
            ok = ck(cudaMalloc(&b_dev, (size_t)bytes.b_i8), "alloc-b-i8",
                    "cudaMalloc(b_dev, n*k)");
        if (ok)
            ok = ck(cudaMalloc(&c_dev, (size_t)bytes.d_f32), "alloc-d-f32",
                    "cudaMalloc(d_dev, m*ldd*4)");
        if (ok)
            ok = ck(cudaMalloc(&ascale_dev, (size_t)bytes.a_scale), "alloc-a-scale",
                    "cudaMalloc(ascale_dev, 4)");
        if (ok)
            ok = ck(cudaMalloc(&wscale_dev, (size_t)bytes.w_scale), "alloc-w-scale",
                    "cudaMalloc(wscale_dev, n*4)");
        if (ok)
            ok = ck(cudaMemcpyAsync(q8_dev, q8.data(), q8.size(),
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-q8", "cudaMemcpyAsync(q8_dev, q8, n*(k/32)*34, H2D)");
        if (ok)
            ok = ck(cudaMemcpyAsync(a_dev, af.data(), (size_t)bytes.a_f32,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-a-f32", "cudaMemcpyAsync(a_dev, af, m*lda*4, H2D)");
        if (!ok && rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;

        // ---- warm first: the s32 scratch and the amax partials are warm-owned --
        if (ok && rc == DS_LT_OK) {
            stage = "warm";
            rc = ig_dense_lt_i8_warm(m, sh.n, sh.k, sh.lda, sh.ldd);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        // ---- weight conversion, both policies, one device buffer -------------
        ig_dense_lt_i8_stats wst_t{};
        ig_dense_lt_i8_stats wst_r{};
        if (ok && rc == DS_LT_OK) {
            stage = "quant-w-tensor";
            rc = ig_dense_lt_i8_quant_w(b_dev, q8_dev, sh.k, sh.n, wscale_dev,
                                        DS_LT_I8_PER_TENSOR, &wst_t);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "quant-w-row";
            rc = ig_dense_lt_i8_quant_w(b_dev, q8_dev, sh.k, sh.n, wscale_dev,
                                        DS_LT_I8_PER_ROW, &wst_r);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "quant-act";
            rc = ig_dense_lt_i8_quant_act(ai8_dev, a_dev, m, sh.lda, ascale_dev);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "gemm";
            rc = ig_dense_lt_i8_gemm(c_dev, ai8_dev, b_dev, m, sh.n, sh.k, sh.lda, sh.ldd,
                                     ascale_dev, wscale_dev);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "sync-after-gemm";
            if (!ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-gemm",
                    "cudaStreamSynchronize(per-thread stream)"))
                rc = DS_LT_ERR_CUDA;
        }

        // ---- read back exactly what the device consumed ----------------------
        std::vector<int8_t> ai8((size_t)a_elems);
        std::vector<int8_t> bi8((size_t)b_elems);
        std::vector<float> ascale(1, 0.0f);
        std::vector<float> wscale((size_t)sh.n, 0.0f);
        std::vector<float> dout((size_t)d_elems, 0.0f);
        if (ok && rc == DS_LT_OK) {
            stage = "copy-back";
            if (!ck(cudaMemcpyAsync(ai8.data(), ai8_dev, (size_t)bytes.a_i8,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-a-i8", "cudaMemcpyAsync(ai8, ai8_dev, m*lda, D2H)") ||
                !ck(cudaMemcpyAsync(bi8.data(), b_dev, (size_t)bytes.b_i8,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-b-i8", "cudaMemcpyAsync(bi8, b_dev, n*k, D2H)") ||
                !ck(cudaMemcpyAsync(ascale.data(), ascale_dev, (size_t)bytes.a_scale,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-a-scale", "cudaMemcpyAsync(ascale, ascale_dev, 4, D2H)") ||
                !ck(cudaMemcpyAsync(wscale.data(), wscale_dev, (size_t)bytes.w_scale,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-w-scale", "cudaMemcpyAsync(wscale, wscale_dev, n*4, D2H)") ||
                !ck(cudaMemcpyAsync(dout.data(), c_dev, (size_t)bytes.d_f32,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-d-f32", "cudaMemcpyAsync(dout, d_dev, m*ldd*4, D2H)") ||
                !ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-d2h",
                    "cudaStreamSynchronize(per-thread stream)")) {
                if (rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;
            }
        }

        // ---- the activation path's own intermediates -------------------------
        // The tile amax and the factor the slot must hold are host-derivable from
        // the payload the gate staged, so the gate checks the published value
        // instead of trusting it. This is the second half of the 2026-10-21
        // lesson: the wire check multiplies by whatever the slot holds and is
        // therefore blind to a wrong direction in the slot, so the direction gets
        // its own verdict (a_scale_ok) and its own probe line.
        float tile_amax = 0.0f;
        for (uint32_t i = 0; i < m; i++)
            for (uint32_t t = 0; t < sh.lda; t++)
                tile_amax = std::fmax(tile_amax, std::fabs(af[(size_t)i * sh.lda + t]));
        // The expectation comes from the same derivation the kernel runs (the
        // helper is host+device), so this check pins where the device WRITES the
        // value, not a second copy of the arithmetic.
        const ig_lt::I8ActFactors a_want = ig_lt::i8_act_factors_from_amax(tile_amax);
        const float want_enc = a_want.enc;
        const float want_slot = a_want.slot;
        const double a_scale_rel =
            std::fabs((double)ascale[0] - (double)want_slot) /
            (double)(want_slot != 0.0f ? want_slot : 1.0f);
        const bool a_scale_ok = rc == DS_LT_OK && a_scale_rel < 1.0e-6;

        double num_fmt = 0.0;
        double den_fmt = 0.0;
        double num_act = 0.0;
        double den_act = 0.0;
        uint64_t wire_bad = 0;
        // Probe values of element (0, 0): the first code the device wrote, the
        // code the host rule derives, the first output and both references.
        int probe_code0 = 0;
        int probe_want_code0 = 0;
        double probe_d0 = 0.0;
        double probe_wire0 = 0.0;
        double probe_ref0 = 0.0;
        if (rc == DS_LT_OK) {
            // Exact integer dot of the READ-BACK codes, then the epilogue's exact
            // arithmetic. Anything other than bit equality is a wiring bug.
            std::vector<int64_t> acc((size_t)m * sh.n);
            ig_lt::i8_gemm_ref(ai8.data(), bi8.data(), m, sh.n, sh.k, sh.lda,
                               acc.data());
            for (uint32_t i = 0; i < m; i++) {
                for (uint32_t j = 0; j < sh.n; j++) {
                    const size_t off = (size_t)ig_lt::i8_epilogue_offset(i, j, sh.ldd);
                    const float want = ig_lt::i8_epilogue_elem(
                        (int32_t)acc[(size_t)i * sh.n + j], ascale[0], wscale[j]);
                    const uint32_t got_bits = [&] {
                        uint32_t b = 0;
                        std::memcpy(&b, &dout[off], sizeof(b));
                        return b;
                    }();
                    uint32_t want_bits = 0;
                    std::memcpy(&want_bits, &want, sizeof(want_bits));
                    if (got_bits != want_bits) wire_bad++;
                    // Format: the fp64 GEMM of the operands the shipped arm
                    // consumes (q8_0-decoded weights, f32 activation).
                    double ref = 0.0;
                    for (uint32_t t = 0; t < sh.k; t++)
                        ref += (double)af[(size_t)i * sh.lda + t] *
                               (double)wq8[(size_t)j * sh.k + t];
                    const double got = (double)dout[off];
                    num_fmt += (got - ref) * (got - ref);
                    den_fmt += ref * ref;
                    if (i == 0 && j == 0) {
                        probe_code0 = (int)ai8[0];
                        probe_want_code0 = (int)ig_lt::i8_code(af[0] * want_enc);
                        probe_d0 = got;
                        probe_wire0 = (double)want;
                        probe_ref0 = ref;
                    }
                }
            }
            // Activation-only error: what the codes the device wrote times the
            // factor it published reconstruct, against the f32 tile itself. This
            // is a true per-element rel-RMS (denominator = the tile's energy), so
            // the number is the int8 floor (~0.9%) on a correct run and the
            // square of a wrong factor direction (~1e3) otherwise.
            for (uint32_t i = 0; i < m; i++) {
                for (uint32_t t = 0; t < sh.lda; t++) {
                    const double aq = (double)ai8[(size_t)i * sh.lda + t] * (double)ascale[0];
                    const double d = aq - (double)af[(size_t)i * sh.lda + t];
                    num_act += d * d;
                    den_act += (double)af[(size_t)i * sh.lda + t] *
                               (double)af[(size_t)i * sh.lda + t];
                }
            }
        }
        const double fmt_rel = den_fmt > 0.0 ? std::sqrt(num_fmt / den_fmt) : -1.0;
        const double act_rel = den_act > 0.0 ? std::sqrt(num_act / den_act) : -1.0;

        const GatePlanDiag pd = i8_gate_plan_diag(m, sh.n, sh.k, sh.lda, sh.ldd);
        char algo_buf[80];
        if (pd.warmed)
            std::snprintf(algo_buf, sizeof(algo_buf), "id=%d ws_heur=%zu", pd.algo_id,
                          pd.ws);
        else
            std::snprintf(algo_buf, sizeof(algo_buf), "unwarmed");
        char cuda_buf[80];
        if (cerr == cudaSuccess)
            std::snprintf(cuda_buf, sizeof(cuda_buf), "-");
        else
            std::snprintf(cuda_buf, sizeof(cuda_buf), "%s(%d)",
                          cuda_status_symbol(cerr), (int)cerr);
        char lt_buf[48];
        if (g_lt_symbol != nullptr)
            std::snprintf(lt_buf, sizeof(lt_buf), "%s", g_lt_symbol);
        else
            std::snprintf(lt_buf, sizeof(lt_buf), "-");

        // A pass needs: the wire bit-exact, the format under its ceiling, both
        // conversions saturation-free and inside the weight ceiling, and the
        // activation slot carrying the dequant factor the host derives (the wire
        // check alone cannot see a wrong direction in that slot).
        const bool pass = rc == DS_LT_OK && wire_bad == 0 &&
                          fmt_rel > 0.0 && fmt_rel < ig_lt::kI8FormatGateRelRms &&
                          a_scale_ok && wst_r.saturated == 0 && wst_t.saturated == 0 &&
                          wst_r.rel_rms < (float)ig_lt::kI8WeightQuantCeilingRelRms;
        // The localization line: printed on every failure (whatever the stage)
        // and on every passing shape in verbose mode. tile_amax / a_enc / the
        // published slot / the first code / the first output against both
        // references are the numbers that separate an activation-quantization
        // fault from a wiring fault in one line.
        if (!pass || verbose) {
            std::fprintf(stderr,
                         "IG_LT_I8_GATE_PROBE shape=%s tile_amax=%.6g a_enc=%.6e "
                         "a_scale=%.6e a_scale_want=%.6e a_scale_rel=%.3g a_scale_ok=%d "
                         "code0=%d code0_want=%d d0=%.6e wire0=%.6e ref_f64_0=%.6e\n",
                         sh.name, (double)tile_amax, (double)want_enc,
                         (double)ascale[0], (double)want_slot, a_scale_rel,
                         (int)a_scale_ok, probe_code0, probe_want_code0, probe_d0,
                         probe_wire0, probe_ref0);
        }
        if (pass) {
            if (verbose)
                std::fprintf(stderr,
                             "IG_LT_I8_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u "
                             "wire=exact total_rel_rms=%.6g act_rel_rms=%.6g "
                             "w_rel_row=%.6g w_rel_tensor=%.6g "
                             "w_worst_row=%.6g w_worst_row_tensor=%.6g "
                             "w_scale=[%.6e,%.6e] a_scale=%.6e a_scale_ok=1 algo=%s PASS\n",
                             sh.name, m, sh.n, sh.k, sh.lda, sh.ldd, fmt_rel, act_rel,
                             (double)wst_r.rel_rms, (double)wst_t.rel_rms,
                             (double)wst_r.rel_rms_worst_row,
                             (double)wst_t.rel_rms_worst_row,
                             (double)wst_r.w_dequant_min, (double)wst_r.w_dequant_max,
                             (double)ascale[0], algo_buf);
        } else {
            std::fprintf(stderr,
                         "IG_LT_I8_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u "
                         "wire_bad=%llu total_rel_rms=%.6g act_rel_rms=%.6g "
                         "w_rel_row=%.6g w_rel_tensor=%.6g w_saturated=%llu/%llu "
                         "a_scale=%.6e a_scale_want=%.6e a_scale_rel=%.3g a_scale_ok=%d "
                         "rc=%d stage=%s call=\"%s\" cuda=%s lt_status=%s "
                         "abi_err=\"%s\" plan={%s} algo=%s FAIL\n",
                         sh.name, m, sh.n, sh.k, sh.lda, sh.ldd,
                         (unsigned long long)wire_bad, fmt_rel, act_rel,
                         (double)wst_r.rel_rms, (double)wst_t.rel_rms,
                         (unsigned long long)wst_r.saturated,
                         (unsigned long long)wst_t.saturated, (double)ascale[0],
                         (double)want_slot, a_scale_rel, (int)a_scale_ok, rc, stage,
                         call, cuda_buf, lt_buf, abi_err[0] ? abi_err : "-", plan_buf,
                         algo_buf);
            if (first_failure) {
                std::snprintf(first_err, sizeof(first_err),
                              "int8 gate shape=%s m=%u n=%u k=%u stage=%s call=\"%s\" "
                              "cuda=%s lt_status=%s wire_bad=%llu total_rel_rms=%.6g "
                              "a_scale=%.6e a_scale_want=%.6e abi_err=%s",
                              sh.name, m, sh.n, sh.k, stage, call, cuda_buf, lt_buf,
                              (unsigned long long)wire_bad, fmt_rel, (double)ascale[0],
                              (double)want_slot, abi_err[0] ? abi_err : "-");
                set_err("%s", first_err);
                first_failure = false;
            }
            failures++;
        }
        if (!a_scale_ok) a_scale_failures++;
        if (fmt_rel > (double)worst_fmt) worst_fmt = (float)fmt_rel;
        if (wst_r.rel_rms > worst_w_row) worst_w_row = wst_r.rel_rms;
        if (wst_t.rel_rms > worst_w_tensor) worst_w_tensor = wst_t.rel_rms;

        if (q8_dev) cudaFree(q8_dev);
        if (a_dev) cudaFree(a_dev);
        if (ai8_dev) cudaFree(ai8_dev);
        if (b_dev) cudaFree(b_dev);
        if (c_dev) cudaFree(c_dev);
        if (ascale_dev) cudaFree(ascale_dev);
        if (wscale_dev) cudaFree(wscale_dev);
    }
    g_i8_gate_worst_rel = worst_fmt;
    std::fprintf(stderr,
                 "IG_LT_I8_GATE_SUMMARY shapes=%zu worst_total_rel_rms=%.6g "
                 "worst_w_rel_row=%.6g worst_w_rel_tensor=%.6g a_scale_failures=%d "
                 "failures=%d\n",
                 sizeof(shapes) / sizeof(shapes[0]), worst_fmt, worst_w_row,
                 worst_w_tensor, a_scale_failures, failures);
    if (failures) return DS_LT_ERR_NUMERIC;
    return DS_LT_OK;
#endif
}

float ig_dense_lt_i8_device_gate_rel_rms(void) { return g_i8_gate_worst_rel; }

// ---------------------------------------------------------------------------
// S-Fr3 device numeric gate: per served shape, three verdicts
//   * the CONVERSION WIRE: every bf16 element the device wrote equals the host
//     reference's bf16_bits() of the value it consumed (bit for bit, for both
//     the q8_0 container decode and the f32 cast). A kernel-side rounding or
//     decode change cannot pass this.
//   * the GEMM WIRE: the device output against an fp64 GEMM of the bf16
//     operands read BACK from the device (< 1e-4: f32 accumulation only). This
//     is what separates a descriptor/stride/type bug from the format floor.
//   * the FORMAT: the same output against an fp64 GEMM of the f32 operands the
//     conversion consumed (< 5e-3: the bf16 floor the drift gate accepts).
// ---------------------------------------------------------------------------

float g_bf16_gate_worst_rel = 0.0f;

int ig_dense_lt_bf16_device_gate(int verbose) {
#if !DS_LT_HAVE_CUBLASLT
    return fail(DS_LT_ERR_UNAVAILABLE, "bf16 device gate without cuBLASLt");
#else
    struct Shape {
        const char* name;
        uint32_t n;
        uint32_t k;
        // true: the site's resident weight is f32 (idx_proj), so the gate builds
        // the cache with ig_dense_lt_bf16_cast_w; false: it is a q8_0 container
        // (kv_a / idx_kv / idx_sc) and the gate uses ig_dense_lt_bf16_quant_w.
        bool f32_weight;
    };
    // Exactly the four sites the engine serves.
    const Shape shapes[] = {
        {"kv_a", 512, 4096, false},
        {"idx_kv", 256, 4096, false},
        {"idx_sc", 256, 4096, false},
        {"idx_proj", 64, 4096, true},
    };
    const uint32_t m = ig_lt::kM;
    int failures = 0;
    float worst_fmt = 0.0f;
    float worst_w = 0.0f;
    float worst_act = 0.0f;
    uint32_t seed = 0x5eed1234u;
    auto next_u = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return (float)((seed >> 8) + 1) / 16777217.0f;  // (0, 1]
    };
    auto normal = [&next_u]() {
        const float u1 = next_u();
        const float u2 = next_u();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    };
    bool first_failure = true;
    char first_err[1024] = {0};
    for (const Shape& sh : shapes) {
        (void)cudaGetLastError();
        clear_err();
        const uint64_t a_elems = (uint64_t)m * sh.k;
        const uint64_t b_elems = (uint64_t)sh.n * sh.k;
        const uint64_t d_elems = (uint64_t)m * sh.n;
        const ig_lt::Bf16StagingBytes bytes =
            ig_lt::bf16_staging_bytes(m, sh.n, sh.k, sh.k, sh.n);
        const ig_lt::Plan pp = ig_lt::bf16_plan_for(m, sh.n, sh.k, sh.k, sh.n);
        char plan_buf[320];
        bf16_plan_text(pp, plan_buf, sizeof(plan_buf));

        // ---- payloads -------------------------------------------------------
        // Weights: a REAL q8_0 container built from Gaussian values (32-value
        // blocks, one f16 scale per block) plus that container's own f32 decode,
        // which is the reference both the conversion and the format gate measure
        // against. A per-output-channel gain spread keeps the rows unequal, so a
        // decode or row-offset bug shows up in the worst-row figure.
        std::vector<uint8_t> q8((size_t)sh.n * ig_lt::q8_row_bytes(sh.k));
        std::vector<float> wf32((size_t)b_elems);
        const uint32_t wblocks = sh.k / ig_lt::kQ8Block;
        for (uint32_t r = 0; r < sh.n; r++) {
            const float gain = std::ldexp(1.0f, -(int)(r % 5));
            uint8_t* row = q8.data() + (size_t)r * ig_lt::q8_row_bytes(sh.k);
            for (uint32_t b = 0; b < wblocks; b++) {
                float blk[ig_lt::kQ8Block];
                float amax_blk = 0.0f;
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    blk[i] = gain * normal();
                    amax_blk = std::fmax(amax_blk, std::fabs(blk[i]));
                }
                const float sc = amax_blk > 0.0f ? amax_blk / 127.0f : 0.0f;
                const __half h = __float2half(sc);
                uint16_t u = 0;
                std::memcpy(&u, &h, sizeof(u));
                std::memcpy(row + b * ig_lt::kQ8BlockBytes, &u, 2);
                for (uint32_t i = 0; i < ig_lt::kQ8Block; i++) {
                    const float c = ig_lt::i8_code(sc > 0.0f ? blk[i] / sc : 0.0f);
                    ((int8_t*)(row + b * ig_lt::kQ8BlockBytes + 2))[i] = (int8_t)c;
                    wf32[(size_t)r * sh.k + b * ig_lt::kQ8Block + i] =
                        ig_lt::q8_value(row, b, i);
                }
            }
        }
        // Activations: unit-RMS rows, i.e. what the batch lane hands a projection
        // after the attention RMS norm.
        std::vector<float> af((size_t)a_elems);
        for (uint32_t i = 0; i < m; i++)
            for (uint32_t t = 0; t < sh.k; t++) af[(size_t)i * sh.k + t] = normal();

        void* q8_dev = nullptr;
        void* a_f32_dev = nullptr;
        void* a_bf16_dev = nullptr;
        void* b_bf16_dev = nullptr;
        void* b_f32_dev = nullptr;
        void* d_f32_dev = nullptr;
        const char* stage = "staging-contract";
        cudaError_t cerr = cudaSuccess;
        const char* call = "-";
        int rc = DS_LT_OK;
        char abi_err[512] = {0};
        auto ck = [&](cudaError_t e, const char* st, const char* what) -> bool {
            if (e == cudaSuccess) return true;
            stage = st;
            cerr = e;
            call = what;
            return false;
        };
        bool ok = true;
        if (bytes.a_f32 != (uint64_t)af.size() * sizeof(float) ||
            bytes.a_bf16 != (uint64_t)a_elems * 2 ||
            bytes.b_bf16 != (uint64_t)b_elems * 2 ||
            bytes.b_f32 != (uint64_t)b_elems * sizeof(float) ||
            bytes.d_f32 != d_elems * sizeof(float)) {
            ok = false;
            rc = DS_LT_ERR_ARG;
            std::snprintf(abi_err, sizeof(abi_err),
                          "staging contract a_f32=%llu a_bf16=%llu b_bf16=%llu b_f32=%llu "
                          "d_f32=%llu",
                          (unsigned long long)bytes.a_f32,
                          (unsigned long long)bytes.a_bf16,
                          (unsigned long long)bytes.b_bf16,
                          (unsigned long long)bytes.b_f32,
                          (unsigned long long)bytes.d_f32);
        }
        if (ok) ok = ck(cudaMalloc(&q8_dev, q8.size()), "alloc-q8", "cudaMalloc(q8_dev)");
        if (ok)
            ok = ck(cudaMalloc(&a_f32_dev, (size_t)bytes.a_f32), "alloc-a-f32",
                    "cudaMalloc(a_dev, m*k*4)");
        if (ok)
            ok = ck(cudaMalloc(&a_bf16_dev, (size_t)bytes.a_bf16), "alloc-a-bf16",
                    "cudaMalloc(a_bf16, m*k*2)");
        if (ok)
            ok = ck(cudaMalloc(&b_bf16_dev, (size_t)bytes.b_bf16), "alloc-b-bf16",
                    "cudaMalloc(b_bf16, n*k*2)");
        if (ok && sh.f32_weight)
            ok = ck(cudaMalloc(&b_f32_dev, (size_t)bytes.b_f32), "alloc-b-f32",
                    "cudaMalloc(b_f32, n*k*4)");
        if (ok)
            ok = ck(cudaMalloc(&d_f32_dev, (size_t)bytes.d_f32), "alloc-d-f32",
                    "cudaMalloc(d_f32, m*n*4)");
        if (ok)
            ok = ck(cudaMemcpyAsync(q8_dev, q8.data(), q8.size(), cudaMemcpyHostToDevice,
                                    cudaStreamPerThread),
                    "stage-q8", "cudaMemcpyAsync(q8_dev, q8, H2D)");
        if (ok)
            ok = ck(cudaMemcpyAsync(a_f32_dev, af.data(), (size_t)bytes.a_f32,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-a-f32", "cudaMemcpyAsync(a_dev, af, H2D)");
        // The f32-source shape converts the WEIGHT tensor, so it stages n*k
        // floats in its own buffer: the activation tile is m*k, and handing it
        // to cast_w would read past it.
        if (ok && sh.f32_weight)
            ok = ck(cudaMemcpyAsync(b_f32_dev, wf32.data(), (size_t)bytes.b_f32,
                                    cudaMemcpyHostToDevice, cudaStreamPerThread),
                    "stage-b-f32", "cudaMemcpyAsync(b_f32, wf32, n*k*4, H2D)");
        if (!ok && rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;

        // ---- warm, then the conversion (load-time order, outside a capture) ---
        if (ok && rc == DS_LT_OK) {
            stage = "warm";
            rc = ig_dense_lt_bf16_warm(m, sh.n, sh.k, sh.k, sh.n);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        ig_dense_lt_bf16_stats wst{};
        if (ok && rc == DS_LT_OK) {
            if (sh.f32_weight) {
                // idx_proj's real dtype: the weight is resident as f32, so the
                // gate stages that tensor and converts it with cast_w.
                stage = "cast-w-f32";
                rc = ig_dense_lt_bf16_cast_w(b_bf16_dev, b_f32_dev, sh.k, sh.n, &wst);
            } else {
                stage = "quant-w-q8";
                rc = ig_dense_lt_bf16_quant_w(b_bf16_dev, q8_dev, sh.k, sh.n, &wst);
            }
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "cast-act";
            rc = ig_dense_lt_bf16_cast_act(a_bf16_dev, a_f32_dev, m, sh.k);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "gemm";
            rc = ig_dense_lt_bf16_gemm(d_f32_dev, a_bf16_dev, b_bf16_dev, m, sh.n, sh.k,
                                       sh.k, sh.n);
            if (rc != DS_LT_OK) std::snprintf(abi_err, sizeof(abi_err), "%s", g_err);
        }
        if (ok && rc == DS_LT_OK) {
            stage = "sync-after-gemm";
            if (!ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-gemm",
                    "cudaStreamSynchronize(per-thread stream)"))
                rc = DS_LT_ERR_CUDA;
        }

        // ---- read back exactly what the device consumed ----------------------
        std::vector<uint16_t> a_bf((size_t)a_elems, 0);
        std::vector<uint16_t> b_bf((size_t)b_elems, 0);
        std::vector<float> dout((size_t)d_elems, 0.0f);
        if (ok && rc == DS_LT_OK) {
            stage = "copy-back";
            if (!ck(cudaMemcpyAsync(a_bf.data(), a_bf16_dev, (size_t)bytes.a_bf16,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-a-bf16", "cudaMemcpyAsync(a_bf16, D2H)") ||
                !ck(cudaMemcpyAsync(b_bf.data(), b_bf16_dev, (size_t)bytes.b_bf16,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-b-bf16", "cudaMemcpyAsync(b_bf16, D2H)") ||
                !ck(cudaMemcpyAsync(dout.data(), d_f32_dev, (size_t)bytes.d_f32,
                                    cudaMemcpyDeviceToHost, cudaStreamPerThread),
                    "copy-d-f32", "cudaMemcpyAsync(d_f32, D2H)") ||
                !ck(cudaStreamSynchronize(cudaStreamPerThread), "sync-after-d2h",
                    "cudaStreamSynchronize(per-thread stream)")) {
                if (rc == DS_LT_OK) rc = DS_LT_ERR_CUDA;
            }
        }

        // ---- the three verdicts ---------------------------------------------
        uint64_t bits_bad = 0;
        double act_num = 0.0;
        double act_den = 0.0;
        uint64_t wire_bad = 0;
        double wire_rel = -1.0;
        double fmt_num = 0.0;
        double fmt_den = 0.0;
        double probe_d0 = 0.0;
        if (rc == DS_LT_OK) {
            // (a) conversion wire: every device bf16 equals the host rule applied
            // to the f32 value the device consumed.
            for (uint64_t i = 0; i < a_elems; i++) {
                const uint16_t want = ig_lt::bf16_bits(af[(size_t)i]);
                if (a_bf[(size_t)i] != want) bits_bad++;
                const double d = (double)ig_lt::bf16_value(a_bf[(size_t)i]) -
                                 (double)af[(size_t)i];
                act_num += d * d;
                act_den += (double)af[(size_t)i] * (double)af[(size_t)i];
            }
            for (uint64_t i = 0; i < b_elems; i++) {
                const uint16_t want = ig_lt::bf16_bits(wf32[(size_t)i]);
                if (b_bf[(size_t)i] != want) bits_bad++;
            }
            // (b) GEMM wire against the fp64 GEMM of the READ-BACK operands.
            std::vector<double> ref((size_t)d_elems, 0.0);
            ig_lt::bf16_gemm_ref(a_bf.data(), b_bf.data(), m, sh.n, sh.k, sh.k, sh.n,
                                 ref.data());
            const double wire = ig_lt::bf16_gemm_rel_rms(ref.data(), dout.data(), m, sh.n,
                                                          sh.n);
            wire_rel = wire;
            if (!(wire >= 0.0) || wire > ig_lt::kBF16WireGateRelRms) wire_bad = 1;
            // (c) format against the fp64 GEMM of the f32 operands.
            for (uint32_t i = 0; i < m; i++) {
                for (uint32_t j = 0; j < sh.n; j++) {
                    double f = 0.0;
                    for (uint32_t t = 0; t < sh.k; t++)
                        f += (double)af[(size_t)i * sh.k + t] *
                             (double)wf32[(size_t)j * sh.k + t];
                    const double g = (double)dout[(size_t)i * sh.n + j];
                    fmt_num += (g - f) * (g - f);
                    fmt_den += f * f;
                    if (i == 0 && j == 0) probe_d0 = g;
                }
            }
        }
        const double act_rel = act_den > 0.0 ? std::sqrt(act_num / act_den) : -1.0;
        const double fmt_rel = fmt_den > 0.0 ? std::sqrt(fmt_num / fmt_den) : -1.0;

        const GatePlanDiag pd = bf16_gate_plan_diag(m, sh.n, sh.k, sh.k, sh.n);
        char algo_buf[80];
        if (pd.warmed)
            std::snprintf(algo_buf, sizeof(algo_buf), "id=%d ws_heur=%zu", pd.algo_id,
                          pd.ws);
        else
            std::snprintf(algo_buf, sizeof(algo_buf), "unwarmed");
        char cuda_buf[80];
        if (cerr == cudaSuccess)
            std::snprintf(cuda_buf, sizeof(cuda_buf), "-");
        else
            std::snprintf(cuda_buf, sizeof(cuda_buf), "%s(%d)", cuda_status_symbol(cerr),
                          (int)cerr);
        char lt_buf[48];
        if (g_lt_symbol != nullptr)
            std::snprintf(lt_buf, sizeof(lt_buf), "%s", g_lt_symbol);
        else
            std::snprintf(lt_buf, sizeof(lt_buf), "-");

        const bool conv_ok = bits_bad == 0 && wst.nonfinite == 0 &&
                             wst.rel_rms < (float)ig_lt::kBF16WeightQuantCeilingRelRms &&
                             act_rel > 0.0 &&
                             act_rel < ig_lt::kBF16ActQuantCeilingRelRms;
        const bool pass = rc == DS_LT_OK && conv_ok && wire_bad == 0 && fmt_rel > 0.0 &&
                          fmt_rel < ig_lt::kBF16FormatGateRelRms;
        if (!pass || verbose) {
            if (pass)
                std::fprintf(stderr,
                             "IG_LT_BF16_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u "
                             "w_src=%s wire_rel_rms=%.6g total_rel_rms=%.6g "
                             "w_rel_rms=%.6g w_worst_row=%.6g w_max_abs_err=%.6e "
                             "act_rel_rms=%.6g conv_bits_bad=0 algo=%s PASS\n",
                             sh.name, m, sh.n, sh.k, sh.k, sh.n,
                             sh.f32_weight ? "f32" : "q8_0", wire_rel, fmt_rel,
                             (double)wst.rel_rms, (double)wst.rel_rms_worst_row,
                             (double)wst.max_abs_err, act_rel, algo_buf);
            else
                std::fprintf(stderr,
                             "IG_LT_BF16_GATE shape=%s m=%u n=%u k=%u lda=%u ldd=%u "
                             "w_src=%s conv_bits_bad=%llu w_rel_rms=%.6g "
                             "w_worst_row=%.6g w_max_abs_err=%.6e act_rel_rms=%.6g "
                             "wire_rel_rms=%.6g total_rel_rms=%.6g d0=%.6e rc=%d "
                             "stage=%s call=\"%s\" cuda=%s lt_status=%s abi_err=\"%s\" "
                             "plan={%s} algo=%s FAIL\n",
                             sh.name, m, sh.n, sh.k, sh.k, sh.n,
                             sh.f32_weight ? "f32" : "q8_0",
                             (unsigned long long)bits_bad, (double)wst.rel_rms,
                             (double)wst.rel_rms_worst_row, (double)wst.max_abs_err,
                             act_rel, wire_rel, fmt_rel, probe_d0, rc, stage, call,
                             cuda_buf, lt_buf, abi_err[0] ? abi_err : "-", plan_buf,
                             algo_buf);
            if (!pass && first_failure) {
                std::snprintf(first_err, sizeof(first_err),
                              "bf16 gate shape=%s m=%u n=%u k=%u stage=%s call=\"%s\" "
                              "cuda=%s lt_status=%s conv_bits_bad=%llu total_rel_rms=%.6g "
                              "act_rel_rms=%.6g abi_err=%s",
                              sh.name, m, sh.n, sh.k, stage, call, cuda_buf, lt_buf,
                              (unsigned long long)bits_bad, fmt_rel, act_rel,
                              abi_err[0] ? abi_err : "-");
                set_err("%s", first_err);
                first_failure = false;
            }
            if (!pass) failures++;
        }
        if (fmt_rel > (double)worst_fmt) worst_fmt = (float)fmt_rel;
        if (wst.rel_rms > worst_w) worst_w = wst.rel_rms;
        if (act_rel > (double)worst_act) worst_act = (float)act_rel;

        if (q8_dev) cudaFree(q8_dev);
        if (a_f32_dev) cudaFree(a_f32_dev);
        if (a_bf16_dev) cudaFree(a_bf16_dev);
        if (b_bf16_dev) cudaFree(b_bf16_dev);
        if (b_f32_dev) cudaFree(b_f32_dev);
        if (d_f32_dev) cudaFree(d_f32_dev);
    }
    g_bf16_gate_worst_rel = worst_fmt;
    std::fprintf(stderr,
                 "IG_LT_BF16_GATE_SUMMARY shapes=%zu worst_total_rel_rms=%.6g "
                 "worst_w_rel_rms=%.6g worst_act_rel_rms=%.6g failures=%d\n",
                 sizeof(shapes) / sizeof(shapes[0]), worst_fmt, worst_w, worst_act,
                 failures);
    if (failures) return DS_LT_ERR_NUMERIC;
    return DS_LT_OK;
#endif
}

float ig_dense_lt_bf16_device_gate_rel_rms(void) { return g_bf16_gate_worst_rel; }

}  // extern "C"
