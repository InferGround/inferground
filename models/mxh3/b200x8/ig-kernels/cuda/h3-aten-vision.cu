// R3 G2 A1: the PyTorch ATen kernels SGLang 0.5.23's Qwen3-VL vision tower (MiniMax-H3 fl2va image
// conditioning, 27 blocks + 4 mergers, TP8) runs between its GEMMs, cuDNN SDPA / conv and NCCL
// all-reduces, written to the ATen source semantics of torch 2.14.1 (git 5c48869; snapshot in
// vendor/pytorch-5c4886908584/, BSD-3-Clause). N1-N5: only the ops and dtypes the vision tower runs, kernel
// bodies copied from the snapshot, gate A1 = per-layer bitwise. Built in the mxh3_aten_dev object with nvcc's precise
// defaults (-prec-div=true -prec-sqrt=true -ftz=false -fmad=true), never --use_fast_math.
// Contraction evidence: cuobjdump of libtorch_cuda.so sm_100 compared with this TU's sm_100a SASS (N1-N4).
//
//   N1 layer_norm   layer_norm_kernel.cu vectorized_layer_norm_kernel<BFloat16, float, rms_norm = false>
//                   (:270-348, launch :1080-1110, path choice :1162-1173): block (32, 4), vec 4 (8-byte
//                   bf16 loads), Welford online a * (1.f / b) (:148-169), warp shfl_down then shared-memory
//                   combine (:173-200, :225-260), sigma2 / N, rsqrt(sigma2 + eps), then per element in float
//                   gamma * (rstd * (x - mean)) + beta, converted to bf16 by c10::BFloat16(float) =
//                   __float2bfloat16 (RNE). Same body as the f32 replica mxh3_dec_layer_norm_f32
//                   (h3-aten-decode.cu), templated on the storage type exactly as ATen is.
//   N2 gelu tanh    ActivationGeluKernel.cu:21-31 (GeluType::Tanh), opmath float:
//                   x_cube = x * x * x; inner = kBeta * (x + kKappa * x_cube);
//                   0.5f * x * (1 + tanhf(inner)); kBeta = float(M_SQRT2 * M_2_SQRTPI * 0.5), kKappa =
//                   float(0.044715). nvcc contracts x + kKappa * x_cube into one FFMA (as in libtorch).
//   N3 gelu erf     ActivationGeluKernel.cu:32-39 (GeluType::None): x * 0.5f * (1 + erff(x * kAlpha)),
//                   kAlpha = float(M_SQRT1_2).
//   N4 rotary       sglang _apply_rotary_embedding (qwen_vl_vision.py:44-57): q.float(); q * cos;
//                   _rotate_half(q) = cat(-q[..., 36:], q[..., :36]); * sin; +; .to(bf16). Seven ATen ops:
//                   cast (exact), mul (BinaryMulKernel.cu MulFunctor<float>: one FMUL), neg (exact), cat
//                   (copy), mul (one FMUL), add (ufunc add a + alpha * b with alpha = 1: one FFMA with
//                   alpha = 1.0, i.e. the correctly rounded a + b), cast to bf16 (RNE). Fused here with
//                   __fmul_rn / __fadd_rn so the two products stay separately rounded:
//                   o = bf16_rn(fl(fl(x_j * c_j) + fl(r_j * s_j))).
//   N5 rope table   Qwen3VLVisionRotaryEmbedding (qwen3vl_vision.py:31-60) on the device:
//                   inv_freq = 1.0 / (theta ** (arange(0, dim, 2, f32) / dim)):
//                      arange / dim   BinaryDivTrueKernel.cu:35-50: CPU scalar -> a * inv_b, inv_b =
//                                     static_cast<float>(1.0 / double(dim)) (computed on the host here
//                                     the same way and passed in)
//                      theta ** e     PowKernel.cu pow_scalar_tensor_impl -> Pow.cuh pow_ = ::pow(float,
//                                     float) (powf)
//                      1.0 / x        Tensor.__rtruediv__ = reciprocal() * 1.0 (UnaryFractionKernels.cu
//                                     reciprocal_wrapper 1 / a, then a CPU-scalar mul by 1.0)
//                   freqs = outer(arange(rows, f32), inv_freq) (one float mul); cos / sin =
//                   UnaryGeometric{Cos,Sin}Kernel.cu ::cos / ::sin on float. The table is float32
//                   [rows, dim] = cat(cos(freqs[:, :dim/2]), sin(freqs[:, :dim/2])). Sibling of
//                   mrope_table_kernel (h3-aten-encoder.cu), which is left unchanged.
// English-only code.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

namespace {

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 rn(const float v) { return __float2bfloat16_rn(v); }

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) return 0;
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

int fail(const char* text, char* info, int len) {
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s", text);
    return 1;
}

unsigned grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return static_cast<unsigned>(blocks > 0 ? blocks : 1);
}

// ---- N1: layer_norm (bf16 storage, float accumulation, vectorized path, Welford) ------------------
constexpr int kVec = 4;  // layer_norm_kernel.cu: vec_size = 4 for every dtype

template <typename T>
struct alignas(sizeof(T) * kVec) AlignedVec {
    T val[kVec];
};

struct WelfordLN {
    float mean, sigma2, count;
};

// cuWelfordOnlineSum<float, rms_norm = false>
__device__ __forceinline__ WelfordLN welford_online(const float val, const WelfordLN& curr_sum) {
    float delta = val - curr_sum.mean;
    float new_count = curr_sum.count + 1.f;
    auto fn_rcp_mul = [](auto a, auto b) { return a * (1.0f / b); };
    float new_mean = curr_sum.mean + fn_rcp_mul(delta, new_count);
    return {new_mean, curr_sum.sigma2 + delta * (val - new_mean), new_count};
}

// cuWelfordCombine<rms_norm = false>(dataB, dataA), called as combine(wd, wdB)
__device__ __forceinline__ WelfordLN welford_combine(const WelfordLN dataB, const WelfordLN dataA) {
    using U = decltype(dataB.count);
    U delta = dataB.mean - dataA.mean;
    U count = dataA.count + dataB.count;
    U mean, sigma2;
    if (count > decltype(dataB.count){0}) {
        auto fn_rcp = [](auto a) { return 1.0f / a; };
        auto coef = fn_rcp(count);
        auto nA = dataA.count * coef;
        auto nB = dataB.count * coef;
        mean = nA * dataA.mean + nB * dataB.mean;
        sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
    } else {
        mean = U(0);
        sigma2 = U(0);
    }
    return {mean, sigma2, count};
}

// compute_stats<T, rms_norm = false>
template <typename T>
__device__ WelfordLN compute_stats(const T* __restrict__ X, const int N, float* buf) {
    using vec_t = AlignedVec<T>;
    const vec_t* X_vec = reinterpret_cast<const vec_t*>(X);
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N / kVec;
    WelfordLN wd{0.f, 0.f, 0.f};
    for (int i = thrx; i < n_vec_to_read; i += numx) {
        vec_t data = X_vec[i];
#pragma unroll
        for (int ii = 0; ii < kVec; ii++) wd = welford_online(bf(data.val[ii]), wd);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordLN wdB{__shfl_down_sync(0xffffffffu, wd.mean, offset, 32),
                      __shfl_down_sync(0xffffffffu, wd.sigma2, offset, 32),
                      __shfl_down_sync(0xffffffffu, wd.count, offset, 32)};
        wd = welford_combine(wd, wdB);
    }
    if (blockDim.y > 1) {
        float* meansigmabuf = buf;
        float* countbuf = buf + blockDim.y;
        for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
            if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
                const int wrt_y = threadIdx.y - offset;
                meansigmabuf[2 * wrt_y] = wd.mean;
                meansigmabuf[2 * wrt_y + 1] = wd.sigma2;
                countbuf[wrt_y] = wd.count;
            }
            __syncthreads();
            if (threadIdx.x == 0 && threadIdx.y < offset) {
                WelfordLN wdB{meansigmabuf[2 * threadIdx.y], meansigmabuf[2 * threadIdx.y + 1], countbuf[threadIdx.y]};
                wd = welford_combine(wd, wdB);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            meansigmabuf[0] = wd.mean;
            meansigmabuf[1] = wd.sigma2 / float(N);
        }
        __syncthreads();
        return WelfordLN{meansigmabuf[0], meansigmabuf[1], 0.f};
    } else {
        return WelfordLN{__shfl_sync(0xffffffffu, wd.mean, 0, 32), __shfl_sync(0xffffffffu, wd.sigma2, 0, 32) / float(N),
                         0.f};
    }
}

// vectorized_layer_norm_kernel_impl<BFloat16, float, rms_norm = false>, statement for statement (all four
// gamma / beta branches and the mean / rstd stores kept): with them the sm_100 SASS of this kernel is
// instruction-for-instruction the SASS of libtorch's kernel (registers normalised; sass-n1n4/). nn.LayerNorm
// discards mean / rstd, so the launcher points them at a per-device scratch.
__global__ void layer_norm_bf16_kernel(const int N, float eps, const __nv_bfloat16* __restrict__ X,
                                       const __nv_bfloat16* gamma, const __nv_bfloat16* beta, float* mean,
                                       float* rstd, __nv_bfloat16* Y) {
    extern __shared__ float s_data[];
    auto i1 = blockIdx.x;
    const int64_t row_offset = static_cast<int64_t>(i1) * static_cast<int64_t>(N);
    const __nv_bfloat16* block_row = X + row_offset;
    WelfordLN wd = compute_stats(block_row, N, s_data);

    using vec_t = AlignedVec<__nv_bfloat16>;
    const vec_t* X_vec = reinterpret_cast<const vec_t*>(block_row);
    const vec_t* gamma_vec = (gamma != nullptr) ? reinterpret_cast<const vec_t*>(gamma) : nullptr;
    const vec_t* beta_vec = (beta != nullptr) ? reinterpret_cast<const vec_t*>(beta) : nullptr;
    vec_t* Y_vec = reinterpret_cast<vec_t*>(Y + row_offset);

    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N / kVec;

    float rstd_val = rsqrtf(wd.sigma2 + eps);  // c10::cuda::compat::rsqrt(float) = ::rsqrtf

    // No tail, N is guaranteed to be multiple of vec size. Computation in float, one RNE per output
    // (the implicit float -> c10::BFloat16 conversion = __float2bfloat16).
    for (int i = thrx; i < n_vec_to_read; i += numx) {
        vec_t data = X_vec[i];
        vec_t out;
        if (gamma_vec != nullptr && beta_vec != nullptr) {
#pragma unroll
            for (int ii = 0; ii < kVec; ii++) {
                out.val[ii] =
                    rn(bf(gamma_vec[i].val[ii]) * (rstd_val * (bf(data.val[ii]) - wd.mean)) + bf(beta_vec[i].val[ii]));
            }
        } else if (gamma_vec != nullptr) {
#pragma unroll
            for (int ii = 0; ii < kVec; ii++)
                out.val[ii] = rn(bf(gamma_vec[i].val[ii]) * (rstd_val * (bf(data.val[ii]) - wd.mean)));
        } else if (beta_vec != nullptr) {
#pragma unroll
            for (int ii = 0; ii < kVec; ii++)
                out.val[ii] = rn((rstd_val * (bf(data.val[ii]) - wd.mean)) + bf(beta_vec[i].val[ii]));
        } else {
#pragma unroll
            for (int ii = 0; ii < kVec; ii++) out.val[ii] = rn(rstd_val * (bf(data.val[ii]) - wd.mean));
        }
        Y_vec[i] = out;
    }
    if (thrx == 0) {
        mean[i1] = wd.mean;
        rstd[i1] = rstd_val;
    }
}

// ---- N2 / N3: GELU (opmath float, one RNE to bf16) -------------------------------------------------
__device__ __forceinline__ float gelu_tanh_op(const __nv_bfloat16 x) {
    using opmath_t = float;
    constexpr opmath_t kBeta = M_SQRT2 * M_2_SQRTPI * opmath_t(0.5);
    constexpr opmath_t kKappa = 0.044715;
    auto x_cube = static_cast<opmath_t>(bf(x)) * static_cast<opmath_t>(bf(x)) * static_cast<opmath_t>(bf(x));
    auto inner = kBeta * (static_cast<opmath_t>(bf(x)) + kKappa * x_cube);
    return opmath_t(0.5) * static_cast<opmath_t>(bf(x)) * (opmath_t(1) + ::tanhf(inner));
}

__device__ __forceinline__ float gelu_erf_op(const __nv_bfloat16 x) {
    using opmath_t = float;
    constexpr opmath_t kAlpha = M_SQRT1_2;
    return static_cast<opmath_t>(bf(x)) * opmath_t(0.5) * (opmath_t(1) + ::erff(static_cast<opmath_t>(bf(x)) * kAlpha));
}

__global__ void gelu_tanh_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        out[i] = rn(gelu_tanh_op(x[i]));
}

__global__ void gelu_erf_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        out[i] = rn(gelu_erf_op(x[i]));
}

// ---- N4: vision rotary apply ---------------------------------------------------------------------
// x [tokens, heads, d] bf16, row stride x_row_stride elements, head stride d; cos / sin [tokens, d] f32;
// out [tokens, heads, d] bf16 contiguous. Out must not overlap x (torch writes a new tensor).
__global__ void vision_rotary_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                          int64_t x_row_stride, const float* __restrict__ cos_t,
                                          const float* __restrict__ sin_t, int64_t tokens, int heads, int d) {
    const int64_t total = tokens * heads * d;
    const int half = d / 2;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int j = static_cast<int>(i % d);
        const int64_t th = i / d;
        const int h = static_cast<int>(th % heads);
        const int64_t t = th / heads;
        const __nv_bfloat16* xr = x + t * x_row_stride + static_cast<int64_t>(h) * d;
        const float xj = bf(xr[j]);                                     // q.float()
        const float rj = j < half ? -bf(xr[j + half]) : bf(xr[j - half]);  // cat(-second, first)
        const float c = cos_t[t * d + j];
        const float s = sin_t[t * d + j];
        out[i] = rn(__fadd_rn(__fmul_rn(xj, c), __fmul_rn(rj, s)));  // q * cos + rot * sin, .to(bf16)
    }
}

// ---- N5: vision rotary table -----------------------------------------------------------------------
__global__ void vision_rope_table_kernel(float* __restrict__ out, int rows, int dim, float base, float inv_dim) {
    const int half = dim / 2;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(rows) * half) return;
    const int r = static_cast<int>(i / half);
    const int j = static_cast<int>(i % half);
    const float e = __fmul_rn(static_cast<float>(2 * j), inv_dim);  // arange(0, dim, 2) / dim
    const float p = ::powf(base, e);                               // theta ** e
    const float inv = __fmul_rn(__fdiv_rn(1.0f, p), 1.0f);         // reciprocal() * 1.0
    const float f = __fmul_rn(static_cast<float>(r), inv);         // outer(arange(rows), inv_freq)
    out[static_cast<int64_t>(r) * dim + j] = ::cosf(f);
    out[static_cast<int64_t>(r) * dim + half + j] = ::sinf(f);
}

// Per-device sink for the mean / rstd stores of N1 (2 * rows floats, grow-only, never read). Concurrent
// launches on different streams may overwrite each other's values there; nothing reads them.
std::mutex g_stats_mutex;
std::map<int, std::pair<float*, int64_t>> g_stats;

int stats_scratch(int64_t rows, float** out, char* info, int len) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return fail("layer_norm_bf16: cudaGetDevice failed", info, len);
    std::lock_guard<std::mutex> lock(g_stats_mutex);
    auto& slot = g_stats[device];
    if (slot.second < rows) {
        const int64_t want = rows > 16384 ? rows : 16384;
        float* p = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&p), static_cast<size_t>(want) * 2 * sizeof(float)) != cudaSuccess)
            return fail("layer_norm_bf16: cudaMalloc of the mean / rstd sink failed", info, len);
        if (slot.first) cudaFree(slot.first);  // synchronous; only when a larger row count first appears
        slot = {p, want};
    }
    *out = slot.first;
    return 0;
}

}  // namespace

extern "C" {

// N1. ATen takes the vectorized kernel only when N % 4 == 0, N <= 2^24 and X, Y, gamma, beta are all
// 8-byte aligned (vec_size * sizeof(bf16)); any other shape would run RowwiseMoments + LayerNormForward
// (a different reduction order), which is not replicated, so it is refused here. gamma and beta are
// required (the vision LayerNorms have both; the other branches exist only to keep the SASS identical). Y may alias X: every
// output vector is read (pass 2) and written by the same thread after the block-wide stats barrier, so
// in-place use gives the same bits (torch itself always writes a fresh tensor).
int mxh3_aten_layer_norm_bf16(void* stream, void* y, const void* x, const void* gamma, const void* beta, int64_t rows,
                              int64_t n, float eps, char* info, int len) {
    const uintptr_t mis = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                          reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(beta);
    if (!x || !y || !gamma || !beta) return fail("layer_norm_bf16: x, y, gamma and beta are required", info, len);
    if (rows <= 0 || rows > 2147483647LL) return fail("layer_norm_bf16: rows out of range", info, len);
    if (n <= 0 || n % kVec != 0 || n > (1LL << 24) || mis % (kVec * sizeof(__nv_bfloat16)) != 0)
        return fail("layer_norm_bf16: not ATen's vectorized path (needs N % 4 == 0, N <= 2^24, 8-byte aligned)", info,
                    len);
    float* stats = nullptr;
    if (stats_scratch(rows, &stats, info, len) != 0) return 1;
    const dim3 threads(32, 128 / 32, 1);  // warp_size, num_threads() / warp_size
    const int nshared = threads.y > 1 ? threads.y * 3 / 2 * static_cast<int>(sizeof(float)) : 0;
    layer_norm_bf16_kernel<<<static_cast<unsigned>(rows), threads, nshared, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int>(n), eps, static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(gamma),
        static_cast<const __nv_bfloat16*>(beta), stats, stats + rows, static_cast<__nv_bfloat16*>(y));
    return report(cudaGetLastError(), "layer_norm_bf16", info, len);
}

// N2 / N3: elementwise on contiguous bf16 [n]; out may alias x.
int mxh3_aten_gelu_tanh_bf16(void* stream, void* out, const void* x, int64_t n, char* info, int len) {
    if (n <= 0) return 0;
    gelu_tanh_bf16_kernel<<<grid_for(n, 256) < 65535u * 16 ? grid_for(n, 256) : 65535u * 16, 256, 0,
                            static_cast<cudaStream_t>(stream)>>>(static_cast<__nv_bfloat16*>(out),
                                                                 static_cast<const __nv_bfloat16*>(x), n);
    return report(cudaGetLastError(), "gelu_tanh_bf16", info, len);
}

int mxh3_aten_gelu_erf_bf16(void* stream, void* out, const void* x, int64_t n, char* info, int len) {
    if (n <= 0) return 0;
    gelu_erf_bf16_kernel<<<grid_for(n, 256) < 65535u * 16 ? grid_for(n, 256) : 65535u * 16, 256, 0,
                           static_cast<cudaStream_t>(stream)>>>(static_cast<__nv_bfloat16*>(out),
                                                                static_cast<const __nv_bfloat16*>(x), n);
    return report(cudaGetLastError(), "gelu_erf_bf16", info, len);
}

// N4. d must be even; x_row_stride >= heads * d; out must not overlap x.
int mxh3_aten_vision_rotary_bf16(void* stream, void* out, const void* x, int64_t x_row_stride, const void* cos_t,
                                 const void* sin_t, int64_t tokens, int heads, int d, char* info, int len) {
    if (tokens < 0 || heads <= 0 || d <= 0 || d % 2 != 0 || x_row_stride < static_cast<int64_t>(heads) * d)
        return fail("vision_rotary_bf16: bad shape (d even, row stride >= heads * d)", info, len);
    const char* o0 = static_cast<const char*>(out);
    const char* o1 = o0 + tokens * heads * d * 2;
    const char* x0 = static_cast<const char*>(x);
    const char* x1 = x0 + (tokens > 0 ? ((tokens - 1) * x_row_stride + static_cast<int64_t>(heads) * d) * 2 : 0);
    if (tokens > 0 && o0 < x1 && x0 < o1) return fail("vision_rotary_bf16: out overlaps x", info, len);
    if (tokens == 0) return 0;
    const int64_t total = tokens * heads * d;
    const unsigned g = grid_for(total, 256);
    vision_rotary_bf16_kernel<<<g < 65535u * 16 ? g : 65535u * 16, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x), x_row_stride,
        static_cast<const float*>(cos_t), static_cast<const float*>(sin_t), tokens, heads, d);
    return report(cudaGetLastError(), "vision_rotary_bf16", info, len);
}

// N5. out [rows, dim] f32; dim even.
int mxh3_aten_vision_rope_table(void* stream, void* out, int rows, int dim, float base, char* info, int len) {
    if (rows <= 0 || dim <= 0 || dim % 2 != 0) return fail("vision_rope_table: bad shape", info, len);
    // BinaryDivTrueKernel.cu: inv_b = static_cast<opmath_t>(high_prec_t(1.0) / scalar_value<double>)
    const float inv_dim = static_cast<float>(1.0 / static_cast<double>(dim));
    const int64_t total = static_cast<int64_t>(rows) * (dim / 2);
    vision_rope_table_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), rows, dim, base, inv_dim);
    return report(cudaGetLastError(), "vision_rope_table", info, len);
}

}  // extern "C"
