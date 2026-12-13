// R1 S3a: the PyTorch ATen kernels the MiniMax-H3 denoise loop runs outside the DiT blocks, written
// to the ATen source semantics of torch 2.14.1 (git 5c48869, snapshot with licence in
// vendor/pytorch-5c4886908584/, BSD-3-Clause). Only the ops and
// dtypes the loop uses, no fast-math. This TU is compiled on its own with nvcc's default precise
// flags (-prec-div=true -prec-sqrt=true -ftz=false -fmad=true), the flags torch itself is built with.
//
// Per op, what has to match bit for bit and where it comes from:
//   rms_norm      aten/src/ATen/native/cuda/layer_norm_kernel.cu: vectorized_layer_norm_kernel
//                 <BFloat16, float, rms_norm=true>, block (32, 4) (num_threads() = 128), vec 4, per-thread fma sum of
//                 squares, warp shfl_down tree 16..1, shared-memory tree over the 4 warps, sigma2/N,
//                 rsqrt(sigma2 + eps), y = gamma * (rstd * x) rounded to bf16.
//   casts         c10 BFloat16(float) = __float2bfloat16 (RNE) on sm >= 80; bf16 -> float exact.
//   silu          ActivationSiluKernel.cu: x / (1 + ::exp(-x)) in float.
//   time freqs    MiniMaxH3TimeEmbedder: exp(-ln(1e4) * arange(128) / 128). The Python double
//                 scalar enters the CUDA mul as float; the division by the CPU scalar 128 is a
//                 multiplication by its reciprocal (BinaryDivTrueKernel.cu), exact for 2^-7.
//   sin / cos     UnaryGeometric{Sin,Cos}Kernel.cu: ::sin / ::cos on float.
//   rope table    MiniMaxH3Rope.forward + _rope_cos_sin_cache: per_axis = pos[:, a] * inv_freq (one float
//                 mul), cat -> freqs[:, :48]; cos / sin on float (::cos / ::sin), cat, .to(bf16) (RNE).
//   add bf16      BinaryOps AddKernel (add_kernel_cuda): a + alpha * b in float (opmath) with alpha = 1, i.e.
//                 bf16(float(a) + float(b)); the token refiner's residual adds (S4a).
//   euler         denoise_loop._minimax_h3_update_target_rows_: five separate ATen ops (mul, add,
//                 mul, mul, add), each rounded to float; fused here with __f*_rn so no FMA can
//                 merge two of them (separate kernels cannot be contracted either).
//   rows          index_copy_ / index_select / cat / slice copy_: pure data movement.
// English-only code.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr int kVec = 4;  // layer_norm_kernel.cu: vec_size

struct alignas(sizeof(__nv_bfloat16) * kVec) Bf16x4 {
    __nv_bfloat16 val[kVec];
};

// vectorized_layer_norm_kernel_impl<BFloat16, float, true> with gamma, no beta.
__global__ void rms_norm_bf16_kernel(int n, float eps, const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* gamma, __nv_bfloat16* y) {
    extern __shared__ float s_data[];
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(n);
    const Bf16x4* x_vec = reinterpret_cast<const Bf16x4*>(x + row_offset);
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec = n / kVec;
    // compute_stats: cuWelfordOnlineSum<float, rms_norm> is sigma2 + val * val (contracted to fma).
    float sigma2 = 0.f;
    for (int i = thrx; i < n_vec; i += numx) {
        Bf16x4 data = x_vec[i];
#pragma unroll
        for (int ii = 0; ii < kVec; ii++) {
            const float v = __bfloat162float(data.val[ii]);
            sigma2 = fmaf(v, v, sigma2);
        }
    }
    // intra-warp: cuWelfordCombine<rms_norm>(wd, wdB) = wd.sigma2 + wdB.sigma2
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float b = __shfl_down_sync(0xffffffffu, sigma2, offset, 32);
        sigma2 = sigma2 + b;
    }
    float* meansigmabuf = s_data;
    if (blockDim.y > 1) {
        for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
            if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
                const int wrt_y = threadIdx.y - offset;
                meansigmabuf[2 * wrt_y] = 0.f;
                meansigmabuf[2 * wrt_y + 1] = sigma2;
            }
            __syncthreads();
            if (threadIdx.x == 0 && threadIdx.y < offset) {
                sigma2 = sigma2 + meansigmabuf[2 * threadIdx.y + 1];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            meansigmabuf[0] = 0.f;
            meansigmabuf[1] = sigma2 / float(n);
        }
        __syncthreads();
        sigma2 = meansigmabuf[1];
    } else {
        sigma2 = __shfl_sync(0xffffffffu, sigma2, 0, 32) / float(n);
    }
    const float rstd_val = rsqrtf(sigma2 + eps);
    const Bf16x4* gamma_vec = reinterpret_cast<const Bf16x4*>(gamma);
    Bf16x4* y_vec = reinterpret_cast<Bf16x4*>(y + row_offset);
    for (int i = thrx; i < n_vec; i += numx) {
        Bf16x4 data = x_vec[i];
        Bf16x4 out;
#pragma unroll
        for (int ii = 0; ii < kVec; ii++) {
            const float g = __bfloat162float(gamma_vec[i].val[ii]);
            out.val[ii] = __float2bfloat16(g * (rstd_val * __bfloat162float(data.val[ii])));
        }
        y_vec[i] = out;
    }
}

__global__ void cast_bf16_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        dst[i] = __bfloat162float(src[i]);
}

__global__ void cast_f32_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        dst[i] = __float2bfloat16(src[i]);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + ::expf(-x)); }

// silu(x) in float; to_bf16 additionally rounds the float result (silu(...).to(bf16)).
template <bool kToBf16>
__global__ void silu_f32_kernel(const float* __restrict__ src, void* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float s = silu(src[i]);
        if constexpr (kToBf16)
            static_cast<__nv_bfloat16*>(dst)[i] = __float2bfloat16(s);
        else
            static_cast<float*>(dst)[i] = s;
    }
}

// freqs[i] = exp((i * fl32(-ln 1e4)) * 2^-7), i < half (= 128).
__global__ void time_freqs_kernel(float* __restrict__ freqs, int half, float neg_log_base, float inv_half) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < half) freqs[i] = ::expf(__fmul_rn(__fmul_rn(static_cast<float>(i), neg_log_base), inv_half));
}

// out[m, :half] = cos(t[m] * freqs), out[m, half:] = sin(t[m] * freqs)  (mul, cos, sin, cat).
__global__ void time_sincos_kernel(const float* __restrict__ t, const float* __restrict__ freqs, float* __restrict__ out,
                                   int m, int half) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (j >= half || row >= m) return;
    const float a = __fmul_rn(t[row], freqs[j]);
    out[static_cast<int64_t>(row) * 2 * half + j] = ::cosf(a);
    out[static_cast<int64_t>(row) * 2 * half + half + j] = ::sinf(a);
}

// rope_cache[0] rows: out[r, a*nf + k] = bf16(cos(pos[r, a] * inv_freq[k])), out[r, 3*nf + a*nf + k] = bf16(sin(..)),
// a < 3 axes (t, h, w), k < nf (16).
__global__ void rope_table_kernel(const float* __restrict__ pos, const float* __restrict__ inv_freq,
                                  __nv_bfloat16* __restrict__ out, int rows, int nf) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;  // 0 .. 3 * nf
    const int r = blockIdx.y;
    if (j >= 3 * nf || r >= rows) return;
    const float a = __fmul_rn(pos[static_cast<int64_t>(r) * 3 + j / nf], inv_freq[j % nf]);
    __nv_bfloat16* o = out + static_cast<int64_t>(r) * 6 * nf;
    o[j] = __float2bfloat16(::cosf(a));
    o[3 * nf + j] = __float2bfloat16(::sinf(a));
}

// out = bf16(float(a) + float(b)) elementwise (out may alias a).
__global__ void add_bf16_kernel(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16(__fadd_rn(__bfloat162float(a[i]), __bfloat162float(b[i])));
}

// _minimax_h3_update_target_rows_ with eta = 0, all float:
//   d = sigma_t * v; d = state + d; [if sigma_curr != 0: v = (1 - r) * d; state = r * state; state = state + v]
__global__ void euler_f32_kernel(float* __restrict__ state, float* __restrict__ v, int64_t n, float sigma_t,
                                 float one_minus_ratio, float ratio, int update) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float s = state[i];
        float d = __fmul_rn(sigma_t, v[i]);
        d = __fadd_rn(s, d);
        if (update) {
            const float nv = __fmul_rn(one_minus_ratio, d);
            v[i] = nv;
            state[i] = __fadd_rn(__fmul_rn(ratio, s), nv);
        }
    }
}

// dst[dst_idx[r] or r, :width] = src[src_idx[r] or r, :width]; strides in elements.
template <typename T>
__global__ void copy_rows_kernel(T* __restrict__ dst, int64_t dst_stride, const int64_t* __restrict__ dst_idx,
                                 const T* __restrict__ src, int64_t src_stride, const int64_t* __restrict__ src_idx,
                                 int64_t rows, int64_t width) {
    const int64_t total = rows * width;
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < total;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = e / width, c = e - r * width;
        const int64_t dr = dst_idx ? dst_idx[r] : r;
        const int64_t sr = src_idx ? src_idx[r] : r;
        dst[dr * dst_stride + c] = src[sr * src_stride + c];
    }
}

int grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return static_cast<int>(blocks < 65535 * 16 ? (blocks > 0 ? blocks : 1) : 65535 * 16);
}

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) return 0;
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

}  // namespace

extern "C" {

int mxh3_aten_rms_norm_bf16(void* stream, void* y, const void* x, const void* gamma, int64_t rows, int64_t n,
                            float eps, char* info, int len) {
    if (n % kVec != 0 || (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                          reinterpret_cast<uintptr_t>(gamma)) % (kVec * 2) != 0) {
        snprintf(info, static_cast<size_t>(len), "rms_norm: needs N %% 4 == 0 and 8-byte aligned rows (ATen's vectorized path)");
        return 1;
    }
    // warp_size, num_threads() / warp_size; num_threads() = C10_WARP_SIZE * 4 on CUDA (thread_constants.h)
    const dim3 threads(32, 128 / 32, 1);
    const int nshared = threads.y * 3 / 2 * static_cast<int>(sizeof(float));
    rms_norm_bf16_kernel<<<static_cast<unsigned>(rows), threads, nshared, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int>(n), eps, static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(gamma),
        static_cast<__nv_bfloat16*>(y));
    return report(cudaGetLastError(), "rms_norm", info, len);
}

int mxh3_aten_cast_bf16_f32(void* stream, void* dst, const void* src, int64_t n, char* info, int len) {
    cast_bf16_f32_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src), static_cast<float*>(dst), n);
    return report(cudaGetLastError(), "cast_bf16_f32", info, len);
}

int mxh3_aten_cast_f32_bf16(void* stream, void* dst, const void* src, int64_t n, char* info, int len) {
    cast_f32_bf16_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(src), static_cast<__nv_bfloat16*>(dst), n);
    return report(cudaGetLastError(), "cast_f32_bf16", info, len);
}

int mxh3_aten_silu_f32(void* stream, void* dst, const void* src, int64_t n, int to_bf16, char* info, int len) {
    if (to_bf16)
        silu_f32_kernel<true><<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const float*>(src), dst, n);
    else
        silu_f32_kernel<false><<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const float*>(src), dst, n);
    return report(cudaGetLastError(), "silu_f32", info, len);
}

int mxh3_aten_time_freqs(void* stream, void* freqs, int half, float neg_log_base, float inv_half, char* info, int len) {
    time_freqs_kernel<<<(half + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(freqs), half, neg_log_base, inv_half);
    return report(cudaGetLastError(), "time_freqs", info, len);
}

int mxh3_aten_add_bf16(void* stream, void* out, const void* a, const void* b, int64_t n, char* info, int len) {
    add_bf16_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), n);
    return report(cudaGetLastError(), "add_bf16", info, len);
}

int mxh3_aten_rope_table(void* stream, void* out, const void* pos, const void* inv_freq, int rows, int nf, char* info,
                         int len) {
    const dim3 grid((3 * nf + 127) / 128, rows, 1);
    rope_table_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(pos), static_cast<const float*>(inv_freq), static_cast<__nv_bfloat16*>(out), rows, nf);
    return report(cudaGetLastError(), "rope_table", info, len);
}

int mxh3_aten_time_sincos(void* stream, void* out, const void* t, const void* freqs, int m, int half, char* info,
                          int len) {
    const dim3 grid((half + 127) / 128, m, 1);
    time_sincos_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(t), static_cast<const float*>(freqs), static_cast<float*>(out), m, half);
    return report(cudaGetLastError(), "time_sincos", info, len);
}

int mxh3_aten_euler_f32(void* stream, void* state, void* v, int64_t n, float sigma_t, float one_minus_ratio,
                        float ratio, int update, char* info, int len) {
    euler_f32_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(state), static_cast<float*>(v), n, sigma_t, one_minus_ratio, ratio, update);
    return report(cudaGetLastError(), "euler_f32", info, len);
}

// elem_bytes 4 (float / int32 lanes) or 2 (bf16).
int mxh3_aten_copy_rows(void* stream, int elem_bytes, void* dst, int64_t dst_stride, const void* dst_idx,
                        const void* src, int64_t src_stride, const void* src_idx, int64_t rows, int64_t width,
                        char* info, int len) {
    if (rows == 0 || width == 0) return 0;
    const int64_t total = rows * width;
    auto s = static_cast<cudaStream_t>(stream);
    auto di = static_cast<const int64_t*>(dst_idx);
    auto si = static_cast<const int64_t*>(src_idx);
    if (elem_bytes == 4)
        copy_rows_kernel<float><<<grid_for(total, 256), 256, 0, s>>>(
            static_cast<float*>(dst), dst_stride, di, static_cast<const float*>(src), src_stride, si, rows, width);
    else if (elem_bytes == 2)
        copy_rows_kernel<uint16_t><<<grid_for(total, 256), 256, 0, s>>>(
            static_cast<uint16_t*>(dst), dst_stride, di, static_cast<const uint16_t*>(src), src_stride, si, rows,
            width);
    else {
        snprintf(info, static_cast<size_t>(len), "copy_rows: elem_bytes %d", elem_bytes);
        return 1;
    }
    return report(cudaGetLastError(), "copy_rows", info, len);
}

int mxh3_aten_zero(void* stream, void* dst, int64_t bytes, char* info, int len) {
    return report(cudaMemsetAsync(dst, 0, static_cast<size_t>(bytes), static_cast<cudaStream_t>(stream)), "zero",
                  info, len);
}

}  // extern "C"
