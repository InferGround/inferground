// R1 S3b: the PyTorch ATen kernels of the MiniMax-H3 decode (audio VAE, video VAE, frame output),
// written to the ATen source semantics of torch 2.14.1 (git 5c48869; snapshot with licence in
// vendor/pytorch-5c4886908584/, BSD-3-Clause). Six kernel bodies, only the ops
// and dtypes the decode uses, no fast-math (this TU is built with the S3a precise flags). The
// snakebeta kernel is NOT here: it is NNC's generated source, compiled with NVRTC as torch does
// (vendor/torch-2.14.1-nnc/).
//
// Per kernel body, what must match bit for bit and where it comes from:
//   weight_norm   WeightNorm.cu weight_norm_fwd_first_dim_kernel<float, float>: block 256, one block
//                 per row, thread_sum += v*v (fma), reduce_block_into_lanes(lanes = 1) (shared tree
//                 down to 64, then x[tid] + x[tid+32] and warp shfl_down 16..1), sqrtf, rnorm =
//                 1.f / norm, w = (g * v) * rnorm.
//   pad1d         ReplicationPadding.cu replication_pad_forward_kernel1d: pure data movement.
//   depthwise     DepthwiseConv2d.cu conv_depthwise2d_forward_kernel_generic<float> with H = 1, no
//                 bias: value = 0; value += w[k] * x[...] over k in order (fma).
//   elementwise   ufunc add (a + alpha * b, alpha = 1), mul, CPU-scalar div as multiplication by the
//                 float reciprocal (BinaryDivTrueKernel.cu), clamp (TensorCompare.cu,
//                 launch_clamp_scalar MinMax), exp (UnaryOpsKernel.cu, std::exp(float)), casts,
//                 cos / sin (UnaryOpsKernel.cu ::cos / ::sin on float, then the fp16 cast) for the
//                 ViT RoPE table, strided copies (copy_ / contiguous(): data movement only), and the
//                 spatial tile blend of klvae (mul / rsub / mul / add_ per element, fused into one pass
//                 with the same four rounded ops and the reciprocal-first weight).
//   layer_norm    layer_norm_kernel.cu vectorized_layer_norm_kernel<float, float, rms = false>:
//                 block (32, 4) (num_threads() = 128), vec 4, Welford with a * (1.f / b) updates,
//                 warp and shared-memory Welford combines, sigma2 / N, rsqrt(sigma2 + eps),
//                 y = gamma * (rstd * (x - mean)) + beta.
// English-only code.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) return 0;
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

int grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return static_cast<int>(blocks < 65535 * 16 ? (blocks > 0 ? blocks : 1) : 65535 * 16);
}

// ---- weight_norm (dim 0) ---------------------------------------------------------------------
constexpr int kWnBlock = 256;  // WeightNorm.cu: #define BLOCK 256

__device__ __forceinline__ void reduce_block_into_lanes_1(float* x, float val) {
    const int tid = threadIdx.x;
    const int block = blockDim.x;  // 256
    x[tid] = val;
    __syncthreads();
#pragma unroll
    for (int i = (block >> 1); i >= 64; i >>= 1) {
        if (tid < i) x[tid] = x[tid] + x[tid + i];
        __syncthreads();
    }
    if (tid < 32) {
        float final = x[tid] + x[tid + 32];
#pragma unroll
        for (int i = 16; i >= 1; i >>= 1) final = final + __shfl_down_sync(0xffffffffu, final, i, 32);
        if (tid < 1) x[tid] = final;
    }
    __syncthreads();
}

__global__ void weight_norm_first_dim_kernel(float* __restrict__ w, const float* __restrict__ v,
                                             const float* __restrict__ g, int row_size) {
    extern __shared__ float s[];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int stride = blockDim.x;
    const int row_start = row * row_size;
    float thread_sum = 0.f;
    for (int i = tid; i < row_size; i += stride) {
        const float val = v[i + row_start];
        thread_sum += val * val;
    }
    reduce_block_into_lanes_1(s, thread_sum);
    float result = s[0];
    result = sqrtf(result);
    const float g_this_row = g[row];
    const float rnorm = 1.f / result;
    for (int i = tid; i < row_size; i += stride) {
        const float val = v[i + row_start];
        w[i + row_start] = g_this_row * val * rnorm;
    }
}

// ---- replication_pad1d -------------------------------------------------------------------------
__global__ void replication_pad1d_kernel(float* __restrict__ out, const float* __restrict__ in, int64_t planes,
                                         int64_t in_len, int64_t in_stride, int64_t out_len, int pad_l) {
    const int64_t total = planes * out_len;
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < total;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t plane = e / out_len, ox = e - plane * out_len;
        const int64_t i_start = pad_l < 0 ? -pad_l : 0, o_start = pad_l > 0 ? pad_l : 0;
        int64_t ix = ox < pad_l ? pad_l : ox;
        if (ix > in_len + pad_l - 1) ix = in_len + pad_l - 1;
        ix = ix - o_start + i_start;
        out[e] = in[plane * in_stride + ix];
    }
}

// ---- depthwise conv1d forward (generic kernel, H = 1, no padding, no bias) -----------------------
__global__ void depthwise_conv1d_kernel(float* __restrict__ out, const float* __restrict__ in,
                                        const float* __restrict__ wt, int64_t total, int channels, int in_w, int out_w,
                                        int k, int stride) {
    for (int64_t li = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; li < total;
         li += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t t1 = li / out_w;
        const int w = static_cast<int>(li - t1 * out_w);
        const int64_t t2 = t1 / channels;
        const int c = static_cast<int>(t1 - t2 * channels);
        const int64_t n = t2;
        int kmin = 0, kmax = k;
        const int w_in_min = w * stride;  // padWidth = 0
        const int w_in_max = w_in_min + (k - 1) - in_w + 1;
        if (w_in_max >= 0) kmax = k - w_in_max;  // dilation 1
        float value = 0.f;
        const int64_t offset0 = (n * channels + c) * static_cast<int64_t>(in_w);
        for (int kw = kmin; kw < kmax; ++kw) {
            const int w_in = w * stride + kw;
            value += wt[c * k + kw] * in[offset0 + w_in];
        }
        out[li] = value;
    }
}

// ---- elementwise ---------------------------------------------------------------------------------
// y[p, c, l] = x[p, c, l] + b[c] over [n, c, l] (bias add, ufunc add with alpha 1)
__global__ void add_channel_kernel(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ b,
                                   int64_t total, int64_t channels, int64_t len) {
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < total;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t c = (e / len) % channels;
        y[e] = x[e] + 1.0f * b[c];
    }
}

// The half form (post_quant_conv bias add under autocast): ATen computes in opmath float and rounds once.
__global__ void add_channel_f16_kernel(__half* __restrict__ y, const __half* __restrict__ x,
                                       const __half* __restrict__ b, int64_t total, int64_t channels, int64_t len) {
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < total;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t c = (e / len) % channels;
        y[e] = __float2half_rn(__half2float(x[e]) + 1.0f * __half2float(b[c]));
    }
}

// y = x * s (mul by a CPU scalar, or a CPU-scalar division as multiplication by the reciprocal)
__global__ void mul_scalar_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n, float s) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = x[i] * s;
}

// y = a + b (same shape)
__global__ void add_kernel(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = a[i] + 1.0f * b[i];
}

// clamp_(lo, hi) (launch_clamp_scalar, MinMax)
// latents * std.view(1, C, 1, ...): ATen mul (MulFunctor a * b) broadcast over the channel axis.
__global__ void mul_channel_kernel(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ k,
                                   int64_t total, int64_t channels, int64_t len) {
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < total;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[e] = x[e] * k[(e / len) % channels];
}

// CudaVideoEncoder.write: (frames * 255).clamp_(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous().
// mul by the CPU scalar 255 (float), clamp_scalar (NaN passes), float -> uint8 (truncation; c10 converts
// through int64), then the [3, t, H, W] -> [t, H, W, 3] copy. `x` is read through element strides.
__global__ void frames_u8_kernel(uint8_t* __restrict__ out, const float* __restrict__ x, int64_t t, int64_t h,
                                 int64_t w, int64_t cs, int64_t ts, int64_t hs) {
    const int64_t n = t * h * w * 3;
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t c = e % 3, px = (e / 3) % w, py = (e / (3 * w)) % h, f = e / (3 * w * h);
        float v = x[c * cs + f * ts + py * hs + px] * 255.0f;
        if (!isnan(v)) {
            v = (v < 0.0f) ? 0.0f : v;
            v = (255.0f < v) ? 255.0f : v;
        }
        out[e] = static_cast<uint8_t>(static_cast<int64_t>(v));
    }
}

__global__ void clamp_kernel(float* __restrict__ x, int64_t n, float lo, float hi) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float v = x[i];
        if (isnan(v)) continue;
        const float r = (v < lo) ? lo : v;
        x[i] = (hi < r) ? hi : r;
    }
}

__global__ void exp_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = ::expf(x[i]);
}

__global__ void cast_f32_f16_kernel(__half* __restrict__ y, const float* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}

// out[r, j] = half(cos(a[r, j])), out[r, half + j] = half(sin(a[r, j])): the fp32 torch.cos / torch.sin of the
// rotary angles followed by .to(fp16), laid out as SGLang's compact NeoX cache [cos_half | sin_half].
__global__ void cos_sin_f16_kernel(__half* __restrict__ out, const float* __restrict__ a, int64_t rows, int64_t half) {
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < rows * half;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = e / half, j = e % half;
        out[r * 2 * half + j] = __float2half_rn(::cos(a[e]));
        out[r * 2 * half + half + j] = __float2half_rn(::sin(a[e]));
    }
}

constexpr int kMaxDims = 8;
struct Strides8 {
    int64_t size[kMaxDims];
    int64_t stride[kMaxDims];
};

// dst (contiguous, shape `g.size`) = src read through `g.stride` (elements): x.permute(...).contiguous().
__global__ void permute_copy_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int ndim, int64_t n,
                                        Strides8 g) {
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int64_t rest = e, off = 0;
        for (int d = ndim - 1; d >= 0; --d) {
            off += (rest % g.size[d]) * g.stride[d];
            rest /= g.size[d];
        }
        dst[e] = src[off];
    }
}

// klvae._assemble_tiles (KL:302-340) with klvae.blend (KL:259-294) as ATen evaluates it: weight =
// positions / extent on the device with a Python-int divisor = k * (1.f / n) (BinaryDivTrueKernel.cu,
// CPU-scalar reciprocal rounded first), 1 - weight (rsub), a * (1 - w) and b * w (mul), then add_: each op
// rounded once. Tile (i, j) is first blended with the ORIGINAL upper tile rows[i-1][j] over its first
// yov[i-1] rows, then with the ORIGINAL left tile rows[i][j-1] over its first xov[j-1] columns, then
// cropped and copied to (y0[i], x0[j]). One thread per output element; tiles are addressed by slot.
constexpr int kMaxTileAxis = 12;  // R3 G2 A2: fl2va canvases need up to 11 tiles per axis
struct TileGrid {
    int rows, cols, tile_h, tile_w, out_h, out_w;
    int y0[kMaxTileAxis], x0[kMaxTileAxis];
    int yov[kMaxTileAxis], xov[kMaxTileAxis];
    int64_t slot[kMaxTileAxis * kMaxTileAxis];
    int64_t planes;
};

__device__ __forceinline__ float blend_rn(float a, float b, int k, int n) {
    const float w = __fmul_rn(static_cast<float>(k), __frcp_rn(static_cast<float>(n)));
    return __fadd_rn(__fmul_rn(a, __fsub_rn(1.f, w)), __fmul_rn(b, w));
}

__global__ void tile_assemble_f32_kernel(float* __restrict__ out, const float* __restrict__ tiles, TileGrid g) {
    const int64_t n = g.planes * g.out_h * g.out_w;
    const int64_t plane = static_cast<int64_t>(g.tile_h) * g.tile_w;
    for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(e % g.out_w);
        const int64_t r = e / g.out_w;
        const int y = static_cast<int>(r % g.out_h);
        const int64_t pl = r / g.out_h;
        int i = 0, j = 0;
        while (i + 1 < g.rows && g.y0[i + 1] <= y) ++i;
        while (j + 1 < g.cols && g.x0[j + 1] <= x) ++j;
        const int ty = y - g.y0[i], tx = x - g.x0[j];
        const float* t = tiles + g.slot[i * g.cols + j] + pl * plane;
        float v = t[static_cast<int64_t>(ty) * g.tile_w + tx];
        if (i > 0) {
            const int ey = min(g.yov[i - 1], g.tile_h);
            if (ty < ey) {
                const float* u = tiles + g.slot[(i - 1) * g.cols + j] + pl * plane;
                v = blend_rn(u[static_cast<int64_t>(g.tile_h - ey + ty) * g.tile_w + tx], v, ty, ey);
            }
        }
        if (j > 0) {
            const int ex = min(g.xov[j - 1], g.tile_w);
            if (tx < ex) {
                const float* l = tiles + g.slot[i * g.cols + j - 1] + pl * plane;
                v = blend_rn(l[static_cast<int64_t>(ty) * g.tile_w + g.tile_w - ex + tx], v, tx, ex);
            }
        }
        out[e] = v;
    }
}

__global__ void cast_f16_f32_kernel(float* __restrict__ y, const __half* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        y[i] = __half2float(x[i]);
}

// ---- layer_norm (float, vectorized path, Welford) -------------------------------------------------
constexpr int kVec = 4;

struct alignas(sizeof(float) * kVec) F32x4 {
    float val[kVec];
};

struct Welford {
    float mean, sigma2, count;
};

__device__ __forceinline__ Welford welford_online(float val, Welford cur) {
    const float delta = val - cur.mean;
    const float new_count = cur.count + 1.f;
    const float new_mean = cur.mean + delta * (1.0f / new_count);
    return {new_mean, cur.sigma2 + delta * (val - new_mean), new_count};
}

// cuWelfordCombine(dataB, dataA): called as combine(wd, wdB) -> dataB = wd, dataA = wdB
__device__ __forceinline__ Welford welford_combine(Welford data_b, Welford data_a) {
    const float delta = data_b.mean - data_a.mean;
    const float count = data_a.count + data_b.count;
    float mean, sigma2;
    if (count > 0.f) {
        const float coef = 1.0f / count;
        const float n_a = data_a.count * coef;
        const float n_b = data_b.count * coef;
        mean = n_a * data_a.mean + n_b * data_b.mean;
        sigma2 = data_a.sigma2 + data_b.sigma2 + delta * delta * data_a.count * n_b;
    } else {
        mean = 0.f;
        sigma2 = 0.f;
    }
    return {mean, sigma2, count};
}

__global__ void layer_norm_f32_kernel(int n, float eps, const float* __restrict__ x, const float* gamma,
                                      const float* beta, float* y) {
    extern __shared__ float s_data[];
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(n);
    const F32x4* x_vec = reinterpret_cast<const F32x4*>(x + row_offset);
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec = n / kVec;
    Welford wd{0.f, 0.f, 0.f};
    for (int i = thrx; i < n_vec; i += numx) {
        const F32x4 data = x_vec[i];
#pragma unroll
        for (int ii = 0; ii < kVec; ii++) wd = welford_online(data.val[ii], wd);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const Welford wd_b{__shfl_down_sync(0xffffffffu, wd.mean, offset, 32),
                           __shfl_down_sync(0xffffffffu, wd.sigma2, offset, 32),
                           __shfl_down_sync(0xffffffffu, wd.count, offset, 32)};
        wd = welford_combine(wd, wd_b);
    }
    float mean, sigma2;
    if (blockDim.y > 1) {
        float* meansigmabuf = s_data;
        float* countbuf = s_data + blockDim.y;
        for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
            if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
                const int wrt_y = threadIdx.y - offset;
                meansigmabuf[2 * wrt_y] = wd.mean;
                meansigmabuf[2 * wrt_y + 1] = wd.sigma2;
                countbuf[wrt_y] = wd.count;
            }
            __syncthreads();
            if (threadIdx.x == 0 && threadIdx.y < offset) {
                const Welford wd_b{meansigmabuf[2 * threadIdx.y], meansigmabuf[2 * threadIdx.y + 1],
                                   countbuf[threadIdx.y]};
                wd = welford_combine(wd, wd_b);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            meansigmabuf[0] = wd.mean;
            meansigmabuf[1] = wd.sigma2 / float(n);
        }
        __syncthreads();
        mean = meansigmabuf[0];
        sigma2 = meansigmabuf[1];
    } else {
        mean = __shfl_sync(0xffffffffu, wd.mean, 0, 32);
        sigma2 = __shfl_sync(0xffffffffu, wd.sigma2, 0, 32) / float(n);
    }
    const float rstd_val = rsqrtf(sigma2 + eps);
    const F32x4* gamma_vec = reinterpret_cast<const F32x4*>(gamma);
    const F32x4* beta_vec = reinterpret_cast<const F32x4*>(beta);
    F32x4* y_vec = reinterpret_cast<F32x4*>(y + row_offset);
    for (int i = thrx; i < n_vec; i += numx) {
        const F32x4 data = x_vec[i];
        F32x4 out;
#pragma unroll
        for (int ii = 0; ii < kVec; ii++) {
            if (gamma_vec != nullptr && beta_vec != nullptr)
                out.val[ii] = gamma_vec[i].val[ii] * (rstd_val * (data.val[ii] - mean)) + beta_vec[i].val[ii];
            else if (gamma_vec != nullptr)
                out.val[ii] = gamma_vec[i].val[ii] * (rstd_val * (data.val[ii] - mean));
            else if (beta_vec != nullptr)
                out.val[ii] = (rstd_val * (data.val[ii] - mean)) + beta_vec[i].val[ii];
            else
                out.val[ii] = rstd_val * (data.val[ii] - mean);
        }
        y_vec[i] = out;
    }
}

}  // namespace

extern "C" {

int mxh3_dec_weight_norm_f32(void* stream, void* w, const void* v, const void* g, int64_t rows, int64_t row_size,
                             char* info, int len) {
    weight_norm_first_dim_kernel<<<static_cast<unsigned>(rows), kWnBlock, kWnBlock * sizeof(float),
                                   static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(w), static_cast<const float*>(v), static_cast<const float*>(g), static_cast<int>(row_size));
    return report(cudaGetLastError(), "weight_norm", info, len);
}

int mxh3_dec_replication_pad1d_f32(void* stream, void* out, const void* in, int64_t planes, int64_t in_len,
                                   int64_t in_stride, int pad_l, int pad_r, char* info, int len) {
    const int64_t out_len = in_len + pad_l + pad_r;
    replication_pad1d_kernel<<<grid_for(planes * out_len, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(in), planes, in_len, in_stride, out_len, pad_l);
    return report(cudaGetLastError(), "replication_pad1d", info, len);
}

int mxh3_dec_depthwise_conv1d_f32(void* stream, void* out, const void* in, const void* w, int64_t batch,
                                  int64_t channels, int64_t in_w, int64_t k, int64_t stride, char* info, int len) {
    const int64_t out_w = (in_w - k) / stride + 1;
    const int64_t total = batch * channels * out_w;
    depthwise_conv1d_kernel<<<grid_for(total, 512), 512, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(in), static_cast<const float*>(w), total,
        static_cast<int>(channels), static_cast<int>(in_w), static_cast<int>(out_w), static_cast<int>(k),
        static_cast<int>(stride));
    return report(cudaGetLastError(), "depthwise_conv1d", info, len);
}

int mxh3_dec_add_channel_f32(void* stream, void* y, const void* x, const void* b, int64_t total, int64_t channels,
                             int64_t len_, char* info, int len) {
    add_channel_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), static_cast<const float*>(b), total, channels, len_);
    return report(cudaGetLastError(), "add_channel", info, len);
}

int mxh3_dec_mul_channel_f32(void* stream, void* y, const void* x, const void* k, int64_t total, int64_t channels,
                             int64_t len, char* info, int len_info) {
    mul_channel_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), static_cast<const float*>(k), total, channels, len);
    return report(cudaGetLastError(), "mul_channel", info, len_info);
}

// x: [3, t, h, w] f32 read through strides (cs, ts, hs, 1) -> out [t, h, w, 3] u8 contiguous.
int mxh3_dec_frames_u8(void* stream, void* out, const void* x, int64_t t, int64_t h, int64_t w, int64_t cs, int64_t ts,
                       int64_t hs, char* info, int len) {
    frames_u8_kernel<<<grid_for(t * h * w * 3, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(out), static_cast<const float*>(x), t, h, w, cs, ts, hs);
    return report(cudaGetLastError(), "frames_u8", info, len);
}

int mxh3_dec_add_channel_f16(void* stream, void* y, const void* x, const void* b, int64_t total, int64_t channels,
                             int64_t len_, char* info, int len) {
    add_channel_f16_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(y), static_cast<const __half*>(x), static_cast<const __half*>(b), total, channels, len_);
    return report(cudaGetLastError(), "add_channel_f16", info, len);
}

int mxh3_dec_mul_scalar_f32(void* stream, void* y, const void* x, int64_t n, float s, char* info, int len) {
    mul_scalar_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n, s);
    return report(cudaGetLastError(), "mul_scalar", info, len);
}

int mxh3_dec_add_f32(void* stream, void* y, const void* a, const void* b, int64_t n, char* info, int len) {
    add_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(a), static_cast<const float*>(b), n);
    return report(cudaGetLastError(), "add", info, len);
}

int mxh3_dec_clamp_f32(void* stream, void* x, int64_t n, float lo, float hi, char* info, int len) {
    clamp_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<float*>(x), n, lo, hi);
    return report(cudaGetLastError(), "clamp", info, len);
}

int mxh3_dec_exp_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    exp_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "exp", info, len);
}

int mxh3_dec_cast_f32_f16(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    cast_f32_f16_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "cast_f32_f16", info, len);
}

int mxh3_dec_cast_f16_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    cast_f16_f32_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const __half*>(x), n);
    return report(cudaGetLastError(), "cast_f16_f32", info, len);
}

int mxh3_dec_cos_sin_f16(void* stream, void* out, const void* angles, int64_t rows, int64_t half, char* info, int len) {
    cos_sin_f16_kernel<<<grid_for(rows * half, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(out), static_cast<const float*>(angles), rows, half);
    return report(cudaGetLastError(), "cos_sin_f16", info, len);
}

int mxh3_dec_permute_copy_f32(void* stream, void* dst, const void* src, int ndim, const int64_t* sizes,
                              const int64_t* strides, char* info, int len) {
    if (ndim < 1 || ndim > kMaxDims) {
        if (info && len > 0) snprintf(info, static_cast<size_t>(len), "permute_copy: ndim %d not in 1..8", ndim);
        return 1;
    }
    Strides8 g{};
    int64_t n = 1;
    for (int d = 0; d < ndim; ++d) {
        g.size[d] = sizes[d];
        g.stride[d] = strides[d];
        n *= sizes[d];
    }
    permute_copy_f32_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(dst), static_cast<const float*>(src), ndim, n, g);
    return report(cudaGetLastError(), "permute_copy", info, len);
}

// Spatial tile assembly (see tile_assemble_f32_kernel). y0 / x0: tile starts (= output offsets),
// yov / xov: overlap after tile i (rows - 1 / cols - 1 entries), slot: element offset of tile
// i * cols + j in `tiles` (each tile [planes, tile_h, tile_w] contiguous). out: [planes, out_h, out_w].
int mxh3_dec_tile_assemble_f32(void* stream, void* out, const void* tiles, int rows, int cols, int tile_h, int tile_w,
                               const int* y0, const int* x0, const int* yov, const int* xov, const int64_t* slot,
                               int64_t planes, char* info, int len) {
    auto fail = [&](const char* what) {
        if (info && len > 0) snprintf(info, static_cast<size_t>(len), "tile_assemble: %s", what);
        return 1;
    };
    if (rows < 1 || cols < 1 || rows > kMaxTileAxis || cols > kMaxTileAxis) return fail("grid outside 1..12");
    TileGrid g{};
    g.rows = rows;
    g.cols = cols;
    g.tile_h = tile_h;
    g.tile_w = tile_w;
    g.planes = planes;
    for (int i = 0; i < rows; ++i) {
        g.y0[i] = y0[i];
        if (i + 1 < rows) {
            g.yov[i] = yov[i];
            if (y0[i + 1] != y0[i] + tile_h - yov[i]) return fail("row starts and overlaps disagree");
        }
    }
    for (int j = 0; j < cols; ++j) {
        g.x0[j] = x0[j];
        if (j + 1 < cols) {
            g.xov[j] = xov[j];
            if (x0[j + 1] != x0[j] + tile_w - xov[j]) return fail("column starts and overlaps disagree");
        }
    }
    if (y0[0] != 0 || x0[0] != 0) return fail("first tile must start at 0");
    for (int k = 0; k < rows * cols; ++k) g.slot[k] = slot[k];
    g.out_h = y0[rows - 1] + tile_h;
    g.out_w = x0[cols - 1] + tile_w;
    tile_assemble_f32_kernel<<<grid_for(planes * g.out_h * g.out_w, 256), 256, 0,
                               static_cast<cudaStream_t>(stream)>>>(static_cast<float*>(out),
                                                                    static_cast<const float*>(tiles), g);
    return report(cudaGetLastError(), "tile_assemble", info, len);
}

// gamma / beta may be null. Needs n % 4 == 0 and 16-byte aligned rows (ATen's vectorized path).
int mxh3_dec_layer_norm_f32(void* stream, void* y, const void* x, const void* gamma, const void* beta, int64_t rows,
                            int64_t n, float eps, char* info, int len) {
    const uintptr_t mis = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                          reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(beta);
    if (n % kVec != 0 || mis % (kVec * sizeof(float)) != 0) {
        if (info && len > 0) snprintf(info, static_cast<size_t>(len), "layer_norm: needs N %% 4 == 0, 16-byte rows");
        return 1;
    }
    const dim3 threads(32, 128 / 32, 1);  // warp_size, num_threads() / warp_size
    const int nshared = threads.y * 3 / 2 * static_cast<int>(sizeof(float));
    layer_norm_f32_kernel<<<static_cast<unsigned>(rows), threads, nshared, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int>(n), eps, static_cast<const float*>(x), static_cast<const float*>(gamma),
        static_cast<const float*>(beta), static_cast<float*>(y));
    return report(cudaGetLastError(), "layer_norm", info, len);
}

}  // extern "C"

// R1 S4: CUDA runtime helpers for the MP4 hand-over as CudaVideoEncoder does it (no kernels): a
// pinned staging buffer, a side copy stream that waits on an event recorded after the uint8
// conversion, an async device-to-host copy, and a stream synchronize.
extern "C" {

int mxh3_rt_set_device(int device, char* info, int len) {
    return report(cudaSetDevice(device), "cudaSetDevice", info, len);
}

int mxh3_rt_host_alloc(void** out, int64_t bytes, char* info, int len) {
    *out = nullptr;
    return report(cudaHostAlloc(out, static_cast<size_t>(bytes), cudaHostAllocDefault), "cudaHostAlloc", info, len);
}

void mxh3_rt_host_free(void* p) {
    if (p) cudaFreeHost(p);
}

// The staging form of SGLang's CudaVideoEncoder (_CudaMemfdVideoBuffer): memory the caller mapped itself (a memfd,
// MAP_SHARED), page-locked in place with cudaHostRegister, flags 0.
int mxh3_rt_host_register(void* p, int64_t bytes, char* info, int len) {
    return report(cudaHostRegister(p, static_cast<size_t>(bytes), cudaHostRegisterDefault), "cudaHostRegister",
                  info, len);
}

void mxh3_rt_host_unregister(void* p) {
    if (p) cudaHostUnregister(p);
}

int mxh3_rt_stream_create(void** out, char* info, int len) {
    cudaStream_t s = nullptr;
    const int rc = report(cudaStreamCreate(&s), "cudaStreamCreate", info, len);
    *out = s;
    return rc;
}

void mxh3_rt_stream_destroy(void* s) {
    if (s) cudaStreamDestroy(static_cast<cudaStream_t>(s));
}

int mxh3_rt_event_record(void* stream, void** out, char* info, int len) {
    cudaEvent_t e = nullptr;
    *out = nullptr;
    if (report(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate", info, len)) return 1;
    *out = e;
    return report(cudaEventRecord(e, static_cast<cudaStream_t>(stream)), "cudaEventRecord", info, len);
}

// R4: an event created once and recorded many times (timing disabled), for a fixed cross-stream schedule.
int mxh3_rt_event_create(void** out, char* info, int len) {
    cudaEvent_t e = nullptr;
    *out = nullptr;
    if (report(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate", info, len)) return 1;
    *out = e;
    return 0;
}

// R4 (diagnostics): an event that keeps a timestamp, for cudaEventElapsedTime between two of them.
int mxh3_rt_event_create_timed(void** out, char* info, int len) {
    cudaEvent_t e = nullptr;
    *out = nullptr;
    if (report(cudaEventCreateWithFlags(&e, cudaEventDefault), "cudaEventCreate", info, len)) return 1;
    *out = e;
    return 0;
}

// R4 (diagnostics): milliseconds from `start` to `end` (both timed, both completed).
int mxh3_rt_event_elapsed(void* start, void* end, float* ms, char* info, int len) {
    return report(cudaEventElapsedTime(ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(end)),
                  "cudaEventElapsedTime", info, len);
}

int mxh3_rt_event_record_on(void* e, void* stream, char* info, int len) {
    return report(cudaEventRecord(static_cast<cudaEvent_t>(e), static_cast<cudaStream_t>(stream)), "cudaEventRecord",
                  info, len);
}

void mxh3_rt_event_destroy(void* e) {
    if (e) cudaEventDestroy(static_cast<cudaEvent_t>(e));
}

// R3 G4: 1 = the work before the event has completed, 0 = not yet, -1 = error (cudaEventQuery, no wait).
int mxh3_rt_event_query(void* e) {
    const cudaError_t r = cudaEventQuery(static_cast<cudaEvent_t>(e));
    if (r == cudaSuccess) return 1;
    if (r == cudaErrorNotReady) {
        cudaGetLastError();  // cudaErrorNotReady is not sticky, but keep the per-thread error state clean
        return 0;
    }
    return -1;
}

// G8b M: blocks the host until the work before the event has completed (cudaEventSynchronize).
int mxh3_rt_event_sync(void* e, char* info, int len) {
    return report(cudaEventSynchronize(static_cast<cudaEvent_t>(e)), "cudaEventSynchronize", info, len);
}

int mxh3_rt_stream_wait_event(void* stream, void* event, char* info, int len) {
    return report(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0),
                  "cudaStreamWaitEvent", info, len);
}

int mxh3_rt_copy_d2h_async(void* stream, void* dst, const void* src, int64_t bytes, char* info, int len) {
    return report(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost,
                                  static_cast<cudaStream_t>(stream)), "cudaMemcpyAsync", info, len);
}

int mxh3_rt_stream_sync(void* stream, char* info, int len) {
    return report(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "cudaStreamSynchronize", info, len);
}

}  // extern "C"
