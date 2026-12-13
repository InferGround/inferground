// R3 G8a A2: the PyTorch ATen kernels of SGLang 0.5.23's MiniMax-H3 audio-VAE ENCODER (reference audio ->
// posterior mean: encoder -> pre_block -> mean_proj, under _AudioVAEDeterminismContext: cuDNN off, TF32 off, math SDP
// only) that mxh3 had no copy of, written to the ATen source semantics of torch 2.14.1 (git 5c48869; snapshot in
// vendor/pytorch-5c4886908584/, BSD-3-Clause). Kernel bodies copied from the snapshot, only the ops and dtypes
// the encoder runs (float32). Built as a one-file nvcc build with the precise
// defaults (-prec-div=true -prec-sqrt=true -ftz=false -fmad=true), never --use_fast_math. Ops that reuse existing
// mxh3 kernels: weight_norm, layer_norm, add, mul by a channel vector, mul by a scalar, strided copies
// (h3-aten-decode.cu); addmm (cuBLASLt gemm_and_bias), the conv SGEMM and the bmm SGEMM (h3-sgl-glue.cpp); the
// T = 1 attn @ v outer product (torch's Triton kernel, h3-nnc-glue.cpp).
//
//   im2col        native/cuda/im2col.cuh im2col_kernel<float> (the slow_conv2d columns, and the dim-2 hvol2col of
//                 slow_conv_dilated2d, which is the same kernel with a dilation): pure data movement; launch as
//                 ATen (block 1024, GET_BLOCKS).
//   bias_fill     the output-initialization of both conv fallbacks: _slow_conv2d_forward's
//                 output.copy_(bias.view({-1, 1, 1})) (ConvolutionMM2d.cu:167) and slow_conv_dilated2d's per-batch,
//                 per-channel output_n.select(0, n).fill_(bias[n]) (NaiveDilatedConvolution.cu:270-273; with bias[n]
//                 a 0-dim CUDA tensor each fill_ is a copy_). Both copy bias[c] unchanged into every element of
//                 channel c (direct_copy_kernel_cuda, no arithmetic), merged into one broadcast copy (the
//                 semantics are a copy, bitwise identical).
//   add_scalar    alpha + 1e-9 of snake(): torchgen's CUDAFunctorOnSelf_add<float> on native/ufunc/add.h,
//                 self + alpha * other with the CPU scalar other = (float)1e-9 and alpha = 1.
//   reciprocal    native/cuda/UnaryFractionKernels.cu reciprocal_wrapper<float>: static_cast<float>(1) / a.
//   sin           native/cuda/UnaryGeometricSinKernel.cu (float): ::sin(a).
//   square        native/cuda/PowKernel.cu pow_tensor_scalar_kernel_impl<float, float>, exponent 2: base * base.
//   mul           native/cuda/BinaryMulKernel.cu MulFunctor<float>: a * b (GeGluMlp's mul_).
//   gelu_tanh     native/cuda/ActivationGeluKernel.cu GeluCUDAKernelImpl, GeluType::Tanh, opmath float (verbatim).
//   add_mask      attn.add_(attn_mask) of _scaled_dot_product_attention_math: CUDAFunctor_add<float>
//                 (self + alpha * other, alpha = 1) with the [L, S] mask broadcast over the batch.
//   softmax       native/cuda/PersistentSoftmax.cuh softmax_warp_forward<float, float, float, log2_elements,
//                 is_log_softmax = false, is_masked = false, 32> and dispatch_softmax_forward (block 128,
//                 warp_size = min(next_pow2, 32), WARP_BATCH 2 up to 128 elements), as host_softmax takes it for
//                 a last-dim softmax with dim_size <= 1024 (SoftMax.cu). log2_elements 0..10 (T = 1..604).
//   safe_fixup    the rest of attention.cpp _safe_softmax: masked = self.isneginf() (TensorCompare.cu,
//                 a == -inf), masked_rows = all(masked, dim, keepdim) (ReduceLogicKernel.cu, an AND over booleans),
//                 where_out(out, masked_rows, scalar 0.0, out): rows whose softmax INPUT is entirely -inf become
//                 +0.0, other rows are left as they are. No arithmetic (booleans and a select).
//   mean_heads    torch.mean(x, dim=2) on the [B, N, H, D] view of the SDPA output (native/cuda/ReduceMomentKernel.cu
//                 mean_kernel_impl<float>: MeanOps<float, float, float, float>, factor = float(num_outputs) /
//                 numel), through native/cuda/Reduce.cuh: the reduced dim is not the fastest-striding one, so
//                 setReduceConfig vectorizes along the output, each thread reduces all H inputs of its outputs
//                 (values_per_thread = H < warp_split_threshold: no block_y / global reduce), and thread_reduce_impl
//                 keeps vt0 = 4 accumulators: value_list[i] starts at ident 0 and takes inputs i, i + 4, ...
//                 (MeanOps::reduce = a + b), the tail goes to accumulators 0.., then value_list[0] =
//                 ((v0 + v1) + v2) + v3, project = a * factor. This kernel follows that per-output order exactly
//                 (stride 1 in the reduced index: step_input = 1).
//   adaptive_avg  native/cuda/AdaptiveAveragePooling.cu adaptive_average_pool<float, int> on the [planes, 1, isize]
//                 view (kH = 1): START_IND / END_IND windows, opmath sum from 0 in input order, sum / kH / kW.
// English-only code.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

// std::numeric_limits<float>::infinity() / quiet_NaN() are host constexpr functions (ATen's build passes
// --expt-relaxed-constexpr to use them in device code); the same IEEE bit patterns as device constants. Every
// accumulator type in this file is float.
__device__ __forceinline__ float kInf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float kQuietNaN() { return __int_as_float(0x7fc00000); }

namespace {

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) return 0;
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

int fail(const char* text, char* info, int len) {
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s", text);
    return 1;
}

int grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return static_cast<int>(blocks < 65535 * 16 ? (blocks > 0 ? blocks : 1) : 65535 * 16);
}

#define GRID_STRIDE(i, n)                                                                 \
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < (n); \
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)

// ---- im2col (im2col.cuh, verbatim body) --------------------------------------------------------------------------
__global__ void __launch_bounds__(1024) im2col_kernel(const int64_t n, const float* data_im, const int64_t height,
                                                      const int64_t width, const int64_t kernel_height,
                                                      const int64_t kernel_width, const int64_t pad_height,
                                                      const int64_t pad_width, const int64_t stride_height,
                                                      const int64_t stride_width, const int64_t dilation_height,
                                                      const int64_t dilation_width, const int64_t height_col,
                                                      const int64_t width_col, float* data_col) {
    // CUDA_KERNEL_LOOP_TYPE(index, n, int64_t)
    for (int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int64_t w_out = index % width_col;

        int64_t idx = index / width_col;

        int64_t h_out = idx % height_col;
        int64_t channel_in = idx / height_col;
        int64_t channel_out = channel_in * kernel_height * kernel_width;
        int64_t h_in = h_out * stride_height - pad_height;
        int64_t w_in = w_out * stride_width - pad_width;

        float* col = data_col + (channel_out * height_col + h_out) * width_col + w_out;
        const float* im = data_im + (channel_in * height + h_in) * width + w_in;

        for (int64_t i = 0; i < kernel_height; ++i) {
            for (int64_t j = 0; j < kernel_width; ++j) {
                int64_t h = h_in + i * dilation_height;
                int64_t w = w_in + j * dilation_width;
                *col = (h >= 0 && w >= 0 && h < height && w < width) ? im[i * dilation_height * width + j * dilation_width]
                                                                     : static_cast<float>(0);
                col += height_col * width_col;
            }
        }
    }
}

// ---- bias broadcast copy (conv output initialization) -------------------------------------------------------------
__global__ void bias_fill_kernel(float* __restrict__ out, const float* __restrict__ bias, int64_t total,
                                 int64_t channels, int64_t len) {
    GRID_STRIDE(e, total) { out[e] = bias[(e / len) % channels]; }
}

// ---- elementwise (one ATen functor each, not fused) ---------------------------------------------------------------
__global__ void add_scalar_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n, float other) {
    const float alpha = 1.0f;
    GRID_STRIDE(i, n) { y[i] = x[i] + alpha * other; }
}

__global__ void reciprocal_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    GRID_STRIDE(i, n) {
        const float a = x[i];
        y[i] = static_cast<float>(1) / a;
    }
}

__global__ void sin_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    GRID_STRIDE(i, n) {
        const float a = x[i];
        y[i] = ::sin(a);
    }
}

__global__ void square_kernel(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    GRID_STRIDE(i, n) {
        const float base = x[i];
        y[i] = base * base;
    }
}

__global__ void mul_kernel(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    GRID_STRIDE(i, n) { y[i] = a[i] * b[i]; }
}

__global__ void gelu_tanh_kernel(float* __restrict__ y, const float* __restrict__ xs, int64_t n) {
    GRID_STRIDE(i, n) {
        const float x = xs[i];
        using opmath_t = float;
        constexpr opmath_t kBeta = M_SQRT2 * M_2_SQRTPI * opmath_t(0.5);
        constexpr opmath_t kKappa = 0.044715;
        auto x_cube = static_cast<opmath_t>(x) * static_cast<opmath_t>(x) * static_cast<opmath_t>(x);
        auto inner = kBeta * (static_cast<opmath_t>(x) + kKappa * x_cube);
        y[i] = opmath_t(0.5) * static_cast<opmath_t>(x) * (opmath_t(1) + ::tanhf(inner));
    }
}

// attn [batch, rows, cols] += mask [rows, cols]
__global__ void add_mask_kernel(float* __restrict__ attn, const float* __restrict__ mask, int64_t total,
                                int64_t plane) {
    const float alpha = 1.0f;
    GRID_STRIDE(e, total) { attn[e] = attn[e] + alpha * mask[e % plane]; }
}

// ---- softmax (PersistentSoftmax.cuh, verbatim forward body; is_masked = false, is_log_softmax = false) -----------
template <typename T>
struct Add {
    __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct Max {
    __device__ __forceinline__ T operator()(T a, T b) const { return a < b ? b : a; }
};

template <typename acc_t, int WARP_BATCH, int WARP_SIZE, template <typename> class ReduceOp>
__device__ __forceinline__ void warp_reduce(acc_t* sum) {
    ReduceOp<acc_t> r;
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < WARP_BATCH; ++i) {
            acc_t b = __shfl_xor_sync(0xffffffffu, sum[i], offset, WARP_SIZE);  // WARP_SHFL_XOR
            sum[i] = r(sum[i], b);
        }
    }
}

template <typename input_t, typename output_t, typename acc_t, int log2_elements, bool is_log_softmax, bool is_masked,
          int WARP_SIZE_PARAM>
__global__ void softmax_warp_forward(output_t* dst, const input_t* src, int batch_size, int stride, int element_count,
                                     const bool* mask = nullptr, const int head_chunk_size = -1,
                                     bool is_transformer_mask = false) {
    static_assert(std::is_same<acc_t, float>::value, "kInf / kQuietNaN are float");
    constexpr int next_power_of_two = 1 << log2_elements;
    constexpr int WARP_SIZE = (next_power_of_two < WARP_SIZE_PARAM) ? next_power_of_two : WARP_SIZE_PARAM;
    constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
    constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;

    int first_batch = (blockDim.y * blockIdx.x + threadIdx.y) * WARP_BATCH;

    int local_batches = batch_size - first_batch;
    if (local_batches > WARP_BATCH) local_batches = WARP_BATCH;

    int local_idx = threadIdx.x;
    int idx_offset = first_batch * stride + local_idx;

    src += idx_offset;
    dst += idx_offset;

    if (is_transformer_mask) {
        mask += ((first_batch * stride) / head_chunk_size) * stride + local_idx;
    } else {
        mask += idx_offset;
    }

    acc_t elements[WARP_BATCH][WARP_ITERATIONS];
    for (int i = 0; i < WARP_BATCH; ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        for (int it = 0; it < WARP_ITERATIONS; ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < batch_element_count) {
                elements[i][it] = src[i * element_count + it * WARP_SIZE];
            } else {
                elements[i][it] = -kInf();
            }
        }
    }

    acc_t max_value[WARP_BATCH];
#pragma unroll
    for (int i = 0; i < WARP_BATCH; ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        bool is_meaningful_max = false;
        max_value[i] = elements[i][0];
#pragma unroll
        for (int it = 0; it < WARP_ITERATIONS; ++it) {
            if (is_masked) {
                int idx = it * WARP_SIZE;
                if ((idx + local_idx) < batch_element_count) {
                    if (!is_transformer_mask) {
                        idx += i * element_count;
                    }
                    if (!mask[idx]) {
                        max_value[i] =
                            (is_meaningful_max && max_value[i] > elements[i][it]) ? max_value[i] : elements[i][it];
                        is_meaningful_max = true;
                    }
                }
            } else {
                max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];
            }
        }
        if (is_masked) {
            if (!is_meaningful_max) {
                max_value[i] = -kInf();
            }
        }
    }
    warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Max>(max_value);

    acc_t sum[WARP_BATCH]{0.0f};
#pragma unroll
    for (int i = 0; i < WARP_BATCH; ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
#pragma unroll
        for (int it = 0; it < WARP_ITERATIONS; ++it) {
            if (!is_masked) {
                if (is_log_softmax) {
                    sum[i] += std::exp(elements[i][it] - max_value[i]);
                } else {
                    elements[i][it] = std::exp(elements[i][it] - max_value[i]);
                    sum[i] += elements[i][it];
                }
            } else {
                int idx = it * WARP_SIZE;
                bool valid = (idx + local_idx) < batch_element_count;
                if (!is_transformer_mask) {
                    idx += i * element_count;
                }
                if (valid) {
                    if (!mask[idx]) {
                        if (is_log_softmax) {
                            sum[i] += std::exp(elements[i][it] - max_value[i]);
                        } else {
                            elements[i][it] = std::exp(elements[i][it] - max_value[i]);
                            sum[i] += elements[i][it];
                        }
                    } else {
                        if (!is_log_softmax) {
                            elements[i][it] = 0;
                        }
                    }
                } else {
                    if (!is_log_softmax) {
                        elements[i][it] = 0.;
                    }
                }
            }
        }
    }
    warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Add>(sum);

#pragma unroll
    for (int i = 0; i < WARP_BATCH; ++i) {
        if (i >= local_batches) break;
        if (is_log_softmax) sum[i] = std::log(sum[i]);
#pragma unroll
        for (int it = 0; it < WARP_ITERATIONS; ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < element_count) {
                if (is_log_softmax) {
                    dst[i * element_count + it * WARP_SIZE] = elements[i][it] - max_value[i] - sum[i];
                } else if (sum[i] == 0) {
                    dst[i * element_count + it * WARP_SIZE] = kQuietNaN();
                } else {
                    dst[i * element_count + it * WARP_SIZE] = elements[i][it] / sum[i];
                }
            } else {
                break;
            }
        }
    }
}

int log2_ceil(int value) {
    int log2_value = 0;
    while ((1 << log2_value) < value) ++log2_value;
    return log2_value;
}

// dispatch_softmax_forward<float, float, float, false, false> (CUDA branch: warp size 32).
int dispatch_softmax_forward(cudaStream_t stream, float* dst, const float* src, int softmax_elements,
                             int softmax_elements_stride, int batch_count) {
    if (softmax_elements <= 0 || softmax_elements > 1024) return 1;  // host_softmax's persistent branch only
    int log2_elements = log2_ceil(softmax_elements);
    const int next_power_of_two = 1 << log2_elements;
    int warp_size = 32;
    warp_size = (next_power_of_two < warp_size) ? next_power_of_two : warp_size;
    int batches_per_warp = (next_power_of_two <= 128) ? 2 : 1;
    constexpr int threads_per_block = 128;
    int warps_per_block = (threads_per_block / warp_size);
    int batches_per_block = warps_per_block * batches_per_warp;
    int blocks = (batch_count + batches_per_block - 1) / batches_per_block;
    dim3 threads(warp_size, warps_per_block, 1);
    switch (log2_elements) {
#define LAUNCH_SOFTMAX_WARP_FORWARD(L2E)                                                                \
    case L2E:                                                                                         \
        softmax_warp_forward<float, float, float, L2E, false, false, 32>                              \
            <<<blocks, threads, 0, stream>>>(dst, src, batch_count, softmax_elements_stride, softmax_elements); \
        break;
        LAUNCH_SOFTMAX_WARP_FORWARD(0);   // 1
        LAUNCH_SOFTMAX_WARP_FORWARD(1);   // 2
        LAUNCH_SOFTMAX_WARP_FORWARD(2);   // 4
        LAUNCH_SOFTMAX_WARP_FORWARD(3);   // 8
        LAUNCH_SOFTMAX_WARP_FORWARD(4);   // 16
        LAUNCH_SOFTMAX_WARP_FORWARD(5);   // 32
        LAUNCH_SOFTMAX_WARP_FORWARD(6);   // 64
        LAUNCH_SOFTMAX_WARP_FORWARD(7);   // 128
        LAUNCH_SOFTMAX_WARP_FORWARD(8);   // 256
        LAUNCH_SOFTMAX_WARP_FORWARD(9);   // 512
        LAUNCH_SOFTMAX_WARP_FORWARD(10);  // 1024
#undef LAUNCH_SOFTMAX_WARP_FORWARD
        default:
            return 1;
    }
    return 0;
}

// _safe_softmax's tail: rows whose input is all -inf -> +0.0 (where_out with the scalar 0.0), others untouched.
__global__ void safe_fixup_kernel(float* __restrict__ out, const float* __restrict__ in, int64_t rows, int64_t cols) {
    GRID_STRIDE(r, rows) {
        bool all_masked = true;
        for (int64_t j = 0; j < cols; ++j) all_masked = all_masked && (in[r * cols + j] == -kInf());
        if (all_masked) {
            for (int64_t j = 0; j < cols; ++j) out[r * cols + j] = 0.0f;
        }
    }
}

// ---- mean over heads (Reduce.cuh thread_reduce_impl order, vt0 = 4, step_input = 1) -----------------------------
// in[b, n, h, d] at b * s_b + n * s_n + h * s_h + d; out [B, N, D] contiguous.
__global__ void mean_heads_kernel(float* __restrict__ out, const float* __restrict__ in, int64_t batch, int64_t seq,
                                  int64_t heads, int64_t dim, int64_t s_b, int64_t s_n, int64_t s_h, float factor) {
    constexpr int vt0 = 4;
    const int64_t total = batch * seq * dim;
    GRID_STRIDE(o, total) {
        const int64_t d = o % dim;
        const int64_t n = (o / dim) % seq;
        const int64_t b = o / (dim * seq);
        const float* data = in + b * s_b + n * s_n + d;
        float value_list[vt0];
#pragma unroll
        for (int i = 0; i < vt0; i++) value_list[i] = 0;  // ident
        int64_t idx = 0;
        const int64_t end = heads, stride = 1;
        float values[vt0];
        while (idx + (vt0 - 1) * stride < end) {
#pragma unroll
            for (int64_t i = 0; i < vt0; i++) values[i] = data[(idx + i * stride) * s_h];
#pragma unroll
            for (int64_t i = 0; i < vt0; i++) value_list[i] = value_list[i] + values[i];  // MeanOps::reduce
            idx += stride * vt0;
        }
        int64_t idx_ = idx;
#pragma unroll
        for (int64_t i = 0; i < vt0; i++) {
            if (idx >= end) break;
            values[i] = data[idx * s_h];
            idx += stride;
        }
        idx = idx_;
#pragma unroll
        for (int64_t i = 0; i < vt0; i++) {
            if (idx >= end) break;
            value_list[i] = value_list[i] + values[i];
            idx += stride;
        }
#pragma unroll
        for (int i = 1; i < vt0; i++) value_list[0] = value_list[0] + value_list[i];  // MeanOps::combine
        out[o] = value_list[0] * factor;                                              // MeanOps::project
    }
}

// ---- adaptive average pool over the last axis (kH = 1) -----------------------------------------------------------
#define START_IND(a, b, c) ((int64_t)((a / b) * c + ((a % b) * c) / b))
#define END_IND(a, b, c) (1 + ((int64_t)(a + 1) * c - 1) / b)

__global__ void adaptive_avg_pool1d_kernel(float* __restrict__ out, const float* __restrict__ in, int64_t planes,
                                           int isizeW, int osizeW) {
    using index_t = int;
    const int64_t total = planes * osizeW;
    GRID_STRIDE(e, total) {
        const int64_t plane = e / osizeW;
        const index_t ow = static_cast<index_t>(e % osizeW);
        const index_t kH = 1;
        index_t istartW = START_IND(ow, osizeW, isizeW);
        index_t iendW = END_IND(ow, osizeW, isizeW);
        index_t kW = iendW - istartW;
        const float* ptr_input = in + plane * isizeW + istartW;
        float sum = static_cast<float>(0);
        for (index_t iw = 0; iw < kW; ++iw) {
            float val = ptr_input[iw];
            sum += val;
        }
        out[e] = sum / kH / kW;
    }
}

}  // namespace

extern "C" {

// columns [channels * kw, width_col] (height 1) from im [channels, width] of one batch element.
int mxh3_aenc_im2col_f32(void* stream, void* col, const void* im, int64_t channels, int64_t width, int64_t width_col,
                         int64_t kw, int64_t pad_w, int64_t stride_w, int64_t dil_w, char* info, int len) {
    const int64_t num_kernels = channels * 1 * width_col;
    const int64_t blocks = (num_kernels - 1) / 1024 + 1;  // GET_BLOCKS
    if (num_kernels <= 0 || blocks > 0x7fffffff) return fail("im2col: bad size", info, len);
    im2col_kernel<<<static_cast<unsigned>(blocks), 1024, 0, static_cast<cudaStream_t>(stream)>>>(
        num_kernels, static_cast<const float*>(im), 1, width, 1, kw, 0, pad_w, 1, stride_w, 1, dil_w, 1, width_col,
        static_cast<float*>(col));
    return report(cudaGetLastError(), "im2col", info, len);
}

int mxh3_aenc_bias_fill_f32(void* stream, void* out, const void* bias, int64_t batch, int64_t channels, int64_t len_,
                            char* info, int len) {
    const int64_t total = batch * channels * len_;
    bias_fill_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(bias), total, channels, len_);
    return report(cudaGetLastError(), "bias_fill", info, len);
}

int mxh3_aenc_add_scalar_f32(void* stream, void* y, const void* x, int64_t n, float other, char* info, int len) {
    add_scalar_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n, other);
    return report(cudaGetLastError(), "add_scalar", info, len);
}

int mxh3_aenc_reciprocal_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    reciprocal_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "reciprocal", info, len);
}

int mxh3_aenc_sin_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    sin_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "sin", info, len);
}

int mxh3_aenc_square_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    square_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "square", info, len);
}

int mxh3_aenc_mul_f32(void* stream, void* y, const void* a, const void* b, int64_t n, char* info, int len) {
    mul_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(a), static_cast<const float*>(b), n);
    return report(cudaGetLastError(), "mul", info, len);
}

int mxh3_aenc_gelu_tanh_f32(void* stream, void* y, const void* x, int64_t n, char* info, int len) {
    gelu_tanh_kernel<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(y), static_cast<const float*>(x), n);
    return report(cudaGetLastError(), "gelu_tanh", info, len);
}

int mxh3_aenc_add_mask_f32(void* stream, void* attn, const void* mask, int64_t batch, int64_t rows, int64_t cols,
                           char* info, int len) {
    const int64_t total = batch * rows * cols;
    add_mask_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(attn), static_cast<const float*>(mask), total, rows * cols);
    return report(cudaGetLastError(), "add_mask", info, len);
}

// out = _safe_softmax(in, -1) over [rows, cols] contiguous; out and in must not alias (the fixup reads the input).
int mxh3_aenc_safe_softmax_f32(void* stream, void* out, const void* in, int64_t rows, int64_t cols, char* info,
                               int len) {
    if (out == in) return fail("safe_softmax: out aliases in", info, len);
    if (cols < 1 || cols > 1024 || rows < 1 || rows > 0x7fffffff)
        return fail("safe_softmax: cols outside 1..1024 (persistent softmax only)", info, len);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (dispatch_softmax_forward(s, static_cast<float*>(out), static_cast<const float*>(in), static_cast<int>(cols),
                                 static_cast<int>(cols), static_cast<int>(rows)) != 0)
        return fail("safe_softmax: no softmax_warp_forward instance", info, len);
    if (report(cudaGetLastError(), "softmax_warp_forward", info, len)) return 1;
    safe_fixup_kernel<<<grid_for(rows, 256), 256, 0, s>>>(static_cast<float*>(out), static_cast<const float*>(in),
                                                          rows, cols);
    return report(cudaGetLastError(), "safe_softmax fixup", info, len);
}

int mxh3_aenc_mean_heads_f32(void* stream, void* out, const void* in, int64_t batch, int64_t seq, int64_t heads,
                             int64_t dim, int64_t s_b, int64_t s_n, int64_t s_h, char* info, int len) {
    const int64_t num_outputs = batch * seq * dim;
    const int64_t numel = num_outputs * heads;
    // mean_kernel_impl: factor_t factor = static_cast<factor_t>(iter.num_output_elements()) / iter.numel();
    const float factor = static_cast<float>(num_outputs) / numel;
    mean_heads_kernel<<<grid_for(num_outputs, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(in), batch, seq, heads, dim, s_b, s_n, s_h, factor);
    return report(cudaGetLastError(), "mean_heads", info, len);
}

int mxh3_aenc_adaptive_avg_pool1d_f32(void* stream, void* out, const void* in, int64_t planes, int64_t isize,
                                      int64_t osize, char* info, int len) {
    if (isize < 1 || osize < 1 || isize > 0x7fffffff || osize > 0x7fffffff)
        return fail("adaptive_avg_pool1d: bad sizes", info, len);
    adaptive_avg_pool1d_kernel<<<grid_for(planes * osize, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), static_cast<const float*>(in), planes, static_cast<int>(isize),
        static_cast<int>(osize));
    return report(cudaGetLastError(), "adaptive_avg_pool1d", info, len);
}

}  // extern "C"
