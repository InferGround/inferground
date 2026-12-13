// R1 S4c: the PyTorch ATen kernels SGLang 0.5.23's Qwen3-VL text encoder (MiniMax-H3 conditioning, 50
// layers, TP8) runs between its GEMMs, FA4 attention and NCCL all-reduces, written to the ATen source
// semantics of torch 2.14.1 (git 5c48869; snapshot in vendor/pytorch-5c4886908584/). Same rules as
// h3-aten-kernels.cu: only the ops and dtypes the encoder uses, compiled with nvcc's precise defaults
// (-prec-div=true -prec-sqrt=true -ftz=false), separate torch ops kept as separate roundings with __f*_rn
// so that fusing them here cannot contract two of them into an FMA.
//
//   rmsnorm (native)  sglang RMSNorm.forward_native (force_native, cast_x_before_out_mul), per op:
//                     x.to(float32)                         exact
//                     x.pow(2)                              PowKernel.cu d_exp == 2: base * base
//                     .mean(dim=-1, keepdim=True)           ReduceMomentKernel.cu mean_kernel_impl<float>:
//                        gpu_reduce_kernel<float, float, vt0 4, input_vec_size 4>, MeanOps (acc + x,
//                        project acc * factor, factor = float(rows) / (rows * n)), Reduce.cuh setReduceConfig:
//                        reduction on the contiguous last dim, n >= 128 -> vectorize_input (dim0 = n / 4),
//                        set_block_dimension(dim0, rows) with 512 threads max -> block (bw, bh), one output row
//                        per threadIdx.y (values_per_thread < min(bh * 16, 256) for the encoder shapes, so no
//                        warp split and no global reduce: checked on the host), per thread four accumulators
//                        over float4 loads at idx = lane, lane + bw, ..., combined 0+1, +2, +3, then
//                        block_x_reduce: shared-memory tree for offsets bw/2 .. 32, warp shfl_down 16 .. 1
//                     variance + eps                        float add (the Python float enters as float)
//                     torch.rsqrt                           UnaryOpsKernel.cu rsqrt_wrapper: ::rsqrt(float)
//                     x * rstd                              float mul
//                     x.to(bf16)                            RNE
//                     weight * x                            BinaryMulKernel.cu, opmath float, RNE to bf16
//   mrope table       RotaryEmbedding._compute_cos_sin_cache on the CUDA default device:
//                     inv_freq = 1.0 / (base ** (arange(0, 128, 2) / 128)):
//                        arange / 128   BinaryDivTrueKernel.cu: times the reciprocal of the CPU scalar (2^-7)
//                        base ** e      PowKernel.cu pow_scalar_tensor_impl: ::pow(float(base), e)
//                        1.0 / x        Tensor.__rtruediv__ = reciprocal() * 1.0, UnaryFractionKernels.cu 1 / a
//                     freqs = einsum("i,j->ij", t, inv_freq)  one float mul (no contraction)
//                     cos / sin                             UnaryGeometric{Cos,Sin}Kernel.cu ::cos / ::sin
//                     The table is float32 [rows, 128] = cat(cos[64], sin[64]).
//   mrope apply       MRotaryEmbedding.forward_native for text-only positions (the three axes share the
//                     position, so the interleaved section select is the identity) + apply_rotary_emb (NeoX):
//                     cos, sin = table[pos].to(bf16); x1, x2 = halves of each 128-wide head;
//                     o1 = x1 * cos - x2 * sin; o2 = x2 * cos + x1 * sin; every op a bf16 tensor op (opmath
//                     float, RNE to bf16): five roundings per output as written.
//   silu * mul        nn.SiLU on bf16 (ActivationSiluKernel.cu: x / (1 + ::exp(-x)) in float, RNE) then
//                     act * up (BinaryMulKernel.cu): two separate roundings.
//   embedding         nn.Embedding (Embedding.cu embedding forward = index_select): row copies.
// English-only code.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 rn(const float v) { return __float2bfloat16_rn(v); }

// One output row per threadIdx.y, blockDim = (bw, bh), shared memory bw * bh floats when bw > 32.
__global__ void rmsnorm_native_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                           __nv_bfloat16* __restrict__ y, int rows, int n, float eps, float factor) {
    extern __shared__ float shared[];
    __shared__ float rstd_row[32];
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int bw = blockDim.x;
    float value = 0.0f;
    if (row < rows) {
        const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * n;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = lane; idx * 4 + 3 < n; idx += bw) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = bf(xr[idx * 4 + i]);
                acc[i] = __fadd_rn(acc[i], __fmul_rn(v, v));
            }
        }
        value = acc[0];
        value = __fadd_rn(value, acc[1]);
        value = __fadd_rn(value, acc[2]);
        value = __fadd_rn(value, acc[3]);
    }
    // block_x_reduce
    int dim_x = bw;
    if (dim_x > 32) {
        const int base = lane + threadIdx.y * bw;
        shared[base] = value;
        for (int offset = dim_x / 2; offset >= 32; offset >>= 1) {
            __syncthreads();
            if (lane < offset && lane + offset < bw) {
                value = __fadd_rn(value, shared[base + offset]);
                shared[base] = value;
            }
        }
        dim_x = 32;
    }
    __syncthreads();
    for (int offset = dim_x >> 1; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, value, offset, 32);
        value = __fadd_rn(value, other);
    }
    if (lane == 0) {
        const float mean = __fmul_rn(value, factor);
        rstd_row[threadIdx.y] = ::rsqrtf(__fadd_rn(mean, eps));
    }
    __syncthreads();
    if (row >= rows) {
        return;
    }
    const float rstd = rstd_row[threadIdx.y];
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * n;
    __nv_bfloat16* yr = y + static_cast<int64_t>(row) * n;
    for (int j = lane; j < n; j += bw) {
        const __nv_bfloat16 t = rn(__fmul_rn(bf(xr[j]), rstd));
        yr[j] = rn(__fmul_rn(bf(w[j]), bf(t)));
    }
}

__global__ void mrope_table_kernel(float* __restrict__ out, int rows, float base) {
    // out [rows, 128] = cat(cos(freqs[:, :64]), sin(freqs[:, :64]))
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(rows) * 64) {
        return;
    }
    const int r = static_cast<int>(i / 64);
    const int j = static_cast<int>(i % 64);
    const float e = __fmul_rn(static_cast<float>(2 * j), 1.0f / 128.0f);
    const float p = ::powf(base, e);
    const float inv = __fmul_rn(__fdiv_rn(1.0f, p), 1.0f);
    const float f = __fmul_rn(static_cast<float>(r), inv);
    out[static_cast<int64_t>(r) * 128 + j] = ::cosf(f);
    out[static_cast<int64_t>(r) * 128 + 64 + j] = ::sinf(f);
}

// x [tokens, heads, 128] bf16 in place (row stride `stride` elements, head stride 128); table [>= tokens, 128]
// float, row = position = token index (text-only positions arange(L)).
__global__ void mrope_neox_bf16_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ table, int tokens,
                                       int heads, int64_t stride) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(tokens) * heads * 64) {
        return;
    }
    const int j = static_cast<int>(i % 64);
    const int h = static_cast<int>((i / 64) % heads);
    const int t = static_cast<int>(i / (64 * heads));
    const float c = bf(rn(table[static_cast<int64_t>(t) * 128 + j]));
    const float s = bf(rn(table[static_cast<int64_t>(t) * 128 + 64 + j]));
    __nv_bfloat16* p = x + t * stride + h * 128;
    const float x1 = bf(p[j]);
    const float x2 = bf(p[64 + j]);
    const float o1 = bf(rn(__fsub_rn(bf(rn(__fmul_rn(x1, c))), bf(rn(__fmul_rn(x2, s))))));
    const float o2 = bf(rn(__fadd_rn(bf(rn(__fmul_rn(x2, c))), bf(rn(__fmul_rn(x1, s))))));
    p[j] = rn(o1);
    p[64 + j] = rn(o2);
}

// out[i] = bf16(silu(gate[i])) * up[i] (two bf16 roundings); gate/up rows strided.
__global__ void silu_mul_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate,
                                     const __nv_bfloat16* __restrict__ up, int64_t rows, int64_t width,
                                     int64_t s_out, int64_t s_gate, int64_t s_up) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) {
        return;
    }
    const int64_t r = i / width;
    const int64_t c = i % width;
    const float g = bf(gate[r * s_gate + c]);
    const float a = bf(rn(g / (1.0f + ::expf(-g))));
    out[r * s_out + c] = rn(__fmul_rn(a, bf(up[r * s_up + c])));
}

__global__ void embedding_bf16_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ table,
                                      const int64_t* __restrict__ ids, int64_t rows, int64_t width) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) {
        return;
    }
    const int64_t r = i / width;
    out[i] = table[ids[r] * width + (i % width)];
}

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) {
        return 0;
    }
    if (info && len > 0) {
        snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    }
    return 1;
}

unsigned grid_for(int64_t n, int threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

int last_pow2(int64_t v) {
    int p = 1;
    while (static_cast<int64_t>(p) * 2 <= v) {
        p *= 2;
    }
    return p;
}

}  // namespace

extern "C" {

// The block shape Reduce.cuh's setReduceConfig picks for mean(dim=-1) of a contiguous float [rows, n] tensor
// (n >= 128, n % 4 == 0); returns nonzero when the config would split across warps or CTAs (not replicated).
int mxh3_aten_mean_lastdim_config(int64_t rows, int64_t n, int* bw, int* bh) {
    const int max_threads = 512;
    const int64_t dim0 = n / 4;  // vectorize_input
    const int dim0_pow2 = dim0 < max_threads ? last_pow2(dim0) : max_threads;
    const int dim1_pow2 = rows < max_threads ? last_pow2(rows) : max_threads;
    int w = dim0_pow2 < 32 ? dim0_pow2 : 32;
    int h = dim1_pow2 < max_threads / w ? dim1_pow2 : max_threads / w;
    w = dim0_pow2 < max_threads / h ? dim0_pow2 : max_threads / h;
    *bw = w;
    *bh = h;
    const int64_t values_per_thread = (n + w - 1) / w;  // div_up(num_inputs, step_input)
    const int64_t threshold = (static_cast<int64_t>(h) * 16 < 256) ? static_cast<int64_t>(h) * 16 : 256;
    if (n < 128 || n % 4 != 0 || values_per_thread >= threshold) {
        return 1;
    }
    return 0;
}

int mxh3_aten_rmsnorm_native_bf16(void* stream, void* y, const void* x, const void* w, int64_t rows, int64_t n,
                                  float eps, char* info, int len) {
    int bw = 0, bh = 0;
    if (rows <= 0 || mxh3_aten_mean_lastdim_config(rows, n, &bw, &bh) != 0) {
        if (info && len > 0) {
            snprintf(info, static_cast<size_t>(len), "rmsnorm_native: unsupported shape rows=%lld n=%lld",
                     static_cast<long long>(rows), static_cast<long long>(n));
        }
        return 1;
    }
    // MeanOps factor: static_cast<float>(num_output_elements) / numel (int64 converted to float).
    const float factor = static_cast<float>(rows) / static_cast<float>(rows * n);
    const dim3 block(bw, bh);
    const unsigned grid = static_cast<unsigned>((rows + bh - 1) / bh);
    const size_t smem = bw > 32 ? sizeof(float) * bw * bh : 0;
    rmsnorm_native_bf16_kernel<<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(y),
        static_cast<int>(rows), static_cast<int>(n), eps, factor);
    return report(cudaGetLastError(), "rmsnorm_native", info, len);
}

int mxh3_aten_mrope_table(void* stream, void* out, int rows, float base, char* info, int len) {
    const int64_t total = static_cast<int64_t>(rows) * 64;
    mrope_table_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<float*>(out), rows, base);
    return report(cudaGetLastError(), "mrope_table", info, len);
}

int mxh3_aten_mrope_neox_bf16(void* stream, void* x, const void* table, int tokens, int heads, int64_t stride,
                              char* info, int len) {
    const int64_t total = static_cast<int64_t>(tokens) * heads * 64;
    mrope_neox_bf16_kernel<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x), static_cast<const float*>(table), tokens, heads, stride);
    return report(cudaGetLastError(), "mrope_neox", info, len);
}

int mxh3_aten_silu_mul_bf16(void* stream, void* out, const void* gate, const void* up, int64_t rows, int64_t width,
                            int64_t s_out, int64_t s_gate, int64_t s_up, char* info, int len) {
    silu_mul_bf16_kernel<<<grid_for(rows * width, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(up), rows, width, s_out, s_gate, s_up);
    return report(cudaGetLastError(), "silu_mul", info, len);
}

int mxh3_aten_embedding_bf16(void* stream, void* out, const void* table, const void* ids, int64_t rows,
                             int64_t width, char* info, int len) {
    embedding_bf16_kernel<<<grid_for(rows * width, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(table),
        static_cast<const int64_t*>(ids), rows, width);
    return report(cudaGetLastError(), "embedding", info, len);
}

}  // extern "C"
