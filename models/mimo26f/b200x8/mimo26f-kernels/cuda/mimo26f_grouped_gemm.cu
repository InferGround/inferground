/* GLM-5.3 block-scaled FP8 grouped GEMM.
 *
 * One thread per (row, output) element; the inner loop walks in_dim reading the e4m3
 * weight and its 128-block scale. Correctness first: the scale lookup is cheap but the
 * arithmetic is naive, and a tiled/MMA version is a later optimization that must not
 * change the numbers (it is judged by the same drift gate).
 *
 * The scale values are consumed as plain f32, so the U-W2-1 A/B is a *data* difference
 * (the host requantises the weight/scale to UE8M0 with the host twin) and needs no second
 * kernel path -- which also means both formats are compared on identical arithmetic.
 *
 * `kind`: 0 = plain (out width = out_dim), 1 = gate/up fused (weight holds [gate; up],
 * gate first; out width = out_dim / 2, value = silu(gate) * up).
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ float mimo26f_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t man = bits & 0x7u;
    float mag;
    if (exp == 0u) {
        mag = (float)man * 0x1p-9f;
    } else if (exp == 15u && man == 7u) {
        mag = __uint_as_float(0x7fc00000u);
    } else {
        mag = (1.0f + (float)man * 0.125f) * __uint_as_float((exp + 120u) << 23);
    }
    return sign ? -mag : mag;
}

}  // namespace

__global__ void mimo26f_grouped_gemm_kernel(const float* __restrict__ input,
                                          const uint8_t* __restrict__ weight,
                                          const float* __restrict__ scale,
                                          float* __restrict__ out, uint32_t rows,
                                          uint32_t in_dim, uint32_t out_dim, uint32_t kind,
                                          uint32_t scale_cols) {
    const uint32_t width = (kind == 0u) ? out_dim : (out_dim / 2u);
    const size_t n = (size_t)rows * width;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t r = (uint32_t)(i / width);
        const uint32_t o = (uint32_t)(i % width);
        if (kind == 0u) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < in_dim; ++c) {
                const float s = scale[(size_t)(o >> 7) * scale_cols + (c >> 7)];
                acc = __fadd_rn(acc, __fmul_rn(input[(size_t)r * in_dim + c],
                                               mimo26f_e4m3_to_f32(weight[(size_t)o * in_dim + c]) * s));
            }
            out[i] = acc;
        } else {
            float g = 0.0f;
            float u = 0.0f;
            for (uint32_t c = 0; c < in_dim; ++c) {
                const float x = input[(size_t)r * in_dim + c];
                const float sg = scale[(size_t)(o >> 7) * scale_cols + (c >> 7)];
                const float su = scale[(size_t)((o + width) >> 7) * scale_cols + (c >> 7)];
                g = __fadd_rn(g, __fmul_rn(x, mimo26f_e4m3_to_f32(weight[(size_t)o * in_dim + c]) * sg));
                u = __fadd_rn(u, __fmul_rn(x,
                        mimo26f_e4m3_to_f32(weight[(size_t)(o + width) * in_dim + c]) * su));
            }
            out[i] = __fmul_rn(g / (1.0f + expf(-g)), u);
        }
    }
}

extern "C" int mimo26f_grouped_gemm(cudaStream_t stream, const float* input, const uint8_t* weight,
                                  const float* scale, float* out, uint32_t rows, uint32_t in_dim,
                                  uint32_t out_dim, uint32_t kind, uint32_t scale_rows,
                                  uint32_t scale_cols) {
    if (input == nullptr || weight == nullptr || scale == nullptr || out == nullptr ||
        rows == 0u || in_dim == 0u || out_dim == 0u) {
        return 0;
    }
    /* (ceil(out/128), ceil(in/128)) is the only legal scale grid */
    if (scale_rows != (out_dim + 127u) / 128u || scale_cols != (in_dim + 127u) / 128u) {
        return 0;
    }
    if (kind != 0u && kind != 1u) {
        return 0;
    }
    if (kind == 1u && (out_dim % 2u) != 0u) {
        return 0;
    }
    const uint32_t width = (kind == 0u) ? out_dim : (out_dim / 2u);
    const size_t n = (size_t)rows * width;
    const int threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_grouped_gemm_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        input, weight, scale, out, rows, in_dim, out_dim, kind, scale_cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
