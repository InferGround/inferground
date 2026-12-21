/* GLM-5.3 FP8 block-128 dequantisation: device primitives.
 *
 * Contract: the upstream loaders' `_dequant_fp8_block` and the weight / scale layout
 * of the official shard headers (see src/mimo26f/mod.rs). The host twin in
 * src/mimo26f/dequant.rs is the expectation source, so every step here is exact:
 *
 *   * the E4M3 decode is a bit-field decode, not a table;
 *   * the multiply is a single f32 multiply by the tile scale;
 *   * the narrowing is one `__float2bfloat16_rn` (round-to-nearest-even), which is
 *     what the upstream loader's `.to(torch.bfloat16)` does.
 *
 * `--use_fast_math` is on (build.rs), so nothing here may rely on `/`, `log2f` or
 * `exp2f`: powers of two are built from exponent fields instead.
 *
 * Launch convention: every entry point takes the stream explicitly (the host layer passes
 * `&Stream`; the reference libraries switch streams through hidden globals) and
 * returns 1 on success / 0 on failure, matching the kernel-library convention in
 * src/error.rs.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

/* Exact OCP E4M3 decode; 0x7F/0xFF become quiet NaN like the host twin. */
__device__ __forceinline__ float mimo26f_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t man = bits & 0x7u;
    float mag;
    if (exp == 0u) {
        /* subnormal: (man / 8) * 2**-6 == man * 2**-9 */
        mag = (float)man * 0x1p-9f;
    } else if (exp == 15u && man == 7u) {
        mag = __uint_as_float(0x7fc00000u);
    } else {
        /* 2**(exp-7) built from the exponent field: exact, no exp2f */
        mag = (1.0f + (float)man * 0.125f) * __uint_as_float((exp + 120u) << 23);
    }
    return sign ? -mag : mag;
}

__global__ void mimo26f_dequant_block_bf16_kernel(const uint8_t* __restrict__ w,
                                                const float* __restrict__ s,
                                                uint16_t* __restrict__ dst,
                                                uint32_t out_dim, uint32_t in_dim,
                                                uint32_t scale_cols) {
    const size_t n = (size_t)out_dim * (size_t)in_dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t)(i / in_dim);
        const uint32_t col = (uint32_t)(i % in_dim);
        /* The partial edge tile broadcasts from its one scale slot; walking only
         * valid indices makes the upstream pad/crop implicit. */
        const float scale = s[(size_t)(row >> 7) * scale_cols + (col >> 7)];
        const float value = mimo26f_e4m3_to_f32(w[i]) * scale;
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
    }
}

/* E4: the FP8 KV NoPE consumer. The packed MLA row stores its 512-wide NoPE latent as
 * e4m3 plus four f32 block scales; the host consumer `dequant_block_f32_host`
 * produces f32, while `dequant_block_bf16` above only produces bf16 and would throw away
 * half the mantissa before the attention matvec. This is the f32 twin: one f32 multiply
 * per element and no narrowing, so it is bit-exact against the host twin. */
__global__ void mimo26f_dequant_block_f32_kernel(const uint8_t* __restrict__ w,
                                               const float* __restrict__ s,
                                               float* __restrict__ dst,
                                               uint32_t out_dim, uint32_t in_dim,
                                               uint32_t scale_cols) {
    const size_t n = (size_t)out_dim * (size_t)in_dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t)(i / in_dim);
        const uint32_t col = (uint32_t)(i % in_dim);
        const float scale = s[(size_t)(row >> 7) * scale_cols + (col >> 7)];
        dst[i] = mimo26f_e4m3_to_f32(w[i]) * scale;
    }
}

}  // namespace

extern "C" int mimo26f_dequant_block_f32(cudaStream_t stream, const uint8_t* w, const float* s,
                                       float* dst, uint32_t out_dim, uint32_t in_dim,
                                       uint32_t scale_rows, uint32_t scale_cols) {
    if (w == nullptr || s == nullptr || dst == nullptr || out_dim == 0u || in_dim == 0u) {
        return 0;
    }
    /* (ceil(out/128), ceil(in/128)) is the only legal scale grid. */
    const uint32_t want_rows = (out_dim + 127u) / 128u;
    const uint32_t want_cols = (in_dim + 127u) / 128u;
    if (scale_rows != want_rows || scale_cols != want_cols) {
        return 0;
    }
    const size_t n = (size_t)out_dim * (size_t)in_dim;
    const int threads = 256;
    size_t blocks = (n + (size_t)threads - 1) / (size_t)threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_dequant_block_f32_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        w, s, dst, out_dim, in_dim, scale_cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_dequant_block_bf16(cudaStream_t stream, const uint8_t* w, const float* s,
                                        uint16_t* dst, uint32_t out_dim, uint32_t in_dim,
                                        uint32_t scale_rows, uint32_t scale_cols) {
    if (w == nullptr || s == nullptr || dst == nullptr || out_dim == 0u || in_dim == 0u) {
        return 0;
    }
    /* (ceil(out/128), ceil(in/128)) is the only legal scale grid. */
    const uint32_t want_rows = (out_dim + 127u) / 128u;
    const uint32_t want_cols = (in_dim + 127u) / 128u;
    if (scale_rows != want_rows || scale_cols != want_cols) {
        return 0;
    }
    const size_t n = (size_t)out_dim * (size_t)in_dim;
    const int threads = 256;
    size_t blocks = (n + (size_t)threads - 1) / (size_t)threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_dequant_block_bf16_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        w, s, dst, out_dim, in_dim, scale_cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
