/* GLM-5.3 interleaved partial RoPE.
 *
 * The table is built on the host in f64 and narrowed to f32 (see
 * src/mimo26f/rope.rs); this kernel only performs
 *
 *   (x0, x1) -> (x0*c - x1*s, x0*s + x1*c)
 *
 * on consecutive pairs, which is pure f32 arithmetic with one multiply and one
 * add per term, so the device result can be compared bit for bit against the host
 * twin. Nothing here may call cosf/sinf: `--use_fast_math` (build.rs) would turn
 * them into approximations and the exactness gate would become meaningless.
 *
 * `rope_offset` selects which end of the row is rotated: 0 for the indexer
 * (`[rot(64) | pass]`, modeling_glm_moe_dsa.py:226-234) and `row_len - 64` for
 * MLA q/kv (`[pass | rot(64)]`, :396-411). The kernel is identical either way.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr uint32_t kRopePairs = 32; /* 64 rope dims / 2 */

template <bool LivePosition>
__global__ void mimo26f_rope_interleaved_kernel(float* __restrict__ x,
                                              const float* __restrict__ cos,
                                              const float* __restrict__ sin, uint32_t rows,
                                              uint32_t row_len, uint32_t rope_offset,
                                              const uint32_t* params, uint32_t positions) {
    uint32_t position = 0;
    if constexpr (LivePosition) {
        position = params[1];
        if (position >= positions || params[2] != position + 1) return;
    }
    const size_t total = (size_t)rows * kRopePairs;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t row = (uint32_t)(i / kRopePairs);
        const uint32_t pair = (uint32_t)(i % kRopePairs);
        const uint32_t base = row * row_len + rope_offset + 2u * pair;
        /* interleaved table: both dims of a pair share one frequency */
        const uint32_t table_row = LivePosition ? position : row;
        const uint32_t table_index = table_row * (2u * kRopePairs) + 2u * pair;
        const float c = cos[table_index];
        const float s = sin[table_index];
        const float x0 = x[base];
        const float x1 = x[base + 1];
        /* __fmul_rn/__fsub_rn/__fadd_rn instead of the plain operators: nvcc fuses
         * `a*b - c*d` into an FMA (one rounding) while the host twin performs two
         * rounded operations, and the lane measured exactly that -- a 1-ulp
         * difference (device -1.4055828 vs host -1.4055829). The intrinsics are
         * specified not to contract, which is what makes the exactness gate
         * meaningful. The FP8 block kernels need no such treatment: their arithmetic
         * (e4m3 decode, one multiply by a block scale, fmax reductions) is exact. */
        const float p0 = __fmul_rn(x0, c);
        const float p1 = __fmul_rn(x1, s);
        const float p2 = __fmul_rn(x0, s);
        const float p3 = __fmul_rn(x1, c);
        x[base] = __fsub_rn(p0, p1);
        x[base + 1] = __fadd_rn(p2, p3);
    }
}

}  // namespace

extern "C" int mimo26f_rope_interleaved(cudaStream_t stream, float* x, const float* cos,
                                      const float* sin, uint32_t rows, uint32_t row_len,
                                      uint32_t rope_offset) {
    if (x == nullptr || cos == nullptr || sin == nullptr || rows == 0u || row_len == 0u) {
        return 0;
    }
    if (rope_offset + 64u > row_len) {
        return 0;
    }
    const size_t total = (size_t)rows * kRopePairs;
    const int threads = 256;
    size_t blocks = (total + (size_t)threads - 1) / (size_t)threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_rope_interleaved_kernel<false><<<(unsigned)blocks, threads, 0, stream>>>(
        x, cos, sin, rows, row_len, rope_offset, nullptr, 0);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_rope_interleaved_position(
    cudaStream_t stream, float* x, const float* cos, const float* sin, uint32_t rows,
    uint32_t row_len, uint32_t rope_offset, const uint32_t* params, uint32_t positions) {
    if (!stream || !x || !cos || !sin || !params || rows == 0 || rows > 64
        || row_len < 64 || rope_offset > row_len - 64 || positions == 0 || positions > 128) {
        return 0;
    }
    constexpr unsigned threads = 256;
    const unsigned blocks = (rows * kRopePairs + threads - 1) / threads;
    mimo26f_rope_interleaved_kernel<true><<<blocks, threads, 0, stream>>>(
        x, cos, sin, rows, row_len, rope_offset, params, positions);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
