/* GLM-5.3 BF16 lm_head GEMV.
 *
 * Kernel form is ported from ds4-ref/ds4_cuda.cu:27823
 * (`mimo26f_matvec_bf16_f32_kernel`): one warp per output column, each lane strides
 * the row, f32 FMA accumulation, warp shuffle reduction, and an exact bf16->f32
 * conversion by shifting the 16-bit pattern into the f32 exponent field (bf16 is
 * the top half of f32, so the move is lossless).
 *
 * Geometry is deliberately inverted relative to the port source. ds4-ref uses
 * `row = blockIdx.y` and is only called for `n_rows <= 8`; here `rows` is the
 * vocabulary (154880), which does not fit the CUDA `gridDim.y` cap of 65535.
 * Rows therefore go on blockIdx.x and the column groups on blockIdx.y:
 *
 *   grid  = (rows, ceil(out_dim / 8), 1)   rows <= 2**31-1, out_dim/8 <= 65535
 *   block = (256, 1, 1)                    warp w handles column blockIdx.y*8 + w
 *
 * `lm_head::launch_dims` is the pure-Rust twin of that arithmetic so the cap can
 * be asserted in the sandbox (negative N3b).
 *
 * The accumulation stays f32 (`fmaf`) on purpose: contract O10 is MATH-EQ, not
 * bit-exact, and an f64 accumulator would turn a bandwidth-bound kernel into an
 * arithmetic-bound one for a drift improvement no gate can resolve.
 *
 * The activation is NOT narrowed to bf16: both the host twin and the vLLM
 * reference (`torch.mm(..., out_dtype=fp32)`) keep it f32. Narrowing it
 * is negative N3a.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kWarpsPerBlock = kThreads / 32u;

__global__ void mimo26f_lm_head_gemv_kernel(float* __restrict__ out,
                                          const uint16_t* __restrict__ w,
                                          const float* __restrict__ h, uint32_t in_dim,
                                          uint32_t out_dim) {
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * kWarpsPerBlock + (threadIdx.x >> 5);
    if (col >= out_dim) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint16_t* wrow = w + (uint64_t)col * in_dim;
    const float* hrow = h + (uint64_t)row * in_dim;

    float sum = 0.0f;
    for (uint32_t i = lane; i < in_dim; i += 32u) {
        /* bf16 -> f32 by left-shifting the pattern into the exponent field. */
        const float wv = __uint_as_float((uint32_t)wrow[i] << 16);
        sum = fmaf(wv, hrow[i], sum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0u) {
        out[(uint64_t)row * out_dim + col] = sum;
    }
}

}  // namespace

extern "C" int mimo26f_lm_head_gemv(cudaStream_t stream, const uint16_t* w, const float* h,
                                  float* out, uint32_t rows, uint32_t in_dim, uint32_t out_dim) {
    if (w == nullptr || h == nullptr || out == nullptr || rows == 0u || in_dim == 0u ||
        out_dim == 0u) {
        return 0;
    }
    /* The warp-per-column geometry only tiles the columns when out_dim is a
     * multiple of the warp count; 154880 % 8 == 0. */
    if (out_dim % kWarpsPerBlock != 0u) {
        return 0;
    }
    /* gridDim.x cap and the gridDim.y cap of 65535, checked where the launch is
     * assembled so an illegal geometry is refused before the driver sees it. */
    if (rows > 2147483647u) {
        return 0;
    }
    const uint32_t col_groups = out_dim / kWarpsPerBlock;
    if (col_groups > 65535u) {
        return 0;
    }
    const dim3 grid(rows, col_groups, 1);
    mimo26f_lm_head_gemv_kernel<<<grid, kThreads, 0, stream>>>(out, w, h, in_dim, out_dim);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
