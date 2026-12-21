/* MiMo-V2.6-Flash attention value scale: ATen's `v * 0.707` on bf16 (the line's only self-written kernel).
 *
 * SGLang computes `v = v * self.v_scale` with v a bf16 view and v_scale the Python float 0.707. The Python
 * float becomes a wrapped CPU scalar tensor of dtype double; for a CUDA op TensorIterator does not cast CPU
 * scalars to the common dtype (bf16), and the mul kernel reads the scalar as its f32 opmath type straight from
 * the double: f32(0.707) = 0x3F34FDF4 (0.70700001716613770), not bf16(0.707). It multiplies in f32 and
 * stores with one round to nearest even (c10::BFloat16 from float is __float2bfloat16 on CUDA). This unit is
 * compiled WITHOUT --use_fast_math (build.rs keeps it in the fast-math-off target), so subnormal products
 * are kept, not flushed. Rows of the source are `src_stride` elements apart (the value columns of the qkv
 * output); the destination is contiguous.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// static_cast<float>(0.707): the double 0.707 rounded once to f32 (0x3F34FDF4), as ATen reads the scalar.
static constexpr float kVScale = static_cast<float>(0.707);

__global__ void mimo26f_v_scale_kernel(const __nv_bfloat16* __restrict__ src, int64_t src_stride,
                                       __nv_bfloat16* __restrict__ dst, int64_t rows, int64_t cols) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * cols;
         i += (int64_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(src[(i / cols) * src_stride + i % cols]), kVScale));
    }
}

extern "C" int mimo26f_v_scale(cudaStream_t stream, const void* src, int64_t src_stride, void* dst, int64_t rows,
                               int64_t cols) {
    if (src == nullptr || dst == nullptr || rows < 1 || cols < 1 || src_stride < cols) {
        return 0;
    }
    const int threads = 256;
    int64_t blocks = (rows * cols + threads - 1) / threads;
    if (blocks > 65535) {
        blocks = 65535;
    }
    mimo26f_v_scale_kernel<<<(unsigned)blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src), src_stride, static_cast<__nv_bfloat16*>(dst), rows, cols);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
