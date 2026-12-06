/* dense_gemv_quant.cu - fp4 (e2m1) quantizers for the dense GEMV path (cell-4 D2b).
 *
 * Activation path: the engine's dense-projection rows are natively f32 (the
 * pre-quantization rows the preq/q8_0 lanes consume), so the quantizer reads
 * f32 directly: f32 -> scale -> packed fp4, with one e4m3 scale per 32 K
 * elements written into the kernel SFB layout (the 16-element chunks of a
 * 32-block share the block scale; dense_gemv_cabi.h documents the layout).
 *
 * Weight path: Q8_0 34-byte blocks (2B half scale + 32B int8) -> dequantized
 * f32 -> the same fp4 packing, with one e4m3 scale per (row, 32 K) written
 * ONLY into that row's own slot of the kernel SFA layout (the kernel reads
 * the row's own slot exclusively; SFA granularity is per row, not per
 * 128-row block).
 *
 * Both are launch-time/load-time only helpers; the GEMV itself runs through
 * libdense_gemv_cabi.so (IG_DENSE_FP8=1). Reference forms: cutlass
 * numeric_conversion.h float_to_e2m1_x2/x4/x8 (CUTLASS_HOST_DEVICE) and the
 * GemvBlockScaled SF layouts (cutlass/detail/sm100_blockscaled_layout.hpp).
 */
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "cutlass/numeric_conversion.h"

namespace {

constexpr int kBlk = 32;   // K elements per fp4 block scale
constexpr int kSFBlk = 64; // K elements per 512-entry SF block

// One block per K block of 32: f32 -> scale -> packed fp4. The scale slot of
// a 16-element chunk c inside the kernel SFB layout is (c/4)*512 + (c%4), so
// the two chunks of this 32-block both get the block's scale.
__global__ void quant_act_kernel(unsigned char *xq_out, __nv_fp8_e4m3 *xscale_out,
                                 const float *x_in, uint32_t in_dim) {
    const int blk = blockIdx.x;
    const int nblk = (int)((in_dim + kBlk - 1) / kBlk);
    if (blk >= nblk) return;
    __shared__ float sval[kBlk];
    const int base = blk * kBlk;
    const int n = (int)in_dim - base < kBlk ? (int)in_dim - base : kBlk;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sval[i] = x_in[base + i];
    for (int i = n; i < kBlk; i += blockDim.x) sval[i] = 0.0f;
    __syncthreads();
    float amax = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) amax = fmaxf(amax, fabsf(sval[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sscale;
    if (threadIdx.x == 0) {
        float scale = amax / 6.0f;
        if (scale <= 0.0f) scale = 1.0f;
        sscale = scale;
        // 16-element chunks 2*blk and 2*blk+1 share this 32-block's scale.
        const __nv_fp8_e4m3 s = __nv_fp8_e4m3(scale);
        xscale_out[((2 * blk) >> 2) * 512 + ((2 * blk) & 3)] = s;
        xscale_out[((2 * blk + 1) >> 2) * 512 + ((2 * blk + 1) & 3)] = s;
    }
    __syncthreads();
    const float scale = sscale;
    for (int i = threadIdx.x; i < kBlk / 8; i += blockDim.x) {
        cutlass::Array<float, 8> a;
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = sval[i * 8 + j] / scale;
        cutlass::Array<cutlass::float_e2m1_t, 8> packed = cutlass::detail::float_to_e2m1_x8(a);
        // packed is Array<float_e2m1_t,8> = 4 bytes (Storage=uint32_t): one
        // uint32 slot per 8-element group, kBlk/8 = 4 groups per 32-block.
        reinterpret_cast<uint32_t *>(xq_out)[blk * 4 + i] = reinterpret_cast<const uint32_t &>(packed);
    }
}

// One block per weight row; the 32 threads cooperate on each K block. Thread
// 0 writes the row's scale into the kernel SFA layout: one scale per
// (row, 32-K block), stored ONLY in the row's own slot -- sl = row % 32 in
// the 32-row group and rg = (row % 128) / 32 in the 4-group set, exactly the
// slot gemv_blockscaled.h reads for that row. Replicating to every row-slot
// made the 128 rows of a block race on the same bytes (last writer wins),
// so 127/128 rows read an arbitrary row's scale.
__global__ void quant_w_kernel(unsigned char *wq_out, __nv_fp8_e4m3 *wscale_out,
                               const unsigned char *w_q8_0, uint32_t in_dim, uint32_t out_dim) {
    const int row = blockIdx.x;
    if (row >= (int)out_dim) return;
    const int kblks32 = (int)((in_dim + kBlk - 1) / kBlk);
    const int kblks64 = (int)((in_dim + kSFBlk - 1) / kSFBlk);
    const unsigned char *wr = w_q8_0 + (size_t)row * kblks32 * 34;
    unsigned char *dst = wq_out + (size_t)row * (in_dim / 2);
    __shared__ float sval[kBlk];
    for (int kb = 0; kb < kblks32; ++kb) {
        const __half scale_h = *(const __half *)(wr + kb * 34);
        const int8_t *qs = (const int8_t *)(wr + kb * 34 + 2);
        const float hs = __half2float(scale_h);
        for (int i = threadIdx.x; i < kBlk; i += blockDim.x) sval[i] = (float)qs[i] * hs;
        __syncthreads();
        float amax = 0.0f;
        for (int i = threadIdx.x; i < kBlk; i += blockDim.x) amax = fmaxf(amax, fabsf(sval[i]));
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        __shared__ float sscale;
        if (threadIdx.x == 0) {
            float scale = amax / 6.0f;
            if (scale <= 0.0f) scale = 1.0f;
            sscale = scale;
            const __nv_fp8_e4m3 s = __nv_fp8_e4m3(scale);
            const int mb = row / 128;
            // One scale per (row, 32-K block): write ONLY this row's own
            // slot, sl = row % 32 and rg = (row % 128) / 32. The kernel
            // reads exactly that slot (gemv_blockscaled.h ptr_SF_A offset:
            // (m%32)*16 + ((m%128)/32)*4 inside the (m/128)-block base).
            const int sl = row % 32;
            const int rg = (row % 128) / 32;
            // 16-element chunks 2*kb and 2*kb+1 share this 32-block's scale.
            for (int c = 2 * kb; c <= 2 * kb + 1; ++c) {
                const int slot = ((c >> 2) << 9) + (c & 3);
                wscale_out[mb * kblks64 * 512 + sl * 16 + rg * 4 + slot] = s;
            }
        }
        __syncthreads();
        const float scale = sscale;
        for (int i = threadIdx.x; i < kBlk / 8; i += blockDim.x) {
            cutlass::Array<float, 8> a;
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = sval[i * 8 + j] / scale;
            cutlass::Array<cutlass::float_e2m1_t, 8> packed = cutlass::detail::float_to_e2m1_x8(a);
            // packed is Array<float_e2m1_t,8> = 4 bytes (Storage=uint32_t):
            // dst is the row base, one uint32 slot per group, kb*4 + i.
            reinterpret_cast<uint32_t *>(dst)[kb * 4 + i] = reinterpret_cast<const uint32_t &>(packed);
        }
    }
}

}  // namespace

extern "C" int ig_dense_gemv_quant_act(void *xq_out, void *xscale_out, const void *x_in,
                                       uint32_t in_dim) {
    const int nblk = (int)((in_dim + kBlk - 1) / kBlk);
    quant_act_kernel<<<nblk, 32>>>((unsigned char *)xq_out, (__nv_fp8_e4m3 *)xscale_out,
                                   (const float *)x_in, in_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int ig_dense_gemv_quant_w(void *wq_out, void *wscale_out, const void *w_q8_0,
                                     uint32_t in_dim, uint32_t out_dim) {
    quant_w_kernel<<<(unsigned)out_dim, 32>>>((unsigned char *)wq_out, (__nv_fp8_e4m3 *)wscale_out,
                                              (const unsigned char *)w_q8_0, in_dim, out_dim);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
