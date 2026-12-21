/* GLM-5.3 device reference arm for the MTP head: the layer-78 `normed` face.
 *
 * The judged `normed` face is `shared_head.norm`'s output, produced by
 * `mimo26f_norm.cu`'s `mimo26f_rms_norm` entry. Since U-1 = option C that face is judged
 * device-against-device, bit for bit, so the reference leg must be a DEVICE
 * computation built with the SAME flags as the judged TU - not a host recompute
 * (CUDA's exact `expf`/`sqrtf` and the host libm are not promised to agree) and not
 * the judged output copied into a second digest.
 *
 * This TU is therefore compiled into the same `cc::Build` target as
 * `mimo26f_norm.cu` (`mimo26f_kernels`, `--use_fast_math` present); `mimo26f_kernel_flags.tsv`
 * records both rows, and `scripts/mimo26f/e5-accept.sh` (G-P6-3.2) refuses the lane
 * unless those two rows carry identical flags. The arithmetic below mirrors
 * `mimo26f_rms_norm_kernel` op for op: the same 256-slot f32 tree, the same pinned
 * `__fadd_rn` / `__fmul_rn` / `__fsqrt_rn` / `__fdiv_rn` intrinsics, so the two
 * separately compiled arms must be bit-identical for the same operands.
 *
 * The entry point is additive: `mimo26f_rms_norm` and its launch are unchanged. The
 * caller (the engine's `Mtp78EntryTable::run_normed_ref_arm`) launches this arm on
 * the exact `norm_input` vector the production norm consumed and compares the
 * returned row against the production `normed` row on the host.
 */
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kRefThreads = 256;

__global__ void mimo26f_mtp78_normed_ref_kernel(const float* __restrict__ x,
                                              const float* __restrict__ w,
                                              float* __restrict__ out,
                                              uint32_t rows, uint32_t width,
                                              float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* xrow = x + (size_t)row * width;
    float* orow = out + (size_t)row * width;

    __shared__ float reduction[kRefThreads];
    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += kRefThreads) {
        const float v = xrow[i];
        local = __fadd_rn(local, __fmul_rn(v, v));
    }
    reduction[threadIdx.x] = local;
    __syncthreads();
    for (unsigned off = kRefThreads / 2u; off > 0u; off >>= 1) {
        if (threadIdx.x < off) {
            reduction[threadIdx.x] =
                __fadd_rn(reduction[threadIdx.x], reduction[threadIdx.x + off]);
        }
        __syncthreads();
    }

    const float mean = __fdiv_rn(reduction[0], (float)width);
    const float denom = __fsqrt_rn(__fadd_rn(mean, eps));
    for (uint32_t i = threadIdx.x; i < width; i += kRefThreads) {
        orow[i] = __fmul_rn(__fdiv_rn(xrow[i], denom), w[i]);
    }
}

}  // namespace

extern "C" int mimo26f_mtp78_normed_ref(cudaStream_t stream, const float* x, const float* w,
                                      float* out, uint32_t rows, uint32_t width, float eps) {
    if (x == nullptr || w == nullptr || out == nullptr || rows == 0u || width == 0u) {
        return 0;
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return 0;
    }
    if (rows > 2147483647u) {
        return 0;
    }
    mimo26f_mtp78_normed_ref_kernel<<<rows, kRefThreads, 0, stream>>>(x, w, out, rows, width, eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
