/* GLM-5.3 RMSNorm device kernel (the first of the three device-step primitives).
 *
 * `eps` is an explicit runtime argument, never a compile-time default: the trunk
 * norms use `config.rms_norm_eps` (1e-5) while `q_a_layernorm` / `kv_a_layernorm`
 * use the upstream module's 1e-6 default (norm.rs, CLASS_DEFAULT_EPS). A default
 * here is exactly how the two families would silently collapse into one.
 *
 * The divide-by-root form matches the host twin (`norm.rs::rms_norm_host`) in
 * operation order, so the only remaining difference is the reduction shape:
 * host is a sequential f64 sum, this kernel is a 256-way f32 tree. The operator
 * contract (O1) is fp32 reduction, and the judgement band is D1, not EXACT.
 *
 * `--use_fast_math` is global (build.rs), so `sqrtf` and `/` would become
 * approximate; the explicit `__fadd_rn` / `__fmul_rn` / `__fsqrt_rn` /
 * `__fdiv_rn` intrinsics pin every step to one IEEE-754 round-to-nearest op.
 * Caveat: `-ftz=true` flushes f32 subnormals, so "identical to the
 * host twin" holds over the non-subnormal range only.
 */
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kThreads = 256;

/* `ss_out` is the additive diagnostic tap: when it is non-null the kernel stores the raw
 * pre-sqrt sum of squares (the 256-slot f32 tree result at `reduction[0]`) into it, one
 * value per row. The product entry `mimo26f_rms_norm` always passes `nullptr`, so the product
 * arithmetic and the product launch are unchanged; the probe entry `mimo26f_rms_norm_probe`
 * passes a real buffer. This is deliberately the *same* kernel rather than a second probe
 * kernel: a duplicated reduction could drift from the product reduction and would then
 * answer the wrong question. The tap reads `reduction[0]` after the final `__syncthreads()`,
 * so it observes exactly the value the `mean` / `denom` steps below consume. */
__global__ void mimo26f_rms_norm_kernel(const float* __restrict__ x,
                                      const float* __restrict__ w,
                                      float* __restrict__ out,
                                      float* __restrict__ ss_out,
                                      uint32_t rows, uint32_t width, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* xrow = x + (size_t)row * width;
    float* orow = out + (size_t)row * width;

    __shared__ float reduction[kThreads];
    float local = 0.0f;
    for (uint32_t i = threadIdx.x; i < width; i += kThreads) {
        const float v = xrow[i];
        local = __fadd_rn(local, __fmul_rn(v, v));
    }
    reduction[threadIdx.x] = local;
    __syncthreads();
    for (unsigned off = kThreads / 2u; off > 0u; off >>= 1) {
        if (threadIdx.x < off) {
            reduction[threadIdx.x] =
                __fadd_rn(reduction[threadIdx.x], reduction[threadIdx.x + off]);
        }
        __syncthreads();
    }

    if (ss_out != nullptr && threadIdx.x == 0u) {
        ss_out[row] = reduction[0];
    }

    const float mean = __fdiv_rn(reduction[0], (float)width);
    const float denom = __fsqrt_rn(__fadd_rn(mean, eps));
    for (uint32_t i = threadIdx.x; i < width; i += kThreads) {
        orow[i] = __fmul_rn(__fdiv_rn(xrow[i], denom), w[i]);
    }
}

}  // namespace

extern "C" int mimo26f_rms_norm(cudaStream_t stream, const float* x, const float* w, float* out,
                              uint32_t rows, uint32_t width, float eps) {
    if (x == nullptr || w == nullptr || out == nullptr || rows == 0u || width == 0u) {
        return 0;
    }
    /* Same guard as the host twin: eps must be a positive finite value. */
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return 0;
    }
    /* gridDim.x is capped at 2**31 - 1; rows above that cannot be launched. */
    if (rows > 2147483647u) {
        return 0;
    }
    mimo26f_rms_norm_kernel<<<rows, kThreads, 0, stream>>>(x, w, out, nullptr, rows, width, eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

/* Additive diagnostic entry (device probe): identical to `mimo26f_rms_norm` except that the
 * caller supplies an `ss_out` buffer of `rows` f32 values, into which the kernel stores the
 * pre-sqrt sum of squares it actually reduced. `ss_out == nullptr` is refused rather than
 * silently degenerating to the product entry, so a caller that asked for the tap cannot get
 * a launch that did not write it. The output `out` is computed by the same instructions in
 * the same order as the product entry, so tapping the reduction does not perturb it. */
extern "C" int mimo26f_rms_norm_probe(cudaStream_t stream, const float* x, const float* w,
                                    float* out, float* ss_out, uint32_t rows, uint32_t width,
                                    float eps) {
    if (x == nullptr || w == nullptr || out == nullptr || ss_out == nullptr || rows == 0u ||
        width == 0u) {
        return 0;
    }
    if (!std::isfinite(eps) || eps <= 0.0f) {
        return 0;
    }
    if (rows > 2147483647u) {
        return 0;
    }
    mimo26f_rms_norm_kernel<<<rows, kThreads, 0, stream>>>(x, w, out, ss_out, rows, width, eps);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
