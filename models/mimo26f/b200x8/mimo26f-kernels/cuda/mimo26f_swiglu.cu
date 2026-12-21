/* GLM-5.3 silu(gate) * up -- the dense layers and the shared expert.
 *
 * There is deliberately no clamp: the GLM-5.3 checkpoint's activation path has none
 * (oracle.swiglu_mlp:434), unlike the DSV4 line's Q8 shared-expert path which clamps.
 */
#include <cstdint>
#include <cuda_runtime.h>

__global__ void mimo26f_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const float g = gate[i];
        /* Explicit round-to-nearest add/divide. This TU is compiled WITHOUT
         * --use_fast_math (build.rs splits it into its own cc::Build target), so `expf`
         * is the exact CUDA libm call and no `.FTZ` is attached to the arithmetic. The
         * `__fdiv_rn` is the source-level anchor: a real division, never reciprocal
         * multiply. */
        out[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), up[i]);
    }
}

extern "C" int mimo26f_swiglu(cudaStream_t stream, const float* gate, const float* up, float* out,
                            size_t n) {
    if (gate == nullptr || up == nullptr || out == nullptr || n == 0u) {
        return 0;
    }
    const int threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    mimo26f_swiglu_kernel<<<(unsigned)blocks, threads, 0, stream>>>(gate, up, out, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
