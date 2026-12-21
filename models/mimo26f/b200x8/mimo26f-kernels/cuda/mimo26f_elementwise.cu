/* GLM-5.3 element-wise device glue (the device decode primitives).
 *
 * Five primitives plus the `k_nope || k_rot` head-slice glue that `expand_kv`
 * needs. `silu(gate) * up` is deliberately absent: the MoE kernels already ship it as
 * `cuda/mimo26f_swiglu.cu` and the Rust entry is re-exported, not reimplemented.
 *
 * Exactness contract: every arithmetic step that the host twin
 * also performs is pinned with an explicit intrinsic, because `--use_fast_math`
 * is global (build.rs) and would otherwise contract `a + b * c` into one FMA or
 * turn `/` into an approximate reciprocal. The payoff is a bit-exact comparison
 * against the host twins over the non-subnormal range (the `-ftz=true` caveat).
 *
 * Each entry point takes the stream explicitly and returns 1 on success, 0 on a
 * rejected argument or a launch failure, matching src/error.rs.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kThreads = 256;

/* Grid-stride over `n` f32 elements. */
__global__ void mimo26f_add_in_place_kernel(float* __restrict__ dst,
                                          const float* __restrict__ src, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __fadd_rn(dst[i], src[i]);
    }
}

/* One f64 multiply and one f64 add, both explicitly rounded: a bare
 * `acc[i] += weight * (double)src[i]` is contracted into a single f64 FMA under
 * `--fmad=true`, which is a different (1 ulp) value and breaks the EXACT gate. */
__global__ void mimo26f_accumulate_scaled_kernel(double* __restrict__ acc,
                                               const float* __restrict__ src,
                                               double weight, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        acc[i] = __dadd_rn(acc[i], __dmul_rn(weight, (double)src[i]));
    }
}

/* f64 -> f32: the C cast is round-to-nearest-even, the same rule as Rust `as`. */
__global__ void mimo26f_narrow_f64_f32_kernel(const double* __restrict__ acc,
                                            float* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        out[i] = (float)acc[i];
    }
}

/* f32 -> bf16 with an explicit RNE intrinsic (not the default-rounding spelling,
 * so the intent -- and the negative mutation point -- is in the source). */
__global__ void mimo26f_narrow_f32_bf16_kernel(const float* __restrict__ x,
                                             uint16_t* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
    }
}

/* Constant write. Exists so the BF16 indexer row's unit scale can be produced
 * inside a capture window, where `DeviceBuf::write` is illegal (I-G3). */
__global__ void mimo26f_fill_f32_kernel(float* __restrict__ dst, float value, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = value;
    }
}

/* `keys[r, h, 0..qk_nope) = expanded[r, h, 0..qk_nope)`,
 * `keys[r, h, qk_nope..qk_head) = rot[r, 0..qk_rope)`,
 * `values[r, h, :] = expanded[r, h, qk_nope..qk_nope+v_head)`.
 *
 * This is the concat/head-slice half of `expand_kv` (host twin
 * `elementwise::concat_k_nope_rot_host`, mirroring forward.rs:1042-1052): pure
 * byte-preserving moves, no arithmetic, hence EXACT. */
__global__ void mimo26f_concat_k_nope_rot_kernel(const float* __restrict__ expanded,
                                               const float* __restrict__ rot,
                                               float* __restrict__ keys,
                                               float* __restrict__ values, uint32_t rows,
                                               uint32_t heads, uint32_t qk_nope,
                                               uint32_t qk_rope, uint32_t v_head) {
    const uint32_t qk_head = qk_nope + qk_rope;
    const uint32_t per_head = qk_nope + v_head;
    const size_t total = (size_t)rows * heads * ((size_t)qk_head + v_head);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint32_t dim = (uint32_t)(i % ((size_t)qk_head + v_head));
        const size_t rh = i / ((size_t)qk_head + v_head);
        const uint32_t head = (uint32_t)(rh % heads);
        const uint32_t row = (uint32_t)(rh / heads);
        const float* src = expanded + ((size_t)row * heads + head) * per_head;
        if (dim < qk_nope) {
            keys[((size_t)row * heads + head) * qk_head + dim] = src[dim];
        } else if (dim < qk_head) {
            keys[((size_t)row * heads + head) * qk_head + dim] =
                rot[(size_t)row * qk_rope + (dim - qk_nope)];
        } else {
            values[((size_t)row * heads + head) * v_head + (dim - qk_head)] =
                src[qk_nope + (dim - qk_head)];
        }
    }
}

/* Grid for the grid-stride kernels: enough blocks to cover `n`, capped at the
 * CUDA gridDim.x limit (the loop makes a smaller grid correct, only slower). */
unsigned grid_for(size_t n) {
    size_t blocks = (n + kThreads - 1u) / kThreads;
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    if (blocks == 0u) {
        blocks = 1u;
    }
    return (unsigned)blocks;
}

}  // namespace

extern "C" int mimo26f_add_in_place(cudaStream_t stream, float* dst, const float* src, size_t n) {
    if (dst == nullptr || src == nullptr || n == 0u) {
        return 0;
    }
    mimo26f_add_in_place_kernel<<<grid_for(n), kThreads, 0, stream>>>(dst, src, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_accumulate_scaled(cudaStream_t stream, double* acc, const float* src,
                                       double weight, size_t n) {
    if (acc == nullptr || src == nullptr || n == 0u) {
        return 0;
    }
    mimo26f_accumulate_scaled_kernel<<<grid_for(n), kThreads, 0, stream>>>(acc, src, weight, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_narrow_f64_f32(cudaStream_t stream, const double* acc, float* out, size_t n) {
    if (acc == nullptr || out == nullptr || n == 0u) {
        return 0;
    }
    mimo26f_narrow_f64_f32_kernel<<<grid_for(n), kThreads, 0, stream>>>(acc, out, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_narrow_f32_bf16(cudaStream_t stream, const float* x, uint16_t* out,
                                     size_t n) {
    if (x == nullptr || out == nullptr || n == 0u) {
        return 0;
    }
    mimo26f_narrow_f32_bf16_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, out, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_fill_f32(cudaStream_t stream, float* dst, float value, size_t n) {
    if (dst == nullptr || n == 0u) {
        return 0;
    }
    mimo26f_fill_f32_kernel<<<grid_for(n), kThreads, 0, stream>>>(dst, value, n);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_concat_k_nope_rot(cudaStream_t stream, const float* expanded,
                                       const float* rot, float* keys, float* values, uint32_t rows,
                                       uint32_t heads, uint32_t qk_nope, uint32_t qk_rope,
                                       uint32_t v_head) {
    if (expanded == nullptr || rot == nullptr || keys == nullptr || values == nullptr ||
        rows == 0u || heads == 0u || qk_nope == 0u || qk_rope == 0u || v_head == 0u) {
        return 0;
    }
    const size_t total = (size_t)rows * heads * ((size_t)qk_nope + qk_rope + v_head);
    mimo26f_concat_k_nope_rot_kernel<<<grid_for(total), kThreads, 0, stream>>>(
        expanded, rot, keys, values, rows, heads, qk_nope, qk_rope, v_head);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
