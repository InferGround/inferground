/* GLM-5.3 dynamic per-token x 128-column FP8 activation quantisation.
 *
 * Contract, mirroring the upstream
 * C++ kernel `csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu`:
 *
 *   amax  = max(1e-10, max|x| over the 128-column group)
 *   scale = amax / 448                        (F32)
 *         | 2**ceil(log2(max(|scale|, 1e-10))) (UE8M0)
 *   q     = clamp(x / scale, -448, 448) -> e4m3, round to nearest even
 *
 * Three exactness choices, each deliberate:
 *
 *   * `__fdiv_rn` for both divisions. `--use_fast_math` is on (build.rs) and would
 *     otherwise turn `/` into an approximate reciprocal, which would make the
 *     device disagree with the host twin bit for bit on exactly the values the
 *     judgement gate compares.
 *   * the UE8M0 coercion is exponent-field bit math, not `exp2f(ceilf(log2f(...)))`,
 *     for the same reason; it is the same derivation as the host twin.
 *   * the narrowing uses `__nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)`,
 *     i.e. `cvt.rn.satfinite`, which is what the upstream `DST_DTYPE(q)` does.
 *
 * Layout: one thread block per (row, 128-column group), 128 threads, shared-memory
 * max reduction. Correctness first; the shape is small enough that a later wave can
 * revisit occupancy without touching the arithmetic.
 */
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr float kEps = 1.0e-10f;

/* Smallest power of two >= |x|; 0 for 0. Exponent-field arithmetic, so it is
 * exact and identical to the host twin (no log2f/exp2f involved). */
__device__ __forceinline__ float mimo26f_ceil_to_ue8m0(float x) {
    const float a = fabsf(x);
    if (a == 0.0f) {
        return 0.0f;
    }
    const uint32_t bits = __float_as_uint(a);
    const uint32_t exp_field = (bits >> 23) & 0xFFu;
    const uint32_t mant_field = bits & 0x7FFFFFu;
    int e;
    bool exact_pow2;
    if (exp_field == 0u) {
        const int p = 31 - __clz(mant_field); /* highest set bit */
        e = p - 149;
        exact_pow2 = (mant_field == (1u << p));
    } else {
        e = (int)exp_field - 127;
        exact_pow2 = (mant_field == 0u);
    }
    const int exponent = exact_pow2 ? e : e + 1;
    if (exponent < -149) {
        return 0.0f;
    }
    if (exponent < -126) {
        return __uint_as_float(1u << (exponent + 149));
    }
    return __uint_as_float((uint32_t)(exponent + 127) << 23);
}

__device__ __forceinline__ float mimo26f_bf16_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__global__ void mimo26f_act_quant_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                                       float* __restrict__ s, uint32_t cols,
                                       uint32_t groups_per_row, uint32_t ue8m0) {
    const uint32_t group_id = blockIdx.x;
    const uint32_t row = group_id / groups_per_row;
    const uint32_t group = group_id % groups_per_row;
    const uint32_t base = row * cols + group * 128u;

    const float value = mimo26f_bf16_to_f32(x[base + threadIdx.x]);

    __shared__ float reduction[128];
    reduction[threadIdx.x] = fmaxf(kEps, fabsf(value));
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
        if ((int)threadIdx.x < offset) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }

    float scale = __fdiv_rn(reduction[0], kE4m3Max);
    if (ue8m0 != 0u) {
        scale = mimo26f_ceil_to_ue8m0(fmaxf(fabsf(scale), kEps));
    }

    float quantized = __fdiv_rn(value, scale);
    quantized = fminf(fmaxf(quantized, -kE4m3Max), kE4m3Max);
    q[base + threadIdx.x] = (uint8_t)__nv_cvt_float_to_fp8(quantized, __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x == 0u) {
        s[(size_t)row * groups_per_row + group] = scale;
    }
}

}  // namespace

extern "C" int mimo26f_act_quant_dynamic(cudaStream_t stream, const uint16_t* x, uint8_t* q, float* s,
                                       uint32_t rows, uint32_t cols, uint32_t ue8m0) {
    if (x == nullptr || q == nullptr || s == nullptr || rows == 0u || cols == 0u) {
        return 0;
    }
    /* Upstream asserts the same divisibility; activation rows have no partial
     * trailing group, so padding is never correct here. */
    if (cols % 128u != 0u) {
        return 0;
    }
    const uint32_t groups_per_row = cols / 128u;
    const uint32_t blocks = rows * groups_per_row;
    mimo26f_act_quant_kernel<<<blocks, 128, 0, stream>>>(x, q, s, cols, groups_per_row, ue8m0);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

/* ---------------------------------------------------------------------------
 * The F32 activation-quantisation entry of the opt-in w8a8 path.
 *
 * The bf16 entry above keeps its bytes; this is a second entry with the same
 * 1x128 dynamic per-token rule applied to f32 activations, because the engine's
 * hidden state is f32 and narrowing it to bf16 first would add a rounding step
 * the vLLM comparison does not have (spec D-W1-3).
 *
 * The arithmetic is the same instruction sequence as the bf16 kernel, value for
 * value, so `quantize_f32_device_form` in `src/mimo26f/act_quant.rs` (a
 * step-by-step transcription used by the CPU-only judgement) and this kernel
 * compute the same `q` bytes and `s` bits (gate G-P6-1.0):
 *
 *   amax  = fmaxf(1e-10, |x|) per lane, then a shared-memory max tree
 *   scale = __fdiv_rn(amax, 448)                 (f32 scale, use_ue8m0 = false)
 *         | mimo26f_ceil_to_ue8m0(fmaxf(|scale|, 1e-10))   (the A/B ue8m0 state)
 *   q     = __nv_cvt_float_to_fp8(fminf(fmaxf(__fdiv_rn(x, scale), -448), 448),
 *                                 __NV_SATFINITE, __NV_E4M3)
 *
 * Non-finite activations are refused by the launch site (the host twin checks
 * the row before the launch), so every value inside the kernel is finite: the
 * max tree is then order-independent and matches the host's running max bit for
 * bit. This is the same precondition the bf16 entry's host twin documents.
 * ------------------------------------------------------------------------- */

namespace {

__global__ void mimo26f_act_quant_f32_kernel(const float* __restrict__ x, uint8_t* __restrict__ q,
                                           float* __restrict__ s, uint32_t cols,
                                           uint32_t groups_per_row, uint32_t ue8m0) {
    const uint32_t group_id = blockIdx.x;
    const uint32_t row = group_id / groups_per_row;
    const uint32_t group = group_id % groups_per_row;
    const uint32_t base = row * cols + group * 128u;

    const float value = x[base + threadIdx.x];

    __shared__ float reduction[128];
    reduction[threadIdx.x] = fmaxf(kEps, fabsf(value));
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
        if ((int)threadIdx.x < offset) {
            reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + offset]);
        }
        __syncthreads();
    }

    float scale = __fdiv_rn(reduction[0], kE4m3Max);
    if (ue8m0 != 0u) {
        scale = mimo26f_ceil_to_ue8m0(fmaxf(fabsf(scale), kEps));
    }

    float quantized = __fdiv_rn(value, scale);
    quantized = fminf(fmaxf(quantized, -kE4m3Max), kE4m3Max);
    q[base + threadIdx.x] = (uint8_t)__nv_cvt_float_to_fp8(quantized, __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x == 0u) {
        s[(size_t)row * groups_per_row + group] = scale;
    }
}

}  // namespace

extern "C" int mimo26f_act_quant_f32_dynamic(cudaStream_t stream, const float* x, uint8_t* q,
                                           float* s, uint32_t rows, uint32_t cols, uint32_t ue8m0) {
    if (x == nullptr || q == nullptr || s == nullptr || rows == 0u || cols == 0u) {
        return 0;
    }
    /* Same refusal as the bf16 entry: a 1x128 group grid has no partial group. */
    if (cols % 128u != 0u) {
        return 0;
    }
    const uint32_t groups_per_row = cols / 128u;
    const uint32_t blocks = rows * groups_per_row;
    mimo26f_act_quant_f32_kernel<<<blocks, 128, 0, stream>>>(x, q, s, cols, groups_per_row, ue8m0);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
