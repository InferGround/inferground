/* w5_kvnorm_cuda.cu - device path for d41f_kv_norm_rope.
 *
 * What is new here, and what is not
 * ---------------------------------
 * The arithmetic is the `fused_transform` pipeline, which is the port of
 * the one upstream call that builds the prefill kv tensor
 * (deepinfer/model_executor/models/v4_modules/attn.py:404-437 ->
 * layers/tilelang_ops/fused_transform.py). Its host oracle lives in
 * csrc/w4c_fused2_ops.cpp and is the single written definition of the
 * per-element expressions; this kernel reproduces that definition expression
 * for expression, so an on-device parity run can compare bytes.
 *
 * Why a body here instead of a call to d41f_fused_transform
 * --------------------------------------------------------
 * The compiled variant set (csrc/cuda/w4c_fused2_cuda.cu:kTransformTuples)
 * has exactly one tuple with the kv rope shape (head_dim 512, rotary_dim 64,
 * offset 448, interleaved, eps 1e-6) and that tuple is the *paged cache* one:
 * its dispatch requires `cache_quantized_dtype == 1`, `cache_elements_per_sf ==
 * 32`, `cache_do_cast == 1`, `cache_token_interleaved == 1` and `block_size ==
 * 64` before it will launch. This entry has no cache (the prefill attention
 * reads the tensor directly), so that variant is unreachable from here and the
 * no-cache shape has no compiled export. Hence a kernel body: it is the missing
 * device shape of an existing arithmetic, not a third implementation of it.
 *
 * Differences from the fused_transform *device* variant, both deliberate:
 *   - rstd uses `1.0f / sqrtf(ms + eps)` (correctly rounded), not the exported
 *     kernel's approximate `rsqrtf`, so the device result matches the host
 *     oracle's `1.0f / std::sqrt(...)` bit for bit. This entry is a per-token
 *     transform of one 512-wide row, not a hot GEMM epilogue.
 *   - the reduction replicates the oracle's shape exactly: 32 chunk lanes of 16
 *     elements (even/odd ascending partial sums, then even + odd) followed by
 *     the xor tree of masks 16, 8, 4, 2, 1. Every lane ends with the same bits,
 *     so a single broadcast is faithful.
 *
 * No host-side data access: the shared gate is descriptor-only
 * (d41f_int_kv_norm_rope_validate) and the positions-value check lives in the
 * oracle, per the rule quoted in csrc/cuda/w4c_fused2_cuda.cu:64-67. The
 * first version of this file called the combined gate and crashed the host on
 * the device by reading a cudaMalloc'd positions buffer.
 *
 * Build: DS41F_WITH_CUDA_OPS=1 compiles every csrc/cuda/*.cu with nvcc and
 * `-gencode arch=compute_100a,code=sm_100a` (build.rs). This file includes no
 * TileLang export, so it needs no manifest and no CUTLASS include.
 */

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_kvnorm.h"
#include "d41f_internal.h"

namespace {

/* --- error channel, same shape as the other launchers ------------------- */

void clear_error() { cudaGetLastError(); }

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) {
        return D41F_OK;
    }
    return failf(D41F_ERR_BACKEND, "%s: %s launch failed: %s", entry, variant,
                 cudaGetErrorString(error));
}

/* --- scalar conversions, matching the oracle's helpers ------------------- */

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float value) {
    const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
    return *reinterpret_cast<const uint16_t *>(&rounded);
}

/* tilelang_ops/quant.py::ue8m0_exp_scale, bit for bit (the host oracle spells it
 * out at csrc/w4b_quant_ops.cpp:169-174):
 *   return -reinterpret(int32, ((reinterpret(uint32, scale) - 1) >> 23) + 1 - 127)
 */
__device__ __forceinline__ int32_t ue8m0_exp_scale(float scale) {
    const uint32_t bits = __float_as_uint(scale);
    const uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

__device__ __forceinline__ float exp_to_f32(int32_t exponent) {
    const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    return __uint_as_float(bits);
}

/* e4m3 round-to-nearest-even with saturation at 448, the shim's
 * `f32_to_fp8_e4m3`; the CUDA intrinsic is the definition both ports follow. */
__device__ __forceinline__ uint8_t f32_to_e4m3(float value) {
    return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t value) {
    const __half widened = __nv_cvt_fp8_to_halfraw(value, __NV_E4M3);
    return __half2float(widened);
}

/* --- the kernel --------------------------------------------------------- */

constexpr int32_t kHeadDim = D41F_KV_NORM_ROPE_HEAD_DIM; /* 512 */
constexpr int32_t kRopeDim = D41F_KV_NORM_ROPE_ROPE_DIM; /* 64  */
constexpr int32_t kRopeOffset = D41F_KV_NORM_ROPE_OFFSET; /* 448 */
constexpr int32_t kHalf = kRopeDim / 2;                   /* 32  */
constexpr int32_t kChunks = kHeadDim / 16;                /* 32  */
constexpr int32_t kThreads = 128;
constexpr int32_t kColsPerThread = kHeadDim / kThreads;   /* 4   */
constexpr int32_t kGroup = D41F_KV_NORM_ROPE_CAST_GROUP;  /* 32  */
constexpr int32_t kGroups = kHeadDim / kGroup;            /* 16  */
constexpr float kFP8E4M3Max = 448.0f;
constexpr float kFP8AmaxMargin = 1e-4f;

/* One block per token; `normed` holds the current row as f32 but only ever the
 * bf16-rounded values, exactly like the oracle's `current` register block. */
template <bool NativeRsqrt>
__global__ __launch_bounds__(kThreads) void kv_norm_rope_kernel(
    const uint16_t *__restrict__ x, int64_t in_stride0, const uint16_t *__restrict__ weight,
    const int32_t *__restrict__ positions, const float *__restrict__ cos_sin_cache,
    int64_t cache_stride, uint16_t *__restrict__ out, float norm_eps, int32_t cast_back,
    int64_t num_tokens,
    /* decode store: the token-interleaved 528-byte record, or all-null when the
     * caller is the prefill path. cache_sf's block stride equals the value view's
     * (one byte per scale), and its base is the value base + 512. */
    uint8_t *__restrict__ cache_quant, uint8_t *__restrict__ cache_sf,
    const int32_t *__restrict__ slot_mapping, int32_t cache_num_blocks,
    int32_t cache_block_size, int64_t cache_block_stride, int64_t cache_value_token_stride,
    int64_t cache_scale_token_stride,
    /* where this token's row lands inside `out`; null means row `token` */
    const int32_t *__restrict__ out_row_offset) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    if (token >= num_tokens) {
        return;
    }
    __shared__ float normed[kHeadDim];
    __shared__ float rstd_shared;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint16_t *x_row = x + token * in_stride0;

    /* The scheduler's slot for this token; -1 (or out of range) stores nothing,
     * exactly like the fused transform's cache gate. */
    uint8_t *quant_row = nullptr;
    uint8_t *scale_row = nullptr;
    if (cache_quant != nullptr && slot_mapping != nullptr) {
        const int32_t slot = slot_mapping[token];
        if (slot >= 0 && slot < cache_num_blocks * cache_block_size) {
            const int64_t block = slot / cache_block_size;
            const int64_t row = slot - block * cache_block_size;
            quant_row = cache_quant + block * cache_block_stride + row * cache_value_token_stride;
            scale_row = cache_sf + block * cache_block_stride + row * cache_scale_token_stride;
        }
    }

    /* --- 1. RMSNorm: chunk partials, xor tree, rstd --------------------- */
    if (tid < kChunks) {
        float even = 0.0f;
        float odd = 0.0f;
        const int32_t base = tid * 16;
#pragma unroll
        for (int32_t k = 0; k < 16; ++k) {
            const float v = bf16_to_f32(x_row[base + k]);
            const float square = v * v;
            if ((k & 1) == 0) {
                even += square;
            } else {
                odd += square;
            }
        }
        float sum = even + odd;
        /* The oracle's snapshot tree: next[i] = cur[i] + cur[i ^ mask]. All lanes
         * converge to the same bits, so the shuffle tree needs no broadcast of a
         * "master" lane; any lane's result is the tree result. */
#pragma unroll
        for (int32_t mask = kChunks / 2; mask >= 1; mask >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
        }
        if (tid == 0) {
            const float mean_square = sum / static_cast<float>(kHeadDim);
            // Fixed DeepInfer fused_transform.py:351 uses T.rsqrt. Keep the
            // old expression in a separate compile-time mode for exact controls.
            if constexpr (NativeRsqrt) {
                rstd_shared = rsqrtf(mean_square + norm_eps);
            } else {
                rstd_shared = 1.0f / sqrtf(mean_square + norm_eps);
            }
        }
    }
    __syncthreads();

    /* --- 2. weighted normalisation, rounded to bf16 ---------------------- */
    const float rstd = rstd_shared;
#pragma unroll
    for (int32_t c = 0; c < kColsPerThread; ++c) {
        const int32_t col = tid * kColsPerThread + c;
        const float xv = bf16_to_f32(x_row[col]);
        const float wv = bf16_to_f32(weight[col]);
        normed[col] = bf16_to_f32(f32_to_bf16(xv * rstd * wv));
    }
    __syncthreads();

    /* --- 3. interleaved rope over the suffix [448, 512) ------------------ */
    if (tid < kHalf) {
        const int32_t position = positions[token];
        const float *row = cos_sin_cache + static_cast<int64_t>(position) * cache_stride;
        const float c = row[tid];
        const float s = row[kHalf + tid];
        const int32_t base = kRopeOffset + 2 * tid;
        const float x0 = normed[base];
        const float x1 = normed[base + 1];
        const float y0 = __fmaf_rn(x0, c, -(x1 * s));
        const float y1 = __fmaf_rn(x0, s, x1 * c);
        normed[base] = bf16_to_f32(f32_to_bf16(y0));
        normed[base + 1] = bf16_to_f32(f32_to_bf16(y1));
    }
    __syncthreads();

    /* A run that feeds several sources into one `out` block says where the
     * rows land through this scalar, not through a per-source view pointer - the
     * value is read here, while a view pointer would be fixed inside a captured
     * graph. Null keeps the original contract. */
    const int64_t out_row_index =
        out_row_offset != nullptr ? static_cast<int64_t>(*out_row_offset) + token : token;
    uint16_t *out_row = out + out_row_index * kHeadDim;
    if (cast_back == 0) {
        /* bf16_stage == transform: the normed+roped row, already bf16. */
#pragma unroll
        for (int32_t c = 0; c < kColsPerThread; ++c) {
            const int32_t col = tid * kColsPerThread + c;
            out_row[col] = f32_to_bf16(normed[col]);
        }
        return;
    }

    /* --- 4. cast_back: e4m3 per 32 channels with a ue8m0 scale ---------- */
    if (tid < kGroups) {
        const int32_t base = tid * kGroup;
        float amax = 0.0f;
#pragma unroll
        for (int32_t k = 0; k < kGroup; ++k) {
            amax = fmaxf(amax, fabsf(normed[base + k]));
        }
        const float clipped = fmaxf(amax, kFP8AmaxMargin);
        const int32_t exponent = -ue8m0_exp_scale(clipped * (1.0f / kFP8E4M3Max));
        /* bf16 with bit pattern (127 - exponent) << 7 == 2^-exponent. */
        const uint16_t multiplier_bits = static_cast<uint16_t>((127 - exponent) << 7);
        const float multiplier = bf16_to_f32(multiplier_bits);
        const float sf = exp_to_f32(exponent);
#pragma unroll
        for (int32_t k = 0; k < kGroup; ++k) {
            const int32_t col = base + k;
            const float scaled = bf16_to_f32(f32_to_bf16(normed[col] * multiplier));
            const uint8_t quantised = f32_to_e4m3(scaled);
            if (quant_row != nullptr) {
                quant_row[col] = quantised;
            }
            out_row[col] = f32_to_bf16(e4m3_to_f32(quantised) * sf);
        }
        if (scale_row != nullptr) {
            /* ue8m0: the scale byte is the biased exponent (w4b_quant_ops.cpp:169-174) */
            scale_row[tid] = static_cast<uint8_t>(exponent + 127);
        }
    }
}

/* --- the compressor's pre-RoPE norm, one thread per row ------------------ */

constexpr int32_t kPreRopeThreads = 128;

/* bf16 rounding with the host loop's exact expression (tapio::f32_to_bf16):
 * round to nearest even, and quiet a NaN instead of letting the carry run into
 * the exponent. __float2bfloat16_rn agrees for finite inputs, but this entry's
 * contract is the host loop's bits, so the expression is written out. */
__device__ __forceinline__ uint16_t f32_to_bf16_host(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round) >> 16);
}

/* One thread owns one row and accumulates its 512 squares in index order.
 * csrc/d41f_abi_kvnorm.h states why the order is the contract; the intrinsic
 * forms pin both roundings (the product and the add) and the root and the
 * reciprocal, so neither -ffp-contract nor -use_fast_math in a caller's build
 * can change the result. There is no shared memory and no second thread per
 * row: the sum is sequential by construction, not by a reduction tree. */
__global__ __launch_bounds__(kPreRopeThreads) void kv_norm_pre_rope_kernel(
    const uint16_t *__restrict__ x, int64_t in_stride0, const uint16_t *__restrict__ weight,
    uint16_t *__restrict__ out, float *__restrict__ row_scale, float norm_eps, int64_t rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const uint16_t *x_row = x + row * in_stride0;
    float sum = 0.0f;
    for (int32_t d = 0; d < kHeadDim; ++d) {
        const float v = bf16_to_f32(x_row[d]);
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    const float mean = __fdiv_rn(sum, static_cast<float>(kHeadDim));
    const float rstd = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, norm_eps)));
    if (row_scale != nullptr) {
        row_scale[row] = rstd;
    }
    uint16_t *out_row = out + row * kHeadDim;
    for (int32_t d = 0; d < kHeadDim; ++d) {
        const float xv = bf16_to_f32(x_row[d]);
        const float wv = bf16_to_f32(weight[d]);
        out_row[d] = f32_to_bf16_host(__fmul_rn(__fmul_rn(xv, rstd), wv));
    }
}

}  // namespace

/* Probe for the on-device parity test: 1 only when this TU is linked, i.e. only in
 * a DS41F_WITH_CUDA_OPS=1 build. A parity run asserts it, so "the device path
 * was active" is checked instead of assumed (the false-green
 * lesson: without the switch d41f_<op> *is* the host reference). */
extern "C" int32_t d41f_kv_norm_rope_device_active(void) { return 1; }

template <bool NativeRsqrt>
static int32_t launch_kv_norm_rope(const d41f_kv_norm_rope_args *args, void *stream) {
    constexpr const char *entry = "d41f_kv_norm_rope";
    d41f_kv_norm_rope_plan plan{};
    int32_t rc = d41f_int_kv_norm_rope_validate(args, &plan);
    if (rc != D41F_OK) {
        return rc;
    }
    if (plan.n == 0) {
        return D41F_OK;
    }
    clear_error();
    const uint32_t blocks = static_cast<uint32_t>(plan.n);
    uint8_t *cache_quant = plan.store != 0 ? static_cast<uint8_t *>(args->cache_quant->data)
                                           : nullptr;
    uint8_t *cache_sf =
        plan.store != 0 ? static_cast<uint8_t *>(args->cache_sf->data) : nullptr;
    const int32_t *slot_mapping =
        plan.store != 0 ? static_cast<const int32_t *>(args->slot_mapping->data) : nullptr;
    kv_norm_rope_kernel<NativeRsqrt><<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t *>(args->kv->data), plan.in_stride0,
        static_cast<const uint16_t *>(args->weight->data),
        static_cast<const int32_t *>(args->positions->data),
        static_cast<const float *>(args->cos_sin_cache->data), plan.cache_stride0,
        static_cast<uint16_t *>(args->out->data), plan.norm_eps, plan.cast_back, plan.n,
        cache_quant, cache_sf, slot_mapping, plan.cache_num_blocks, plan.cache_block_size,
        plan.cache_block_stride, plan.cache_token_stride, plan.cache_sf_token_stride,
        args->out_row_offset != nullptr ? static_cast<const int32_t *>(args->out_row_offset->data)
                                        : nullptr);
    if (plan.cast_back == 0) {
        return launch_error(entry, "kv_norm_rope_bf16");
    }
    if (plan.store != 0) {
        return launch_error(entry, "kv_norm_rope_e4m3_cast_back_store");
    }
    return launch_error(entry, "kv_norm_rope_e4m3_cast_back");
}

extern "C" int32_t d41f_kv_norm_rope(const d41f_kv_norm_rope_args *args, void *stream) {
    return launch_kv_norm_rope<false>(args, stream);
}

extern "C" int32_t d41f_kv_norm_rope_mode(const d41f_kv_norm_rope_args *args,
                                        void *stream, int32_t native_rsqrt) {
    if (native_rsqrt != 0 && native_rsqrt != 1) {
        d41f_internal_set_error("kv_norm_rope_mode: native_rsqrt must be 0 or 1");
        return D41F_ERR_INVALID;
    }
    return native_rsqrt == 0 ? launch_kv_norm_rope<false>(args, stream)
                             : launch_kv_norm_rope<true>(args, stream);
}

/* Probe for the on-device parity run: 1 only when this TU is linked, i.e. only in a
 * DS41F_WITH_CUDA_OPS=1 build. A run asserts it so "the device body ran" is
 * checked instead of assumed (the false-green lesson quoted above). */
extern "C" int32_t d41f_kv_norm_pre_rope_device_active(void) { return 1; }

/* The host loop's order on the device: csrc/d41f_abi_kvnorm.h states the
 * contract, csrc/d41f_kvnorm_ops.cpp (d41f_kv_norm_pre_rope_ref) is the same
 * loop, and the two must produce identical bits for the same descriptors. The
 * gate is descriptor-only, so this launcher never touches a tensor's data on
 * the host. */
extern "C" int32_t d41f_kv_norm_pre_rope(const d41f_kv_norm_pre_rope_args *args,
                                         void *stream) {
    constexpr const char *entry = "d41f_kv_norm_pre_rope";
    d41f_kv_norm_pre_rope_plan plan{};
    int32_t rc = d41f_int_kv_norm_pre_rope_validate(args, &plan);
    if (rc != D41F_OK) {
        return rc;
    }
    if (plan.n == 0) {
        return D41F_OK;
    }
    clear_error();
    const int64_t blocks = (plan.n + kPreRopeThreads - 1) / kPreRopeThreads;
    kv_norm_pre_rope_kernel<<<static_cast<uint32_t>(blocks), kPreRopeThreads, 0,
                              static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t *>(args->x->data), plan.in_stride0,
        static_cast<const uint16_t *>(args->weight->data),
        static_cast<uint16_t *>(args->out->data),
        args->row_scale != nullptr ? static_cast<float *>(args->row_scale->data) : nullptr,
        plan.norm_eps, plan.n);
    return launch_error(entry, "kv_norm_pre_rope_seq");
}
