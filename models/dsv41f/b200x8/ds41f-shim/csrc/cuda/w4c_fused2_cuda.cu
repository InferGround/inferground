/* w4c_fused2_cuda.cu - CUDA launchers for the second "fused" batch.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w4bcd/ behind two C ABI entries:
 *
 *   d41f_random_sampling <- random_sampling_tl/{v4096_nextn0, v4096_nextn1}
 *                            (2 variants, 1 kernel each)
 *   d41f_fused_transform <- fused_norm_rope_hadamard_cast_store_kvcache_tl/
 *                            {e4m3_ue8m0_neox_rot128, e4m3_ue8m0_norm_rope_store,
 *                             norm_only_bf16_nocache}          (3 variants, 1 kernel each)
 *
 * That is 5 bound variants over 5 kernels.
 *
 * The four rules of csrc/cuda/w4c_sampling_cuda.cu and
 * csrc/cuda/w4c_fused_cuda.cu apply unchanged:
 *
 * 1. The generated kernel.cu is included verbatim; only the kernel symbols are
 *    renamed with macros (one entry, several variants, same exported name).
 * 2. Argument order comes from the variant's manifest.json `params_cu_order`.
 * 3. Geometry comes from csrc/d41f_w4c_fused2_launch_table.h, whose numbers are
 *    reverse-solved from each host.c launch stack: the manifests report smem 0
 *    for every variant here while host.c pushes 16448 B (both random_sampling
 *    variants), 2048 B, 1024 B and a literal 0 (the three fused_transform
 *    variants). The same header is parsed by the non-GPU gate in
 *    src/w4c_fused2.rs. Nothing exceeds 48 KiB, so no launch needs the
 *    cudaFuncAttributeMaxDynamicSharedMemorySize opt-in.
 * 4. Every launch is preceded by a cudaGetLastError() clear and followed by a
 *    checked cudaGetLastError(), so a device failure names the exact entry and
 *    variant.
 *
 * Variant selection. Every factory scalar of these kernels is baked into the
 * device code (head_dim, num_heads, norm_eps, the rope window, the cast format,
 * the group width, the shared-memory tile widths, `block_size` 64), so a call is
 * served only by the variant whose factory tuple it reproduces exactly. The
 * tuples are:
 *
 *   random_sampling_tl/v4096_nextn0  vocab_size 4096, is_nextn_predict 0
 *   random_sampling_tl/v4096_nextn1  vocab_size 4096, is_nextn_predict 1
 *   .../e4m3_ue8m0_neox_rot128       head_dim 512, eps 1e-5, neox rope
 *                                    (offset 384, rotary 128), e4m3 cast with
 *                                    ue8m0 round_sf groups of 32, quant output +
 *                                    16 scale columns, token-interleaved
 *                                    cache_do_cast cache, block 64, int64
 *                                    positions view
 *   .../e4m3_ue8m0_norm_rope_store   head_dim 512, eps 1e-6, interleaved rope
 *                                    (offset 448, rotary 64), same cast, bf16
 *                                    output at stage cast_back, token-interleaved
 *                                    cache_do_cast cache, block 64, int32
 *                                    positions
 *   .../norm_only_bf16_nocache       head_dim 128, eps 1e-6, norm only, bf16
 *                                    output at stage norm, no cast, no cache
 *
 * Any other tuple returns D41F_ERR_UNSUPPORTED and the message lists the tuple
 * that was asked for. There is no fallback to the host reference.
 *
 * RNG: random_sampling_tl calls curand (`curand_init(seed, sample_positions[row]
 * * 3 + sample_case, 0)`, `curand()` redraws), so out[row] is produced by
 * Philox4_32_10 on the device. d41f_random_sampling_args::rng_uniforms holds the
 * oracle's pre-drawn stream, which the device does not read; the launcher only
 * validates the descriptor. The parity harness therefore uses fixtures whose
 * sampled column is RNG-independent (a one-hot row) and compares byte for byte
 * (see src/w4c_fused2.rs).
 *
 * Validation is descriptor-level only, like the other launchers: a CUDA launch
 * cannot read device buffers, so value checks (positions in [0, seqlen_ro),
 * slot_mapping ranges, probs in [0, 1], the RNG-stream bookkeeping) stay with
 * d41f_<op>_ref.
 *
 * Ordering: the exported bodies open with cudaGridDependencySynchronize() and the
 * manifests report pdl=true / pdl_trigger=false; the plain <<<>>> launches below
 * serialize on the stream, which is strictly stronger. Byte results are
 * unaffected.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_w4c_fused.h"
#include "d41f_internal.h"

/* Launch geometry, single-sourced from csrc/d41f_w4c_fused2_launch_table.h. */
#define D41F_W4C_FUSED2_LAUNCH(id, threads, smem, grid_dims, kernel, host) kGeom_##id,
enum : int32_t {
#include "d41f_w4c_fused2_launch_table.h"
    kGeomCount
};
#undef D41F_W4C_FUSED2_LAUNCH

struct LaunchGeometry {
    int32_t threads;
    int64_t smem;
};

#define D41F_W4C_FUSED2_LAUNCH(id, threads, smem, grid_dims, kernel, host) {threads, smem},
static const LaunchGeometry kLaunches[] = {
#include "d41f_w4c_fused2_launch_table.h"
};
#undef D41F_W4C_FUSED2_LAUNCH

static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kGeomCount,
              "launch table and geometry enum disagree");

/* ------------------------------------------------------------------ kernels */

/* The vendored debug.h entities need their own rename set per launcher TU or the
 * link fails with duplicate symbols; the kernels never call them. */
#define debug_print_msg tl_w4c_fused2_debug_print_msg
#define debug_print_buffer_value tl_w4c_fused2_debug_print_buffer_value

/* random_sampling_tl: 2 variants (is_nextn_predict 0 / 1). */
#define _random_sampling_kernel tl_w4c_random_sampling_nextn0
#include "../../../vendor/TileLang/kernels/w4bcd/random_sampling_tl/v4096_nextn0/kernel.cu"
#undef _random_sampling_kernel

#define _random_sampling_kernel tl_w4c_random_sampling_nextn1
#include "../../../vendor/TileLang/kernels/w4bcd/random_sampling_tl/v4096_nextn1/kernel.cu"
#undef _random_sampling_kernel

/* fused_norm_rope_hadamard_cast_store_kvcache_tl: 3 variants. */
#define _fused_norm_rope_hadamard_cast_store_kvcache_kernel tl_w4c_transform_neox_rot128
#include "../../../vendor/TileLang/kernels/w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_neox_rot128/kernel.cu"
#undef _fused_norm_rope_hadamard_cast_store_kvcache_kernel

#define _fused_norm_rope_hadamard_cast_store_kvcache_kernel tl_w4c_transform_norm_rope_store
#include "../../../vendor/TileLang/kernels/w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_norm_rope_store/kernel.cu"
#undef _fused_norm_rope_hadamard_cast_store_kvcache_kernel

#define _fused_norm_rope_hadamard_cast_store_kvcache_kernel tl_w4c_transform_norm_only_bf16
#include "../../../vendor/TileLang/kernels/w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/norm_only_bf16_nocache/kernel.cu"
#undef _fused_norm_rope_hadamard_cast_store_kvcache_kernel

#undef debug_print_msg
#undef debug_print_buffer_value

namespace {

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

thread_local const char *g_last_variant = "";
void note_variant(const char *name) { g_last_variant = name; }

void clear_error() { (void)cudaGetLastError(); }

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s[%s]: cudaGetLastError %d (%s)", entry, variant,
                     static_cast<int>(err), cudaGetErrorString(err));
    }
    return D41F_OK;
}

constexpr int32_t kI32 = D41F_DTYPE_I32;
constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kU8 = D41F_DTYPE_U8;
constexpr int32_t kBF16 = D41F_DTYPE_BF16;
constexpr int32_t kFP8E4M3 = D41F_DTYPE_FP8_E4M3;

/* The vocabulary every random_sampling variant bakes in. */
constexpr int32_t kBoundVocab = 4096;

int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role, static_cast<int>(ndim),
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the variant's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    return D41F_OK;
}

int32_t require_flat(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t len) {
    int32_t rc = require_tensor(tensor, role, 1, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != len) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(len));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: 1-D tensor must be dense, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

int32_t require_u64_view(const d41f_tensor *tensor, const char *role, int64_t count) {
    return require_flat(tensor, role, kU8, count * 8);
}

/* A dense 3-D tensor (last two axes packed). */
int32_t require_dense_3d(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t d0,
                         int64_t d1, int64_t d2) {
    int32_t rc = require_tensor(tensor, role, 3, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != d0 || tensor->shape[1] != d1 || tensor->shape[2] != d2) {
        return failf(D41F_ERR_SHAPE, "%s: shape is [%lld, %lld, %lld], expected [%lld, %lld, %lld]",
                     role, static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]), static_cast<long long>(d0),
                     static_cast<long long>(d1), static_cast<long long>(d2));
    }
    if (tensor->stride[2] != 1 || tensor->stride[1] != d2 || tensor->stride[0] != d1 * d2) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: must be dense (strides [%lld, %lld, %lld], expected [%lld, %lld, 1])",
                     role, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->stride[2]), static_cast<long long>(d1 * d2),
                     static_cast<long long>(d2));
    }
    return D41F_OK;
}

const int32_t *i32c(const d41f_tensor *t) { return static_cast<const int32_t *>(t->data); }
int32_t *i32m(d41f_tensor *t) { return static_cast<int32_t *>(t->data); }
const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
const uint8_t *u8c(const d41f_tensor *t) { return static_cast<const uint8_t *>(t->data); }
uint8_t *u8m(d41f_tensor *t) { return static_cast<uint8_t *>(t->data); }
const uint64_t *u64c(const d41f_tensor *t) {
    return reinterpret_cast<const uint64_t *>(t->data);
}
/* bf16 / fp8 payloads are opaque bytes to the host: the kernels take typed
 * pointers and the shim never interprets them. */
const void *rawc(const d41f_tensor *t) { return t->data; }
void *rawm(d41f_tensor *t) { return t->data; }

constexpr int64_t ceildiv(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

/* bfloat16_t and fp8_e4_t come from the tl_templates headers pulled in by the
 * kernel.cu includes above, so the shim can spell the kernel signatures exactly. */
bfloat16_t *bf16p(d41f_tensor *t) { return reinterpret_cast<bfloat16_t *>(t->data); }
const bfloat16_t *bf16c(const d41f_tensor *t) {
    return reinterpret_cast<const bfloat16_t *>(t->data);
}
fp8_e4_t *fp8m(d41f_tensor *t) { return reinterpret_cast<fp8_e4_t *>(t->data); }

/* -------------------------------------------------------------------------
 * The FP4 main-cache store (288-byte interleaved record).
 *
 * The compressor writes its post-norm/post-rope row with the same upstream call
 * the e4m3 store comes from (`fused_norm_rope_hadamard_cast_store_kvcache`,
 * v4_modules/compress.py:121-131), only with `V41_FP4_FORMAT`: 512 e2m1 values
 * packed two per byte, then 32 e4m3 scales, one per 16 values
 * (cache_common.py:104-127, kv_cache_format.h:5-24). The precompiled TileLang
 * variant set has no fp4 tuple, so this is the missing device shape of an
 * existing arithmetic, written to the host oracle's expressions
 * (csrc/w4c_fused2_ops.cpp): the scale is `amax/6` narrowed to e4m3, and the
 * value is RNE with ties to the even code (`cvt.rn.satfinite.e2m1x2.f32`,
 * cuda_fp4.hpp:228-236).
 *
 * Scope: the plain cast+store tuple (no norm, no rope, no hadamard), with the
 * optional bf16 cast-back output. The compressor's norm+rope is the same fused
 * transform arithmetic and is already the `d41f_kv_norm_rope` pipeline that
 * publishes the row this store consumes; serving norm/rope here would be a
 * second copy of that arithmetic, not a new shape. The cast-back output is the
 * host oracle's `e2m1_to_f32(code) * sf` rounded to bf16, so the packed
 * attention reads the values the record holds rather than a re-quantised copy.
 * ------------------------------------------------------------------------- */
constexpr int32_t kFp4HeadDim = 512;
constexpr int32_t kFp4Group = 16;
constexpr int32_t kFp4Groups = kFp4HeadDim / kFp4Group;   /* 32  */
constexpr int32_t kFp4ValueBytes = kFp4HeadDim / 2;       /* 256 */
constexpr int32_t kFp4TokenBytes = 288;                   /* 256 + 32 */
constexpr int32_t kFp4Threads = 128;
constexpr float kFp4Max = 6.0f;

__device__ __forceinline__ float bf16_to_f32_bits(uint16_t bits) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16 *>(&bits));
}

/* OCP e4m3 -> f32, the host oracle's fp8_e4m3_to_f32 expression. */
__device__ __forceinline__ float fp4_e4m3_to_f32(uint8_t byte) {
    const uint32_t exponent = (byte >> 3) & 0xFu;
    const uint32_t mantissa = byte & 0x7u;
    float value;
    if (exponent == 0) {
        value = ldexpf(static_cast<float>(mantissa), -9);
    } else {
        value = ldexpf(1.0f + static_cast<float>(mantissa) / 8.0f,
                       static_cast<int>(exponent) - 7);
    }
    return (byte & 0x80u) != 0 ? -value : value;
}

/* __NV_SATFINITE e4m3 RNE, the host oracle's f32_to_fp8_e4m3 byte for byte.
 *
 * The e4m3 exponent field is `e8 + 7` (bias 7), not `e8 + 6`: the earlier body
 * wrote every normal scale at half its value and read it back with the correct
 * decoder, so the store's values saturated at code 3 instead of 6. The host
 * oracle was right and this body is the hand-written copy; the measurement
 * on the device caught the disagreement (post-store 1-cos 4.26e-2,
 * scale exactly half the reference's), which is what the one-arithmetic rule
 * exists to make visible. */
__device__ __forceinline__ uint8_t fp4_sf_to_e4m3(float value) {
    uint32_t bits = __float_as_uint(value);
    const uint8_t sign = (bits >> 31) != 0 ? 0x80u : 0x00u;
    const float magnitude = fabsf(value);
    if (magnitude != magnitude) return static_cast<uint8_t>(sign | 0x7Fu);
    if (magnitude == 0.0f) return sign;
    int e8 = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if (e8 < -6) e8 = -6;
    const float quantum = ldexpf(1.0f, e8 - 3);
    const float scaled = magnitude / quantum;
    const float base = floorf(scaled);
    const float fraction = scaled - base;
    int q = static_cast<int>(base);
    if (fraction > 0.5f || (fraction == 0.5f && (q & 1) != 0)) q += 1;
    if (q >= 16) {
        q = 8;
        e8 += 1;
    }
    if (e8 > 8) return static_cast<uint8_t>(sign | 0x7Eu);
    if (e8 == 8 && q > 14) return static_cast<uint8_t>(sign | 0x7Eu);
    int exponent_field;
    int mantissa_field;
    if (e8 == -6 && q < 8) {
        exponent_field = 0;
        mantissa_field = q;
    } else {
        exponent_field = e8 + 7;
        mantissa_field = q - 8;
    }
    const uint32_t encoded =
        (static_cast<uint32_t>(exponent_field) << 3) | static_cast<uint32_t>(mantissa_field);
    return static_cast<uint8_t>(sign | encoded);
}

/* f32 -> e2m1 RNE, saturating at 6, the host oracle's ladder. */
__device__ __forceinline__ uint8_t fp4_value_to_e2m1(float value) {
    const uint8_t sign = (__float_as_uint(value) >> 28) & 0x8u;
    float magnitude = fabsf(value);
    if (magnitude != magnitude) return static_cast<uint8_t>(sign | 0xF);
    if (magnitude > kFp4Max) magnitude = kFp4Max;
    const float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int chosen = 0;
    float best = fabsf(magnitude - kV[0]);
#pragma unroll
    for (int code = 1; code < 8; ++code) {
        const float distance = fabsf(magnitude - kV[code]);
        if (distance < best || (distance == best && (code & 1) == 0)) {
            chosen = code;
            best = distance;
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(chosen));
}

/* e2m1 nibble -> f32, the exact inverse of `fp4_value_to_e2m1` and the same
 * expression as the host oracle's `e2m1_to_f32` (including the non-canonical
 * code 0xF, which both decoders read as -6). */
__device__ __forceinline__ float fp4_e2m1_to_f32(uint8_t bits) {
    const int sign = (bits >> 3) & 1;
    const int exponent = (bits >> 1) & 0x3;
    const int mantissa = bits & 0x1;
    float magnitude;
    if (exponent == 0) {
        magnitude = 0.5f * static_cast<float>(mantissa);
    } else {
        magnitude = ldexpf(1.0f + 0.5f * static_cast<float>(mantissa), exponent - 1);
    }
    return sign != 0 ? -magnitude : magnitude;
}

/* f32 -> bf16 RNE, the host oracle's `f32_to_bf16`. */
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float value) {
    const __nv_bfloat16 rounded = __float2bfloat16(value);
    return *reinterpret_cast<const uint16_t *>(&rounded);
}

/* One block per token. Threads [0, 32) own the scale groups; after the barrier
 * every thread quantises four values (two bytes) of its own.
 *
 * `out_bf16` is the cast-back view of the same quantised codes and scale the
 * store writes (`bf16_stage == cast_back`). It is the dequantised row the
 * downstream packed attention reads, so the read path is fed by the write
 * path's own values rather than by a second quantiser. Null means the upstream
 * store-only call.
 */
__global__ __launch_bounds__(kFp4Threads) void tl_w4c_fp4_cast_store(
    const uint16_t *__restrict__ x, int64_t x_stride0, uint8_t *__restrict__ cache_quant,
    uint8_t *__restrict__ cache_sf, const int32_t *__restrict__ slots,
    int64_t quant_block_stride, int64_t value_token_stride, int64_t sf_token_stride,
    int32_t num_blocks, int32_t block_size, int64_t num_tokens,
    uint16_t *__restrict__ out_bf16, int64_t out_stride0) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    if (token >= num_tokens) return;
    __shared__ float scale_f32[kFp4Groups];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint16_t *x_row = x + token * x_stride0;
    const int32_t slot = slots[token];
    const bool store = slot >= 0 && slot < num_blocks * block_size;
    const int64_t block = store ? slot / block_size : 0;
    const int64_t row = store ? slot - block * block_size : 0;
    uint8_t *value_row =
        store ? cache_quant + block * quant_block_stride + row * value_token_stride : nullptr;
    uint8_t *scale_row =
        store ? cache_sf + block * quant_block_stride + row * sf_token_stride : nullptr;
    if (tid < kFp4Groups) {
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < kFp4Group; ++k) {
            amax = fmaxf(amax, fabsf(bf16_to_f32_bits(x_row[tid * kFp4Group + k])));
        }
        /* The host oracle: max(amax, 1e-4), then max(., 2^-9*6), / 6, e4m3. */
        const float clipped = fmaxf(amax, 1e-4f);
        const float widened = fmaxf(clipped, 0.001953125f * kFp4Max);
        const float sf_raw = fminf(widened * (1.0f / kFp4Max), 448.0f);
        const uint8_t sf_byte = fp4_sf_to_e4m3(sf_raw);
        scale_f32[tid] = fp4_e4m3_to_f32(sf_byte);
        if (store) scale_row[tid] = sf_byte;
    }
    __syncthreads();
    const int32_t base = tid * 4;
    const float scale = scale_f32[base / kFp4Group];
    const float multiplier = 1.0f / scale;
    uint8_t codes[4];
    uint8_t packed0 = 0;
    uint8_t packed1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t code =
            fp4_value_to_e2m1(bf16_to_f32_bits(x_row[base + k]) * multiplier);
        codes[k] = code;
        if (k < 2) {
            packed0 = static_cast<uint8_t>(packed0 | (code << (4 * k)));
        } else {
            packed1 = static_cast<uint8_t>(packed1 | (code << (4 * (k - 2))));
        }
    }
    if (store && tid < kFp4ValueBytes / 2) {
        value_row[tid * 2] = packed0;
        value_row[tid * 2 + 1] = packed1;
    }
    if (out_bf16 != nullptr) {
        uint16_t *dest = out_bf16 + token * out_stride0 + base;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dest[k] = f32_to_bf16_bits(fp4_e2m1_to_f32(codes[k]) * scale);
        }
    }
}


}  // namespace

extern "C" {

/* Number of bound variants in this translation unit: random_sampling 2 +
 * fused_transform 3. */
int32_t d41f_cuda_w4c_fused2_variant_count(void) { return 5; }

/* Weak: w4a_meta_decode_cuda.cu carries the strong definition. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

const char *d41f_cuda_w4c_fused2_last_variant(void) { return g_last_variant; }

/* ------------------------------------------------------------------------- */
/* 1. d41f_random_sampling                                                    */
/* ------------------------------------------------------------------------- */

/* random_sampling_tl: grid num_tokens, block 128, 16448 B of shared memory (the
 * 4096-lane fixed-point CDF plus its halo). is_nextn_predict selects the variant
 * (the only factory scalar); the vocabulary 4096 and the tile width are baked. */
int32_t d41f_random_sampling(const d41f_random_sampling_args *args, void *stream) {
    constexpr const char *entry = "d41f_random_sampling";
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: args is null", entry);
    }
    if (args->is_nextn_predict != 0 && args->is_nextn_predict != 1) {
        return failf(D41F_ERR_INVALID, "%s: is_nextn_predict must be 0 or 1, got %d", entry,
                     static_cast<int>(args->is_nextn_predict));
    }
    if (args->vocab_size != kBoundVocab) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (vocab_size %d, is_nextn_predict %d); the "
                     "compiled tuples are vocab_size %d with is_nextn_predict 0 and 1",
                     entry, static_cast<int>(args->vocab_size),
                     static_cast<int>(args->is_nextn_predict), static_cast<int>(kBoundVocab));
    }
    const d41f_tensor *probs = args->probs;
    if (probs == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: probs descriptor is null", entry);
    }
    if (probs->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: probs must be 2-D, got ndim %d", entry,
                     static_cast<int>(probs->ndim));
    }
    const int64_t num_tokens = probs->shape[0];
    const int64_t vocab = args->vocab_size;
    int32_t rc = require_tensor(probs, "probs", 2, kF32);
    if (rc != D41F_OK) return rc;
    if (probs->shape[1] != vocab) {
        return failf(D41F_ERR_SHAPE, "%s: probs has %lld columns, vocab_size is %lld", entry,
                     static_cast<long long>(probs->shape[1]), static_cast<long long>(vocab));
    }
    if (probs->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: probs last axis must be dense, stride[1] is %lld",
                     entry, static_cast<long long>(probs->stride[1]));
    }
    if (probs->stride[0] < vocab) {
        return failf(D41F_ERR_SHAPE, "%s: probs stride[0] %lld is smaller than vocab_size %lld",
                     entry, static_cast<long long>(probs->stride[0]),
                     static_cast<long long>(vocab));
    }
    if (probs->stride[0] % 8 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: probs stride[0] %lld must be a multiple of 8 (upstream assert)", entry,
                     static_cast<long long>(probs->stride[0]));
    }
    if (reinterpret_cast<uintptr_t>(probs->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: probs base pointer is not 16-byte aligned", entry);
    }
    rc = require_u64_view(args->seq_seeds, "seq_seeds", num_tokens);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->sample_positions, "sample_positions", kI32, num_tokens);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->out, "out", kI32, num_tokens);
    if (rc != D41F_OK) return rc;

    const bool nextn = args->is_nextn_predict != 0;
    const char *variant = nextn ? "random_sampling_tl/v4096_nextn1"
                                : "random_sampling_tl/v4096_nextn0";
    const LaunchGeometry &geom = kLaunches[nextn ? kGeom_random_sampling_nextn1
                                                 : kGeom_random_sampling_nextn0];
    note_variant(variant);
    clear_error();
    if (nextn) {
        tl_w4c_random_sampling_nextn1<<<static_cast<unsigned>(num_tokens), geom.threads, geom.smem,
                                        static_cast<cudaStream_t>(stream)>>>(
            i32m(args->out), f32c(probs), i32c(args->sample_positions), u64c(args->seq_seeds),
            static_cast<int32_t>(num_tokens), static_cast<int32_t>(probs->stride[0]));
    } else {
        tl_w4c_random_sampling_nextn0<<<static_cast<unsigned>(num_tokens), geom.threads, geom.smem,
                                        static_cast<cudaStream_t>(stream)>>>(
            i32m(args->out), f32c(probs), i32c(args->sample_positions), u64c(args->seq_seeds),
            static_cast<int32_t>(num_tokens), static_cast<int32_t>(probs->stride[0]));
    }
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 2. d41f_fused_transform                                                    */
/* ------------------------------------------------------------------------- */

/* The three compiled factory tuples, spelled as booleans so the classification
 * reads like the manifest. `positions_i64` is the dtype of the positions view:
 * true for the 8-byte i64 view, false for an i32 payload. */
struct TransformTuple {
    const char *variant;
    int32_t head_dim;
    float norm_eps;
    int32_t do_rope;
    int32_t rotary_dim;
    int32_t rope_offset;
    int32_t is_neox;
    int32_t do_cast;
    int32_t return_bf16;
    int32_t bf16_stage;
    int32_t return_quant;
    int32_t cache;
    int32_t positions_i64;
};

/* Written out in the order the manifests list them. */
static const TransformTuple kTransformTuples[] = {
    {"fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_neox_rot128", 512, 1e-5f, 1, 128,
     384, 1, 1, 0, D41F_BF16_STAGE_TRANSFORM, 1, 1, 1},
    {"fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_norm_rope_store", 512, 1e-6f, 1, 64,
     448, 0, 1, 1, D41F_BF16_STAGE_CAST_BACK, 0, 1, 0},
    {"fused_norm_rope_hadamard_cast_store_kvcache_tl/norm_only_bf16_nocache", 128, 1e-6f, 0, 0, 0,
     0, 0, 1, D41F_BF16_STAGE_NORM, 0, 0, 0},
};

/* x is [n, 1, head_dim] bf16 with the two alignment assumptions upstream states
 * as T.assume; both 512-wide variants also need the 16-byte vector loads. */
int32_t require_transform_x(const d41f_tensor *x, int64_t *n, int32_t head_dim) {
    int32_t rc = require_tensor(x, "x", 3, kBF16);
    if (rc != D41F_OK) return rc;
    if (x->shape[1] != 1 || x->shape[2] != head_dim) {
        return failf(D41F_ERR_SHAPE, "x: shape is [%lld, %lld, %lld], expected [*, 1, %d]",
                     static_cast<long long>(x->shape[0]), static_cast<long long>(x->shape[1]),
                     static_cast<long long>(x->shape[2]), static_cast<int>(head_dim));
    }
    if (x->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "x: last axis must be dense, stride[2] is %lld",
                     static_cast<long long>(x->stride[2]));
    }
    if (x->stride[1] < head_dim || x->stride[1] % 16 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "x: stride[1] %lld must be at least head_dim %d and a multiple of 16",
                     static_cast<long long>(x->stride[1]), static_cast<int>(head_dim));
    }
    if (x->stride[0] % 16 != 0 || x->stride[0] < x->stride[1]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "x: stride[0] %lld must be a multiple of 16 and cover one head of stride %lld",
                     static_cast<long long>(x->stride[0]),
                     static_cast<long long>(x->stride[1]));
    }
    if (reinterpret_cast<uintptr_t>(x->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "x: base pointer is not 16-byte aligned");
    }
    *n = x->shape[0];
    return D41F_OK;
}

/* cos / sin: [seqlen_ro, half] f32 with a shared dynamic stride. */
int32_t require_cos_sin(const d41f_tensor *cos, const d41f_tensor *sin, int32_t half) {
    int32_t rc = require_tensor(cos, "cos", 2, kF32);
    if (rc != D41F_OK) return rc;
    rc = require_tensor(sin, "sin", 2, kF32);
    if (rc != D41F_OK) return rc;
    if (cos->shape[1] != half || sin->shape[1] != half) {
        return failf(D41F_ERR_SHAPE, "cos/sin: must have rotary_dim/2 = %d columns, got %lld and "
                     "%lld", static_cast<int>(half), static_cast<long long>(cos->shape[1]),
                     static_cast<long long>(sin->shape[1]));
    }
    if (cos->shape[0] != sin->shape[0]) {
        return failf(D41F_ERR_SHAPE, "cos/sin: seqlen_ro differs (%lld vs %lld)",
                     static_cast<long long>(cos->shape[0]),
                     static_cast<long long>(sin->shape[0]));
    }
    if (cos->stride[1] != 1 || sin->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "cos/sin: last axis must be dense");
    }
    if (cos->stride[0] != sin->stride[0]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "cos/sin: the kernel has one cos_sin_stride, their stride[0] values differ "
                     "(%lld vs %lld)", static_cast<long long>(cos->stride[0]),
                     static_cast<long long>(sin->stride[0]));
    }
    if (cos->stride[0] < half) {
        return failf(D41F_ERR_SHAPE, "cos_sin_stride %lld is smaller than rotary_dim/2 %d",
                     static_cast<long long>(cos->stride[0]), static_cast<int>(half));
    }
    return D41F_OK;
}

/* The e4m3 + ue8m0 cache layout of the two 512-wide variants: [num_blocks, 64,
 * 512] quant and [num_blocks, 64, 16] scales with one shared block stride (the
 * sf element size is 1 byte, so both views agree). */
int32_t require_transform_cache(const d41f_tensor *cache_quant, const d41f_tensor *cache_sf,
                                int32_t head_dim, int32_t num_scales, int32_t block_size,
                                int64_t *num_blocks) {
    int32_t rc = require_tensor(cache_quant, "cache_quant", 3, kFP8E4M3);
    if (rc != D41F_OK) return rc;
    rc = require_tensor(cache_sf, "cache_sf", 3, kU8);
    if (rc != D41F_OK) return rc;
    if (cache_quant->shape[1] != block_size || cache_sf->shape[1] != block_size) {
        return failf(D41F_ERR_SHAPE, "cache: block_size is %d, the variants bake %d (shapes "
                     "[%lld, %lld, ...] and [%lld, %lld, ...])", static_cast<int>(block_size),
                     static_cast<int>(64), static_cast<long long>(cache_quant->shape[0]),
                     static_cast<long long>(cache_quant->shape[1]),
                     static_cast<long long>(cache_sf->shape[0]),
                     static_cast<long long>(cache_sf->shape[1]));
    }
    if (cache_quant->shape[0] != cache_sf->shape[0] || cache_quant->shape[0] < 1) {
        return failf(D41F_ERR_SHAPE, "cache: num_blocks differs or is empty (%lld vs %lld)",
                     static_cast<long long>(cache_quant->shape[0]),
                     static_cast<long long>(cache_sf->shape[0]));
    }
    if (cache_quant->shape[2] != head_dim || cache_sf->shape[2] != num_scales) {
        return failf(D41F_ERR_SHAPE, "cache: last axes are %lld and %lld, expected %d and %d",
                     static_cast<long long>(cache_quant->shape[2]),
                     static_cast<long long>(cache_sf->shape[2]), static_cast<int>(head_dim),
                     static_cast<int>(num_scales));
    }
    if (cache_quant->stride[2] != 1 || cache_sf->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "cache: last axis must be dense");
    }
    if (cache_quant->stride[1] < head_dim || cache_sf->stride[1] < num_scales) {
        return failf(D41F_ERR_SHAPE, "cache: token strides %lld / %lld are below the row widths "
                     "%d / %d", static_cast<long long>(cache_quant->stride[1]),
                     static_cast<long long>(cache_sf->stride[1]), static_cast<int>(head_dim),
                     static_cast<int>(num_scales));
    }
    if (cache_quant->stride[0] != cache_sf->stride[0]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "cache: the kernel has one block stride, cache_quant->stride[0] %lld and "
                     "cache_sf->stride[0] %lld differ (ue8m0 scales are one byte, so they must "
                     "match)", static_cast<long long>(cache_quant->stride[0]),
                     static_cast<long long>(cache_sf->stride[0]));
    }
    *num_blocks = cache_quant->shape[0];
    return D41F_OK;
}

int32_t launch_fp4_cast_store(const d41f_fused_transform_args *args, void *stream) {
    constexpr const char *entry = "d41f_fused_transform";
    constexpr const char *variant = "w4c_fp4_cast_store/v41_fp4";
    /* The bf16 output is only defined at the cast-back stage, which is the
     * host oracle's `e2m1_to_f32(code) * sf` rounded to bf16. */
    const bool bf16_out = args->return_bf16 != 0;
    if (args->num_heads != 1 || args->head_dim != kFp4HeadDim || args->do_norm != 0 ||
        args->do_rope != 0 || args->do_hadamard != 0 || args->conjugate != 0 ||
        (bf16_out && args->bf16_stage != D41F_BF16_STAGE_CAST_BACK) ||
        args->return_quant != 0 ||
        args->cast_fmt != D41F_CAST_FMT_E2M1 || args->num_per_channels != kFp4Group ||
        args->round_sf != 0 || args->sf_format != D41F_SF_FORMAT_E4M3 ||
        args->cache_quantized_dtype != D41F_CAST_FMT_E2M1 ||
        args->cache_quantized_elements != kFp4HeadDim ||
        args->cache_elements_per_sf != kFp4Group || args->cache_bf16_elements != 0 ||
        args->cache_do_cast == 0 || args->cache_token_interleaved == 0 ||
        args->cache_sf_format != D41F_SF_FORMAT_E4M3 || args->block_size <= 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: the fp4 device variant serves only the plain cast+store tuple "
                     "(num_heads 1, head_dim 512, no norm/rope/hadamard, cast_fmt e2m1, "
                     "num_per_channels 16, round_sf 0, sf_format e4m3, cache e2m1 with "
                     "elements_per_sf 16 and a token-interleaved layout, optional bf16 "
                     "output at stage cast_back), got "
                     "num_heads %d head_dim %d do_norm %d do_rope %d cast_fmt %d "
                     "num_per_channels %d round_sf %d sf_format %d cache_dtype %d "
                     "return_bf16 %d bf16_stage %d",
                     entry, static_cast<int>(args->num_heads), static_cast<int>(args->head_dim),
                     static_cast<int>(args->do_norm), static_cast<int>(args->do_rope),
                     static_cast<int>(args->cast_fmt), static_cast<int>(args->num_per_channels),
                     static_cast<int>(args->round_sf), static_cast<int>(args->sf_format),
                     static_cast<int>(args->cache_quantized_dtype),
                     static_cast<int>(args->return_bf16),
                     static_cast<int>(args->bf16_stage));
    }
    int64_t n = 0;
    int32_t rc = require_transform_x(args->x, &n, kFp4HeadDim);
    if (rc != D41F_OK) return rc;
    rc = require_tensor(args->cache_quant, "cache_quant", 3, kU8);
    if (rc == D41F_OK) rc = require_tensor(args->cache_sf, "cache_sf", 3, kFP8E4M3);
    if (rc != D41F_OK) return rc;
    if (args->cache_quant->ndim != 3 || args->cache_sf->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "%s: cache_quant/cache_sf must be 3-D", entry);
    }
    const int64_t num_blocks = args->cache_quant->shape[0];
    if (num_blocks <= 0 || num_blocks != args->cache_sf->shape[0] ||
        args->cache_quant->shape[1] != args->block_size ||
        args->cache_sf->shape[1] != args->block_size ||
        args->cache_quant->shape[2] != kFp4ValueBytes ||
        args->cache_sf->shape[2] != kFp4Groups) {
        return failf(D41F_ERR_SHAPE, "%s: fp4 cache views do not match "
                     "[blocks, %d, 256] u8 + [blocks, %d, 32] e4m3",
                     entry, static_cast<int>(args->block_size),
                     static_cast<int>(args->block_size));
    }
    if (args->cache_quant->stride[2] != 1 || args->cache_sf->stride[2] != 1 ||
        args->cache_quant->stride[1] != kFp4TokenBytes ||
        args->cache_sf->stride[1] != kFp4TokenBytes ||
        args->cache_quant->stride[0] != args->cache_sf->stride[0] ||
        args->cache_quant->stride[0] % 32 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: fp4 cache strides must be dense 288-byte "
                     "token records with one 32-aligned block byte stride", entry);
    }
    rc = require_flat(args->slot_mapping, "slot_mapping", kI32, n);
    if (rc != D41F_OK) return rc;
    if (bf16_out) {
        rc = require_dense_3d(args->out_bf16, "out_bf16", kBF16, n, 1, kFp4HeadDim);
        if (rc != D41F_OK) return rc;
    }
    if (n > 0x7FFFFFFFll) {
        return failf(D41F_ERR_INVALID, "%s: %lld tokens exceeds i32", entry,
                     static_cast<long long>(n));
    }
    note_variant(variant);
    clear_error();
    const int64_t block_stride = args->cache_quant->stride[0];
    tl_w4c_fp4_cast_store<<<static_cast<unsigned>(ceildiv(n, 1)), kFp4Threads, 0,
                            static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t *>(args->x->data), args->x->stride[0],
        static_cast<uint8_t *>(args->cache_quant->data),
        static_cast<uint8_t *>(args->cache_sf->data),
        static_cast<const int32_t *>(args->slot_mapping->data), block_stride,
        args->cache_quant->stride[1], args->cache_sf->stride[1],
        static_cast<int32_t>(num_blocks), static_cast<int32_t>(args->block_size), n,
        bf16_out ? static_cast<uint16_t *>(args->out_bf16->data) : nullptr,
        bf16_out ? args->out_bf16->stride[0] : 0);
    return launch_error(entry, variant);
}


int32_t d41f_fused_transform(const d41f_fused_transform_args *args, void *stream) {
    constexpr const char *entry = "d41f_fused_transform";
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: args is null", entry);
    }
    /* Malformed enums are INVALID; a well formed tuple with no bound variant is
     * UNSUPPORTED. Both are decided before any descriptor is touched. */
    if (args->num_heads != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (num_heads %d); every compiled transform tuple "
                     "has num_heads 1", entry, static_cast<int>(args->num_heads));
    }
    if (args->do_hadamard != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (do_hadamard %d); no compiled tuple runs the "
                     "Hadamard stage", entry, static_cast<int>(args->do_hadamard));
    }
    if (args->conjugate != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (conjugate %d); no compiled tuple conjugates",
                     entry, static_cast<int>(args->conjugate));
    }
    // The FP4 store is a hand-written device shape of the same arithmetic
    // (no compiled TileLang fp4 tuple exists); everything else keeps the tuple
    // walk below.
    if (args->cast_fmt == D41F_CAST_FMT_E2M1 ||
        args->cache_quantized_dtype == D41F_CAST_FMT_E2M1) {
        return launch_fp4_cast_store(args, stream);
    }
    if (args->cast_fmt != D41F_CAST_FMT_NONE &&
        (args->cast_fmt != D41F_CAST_FMT_E4M3 || args->num_per_channels != 32 ||
         args->round_sf == 0 || args->sf_format != D41F_SF_FORMAT_UE8M0)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (cast_fmt %d, num_per_channels %d, round_sf %d, "
                     "sf_format %d); the compiled cast tuples are e4m3/32/round_sf/ue8m0 and "
                     "cast_fmt none", entry, static_cast<int>(args->cast_fmt),
                     static_cast<int>(args->num_per_channels), static_cast<int>(args->round_sf),
                     static_cast<int>(args->sf_format));
    }

    const int32_t positions_i64 = args->positions != nullptr && args->positions->dtype == kU8;
    const int32_t has_cache = args->cache_quantized_dtype != 0;
    for (const TransformTuple &tuple : kTransformTuples) {
        if (static_cast<int32_t>(tuple.head_dim) != args->head_dim) continue;
        if (args->do_norm == 0) continue;
        if (tuple.norm_eps != args->norm_eps) continue;
        if (static_cast<int32_t>(tuple.do_rope) != (args->do_rope != 0)) continue;
        if (tuple.do_rope != 0) {
            if (tuple.rotary_dim != args->rotary_dim) continue;
            if (tuple.rope_offset != args->rope_offset) continue;
            if (tuple.is_neox != (args->is_neox != 0)) continue;
        }
        if (tuple.do_cast != (args->cast_fmt != D41F_CAST_FMT_NONE)) continue;
        if (tuple.return_bf16 != (args->return_bf16 != 0)) continue;
        if (tuple.return_quant != (args->return_quant != 0)) continue;
        if (tuple.return_bf16 != 0 && tuple.bf16_stage != args->bf16_stage) continue;
        if (tuple.cache != has_cache) continue;
        if (tuple.cache != 0) {
            /* Both compiled cache tuples are the head_dim-512, token-interleaved
             * "cast cache layout" (the kernel's `cache_do_cast` path): it stores
             * the main cast's bytes and scales through the cache views, so the
             * caller must declare cache_do_cast 1 and cache_token_interleaved 1,
             * with the cache scalars equal to the cast scalars. */
            if (args->cache_quantized_dtype != 1) continue;
            if (args->cache_quantized_elements != 512) continue;
            if (args->cache_elements_per_sf != 32) continue;
            if (args->cache_bf16_elements != 0) continue;
            if (args->cache_do_cast == 0) continue;
            if (args->cache_token_interleaved == 0) continue;
            if (args->cache_sf_format != D41F_SF_FORMAT_UE8M0) continue;
            if (args->block_size != 64) continue;
        }
        if (tuple.do_rope != 0 && tuple.positions_i64 != positions_i64) continue;

        /* The tuple matches; every remaining check is descriptor level. */
        int64_t n = 0;
        int32_t rc = require_transform_x(args->x, &n, tuple.head_dim);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->weight, "weight", kBF16, tuple.head_dim);
        if (rc != D41F_OK) return rc;
        const int64_t x_stride_n = args->x->stride[0];
        if (tuple.do_rope != 0) {
            const int32_t half = tuple.rotary_dim / 2;
            if (tuple.positions_i64 != 0) {
                rc = require_u64_view(args->positions, "positions", n);
            } else {
                rc = require_flat(args->positions, "positions", kI32, n);
            }
            if (rc != D41F_OK) return rc;
            rc = require_cos_sin(args->cos, args->sin, half);
            if (rc != D41F_OK) return rc;
        }
        if (tuple.return_bf16 != 0) {
            rc = require_dense_3d(args->out_bf16, "out_bf16", kBF16, n, 1, tuple.head_dim);
            if (rc != D41F_OK) return rc;
        }
        if (tuple.return_quant != 0) {
            rc = require_dense_3d(args->out_quant, "out_quant", kFP8E4M3, n, 1, tuple.head_dim);
            if (rc != D41F_OK) return rc;
            rc = require_dense_3d(args->out_sf, "out_sf", kU8, n, 1,
                                  tuple.head_dim / args->num_per_channels);
            if (rc != D41F_OK) return rc;
        }
        int64_t num_blocks = 0;
        if (tuple.cache != 0) {
            rc = require_transform_cache(args->cache_quant, args->cache_sf, tuple.head_dim,
                                         tuple.head_dim / args->num_per_channels, args->block_size,
                                         &num_blocks);
            if (rc != D41F_OK) return rc;
            rc = require_flat(args->slot_mapping, "slot_mapping", kI32, n);
            if (rc != D41F_OK) return rc;
        }

        note_variant(tuple.variant);
        clear_error();
        const int32_t n_i32 = static_cast<int32_t>(n);
        const int32_t x_stride_n_i32 = static_cast<int32_t>(x_stride_n);
        if (tuple.return_quant != 0) {
            /* e4m3_ue8m0_neox_rot128 */
            const LaunchGeometry &geom = kLaunches[kGeom_fused_transform_neox_rot128];
            tl_w4c_transform_neox_rot128<<<static_cast<unsigned>(ceildiv(n, 8)), geom.threads,
                                           geom.smem, static_cast<cudaStream_t>(stream)>>>(
                fp8m(args->cache_quant), u8m(args->cache_sf), f32c(args->cos),
                fp8m(args->out_quant), u8m(args->out_sf),
                reinterpret_cast<const int64_t *>(args->positions->data), f32c(args->sin),
                i32c(args->slot_mapping), bf16c(args->weight), bf16c(args->x),
                static_cast<int32_t>(args->cos->stride[0]), n_i32,
                static_cast<int32_t>(num_blocks),
                static_cast<int32_t>(args->cache_quant->stride[1]),
                static_cast<int32_t>(args->cache_sf->stride[1]),
                static_cast<int32_t>(args->cache_sf->stride[0]), x_stride_n_i32);
            return launch_error(entry, tuple.variant);
        }
        if (tuple.cache != 0) {
            /* e4m3_ue8m0_norm_rope_store: bf16 out at stage cast_back */
            const LaunchGeometry &geom = kLaunches[kGeom_fused_transform_norm_rope_store];
            tl_w4c_transform_norm_rope_store<<<static_cast<unsigned>(ceildiv(n, 8)), geom.threads,
                                               geom.smem, static_cast<cudaStream_t>(stream)>>>(
                fp8m(args->cache_quant), u8m(args->cache_sf), f32c(args->cos),
                bf16p(args->out_bf16), i32c(args->positions), f32c(args->sin),
                i32c(args->slot_mapping), bf16c(args->weight), bf16c(args->x),
                static_cast<int32_t>(args->cos->stride[0]), n_i32,
                static_cast<int32_t>(num_blocks),
                static_cast<int32_t>(args->cache_quant->stride[1]),
                static_cast<int32_t>(args->cache_sf->stride[1]),
                static_cast<int32_t>(args->cache_sf->stride[0]), x_stride_n_i32);
            return launch_error(entry, tuple.variant);
        }
        /* norm_only_bf16_nocache: 16 rows per CTA, no rope, no cast, no cache */
        const LaunchGeometry &geom = kLaunches[kGeom_fused_transform_norm_only_bf16];
        tl_w4c_transform_norm_only_bf16<<<static_cast<unsigned>(ceildiv(n, 16)), geom.threads,
                                          geom.smem, static_cast<cudaStream_t>(stream)>>>(
            bf16p(args->out_bf16), bf16c(args->weight), bf16c(args->x), n_i32, x_stride_n_i32);
        return launch_error(entry, tuple.variant);
    }

    return failf(D41F_ERR_UNSUPPORTED,
                 "%s: no bound variant for (num_heads %d, head_dim %d, do_norm %d, norm_eps %g, "
                 "do_rope %d, rotary_dim %d, rope_offset %d, is_neox %d, conjugate %d, "
                 "do_hadamard %d, hadamard_scale %g, cast_fmt %d, num_per_channels %d, round_sf "
                 "%d, sf_format %d, return_bf16 %d, bf16_stage %d, return_quant %d, "
                 "cache_quantized_dtype %d, block_size %d, positions_i64 %d); the compiled "
                 "tuples are e4m3_ue8m0_neox_rot128, e4m3_ue8m0_norm_rope_store and "
                 "norm_only_bf16_nocache",
                 entry, static_cast<int>(args->num_heads), static_cast<int>(args->head_dim),
                 static_cast<int>(args->do_norm), static_cast<double>(args->norm_eps),
                 static_cast<int>(args->do_rope), static_cast<int>(args->rotary_dim),
                 static_cast<int>(args->rope_offset), static_cast<int>(args->is_neox),
                 static_cast<int>(args->conjugate), static_cast<int>(args->do_hadamard),
                 static_cast<double>(args->hadamard_scale), static_cast<int>(args->cast_fmt),
                 static_cast<int>(args->num_per_channels), static_cast<int>(args->round_sf),
                 static_cast<int>(args->sf_format), static_cast<int>(args->return_bf16),
                 static_cast<int>(args->bf16_stage), static_cast<int>(args->return_quant),
                 static_cast<int>(args->cache_quantized_dtype),
                 static_cast<int>(args->block_size), static_cast<int>(positions_i64));
}

}  // extern "C"
