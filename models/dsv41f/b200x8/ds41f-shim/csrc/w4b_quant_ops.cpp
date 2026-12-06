// w4b_quant_ops.cpp - host reference for the "quant" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   norm.py               norm_tl(...)                      -> d41f_norm
//   outlier_detection.py  detect_outlier_and_abort_tl(...)   -> d41f_detect_outlier_and_abort
//   compress.py           compress_and_update_state_prefill_tl(...)
//                                                   -> d41f_compress_and_update_state_prefill
//   compress.py           compress_and_update_state_decode_tl(...)
//                                                   -> d41f_compress_and_update_state_decode
//   compress.py           _num_threads(...)                -> d41f_compress_num_threads
//   compress.py           _compute_dim_block(...)          -> d41f_compress_dim_block
//
// `quant.py` has no factory and no kernel, only the `T.macro` helper
// `ue8m0_exp_scale`; it is inlined here (as with
// store_kv_cache.py::_amax_to_ue8m0_scales) and gets no entry.
//
// Contract: csrc/d41f_abi_w4b_quant.h. These bodies are the host oracle: they
// reproduce the per-element expressions, the guards and the scale arithmetic of
// the TileLang kernels, so a parity harness can compare them on any machine.
// Each entry names the kernel that replaces its loops once the CUDA backing
// lands; the entry name and signature do not change at that point.
//
// Every entry validates all descriptors, all factory scalars and every index it
// is about to use before the first write, so a rejected call leaves every output
// byte untouched.

#include "d41f_abi.h"
#include "d41f_abi_w4b_quant.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeBF16 = 1;
constexpr int32_t kDtypeFP8E4M3 = 2;
constexpr int32_t kDtypeFP8E5M2 = 3;
constexpr int32_t kDtypeFP4 = 4;
constexpr int32_t kDtypeI32 = 5;
constexpr int32_t kDtypeU8 = 6;

// tilelang_ops/common.py constants, verbatim.
constexpr float kFP8E4M3Max = 448.0f;
constexpr float kFP8AmaxMargin = 1e-4f;

// norm.py asserts `0 < d <= 8192`; the host oracle keeps its row buffers on the
// stack at that bound.
constexpr int32_t kMaxDim = 8192;

constexpr uint32_t kNormAllFlags = D41F_NORM_HAS_RESIDUAL | D41F_NORM_DO_FP8_CAST |
                                   D41F_NORM_TMA_ALIGNED_SF | D41F_NORM_ROUND_SF |
                                   D41F_NORM_PACKED_UE8M0 | D41F_NORM_RETURN_ORIGIN;

constexpr int32_t kCompressBlocksPerSeq = 32;  // compress.py BLOCKS_PER_SEQ

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

const char *dtype_name(int32_t dtype) {
    switch (dtype) {
        case kDtypeF32:
            return "f32";
        case kDtypeBF16:
            return "bf16";
        case kDtypeFP8E4M3:
            return "fp8_e4m3";
        case kDtypeFP8E5M2:
            return "fp8_e5m2";
        case kDtypeFP4:
            return "fp4_e2m1";
        case kDtypeI32:
            return "i32";
        case kDtypeU8:
            return "u8";
        default:
            return "other";
    }
}

// --- float conversions (identical to the kv-cache group's convention) ------

float bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// round to nearest even, like __float2bfloat16
uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

int round_half_even_to_int(float value) {
    const float base = std::floor(value);
    const float fraction = value - base;
    int result = static_cast<int>(base);
    if (fraction > 0.5f) {
        result += 1;
    } else if (fraction == 0.5f && (result & 1) != 0) {
        result += 1;
    }
    return result;
}

// e4m3 cast: round to nearest even on the destination grid, saturate at 448
// (__NV_SATFINITE). Shared with d41f_store_kv_cache / d41f_load_paged_kv_cache.
uint8_t f32_to_fp8_e4m3(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = (bits >> 31) != 0 ? 0x80u : 0x00u;
    const float magnitude = std::fabs(value);
    if (magnitude != magnitude) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (magnitude == 0.0f) {
        return sign;
    }
    int e8 = std::ilogb(magnitude);
    if (e8 < -6) {
        e8 = -6;
    }
    const float quantum = std::ldexp(1.0f, e8 - 3);
    int q = round_half_even_to_int(magnitude / quantum);
    if (q >= 16) {
        q = 8;
        e8 += 1;
    }
    if (e8 > 8) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (e8 == 8 && q > 14) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    int exponent_field;
    int mantissa_field;
    if (e8 == -6 && q < 8) {
        exponent_field = 0;
        mantissa_field = q;
    } else {
        exponent_field = e8 + 7;
        mantissa_field = q - 8;
    }
    return static_cast<uint8_t>(sign | (exponent_field << 3) | mantissa_field);
}

// tilelang_ops/quant.py::ue8m0_exp_scale, bit for bit:
//   scale_bits = reinterpret(uint32, scale)
//   return -reinterpret(int32, ((scale_bits - 1) >> 23) + 1 - 127)
// The subtraction rounds a non-power-of-two scale up to the next power of two, so
// the result is -ceil(log2(scale)).
int32_t ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

// reinterpret(float32, (exp + 127) << 23) == 2^exp.
float exp_to_f32(int32_t exponent) {
    const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// The ue8m0 dequant scale byte of 2^exponent.
uint8_t exp_to_ue8m0_byte(int32_t exponent) {
    return static_cast<uint8_t>(-exponent + 127);
}

// --- typed scalar access ---------------------------------------------------

bool supported_dtype(int32_t dtype) {
    return dtype == kDtypeF32 || dtype == kDtypeBF16 || dtype == kDtypeFP8E4M3;
}

float read_scalar(const void *base, int64_t offset, int32_t dtype) {
    switch (dtype) {
        case kDtypeBF16:
            return bf16_to_f32(static_cast<const uint16_t *>(base)[offset]);
        case kDtypeFP8E4M3:
            return static_cast<float>(static_cast<const uint8_t *>(base)[offset]);
        default:
            return static_cast<const float *>(base)[offset];
    }
}

void write_scalar(void *base, int64_t offset, int32_t dtype, float value) {
    switch (dtype) {
        case kDtypeBF16:
            static_cast<uint16_t *>(base)[offset] = f32_to_bf16(value);
            return;
        case kDtypeF32:
            static_cast<float *>(base)[offset] = value;
            return;
        default:
            static_cast<uint8_t *>(base)[offset] = f32_to_fp8_e4m3(value);
            return;
    }
}

// A value rounded to the storage dtype and back to f32, i.e. T.cast(T.cast(v,
// dtype), reduce_dtype) for reduce_dtype == f32. This is the domain of the amax.
float dtype_round(float value, int32_t dtype) {
    if (dtype == kDtypeBF16) {
        return bf16_to_f32(f32_to_bf16(value));
    }
    return value;
}

// --- descriptor gates ------------------------------------------------------

int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name(dtype), static_cast<int>(dtype));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    return D41F_OK;
}

// T.Tensor in the upstream prim_funcs is a dense buffer: a descriptor with a pad
// would make the device address the wrong element, so a non-dense descriptor is
// rejected before the first write instead of being silently mis-indexed.
int32_t require_dense(const d41f_tensor *tensor, const char *role) {
    for (int32_t axis = 0; axis + 1 < tensor->ndim; ++axis) {
        const int64_t expected = tensor->shape[axis + 1] * tensor->stride[axis + 1];
        if (tensor->stride[axis] != expected) {
            return failf(D41F_ERR_SHAPE,
                         "%s: dense layout required, stride[%d] is %lld but shape/stride give %lld",
                         role, static_cast<int>(axis),
                         static_cast<long long>(tensor->stride[axis]),
                         static_cast<long long>(expected));
        }
    }
    if (tensor->stride[tensor->ndim - 1] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: dense layout required, stride[%d] is %lld", role,
                     static_cast<int>(tensor->ndim - 1),
                     static_cast<long long>(tensor->stride[tensor->ndim - 1]));
    }
    return D41F_OK;
}

int32_t require_flat(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, dtype, 1);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: 1-D tensors must be contiguous, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

// Innermost axis dense, outer strides free (the T.StridedTensor row layouts).
int32_t require_strided_rows(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    if (!supported_dtype(tensor->dtype)) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %s (%d) is out of scope for this group", role,
                     dtype_name(tensor->dtype), static_cast<int>(tensor->dtype));
    }
    if (tensor->stride[ndim - 1] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride must be 1, got %lld", role,
                     static_cast<long long>(tensor->stride[ndim - 1]));
    }
    return D41F_OK;
}

int32_t require_positive(int32_t value, const char *name) {
    if (value <= 0) {
        return failf(D41F_ERR_INVALID, "%s must be positive, got %d", name, static_cast<int>(value));
    }
    return D41F_OK;
}

// Exact 3-D geometry, used for the frozen scale-factor layouts.
int32_t require_exact_shape3(const d41f_tensor *tensor, const char *role, int64_t d0, int64_t d1,
                             int64_t d2) {
    if (tensor->shape[0] != d0 || tensor->shape[1] != d1 || tensor->shape[2] != d2) {
        return failf(D41F_ERR_SHAPE, "%s: expected [%lld,%lld,%lld], got [%lld,%lld,%lld]", role,
                     static_cast<long long>(d0), static_cast<long long>(d1),
                     static_cast<long long>(d2), static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    return D41F_OK;
}

int32_t require_exact_stride3(const d41f_tensor *tensor, const char *role, int64_t s0, int64_t s1,
                              int64_t s2) {
    if (tensor->stride[0] != s0 || tensor->stride[1] != s1 || tensor->stride[2] != s2) {
        return failf(D41F_ERR_SHAPE, "%s: expected stride (%lld,%lld,%lld), got (%lld,%lld,%lld)",
                     role, static_cast<long long>(s0), static_cast<long long>(s1),
                     static_cast<long long>(s2), static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->stride[2]));
    }
    return D41F_OK;
}

int64_t align_up(int64_t value, int64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

// compress.py's scheduling helpers.
int64_t next_power_of_two(int64_t value) {
    int64_t result = 1;
    while (result < value) {
        result <<= 1;
    }
    return result;
}

int64_t compress_num_threads(int64_t elements, int64_t elements_per_thread, int64_t max_threads) {
    const int64_t blocks = (elements + elements_per_thread - 1) / elements_per_thread;
    int64_t threads = next_power_of_two(blocks);
    if (threads < 32) {
        threads = 32;
    }
    if (threads > max_threads) {
        threads = max_threads;
    }
    return threads;
}

int64_t gcd64(int64_t a, int64_t b) {
    while (b != 0) {
        const int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// --- norm -----------------------------------------------------------------

// The four scale-factor layouts upstream can freeze at JIT time.
enum SfLayout {
    kSfRowMajorF32 = 0,
    kSfRowMajorPacked = 1,
    kSfColMajorF32 = 2,
    kSfColMajorPacked = 3,
};

struct NormGeometry {
    int64_t batch;
    int64_t seqlen;
    int32_t d;
    int32_t dtype;
    int32_t return_dtype;
    bool fp8;
    bool packed;
    SfLayout sf_layout;
    int64_t d_scale;
};

// Writes one scale factor for (batch, row, group) in the selected layout.
void write_sf(const d41f_tensor *sf, const NormGeometry &geom, int64_t batch, int64_t row,
              int64_t group, int32_t flags, int32_t exponent) {
    if (geom.sf_layout == kSfRowMajorPacked) {
        uint8_t *dst = static_cast<uint8_t *>(sf->data) + batch * sf->stride[0] +
                       row * sf->stride[1] + group;
        *dst = exp_to_ue8m0_byte(exponent);
        return;
    }
    if (geom.sf_layout == kSfColMajorPacked) {
        uint8_t *dst = static_cast<uint8_t *>(sf->data) + batch * sf->stride[0] + row * sf->stride[1] +
                       (group / 4) * sf->stride[2] + (group % 4);
        *dst = exp_to_ue8m0_byte(exponent);
        return;
    }
    (void)flags;
}

}  // namespace

namespace {

// The bound `d41f_norm` variants. A row is a *key*, not a description: every
// field is part of the equality test, because the exporter bakes all of them into
// the device code (the 5120 residual kernels with eps 1e-6 and eps 1e-20 have the
// same byte size but different sha256, and a `flags` value decides whether the
// kernel takes residual arguments at all).
//
//   dim                  row width the kernel indexes (dense, no row-stride arg)
//   flags                the exact ABI flag set the variant was traced with.
//                        Exact, not a mask: a caller that asks for RETURN_ORIGIN
//                        must not land on a kernel that never writes y_origin,
//                        and a caller without HAS_RESIDUAL must not land on one
//                        whose signature starts with the residual operands.
//                        30 = DO_FP8_CAST|TMA_ALIGNED_SF|ROUND_SF|PACKED_UE8M0
//                        (the layer's cast probe), 63 = 30|HAS_RESIDUAL|
//                        RETURN_ORIGIN and 58 = 30 without TMA_ALIGNED_SF plus
//                        RETURN_ORIGIN are therefore three different rows, and
//                        each is bound; none is "almost" another. 58's cleared
//                        TMA bit is what makes the dispatcher validate (and the
//                        kernel write) the row-major packed scale layout the
//                        port's GEMM consumes, instead of the col-major one.
//   xdim                 2 (flat `seqlen` grid) or 3 (`batch * seqlen`)
//   num_per_channels     the scale-factor group size; kNormAnyNpc when the
//                        variant writes no scale factors (npc is unused there)
//   eps, out_scale       compared bit for bit, never with `==`. The text side's
//                        eps is 1e-20 (`ds41f-model/tests/fixtures/config.json`
//                        -> text_config/rms_norm_eps, and layer0.rs defaults to
//                        1e-20 when the key is absent); the 1e-6 rows are the
//                        vision tower's (vision.rs / vit.py) and stay bound
struct NormVariantRow {
    int32_t dim;
    uint32_t flags;
    int32_t xdim;
    int32_t num_per_channels;
    float eps;
    float out_scale;
    const char *name;
};

constexpr int32_t kNormAnyNpc = 0;

constexpr uint32_t kNormBf16Flags = D41F_NORM_HAS_RESIDUAL;
constexpr uint32_t kNormPlainFlags = 0u;
constexpr uint32_t kNormCastFlags = D41F_NORM_DO_FP8_CAST | D41F_NORM_TMA_ALIGNED_SF |
                                    D41F_NORM_ROUND_SF | D41F_NORM_PACKED_UE8M0;
constexpr uint32_t kNormFp8Flags = kNormCastFlags | D41F_NORM_HAS_RESIDUAL |
                                   D41F_NORM_RETURN_ORIGIN;
// The reference's fused spelling (`hc.py:360-364`): fp8 out, row-major packed
// ue8m0 scales (TMA_ALIGNED_SF clear, which is `use_tma_aligned_col_major_sf=
// False` in norm.py) and the bf16 `y_origin` the gate/q-b path also reads. No
// residual: the layer's mix already applied it. The 30 rows above stay the
// col-major spelling; the flag bit is the layout key.
constexpr uint32_t kNormFusedOriginFlags = D41F_NORM_DO_FP8_CAST | D41F_NORM_ROUND_SF |
                                          D41F_NORM_PACKED_UE8M0 | D41F_NORM_RETURN_ORIGIN;

constexpr NormVariantRow kNormVariantTable[D41F_NORM_VARIANT_COUNT] = {
    // w4bcd exports (d = 4096, eps 1e-6).
    {4096, kNormBf16Flags, 3, kNormAnyNpc, 1.0e-6f, 1.0f, "norm_tl/bf16_resid"},
    {4096, kNormFp8Flags, 2, 128, 1.0e-6f, 1.0f, "norm_tl/fp8_ue8m0_sf"},
    // w6norm exports (d = 5120, the text layer's hidden width).
    {5120, kNormBf16Flags, 3, kNormAnyNpc, 1.0e-6f, 1.0f, "norm_tl/d5120_bf16_resid"},
    {5120, kNormFp8Flags, 2, 128, 1.0e-6f, 1.0f, "norm_tl/d5120_fp8_ue8m0_sf"},
    {5120, kNormPlainFlags, 2, kNormAnyNpc, 1.0e-20f, 1.0f, "norm_tl/d5120_bf16_plain_x2"},
    {5120, kNormPlainFlags, 3, kNormAnyNpc, 1.0e-20f, 1.0f, "norm_tl/d5120_bf16_plain_x3"},
    {5120, kNormBf16Flags, 3, kNormAnyNpc, 1.0e-20f, 1.0f, "norm_tl/d5120_bf16_resid_x3_eps1e20"},
    {5120, kNormCastFlags, 2, 128, 1.0e-20f, 1.0f, "norm_tl/d5120_fp8_ue8m0_npc128_nr"},
    {5120, kNormCastFlags, 2, 32, 1.0e-20f, 1.0f, "norm_tl/d5120_fp8_ue8m0_npc32"},
    // The layer's s8_q_a_norm: q_lora is 1280 wide, plain bf16, xdim 2. Its launch
    // shape is NOT the 5120 one (32 threads, no dynamic smem), which is why the
    // launcher takes (threads, smem) from the row instead of a shared constant.
    {1280, kNormPlainFlags, 2, kNormAnyNpc, 1.0e-20f, 1.0f, "norm_tl/d1280_bf16_plain_x2"},
    // The vision tower's three norm steps: d = 1024 at eps 1e-6, once with the
    // residual add (xdim 3) and once plain (xdim 2). The driver tries xdim 3 and
    // then 2, so both spellings must be bound.
    {1024, kNormBf16Flags, 3, kNormAnyNpc, 1.0e-6f, 1.0f, "norm_tl/d1024_bf16_resid"},
    {1024, kNormPlainFlags, 2, kNormAnyNpc, 1.0e-6f, 1.0f, "norm_tl/d1024_bf16_plain"},
    // A1: one call for bf16 + fp8 + row-major packed e8m0 scales, the reference's
    // layer norm (`return_bf16=True, **cast_kwargs`). d = 5120 serves the
    // attention norm (s3) and the FFN norm (s16); d = 1280 serves q_a's norm
    // (s8). Appended so every earlier index stays stable.
    {5120, kNormFusedOriginFlags, 2, 32, 1.0e-20f, 1.0f,
     "norm_tl/d5120_fp8_ue8m0_npc32_rm_origin"},
    {1280, kNormFusedOriginFlags, 2, 32, 1.0e-20f, 1.0f,
     "norm_tl/d1280_fp8_ue8m0_npc32_rm_origin"},
};

// Bit equality: eps and out_scale are baked into the device code, so a value that
// merely compares equal as a float would still be a different kernel.
inline bool same_bits(float a, float b) {
    uint32_t left = 0;
    uint32_t right = 0;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right;
}

}  // namespace

extern "C" {

uint32_t d41f_norm_required_tensors(uint32_t flags) {
    uint32_t need = 0;
    if ((flags & D41F_NORM_HAS_RESIDUAL) != 0) need |= D41F_NORM_NEEDS_RESIDUAL;
    if ((flags & D41F_NORM_DO_FP8_CAST) != 0) need |= D41F_NORM_NEEDS_SF;
    if ((flags & D41F_NORM_RETURN_ORIGIN) != 0) need |= D41F_NORM_NEEDS_ORIGIN;
    return need;
}

int32_t d41f_norm_check_presence(uint32_t flags, const void *residual, const void *residual_out,
                                 const void *sf, const void *y_origin) {
    const uint32_t need = d41f_norm_required_tensors(flags);
    if ((need & D41F_NORM_NEEDS_RESIDUAL) != 0) {
        if (residual == nullptr || residual_out == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "norm: flags 0x%x set HAS_RESIDUAL, so residual and residual_out are "
                         "required",
                         static_cast<unsigned>(flags));
        }
    } else if (residual != nullptr || residual_out != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "norm: flags 0x%x clear HAS_RESIDUAL, so residual and residual_out must be "
                     "null",
                     static_cast<unsigned>(flags));
    }
    if ((need & D41F_NORM_NEEDS_SF) != 0) {
        if (sf == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "norm: flags 0x%x set DO_FP8_CAST, so sf is required",
                         static_cast<unsigned>(flags));
        }
    } else if (sf != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "norm: flags 0x%x clear DO_FP8_CAST, so sf must be null",
                     static_cast<unsigned>(flags));
    }
    if ((need & D41F_NORM_NEEDS_ORIGIN) != 0) {
        if (y_origin == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "norm: flags 0x%x set RETURN_ORIGIN, so y_origin is required",
                         static_cast<unsigned>(flags));
        }
    } else if (y_origin != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "norm: flags 0x%x clear RETURN_ORIGIN, so y_origin must be null",
                     static_cast<unsigned>(flags));
    }
    return D41F_OK;
}

int32_t d41f_norm_variant(int32_t d, uint32_t flags, int32_t xdim, int32_t num_per_channels,
                          int32_t shared_sf_block_m, float eps, float out_scale) {
    // shared_sf_block_m is a row key of its own: every bound variant bakes 0 (the
    // mega-MoE shared factor path has no exported kernel), so a caller asking for
    // a block size is rejected here instead of being served without the output.
    if (shared_sf_block_m != 0) {
        return D41F_NORM_VARIANT_NONE;
    }
    for (int32_t i = 0; i < D41F_NORM_VARIANT_COUNT; ++i) {
        const NormVariantRow &row = kNormVariantTable[i];
        if (row.dim != d || row.flags != flags || row.xdim != xdim ||
            !same_bits(row.eps, eps) || !same_bits(row.out_scale, out_scale)) {
            continue;
        }
        if (row.num_per_channels != kNormAnyNpc && row.num_per_channels != num_per_channels) {
            continue;
        }
        return i;
    }
    return D41F_NORM_VARIANT_NONE;
}

int32_t d41f_norm_variant_dim(int32_t variant) {
    if (variant < 0 || variant >= D41F_NORM_VARIANT_COUNT) {
        return 0;
    }
    return kNormVariantTable[variant].dim;
}

const char *d41f_norm_variant_name(int32_t variant) {
    if (variant < 0 || variant >= D41F_NORM_VARIANT_COUNT) {
        return "";
    }
    return kNormVariantTable[variant].name;
}

int32_t d41f_norm_variant_is_fp8(int32_t variant) {
    if (variant < 0 || variant >= D41F_NORM_VARIANT_COUNT) {
        return 0;
    }
    return (kNormVariantTable[variant].flags & D41F_NORM_DO_FP8_CAST) != 0 ? 1 : 0;
}

int32_t d41f_norm_ref(const d41f_tensor *x, d41f_tensor *y, const d41f_tensor *w,
                  const d41f_tensor *residual, d41f_tensor *residual_out, d41f_tensor *sf,
                  d41f_tensor *shared_sf, d41f_tensor *y_origin, const d41f_norm_args *args,
                  void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "norm: args is null");
    }
    const uint32_t flags = args->flags;
    if ((flags & ~kNormAllFlags) != 0) {
        return failf(D41F_ERR_INVALID, "norm: flags 0x%x carry unknown bits (mask 0x%x)",
                     static_cast<unsigned>(flags), static_cast<unsigned>(kNormAllFlags));
    }
    const bool has_residual = (flags & D41F_NORM_HAS_RESIDUAL) != 0;
    const bool fp8 = (flags & D41F_NORM_DO_FP8_CAST) != 0;
    const bool tma_sf = (flags & D41F_NORM_TMA_ALIGNED_SF) != 0;
    const bool round_sf = (flags & D41F_NORM_ROUND_SF) != 0;
    const bool packed_sf = (flags & D41F_NORM_PACKED_UE8M0) != 0;
    const bool return_origin = (flags & D41F_NORM_RETURN_ORIGIN) != 0;

    if (args->xdim != 2 && args->xdim != 3) {
        return failf(D41F_ERR_INVALID, "norm: xdim %d is not 2 or 3 (upstream asserts)",
                     static_cast<int>(args->xdim));
    }
    if (args->reduce_dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "norm: reduce_dtype %s (%d) is out of scope; every upstream caller uses "
                     "float32 and any other accumulator changes every bit",
                     dtype_name(args->reduce_dtype), static_cast<int>(args->reduce_dtype));
    }
    if (!(args->eps >= 0.0f)) {
        return failf(D41F_ERR_INVALID, "norm: eps must be non-negative");
    }
    if (packed_sf && !round_sf) {
        return failf(D41F_ERR_INVALID, "norm: packed ue8m0 scale factors need round_sf");
    }
    if (args->shared_sf_block_m < 0) {
        return failf(D41F_ERR_INVALID, "norm: shared_sf_block_m %d must be non-negative",
                     static_cast<int>(args->shared_sf_block_m));
    }

    /* The flag-derived presence rule, shared with the CUDA launcher: one source of
     * truth for which optional descriptors a flag set requires. */
    const int32_t presence =
        d41f_norm_check_presence(flags, residual, residual_out, sf, y_origin);
    if (presence != D41F_OK) {
        return presence;
    }

    int32_t rc = require_strided_rows(x, "norm: x", 3);
    if (rc != D41F_OK) {
        return rc;
    }
    const int32_t dtype = x->dtype;
    if (dtype != kDtypeBF16 && dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED, "norm: x dtype %s is out of scope (bf16/f32 only)",
                     dtype_name(dtype));
    }
    const int64_t batch = x->shape[0];
    const int64_t seqlen = x->shape[1];
    const int64_t d64 = x->shape[2];
    if (d64 <= 0 || d64 > kMaxDim) {
        return failf(D41F_ERR_SHAPE, "norm: d %lld is outside (0,%d]", static_cast<long long>(d64),
                     static_cast<int>(kMaxDim));
    }
    if (batch <= 0 || seqlen < 0) {
        return failf(D41F_ERR_SHAPE, "norm: shape [%lld,%lld,%lld] is not usable",
                     static_cast<long long>(batch), static_cast<long long>(seqlen),
                     static_cast<long long>(d64));
    }
    const int32_t d = static_cast<int32_t>(d64);
    const int32_t return_dtype = fp8 ? kDtypeFP8E4M3 : dtype;

    rc = require_tensor(y, "norm: y", return_dtype, 3);
    if (rc != D41F_OK) {
        return rc;
    }
    if (y->shape[0] != batch || y->shape[1] != seqlen || y->shape[2] != d64) {
        return failf(D41F_ERR_SHAPE, "norm: y must share x's shape");
    }
    if (y->stride[2] != 1) {
        return failf(D41F_ERR_SHAPE, "norm: y innermost stride must be 1, got %lld",
                     static_cast<long long>(y->stride[2]));
    }
    rc = require_flat(w, "norm: w", dtype);
    if (rc == D41F_OK && w->shape[0] != d64) {
        return failf(D41F_ERR_SHAPE, "norm: w has %lld elements, d is %lld",
                     static_cast<long long>(w->shape[0]), static_cast<long long>(d64));
    }
    if (rc != D41F_OK) {
        return rc;
    }

    // Optional tensors are present exactly when their flag is on: a caller that
    // forgets one gets a rejection instead of a silent no-op.
    if (has_residual) {
        if (residual == nullptr || residual_out == nullptr) {
            return failf(D41F_ERR_INVALID, "norm: residual flags need both residual tensors");
        }
        rc = require_tensor(residual, "norm: residual", dtype, 3);
        if (rc == D41F_OK) {
            rc = require_tensor(residual_out, "norm: residual_out", dtype, 3);
        }
        if (rc != D41F_OK) {
            return rc;
        }
        for (int32_t which = 0; which < 2; ++which) {
            const d41f_tensor *tensor = which == 0 ? residual : residual_out;
            if (tensor->shape[0] != batch || tensor->shape[1] != seqlen || tensor->shape[2] != d64) {
                return failf(D41F_ERR_SHAPE, "norm: residual tensors must share x's shape");
            }
            if (tensor->stride[2] != 1) {
                return failf(D41F_ERR_SHAPE, "norm: residual innermost stride must be 1");
            }
        }
        if (residual->stride[0] != residual_out->stride[0] ||
            residual->stride[1] != residual_out->stride[1]) {
            // Not a device requirement, but the two are declared with one layout
            // upstream; a mismatch is far more likely a bug than intent.
            return failf(D41F_ERR_SHAPE, "norm: residual and residual_out strides disagree");
        }
    } else if (residual != nullptr || residual_out != nullptr) {
        return failf(D41F_ERR_INVALID, "norm: residual tensors are not flagged");
    }

    if (return_origin) {
        if (y_origin == nullptr) {
            return failf(D41F_ERR_INVALID, "norm: return_origin needs y_origin");
        }
        rc = require_tensor(y_origin, "norm: y_origin", dtype, 3);
        if (rc == D41F_OK && (y_origin->shape[0] != batch || y_origin->shape[1] != seqlen ||
                              y_origin->shape[2] != d64)) {
            return failf(D41F_ERR_SHAPE, "norm: y_origin must share x's shape");
        }
        if (rc == D41F_OK && y_origin->stride[2] != 1) {
            return failf(D41F_ERR_SHAPE, "norm: y_origin innermost stride must be 1");
        }
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (y_origin != nullptr) {
        return failf(D41F_ERR_INVALID, "norm: y_origin is not flagged");
    }

    NormGeometry geom{};
    geom.batch = batch;
    geom.seqlen = seqlen;
    geom.d = d;
    geom.dtype = dtype;
    geom.return_dtype = return_dtype;
    geom.fp8 = fp8;
    geom.packed = packed_sf;
    geom.d_scale = 0;

    if (fp8) {
        if (sf == nullptr) {
            return failf(D41F_ERR_INVALID, "norm: fp8 cast needs sf");
        }
        if (args->num_per_channels <= 0) {
            return failf(D41F_ERR_INVALID, "norm: num_per_channels %d must be positive",
                         static_cast<int>(args->num_per_channels));
        }
        if (d % args->num_per_channels != 0) {
            return failf(D41F_ERR_SHAPE,
                         "norm: d %d is not a multiple of num_per_channels %d", static_cast<int>(d),
                         static_cast<int>(args->num_per_channels));
        }
        const int64_t ds = d / args->num_per_channels;
        geom.d_scale = ds;
        const int64_t aligned_ds = (ds + 3) / 4;
        const int64_t aligned_rows = align_up(seqlen, 4);
        const int32_t expected_dtype = packed_sf ? kDtypeU8 : kDtypeF32;
        if (tma_sf && packed_sf) {
            geom.sf_layout = kSfColMajorPacked;
            rc = require_tensor(sf, "norm: sf", expected_dtype, 4);
            if (rc == D41F_OK) {
                rc = require_exact_shape3(sf, "norm: sf", batch, seqlen, aligned_ds);
            }
            if (rc == D41F_OK && sf->shape[3] != 4) {
                return failf(D41F_ERR_SHAPE, "norm: col-major packed sf needs a trailing 4, got %lld",
                             static_cast<long long>(sf->shape[3]));
            }
            if (rc == D41F_OK) {
                /* Packed ue8m0 bytes: one 4-byte group per row, so the g/4
                 * plane is align(seqlen,4) rows x 4 bytes. The exported store is
                 * `sf[b*ads*row + g4*row + s*4 + g%4]`; a 16-byte row (four
                 * bytes times four) would index 4x past the plane. */
                const int64_t row_stride = aligned_rows * 4;
                if (sf->stride[0] != aligned_ds * row_stride || sf->stride[1] != 4 ||
                    sf->stride[2] != row_stride || sf->stride[3] != 1) {
                    return failf(D41F_ERR_SHAPE,
                                 "norm: col-major packed sf must be strided (%lld,4,%lld,1)",
                                 static_cast<long long>(aligned_ds * row_stride),
                                 static_cast<long long>(row_stride));
                }
            }
        } else if (tma_sf) {
            geom.sf_layout = kSfColMajorF32;
            rc = require_tensor(sf, "norm: sf", expected_dtype, 3);
            if (rc == D41F_OK) {
                rc = require_exact_shape3(sf, "norm: sf", batch, seqlen, ds);
            }
            if (rc == D41F_OK) {
                rc = require_exact_stride3(sf, "norm: sf", ds * aligned_rows, 1, aligned_rows);
            }
        } else if (packed_sf) {
            geom.sf_layout = kSfRowMajorPacked;
            rc = require_tensor(sf, "norm: sf", expected_dtype, 3);
            if (rc == D41F_OK) {
                rc = require_exact_shape3(sf, "norm: sf", batch, seqlen, ds);
            }
            if (rc == D41F_OK && sf->stride[2] != 1) {
                return failf(D41F_ERR_SHAPE, "norm: packed sf innermost stride must be 1");
            }
            if (rc == D41F_OK && sf->stride[1] < ds) {
                return failf(D41F_ERR_SHAPE,
                             "norm: packed sf row stride %lld is smaller than d/num_per_channels "
                             "(%lld)",
                             static_cast<long long>(sf->stride[1]), static_cast<long long>(ds));
            }
        } else {
            geom.sf_layout = kSfRowMajorF32;
            rc = require_tensor(sf, "norm: sf", expected_dtype, 3);
            if (rc == D41F_OK) {
                rc = require_exact_shape3(sf, "norm: sf", batch, seqlen, ds);
            }
            if (rc == D41F_OK) {
                // Upstream freezes this one dense.
                rc = require_exact_stride3(sf, "norm: sf", seqlen * ds, ds, 1);
            }
        }
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (sf != nullptr) {
        return failf(D41F_ERR_INVALID, "norm: sf is not flagged, pass null");
    }

    int64_t shared_rows = 0;
    int64_t shared_block_m = 0;
    int64_t shared_aligned_m = 0;
    if (args->shared_sf_block_m > 0) {
        if (!fp8 || !round_sf || args->num_per_channels != 32) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "norm: shared_sf needs the fp8 cast, round_sf and num_per_channels 32 "
                         "(upstream asserts)");
        }
        if (d % 128 != 0) {
            return failf(D41F_ERR_SHAPE, "norm: shared_sf needs d %% 128 == 0, d is %d",
                         static_cast<int>(d));
        }
        if (batch != 1) {
            return failf(D41F_ERR_SHAPE,
                         "norm: shared_sf has no batch axis; the caller must pass batch 1, got %lld",
                         static_cast<long long>(batch));
        }
        if (shared_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "norm: shared_sf_block_m needs shared_sf");
        }
        rc = require_tensor(shared_sf, "norm: shared_sf", kDtypeU8, 3);
        if (rc != D41F_OK) {
            return rc;
        }
        shared_block_m = args->shared_sf_block_m;
        shared_aligned_m = align_up(shared_block_m, 128);
        shared_rows = shared_sf->shape[0];
        if (shared_sf->shape[1] != d / 128 || shared_sf->shape[2] != 4) {
            return failf(D41F_ERR_SHAPE, "norm: shared_sf must be [rows,%d,4], got [%lld,%lld,%lld]",
                         static_cast<int>(d / 128), static_cast<long long>(shared_sf->shape[0]),
                         static_cast<long long>(shared_sf->shape[1]),
                         static_cast<long long>(shared_sf->shape[2]));
        }
        if (shared_sf->stride[0] != 4 || shared_sf->stride[1] != shared_rows * 4 ||
            shared_sf->stride[2] != 1) {
            return failf(D41F_ERR_SHAPE,
                         "norm: shared_sf must be strided (4,%lld,1), got (%lld,%lld,%lld)",
                         static_cast<long long>(shared_rows * 4),
                         static_cast<long long>(shared_sf->stride[0]),
                         static_cast<long long>(shared_sf->stride[1]),
                         static_cast<long long>(shared_sf->stride[2]));
        }
        if (shared_rows < align_up(seqlen, shared_block_m) / shared_block_m * shared_aligned_m) {
            return failf(D41F_ERR_SHAPE,
                         "norm: shared_sf holds %lld rows, seqlen %lld in blocks of %lld needs %lld",
                         static_cast<long long>(shared_rows), static_cast<long long>(seqlen),
                         static_cast<long long>(shared_block_m),
                         static_cast<long long>(align_up(seqlen, shared_block_m) / shared_block_m *
                                                shared_aligned_m));
        }
    } else if (shared_sf != nullptr) {
        return failf(D41F_ERR_INVALID, "norm: shared_sf is not flagged, pass null");
    }

    // CUDA backing: norm_tl(...) takes over here. The kernel is one CTA per
    // blk_m-row tile (per batch when xdim == 3) and executes the per-row body
    // below; its fragments are blk_m x blk_d with blk_d >= d, so the padded
    // lanes are masked exactly like these `j < d` guards.
    const int32_t npc = fp8 ? args->num_per_channels : 1;
    float x_local[kMaxDim];
    float y_local[kMaxDim];

    const int64_t batch_end = args->xdim == 2 ? 1 : batch;

    for (int64_t bb = 0; bb < batch_end; ++bb) {
        for (int64_t s = 0; s < seqlen; ++s) {
            const int64_t x_base = bb * x->stride[0] + s * x->stride[1];
            if (has_residual) {
                const int64_t r_base = bb * residual->stride[0] + s * residual->stride[1];
                const int64_t ro_base = bb * residual_out->stride[0] + s * residual_out->stride[1];
                for (int32_t j = 0; j < d; ++j) {
                    const float sum = read_scalar(x->data, x_base + j, dtype) +
                                      read_scalar(residual->data, r_base + j, dtype);
                    const float rounded = dtype_round(sum, dtype);
                    x_local[j] = rounded;
                    write_scalar(residual_out->data, ro_base + j, dtype, rounded);
                }
            } else {
                for (int32_t j = 0; j < d; ++j) {
                    x_local[j] = read_scalar(x->data, x_base + j, dtype);
                }
            }

            float sum_squares = 0.0f;
            for (int32_t j = 0; j < d; ++j) {
                sum_squares += x_local[j] * x_local[j];
            }
            const float variance = sum_squares / static_cast<float>(d) + args->eps;
            const float rstd = 1.0f / std::sqrt(variance);

            const int64_t y_base = bb * y->stride[0] + s * y->stride[1];
            const int64_t origin_base =
                y_origin != nullptr ? bb * y_origin->stride[0] + s * y_origin->stride[1] : 0;
            for (int32_t j = 0; j < d; ++j) {
                const float weight = read_scalar(w->data, j, dtype);
                y_local[j] = x_local[j] * rstd * (weight * args->out_scale);
                if (return_origin) {
                    write_scalar(y_origin->data, origin_base + j, dtype, y_local[j]);
                }
                if (!fp8) {
                    write_scalar(y->data, y_base + j, return_dtype, y_local[j]);
                }
            }

            if (!fp8) {
                continue;
            }

            for (int64_t group = 0; group < geom.d_scale; ++group) {
                float amax = 0.0f;
                for (int32_t c = 0; c < npc; ++c) {
                    const float q = dtype_round(y_local[group * npc + c], dtype);
                    const float magnitude = std::fabs(q);
                    if (magnitude > amax) {
                        amax = magnitude;
                    }
                }
                if (!(amax > kFP8AmaxMargin)) {
                    amax = kFP8AmaxMargin;
                }
                int32_t exponent = 0;
                float scale = 0.0f;
                float sf_value = 0.0f;
                if (round_sf) {
                    exponent = ue8m0_exp_scale(amax / kFP8E4M3Max);
                    scale = exp_to_f32(exponent);
                    // The dequant byte is (-exponent + 127); the fp32 spelling of
                    // the same scale is 2^-exponent.
                    sf_value = exp_to_f32(-exponent);
                } else {
                    scale = kFP8E4M3Max / amax;
                    sf_value = amax / kFP8E4M3Max;
                }
                for (int32_t c = 0; c < npc; ++c) {
                    const int32_t j = static_cast<int32_t>(group) * npc + c;
                    const float q = dtype_round(y_local[j], dtype);
                    write_scalar(y->data, y_base + j, return_dtype, q * scale);
                }
                if (!packed_sf) {
                    if (geom.sf_layout == kSfColMajorF32) {
                        float *dst = reinterpret_cast<float *>(
                            static_cast<uint8_t *>(sf->data) +
                            bb * sf->stride[0] * 4 + s * sf->stride[1] * 4 + group * sf->stride[2] * 4);
                        *dst = sf_value;
                    } else {
                        float *dst = reinterpret_cast<float *>(static_cast<uint8_t *>(sf->data) +
                                                               bb * sf->stride[0] * 4 +
                                                               s * sf->stride[1] * 4 + group * 4);
                        *dst = sf_value;
                    }
                } else {
                    write_sf(sf, geom, bb, s, group, static_cast<int32_t>(flags), exponent);
                }
            }

            if (shared_sf != nullptr) {
                // Only valid token rows; the pad rows belong to the caller. The
                // row index is the UTCCP 128x4 transposed token number.
                const int64_t token = bb * seqlen + s;
                const int64_t block = token / shared_block_m;
                const int64_t i = token % shared_block_m;
                const int64_t row = block * shared_aligned_m + (i / 128) * 128 + (i % 32) * 4 +
                                    ((i % 128) / 32);
                if (row < 0 || row >= shared_rows) {
                    return failf(D41F_ERR_SHAPE,
                                 "norm: shared_sf row %lld for token %lld is outside [0,%lld)",
                                 static_cast<long long>(row), static_cast<long long>(token),
                                 static_cast<long long>(shared_rows));
                }
                for (int64_t group = 0; group < geom.d_scale; ++group) {
                    float amax = 0.0f;
                    for (int32_t c = 0; c < npc; ++c) {
                        const float q = dtype_round(y_local[group * npc + c], dtype);
                        const float magnitude = std::fabs(q);
                        if (magnitude > amax) {
                            amax = magnitude;
                        }
                    }
                    if (!(amax > kFP8AmaxMargin)) {
                        amax = kFP8AmaxMargin;
                    }
                    const int32_t exponent = ue8m0_exp_scale(amax / kFP8E4M3Max);
                    uint8_t *dst = static_cast<uint8_t *>(shared_sf->data) + row * 4 +
                                   (group / 4) * shared_rows * 4 + (group % 4);
                    *dst = exp_to_ue8m0_byte(exponent);
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_detect_outlier_and_abort_ref(const d41f_tensor *data, int64_t id, float max_abs,
                                      d41f_outlier_report *report, void *stream) {
    (void)stream;  // see d41f_norm

    if (report == nullptr) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: report is null");
    }
    if (!(max_abs >= 0.0f)) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: max_abs must be non-negative");
    }
    if (data == nullptr) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: data is null");
    }
    if (data->data == nullptr) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: data is null");
    }
    if (d41f_check_tensor(data) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (data->dtype != kDtypeF32 && data->dtype != kDtypeBF16) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "detect_outlier_and_abort: dtype %s (%d) is out of scope (dtype string "
                     "dispatch: f32/bf16 only)",
                     dtype_name(data->dtype), static_cast<int>(data->dtype));
    }
    if (data->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "detect_outlier_and_abort: data must be 1-D, got ndim %d",
                     static_cast<int>(data->ndim));
    }
    if (data->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "detect_outlier_and_abort: data must be contiguous");
    }

    // CUDA backing: detect_outlier_and_abort_tl(dtype, max_abs) takes over here
    // with T.Kernel(ceildiv(numel, 1024), threads=256) and one value per lane;
    // the printf + T.device_assert(False) of that kernel becomes this report.
    const int64_t numel = data->shape[0];
    d41f_outlier_report result{};
    result.offset = -1;
    result.value = 0.0f;
    result.found = 0;
    for (int64_t offset = 0; offset < numel; ++offset) {
        const float value = read_scalar(data->data, offset, data->dtype);
        if (value != value || value <= -max_abs || value >= max_abs) {
            result.offset = offset;
            result.value = value;
            result.found = 1;
            (void)id;  // only the device printf carries the tag
            break;
        }
    }
    // The report is written in full, padding included: `result{}` leaves the tail
    // bytes between `reserved` and `sizeof` indeterminate, and a caller comparing
    // the struct byte for byte (as the parity harness does) would see whatever the
    // compiler left there. Zeroing the destination first makes every byte defined
    // whichever way the assignment is lowered.
    std::memset(report, 0, sizeof(*report));
    *report = result;

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_compress_and_update_state_prefill_ref(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream) {
    (void)stream;  // see d41f_norm

    if (compress_ratio != 1 && compress_ratio != 2) {
        return failf(D41F_ERR_INVALID,
                     "compress_prefill: compress_ratio %d is not 1 or 2 (upstream asserts)",
                     static_cast<int>(compress_ratio));
    }
    if (has_index != 0 && has_index != 1) {
        return failf(D41F_ERR_INVALID, "compress_prefill: has_index %d is not 0 or 1",
                     static_cast<int>(has_index));
    }

    int32_t rc = require_strided_rows(score, "compress_prefill: score", 2);
    if (rc == D41F_OK && score->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED, "compress_prefill: score must be f32");
    }
    if (rc == D41F_OK) {
        rc = require_strided_rows(latent, "compress_prefill: latent", 2);
    }
    if (rc == D41F_OK && (latent->dtype != kDtypeF32 || latent->shape[0] != score->shape[0] ||
                          latent->shape[1] != score->shape[1])) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: latent must be f32 with score's geometry");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t rows = score->shape[0];
    const int64_t dim = score->shape[1];
    if (dim <= 0) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: DIM must be positive");
    }
    if (score->stride[0] < dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: score row stride %lld is smaller than DIM %lld",
                     static_cast<long long>(score->stride[0]), static_cast<long long>(dim));
    }
    if (latent->stride[0] < dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: latent row stride %lld is smaller than DIM %lld",
                     static_cast<long long>(latent->stride[0]), static_cast<long long>(dim));
    }

    if (cu_seqlens_q == nullptr || cu_seqlens_k == nullptr || cu_compressed_seqlens_q == nullptr) {
        return failf(D41F_ERR_INVALID, "compress_prefill: the cu_seqlens arrays are required");
    }
    rc = require_flat(cu_seqlens_q, "compress_prefill: cu_seqlens_q", kDtypeI32);
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlens_k, "compress_prefill: cu_seqlens_k", kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_compressed_seqlens_q, "compress_prefill: cu_compressed_seqlens_q",
                          kDtypeI32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (cu_seqlens_q->shape[0] < 2) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: cu_seqlens_q needs num_seqs+1 entries");
    }
    const int64_t num_seqs = cu_seqlens_q->shape[0] - 1;
    if (cu_seqlens_k->shape[0] != num_seqs + 1 ||
        cu_compressed_seqlens_q->shape[0] != num_seqs + 1) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: the cu_seqlens arrays must agree in length");
    }

    const int64_t total_q = has_index != 0 ? (mirror_cp_reverse_index != nullptr
                                                  ? mirror_cp_reverse_index->shape[0]
                                                  : -1)
                                           : rows;
    if (has_index != 0) {
        if (mirror_cp_reverse_index == nullptr) {
            return failf(D41F_ERR_INVALID, "compress_prefill: has_index needs the mirror index");
        }
        rc = require_flat(mirror_cp_reverse_index, "compress_prefill: mirror_cp_reverse_index",
                          kDtypeI32);
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (mirror_cp_reverse_index != nullptr) {
        return failf(D41F_ERR_INVALID, "compress_prefill: mirror index is not used when has_index=0");
    }

    rc = require_flat(state_block_idx, "compress_prefill: state_block_idx", kDtypeI32);
    if (rc == D41F_OK && state_block_idx->shape[0] != num_seqs) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: state_block_idx has %lld entries, num_seqs "
                                     "is %lld",
                     static_cast<long long>(state_block_idx->shape[0]),
                     static_cast<long long>(num_seqs));
    }
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_flat(compressed_batch_mapping, "compress_prefill: compressed_batch_mapping",
                      kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_c = compressed_batch_mapping->shape[0];

    rc = require_tensor(kv_compressed, "compress_prefill: kv_compressed", kDtypeBF16, 2);
    if (rc == D41F_OK) {
        rc = require_dense(kv_compressed, "compress_prefill: kv_compressed");
    }
    if (rc == D41F_OK && (kv_compressed->shape[0] != total_c || kv_compressed->shape[1] != dim)) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: kv_compressed must be [%lld,%lld]",
                     static_cast<long long>(total_c), static_cast<long long>(dim));
    }
    if (rc != D41F_OK) {
        return rc;
    }

    // state_cache: [num_state_slots, state_cache_size, 2, DIM]. Upstream freezes
    // the inner strides (2*DIM, DIM, 1) and only the slot stride is a pad, so a
    // padded page is rejected instead of being silently re-indexed.
    if (state_cache == nullptr) {
        return failf(D41F_ERR_INVALID, "compress_prefill: state_cache is null");
    }
    rc = require_tensor(state_cache, "compress_prefill: state_cache", kDtypeF32, 4);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_slots = state_cache->shape[0];
    const int64_t cache_size = state_cache->shape[1];
    if (cache_size <= 0 || num_slots <= 0) {
        return failf(D41F_ERR_SHAPE, "compress_prefill: state_cache needs positive slot and page "
                                     "counts");
    }
    if (state_cache->shape[2] != 2 || state_cache->shape[3] != dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: state_cache must be [slots,size,2,%lld], got [%lld,%lld,%lld]",
                     static_cast<long long>(dim), static_cast<long long>(state_cache->shape[1]),
                     static_cast<long long>(state_cache->shape[2]),
                     static_cast<long long>(state_cache->shape[3]));
    }
    if (state_cache->stride[2] != dim || state_cache->stride[3] != 1 ||
        state_cache->stride[1] != 2 * dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: state_cache must be strided (*,%lld,%lld,1), got "
                     "(%lld,%lld,%lld)",
                     static_cast<long long>(2 * dim), static_cast<long long>(dim),
                     static_cast<long long>(state_cache->stride[1]),
                     static_cast<long long>(state_cache->stride[2]),
                     static_cast<long long>(state_cache->stride[3]));
    }
    if (state_cache->stride[0] < cache_size * 2 * dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: state_cache slot stride %lld is smaller than "
                     "size * 2 * DIM (%lld)",
                     static_cast<long long>(state_cache->stride[0]),
                     static_cast<long long>(cache_size * 2 * dim));
    }

    // Every value the two kernels index is verified before the first write.
    const int32_t *q_cu = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *k_cu = static_cast<const int32_t *>(cu_seqlens_k->data);
    const int32_t *c_cu = static_cast<const int32_t *>(cu_compressed_seqlens_q->data);
    const int32_t *mapping = static_cast<const int32_t *>(compressed_batch_mapping->data);
    const int32_t *slots = static_cast<const int32_t *>(state_block_idx->data);
    for (int64_t bx = 0; bx < total_c; ++bx) {
        const int32_t seq = mapping[bx];
        if (seq < 0 || static_cast<int64_t>(seq) >= num_seqs) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: compressed_batch_mapping[%lld]=%d is outside [0,%lld)",
                         static_cast<long long>(bx), static_cast<int>(seq),
                         static_cast<long long>(num_seqs));
        }
    }
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
        const int32_t slot = slots[seq];
        if (slot < 0 || static_cast<int64_t>(slot) >= num_slots) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: state_block_idx[%lld]=%d is outside [0,%lld)",
                         static_cast<long long>(seq), static_cast<int>(slot),
                         static_cast<long long>(num_slots));
        }
        const int64_t qs = q_cu[seq];
        const int64_t qe = q_cu[seq + 1];
        const int64_t ks = k_cu[seq];
        const int64_t ke = k_cu[seq + 1];
        if (qs < 0 || qe < qs || qe > total_q) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: cu_seqlens_q[%lld..%lld] = [%lld,%lld] is not a "
                         "non-decreasing range inside [0,%lld)",
                         static_cast<long long>(seq), static_cast<long long>(seq + 1),
                         static_cast<long long>(qs), static_cast<long long>(qe),
                         static_cast<long long>(total_q));
        }
        if (ks < 0 || ke < ks) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: cu_seqlens_k[%lld..%lld] = [%lld,%lld] is not "
                         "non-decreasing",
                         static_cast<long long>(seq), static_cast<long long>(seq + 1),
                         static_cast<long long>(ks), static_cast<long long>(ke));
        }
        if (qe - qs > ke - ks) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: sequence %lld has qlen %lld > klen %lld, so the "
                         "compression window start would go negative",
                         static_cast<long long>(seq), static_cast<long long>(qe - qs),
                         static_cast<long long>(ke - ks));
        }
        const int64_t cs = c_cu[seq];
        const int64_t ce = c_cu[seq + 1];
        if (cs < 0 || ce < cs || ce > total_c) {
            return failf(D41F_ERR_INVALID,
                         "compress_prefill: cu_compressed_seqlens_q[%lld..%lld] = [%lld,%lld] is "
                         "not a non-decreasing range inside [0,%lld)",
                         static_cast<long long>(seq), static_cast<long long>(seq + 1),
                         static_cast<long long>(cs), static_cast<long long>(ce),
                         static_cast<long long>(total_c));
        }
    }
    if (mirror_cp_reverse_index != nullptr) {
        const int32_t *mirror = static_cast<const int32_t *>(mirror_cp_reverse_index->data);
        for (int64_t row = 0; row < total_q; ++row) {
            if (mirror[row] < 0 || static_cast<int64_t>(mirror[row]) >= rows) {
                return failf(D41F_ERR_INVALID,
                             "compress_prefill: mirror_cp_reverse_index[%lld]=%d is outside "
                             "[0,%lld)",
                             static_cast<long long>(row), static_cast<int>(mirror[row]),
                             static_cast<long long>(rows));
            }
        }
    }

    // CUDA backing: compress_and_update_state_prefill_tl(DIM, COMPRESS_RATIO,
    // HAS_INDEX) takes over here with two launches:
    //   T.Kernel(total_c, NUM_DIM_BLOCKS, threads=compute_threads)  (compress)
    //   T.Kernel(num_seqs, store_blocks, threads=store_threads)     (tail store)
    // store_blocks = min(32, min(state_cache_size, total_q)), and the tail loop
    // strides by 32; the bodies below are those kernels.
    const int64_t slot_stride = state_cache->stride[0];
    const int64_t page_stride = state_cache->stride[1];
    float *cache = static_cast<float *>(state_cache->data);
    uint16_t *compressed = static_cast<uint16_t *>(kv_compressed->data);
    const int32_t *mirror =
        mirror_cp_reverse_index != nullptr
            ? static_cast<const int32_t *>(mirror_cp_reverse_index->data)
            : nullptr;

    for (int64_t bx = 0; bx < total_c; ++bx) {
        const int64_t seq = mapping[bx];
        const int64_t qs = q_cu[seq];
        const int64_t qe = q_cu[seq + 1];
        const int64_t ks = k_cu[seq];
        const int64_t ke = k_cu[seq + 1];
        const int64_t klen = ke - ks;
        const int64_t qlen = qe - qs;
        const int64_t qstart = klen - qlen;
        const int64_t slot = slots[seq];
        const int64_t total_new_blocks = klen / compress_ratio - qstart / compress_ratio;
        const int64_t block_id = bx - c_cu[seq];
        uint16_t *row_out = compressed + bx * dim;
        if (block_id < 0 || block_id >= total_new_blocks) {
            for (int64_t j = 0; j < dim; ++j) {
                row_out[j] = 0;
            }
            continue;
        }
        const int64_t block_start = (qstart / compress_ratio + block_id) * compress_ratio;
        float *slot_base = cache + slot * slot_stride;
        for (int64_t j = 0; j < dim; ++j) {
            float scores[2] = {0.0f, 0.0f};
            float latents[2] = {0.0f, 0.0f};
            for (int32_t i = 0; i < compress_ratio; ++i) {
                const int64_t pos = block_start + i;
                if (pos < qstart) {
                    const int64_t cache_idx = pos % cache_size;
                    const int64_t base = cache_idx * page_stride + j;
                    scores[i] = slot_base[base];
                    latents[i] = slot_base[base + dim];
                } else {
                    int64_t index = pos - qstart + qs;
                    if (mirror != nullptr) {
                        index = mirror[index];
                    }
                    scores[i] = static_cast<const float *>(score->data)[index * score->stride[0] + j];
                    latents[i] =
                        static_cast<const float *>(latent->data)[index * latent->stride[0] + j];
                }
            }
            float maximum = scores[0];
            for (int32_t i = 1; i < compress_ratio; ++i) {
                if (scores[i] > maximum) {
                    maximum = scores[i];
                }
            }
            float total = 0.0f;
            for (int32_t i = 0; i < compress_ratio; ++i) {
                scores[i] = std::exp(scores[i] - maximum);
                total += scores[i];
            }
            float result = 0.0f;
            for (int32_t i = 0; i < compress_ratio; ++i) {
                result += latents[i] * (scores[i] / total);
            }
            row_out[j] = f32_to_bf16(result);
        }
    }

    const int64_t store_blocks = std::min<int64_t>(
        kCompressBlocksPerSeq, std::min<int64_t>(cache_size, total_q));
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
        const int64_t qs = q_cu[seq];
        const int64_t qe = q_cu[seq + 1];
        const int64_t ks = k_cu[seq];
        const int64_t ke = k_cu[seq + 1];
        const int64_t klen = ke - ks;
        const int64_t qlen = qe - qs;
        const int64_t slot = slots[seq];
        const int64_t last_slot = (klen - 1) % cache_size;
        const int64_t num_store_tokens = std::min<int64_t>(cache_size, qlen);
        (void)qs;
        for (int64_t by = 0; by < store_blocks; ++by) {
            for (int64_t lastq = by; lastq < num_store_tokens; lastq += kCompressBlocksPerSeq) {
                int64_t index = qe - lastq - 1;
                if (mirror != nullptr) {
                    index = mirror[index];
                }
                int64_t cache_idx = last_slot - lastq;
                if (cache_idx < 0) {
                    cache_idx += cache_size;
                }
                float *dst = cache + slot * slot_stride + cache_idx * page_stride;
                const float *score_src =
                    static_cast<const float *>(score->data) + index * score->stride[0];
                const float *latent_src =
                    static_cast<const float *>(latent->data) + index * latent->stride[0];
                for (int64_t j = 0; j < dim; ++j) {
                    dst[j] = score_src[j];
                    dst[dim + j] = latent_src[j];
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_compress_and_update_state_decode_ref(const d41f_tensor *score, const d41f_tensor *latent,
                                              d41f_tensor *state_cache,
                                              const d41f_tensor *state_block_idx,
                                              const d41f_tensor *context_lens,
                                              d41f_tensor *kv_compressed, int32_t compress_ratio,
                                              void *stream) {
    (void)stream;  // see d41f_norm

    if (compress_ratio != 1 && compress_ratio != 2) {
        return failf(D41F_ERR_INVALID,
                     "compress_decode: compress_ratio %d is not 1 or 2 (upstream asserts)",
                     static_cast<int>(compress_ratio));
    }
    int32_t rc = require_strided_rows(score, "compress_decode: score", 2);
    if (rc == D41F_OK && score->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED, "compress_decode: score must be f32");
    }
    if (rc == D41F_OK) {
        rc = require_strided_rows(latent, "compress_decode: latent", 2);
    }
    if (rc == D41F_OK && (latent->dtype != kDtypeF32 || latent->shape[0] != score->shape[0] ||
                          latent->shape[1] != score->shape[1])) {
        return failf(D41F_ERR_SHAPE, "compress_decode: latent must be f32 with score's geometry");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = score->shape[0];
    const int64_t dim = score->shape[1];
    if (dim <= 0) {
        return failf(D41F_ERR_SHAPE, "compress_decode: DIM must be positive");
    }
    if (score->stride[0] < dim || latent->stride[0] < dim) {
        return failf(D41F_ERR_SHAPE, "compress_decode: row stride is smaller than DIM %lld",
                     static_cast<long long>(dim));
    }

    rc = require_flat(state_block_idx, "compress_decode: state_block_idx", kDtypeI32);
    if (rc == D41F_OK) {
        rc = require_flat(context_lens, "compress_decode: context_lens", kDtypeI32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (state_block_idx->shape[0] != total_q || context_lens->shape[0] != total_q) {
        return failf(D41F_ERR_SHAPE, "compress_decode: state_block_idx and context_lens need %lld "
                                     "entries",
                     static_cast<long long>(total_q));
    }
    rc = require_tensor(kv_compressed, "compress_decode: kv_compressed", kDtypeBF16, 2);
    if (rc == D41F_OK) {
        rc = require_dense(kv_compressed, "compress_decode: kv_compressed");
    }
    if (rc == D41F_OK && (kv_compressed->shape[0] != total_q || kv_compressed->shape[1] != dim)) {
        return failf(D41F_ERR_SHAPE, "compress_decode: kv_compressed must be [%lld,%lld]",
                     static_cast<long long>(total_q), static_cast<long long>(dim));
    }
    if (rc != D41F_OK) {
        return rc;
    }

    if (state_cache == nullptr) {
        return failf(D41F_ERR_INVALID, "compress_decode: state_cache is null");
    }
    rc = require_tensor(state_cache, "compress_decode: state_cache", kDtypeF32, 4);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_slots = state_cache->shape[0];
    const int64_t cache_size = state_cache->shape[1];
    if (num_slots <= 0 || cache_size <= 0) {
        return failf(D41F_ERR_SHAPE, "compress_decode: state_cache needs positive slot and page "
                                     "counts");
    }
    if (state_cache->shape[2] != 2 || state_cache->shape[3] != dim) {
        return failf(D41F_ERR_SHAPE, "compress_decode: state_cache must be [slots,size,2,%lld]",
                     static_cast<long long>(dim));
    }
    if (state_cache->stride[2] != dim || state_cache->stride[3] != 1 ||
        state_cache->stride[1] != 2 * dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_decode: state_cache must be strided (*,%lld,%lld,1)",
                     static_cast<long long>(2 * dim), static_cast<long long>(dim));
    }
    if (state_cache->stride[0] < cache_size * 2 * dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_decode: state_cache slot stride %lld is smaller than "
                     "size * 2 * DIM (%lld)",
                     static_cast<long long>(state_cache->stride[0]),
                     static_cast<long long>(cache_size * 2 * dim));
    }

    const int32_t *slots = static_cast<const int32_t *>(state_block_idx->data);
    const int32_t *lens = static_cast<const int32_t *>(context_lens->data);
    for (int64_t row = 0; row < total_q; ++row) {
        if (slots[row] < 0 || static_cast<int64_t>(slots[row]) >= num_slots) {
            return failf(D41F_ERR_INVALID,
                         "compress_decode: state_block_idx[%lld]=%d is outside [0,%lld)",
                         static_cast<long long>(row), static_cast<int>(slots[row]),
                         static_cast<long long>(num_slots));
        }
        if (lens[row] < 1) {
            return failf(D41F_ERR_INVALID,
                         "compress_decode: context_lens[%lld]=%d must be at least 1 (the kernel "
                         "casts klen-1 to uint32)",
                         static_cast<long long>(row), static_cast<int>(lens[row]));
        }
    }

    // CUDA backing: compress_and_update_state_decode_tl(DIM, COMPRESS_RATIO) takes
    // over here with two launches:
    //   T.Kernel(total_q, threads=store_threads)                (state cache store)
    //   T.Kernel(total_q, NUM_DIM_BLOCKS, threads=compute_threads) (compress)
    // The bodies below are those kernels, in the same order, so the compress
    // phase reads the token the store phase just wrote.
    const int64_t slot_stride = state_cache->stride[0];
    const int64_t page_stride = state_cache->stride[1];
    float *cache = static_cast<float *>(state_cache->data);
    uint16_t *compressed = static_cast<uint16_t *>(kv_compressed->data);

    for (int64_t row = 0; row < total_q; ++row) {
        const int64_t slot = slots[row];
        const int64_t klen = lens[row];
        const int64_t cache_pos = (klen - 1) % cache_size;
        float *dst = cache + slot * slot_stride + cache_pos * page_stride;
        const float *score_src = static_cast<const float *>(score->data) + row * score->stride[0];
        const float *latent_src = static_cast<const float *>(latent->data) + row * latent->stride[0];
        for (int64_t j = 0; j < dim; ++j) {
            dst[j] = score_src[j];
            dst[dim + j] = latent_src[j];
        }
        if (klen % compress_ratio != 0) {
            for (int64_t j = 0; j < dim; ++j) {
                compressed[row * dim + j] = 0;
            }
        }
    }

    for (int64_t row = 0; row < total_q; ++row) {
        const int64_t klen = lens[row];
        const int64_t abs_pos = klen - 1;
        const int64_t block_abs_idx = abs_pos / compress_ratio;
        const int64_t block_start = block_abs_idx * compress_ratio;
        if (abs_pos % compress_ratio != compress_ratio - 1) {
            continue;
        }
        const int64_t slot = slots[row];
        const int64_t slot_start = block_start % cache_size;
        float *slot_base = cache + slot * slot_stride;
        for (int64_t j = 0; j < dim; ++j) {
            float scores[2] = {0.0f, 0.0f};
            float latents[2] = {0.0f, 0.0f};
            for (int32_t i = 0; i < compress_ratio; ++i) {
                int64_t cache_idx = slot_start + i;
                if (cache_idx >= cache_size) {
                    cache_idx -= cache_size;
                }
                scores[i] = slot_base[cache_idx * page_stride + j];
                latents[i] = slot_base[cache_idx * page_stride + dim + j];
            }
            float maximum = scores[0];
            for (int32_t i = 1; i < compress_ratio; ++i) {
                if (scores[i] > maximum) {
                    maximum = scores[i];
                }
            }
            float total = 0.0f;
            for (int32_t i = 0; i < compress_ratio; ++i) {
                scores[i] = std::exp(scores[i] - maximum);
                total += scores[i];
            }
            float result = 0.0f;
            for (int32_t i = 0; i < compress_ratio; ++i) {
                result += latents[i] * (scores[i] / total);
            }
            compressed[row * dim + j] = f32_to_bf16(result);
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_compress_num_threads(int64_t elements, int64_t elements_per_thread, int64_t max_threads,
                                  int32_t *threads) {
    if (threads == nullptr) {
        return failf(D41F_ERR_INVALID, "compress_num_threads: threads is null");
    }
    if (elements < 0) {
        return failf(D41F_ERR_INVALID, "compress_num_threads: elements %lld is negative",
                     static_cast<long long>(elements));
    }
    if (elements_per_thread <= 0) {
        return failf(D41F_ERR_INVALID, "compress_num_threads: elements_per_thread %lld is not "
                                       "positive",
                     static_cast<long long>(elements_per_thread));
    }
    if (max_threads <= 0) {
        return failf(D41F_ERR_INVALID, "compress_num_threads: max_threads %lld is not positive",
                     static_cast<long long>(max_threads));
    }
    *threads = static_cast<int32_t>(compress_num_threads(elements, elements_per_thread, max_threads));
    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_compress_compute_dim_block(int32_t compress_ratio, int32_t dim,
                                        int32_t elements_per_thread, int32_t max_threads,
                                        d41f_compress_dim_block *out) {
    if (out == nullptr) {
        return failf(D41F_ERR_INVALID, "compress_dim_block: out is null");
    }
    if (compress_ratio != 1 && compress_ratio != 2 && compress_ratio != 4 && compress_ratio != 8 &&
        compress_ratio != 16 && compress_ratio != 32 && compress_ratio != 64 &&
        compress_ratio != 128) {
        // 4096 // compress_ratio must be exact, which holds for every power of two
        // up to 4096; the kernels only ever see COMPRESS_RATIO in (1, 2).
        return failf(D41F_ERR_INVALID,
                     "compress_dim_block: compress_ratio %d is not a power of two <= 4096",
                     static_cast<int>(compress_ratio));
    }
    if (dim <= 0) {
        return failf(D41F_ERR_INVALID, "compress_dim_block: dim %d is not positive",
                     static_cast<int>(dim));
    }
    if (elements_per_thread <= 0) {
        return failf(D41F_ERR_INVALID, "compress_dim_block: elements_per_thread must be positive");
    }
    if (max_threads <= 0) {
        return failf(D41F_ERR_INVALID, "compress_dim_block: max_threads must be positive");
    }
    const int64_t dim_block = gcd64(dim, 4096 / compress_ratio);
    out->dim_block = static_cast<int32_t>(dim_block);
    out->num_dim_blocks = static_cast<int32_t>(dim / dim_block);
    out->threads = static_cast<int32_t>(
        compress_num_threads(dim_block * compress_ratio, elements_per_thread, max_threads));
    out->reserved = 0;
    d41f_internal_set_error("");
    return D41F_OK;
}


/* Weak oracle fallbacks for the four dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w4b_quant_dflash_cuda.cu) defines these
 * entries strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled CUDA kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested variant. Without the CUDA TU these
 * weak definitions are the only ones, so the entry is exactly the host reference
 * that the mock build and the oracle unit tests use. The switch is link-time;
 * there is no runtime fallback from a compiled kernel to the oracle.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_norm(const d41f_tensor *x, d41f_tensor *y, const d41f_tensor *w,
                                  const d41f_tensor *residual, d41f_tensor *residual_out,
                                  d41f_tensor *sf, d41f_tensor *shared_sf, d41f_tensor *y_origin,
                                  const d41f_norm_args *args, void *stream) {
    return d41f_norm_ref(x, y, w, residual, residual_out, sf, shared_sf, y_origin, args, stream);
}

D41F_WEAK_ORACLE int32_t d41f_detect_outlier_and_abort(const d41f_tensor *data, int64_t id,
                                                       float max_abs, d41f_outlier_report *report,
                                                       void *stream) {
    return d41f_detect_outlier_and_abort_ref(data, id, max_abs, report, stream);
}

D41F_WEAK_ORACLE int32_t d41f_compress_and_update_state_prefill(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream) {
    return d41f_compress_and_update_state_prefill_ref(
        score, latent, state_cache, state_block_idx, compressed_batch_mapping, cu_seqlens_q,
        cu_seqlens_k, cu_compressed_seqlens_q, mirror_cp_reverse_index, kv_compressed,
        compress_ratio, has_index, stream);
}

D41F_WEAK_ORACLE int32_t d41f_compress_and_update_state_prefill_native(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream) {
    (void)score; (void)latent; (void)state_cache; (void)state_block_idx;
    (void)compressed_batch_mapping; (void)cu_seqlens_q; (void)cu_seqlens_k;
    (void)cu_compressed_seqlens_q; (void)mirror_cp_reverse_index;
    (void)kv_compressed; (void)compress_ratio; (void)has_index; (void)stream;
    return failf(D41F_ERR_UNSUPPORTED, "native prefill fast math requires the compiled CUDA entry");
}

D41F_WEAK_ORACLE int32_t d41f_compress_and_update_state_decode(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *context_lens,
    d41f_tensor *kv_compressed, int32_t compress_ratio, void *stream) {
    return d41f_compress_and_update_state_decode_ref(score, latent, state_cache, state_block_idx,
                                                     context_lens, kv_compressed, compress_ratio,
                                                     stream);
}

}  // extern "C"
