// w4b_kvcache_ops.cpp - host reference for the "kvcache" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   load_paged_kv_cache.py  load_paged_kv_cache_tl(layout, block_size, fp4_*)
//                           -> d41f_load_paged_kv_cache
//   store_kv_cache.py       store_kv_cache_tl(layout, block_size, fp4_*)
//                           -> d41f_store_kv_cache
//   state_cache.py          select_state_slice_tl(...)  -> d41f_select_state_slice
//   state_cache.py          load_state_to_cache_tl(...) -> d41f_load_state_to_cache
//
// Contract: csrc/d41f_abi_w4b_kvcache.h. These bodies are the host oracle: they
// reproduce the per-element expressions, the guards and the scale arithmetic of
// the TileLang kernels, so a parity harness can compare them on any machine.
// Each entry names the kernel that replaces its loops once the CUDA backing
// lands; the entry name and signature do not change at that point.
//
// Every entry validates all descriptors, all factory scalars and every index it
// is about to use before the first write, so a rejected call leaves every output
// byte untouched.
//
// Each body is exported as d41f_<op>_ref (the oracle, always compiled) and the
// dispatching name d41f_<op> is a WEAK alias of it (see the bottom of the file).
// csrc/cuda/w4b_gather_kvcache_cuda.cu gives d41f_<op> a strong definition under
// DS41F_WITH_CUDA_OPS=1, so the linker drops the weak alias and a call either
// reaches a compiled kernel or returns D41F_ERR_UNSUPPORTED naming the argument
// tuple. The switch is link-time; there is no runtime fallback.

#include "d41f_abi.h"
#include "d41f_abi_w4b_kvcache.h"
#include "d41f_internal.h"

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

// layouts/e8m0.py and tilelang_ops/common.py constants, verbatim.
constexpr float kFP8E4M3Max = 448.0f;
constexpr float kFP8AmaxMargin = 1e-4f;

// Smallest e4m3 normal (2^-6) and the subnormal quantum (2^-9). The upstream
// cast rounds to nearest even and saturates at 448 (__NV_SATFINITE), which is
// what f32_to_fp8_e4m3 below reproduces.
constexpr float kFP8MinNormal = 0.015625f;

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

// --- float conversions -----------------------------------------------------
//
// bf16 is the high half of an f32. Upstream converts with the CUDA intrinsics
// (`__float2bfloat16`, i.e. round to nearest even), so the oracle does the same
// instead of truncating.
float bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// e4m3 (finite, bias 7, 3 mantissa bits): value = 2^(e-7) * (1 + man/8).
float fp8_e4m3_to_f32(uint8_t byte) {
    const uint32_t exponent = (byte >> 3) & 0xFu;
    const uint32_t mantissa = byte & 0x7u;
    float value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<float>(mantissa), -9);
    } else {
        value = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f,
                           static_cast<int>(exponent) - 7);
    }
    return (byte & 0x80u) != 0 ? -value : value;
}

// Ties-to-even rounding of a small non-negative quotient (the quotient is exact:
// dividing by a power of two never rounds in this range).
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

uint8_t f32_to_fp8_e4m3(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = (bits >> 31) != 0 ? 0x80u : 0x00u;
    const float magnitude = std::fabs(value);
    if (magnitude != magnitude) {
        return static_cast<uint8_t>(sign | 0x7Fu);  // NaN stays NaN (0x7F/0xFF)
    }
    if (magnitude == 0.0f) {
        return sign;
    }
    // Round on the destination grid: 2^(e-3) for a normal binade, 2^-9 in the
    // subnormal range (which is exactly the e = -6 binade quantum).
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
        return static_cast<uint8_t>(sign | 0x7Eu);  // saturate to 448
    }
    if (e8 == 8 && q > 14) {
        return static_cast<uint8_t>(sign | 0x7Eu);  // 480 would be NaN: saturate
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
// The subtraction rounds a non-power-of-two scale up to the next power of two,
// so the returned exponent is -ceil(log2(scale)).
int32_t ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent =
        (((bits - 1u) >> 23) + 1u) - 127u;  // uint32 wrap, then two's complement
    return -static_cast<int32_t>(exponent);
}

// reinterpret(float32, (exp + 127) << 23) == 2^exp.
float exp_to_f32(int32_t exponent) {
    const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// uint8 bit pattern of 2^exponent, i.e. the ue8m0 dequant scale.
uint8_t exp_to_ue8m0_byte(int32_t exponent) {
    return static_cast<uint8_t>(-exponent + 127);
}

// Element width of the dtypes the index copy moves through, or -1 for the ones
// this group refuses (fp4 packs two elements per byte, so its "element" has no
// meaningful stride unit here).
int element_size(int32_t dtype) {
    switch (dtype) {
        case kDtypeU8:
        case kDtypeFP8E4M3:
        case kDtypeFP8E5M2:
            return 1;
        case kDtypeBF16:
            return 2;
        case kDtypeF32:
        case kDtypeI32:
            return 4;
        default:
            return -1;
    }
}

// Floored modulo: the upstream kernels rely on a single `+ block_size` term to
// keep the dividend non-negative, which only works while the numerator is above
// -block_size. Flooring is the ring-buffer identity the code is after, it agrees
// with the device on the documented precondition, and it never produces a
// negative index.
int64_t floor_mod(int64_t value, int64_t modulus) {
    const int64_t remainder = value % modulus;
    return remainder < 0 ? remainder + modulus : remainder;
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

int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, dtype, 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: row-major layout required, got stride (%lld,%lld) for shape[1] %lld",
                     role, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[1]));
    }
    return D41F_OK;
}

// The paged cache: [num_blocks, block_size, value_dim] with an explicit page
// stride (stride[1]) and block stride (stride[0]). A page or block may carry a
// pad, blocks never overlap, and the innermost axis is dense because the kernels
// vectorize along it.
int32_t require_paged(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, dtype, 3);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[2] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride must be 1, got %lld", role,
                     static_cast<long long>(tensor->stride[2]));
    }
    if (tensor->stride[1] < tensor->shape[2]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: page stride %lld is smaller than the page width %lld", role,
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    if (tensor->stride[0] < tensor->shape[1] * tensor->stride[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: block stride %lld is smaller than block_size * page stride %lld", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->shape[1] * tensor->stride[1]));
    }
    return D41F_OK;
}

int32_t require_paged_dtype(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->dtype == kDtypeFP4) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: fp4 (e2m1) caches pack two elements per byte and are out of scope for "
                     "this group",
                     role);
    }
    return require_paged(tensor, role, dtype);
}

int32_t require_positive(int32_t value, const char *name) {
    if (value <= 0) {
        return failf(D41F_ERR_INVALID, "%s must be positive, got %d", name,
                     static_cast<int>(value));
    }
    return D41F_OK;
}

int32_t require_mode(int32_t mode, int32_t low, int32_t high, const char *name) {
    if (mode < low || mode > high) {
        return failf(D41F_ERR_INVALID, "%s %d is not one of %d..%d", name,
                     static_cast<int>(mode), static_cast<int>(low), static_cast<int>(high));
    }
    return D41F_OK;
}

// --- shared entry validation ----------------------------------------------

struct Shape3 {
    int64_t dim0;
    int64_t dim1;
    int64_t dim2;
};

int32_t require_shape3(const d41f_tensor *tensor, const char *role, Shape3 expected) {
    if (tensor->shape[0] != expected.dim0 || tensor->shape[1] != expected.dim1 ||
        tensor->shape[2] != expected.dim2) {
        return failf(D41F_ERR_SHAPE, "%s: expected [%lld,%lld,%lld], got [%lld,%lld,%lld]", role,
                     static_cast<long long>(expected.dim0),
                     static_cast<long long>(expected.dim1),
                     static_cast<long long>(expected.dim2),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    return D41F_OK;
}

// The state_cache entries copy raw bytes out of the "uint8" strided views, so
// every tensor in that pair is dtype 6 with a layer and a token pad.
int32_t require_state_tensor(const d41f_tensor *tensor, const char *role, Shape3 expected) {
    int32_t rc = require_tensor(tensor, role, kDtypeU8, 3);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_shape3(tensor, role, expected);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[2] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride must be 1, got %lld", role,
                     static_cast<long long>(tensor->stride[2]));
    }
    if (tensor->stride[1] < expected.dim2) {
        return failf(D41F_ERR_SHAPE,
                     "%s: token stride %lld is smaller than feature_dim %lld", role,
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(expected.dim2));
    }
    if (tensor->stride[0] < expected.dim1 * tensor->stride[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: layer stride %lld is smaller than block_size * token stride %lld", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(expected.dim1 * tensor->stride[1]));
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_load_paged_kv_cache_ref(const d41f_tensor *load_segments, d41f_tensor *kv,
                                 d41f_tensor *kv_sf, const d41f_tensor *kv_cache_value,
                                 const d41f_tensor *kv_cache_sf, int32_t block_size,
                                 int32_t mode, int32_t sf_format, int32_t group_size,
                                 void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    int32_t rc = require_mode(mode, D41F_KVCACHE_LOAD_BF16, D41F_KVCACHE_LOAD_DEQUANT,
                              "load_paged_kv_cache: mode");
    if (rc == D41F_OK) {
        rc = require_mode(sf_format, D41F_KVCACHE_SF_UE8M0, D41F_KVCACHE_SF_FP32,
                          "load_paged_kv_cache: sf_format");
    }
    if (rc == D41F_OK) {
        rc = require_positive(block_size, "load_paged_kv_cache: block_size");
    }
    if (rc == D41F_OK && group_size < 0) {
        return failf(D41F_ERR_INVALID, "load_paged_kv_cache: group_size %d must be non-negative",
                     static_cast<int>(group_size));
    }
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_tensor(load_segments, "load_paged_kv_cache: load_segments", kDtypeI32, 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (load_segments->shape[1] != 4) {
        return failf(D41F_ERR_SHAPE, "load_paged_kv_cache: load_segments must be [n,4], got [%lld,%lld]",
                     static_cast<long long>(load_segments->shape[0]),
                     static_cast<long long>(load_segments->shape[1]));
    }
    rc = require_dense(load_segments, "load_paged_kv_cache: load_segments");
    if (rc != D41F_OK) {
        return rc;
    }

    // The mode fixes which element types the cache side may hold; the index copy
    // keeps the cache's own element type (upstream reinterprets the ue8m0 scale
    // row as int32 words), the other two modes land in bf16.
    if (kv_cache_value == nullptr || kv_cache_value->dtype == kDtypeFP4) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "load_paged_kv_cache: fp4 (e2m1) caches pack two elements per byte and are out "
                     "of scope for this group");
    }
    int32_t value_dtype = kDtypeBF16;
    if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        if (kv_cache_value->dtype != kDtypeFP8E4M3) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "load_paged_kv_cache: mode DEQUANT needs an fp8_e4m3 value cache, got "
                         "dtype %d",
                         static_cast<int>(kv_cache_value->dtype));
        }
        value_dtype = kDtypeFP8E4M3;
    } else if (mode == D41F_KVCACHE_LOAD_INDEX) {
        value_dtype = kv_cache_value->dtype;
        if (element_size(value_dtype) < 0) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "load_paged_kv_cache: mode INDEX cannot copy %s caches", 
                         dtype_name(value_dtype));
        }
    }
    rc = require_paged_dtype(kv_cache_value, "load_paged_kv_cache: kv_cache_value", value_dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    // The index copy keeps the cache element type; the other two modes land in
    // bf16 (a plain copy, or the dequantized value).
    const int32_t out_dtype = mode == D41F_KVCACHE_LOAD_INDEX ? value_dtype : kDtypeBF16;
    rc = require_tensor(kv, "load_paged_kv_cache: kv", out_dtype, 2);
    if (rc == D41F_OK) {
        rc = require_dense(kv, "load_paged_kv_cache: kv");
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t total_k = kv->shape[0];
    const int64_t num_blocks = kv_cache_value->shape[0];
    const int64_t value_dim = kv_cache_value->shape[2];
    if (kv_cache_value->shape[1] != static_cast<int64_t>(block_size)) {
        return failf(D41F_ERR_SHAPE,
                     "load_paged_kv_cache: block_size %d does not match the page count %lld",
                     static_cast<int>(block_size),
                     static_cast<long long>(kv_cache_value->shape[1]));
    }
    if (kv->shape[1] != value_dim) {
        return failf(D41F_ERR_SHAPE,
                     "load_paged_kv_cache: kv has %lld columns, the cache page has %lld", 
                     static_cast<long long>(kv->shape[1]),
                     static_cast<long long>(value_dim));
    }

    // Scale descriptors: only the dequantizing mode interprets them, the index
    // mode copies them through, and the plain bf16 mode never touches them.
    int64_t sf_dim = 0;
    int64_t valid_groups = 0;
    if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        if (group_size <= 0) {
            return failf(D41F_ERR_INVALID,
                         "load_paged_kv_cache: mode DEQUANT needs a positive group_size, got %d",
                         static_cast<int>(group_size));
        }
        if (value_dim % group_size != 0) {
            return failf(D41F_ERR_SHAPE,
                         "load_paged_kv_cache: value_dim %lld is not a multiple of group_size %d",
                         static_cast<long long>(value_dim), static_cast<int>(group_size));
        }
        valid_groups = value_dim / group_size;
        const int32_t expected_sf_dtype = sf_format == D41F_KVCACHE_SF_UE8M0
                                              ? kDtypeU8
                                              : sf_format == D41F_KVCACHE_SF_E4M3 ? kDtypeFP8E4M3
                                                                                 : kDtypeF32;
        rc = require_paged_dtype(kv_cache_sf, "load_paged_kv_cache: kv_cache_sf", expected_sf_dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        sf_dim = kv_cache_sf->shape[2];
        if (sf_dim < valid_groups) {
            return failf(D41F_ERR_SHAPE,
                         "load_paged_kv_cache: kv_cache_sf holds %lld scales per page, "
                         "value_dim/group_size is %lld",
                         static_cast<long long>(sf_dim), static_cast<long long>(valid_groups));
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE,
                         "load_paged_kv_cache: kv_cache_sf must match the value cache block grid");
        }
        if (kv_sf != nullptr) {
            // Declared by the upstream prim_func and never written in this mode.
            rc = require_tensor(kv_sf, "load_paged_kv_cache: kv_sf", kDtypeBF16, 2);
            if (rc != D41F_OK) {
                return rc;
            }
        }
    } else if (mode == D41F_KVCACHE_LOAD_INDEX) {
        // The index copy never interprets the scale bytes; it moves one page row
        // of them. Upstream views the ue8m0 row as int32 words, so both the byte
        // and the word spelling are accepted as long as source and destination
        // agree.
        if (kv_cache_sf == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "load_paged_kv_cache: mode INDEX reads kv_cache_sf, it is null");
        }
        if (element_size(kv_cache_sf->dtype) < 0) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "load_paged_kv_cache: mode INDEX cannot copy %s scale rows",
                         dtype_name(kv_cache_sf->dtype));
        }
        rc = require_paged(kv_cache_sf, "load_paged_kv_cache: kv_cache_sf", kv_cache_sf->dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE,
                         "load_paged_kv_cache: kv_cache_sf must match the value cache block grid");
        }
        sf_dim = kv_cache_sf->shape[2];
        if (kv_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "load_paged_kv_cache: mode INDEX writes kv_sf, it is null");
        }
        if (kv_sf->dtype != kv_cache_sf->dtype) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "load_paged_kv_cache: kv_sf dtype %d does not match the cache scale dtype %d",
                         static_cast<int>(kv_sf->dtype), static_cast<int>(kv_cache_sf->dtype));
        }
        if (kv_sf->ndim == 2) {
            rc = require_tensor(kv_sf, "load_paged_kv_cache: kv_sf", kv_cache_sf->dtype, 2);
            if (rc == D41F_OK) {
                rc = require_dense(kv_sf, "load_paged_kv_cache: kv_sf");
            }
            if (rc != D41F_OK) {
                return rc;
            }
            if (kv_sf->shape[0] != total_k || kv_sf->shape[1] != sf_dim) {
                return failf(D41F_ERR_SHAPE,
                             "load_paged_kv_cache: kv_sf must be [%lld,%lld], got [%lld,%lld]",
                             static_cast<long long>(total_k), static_cast<long long>(sf_dim),
                             static_cast<long long>(kv_sf->shape[0]),
                             static_cast<long long>(kv_sf->shape[1]));
            }
        } else if (sf_dim == 1) {
            rc = require_flat(kv_sf, "load_paged_kv_cache: kv_sf", kv_cache_sf->dtype);
            if (rc != D41F_OK) {
                return rc;
            }
            if (kv_sf->shape[0] != total_k) {
                return failf(D41F_ERR_SHAPE,
                             "load_paged_kv_cache: kv_sf must have %lld elements, got %lld",
                             static_cast<long long>(total_k),
                             static_cast<long long>(kv_sf->shape[0]));
            }
        } else {
            return failf(D41F_ERR_SHAPE,
                         "load_paged_kv_cache: kv_sf must be 2-D [total_k,%lld] when the scale row "
                         "has more than one element, got ndim %d",
                         static_cast<long long>(sf_dim), static_cast<int>(kv_sf->ndim));
        }
    } else {
        if (kv_sf != nullptr) {
            rc = require_tensor(kv_sf, "load_paged_kv_cache: kv_sf", kDtypeBF16, 2);
            if (rc != D41F_OK) {
                return rc;
            }
        }
    }

    // Every segment is verified before the first write: a bad block id, a range
    // outside the page, or a destination that overruns kv rejects the whole call.
    const int64_t num_segments = load_segments->shape[0];
    const int32_t *segment_data = static_cast<const int32_t *>(load_segments->data);
    for (int64_t segment = 0; segment < num_segments; ++segment) {
        const int32_t *entry = segment_data + segment * load_segments->stride[0];
        const int32_t src_block_id = entry[0];
        const int32_t src_begin = entry[1];
        const int32_t src_end = entry[2];
        const int32_t dst_offset = entry[3];
        if (src_block_id < -1 || static_cast<int64_t>(src_block_id) >= num_blocks) {
            return failf(D41F_ERR_INVALID,
                         "load_paged_kv_cache: segment %lld has src_block_id %d outside [-1,%lld)",
                         static_cast<long long>(segment), static_cast<int>(src_block_id),
                         static_cast<long long>(num_blocks));
        }
        if (src_begin < 0 || src_end < src_begin || src_end > block_size) {
            return failf(D41F_ERR_INVALID,
                         "load_paged_kv_cache: segment %lld range [%d,%d) is not inside [0,%d)",
                         static_cast<long long>(segment), static_cast<int>(src_begin),
                         static_cast<int>(src_end), static_cast<int>(block_size));
        }
        if (dst_offset < 0 ||
            static_cast<int64_t>(dst_offset) + (src_end - src_begin) > total_k) {
            return failf(D41F_ERR_INVALID,
                         "load_paged_kv_cache: segment %lld writes [%d,%d) outside kv's %lld rows",
                         static_cast<long long>(segment), static_cast<int>(dst_offset),
                         static_cast<int>(dst_offset) + (src_end - src_begin),
                         static_cast<long long>(total_k));
        }
    }

    // CUDA backing: load_paged_kv_cache_tl(layout, block_size) takes over here
    // with T.Kernel(num_segments, num_token_tiles, threads=threads) where
    // token_tile = block_size for the index mode, min(block_size, 8) for bf16 and
    // min(block_size, 32) for the dequantizing mode; the per-token body below is
    // what that kernel executes.
    // Every stride is in elements; the cache pointers below are byte pointers, so
    // each stride is scaled once by the element width of the tensor it belongs to.
    const int64_t out_element = element_size(kv->dtype);
    const int64_t out_row = kv->stride[0] * out_element;
    const int64_t value_element = element_size(kv_cache_value->dtype);
    const int64_t page_stride = kv_cache_value->stride[1] * value_element;
    const int64_t block_stride = kv_cache_value->stride[0] * value_element;
    const int64_t sf_element = kv_cache_sf != nullptr ? element_size(kv_cache_sf->dtype) : 1;
    const int64_t sf_page_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[1] * sf_element : 0;
    const int64_t sf_block_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[0] * sf_element : 0;
    // Distance between the destination scale rows, in bytes. Both descriptor
    // forms the header allows step by `stride[0]` elements: the 2-D form is
    // `[total_k, sf_dim]` with `stride[0] == sf_dim`, and the 1-D form (only
    // legal when `sf_dim == 1`) is `[total_k]` with `stride[0] == 1`. Reading
    // this as 0 for the 1-D form put every token's scale word at index 0, which
    // the CUDA parity test for the INDEX variant reported as a kv_sf mismatch
    // (the kernel writes element `dst`, so the reference was the wrong side).
    const int64_t sf_row = kv_sf != nullptr ? kv_sf->stride[0] * element_size(kv_sf->dtype) : 0;

    for (int64_t segment = 0; segment < num_segments; ++segment) {
        const int32_t *entry = segment_data + segment * load_segments->stride[0];
        const int32_t src_block_id = entry[0];
        const int32_t src_begin = entry[1];
        const int32_t src_end = entry[2];
        const int32_t dst_offset = entry[3];
        const int64_t token_count = static_cast<int64_t>(src_end) - src_begin;
        if (token_count <= 0) {
            continue;
        }
        const int64_t hole = src_block_id == -1 ? 1 : 0;
        const int64_t block_base = hole ? 0 : static_cast<int64_t>(src_block_id) * block_stride;
        for (int64_t offset = 0; offset < token_count; ++offset) {
            const int64_t page = static_cast<int64_t>(src_begin) + offset;
            const int64_t dst = static_cast<int64_t>(dst_offset) + offset;
            uint8_t *dst_row = static_cast<uint8_t *>(kv->data) + dst * out_row;
            if (mode == D41F_KVCACHE_LOAD_INDEX) {
                // Plain copy of the value page row and of the scale page row; the
                // ue8m0 index view is an int32 reinterpretation of the same bytes.
                const int64_t value_bytes = value_dim * out_element;
                if (hole) {
                    std::memset(dst_row, 0, static_cast<size_t>(value_bytes));
                } else {
                    const uint8_t *src = static_cast<const uint8_t *>(kv_cache_value->data) +
                                         block_base + page * page_stride;
                    std::memcpy(dst_row, src, static_cast<size_t>(value_bytes));
                }
                if (kv_cache_sf != nullptr && sf_dim > 0) {
                    const int64_t sf_bytes = sf_dim * sf_element;
                    uint8_t *dst_sf = static_cast<uint8_t *>(kv_sf->data) + dst * sf_row;
                    if (hole) {
                        std::memset(dst_sf, 0, static_cast<size_t>(sf_bytes));
                    } else {
                        const uint8_t *src = static_cast<const uint8_t *>(kv_cache_sf->data) +
                                             static_cast<int64_t>(src_block_id) * sf_block_stride +
                                             page * sf_page_stride;
                        std::memcpy(dst_sf, src, static_cast<size_t>(sf_bytes));
                    }
                }
                continue;
            }
            if (mode == D41F_KVCACHE_LOAD_BF16) {
                uint16_t *out = reinterpret_cast<uint16_t *>(dst_row);
                if (hole) {
                    for (int64_t channel = 0; channel < value_dim; ++channel) {
                        out[channel] = 0;
                    }
                } else {
                    const uint16_t *src = reinterpret_cast<const uint16_t *>(
                        static_cast<const uint8_t *>(kv_cache_value->data) + block_base +
                        page * page_stride);
                    for (int64_t channel = 0; channel < value_dim; ++channel) {
                        out[channel] = src[channel];
                    }
                }
                continue;
            }
            // mode DEQUANT: out = bf16(f32(value) * scale) per group.
            uint16_t *out = reinterpret_cast<uint16_t *>(dst_row);
            if (hole) {
                for (int64_t channel = 0; channel < value_dim; ++channel) {
                    out[channel] = 0;
                }
                continue;
            }
            const uint8_t *value_base = static_cast<const uint8_t *>(kv_cache_value->data) +
                                        block_base + page * page_stride;
            const uint8_t *sf_base = static_cast<const uint8_t *>(kv_cache_sf->data) +
                                     static_cast<int64_t>(src_block_id) * sf_block_stride +
                                     page * sf_page_stride;
            for (int64_t group = 0; group < valid_groups; ++group) {
                float sf_value;
                if (sf_format == D41F_KVCACHE_SF_UE8M0) {
                    const uint32_t bits = static_cast<uint32_t>(sf_base[group]) << 23;
                    std::memcpy(&sf_value, &bits, sizeof(sf_value));
                } else if (sf_format == D41F_KVCACHE_SF_E4M3) {
                    sf_value = fp8_e4m3_to_f32(sf_base[group]);
                } else {
                    std::memcpy(&sf_value, sf_base + group * 4, sizeof(sf_value));
                }
                for (int64_t channel = 0; channel < group_size; ++channel) {
                    const int64_t index = group * group_size + channel;
                    const float value = fp8_e4m3_to_f32(value_base[index]) * sf_value;
                    out[index] = f32_to_bf16(value);
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_store_kv_cache_ref(const d41f_tensor *kv, d41f_tensor *kv_cache_value,
                            d41f_tensor *kv_cache_sf, const d41f_tensor *slot_mapping,
                            int32_t block_size, int32_t mode, int32_t sf_format,
                            int32_t group_size, void *stream) {
    (void)stream;  // see d41f_load_paged_kv_cache_ref

    int32_t rc = require_mode(mode, D41F_KVCACHE_STORE_BF16, D41F_KVCACHE_STORE_FP8,
                              "store_kv_cache: mode");
    if (rc == D41F_OK) {
        rc = require_mode(sf_format, D41F_KVCACHE_SF_UE8M0, D41F_KVCACHE_SF_FP32,
                          "store_kv_cache: sf_format");
    }
    if (rc == D41F_OK) {
        rc = require_positive(block_size, "store_kv_cache: block_size");
    }
    if (rc == D41F_OK && mode == D41F_KVCACHE_STORE_FP8) {
        if (sf_format == D41F_KVCACHE_SF_E4M3) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "store_kv_cache: sf_format e4m3 only exists on the fp4 path upstream "
                         "(store_kv_cache asserts it), this entry never emits it");
        }
        rc = require_positive(group_size, "store_kv_cache: group_size");
    }
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_matrix(kv, "store_kv_cache: kv", kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t n = kv->shape[0];
    const int64_t input_dim = kv->shape[1];

    rc = require_flat(slot_mapping, "store_kv_cache: slot_mapping", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (slot_mapping->shape[0] != n) {
        return failf(D41F_ERR_SHAPE, "store_kv_cache: slot_mapping has %lld entries, kv has %lld rows",
                     static_cast<long long>(slot_mapping->shape[0]),
                     static_cast<long long>(n));
    }

    const int32_t value_dtype = mode == D41F_KVCACHE_STORE_FP8 ? kDtypeFP8E4M3 : kDtypeBF16;
    rc = require_paged_dtype(kv_cache_value, "store_kv_cache: kv_cache_value", value_dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_blocks = kv_cache_value->shape[0];
    if (kv_cache_value->shape[1] != static_cast<int64_t>(block_size)) {
        return failf(D41F_ERR_SHAPE,
                     "store_kv_cache: block_size %d does not match the page count %lld",
                     static_cast<int>(block_size),
                     static_cast<long long>(kv_cache_value->shape[1]));
    }
    if (kv_cache_value->shape[2] != input_dim) {
        return failf(D41F_ERR_SHAPE,
                     "store_kv_cache: the cache page holds %lld values, kv has %lld columns",
                     static_cast<long long>(kv_cache_value->shape[2]),
                     static_cast<long long>(input_dim));
    }

    int64_t valid_groups = 0;
    int64_t sf_dim = 0;
    if (mode == D41F_KVCACHE_STORE_FP8) {
        if (input_dim % group_size != 0) {
            return failf(D41F_ERR_SHAPE,
                         "store_kv_cache: input_dim %lld is not a multiple of group_size %d",
                         static_cast<long long>(input_dim), static_cast<int>(group_size));
        }
        valid_groups = input_dim / group_size;
        const int32_t expected_sf_dtype = sf_format == D41F_KVCACHE_SF_UE8M0 ? kDtypeU8 : kDtypeF32;
        if (kv_cache_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "store_kv_cache: mode FP8 writes kv_cache_sf, it is null");
        }
        rc = require_paged_dtype(kv_cache_sf, "store_kv_cache: kv_cache_sf", expected_sf_dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE,
                         "store_kv_cache: kv_cache_sf must match the value cache block grid");
        }
        sf_dim = kv_cache_sf->shape[2];
        if (sf_dim < valid_groups) {
            return failf(D41F_ERR_SHAPE,
                         "store_kv_cache: kv_cache_sf holds %lld scales per page, input_dim/group_size "
                         "is %lld",
                         static_cast<long long>(sf_dim), static_cast<long long>(valid_groups));
        }
    } else if (kv_cache_sf != nullptr) {
        // Declared by the upstream prim_func and never written in this mode.
        rc = require_paged(kv_cache_sf, "store_kv_cache: kv_cache_sf", kDtypeBF16);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // The device skips `slot == -1` and otherwise trusts T.assume; the oracle
    // verifies every slot first so a bad mapping cannot scribble outside the
    // cache and a rejected call writes nothing at all.
    const int32_t *slots = static_cast<const int32_t *>(slot_mapping->data);
    const int64_t slot_capacity = num_blocks * static_cast<int64_t>(block_size);
    for (int64_t row = 0; row < n; ++row) {
        const int32_t slot = slots[row];
        if (slot != -1 && (slot < 0 || static_cast<int64_t>(slot) >= slot_capacity)) {
            return failf(D41F_ERR_INVALID, "store_kv_cache: slot_mapping[%lld]=%d is outside [-1,%lld)",
                         static_cast<long long>(row), static_cast<int>(slot),
                         static_cast<long long>(slot_capacity));
        }
    }

    // CUDA backing: store_kv_cache_tl(layout, block_size) takes over here with
    // T.Kernel(ceildiv(n, blk), threads=threads), blk = min(max(4096//input_dim,1),16)
    // and 64 threads for the quantizing mode, max(4096//input_dim,1) and 256
    // threads for the bf16 copy. The per-row body below is that kernel.
    // Element strides scaled to bytes once (see the load entry).
    const int64_t kv_row = kv->stride[0] * element_size(kv->dtype);
    const int64_t value_element = element_size(kv_cache_value->dtype);
    const int64_t page_stride = kv_cache_value->stride[1] * value_element;
    const int64_t block_stride = kv_cache_value->stride[0] * value_element;
    const int64_t sf_element = kv_cache_sf != nullptr ? element_size(kv_cache_sf->dtype) : 1;
    const int64_t sf_page_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[1] * sf_element : 0;
    const int64_t sf_block_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[0] * sf_element : 0;

    for (int64_t row = 0; row < n; ++row) {
        const int32_t slot = slots[row];
        if (slot == -1) {
            continue;
        }
        const int64_t page = slot % block_size;
        const int64_t block = slot / block_size;
        // Only the page row is written: any page pad (`stride[1] > shape[2]`) and
        // block pad (`stride[0] > block_size * stride[1]`) keeps its sentinel.
        uint8_t *dst = static_cast<uint8_t *>(kv_cache_value->data) + block * block_stride +
                       page * page_stride;
        const uint16_t *src = reinterpret_cast<const uint16_t *>(
            static_cast<const uint8_t *>(kv->data) + row * kv_row);

        if (mode == D41F_KVCACHE_STORE_BF16) {
            std::memcpy(dst, src, static_cast<size_t>(input_dim) * 2);
            continue;
        }
        // Quantizing mode: per group amax -> ue8m0 exponent -> e4m3 with 2^exp,
        // then the scale byte / word. This is store_kv_cache.py's
        // `_amax_to_ue8m0_scales` macro inlined, byte for byte.
        uint8_t *sf_dst = static_cast<uint8_t *>(kv_cache_sf->data) +
                          block * sf_block_stride + page * sf_page_stride;
        for (int64_t group = 0; group < valid_groups; ++group) {
            float amax = 0.0f;
            for (int64_t channel = 0; channel < group_size; ++channel) {
                const float value = bf16_to_f32(src[group * group_size + channel]);
                const float magnitude = std::fabs(value);
                if (magnitude > amax) {
                    amax = magnitude;
                }
            }
            // T.reduce_absmax accumulates in the fragment's bf16 type; a max over
            // bf16 magnitudes is exactly representable in bf16, so the round trip
            // is an identity and is skipped here.
            const float scale = (amax > kFP8AmaxMargin ? amax : kFP8AmaxMargin) / kFP8E4M3Max;
            const int32_t exponent = ue8m0_exp_scale(scale);
            const float multiplier = exp_to_f32(exponent);
            for (int64_t channel = 0; channel < group_size; ++channel) {
                const int64_t index = group * group_size + channel;
                dst[index] = f32_to_fp8_e4m3(bf16_to_f32(src[index]) * multiplier);
            }
            if (sf_format == D41F_KVCACHE_SF_UE8M0) {
                sf_dst[group] = exp_to_ue8m0_byte(exponent);
            } else {
                const float encoded = exp_to_f32(-exponent);
                std::memcpy(sf_dst + group * 4, &encoded, sizeof(encoded));
            }
        }
        // The kernel zero-fills the scale row beyond the last valid group.
        for (int64_t group = valid_groups; group < sf_dim; ++group) {
            if (sf_format == D41F_KVCACHE_SF_UE8M0) {
                sf_dst[group] = 0;
            } else {
                const float zero = 0.0f;
                std::memcpy(sf_dst + group * 4, &zero, sizeof(zero));
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_select_state_slice_ref(d41f_tensor *state_tensor, const d41f_tensor *state_cache,
                                int32_t num_layers, int32_t block_size_inference,
                                int32_t block_size_kvstore, int32_t feature_dim,
                                int32_t last_hit_position, void *stream) {
    (void)stream;  // see d41f_load_paged_kv_cache_ref

    int32_t rc = require_positive(num_layers, "select_state_slice: num_layers");
    if (rc == D41F_OK) {
        rc = require_positive(block_size_inference, "select_state_slice: block_size_inference");
    }
    if (rc == D41F_OK) {
        rc = require_positive(block_size_kvstore, "select_state_slice: block_size_kvstore");
    }
    if (rc == D41F_OK) {
        rc = require_positive(feature_dim, "select_state_slice: feature_dim");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const Shape3 tensor_shape = {num_layers, block_size_inference, feature_dim};
    const Shape3 cache_shape = {num_layers, block_size_kvstore, feature_dim};
    rc = require_state_tensor(state_tensor, "select_state_slice: state_tensor", tensor_shape);
    if (rc == D41F_OK) {
        rc = require_state_tensor(state_cache, "select_state_slice: state_cache", cache_shape);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    // CUDA backing: select_state_slice_tl(block_size_kvstore, block_size_inference,
    // num_layers, feature_dim) takes over here with
    // T.Kernel(num_layers, ceildiv(block_size_inference, 1)) and one token per CTA
    // (`blk = 1`); pdl_sync fires when block_size_inference * feature_dim >= 65536.
    const int64_t tensor_layer = state_tensor->stride[0];
    const int64_t tensor_token = state_tensor->stride[1];
    const int64_t cache_layer = state_cache->stride[0];
    const int64_t cache_token = state_cache->stride[1];
    const int64_t start = static_cast<int64_t>(last_hit_position) - block_size_inference;
    uint8_t *tensor_data = static_cast<uint8_t *>(state_tensor->data);
    const uint8_t *cache_data = static_cast<const uint8_t *>(state_cache->data);

    for (int64_t layer = 0; layer < num_layers; ++layer) {
        for (int64_t token = 0; token < block_size_inference; ++token) {
            const int64_t relative = start + token;
            const int64_t source = floor_mod(relative, block_size_kvstore);
            const int64_t target = floor_mod(relative, block_size_inference);
            const uint8_t *src = cache_data + layer * cache_layer + source * cache_token;
            uint8_t *dst = tensor_data + layer * tensor_layer + target * tensor_token;
            std::memcpy(dst, src, static_cast<size_t>(feature_dim));
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_load_state_to_cache_ref(const d41f_tensor *state_tensor, d41f_tensor *state_cache,
                                 int32_t num_layers, int32_t block_size_inference,
                                 int32_t block_size_kvstore, int32_t feature_dim,
                                 int32_t last_hit_position, void *stream) {
    (void)stream;  // see d41f_load_paged_kv_cache_ref

    int32_t rc = require_positive(num_layers, "load_state_to_cache: num_layers");
    if (rc == D41F_OK) {
        rc = require_positive(block_size_inference, "load_state_to_cache: block_size_inference");
    }
    if (rc == D41F_OK) {
        rc = require_positive(block_size_kvstore, "load_state_to_cache: block_size_kvstore");
    }
    if (rc == D41F_OK) {
        rc = require_positive(feature_dim, "load_state_to_cache: feature_dim");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const Shape3 tensor_shape = {num_layers, block_size_inference, feature_dim};
    const Shape3 cache_shape = {num_layers, block_size_kvstore, feature_dim};
    rc = require_state_tensor(state_tensor, "load_state_to_cache: state_tensor", tensor_shape);
    if (rc == D41F_OK) {
        rc = require_state_tensor(state_cache, "load_state_to_cache: state_cache", cache_shape);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    // CUDA backing: load_state_to_cache_tl(block_size_kvstore, block_size_inference,
    // num_layers, feature_dim, vec, threads) takes over here with
    // T.Kernel(num_layers, ceildiv(total, tile), threads=threads),
    // total = block_size_inference * feature_dim, tile = threads * gcd(8, feature_dim);
    // `vec` is folded into that tile, so it never changes which bytes are touched.
    const int64_t tensor_layer = state_tensor->stride[0];
    const int64_t tensor_token = state_tensor->stride[1];
    const int64_t cache_layer = state_cache->stride[0];
    const int64_t cache_token = state_cache->stride[1];
    const int64_t hit = static_cast<int64_t>(last_hit_position);
    const uint8_t *tensor_data = static_cast<const uint8_t *>(state_tensor->data);
    uint8_t *cache_data = static_cast<uint8_t *>(state_cache->data);

    for (int64_t layer = 0; layer < num_layers; ++layer) {
        for (int64_t token = 0; token < block_size_inference; ++token) {
            const int64_t relative = hit + token;
            const int64_t source = floor_mod(relative, block_size_inference);
            const int64_t target = floor_mod(relative - block_size_inference, block_size_kvstore);
            const uint8_t *src = tensor_data + layer * tensor_layer + source * tensor_token;
            uint8_t *dst = cache_data + layer * cache_layer + target * cache_token;
            std::memcpy(dst, src, static_cast<size_t>(feature_dim));
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

/* Weak oracle fallbacks for the four dispatching entries (see the gather file
 * for the full rationale): a strong definition in the CUDA launcher TU wins at
 * link time, so the host oracle is never a runtime fallback for a compiled
 * kernel. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_load_paged_kv_cache(
    const d41f_tensor *load_segments, d41f_tensor *kv, d41f_tensor *kv_sf,
    const d41f_tensor *kv_cache_value, const d41f_tensor *kv_cache_sf, int32_t block_size,
    int32_t mode, int32_t sf_format, int32_t group_size, void *stream) {
    return d41f_load_paged_kv_cache_ref(load_segments, kv, kv_sf, kv_cache_value, kv_cache_sf,
                                        block_size, mode, sf_format, group_size, stream);
}

D41F_WEAK_ORACLE int32_t d41f_store_kv_cache(const d41f_tensor *kv,
                                             d41f_tensor *kv_cache_value,
                                             d41f_tensor *kv_cache_sf,
                                             const d41f_tensor *slot_mapping, int32_t block_size,
                                             int32_t mode, int32_t sf_format, int32_t group_size,
                                             void *stream) {
    return d41f_store_kv_cache_ref(kv, kv_cache_value, kv_cache_sf, slot_mapping, block_size, mode,
                                   sf_format, group_size, stream);
}

D41F_WEAK_ORACLE int32_t d41f_select_state_slice(d41f_tensor *state_tensor,
                                                 const d41f_tensor *state_cache, int32_t num_layers,
                                                 int32_t block_size_inference,
                                                 int32_t block_size_kvstore, int32_t feature_dim,
                                                 int32_t last_hit_position, void *stream) {
    return d41f_select_state_slice_ref(state_tensor, state_cache, num_layers, block_size_inference,
                                       block_size_kvstore, feature_dim, last_hit_position, stream);
}

D41F_WEAK_ORACLE int32_t d41f_load_state_to_cache(const d41f_tensor *state_tensor,
                                                  d41f_tensor *state_cache, int32_t num_layers,
                                                  int32_t block_size_inference,
                                                  int32_t block_size_kvstore, int32_t feature_dim,
                                                  int32_t last_hit_position, void *stream) {
    return d41f_load_state_to_cache_ref(state_tensor, state_cache, num_layers,
                                        block_size_inference, block_size_kvstore, feature_dim,
                                        last_hit_position, stream);
}

}  // extern "C"
