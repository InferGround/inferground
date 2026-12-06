// w6_indexer_mxfp4_ops.cpp - the packed-MXFP4 producer for the sparse indexer.
//
// Contract and the three sourced conventions: csrc/d41f_abi_indexer_mxfp4.h.
// The short form: RMSNorm (optional) -> interleaved RoPE on the trailing 64
// columns (optional) -> one UE8M0 exponent per 32 columns and an E2M1 cast ->
// two values per byte, low nibble first -> one i32 word of four scale bytes per
// 128-column row. Those bytes are exactly what `d41f_indexer` reads.
//
// This file contains no norm and no rope. `run_cast_and_pack` receives the bf16
// rows that `d41f_fused_transform_ref` produced for the same descriptor tuple the
// fp8 path uses (do_cast = none, return_bf16 = 1, bf16_stage = transform), so
// the lane-split RMSNorm tree, its per-lane rstd, the separately rounded
// `x1*s` inside the fma and both bf16 rounding points are the fused_transform oracle's
// (csrc/w4c_fused2_ops.cpp:1102-1183). What is new here is only the e2m1 group:
// the FP4_AMAX_MARGIN floor, the ue8m0 exponent at finfo_max = 6, the e2m1
// conversion and the nibble/word packing.
//
// Why this is not "half-support for e2m1 in d41f_fused_transform": that entry's
// outputs are d41f_tensors whose strides are in elements, and a nibble-packed
// buffer has no element-unit stride (csrc/d41f_abi_w4c_fused.h:454-462). Here
// the output descriptor *is* the byte view (out_packed is u8), so the layout is
// expressible and the indexer's own descriptors index the same bytes.
//
// Every rejection happens before the first output write. `_ref` does three
// things before it writes anything: the shared gate, the finiteness pre-pass
// over x, and the forwarded transform into a scratch buffer. The scratch buffer
// is the only memory touched by a rejected call.

#include "d41f_abi.h"
#include "d41f_abi_indexer.h"
#include "d41f_abi_indexer_mxfp4.h"
#include "d41f_abi_w4c_fused.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBF16 = D41F_DTYPE_BF16;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;

constexpr int64_t kHeadDim = D41F_INDEXER_MXFP4_HEAD_DIM;
constexpr int64_t kGroup = D41F_INDEXER_MXFP4_GROUP;
constexpr int64_t kRopeDim = D41F_INDEXER_MXFP4_ROPE_DIM;
constexpr int64_t kRopeOffset = D41F_INDEXER_MXFP4_ROPE_OFFSET;
constexpr int64_t kPackedDim = D41F_INDEXER_MXFP4_PACKED_DIM;
constexpr int64_t kScaleWords = D41F_INDEXER_MXFP4_SCALE_WORDS;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(message, sizeof(message), format, arguments);
    va_end(arguments);
    d41f_internal_set_error(message);
    return code;
}

const char *dtype_name(int32_t dtype) {
    switch (dtype) {
        case kDtypeF32:
            return "f32";
        case kDtypeBF16:
            return "bf16";
        case kDtypeI32:
            return "i32";
        case kDtypeU8:
            return "u8";
        default:
            return "other";
    }
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        // Inf and NaN keep their top half; the rounding bias would carry a NaN
        // into an infinity.
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t least_significant = (bits >> 16) & 1u;
    bits += 0x7FFFu + least_significant;
    return static_cast<uint16_t>(bits >> 16);
}

// tilelang_ops/quant.py::ue8m0_exp_scale, bit for bit; returns -ceil(log2(scale))
// (deepinfer cuda/quant.py:5-9, and the same helper as csrc/w4c_fused2_ops.cpp).
int32_t ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

// The eight E2M1 magnitudes, index = (sign-less) code.
constexpr float kE2m1Magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
// Midpoints between consecutive magnitudes; index c sits between code c and c+1.
constexpr float kE2m1Midpoint[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

// E2M1 with round-to-nearest-even and saturation at 6, sign always kept:
// `__nv_cvt_double_to_fp4(x, __NV_E2M1, cudaRoundNearest)`
// (/usr/local/cuda/include/cuda_fp4.hpp:121-205). Thresholds are that function's
// FP4_MINDENORM_O2 = 2^-2 and FP4_OVERFLOW_THRESHOLD = 6.0:
//   |x| <= 0.25 -> +/-0 (0.25 is a tie and code 0 is the even one);
//   |x| >  6.0  -> +/-6 (0xF for a negative overflow);
//   otherwise nearest, ties to the even code.
uint8_t f32_to_e2m1(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = (bits >> 31) != 0 ? 0x8u : 0x0u;
    const float magnitude = std::fabs(value);
    if (magnitude != magnitude) {
        // NaN is not reachable: the value gate rejects a non-finite x before the
        // cast, and a finite bf16 times a power of two stays finite. Saturation
        // is what the toolkit does for a NaN, so mirror it rather than invent.
        return static_cast<uint8_t>(0x7u);
    }
    if (magnitude <= kE2m1Midpoint[0]) {
        return sign;
    }
    int code = 0;
    while (code < 7 && magnitude > kE2m1Midpoint[code]) {
        ++code;
    }
    if (code < 7 && magnitude == kE2m1Midpoint[code] && (code & 1) != 0) {
        ++code;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
}

// --- descriptor gate -------------------------------------------------------

int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: %s is null", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: %s.data is null", role);
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        return failf(D41F_ERR_SHAPE, "indexer_mxfp4: %s.ndim is %d", role,
                     static_cast<int>(tensor->ndim));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            return failf(D41F_ERR_SHAPE,
                         "indexer_mxfp4: %s.shape[%d] is %lld, expected positive", role,
                         static_cast<int>(axis),
                         static_cast<long long>(tensor->shape[axis]));
        }
        if (tensor->stride[axis] < 0) {
            return failf(D41F_ERR_INVALID, "indexer_mxfp4: %s.stride[%d] is negative", role,
                         static_cast<int>(axis));
        }
    }
    return D41F_OK;
}

int32_t require_rank(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "indexer_mxfp4: %s.ndim is %d, expected %d", role,
                     static_cast<int>(tensor->ndim), static_cast<int>(ndim));
    }
    return D41F_OK;
}

int32_t require_dtype(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "indexer_mxfp4: %s is %s (dtype %d), this entry "
                     "serves %s", role, dtype_name(tensor->dtype),
                     static_cast<int>(tensor->dtype), dtype_name(dtype));
    }
    return D41F_OK;
}

int32_t require_extent(const d41f_tensor *tensor, const char *role, int32_t axis,
                       int64_t expected) {
    if (tensor->shape[axis] != expected) {
        return failf(D41F_ERR_SHAPE, "indexer_mxfp4: %s.shape[%d] is %lld, expected %lld", role,
                     static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                     static_cast<long long>(expected));
    }
    return D41F_OK;
}

int32_t require_stride(const d41f_tensor *tensor, const char *role, int32_t axis,
                       int64_t expected) {
    if (tensor->stride[axis] != expected) {
        return failf(D41F_ERR_SHAPE, "indexer_mxfp4: %s.stride[%d] is %lld, expected %lld",
                     role, static_cast<int>(axis),
                     static_cast<long long>(tensor->stride[axis]),
                     static_cast<long long>(expected));
    }
    return D41F_OK;
}

int32_t require_min_stride(const d41f_tensor *tensor, const char *role, int32_t axis,
                           int64_t minimum) {
    if (tensor->stride[axis] < minimum) {
        return failf(D41F_ERR_SHAPE, "indexer_mxfp4: %s.stride[%d] is %lld, expected >= %lld",
                     role, static_cast<int>(axis),
                     static_cast<long long>(tensor->stride[axis]),
                     static_cast<long long>(minimum));
    }
    return D41F_OK;
}

int32_t require_bool(int32_t value, const char *role) {
    if (value != 0 && value != 1) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: %s must be 0 or 1, got %d", role,
                     static_cast<int>(value));
    }
    return D41F_OK;
}

int32_t require_contiguous_1d(const d41f_tensor *tensor, const char *role, int32_t dtype,
                              int64_t len) {
    int32_t rc = require_desc(tensor, role);
    if (rc == D41F_OK) rc = require_rank(tensor, role, 1);
    if (rc == D41F_OK) rc = require_dtype(tensor, role, dtype);
    if (rc == D41F_OK) rc = require_extent(tensor, role, 0, len);
    if (rc == D41F_OK) rc = require_stride(tensor, role, 0, 1);
    return rc;
}

}  // namespace

int32_t d41f_int_indexer_mxfp4_validate(const d41f_indexer_mxfp4_args *args,
                                        d41f_indexer_mxfp4_geometry *geometry) {
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: args is null");
    }
    if (geometry == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: geometry is null");
    }

    // --- factory scalars, before any tensor ---------------------------------
    if (args->head_dim != kHeadDim) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: head_dim is %d; the indexer scores %lld columns "
                     "(index_head_dim, csrc/d41f_abi_indexer.h:155)",
                     static_cast<int>(args->head_dim), static_cast<long long>(kHeadDim));
    }
    if (args->num_heads < 1) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: num_heads is %d, expected >= 1",
                     static_cast<int>(args->num_heads));
    }
    if (args->num_per_channels != static_cast<int32_t>(kGroup)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: num_per_channels is %d; the index cache stores one UE8M0 "
                     "byte per 32 values (FP4_INDEX_KV_FORMAT, deepinfer "
                     "cache_common.py:129-136)",
                     static_cast<int>(args->num_per_channels));
    }
    if (args->rope_dim != kRopeDim || args->rope_offset != kRopeOffset) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: rope window is (offset %d, dim %d); the indexer rotates "
                     "the trailing 64 columns, offset 64 (index_attn.py:83)",
                     static_cast<int>(args->rope_offset), static_cast<int>(args->rope_dim));
    }
    int32_t rc = require_bool(args->do_norm, "indexer_mxfp4: do_norm");
    if (rc == D41F_OK) rc = require_bool(args->do_rope, "indexer_mxfp4: do_rope");
    if (rc == D41F_OK) rc = require_bool(args->is_neox, "indexer_mxfp4: is_neox");
    if (rc == D41F_OK) rc = require_bool(args->conjugate, "indexer_mxfp4: conjugate");
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->is_neox != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: is_neox is %d; this model is interleaved "
                     "(rope_interleaved = 1, hugging_face/config.py:36, mla_attn.py:193, so "
                     "is_neox_style = 0 via utils.py:45)",
                     static_cast<int>(args->is_neox));
    }
    if (args->conjugate != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: conjugate is %d; the indexer q/k paths pass no conjugate "
                     "flag (index_attn.py:146-177)",
                     static_cast<int>(args->conjugate));
    }
    if (!(std::isfinite(args->norm_eps) && args->norm_eps >= 0.0f)) {
        return failf(D41F_ERR_INVALID, "indexer_mxfp4: norm_eps is %g, expected finite and "
                     ">= 0", static_cast<double>(args->norm_eps));
    }

    // --- x ------------------------------------------------------------------
    rc = require_desc(args->x, "x");
    if (rc == D41F_OK) rc = require_rank(args->x, "x", 3);
    if (rc == D41F_OK) rc = require_dtype(args->x, "x", kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->x->shape[1] != args->num_heads || args->x->shape[2] != kHeadDim) {
        return failf(D41F_ERR_SHAPE,
                     "indexer_mxfp4: x shape is [%lld, %lld, %lld], expected "
                     "[*, %d, %lld]",
                     static_cast<long long>(args->x->shape[0]),
                     static_cast<long long>(args->x->shape[1]),
                     static_cast<long long>(args->x->shape[2]),
                     static_cast<int>(args->num_heads), static_cast<long long>(kHeadDim));
    }
    const int64_t rows = args->x->shape[0];
    rc = require_stride(args->x, "x", 2, 1);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->x->stride[1] < kHeadDim || args->x->stride[1] % 16 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: x.stride[1] is %lld; upstream assumes a head stride that "
                     "covers head_dim and is a multiple of 16 elements",
                     static_cast<long long>(args->x->stride[1]));
    }
    if (args->x->stride[0] % 16 != 0 ||
        args->x->stride[0] < static_cast<int64_t>(args->num_heads) * args->x->stride[1]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer_mxfp4: x.stride[0] is %lld; it must be a multiple of 16 and cover "
                     "num_heads rows of stride %lld (byte-strided views)",
                     static_cast<long long>(args->x->stride[0]),
                     static_cast<long long>(args->x->stride[1]));
    }

    // --- optional norm/rope inputs -----------------------------------------
    if (args->do_norm != 0) {
        rc = require_contiguous_1d(args->weight, "weight", kDtypeBF16, kHeadDim);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (args->do_rope != 0) {
        rc = require_desc(args->positions, "positions");
        if (rc == D41F_OK) rc = require_rank(args->positions, "positions", 1);
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->positions->dtype == kDtypeI32) {
            rc = require_extent(args->positions, "positions", 0, rows);
            if (rc == D41F_OK) rc = require_stride(args->positions, "positions", 0, 1);
        } else if (args->positions->dtype == kDtypeU8) {
            rc = require_extent(args->positions, "positions", 0, rows * 8);
            if (rc == D41F_OK) rc = require_stride(args->positions, "positions", 0, 1);
        } else {
            return failf(D41F_ERR_UNSUPPORTED,
                         "indexer_mxfp4: positions is %s; this entry takes i32 (5) or an "
                         "8-byte little-endian i64 view (6), the convention "
                         "(csrc/d41f_abi_w4c_fused.h:344-348)",
                         dtype_name(args->positions->dtype));
        }
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_desc(args->cos_sin_cache, "cos_sin_cache");
        if (rc == D41F_OK) rc = require_rank(args->cos_sin_cache, "cos_sin_cache", 2);
        if (rc == D41F_OK) rc = require_dtype(args->cos_sin_cache, "cos_sin_cache", kDtypeF32);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_extent(args->cos_sin_cache, "cos_sin_cache", 1, kRopeDim);
        if (rc == D41F_OK) rc = require_stride(args->cos_sin_cache, "cos_sin_cache", 1, 1);
        if (rc == D41F_OK) {
            rc = require_min_stride(args->cos_sin_cache, "cos_sin_cache", 0, kRopeDim);
        }
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // --- outputs ------------------------------------------------------------
    rc = require_desc(args->out_packed, "out_packed");
    if (rc == D41F_OK) rc = require_rank(args->out_packed, "out_packed", 3);
    if (rc == D41F_OK) rc = require_dtype(args->out_packed, "out_packed", kDtypeU8);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->out_packed->shape[0] != rows ||
        args->out_packed->shape[1] != args->num_heads ||
        args->out_packed->shape[2] != kPackedDim) {
        return failf(D41F_ERR_SHAPE,
                     "indexer_mxfp4: out_packed shape is [%lld, %lld, %lld], expected "
                     "[%lld, %d, %lld]",
                     static_cast<long long>(args->out_packed->shape[0]),
                     static_cast<long long>(args->out_packed->shape[1]),
                     static_cast<long long>(args->out_packed->shape[2]),
                     static_cast<long long>(rows), static_cast<int>(args->num_heads),
                     static_cast<long long>(kPackedDim));
    }
    rc = require_stride(args->out_packed, "out_packed", 2, 1);
    if (rc == D41F_OK) rc = require_min_stride(args->out_packed, "out_packed", 1, kPackedDim);
    if (rc == D41F_OK) {
        rc = require_min_stride(args->out_packed, "out_packed", 0,
                                static_cast<int64_t>(args->num_heads) *
                                    args->out_packed->stride[1]);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_desc(args->out_sf, "out_sf");
    if (rc == D41F_OK) rc = require_rank(args->out_sf, "out_sf", 3);
    if (rc == D41F_OK) rc = require_dtype(args->out_sf, "out_sf", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->out_sf->shape[0] != rows || args->out_sf->shape[1] != args->num_heads ||
        args->out_sf->shape[2] != kScaleWords) {
        return failf(D41F_ERR_SHAPE,
                     "indexer_mxfp4: out_sf shape is [%lld, %lld, %lld], expected "
                     "[%lld, %d, %lld] (four UE8M0 bytes per i32 word)",
                     static_cast<long long>(args->out_sf->shape[0]),
                     static_cast<long long>(args->out_sf->shape[1]),
                     static_cast<long long>(args->out_sf->shape[2]),
                     static_cast<long long>(rows), static_cast<int>(args->num_heads),
                     static_cast<long long>(kScaleWords));
    }
    rc = require_stride(args->out_sf, "out_sf", 2, 1);
    if (rc == D41F_OK) rc = require_min_stride(args->out_sf, "out_sf", 1, kScaleWords);
    if (rc == D41F_OK) {
        rc = require_min_stride(args->out_sf, "out_sf", 0,
                                static_cast<int64_t>(args->num_heads) * args->out_sf->stride[1]);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    geometry->n = rows;
    geometry->num_heads = args->num_heads;
    geometry->head_dim = kHeadDim;
    geometry->groups = kHeadDim / kGroup;
    geometry->scale_words = kScaleWords;
    geometry->packed_stride = args->out_packed->stride[0];
    geometry->sf_stride = args->out_sf->stride[0];
    return D41F_OK;
}

namespace {

// Positions are a value check, so only the oracle runs it: a CUDA launcher
// cannot read device memory on the host (csrc/d41f_kvnorm_ops.cpp:15-19 records
// that SIGSEGV), exactly the oracle/caller split of d41f_kv_norm_rope.
int32_t check_positions(const d41f_indexer_mxfp4_args *args,
                        const d41f_indexer_mxfp4_geometry &geometry) {
    const int64_t seqlen_ro = args->cos_sin_cache->shape[0];
    const bool wide = args->positions->dtype == kDtypeU8;
    const int32_t *positions_i32 = wide ? nullptr : static_cast<const int32_t *>(args->positions->data);
    const int64_t *positions_i64 = wide ? static_cast<const int64_t *>(args->positions->data)
                                        : nullptr;
    for (int64_t token = 0; token < geometry.n; ++token) {
        const int64_t position =
            wide ? positions_i64[token] : static_cast<int64_t>(positions_i32[token]);
        if (position < 0 || position >= seqlen_ro) {
            return failf(D41F_ERR_INVALID,
                         "indexer_mxfp4: position %lld of token %lld is outside [0, %lld) "
                         "(the cos/sin cache has %lld rows)",
                         static_cast<long long>(position), static_cast<long long>(token),
                         static_cast<long long>(seqlen_ro), static_cast<long long>(seqlen_ro));
        }
    }
    return D41F_OK;
}

// A block maximum that is inf or NaN leaves the ue8m0 byte range and flips the
// multiplier's sign (the header's last rejection). Reject it before the cast
// instead of publishing a 2^127 scale with all-zero codes.
int32_t check_finite(const d41f_indexer_mxfp4_args *args,
                     const d41f_indexer_mxfp4_geometry &geometry) {
    const auto *x = static_cast<const uint16_t *>(args->x->data);
    for (int64_t token = 0; token < geometry.n; ++token) {
        for (int64_t head = 0; head < geometry.num_heads; ++head) {
            const uint16_t *row = x + token * args->x->stride[0] + head * args->x->stride[1];
            for (int64_t column = 0; column < kHeadDim; ++column) {
                const uint16_t bits = row[column];
                if ((bits & 0x7F80u) == 0x7F80u) {
                    return failf(D41F_ERR_INVALID,
                                 "indexer_mxfp4: x[%lld][%lld][%lld] is not finite (bf16 bits "
                                 "0x%04X); a non-finite block maximum has no UE8M0 byte",
                                 static_cast<long long>(token), static_cast<long long>(head),
                                 static_cast<long long>(column), static_cast<unsigned>(bits));
                }
            }
        }
    }
    return D41F_OK;
}

// The norm and the rope are the fused_transform oracle's; this function only
// hands it the same descriptors under the pinned tuple and stages the bf16 output.
int32_t run_norm_and_rope(const d41f_indexer_mxfp4_args *args,
                          const d41f_indexer_mxfp4_geometry &geometry,
                          std::vector<uint16_t> *staged) {
    staged->assign(static_cast<size_t>(geometry.n * geometry.num_heads * kHeadDim), 0);

    d41f_tensor output{};
    output.data = staged->data();
    output.shape[0] = geometry.n;
    output.shape[1] = geometry.num_heads;
    output.shape[2] = kHeadDim;
    output.stride[0] = geometry.num_heads * kHeadDim;
    output.stride[1] = kHeadDim;
    output.stride[2] = 1;
    output.ndim = 3;
    output.dtype = kDtypeBF16;

    d41f_tensor cos{};
    d41f_tensor sin{};
    if (args->do_rope != 0) {
        const int64_t half = kRopeDim / 2;
        cos.data = args->cos_sin_cache->data;
        cos.shape[0] = args->cos_sin_cache->shape[0];
        cos.shape[1] = half;
        cos.stride[0] = args->cos_sin_cache->stride[0];
        cos.stride[1] = 1;
        cos.ndim = 2;
        cos.dtype = kDtypeF32;
        sin = cos;
        sin.data = static_cast<float *>(args->cos_sin_cache->data) + half;
    }

    d41f_fused_transform_args transform{};
    transform.x = args->x;
    transform.weight = args->do_norm != 0 ? args->weight : nullptr;
    transform.positions = args->do_rope != 0 ? args->positions : nullptr;
    transform.cos = args->do_rope != 0 ? &cos : nullptr;
    transform.sin = args->do_rope != 0 ? &sin : nullptr;
    transform.out_bf16 = &output;
    transform.num_heads = args->num_heads;
    transform.head_dim = static_cast<int32_t>(kHeadDim);
    transform.do_norm = args->do_norm;
    transform.norm_eps = args->norm_eps;
    transform.do_rope = args->do_rope;
    transform.rotary_dim = args->do_rope != 0 ? static_cast<int32_t>(kRopeDim) : 0;
    transform.rope_offset = args->do_rope != 0 ? static_cast<int32_t>(kRopeOffset) : 0;
    transform.is_neox = 0;
    transform.conjugate = 0;
    transform.do_hadamard = 0;
    transform.hadamard_scale = 1.0f;
    transform.cast_fmt = D41F_CAST_FMT_NONE;
    transform.num_per_channels = 0;
    transform.round_sf = 0;
    transform.sf_format = D41F_SF_FORMAT_NONE;
    transform.return_bf16 = 1;
    transform.bf16_stage = D41F_BF16_STAGE_TRANSFORM;
    transform.return_quant = 0;
    transform.cache_quantized_dtype = 0;
    transform.cache_quantized_elements = 0;
    transform.cache_elements_per_sf = 0;
    transform.cache_bf16_elements = 0;
    transform.cache_do_cast = 0;
    transform.cache_sf_format = D41F_SF_FORMAT_NONE;
    transform.cache_token_interleaved = 0;
    transform.block_size = 0;
    transform.small_batch = 0;
    transform.slot_mapping = nullptr;
    return d41f_fused_transform_ref(&transform, nullptr);
}

// The e2m1 group: per 32 columns one exponent, 16 packed bytes, one byte of the
// scale word. Everything here mirrors the kernel's round_sf branch
// (deepinfer cuda/fused_transform.py:514-547) with finfo_max = 6 and the e2m1
// conversion in place of e4m3.
void run_cast_and_pack(const d41f_indexer_mxfp4_args *args,
                       const d41f_indexer_mxfp4_geometry &geometry,
                       const std::vector<uint16_t> &staged) {
    auto *packed = static_cast<uint8_t *>(args->out_packed->data);
    auto *sf = static_cast<int32_t *>(args->out_sf->data);
    const int64_t half_group = kGroup / 2;

    for (int64_t token = 0; token < geometry.n; ++token) {
        for (int64_t head = 0; head < geometry.num_heads; ++head) {
            const uint16_t *row =
                staged.data() + (token * geometry.num_heads + head) * kHeadDim;
            const int64_t packed_base =
                token * args->out_packed->stride[0] + head * args->out_packed->stride[1];
            const int64_t word_base =
                token * args->out_sf->stride[0] + head * args->out_sf->stride[1];
            for (int64_t word = 0; word < geometry.scale_words; ++word) {
                uint32_t value = 0;
                for (int64_t byte_index = 0; byte_index < 4; ++byte_index) {
                    const int64_t group = word * 4 + byte_index;
                    float amax = 0.0f;
                    for (int64_t k = 0; k < kGroup; ++k) {
                        amax = std::max(amax, std::fabs(bf16_to_f32(row[group * kGroup + k])));
                    }
                    const float clipped = std::max(amax, D41F_INDEXER_MXFP4_AMAX_MARGIN);
                    const int32_t exponent =
                        -ue8m0_exp_scale(clipped * (1.0f / D41F_INDEXER_MXFP4_E2M1_MAX));
                    const uint16_t multiplier_bits =
                        static_cast<uint16_t>((127 - exponent) << 7);
                    const float multiplier = bf16_to_f32(multiplier_bits);
                    for (int64_t k = 0; k < kGroup; k += 2) {
                        const float low = bf16_to_f32(
                            f32_to_bf16(bf16_to_f32(row[group * kGroup + k]) * multiplier));
                        const float high = bf16_to_f32(
                            f32_to_bf16(bf16_to_f32(row[group * kGroup + k + 1]) * multiplier));
                        const uint8_t low_code = f32_to_e2m1(low);
                        const uint8_t high_code = f32_to_e2m1(high);
                        packed[packed_base + group * half_group + k / 2] =
                            static_cast<uint8_t>(low_code | static_cast<uint8_t>(high_code << 4));
                    }
                    value |= static_cast<uint32_t>(exponent + 127)
                             << static_cast<uint32_t>(8 * byte_index);
                }
                sf[word_base + word] = static_cast<int32_t>(value);
            }
        }
    }
}

}  // namespace

extern "C" int32_t d41f_indexer_mxfp4_pack_ref(const d41f_indexer_mxfp4_args *args,
                                               void *stream) {
    (void)stream;
    d41f_indexer_mxfp4_geometry geometry{};
    int32_t rc = d41f_int_indexer_mxfp4_validate(args, &geometry);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = check_finite(args, geometry);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->do_rope != 0) {
        rc = check_positions(args, geometry);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    std::vector<uint16_t> staged;
    rc = run_norm_and_rope(args, geometry, &staged);
    if (rc != D41F_OK) {
        return rc;
    }
    run_cast_and_pack(args, geometry, staged);
    return D41F_OK;
}

#if defined(D41F_INDEXER_MXFP4_DEVICE)

/* csrc/cuda/w6_indexer_mxfp4_cuda.cu is in this build: it defines
 * `d41f_indexer_mxfp4_pack` (the fused norm/rope/e2m1 kernel) and
 * `d41f_indexer_mxfp4_pack_dispatch_kind`. This file keeps the oracle and the
 * shared gate, and must define neither of the dispatching entry's bodies: two
 * definitions in one archive are resolved by object order (the Engram defect,
 * csrc/cuda/w6_engram_cuda.cu:36-48). */

#elif defined(DS41F_WITH_CUDA_OPS) || defined(DS41F_WITH_VENDOR)

/* A device build with no compiled pack kernel: refuse by name rather than run the
 * oracle over device memory on the CPU (a SIGSEGV with no return code). */
int32_t d41f_indexer_mxfp4_pack_dispatch_kind(void) { return 0; }

int32_t d41f_indexer_mxfp4_pack(const d41f_indexer_mxfp4_args *args, void *stream) {
    (void)args;
    (void)stream;
    return failf(D41F_ERR_BACKEND,
                 "d41f_indexer_mxfp4_pack: this is a device build with no compiled pack kernel "
                 "(csrc/cuda/w6_indexer_mxfp4_cuda.cu is absent, so the host oracle is not a "
                 "legal fallback: it would read device memory on the CPU)");
}

#else

/* The host build: the entry IS the oracle. */
int32_t d41f_indexer_mxfp4_pack_dispatch_kind(void) { return 0; }

int32_t d41f_indexer_mxfp4_pack(const d41f_indexer_mxfp4_args *args, void *stream) {
    return d41f_indexer_mxfp4_pack_ref(args, stream);
}

#endif
