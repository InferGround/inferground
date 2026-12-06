// vision_ops.cpp - host reference for the vision tower's 2-D rotary and SwiGLU.
//
// Upstream: tile-kernels wheel modules
//   tile_kernels.transform.rope_cuda       (the 2-D rotary of the vision tower)
//   tile_kernels.quant.swiglu_forward_cuda (the gate/up activation)
// driven by DeepInfer deepinfer/model_executor/models/vit.py:203 (cache layout)
// and vit.py:135 (the swiglu output reshape).
// Contract: csrc/d41f_abi_vision_ops.h (read it first - it carries the two
// recorded orders: the four-segment rotary cache and the gate-first SwiGLU half).
//
// Each body reproduces the corresponding exported TileLang kernel expression for
// expression, so a parity harness can compare the two byte for byte:
//
//   * rotary: the device code loads cos from cache[p, 0:32] and sin from
//     cache[p, 32:64] (two float4 loads per thread, the second at +32), then
//     computes `__fmaf_rn(first, cosine, (second * sine) * -1)` and
//     `__fmaf_rn(first, sine, second * cosine)` and rounds once to bf16. This
//     body issues std::fma with the same operand order and the same rounding.
//   * swiglu: `val = (val_l / (1 + expf(-val_l))) * val_r` in f32, then one
//     round-to-nearest-even bf16 store. val_l is the left half (gate), val_r the
//     right half (up). The host uses std::exp for the device expf (<= 2 ulp), so
//     a last-bit f32 difference is possible; see the header's caveat.
//
// Dispatch: each body is exported as d41f_<op>_ref (the oracle, always compiled)
// and the dispatching name d41f_<op> is a WEAK alias of it (see the bottom of
// this file). csrc/cuda/w5v_ops_cuda.cu gives d41f_<op> a strong definition under
// DS41F_WITH_CUDA_OPS=1, so the linker drops the weak alias and a call either
// reaches a compiled kernel or returns the launcher's named rejection. The
// switch is link-time; there is no runtime fallback.

#include "d41f_abi.h"
#include "d41f_abi_vision_ops.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBf16 = D41F_DTYPE_BF16;

constexpr int64_t kRotaryDim = D41F_VISION_ROTARY_DIM;
constexpr int64_t kRotaryHalf = D41F_VISION_ROTARY_HALF;
constexpr int64_t kRotaryHeads = D41F_VISION_ROTARY_HEADS;
constexpr int64_t kRotaryRow = D41F_VISION_ROTARY_ROW;
constexpr int64_t kSwigluHidden = D41F_VISION_SWIGLU_HIDDEN;
constexpr int64_t kSwigluCols = D41F_VISION_SWIGLU_COLS;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

// ---------------------------------------------------------------- bf16 helpers

// bf16 -> f32 is exact (bf16 is the top 16 bits of f32).
float bf16_to_f32(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// f32 -> bf16 round-to-nearest-even, i.e. what __float2bfloat16_rn (the
// conversion the emitted kernels use) does.
uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // NaN stays NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// ------------------------------------------------------------------ validation

int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data pointer is null", role);
    }
    return D41F_OK;
}

// Exact rank, exact shape and a dense row-major layout: neither kernel takes a
// stride argument, so anything else is rejected rather than reinterpreted.
int32_t require_shape(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim,
                      const int64_t *shape) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the entry's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    int64_t dense = 1;
    for (int32_t axis = ndim - 1; axis >= 0; --axis) {
        if (tensor->shape[axis] != shape[axis]) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                         static_cast<long long>(shape[axis]));
        }
        if (tensor->stride[axis] != dense) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: must be dense row-major, stride[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                         static_cast<long long>(dense));
        }
        dense *= shape[axis];
    }
    return D41F_OK;
}

const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
const uint16_t *bf16c(const d41f_tensor *t) { return static_cast<const uint16_t *>(t->data); }
uint16_t *bf16m(d41f_tensor *t) { return static_cast<uint16_t *>(t->data); }

// ------------------------------------------------------------------ the bodies

// One head (64 wide) of the 2-D rotary, NeoX pairing, four-segment cache: the
// two halves are read before either is written (the store is in place).
void rotary_head(const float *cache_row, uint16_t *head) {
    for (int64_t c = 0; c < kRotaryHalf; ++c) {
        const float cosine = cache_row[c];
        const float sine = cache_row[kRotaryHalf + c];
        const float first = bf16_to_f32(head[c]);
        const float second = bf16_to_f32(head[c + kRotaryHalf]);
        head[c] = f32_to_bf16(std::fma(first, cosine, (second * sine) * -1.0f));
        head[c + kRotaryHalf] = f32_to_bf16(std::fma(first, sine, second * cosine));
    }
}

// One 1024-wide row of a position: 16 heads of 64, each rotated with the same
// cache row. The kernel visits every head, so the reference must too.
void rotary_row(const float *cache_row, uint16_t *row) {
    for (int64_t h = 0; h < kRotaryHeads; ++h) {
        rotary_head(cache_row, row + h * kRotaryDim);
    }
}

int32_t rotary_body(const d41f_tensor *cos_sin_cache, d41f_tensor *x, int32_t seqlen_offset,
                    int32_t interleaved, void *stream) {
    (void)stream;
    if (interleaved != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "d41f_vision_apply_rotary_2d: interleaved=%d, the exported variant is "
                     "interleaved_false (x[c] pairs with x[c+32]); re-export the kernel for the "
                     "interleaved layout instead of reinterpreting this one",
                     static_cast<int>(interleaved));
    }
    int32_t rc = require_desc(cos_sin_cache, "cos_sin_cache");
    if (rc != D41F_OK) return rc;
    rc = require_desc(x, "x");
    if (rc != D41F_OK) return rc;
    if (cos_sin_cache->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_vision_apply_rotary_2d: cos_sin_cache must be 2-D "
                                     "[seqlen_ro, 64]");
    }
    if (x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_vision_apply_rotary_2d: x must be 2-D [rows, 1024]");
    }
    const int64_t rows = x->shape[0];
    const int64_t window = cos_sin_cache->shape[0];
    const int64_t cache_shape[2] = {window, kRotaryDim};
    const int64_t x_shape[2] = {rows, kRotaryRow};
    rc = require_shape(cos_sin_cache, "cos_sin_cache", kDtypeF32, 2, cache_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    if (seqlen_offset < 0) {
        return failf(D41F_ERR_INVALID,
                     "d41f_vision_apply_rotary_2d: seqlen_offset %d is negative",
                     static_cast<int>(seqlen_offset));
    }

    const float *cache = f32c(cos_sin_cache);
    uint16_t *rows_ptr = bf16m(x);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t position = static_cast<int64_t>(seqlen_offset) + r;
        uint16_t *row = rows_ptr + r * kRotaryRow;
        if (position >= window) {
            // The emitted kernel substitutes cos = sin = 0 outside the window,
            // so both halves of every head come out as +0. Reproduced, not
            // clamped.
            for (int64_t e = 0; e < kRotaryRow; ++e) {
                row[e] = f32_to_bf16(0.0f);
            }
            continue;
        }
        rotary_row(cache + position * kRotaryDim, row);
    }
    return D41F_OK;
}

// out[t, c] = bf16(silu(x[t, c]) * x[t, 2816 + c]) - gate = left half.
int32_t swiglu_body(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    (void)stream;
    int32_t rc = require_desc(x, "x");
    if (rc != D41F_OK) return rc;
    if (x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_vision_swiglu: x must be 2-D [n, 5632]");
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[2] = {n, kSwigluCols};
    const int64_t out_shape[2] = {n, kSwigluHidden};
    rc = require_shape(x, "x", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeBf16, 2, out_shape);
    if (rc != D41F_OK) return rc;

    const uint16_t *src = bf16c(x);
    uint16_t *dst = bf16m(out);
    for (int64_t t = 0; t < n; ++t) {
        const uint16_t *row = src + t * kSwigluCols;
        uint16_t *out_row = dst + t * kSwigluHidden;
        for (int64_t c = 0; c < kSwigluHidden; ++c) {
            const float gate = bf16_to_f32(row[c]);
            const float up = bf16_to_f32(row[kSwigluHidden + c]);
            const float silu = gate / (1.0f + std::exp(-gate));
            out_row[c] = f32_to_bf16(silu * up);
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_vision_apply_rotary_2d_ref(const d41f_tensor *cos_sin_cache, d41f_tensor *x,
                                        int32_t seqlen_offset, int32_t interleaved, void *stream) {
    return rotary_body(cos_sin_cache, x, seqlen_offset, interleaved, stream);
}

int32_t d41f_vision_swiglu_ref(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    return swiglu_body(x, out, stream);
}

/* Weak oracle fallbacks for the two dispatching entries. See the file header:
 * the CUDA translation unit defines them strongly under DS41F_WITH_CUDA_OPS=1. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_vision_apply_rotary_2d(const d41f_tensor *cos_sin_cache,
                                                     d41f_tensor *x, int32_t seqlen_offset,
                                                     int32_t interleaved, void *stream) {
    return d41f_vision_apply_rotary_2d_ref(cos_sin_cache, x, seqlen_offset, interleaved, stream);
}

D41F_WEAK_ORACLE int32_t d41f_vision_swiglu(const d41f_tensor *x, d41f_tensor *out,
                                            void *stream) {
    return d41f_vision_swiglu_ref(x, out, stream);
}

}  // extern "C"
