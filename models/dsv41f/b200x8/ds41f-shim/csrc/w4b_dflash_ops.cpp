// w4b_dflash_ops.cpp - host reference for the "dflash" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   dflash.py      confidence_head_fused_tl(n_embed, markov_rank, has_markov_emb)
//                    -> d41f_dflash_confidence_head
//                  dflash_input_store_tl(n_embed, hc_mult)
//                    -> d41f_dflash_input_store
//   dflash_copy.py copy_dflash_decode_input_tl(has_driver_inputs)
//                    -> d41f_dflash_copy_decode_input
//
// Contract: csrc/d41f_abi_w4b_dflash.h (read it first: it fixes the bf16/f32
// dtypes, the strided confidence column, the 8-byte byte view of seq_seeds and
// the "a rejected call writes nothing" rule).
//
// These bodies are the host oracle: they reproduce the TileLang kernels element
// for element, so a parity harness can compare them on any machine. Each entry
// names the kernel that replaces its loops once the CUDA backing lands; the entry
// name, the signature and every per-element expression stay unchanged at that
// point. Every check runs before the first write, so a rejected call leaves the
// output untouched.
//
// CUDA takeover:
//   d41f_dflash_confidence_head -> dflash.py::_confidence_head_fused, grid n,
//     128 threads, one row per CTA, B0 == gcd(1024, n_embed) wide GEMV tiles,
//     `if T.get_thread_binding() == 0` for the final sigmoid store.
//   d41f_dflash_input_store -> dflash.py::_dflash_input_store, grid
//     n x ceildiv(n_embed, 1024), 128 threads, B == 1024 wide column tiles, the
//     tail tile predicated on i * B + c < n_embed.
//   d41f_dflash_copy_decode_input -> dflash_copy.py::_copy_dflash_decode_input,
//     grid ceildiv(dst_req_cnt, 128), 128 threads, tail lane guarded by
//     req_idx < dst_req_cnt.

#include "d41f_abi.h"
#include "d41f_abi_w4b_dflash.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBF16 = D41F_DTYPE_BF16;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;

// Formats the reason and leaves it in the shim's single thread-local slot.
int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

// Non-null, well formed, and every extent positive: the shim cannot express a
// zero-row tensor (d41f_check_tensor refuses shape 0), so the row counts of an
// entry are always >= 1 and the wrappers reject an empty call before the ABI.
int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        return failf(D41F_ERR_INVALID, "%s: ndim %d out of range", role,
                     static_cast<int>(tensor->ndim));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] < 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]));
        }
        if (tensor->shape[axis] == 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be positive", role,
                         static_cast<int>(axis));
        }
        if (tensor->stride[axis] < 0) {
            return failf(D41F_ERR_INVALID, "%s: stride[%d] must be non-negative", role,
                         static_cast<int>(axis));
        }
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    return D41F_OK;
}

int32_t require_dtype(const d41f_tensor *tensor, const char *role, int32_t dtype_code,
                      const char *dtype_name) {
    if (tensor->dtype != dtype_code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name, static_cast<int>(dtype_code));
    }
    return D41F_OK;
}

// bf16 is carried as its raw 16 bits (the same u16 convention as the bf16 GEMM).
inline float bf16_to_f32(uint16_t bits) {
    const uint32_t widened = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

// Round-half-to-even f32 -> bf16, the PTX `cvt.rn.bf16.f32` rounding. Inf and
// NaN keep their payload (a bit pattern that already came from bf16 therefore
// survives the round trip unchanged).
inline uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

const char *kCopyFieldNames[9] = {
    "first_token_positions", "last_valid_offset",  "golden_tokens",
    "sample_positions",      "temperatures",       "top_ps",
    "top_ks",                "seq_seeds",          "mtp_info_write_slots",
};

const int32_t kCopyFieldDtypes[9] = {
    kDtypeI32, kDtypeI32, kDtypeI32, kDtypeI32, kDtypeF32,
    kDtypeF32, kDtypeI32, kDtypeU8,  kDtypeI32,
};

const char *kCopyFieldDtypeNames[9] = {
    "i32", "i32", "i32", "i32", "f32", "f32", "i32", "u8 (8-byte seed payload)", "i32",
};

// seq_seeds is the only field whose element width is not 4 bytes: it is a byte
// view of a u64 array, so its descriptor length is 8 * req_cnt.
const bool kCopyFieldIsBytes[9] = {false, false, false, false, false,
                                   false, false, true,  false};

// One field, one row: both widths are bit copies (i32 and f32 are 4 bytes and
// the copy never interprets them, which is also what upstream's single store of
// the source element does).
inline void copy_one_row(int32_t dtype_code, void *dst, int64_t dst_index, const void *src,
                         int64_t src_index) {
    if (dtype_code == kDtypeU8) {
        std::memcpy(static_cast<uint8_t *>(dst) + dst_index * 8,
                    static_cast<const uint8_t *>(src) + src_index * 8, 8);
    } else {
        std::memcpy(static_cast<uint8_t *>(dst) + dst_index * 4,
                    static_cast<const uint8_t *>(src) + src_index * 4, 4);
    }
}

// Validates one 1-D copy field: descriptor, dtype, contiguity and the row count
// this group must share. `req_cnt` is counted in requests, so the byte view of
// seq_seeds is checked against 8 * req_cnt.
int32_t require_copy_field(const d41f_tensor *tensor, const char *role, int index,
                           int64_t req_cnt) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, kCopyFieldDtypes[index], kCopyFieldDtypeNames[index]);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "%s: expected 1-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: 1-D field must be contiguous, stride[0] is %lld",
                     role, static_cast<long long>(tensor->stride[0]));
    }
    const int64_t expected = kCopyFieldIsBytes[index] ? req_cnt * 8 : req_cnt;
    if (tensor->shape[0] != expected) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements but the group has %lld requests (%lld)",
                     role, static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(req_cnt), static_cast<long long>(expected));
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_dflash_confidence_head_ref(const d41f_tensor *x0, const d41f_tensor *x1,
                                    const d41f_tensor *weight, d41f_tensor *out,
                                    int32_t n_embed, int32_t markov_rank,
                                    int32_t has_markov_emb, float temp, void *stream) {
    (void)stream;

    if (n_embed < 1) {
        return failf(D41F_ERR_INVALID, "confidence_head: n_embed must be >= 1, got %d", n_embed);
    }
    if (markov_rank < 0) {
        return failf(D41F_ERR_INVALID, "confidence_head: markov_rank must be >= 0, got %d",
                     markov_rank);
    }
    if (has_markov_emb != 0 && has_markov_emb != 1) {
        return failf(D41F_ERR_INVALID, "confidence_head: has_markov_emb must be 0 or 1, got %d",
                     has_markov_emb);
    }
    if (has_markov_emb != 0 && markov_rank < 1) {
        return failf(D41F_ERR_INVALID,
                     "confidence_head: has_markov_emb requires markov_rank >= 1, got %d",
                     markov_rank);
    }
    // A sigmoid temperature: zero would divide by zero and a non-finite value
    // would silently produce a constant. Upstream documents a positive value.
    if (!std::isfinite(temp) || !(temp > 0.0f)) {
        return failf(D41F_ERR_INVALID, "confidence_head: temp must be finite and > 0, got %g",
                     static_cast<double>(temp));
    }

    int32_t rc = require_desc(x0, "confidence_head: x0");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(x0, "confidence_head: x0", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (x0->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "confidence_head: x0 must be 2-D, got ndim %d",
                     static_cast<int>(x0->ndim));
    }
    const int64_t n = x0->shape[0];
    const int64_t hidden_stride = x0->stride[0];
    if (x0->shape[1] != n_embed) {
        return failf(D41F_ERR_SHAPE,
                     "confidence_head: x0 has %lld columns but n_embed is %d",
                     static_cast<long long>(x0->shape[1]), n_embed);
    }
    if (x0->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "confidence_head: x0 must be row-major (stride[1] == 1), got %lld",
                     static_cast<long long>(x0->stride[1]));
    }
    if (hidden_stride < n_embed) {
        return failf(D41F_ERR_SHAPE,
                     "confidence_head: x0 row stride %lld is below n_embed %d (overlapping rows)",
                     static_cast<long long>(hidden_stride), n_embed);
    }
    // Upstream `T.assume(hidden_stride % 8 == 0)`; the kernel's vectorised row
    // load is only correct on that grid, and the wrapper asserts it upstream too.
    if (hidden_stride % 8 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "confidence_head: x0 row stride %lld must be a multiple of 8",
                     static_cast<long long>(hidden_stride));
    }

    rc = require_desc(weight, "confidence_head: weight");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(weight, "confidence_head: weight", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (weight->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "confidence_head: weight must be 1-D, got ndim %d",
                     static_cast<int>(weight->ndim));
    }
    if (weight->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "confidence_head: weight must be contiguous, stride[0] is %lld",
                     static_cast<long long>(weight->stride[0]));
    }
    const int64_t weight_len = static_cast<int64_t>(n_embed) + markov_rank;
    if (weight->shape[0] != weight_len) {
        return failf(D41F_ERR_SHAPE,
                     "confidence_head: weight has %lld elements, expected n_embed + markov_rank = "
                     "%lld",
                     static_cast<long long>(weight->shape[0]), static_cast<long long>(weight_len));
    }

    rc = require_desc(out, "confidence_head: out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(out, "confidence_head: out", kDtypeF32, "f32");
    if (rc != D41F_OK) {
        return rc;
    }
    if (out->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "confidence_head: out must be 1-D, got ndim %d",
                     static_cast<int>(out->ndim));
    }
    if (out->shape[0] != n) {
        return failf(D41F_ERR_SHAPE, "confidence_head: out has %lld rows but x0 has %lld",
                     static_cast<long long>(out->shape[0]), static_cast<long long>(n));
    }
    const int64_t out_stride = out->stride[0];
    if (out_stride < 1) {
        return failf(D41F_ERR_SHAPE, "confidence_head: out stride[0] must be >= 1, got %lld",
                     static_cast<long long>(out_stride));
    }

    const int64_t markov_cols = has_markov_emb != 0 ? markov_rank : 0;
    if (has_markov_emb != 0) {
        rc = require_desc(x1, "confidence_head: x1");
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dtype(x1, "confidence_head: x1", kDtypeBF16, "bf16");
        if (rc != D41F_OK) {
            return rc;
        }
        if (x1->ndim != 2) {
            return failf(D41F_ERR_SHAPE, "confidence_head: x1 must be 2-D, got ndim %d",
                         static_cast<int>(x1->ndim));
        }
        if (x1->shape[0] != n || x1->shape[1] != markov_rank) {
            return failf(D41F_ERR_SHAPE,
                         "confidence_head: x1 must be (%lld, %d), got (%lld, %lld)",
                         static_cast<long long>(n), markov_rank,
                         static_cast<long long>(x1->shape[0]),
                         static_cast<long long>(x1->shape[1]));
        }
        if (x1->stride[1] != 1 || x1->stride[0] != markov_rank) {
            // The kernel copies markov_rank contiguous elements from each row,
            // i.e. it assumes x1 is dense; a padded x1 would be mis-read, so it
            // is refused here instead of read past the caller's rows.
            return failf(D41F_ERR_UNSUPPORTED,
                         "confidence_head: x1 must be dense (%lld, %lld) row stride, got (%lld, "
                         "%lld)",
                         static_cast<long long>(markov_rank), static_cast<long long>(n),
                         static_cast<long long>(x1->stride[0]),
                         static_cast<long long>(x1->stride[1]));
        }
    } else if (x1 != nullptr) {
        // Disabled markov path: the operand is unread, so only well-formedness
        // is enforced (a stale descriptor is rejected rather than ignored).
        rc = require_desc(x1, "confidence_head: x1");
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dtype(x1, "confidence_head: x1", kDtypeBF16, "bf16");
        if (rc != D41F_OK) {
            return rc;
        }
    }

    const uint16_t *x0_bits = static_cast<const uint16_t *>(x0->data);
    const uint16_t *x1_bits =
        has_markov_emb != 0 ? static_cast<const uint16_t *>(x1->data) : nullptr;
    const uint16_t *weight_bits = static_cast<const uint16_t *>(weight->data);
    float *out_values = static_cast<float *>(out->data);
    const double divisor = static_cast<double>(temp);

    // One iteration per CTA upstream. The oracle accumulates in double so the
    // value does not depend on a reduction order; the store rounds once.
    for (int64_t row = 0; row < n; ++row) {
        const uint16_t *x0_row = x0_bits + row * hidden_stride;
        double acc = 0.0;
        for (int64_t col = 0; col < n_embed; ++col) {
            acc += static_cast<double>(bf16_to_f32(x0_row[col])) *
                   static_cast<double>(bf16_to_f32(weight_bits[col]));
        }
        if (markov_cols > 0) {
            const uint16_t *x1_row = x1_bits + row * markov_cols;
            for (int64_t col = 0; col < markov_cols; ++col) {
                acc += static_cast<double>(bf16_to_f32(x1_row[col])) *
                       static_cast<double>(bf16_to_f32(weight_bits[n_embed + col]));
            }
        }
        double scaled = acc / divisor;
        if (scaled > 60.0) {
            scaled = 60.0;
        } else if (scaled < -60.0) {
            scaled = -60.0;
        }
        out_values[row * out_stride] = static_cast<float>(1.0 / (1.0 + std::exp(-scaled)));
    }
    return D41F_OK;
}

int32_t d41f_dflash_input_store_ref(const d41f_tensor *x, d41f_tensor *out, int32_t n_embed,
                                int32_t hc_mult, void *stream) {
    (void)stream;

    if (n_embed < 1) {
        return failf(D41F_ERR_INVALID, "input_store: n_embed must be >= 1, got %d", n_embed);
    }
    if (hc_mult < 1) {
        return failf(D41F_ERR_INVALID, "input_store: hc_mult must be >= 1, got %d", hc_mult);
    }

    int32_t rc = require_desc(x, "input_store: x");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(x, "input_store: x", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (x->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "input_store: x must be 3-D (n, hc_mult, n_embed), got ndim %d",
                     static_cast<int>(x->ndim));
    }
    const int64_t n = x->shape[0];
    if (x->shape[1] != hc_mult || x->shape[2] != n_embed) {
        return failf(D41F_ERR_SHAPE,
                     "input_store: x must be (%lld, %d, %d), got (%lld, %lld, %lld)",
                     static_cast<long long>(n), hc_mult, n_embed,
                     static_cast<long long>(x->shape[0]), static_cast<long long>(x->shape[1]),
                     static_cast<long long>(x->shape[2]));
    }
    // Upstream views a dense buffer (`hidden_states.view(-1, hc_mult, n_embed)`);
    // the kernel indexes rows as bx * hc_mult * n_embed.
    if (x->stride[2] != 1 || x->stride[1] != n_embed ||
        x->stride[0] != static_cast<int64_t>(hc_mult) * n_embed) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "input_store: x must be dense, got strides (%lld, %lld, %lld) for (%d, %d)",
                     static_cast<long long>(x->stride[0]),
                     static_cast<long long>(x->stride[1]),
                     static_cast<long long>(x->stride[2]), hc_mult, n_embed);
    }

    rc = require_desc(out, "input_store: out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(out, "input_store: out", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (out->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "input_store: out must be 2-D, got ndim %d",
                     static_cast<int>(out->ndim));
    }
    if (out->shape[0] != n || out->shape[1] != n_embed) {
        return failf(D41F_ERR_SHAPE, "input_store: out must be (%lld, %d), got (%lld, %lld)",
                     static_cast<long long>(n), n_embed,
                     static_cast<long long>(out->shape[0]),
                     static_cast<long long>(out->shape[1]));
    }
    const int64_t out_stride = out->stride[0];
    if (out->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "input_store: out must be row-major (stride[1] == 1), got %lld",
                     static_cast<long long>(out->stride[1]));
    }
    if (out_stride < n_embed) {
        return failf(D41F_ERR_SHAPE,
                     "input_store: out row stride %lld is below n_embed %d (overlapping rows)",
                     static_cast<long long>(out_stride), n_embed);
    }
    // Upstream `T.assume(out_stride % 4 == 0)` plus the wrapper's assert.
    if (out_stride % 4 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "input_store: out row stride %lld must be a multiple of 4",
                     static_cast<long long>(out_stride));
    }

    const uint16_t *x_bits = static_cast<const uint16_t *>(x->data);
    uint16_t *out_bits = static_cast<uint16_t *>(out->data);
    const float scale = static_cast<float>(1.0 / static_cast<double>(hc_mult));

    // One iteration per (row, tile) upstream; the tail tile writes only the
    // columns below n_embed, so the row pad of the last tile stays untouched.
    for (int64_t row = 0; row < n; ++row) {
        const uint16_t *x_row = x_bits + row * static_cast<int64_t>(hc_mult) * n_embed;
        uint16_t *out_row = out_bits + row * out_stride;
        if (hc_mult == 1) {
            std::memcpy(out_row, x_row, static_cast<size_t>(n_embed) * sizeof(uint16_t));
            continue;
        }
        for (int64_t col = 0; col < n_embed; ++col) {
            float acc = 0.0f;
            for (int64_t head = 0; head < hc_mult; ++head) {
                acc += bf16_to_f32(x_row[head * n_embed + col]);
            }
            out_row[col] = f32_to_bf16(acc * scale);
        }
    }
    return D41F_OK;
}

int32_t d41f_dflash_copy_decode_input_ref(
    const d41f_tensor *src_first_token_positions, const d41f_tensor *src_last_valid_offset,
    const d41f_tensor *src_golden_tokens, const d41f_tensor *src_sample_positions,
    const d41f_tensor *src_temperatures, const d41f_tensor *src_top_ps,
    const d41f_tensor *src_top_ks, const d41f_tensor *src_seq_seeds,
    const d41f_tensor *src_mtp_info_write_slots,
    const d41f_tensor *padding_first_token_positions, const d41f_tensor *padding_last_valid_offset,
    const d41f_tensor *padding_golden_tokens, const d41f_tensor *padding_sample_positions,
    const d41f_tensor *padding_temperatures, const d41f_tensor *padding_top_ps,
    const d41f_tensor *padding_top_ks, const d41f_tensor *padding_seq_seeds,
    const d41f_tensor *padding_mtp_info_write_slots, d41f_tensor *dst_first_token_positions,
    d41f_tensor *dst_last_valid_offset, d41f_tensor *dst_golden_tokens,
    d41f_tensor *dst_sample_positions, d41f_tensor *dst_temperatures, d41f_tensor *dst_top_ps,
    d41f_tensor *dst_top_ks, d41f_tensor *dst_seq_seeds,
    d41f_tensor *dst_mtp_info_write_slots, int32_t has_driver_inputs, void *stream) {
    (void)stream;

    if (has_driver_inputs != 0 && has_driver_inputs != 1) {
        return failf(D41F_ERR_INVALID, "copy_decode_input: has_driver_inputs must be 0 or 1, got %d",
                     has_driver_inputs);
    }

    const d41f_tensor *src[9] = {
        src_first_token_positions, src_last_valid_offset,   src_golden_tokens,
        src_sample_positions,      src_temperatures,        src_top_ps,
        src_top_ks,                src_seq_seeds,           src_mtp_info_write_slots,
    };
    const d41f_tensor *padding[9] = {
        padding_first_token_positions, padding_last_valid_offset, padding_golden_tokens,
        padding_sample_positions,      padding_temperatures,      padding_top_ps,
        padding_top_ks,                padding_seq_seeds,         padding_mtp_info_write_slots,
    };
    d41f_tensor *dst[9] = {
        dst_first_token_positions, dst_last_valid_offset, dst_golden_tokens,
        dst_sample_positions,      dst_temperatures,     dst_top_ps,
        dst_top_ks,                dst_seq_seeds,        dst_mtp_info_write_slots,
    };

    // Fields 1..8 are only copied when the driver is present; when it is not,
    // upstream's `if has_driver_inputs` guard leaves them entirely alone, so
    // their descriptors are neither validated nor dereferenced.
    const int used_fields = has_driver_inputs != 0 ? 9 : 1;

    char role[80];
    int32_t rc = D41F_OK;

    // The destination decides dst_req_cnt. Every used field of the group must
    // carry that same row count, so a stale buffer cannot be over-written.
    std::snprintf(role, sizeof(role), "copy_decode_input: dst_%s", kCopyFieldNames[0]);
    rc = require_desc(dst[0], role);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t dst_cnt = dst[0]->shape[0];
    for (int field = 0; field < used_fields; ++field) {
        std::snprintf(role, sizeof(role), "copy_decode_input: dst_%s", kCopyFieldNames[field]);
        rc = require_copy_field(dst[field], role, field, dst_cnt);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // The source group is always read, field 0 even without driver inputs.
    std::snprintf(role, sizeof(role), "copy_decode_input: src_%s", kCopyFieldNames[0]);
    rc = require_desc(src[0], role);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t src_cnt = src[0]->shape[0];
    for (int field = 0; field < used_fields; ++field) {
        std::snprintf(role, sizeof(role), "copy_decode_input: src_%s", kCopyFieldNames[field]);
        rc = require_copy_field(src[field], role, field, src_cnt);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // The tail rows come from the head of the padding group, so a shorter
    // padding table would be an out-of-range read upstream; refuse it here.
    // A padding table longer than the tail is normal (upstream passes the
    // full-size padding input), and a call with no tail reads none of it.
    const int64_t tail_rows = dst_cnt > src_cnt ? dst_cnt - src_cnt : 0;
    int64_t padding_cnt = 0;
    if (tail_rows > 0) {
        std::snprintf(role, sizeof(role), "copy_decode_input: padding_%s", kCopyFieldNames[0]);
        rc = require_desc(padding[0], role);
        if (rc != D41F_OK) {
            return rc;
        }
        padding_cnt = padding[0]->shape[0];
        if (padding_cnt < tail_rows) {
            return failf(D41F_ERR_SHAPE,
                         "copy_decode_input: dst needs %lld padding rows but padding has %lld",
                         static_cast<long long>(tail_rows), static_cast<long long>(padding_cnt));
        }
        for (int field = 0; field < used_fields; ++field) {
            std::snprintf(role, sizeof(role), "copy_decode_input: padding_%s",
                          kCopyFieldNames[field]);
            rc = require_copy_field(padding[field], role, field, padding_cnt);
            if (rc != D41F_OK) {
                return rc;
            }
        }
    }

    // Every check has passed; copy field by field, row by row. The destination
    // tail lanes of the last upstream CTA are never reached because the loops
    // stop at dst_cnt.
    for (int field = 0; field < used_fields; ++field) {
        void *dst_data = dst[field]->data;
        const void *src_data = src[field]->data;
        const void *padding_data = padding_cnt > 0 ? padding[field]->data : nullptr;
        for (int64_t row = 0; row < dst_cnt; ++row) {
            if (row < src_cnt) {
                copy_one_row(kCopyFieldDtypes[field], dst_data, row, src_data, row);
            } else {
                // row - src_cnt < tail_rows, checked above.
                copy_one_row(kCopyFieldDtypes[field], dst_data, row, padding_data,
                             row - src_cnt);
            }
        }
    }
    return D41F_OK;
}


/* Weak oracle fallbacks for the three dispatching entries (see the same block in
 * csrc/w4b_quant_ops.cpp: the CUDA launcher TU defines them strongly, the link
 * decides, and there is no runtime fallback). */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_dflash_confidence_head(const d41f_tensor *x0,
                                                     const d41f_tensor *x1,
                                                     const d41f_tensor *weight, d41f_tensor *out,
                                                     int32_t n_embed, int32_t markov_rank,
                                                     int32_t has_markov_emb, float temp,
                                                     void *stream) {
    return d41f_dflash_confidence_head_ref(x0, x1, weight, out, n_embed, markov_rank,
                                           has_markov_emb, temp, stream);
}

D41F_WEAK_ORACLE int32_t d41f_dflash_input_store(const d41f_tensor *x, d41f_tensor *out,
                                                 int32_t n_embed, int32_t hc_mult,
                                                 void *stream) {
    return d41f_dflash_input_store_ref(x, out, n_embed, hc_mult, stream);
}

D41F_WEAK_ORACLE int32_t d41f_dflash_copy_decode_input(
    const d41f_tensor *src_first_token_positions, const d41f_tensor *src_last_valid_offset,
    const d41f_tensor *src_golden_tokens, const d41f_tensor *src_sample_positions,
    const d41f_tensor *src_temperatures, const d41f_tensor *src_top_ps,
    const d41f_tensor *src_top_ks, const d41f_tensor *src_seq_seeds,
    const d41f_tensor *src_mtp_info_write_slots,
    const d41f_tensor *padding_first_token_positions, const d41f_tensor *padding_last_valid_offset,
    const d41f_tensor *padding_golden_tokens, const d41f_tensor *padding_sample_positions,
    const d41f_tensor *padding_temperatures, const d41f_tensor *padding_top_ps,
    const d41f_tensor *padding_top_ks, const d41f_tensor *padding_seq_seeds,
    const d41f_tensor *padding_mtp_info_write_slots, d41f_tensor *dst_first_token_positions,
    d41f_tensor *dst_last_valid_offset, d41f_tensor *dst_golden_tokens,
    d41f_tensor *dst_sample_positions, d41f_tensor *dst_temperatures, d41f_tensor *dst_top_ps,
    d41f_tensor *dst_top_ks, d41f_tensor *dst_seq_seeds, d41f_tensor *dst_mtp_info_write_slots,
    int32_t has_driver_inputs, void *stream) {
    return d41f_dflash_copy_decode_input_ref(
        src_first_token_positions, src_last_valid_offset, src_golden_tokens, src_sample_positions,
        src_temperatures, src_top_ps, src_top_ks, src_seq_seeds, src_mtp_info_write_slots,
        padding_first_token_positions, padding_last_valid_offset, padding_golden_tokens,
        padding_sample_positions, padding_temperatures, padding_top_ps, padding_top_ks,
        padding_seq_seeds, padding_mtp_info_write_slots, dst_first_token_positions,
        dst_last_valid_offset, dst_golden_tokens, dst_sample_positions, dst_temperatures,
        dst_top_ps, dst_top_ks, dst_seq_seeds, dst_mtp_info_write_slots, has_driver_inputs, stream);
}

}  // extern "C"
