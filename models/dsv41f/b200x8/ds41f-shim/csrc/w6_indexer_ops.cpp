// w6_indexer_ops.cpp - host reference and shared gate for the sparse indexer.
//
// Contract: csrc/d41f_abi_indexer.h. The header records the upstream sources
// (DeepInfer 774ce244 `v4_modules/index_attn.py`, `mla_attn.py`, the V4.1 vLLM
// FP4 branch, DeepGEMM's MQA logits) and why the vendored DeepGEMM alone does
// not define this operator.
//
// What this body fixes, so a device binding has something exact to match:
//   * q and k are read in their packed MXFP4 form (two E2M1 values per byte,
//     even column in the low nibble, odd column in the high nibble) and
//     dequantised with the four UE8M0 bytes packed little-endian in one i32 per
//     (token, head) for q and one i32 per token for k;
//   * the dot product is computed in double from the exact dequantised values,
//     then the per-head ReLU is taken **before** multiplying by the weight;
//   * the bf16 weight is scaled in f32 in the published order,
//     `(w * softmax_scale) * head_scale`, exactly as vLLM's
//     `fused_indexer_q_rope_quant` does, then rounded back to bf16 because that
//     is the operand the vendored DeepGEMM kernel multiplies by
//     (`sm100_mqa_logits.cuh:480-487` reads bf16x2 weights); a caller must pass
//     the raw `weights_proj` output, not a pre-scaled tensor;
//   * the weighted sum is accumulated in double, rounded once to bf16 (the
//     score dtype) and ranked as that bf16 value, matching DeepGEMM's bf16
//     logits store and DeepSelect's bf16 input;
//   * columns outside [start, end) are -inf and are never selected.
// The double accumulation is the reference's choice; the device arithmetic will
// be f32/tensor-core and is compared against this body with a stated tolerance,
// not bit equality.
//
// Every rejection happens before the first output write: the gate runs first,
// then the value checks (range order, finite weights, UE8M0 0xFF), and only then
// are the temporary score/selection buffers computed and copied out.

#include "d41f_abi.h"
#include "d41f_abi_indexer.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kNumHeads = D41F_INDEXER_NUM_HEADS;
constexpr int64_t kHeadDim = D41F_INDEXER_HEAD_DIM;
constexpr int64_t kPackedDim = D41F_INDEXER_PACKED_DIM;
constexpr int64_t kSfBlocks = D41F_INDEXER_SF_BLOCKS;
constexpr int64_t kTopK = D41F_INDEXER_TOP_K;
constexpr uint16_t kNegInfBits = 0xFF80u;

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
        case D41F_DTYPE_F32:
            return "f32";
        case D41F_DTYPE_BF16:
            return "bf16";
        case D41F_DTYPE_I32:
            return "i32";
        case D41F_DTYPE_U8:
            return "u8";
        default:
            return "other";
    }
}

int32_t require(const d41f_tensor *tensor, const char *name, int32_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer: %s is null", name);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer: %s.data is null", name);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "indexer: %s.ndim is %d, expected %d", name,
                     static_cast<int>(tensor->ndim), static_cast<int>(ndim));
    }
    for (int32_t axis = 0; axis < ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            return failf(D41F_ERR_SHAPE, "indexer: %s.shape[%d] is %lld, expected positive", name,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]));
        }
        if (tensor->stride[axis] < 0) {
            return failf(D41F_ERR_INVALID, "indexer: %s.stride[%d] is negative", name,
                         static_cast<int>(axis));
        }
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "indexer: %s is %s (dtype %d), this entry serves %s",
                     name, dtype_name(tensor->dtype), static_cast<int>(tensor->dtype),
                     dtype_name(dtype));
    }
    return D41F_OK;
}

int32_t require_extent(const d41f_tensor *tensor, const char *name, int32_t axis, int64_t expected) {
    if (tensor->shape[axis] != expected) {
        return failf(D41F_ERR_SHAPE, "indexer: %s.shape[%d] is %lld, expected %lld", name,
                     static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                     static_cast<long long>(expected));
    }
    return D41F_OK;
}

int32_t require_stride(const d41f_tensor *tensor, const char *name, int32_t axis, int64_t expected) {
    if (tensor->stride[axis] != expected) {
        return failf(D41F_ERR_SHAPE, "indexer: %s.stride[%d] is %lld, expected %lld", name,
                     static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                     static_cast<long long>(expected));
    }
    return D41F_OK;
}

int32_t require_min_stride(const d41f_tensor *tensor, const char *name, int32_t axis,
                           int64_t minimum) {
    if (tensor->stride[axis] < minimum) {
        return failf(D41F_ERR_SHAPE, "indexer: %s.stride[%d] is %lld, expected >= %lld", name,
                     static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                     static_cast<long long>(minimum));
    }
    return D41F_OK;
}

uint16_t float_to_bf16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t least_significant = (bits >> 16) & 1u;
    bits += 0x7FFFu + least_significant;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_bits_to_float(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

float e2m1_value(uint8_t code) {
    // E2M1: sign(1) exponent(2) mantissa(1), the eight magnitudes below.
    static const float kMagnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float magnitude = kMagnitude[code & 0x7u];
    return (code & 0x8u) != 0u ? -magnitude : magnitude;
}

bool ue8m0_is_nan(uint8_t byte) { return byte == 0xFFu; }

float ue8m0_value(uint8_t byte) {
    // 2^(byte - 127); 0xFF is NaN and is rejected before this is called.
    return std::ldexp(1.0f, static_cast<int>(byte) - 127);
}

struct Decoded {
    std::vector<float> q;  // [s_q, num_heads, head_dim]
    std::vector<float> k;  // [s_kv, head_dim]
};

int32_t decode_and_check(const d41f_indexer_args *args, const d41f_indexer_geometry &g,
                         Decoded *decoded) {
    const int64_t s_q = g.s_q;
    const int64_t s_kv = g.s_kv;
    const auto *q = static_cast<const uint8_t *>(args->q->data);
    const auto *q_sf = static_cast<const int32_t *>(args->q_sf->data);
    const auto *k = static_cast<const uint8_t *>(args->k->data);
    const auto *k_sf = static_cast<const int32_t *>(args->k_sf->data);

    decoded->q.assign(static_cast<size_t>(s_q * kNumHeads * kHeadDim), 0.0f);
    decoded->k.assign(static_cast<size_t>(s_kv * kHeadDim), 0.0f);

    for (int64_t row = 0; row < s_q; ++row) {
        for (int64_t head = 0; head < kNumHeads; ++head) {
            const int64_t sf_slot = row * args->q_sf->stride[0] + head * args->q_sf->stride[1];
            const uint32_t word = static_cast<uint32_t>(q_sf[sf_slot]);
            for (int64_t block = 0; block < kSfBlocks; ++block) {
                const uint8_t byte = static_cast<uint8_t>((word >> (8 * block)) & 0xFFu);
                if (ue8m0_is_nan(byte)) {
                    return failf(D41F_ERR_INVALID,
                                 "indexer: q_sf[%lld][%lld] block %lld is UE8M0 0xFF (NaN)",
                                 static_cast<long long>(row), static_cast<long long>(head),
                                 static_cast<long long>(block));
                }
                const float scale = ue8m0_value(byte);
                for (int64_t within = 0; within < 32; ++within) {
                    const int64_t dim = block * 32 + within;
                    const int64_t byte_slot =
                        row * args->q->stride[0] + head * args->q->stride[1] + (dim >> 1);
                    const uint8_t byte = q[byte_slot];
                    const uint8_t code = (dim & 1) != 0 ? static_cast<uint8_t>(byte >> 4)
                                                        : (byte & 0x0Fu);
                    decoded->q[static_cast<size_t>((row * kNumHeads + head) * kHeadDim + dim)] =
                        e2m1_value(code) * scale;
                }
            }
        }
    }

    for (int64_t token = 0; token < s_kv; ++token) {
        const int64_t sf_slot = token * args->k_sf->stride[0];
        const uint32_t word = static_cast<uint32_t>(k_sf[sf_slot]);
        for (int64_t block = 0; block < kSfBlocks; ++block) {
            const uint8_t byte = static_cast<uint8_t>((word >> (8 * block)) & 0xFFu);
            if (ue8m0_is_nan(byte)) {
                return failf(D41F_ERR_INVALID,
                             "indexer: k_sf[%lld] block %lld is UE8M0 0xFF (NaN)",
                             static_cast<long long>(token), static_cast<long long>(block));
            }
            const float scale = ue8m0_value(byte);
            for (int64_t within = 0; within < 32; ++within) {
                const int64_t dim = block * 32 + within;
                const int64_t byte_slot = token * args->k->stride[0] + (dim >> 1);
                const uint8_t byte = k[byte_slot];
                const uint8_t code =
                    (dim & 1) != 0 ? static_cast<uint8_t>(byte >> 4) : (byte & 0x0Fu);
                decoded->k[static_cast<size_t>(token * kHeadDim + dim)] =
                    e2m1_value(code) * scale;
            }
        }
    }
    return D41F_OK;
}

int32_t run_reference(const d41f_indexer_args *args, const d41f_indexer_geometry &g) {
    const int64_t s_q = g.s_q;
    const int64_t s_kv = g.s_kv;
    const int64_t top_k = g.top_k;
    const auto *starts = static_cast<const int32_t *>(args->cu_seq_len_k_start->data);
    const auto *ends = static_cast<const int32_t *>(args->cu_seq_len_k_end->data);
    const auto *weights = static_cast<const uint16_t *>(args->weights->data);

    // Value checks first: nothing is written if any of these fail.
    for (int64_t row = 0; row < s_q; ++row) {
        const int32_t start = starts[row * args->cu_seq_len_k_start->stride[0]];
        const int32_t end = ends[row * args->cu_seq_len_k_end->stride[0]];
        if (start < 0 || end < start || static_cast<int64_t>(end) > s_kv) {
            return failf(D41F_ERR_INVALID,
                         "indexer: row %lld has kv range [%d, %d), which is not 0 <= start <= "
                         "end <= s_kv (%lld)",
                         static_cast<long long>(row), static_cast<int>(start),
                         static_cast<int>(end), static_cast<long long>(s_kv));
        }
        for (int64_t head = 0; head < kNumHeads; ++head) {
            const uint16_t weight_bits =
                weights[row * args->weights->stride[0] + head * args->weights->stride[1]];
            const float weight = bf16_bits_to_float(weight_bits);
            if (!std::isfinite(weight)) {
                return failf(D41F_ERR_INVALID, "indexer: weights[%lld][%lld] is not finite",
                             static_cast<long long>(row), static_cast<long long>(head));
            }
        }
    }

    Decoded decoded;
    int32_t status = decode_and_check(args, g, &decoded);
    if (status != D41F_OK) {
        return status;
    }

    const size_t score_count = static_cast<size_t>(s_q * s_kv);
    std::vector<float> scores(score_count, -std::numeric_limits<float>::infinity());
    std::vector<std::vector<int32_t>> selected(static_cast<size_t>(s_q));

    for (int64_t row = 0; row < s_q; ++row) {
        const int32_t start = starts[row * args->cu_seq_len_k_start->stride[0]];
        const int32_t end = ends[row * args->cu_seq_len_k_end->stride[0]];

        std::vector<float> scaled_weight(static_cast<size_t>(kNumHeads), 0.0f);
        for (int64_t head = 0; head < kNumHeads; ++head) {
            const uint16_t raw_bits =
                weights[row * args->weights->stride[0] + head * args->weights->stride[1]];
            const float raw = bf16_bits_to_float(raw_bits);
            // vLLM's order: (w * softmax_scale) * head_scale, each step f32;
            // then the bf16 weight the DeepGEMM kernel reads.
            const float step_one = raw * args->softmax_scale;
            const float scaled = step_one * args->head_scale;
            scaled_weight[static_cast<size_t>(head)] =
                bf16_bits_to_float(float_to_bf16_bits(scaled));
        }

        for (int64_t token = start; token < end; ++token) {
            double total = 0.0;
            for (int64_t head = 0; head < kNumHeads; ++head) {
                const float *q_row =
                    decoded.q.data() + static_cast<size_t>((row * kNumHeads + head) * kHeadDim);
                const float *k_row = decoded.k.data() + static_cast<size_t>(token * kHeadDim);
                double dot = 0.0;
                for (int64_t dim = 0; dim < kHeadDim; ++dim) {
                    dot += static_cast<double>(q_row[dim]) * static_cast<double>(k_row[dim]);
                }
                const double positive = dot > 0.0 ? dot : 0.0;
                total += positive * static_cast<double>(scaled_weight[static_cast<size_t>(head)]);
            }
            const uint16_t bits = float_to_bf16_bits(static_cast<float>(total));
            scores[static_cast<size_t>(row * s_kv + token)] = bf16_bits_to_float(bits);
        }

        std::vector<std::pair<float, int64_t>> candidates;
        candidates.reserve(static_cast<size_t>(end - start));
        for (int64_t token = start; token < end; ++token) {
            candidates.emplace_back(scores[static_cast<size_t>(row * s_kv + token)], token);
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const std::pair<float, int64_t> &left,
                            const std::pair<float, int64_t> &right) {
                             if (left.first != right.first) {
                                 return left.first > right.first;
                             }
                             return left.second < right.second;
                         });
        const size_t keep = std::min(static_cast<size_t>(top_k), candidates.size());
        std::vector<int32_t> &row_indices = selected[static_cast<size_t>(row)];
        row_indices.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            row_indices.push_back(static_cast<int32_t>(candidates[i].second));
        }
        std::sort(row_indices.begin(), row_indices.end());
    }

    if (args->scores != nullptr) {
        auto *out = static_cast<uint16_t *>(args->scores->data);
        for (int64_t row = 0; row < s_q; ++row) {
            for (int64_t token = 0; token < s_kv; ++token) {
                const float value = scores[static_cast<size_t>(row * s_kv + token)];
                const uint16_t bits =
                    std::isinf(value) && value < 0.0f ? kNegInfBits : float_to_bf16_bits(value);
                out[row * args->scores->stride[0] + token] = bits;
            }
        }
    }

    auto *indices = static_cast<int32_t *>(args->topk_indices->data);
    for (int64_t row = 0; row < s_q; ++row) {
        int32_t *destination = indices + row * args->topk_indices->stride[0];
        const std::vector<int32_t> &row_indices = selected[static_cast<size_t>(row)];
        for (int64_t slot = 0; slot < top_k; ++slot) {
            destination[slot] =
                static_cast<size_t>(slot) < row_indices.size() ? row_indices[slot] : -1;
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_indexer_validate(const d41f_indexer_args *args, int32_t oracle_knobs,
                                             d41f_indexer_geometry *geometry) {
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "indexer: args is null");
    }
    d41f_indexer_geometry local{};
    d41f_indexer_geometry *out = geometry != nullptr ? geometry : &local;

    int32_t status = require(args->q, "q", 3, D41F_DTYPE_U8);
    if (status != D41F_OK) {
        return status;
    }
    if (args->q->shape[1] != kNumHeads) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer: q has %lld heads; this entry serves the model's %lld "
                     "(config.json index_n_heads)",
                     static_cast<long long>(args->q->shape[1]), static_cast<long long>(kNumHeads));
    }
    if (args->q->shape[2] != kPackedDim) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer: q packs %lld bytes per head; this entry serves %lld "
                     "(head_dim %lld / 2)",
                     static_cast<long long>(args->q->shape[2]), static_cast<long long>(kPackedDim),
                     static_cast<long long>(kHeadDim));
    }
    status = require_stride(args->q, "q", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->q, "q", 1, kPackedDim);
    if (status != D41F_OK) {
        return status;
    }
    status = require_min_stride(args->q, "q", 0, kNumHeads * kPackedDim);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->q_sf, "q_sf", 2, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = require_extent(args->q_sf, "q_sf", 1, kNumHeads);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->q_sf, "q_sf", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = require_min_stride(args->q_sf, "q_sf", 0, kNumHeads);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->k, "k", 2, D41F_DTYPE_U8);
    if (status != D41F_OK) {
        return status;
    }
    status = require_extent(args->k, "k", 1, kPackedDim);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->k, "k", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = require_min_stride(args->k, "k", 0, kPackedDim);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->k_sf, "k_sf", 1, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->k_sf, "k_sf", 0, 1);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->weights, "weights", 2, D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    status = require_extent(args->weights, "weights", 1, kNumHeads);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->weights, "weights", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = require_min_stride(args->weights, "weights", 0, kNumHeads);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->cu_seq_len_k_start, "cu_seq_len_k_start", 1, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->cu_seq_len_k_start, "cu_seq_len_k_start", 0, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = require(args->cu_seq_len_k_end, "cu_seq_len_k_end", 1, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->cu_seq_len_k_end, "cu_seq_len_k_end", 0, 1);
    if (status != D41F_OK) {
        return status;
    }

    status = require(args->topk_indices, "topk_indices", 2, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = require_stride(args->topk_indices, "topk_indices", 1, 1);
    if (status != D41F_OK) {
        return status;
    }

    if (args->scores != nullptr) {
        status = require(args->scores, "scores", 2, D41F_DTYPE_BF16);
        if (status != D41F_OK) {
            return status;
        }
        status = require_extent(args->scores, "scores", 1, args->k->shape[0]);
        if (status != D41F_OK) {
            return status;
        }
        status = require_stride(args->scores, "scores", 1, 1);
        if (status != D41F_OK) {
            return status;
        }
        status = require_min_stride(args->scores, "scores", 0, args->k->shape[0]);
        if (status != D41F_OK) {
            return status;
        }
    }

    if (args->top_k <= 0) {
        return failf(D41F_ERR_INVALID, "indexer: top_k is %lld, expected positive",
                     static_cast<long long>(args->top_k));
    }
    if (oracle_knobs == 0 && args->top_k != kTopK) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "indexer: top_k is %lld; the model selects %lld tokens "
                     "(config.json index_topk)",
                     static_cast<long long>(args->top_k), static_cast<long long>(kTopK));
    }
    if (!(std::isfinite(args->softmax_scale) && args->softmax_scale > 0.0f) ||
        !(std::isfinite(args->head_scale) && args->head_scale > 0.0f)) {
        return failf(D41F_ERR_INVALID,
                     "indexer: scales (%g, %g) must both be positive and finite",
                     static_cast<double>(args->softmax_scale),
                     static_cast<double>(args->head_scale));
    }
    if (oracle_knobs == 0) {
        if (args->softmax_scale != D41F_INDEXER_SOFTMAX_SCALE) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "indexer: softmax_scale is %.9g; the model uses head_dim**-0.5 = %.9g",
                         static_cast<double>(args->softmax_scale),
                         static_cast<double>(D41F_INDEXER_SOFTMAX_SCALE));
        }
        if (args->head_scale != D41F_INDEXER_HEAD_SCALE) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "indexer: head_scale is %.9g; the model uses n_heads**-0.5 = %.9g",
                         static_cast<double>(args->head_scale),
                         static_cast<double>(D41F_INDEXER_HEAD_SCALE));
        }
    }

    const int64_t s_q = args->q->shape[0];
    const int64_t s_kv = args->k->shape[0];
    if (args->q_sf->shape[0] != s_q || args->weights->shape[0] != s_q ||
        args->cu_seq_len_k_start->shape[0] != s_q || args->cu_seq_len_k_end->shape[0] != s_q ||
        args->topk_indices->shape[0] != s_q ||
        (args->scores != nullptr && args->scores->shape[0] != s_q)) {
        return failf(D41F_ERR_SHAPE,
                     "indexer: token extents disagree (q %lld, q_sf %lld, weights %lld, start "
                     "%lld, end %lld, topk %lld, scores %lld)",
                     static_cast<long long>(s_q), static_cast<long long>(args->q_sf->shape[0]),
                     static_cast<long long>(args->weights->shape[0]),
                     static_cast<long long>(args->cu_seq_len_k_start->shape[0]),
                     static_cast<long long>(args->cu_seq_len_k_end->shape[0]),
                     static_cast<long long>(args->topk_indices->shape[0]),
                     static_cast<long long>(args->scores != nullptr ? args->scores->shape[0] : -1));
    }
    if (args->k_sf->shape[0] != s_kv) {
        return failf(D41F_ERR_SHAPE, "indexer: k_sf has %lld rows, k has %lld",
                     static_cast<long long>(args->k_sf->shape[0]),
                     static_cast<long long>(s_kv));
    }
    if (args->topk_indices->shape[1] != args->top_k) {
        return failf(D41F_ERR_SHAPE, "indexer: topk_indices.shape[1] is %lld, expected top_k %lld",
                     static_cast<long long>(args->topk_indices->shape[1]),
                     static_cast<long long>(args->top_k));
    }

    out->s_q = s_q;
    out->n_heads = kNumHeads;
    out->head_dim = kHeadDim;
    out->s_kv = s_kv;
    out->top_k = args->top_k;
    out->scores_stride = args->scores != nullptr ? args->scores->stride[0] : 0;
    out->topk_stride = args->topk_indices->stride[0];
    return D41F_OK;
}

extern "C" int32_t d41f_indexer_ref(const d41f_indexer_args *args, void *stream) {
    (void)stream;
    d41f_indexer_geometry geometry{};
    const int32_t status = d41f_int_indexer_validate(args, 1, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    return run_reference(args, geometry);
}

/* The production host entry's body: the gate at `oracle_knobs = 0` and the
 * reference arithmetic. The pure host build and a device build whose selection
 * translation unit is gated off both use it, so the two paths cannot drift. */
static int32_t run_indexer_host_entry(const d41f_indexer_args *args) {
    d41f_indexer_geometry geometry{};
    const int32_t status = d41f_int_indexer_validate(args, 0, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    return run_reference(args, geometry);
}

#if defined(D41F_INDEXER_DEVICE)

/* csrc/cuda/w6_indexer_cuda.cu is in this build: it defines `d41f_indexer` (the
 * two-kernel launcher) and `d41f_indexer_dispatch_kind`, and this file defines
 * the oracle and the shared gate only. Defining either here would put two bodies
 * of the same entry in one archive, and GNU ld resolves an archive member by the
 * first one that defines the symbol -- the ambiguity that ran the Engram oracle
 * on device buffers and killed the process with SIGSEGV
 * (csrc/cuda/w6_engram_cuda.cu:36-48). */

#elif defined(D41F_INDEXER_HOST_ORACLE)

/* The selection's device translation unit is gated off in this device build, and
 * the build script says so explicitly. The entry IS the host oracle: the Rust
 * driver stages this entry's operands to host before the call
 * (model40.rs `indexer_select_call`), while the pack's device kernel stays in
 * the archive for its own device-resident path. The refusal below is for a
 * device build with neither a compiled kernel nor this marker. */
int32_t d41f_indexer_dispatch_kind(void) { return 0; }

int32_t d41f_indexer(const d41f_indexer_args *args, void *stream) {
    (void)stream;
    return run_indexer_host_entry(args);
}

#elif defined(DS41F_WITH_CUDA_OPS) || defined(DS41F_WITH_VENDOR)

/* A device build with no compiled indexer kernel and no explicit oracle marker.
 * Refuse by name: the oracle dereferences device memory on the CPU, so falling
 * back to it would be a SIGSEGV rather than a return code. */
int32_t d41f_indexer_dispatch_kind(void) { return 0; }

int32_t d41f_indexer(const d41f_indexer_args *args, void *stream) {
    (void)args;
    (void)stream;
    return failf(D41F_ERR_BACKEND,
                 "d41f_indexer: this is a device build with no compiled indexer kernel "
                 "(csrc/cuda/w6_indexer_cuda.cu is absent, and the build did not select the "
                 "host oracle: it would read device memory on the CPU)");
}

#else

/* The host build: the entry IS the oracle, under the production gate. */
int32_t d41f_indexer_dispatch_kind(void) { return 0; }

int32_t d41f_indexer(const d41f_indexer_args *args, void *stream) {
    (void)stream;
    return run_indexer_host_entry(args);
}

#endif
