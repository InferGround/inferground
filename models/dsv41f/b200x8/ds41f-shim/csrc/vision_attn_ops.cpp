// vision_attn_ops.cpp - host reference for the vision tower's varlen
// non-causal attention.
//
// Contract: csrc/d41f_abi_vision_attn.h. Upstream call: `vit.py:107-122`
// (`flash_attn_varlen_func(..., softmax_scale=None, causal=False, num_splits=1)`
// as the tower calls it, no sliding window).
//
// This file is the **written definition** of what the entry computes. There is no
// upstream dump for this step (flash-attn-4 is not vendored, and the model-side
// dump does not carry a tap for this attention), so the device kernel in
// csrc/cuda/w5v_attn_cuda.cu is verified against this body and nothing else. The
// doc states the same: reference-verified, not dump-verified.
//
// What the fp64 body reproduces of the fused upstream kernel
// ---------------------------------------------------------
//   * the segmentation: `cu_seqlens` delimit the sequences; no query of a
//     sequence ever sees a key of another sequence (`vit.py:107-122` passes the
//     same `cu_seqlens` as cu_seqlens_q and cu_seqlens_k);
//   * the mask: dense and non-causal (`causal=False`), i.e. for query `i` the
//     accepted range is `[0, len)`; `causal=1` narrows it to `[0, i]` and exists
//     only so the causal negative can be expressed (the production entry pins
//     causal to 0);
//   * the scale is applied to the score before the max subtraction
//     (`softmax_scale=None` -> `head_dim ** -0.5` = 0.125);
//   * the softmax runs over the **whole** sequence in one pass: no tiling, no
//     online rescaling, no split-KV partial-max recombination
//     (`num_splits=1`), so the shape of the result is the dense softmax times V;
//   * the conversion points: q, k and v are read as bf16, everything between them
//     is fp64 here, and the single bf16 rounding is the output store. The device
//     kernel does the same with fp32 in between (that difference is the whole of
//     the parity tolerance, `parity_tolerance` in src/w5v_attn.rs);
//   * the heads are independent: 16 heads, and q, k, v all carry 16 heads
//     (`vit.py:96`, `:101-104`), i.e. no GQA and no cross-head mixing.
//
// What it does not reproduce, on purpose
// --------------------------------------
//   * the tensor-core MMA accumulation order and the online-softmax rescaling
//     order of the fused kernel. Both are implementation detail of a kernel that
//     does not exist in this tree; fixing an order here and in the device kernel
//     is what makes the bound derivable, and the bound is stated in the doc;
//   * fp32 accumulation: this body is fp64, so it is a *reference*, not a
//     simulation of the kernel. A reference that reproduced fp32 exactly would
//     have to share the kernel's reduction order and could no longer be written
//     independently in one screen of code;
//   * dropout (upstream `dropout_p=0.0`), attention bias, softcap, alibi, sink,
//     sliding window, paged KV, and split-KV: the tower passes none of them, and
//     the gate rejects the arguments that would ask for them.
//
// The gate is split in two, per the rule quoted in the header: the
// descriptor gate is shared with the CUDA launcher, and the packing-value gate
// (cu_seqlens monotonicity) is oracle-only because a launch must not read device
// buffers from the host.
//
// Every rejection happens before the first write.

#include "d41f_abi.h"
#include "d41f_abi_vision_attn.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int32_t kDtypeBF16 = D41F_DTYPE_BF16;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;

// The device path indexes a head slice as `row * stride0 + head * 64`, so a row
// must be at least 16 * 64 elements wide.
constexpr int64_t kMinRowStride = D41F_VISION_ATTN_NUM_HEADS * D41F_VISION_ATTN_HEAD_DIM;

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
        case D41F_DTYPE_F32:
            return "f32";
        case kDtypeBF16:
            return "bf16";
        case kDtypeI32:
            return "i32";
        default:
            return "other";
    }
}

// --- float conversions ----------------------------------------------------
// bf16_to_f32 is the same bit-level helper the other operator groups use.
// bf16_from_f64 rounds a double straight to bf16 with RNE, so the reference does
// not round through f32 first (a double rounding would move a result that sits
// within 2^-68 relative of a bf16 midpoint). The method: express the value on
// the bf16 grid (9 significand bits, or the 2^-133 subnormal step), round to the
// nearest grid point with `nearbyint` (RNE), then widen to f32, which is exact
// because the rounded value already lies on that grid.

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

uint16_t bf16_from_f64(double value) {
    if (value == 0.0 || !std::isfinite(value)) {
        // Both are exact: +-0 keeps its sign, inf stays inf, and bf16 has the
        // same exponent field as f32.
        return f32_to_bf16(static_cast<float>(value));
    }
    int exponent = 0;
    (void)std::frexp(value, &exponent);  // value = m * 2^exponent, 0.5 <= |m| < 1
    int quantum = exponent - 9;          // 1 + 8 significand bits => 9 kept bits
    if (quantum < -133) {
        quantum = -133;                  // bf16's smallest subnormal step
    }
    // |scaled| < 2^10, and `nearbyint` is exact there, so `result` is the nearest
    // bf16 grid point. The f32 cast below cannot round again.
    const double scaled = std::ldexp(value, -quantum);
    const double result = std::ldexp(std::nearbyint(scaled), quantum);
    return f32_to_bf16(static_cast<float>(result));
}

bool desc_ok(const d41f_tensor *tensor) {
    return tensor != nullptr && tensor->data != nullptr && tensor->ndim > 0 && tensor->ndim <= 4;
}

int32_t require_tensor(const d41f_tensor *tensor, const char *name, int32_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: %s is null", name);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: %s data is null", name);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "vision_attn_varlen: %s must be %d-D, got ndim %d", name, ndim,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "vision_attn_varlen: %s dtype %s is not %s", name,
                     dtype_name(tensor->dtype), dtype_name(dtype));
    }
    return D41F_OK;
}

// [total, num_heads, head_dim] with a dense head slice. Used for q, k, v and out,
// so a caller cannot hand one tensor a layout the kernel would read differently.
int32_t require_packed_rows(const d41f_tensor *tensor, const char *name, int64_t total,
                            int64_t *row_stride) {
    int32_t rc = require_tensor(tensor, name, 3, kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != total) {
        return failf(D41F_ERR_SHAPE,
                     "vision_attn_varlen: %s has %lld rows, the packed total is %lld", name,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(total));
    }
    if (tensor->shape[1] != D41F_VISION_ATTN_NUM_HEADS ||
        tensor->shape[2] != D41F_VISION_ATTN_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "vision_attn_varlen: %s is [%lld, %lld, %lld] but this entry is the vision "
                     "tower's [total, %d, %d] (vit.py:96,:101-104)",
                     name, static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]), D41F_VISION_ATTN_NUM_HEADS,
                     D41F_VISION_ATTN_HEAD_DIM);
    }
    if (tensor->stride[2] != 1 || tensor->stride[1] != D41F_VISION_ATTN_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE,
                     "vision_attn_varlen: %s head slice must be dense (stride[1] == %d, "
                     "stride[2] == 1), got strides [%lld, %lld, %lld]",
                     name, D41F_VISION_ATTN_HEAD_DIM, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->stride[2]));
    }
    if (tensor->stride[0] < kMinRowStride) {
        return failf(D41F_ERR_SHAPE,
                     "vision_attn_varlen: %s row stride %lld is below one row of %d x %d", name,
                     static_cast<long long>(tensor->stride[0]), D41F_VISION_ATTN_NUM_HEADS,
                     D41F_VISION_ATTN_HEAD_DIM);
    }
    *row_stride = tensor->stride[0];
    return D41F_OK;
}

// The fp64 body, shared by the production entry (in builds without CUDA
// operators) and by the oracle. `plan` is already validated.
int32_t run_reference(const d41f_vision_attn_varlen_args *args, const d41f_vision_attn_plan *plan) {
    const int64_t total = plan->total;
    const int64_t batch = plan->batch;
    const int32_t *cu = static_cast<const int32_t *>(args->cu_seqlens->data);
    const uint16_t *q = static_cast<const uint16_t *>(args->q->data);
    const uint16_t *k = static_cast<const uint16_t *>(args->k->data);
    const uint16_t *v = static_cast<const uint16_t *>(args->v->data);
    uint16_t *out = static_cast<uint16_t *>(args->out->data);
    const double scale = static_cast<double>(plan->softmax_scale);

    constexpr int64_t kHeads = D41F_VISION_ATTN_NUM_HEADS;
    constexpr int64_t kDim = D41F_VISION_ATTN_HEAD_DIM;

    std::vector<double> q_row(static_cast<size_t>(kDim));
    std::vector<double> v_row(static_cast<size_t>(kDim));
    std::vector<double> acc(static_cast<size_t>(kDim));
    std::vector<double> scores(static_cast<size_t>(total > 0 ? total : 1));

    for (int64_t seq = 0; seq < batch; ++seq) {
        const int64_t begin = cu[seq];
        const int64_t end = cu[seq + 1];
        const int64_t len = end - begin;
        for (int64_t head = 0; head < kHeads; ++head) {
            for (int64_t i = 0; i < len; ++i) {
                const int64_t row = begin + i;
                const int64_t offset = row * plan->q_row_stride + head * kDim;
                for (int64_t d = 0; d < kDim; ++d) {
                    q_row[static_cast<size_t>(d)] = static_cast<double>(bf16_to_f32(q[offset + d]));
                    acc[static_cast<size_t>(d)] = 0.0;
                }
                const int64_t hi = plan->causal ? (i + 1) : len;
                double peak = -std::numeric_limits<double>::infinity();
                for (int64_t j = 0; j < hi; ++j) {
                    const int64_t k_row = (begin + j) * plan->k_row_stride + head * kDim;
                    double dot = 0.0;
                    for (int64_t d = 0; d < kDim; ++d) {
                        dot = std::fma(q_row[static_cast<size_t>(d)],
                                       static_cast<double>(bf16_to_f32(k[k_row + d])), dot);
                    }
                    scores[static_cast<size_t>(j)] = dot;
                    if (dot > peak) {
                        peak = dot;
                    }
                }
                double denominator = 0.0;
                for (int64_t j = 0; j < hi; ++j) {
                    const double weight = std::exp(scale * (scores[static_cast<size_t>(j)] - peak));
                    denominator += weight;
                    const int64_t v_row_offset = (begin + j) * plan->v_row_stride + head * kDim;
                    for (int64_t d = 0; d < kDim; ++d) {
                        v_row[static_cast<size_t>(d)] =
                            static_cast<double>(bf16_to_f32(v[v_row_offset + d]));
                        acc[static_cast<size_t>(d)] =
                            std::fma(weight, v_row[static_cast<size_t>(d)],
                                     acc[static_cast<size_t>(d)]);
                    }
                }
                const int64_t out_offset = row * plan->out_row_stride + head * kDim;
                for (int64_t d = 0; d < kDim; ++d) {
                    out[out_offset + d] =
                        bf16_from_f64(acc[static_cast<size_t>(d)] / denominator);
                }
            }
        }
    }
    return D41F_OK;
}

}  // namespace

int32_t d41f_int_vision_attn_validate(const d41f_vision_attn_varlen_args *args,
                                      int32_t oracle_knobs, d41f_vision_attn_plan *plan) {
    if (plan == nullptr) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: plan is null");
    }
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: args is null");
    }
    *plan = d41f_vision_attn_plan{};

    // --- the tower's shape tuple first: a wrong geometry must be reported as a
    // --- geometry error, not as whatever descriptor check happens to fail next.
    if (args->num_heads != D41F_VISION_ATTN_NUM_HEADS ||
        args->head_dim != D41F_VISION_ATTN_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "vision_attn_varlen: (num_heads, head_dim) = (%d, %d) is not the vision "
                     "tower's (%d, %d): vit.py:96 sizes qkv as 3 * 1024 and vit.py:101-104 "
                     "reshapes it to [n, 16, 64]",
                     static_cast<int>(args->num_heads), static_cast<int>(args->head_dim),
                     D41F_VISION_ATTN_NUM_HEADS, D41F_VISION_ATTN_HEAD_DIM);
    }
    if (args->window_left != D41F_VISION_ATTN_WINDOW_NONE ||
        args->window_right != D41F_VISION_ATTN_WINDOW_NONE) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "vision_attn_varlen: window (%d, %d) is not (%d, %d); the tower attends "
                     "the whole sequence (no sliding window)",
                     static_cast<int>(args->window_left), static_cast<int>(args->window_right),
                     D41F_VISION_ATTN_WINDOW_NONE, D41F_VISION_ATTN_WINDOW_NONE);
    }
    if (args->num_splits != D41F_VISION_ATTN_NUM_SPLITS) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "vision_attn_varlen: num_splits %d is not %d (upstream value); a "
                     "split-KV would recombine partial softmaxes and change the reduction order",
                     static_cast<int>(args->num_splits), D41F_VISION_ATTN_NUM_SPLITS);
    }
    if (oracle_knobs == 0) {
        if (args->causal != 0) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "vision_attn_varlen: causal %d is not 0 (vit.py:116 passes "
                         "causal=False); the oracle accepts causal=1 so the negative can run",
                         static_cast<int>(args->causal));
        }
        if (!(args->softmax_scale == D41F_VISION_ATTN_SCALE)) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "vision_attn_varlen: softmax_scale %.9g is not 64^-0.5 = %.9g "
                         "(vit.py:115 passes softmax_scale=None, which flash-attn resolves to "
                         "head_dim ** -0.5)",
                         static_cast<double>(args->softmax_scale),
                         static_cast<double>(D41F_VISION_ATTN_SCALE));
        }
    } else {
        if (args->causal != 0 && args->causal != 1) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "vision_attn_varlen: causal %d is neither 0 nor 1",
                         static_cast<int>(args->causal));
        }
        if (!(args->softmax_scale > 0.0f) || !std::isfinite(args->softmax_scale)) {
            return failf(D41F_ERR_INVALID,
                         "vision_attn_varlen: softmax_scale %.9g is not a finite positive float",
                         static_cast<double>(args->softmax_scale));
        }
    }
    if (args->batch <= 0) {
        return failf(D41F_ERR_SHAPE, "vision_attn_varlen: batch %d is not positive",
                     static_cast<int>(args->batch));
    }

    // --- descriptors ------------------------------------------------------
    int32_t rc = require_tensor(args->cu_seqlens, "cu_seqlens", 1, kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t batch = args->batch;
    if (args->cu_seqlens->shape[0] != batch + 1) {
        return failf(D41F_ERR_SHAPE,
                     "vision_attn_varlen: cu_seqlens has %lld entries, batch %lld needs %lld",
                     static_cast<long long>(args->cu_seqlens->shape[0]),
                     static_cast<long long>(batch), static_cast<long long>(batch + 1));
    }
    if (args->cu_seqlens->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "vision_attn_varlen: cu_seqlens stride[0] must be 1, got %lld",
                     static_cast<long long>(args->cu_seqlens->stride[0]));
    }
    if (!desc_ok(args->q) || !desc_ok(args->k) || !desc_ok(args->v)) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: q, k and v must all be present");
    }
    const int64_t total = args->q->shape[0];
    if (total <= 0) {
        return failf(D41F_ERR_SHAPE, "vision_attn_varlen: q has %lld rows",
                     static_cast<long long>(total));
    }
    rc = require_packed_rows(args->q, "q", total, &plan->q_row_stride);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_packed_rows(args->k, "k", total, &plan->k_row_stride);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_packed_rows(args->v, "v", total, &plan->v_row_stride);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_packed_rows(args->out, "out", total, &plan->out_row_stride);
    if (rc != D41F_OK) {
        return rc;
    }

    plan->batch = batch;
    plan->total = total;
    plan->causal = args->causal;
    plan->softmax_scale = args->softmax_scale;
    return D41F_OK;
}

int32_t d41f_int_vision_attn_check_packing(const d41f_vision_attn_varlen_args *args,
                                           const d41f_vision_attn_plan *plan) {
    if (args == nullptr || plan == nullptr) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: check_packing needs args and plan");
    }
    const int32_t *cu = static_cast<const int32_t *>(args->cu_seqlens->data);
    if (cu[0] != 0) {
        return failf(D41F_ERR_INVALID, "vision_attn_varlen: cu_seqlens[0] is %d, not 0",
                     static_cast<int>(cu[0]));
    }
    for (int64_t seq = 0; seq < plan->batch; ++seq) {
        if (cu[seq + 1] < cu[seq]) {
            return failf(D41F_ERR_INVALID,
                         "vision_attn_varlen: cu_seqlens decreases at %lld: %d -> %d",
                         static_cast<long long>(seq), static_cast<int>(cu[seq]),
                         static_cast<int>(cu[seq + 1]));
        }
        const int64_t len = static_cast<int64_t>(cu[seq + 1]) - static_cast<int64_t>(cu[seq]);
        if (len > D41F_VISION_ATTN_MAX_SEQ) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "vision_attn_varlen: sequence %lld is %lld patches, above the %d this "
                         "entry accepts",
                         static_cast<long long>(seq), static_cast<long long>(len),
                         D41F_VISION_ATTN_MAX_SEQ);
        }
    }
    if (static_cast<int64_t>(cu[plan->batch]) != plan->total) {
        return failf(D41F_ERR_INVALID,
                     "vision_attn_varlen: cu_seqlens[batch] is %d but the packed total is %lld",
                     static_cast<int>(cu[plan->batch]),
                     static_cast<long long>(plan->total));
    }
    return D41F_OK;
}

int32_t d41f_vision_attn_varlen_ref(const d41f_vision_attn_varlen_args *args, void *stream) {
    (void)stream;
    d41f_vision_attn_plan plan{};
    int32_t rc = d41f_int_vision_attn_validate(args, 1, &plan);
    if (rc == D41F_OK) {
        rc = d41f_int_vision_attn_check_packing(args, &plan);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    return run_reference(args, &plan);
}

/* Weak fallback for the dispatching entry, the same convention as
 * csrc/d41f_kvnorm_ops.cpp: without DS41F_WITH_CUDA_OPS=1 (and therefore without
 * csrc/cuda/w5v_attn_cuda.cu) the entry *is* the fp64 host path, so a build
 * without CUDA operators can never silently run half a device path.
 *
 * Note that the fallback keeps the **production** gate (oracle_knobs = 0), so the
 * causal=1 and scale=1/64 negatives are rejected identically in both builds; the
 * relaxed gate belongs to the oracle alone. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_vision_attn_varlen(const d41f_vision_attn_varlen_args *args,
                                                void *stream) {
    (void)stream;
    d41f_vision_attn_plan plan{};
    int32_t rc = d41f_int_vision_attn_validate(args, 0, &plan);
    if (rc == D41F_OK) {
        rc = d41f_int_vision_attn_check_packing(args, &plan);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    return run_reference(args, &plan);
}

/* Present so a reference to the probe links in a build without CUDA operators;
 * the CUDA translation unit's strong definition returns 1 instead. */
D41F_WEAK_ORACLE int32_t d41f_vision_attn_varlen_device_active(void) { return 0; }
