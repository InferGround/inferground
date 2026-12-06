// w4c_sampling_ops.cpp - host reference for the "sampling" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   sampler.py  prepare_verification_metadata_tl(num_steps)
//                 -> d41f_sampler_prepare_verification_metadata
//               expand_sampling_params_tl()
//                 -> d41f_sampler_expand_sampling_params
//               map_lookup_tl(force_topk, mode, value_dtype)
//                 -> d41f_sampler_map_lookup
//               remap_draft_topk_tl(force_topk, vocab_size)
//                 -> d41f_sampler_remap_draft_topk
//               get_accept_result_tl(has_golden)
//                 -> d41f_sampler_get_accept_result
//               finalize_verification_tl(has_sum_smaller_probs, has_confidence,
//                                        num_steps, num_stop_tokens)
//                 -> d41f_sampler_finalize_verification
//
// Contract: csrc/d41f_abi_w4c_sampling.h (read it first; it carries the
// exact-vs-order-dependent boundary and every place where the Python `_ref`
// wrapper and the kernel disagree). These bodies reproduce the TileLang kernels
// expression for expression, so a parity harness can compare them on any host.
//
// CUDA takeover:
//   prepare_verification_metadata -> sampler.py::_prepare_verification_metadata,
//     grid req_cnt, 32 threads, one `T.Parallel(32)` tile per 32 steps.
//   expand_sampling_params -> sampler.py::_expand_sampling_params, grid
//     ceildiv(total_q, 64), 64 threads, one row per lane.
//   map_lookup -> sampler.py::_map_lookup, grid total_q (BY_KEY, 256 threads) or
//     ceildiv(total_q, 32) (BY_INDEX, 32 threads); BY_KEY stages the key row in
//     4 * 256 wide fragments and lets every matching lane store.
//   remap_draft_topk -> sampler.py::_remap_draft_topk, grid total_q, 256
//     threads, a 25856 / 44032 element shared `pool` swept over
//     [0, vocab_size) in `T.serial(0, vocab_size, pool_size)` chunks; per chunk
//     the pool is -inf-initialised, scattered from the draft row, then gathered.
//   get_accept_result -> sampler.py::_get_accept_result, grid
//     ceildiv(total_q, 32), 32 threads, the serial `while alive and prev < row`
//     prefix scan.
//   finalize_verification -> sampler.py::_finalize_verification, launch 1 is
//     grid 1 x 32 threads (`T.clear` of the two counters, thread 0 zeroes the
//     confidence scalar), launch 2 is grid ceildiv(total_q, 1) x 128 threads
//     (one row per CTA; lane 0 owns the scalar payload and the atomic counters,
//     all 128 lanes split the top-k tile of 512).
//
// Every check runs before the first write, so a rejected call leaves every
// output byte untouched. Value-dependent rejections (out-of-range indices,
// non-boolean masks, metadata that does not tile `total_q`) are all part of that
// check pass; no expression below can fail after a store.
//
// Dispatch: each body is exported as d41f_<op>_ref (the oracle, always compiled)
// and the dispatching name d41f_<op> is a WEAK alias of it (see the bottom of the
// file). csrc/cuda/w4c_sampling_cuda.cu gives d41f_<op> a strong definition under
// DS41F_WITH_CUDA_OPS=1, so the linker drops the weak alias and a call either
// reaches a compiled kernel or returns D41F_ERR_UNSUPPORTED naming the argument
// tuple. The switch is link-time; there is no runtime fallback.

#include "d41f_abi.h"
#include "d41f_abi_w4c_sampling.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;

constexpr float kNegInf = -INFINITY;
// tilelang_ops/common.py::DRAFT_POS_HASH_MUL.
constexpr uint32_t kDraftPosHashMul = 10000019u;
// The upstream wrapper asserts force_topk <= 16384 on CUDA.
constexpr int32_t kMaxForceTopk = 16384;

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
        case kDtypeI32:
            return "i32";
        case kDtypeU8:
            return "u8";
        default:
            return "other";
    }
}

// Non-null, well formed, every extent positive and every stride non-negative.
int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        return failf(D41F_ERR_INVALID, "%s: ndim %d out of range", role,
                     static_cast<int>(tensor->ndim));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld", role, static_cast<int>(axis),
                         static_cast<long long>(tensor->shape[axis]));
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

int32_t require_dtype(const d41f_tensor *tensor, const char *role, int32_t code) {
    if (tensor->dtype != code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name(code), static_cast<int>(code));
    }
    return D41F_OK;
}

int32_t require_1d(const d41f_tensor *tensor, const char *role, int32_t code, int64_t len) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, code);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "%s: expected 1-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != len) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(len));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: 1-D tensor must be contiguous, stride[0] is %lld",
                     role, static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

// u64 payload described as an 8-byte u8 view (the dflash convention).
int32_t require_u64_view(const d41f_tensor *tensor, const char *role, int64_t len) {
    return require_1d(tensor, role, kDtypeU8, len * 8);
}

// Strided 2-D tensor with a dense last axis; the row stride is used verbatim.
int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t code, int64_t rows,
                       int64_t cols) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, code);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: expected 2-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        return failf(D41F_ERR_SHAPE, "%s: shape is [%lld, %lld], expected [%lld, %lld]", role,
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]), static_cast<long long>(rows),
                     static_cast<long long>(cols));
    }
    if (tensor->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: last axis must be dense, stride[1] is %lld", role,
                     static_cast<long long>(tensor->stride[1]));
    }
    if (tensor->stride[0] < cols) {
        return failf(D41F_ERR_SHAPE, "%s: stride[0] %lld is smaller than the row width %lld", role,
                     static_cast<long long>(tensor->stride[0]), static_cast<long long>(cols));
    }
    return D41F_OK;
}

// A `T.bool` tensor: dtype 6 with values exactly 0 or 1.
int32_t require_mask_1d(const d41f_tensor *tensor, const char *role, int64_t len) {
    int32_t rc = require_1d(tensor, role, kDtypeU8, len);
    if (rc != D41F_OK) {
        return rc;
    }
    const uint8_t *mask = static_cast<const uint8_t *>(tensor->data);
    for (int64_t i = 0; i < len; ++i) {
        if (mask[i] > 1) {
            return failf(D41F_ERR_INVALID, "%s[%lld] is %u, expected 0 or 1", role,
                         static_cast<long long>(i), static_cast<unsigned>(mask[i]));
        }
    }
    return D41F_OK;
}

int32_t require_flag(int32_t value, const char *role) {
    if (value != 0 && value != 1) {
        return failf(D41F_ERR_INVALID, "%s must be 0 or 1, got %d", role, static_cast<int>(value));
    }
    return D41F_OK;
}

// row_to_req[row] must address a request; the kernels use it as an index.
int32_t require_row_to_req(const d41f_tensor *row_to_req, int64_t total_q, int64_t req_cnt) {
    const int32_t *rows = static_cast<const int32_t *>(row_to_req->data);
    for (int64_t row = 0; row < total_q; ++row) {
        if (rows[row] < 0 || rows[row] >= req_cnt) {
            return failf(D41F_ERR_INVALID, "row_to_req[%lld] = %d is outside [0, %lld)",
                         static_cast<long long>(row), static_cast<int>(rows[row]),
                         static_cast<long long>(req_cnt));
        }
    }
    return D41F_OK;
}

// ftp[req] must be the first packed row of request `req` (0 <= ftp <= total_q).
int32_t require_ftp(const d41f_tensor *ftp, int64_t req_cnt, int64_t total_q) {
    const int32_t *first = static_cast<const int32_t *>(ftp->data);
    for (int64_t req = 0; req < req_cnt; ++req) {
        if (first[req] < 0 || first[req] > total_q) {
            return failf(D41F_ERR_INVALID, "ftp[%lld] = %d is outside [0, %lld]",
                         static_cast<long long>(req), static_cast<int>(first[req]),
                         static_cast<long long>(total_q));
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

// ------------------------------------------------- prepare_verification_metadata ---

int32_t d41f_sampler_prepare_verification_metadata_ref(const d41f_tensor *ftp,
                                                   const d41f_tensor *seqlen_q,
                                                   d41f_tensor *row_to_req,
                                                   d41f_tensor *local_step,
                                                   d41f_tensor *is_verify, void *stream) {
    (void)stream;

    int32_t rc = require_1d(ftp, "ftp", kDtypeI32, ftp == nullptr ? 0 : ftp->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t req_cnt = ftp->shape[0];
    rc = require_1d(seqlen_q, "seqlen_q", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_desc(row_to_req, "row_to_req");
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = row_to_req->shape[0];
    rc = require_1d(row_to_req, "row_to_req", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(local_step, "local_step", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(is_verify, "is_verify", kDtypeU8, total_q);
    if (rc != D41F_OK) {
        return rc;
    }

    // The metadata has to tile [0, total_q): ftp[0] == 0 and every request starts
    // where the previous one ended. Anything else leaves output rows unwritten.
    const int32_t *first = static_cast<const int32_t *>(ftp->data);
    const int32_t *lengths = static_cast<const int32_t *>(seqlen_q->data);
    int64_t cursor = 0;
    for (int64_t req = 0; req < req_cnt; ++req) {
        if (lengths[req] < 0) {
            return failf(D41F_ERR_INVALID, "seqlen_q[%lld] = %d must be >= 0",
                         static_cast<long long>(req), static_cast<int>(lengths[req]));
        }
        if (static_cast<int64_t>(first[req]) != cursor) {
            return failf(D41F_ERR_INVALID,
                         "ftp[%lld] = %d does not follow the packed layout (expected %lld)",
                         static_cast<long long>(req), static_cast<int>(first[req]),
                         static_cast<long long>(cursor));
        }
        cursor += lengths[req];
        if (cursor > total_q) {
            return failf(D41F_ERR_SHAPE,
                         "seqlen_q[%lld] overruns total_q = %lld (request %lld ends at %lld)",
                         static_cast<long long>(req), static_cast<long long>(total_q),
                         static_cast<long long>(req), static_cast<long long>(cursor));
        }
    }
    if (cursor != total_q) {
        return failf(D41F_ERR_SHAPE,
                     "seqlen_q sums to %lld rows but total_q is %lld (the metadata must tile it)",
                     static_cast<long long>(cursor), static_cast<long long>(total_q));
    }

    int32_t *rows = static_cast<int32_t *>(row_to_req->data);
    int32_t *steps = static_cast<int32_t *>(local_step->data);
    uint8_t *masks = static_cast<uint8_t *>(is_verify->data);
    for (int64_t req = 0; req < req_cnt; ++req) {
        const int64_t length = lengths[req];
        for (int64_t step = 0; step < length; ++step) {
            const int64_t row = static_cast<int64_t>(first[req]) + step;
            rows[row] = static_cast<int32_t>(req);
            steps[row] = static_cast<int32_t>(step);
            masks[row] = step + 1 < length ? 1 : 0;
        }
    }
    return D41F_OK;
}

// ---------------------------------------------------- expand_sampling_params ---

int32_t d41f_sampler_expand_sampling_params_ref(const d41f_tensor *temperatures,
                                            const d41f_tensor *top_ps,
                                            const d41f_tensor *top_ks,
                                            const d41f_tensor *sample_positions,
                                            const d41f_tensor *seq_seeds,
                                            const d41f_tensor *row_to_req,
                                            const d41f_tensor *local_step,
                                            d41f_tensor *temperatures_q,
                                            d41f_tensor *top_ps_q, d41f_tensor *top_ks_q,
                                            d41f_tensor *sample_positions_q,
                                            d41f_tensor *seq_seeds_q, void *stream) {
    (void)stream;

    int32_t rc = require_1d(temperatures, "temperatures", kDtypeF32,
                            temperatures == nullptr ? 0 : temperatures->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t req_cnt = temperatures->shape[0];
    rc = require_1d(top_ps, "top_ps", kDtypeF32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(top_ks, "top_ks", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(sample_positions, "sample_positions", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_u64_view(seq_seeds, "seq_seeds", req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_desc(row_to_req, "row_to_req");
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = row_to_req->shape[0];
    rc = require_1d(row_to_req, "row_to_req", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(local_step, "local_step", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(temperatures_q, "temperatures_q", kDtypeF32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(top_ps_q, "top_ps_q", kDtypeF32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(top_ks_q, "top_ks_q", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(sample_positions_q, "sample_positions_q", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_u64_view(seq_seeds_q, "seq_seeds_q", total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_row_to_req(row_to_req, total_q, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }

    const float *temps = static_cast<const float *>(temperatures->data);
    const float *probs = static_cast<const float *>(top_ps->data);
    const int32_t *ks = static_cast<const int32_t *>(top_ks->data);
    const int32_t *positions = static_cast<const int32_t *>(sample_positions->data);
    const uint64_t *seeds = static_cast<const uint64_t *>(seq_seeds->data);
    const int32_t *rows = static_cast<const int32_t *>(row_to_req->data);
    const int32_t *steps = static_cast<const int32_t *>(local_step->data);
    float *temps_q = static_cast<float *>(temperatures_q->data);
    float *probs_q = static_cast<float *>(top_ps_q->data);
    int32_t *ks_q = static_cast<int32_t *>(top_ks_q->data);
    int32_t *positions_q = static_cast<int32_t *>(sample_positions_q->data);
    uint64_t *seeds_q = reinterpret_cast<uint64_t *>(seq_seeds_q->data);

    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t req = rows[row];
        temps_q[row] = temps[req];
        probs_q[row] = probs[req];
        ks_q[row] = ks[req];
        // i32 two's complement, exactly like the device: do it in u32 so the
        // overflow is defined in C++ as well.
        const uint32_t hashed = static_cast<uint32_t>(steps[row]) * kDraftPosHashMul;
        positions_q[row] = static_cast<int32_t>(static_cast<uint32_t>(positions[req]) + hashed);
        seeds_q[row] = seeds[req];
    }
    return D41F_OK;
}

// --------------------------------------------------------------- map_lookup ---

int32_t d41f_sampler_map_lookup_ref(const d41f_tensor *key, const d41f_tensor *value,
                                const d41f_tensor *query, d41f_tensor *out,
                                int32_t force_topk, int32_t mode, int32_t value_dtype,
                                void *stream) {
    (void)stream;

    if (mode != D41F_SAMPLER_MAP_BY_INDEX && mode != D41F_SAMPLER_MAP_BY_KEY) {
        return failf(D41F_ERR_INVALID, "map_lookup: mode %d is not BY_INDEX (0) or BY_KEY (1)",
                     static_cast<int>(mode));
    }
    if (force_topk < 1 || force_topk > kMaxForceTopk) {
        return failf(D41F_ERR_INVALID, "map_lookup: force_topk must be in [1, %d], got %d",
                     static_cast<int>(kMaxForceTopk), static_cast<int>(force_topk));
    }
    if (value_dtype != kDtypeF32 && value_dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "map_lookup: value_dtype %d is not f32 (%d) or i32 (%d)",
                     static_cast<int>(value_dtype), static_cast<int>(kDtypeF32),
                     static_cast<int>(kDtypeI32));
    }
    int32_t rc = require_desc(value, "value");
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t rows = value->shape[0];
    rc = require_matrix(value, "value", value_dtype, rows, force_topk);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_desc(out, "out");
    if (rc != D41F_OK) {
        return rc;
    }
    if (out->dtype != value_dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "map_lookup: out dtype %d is not value_dtype %d",
                     static_cast<int>(out->dtype), static_cast<int>(value_dtype));
    }
    rc = require_matrix(out, "out", value_dtype, rows, 1);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_matrix(query, "query", kDtypeI32, rows, 1);
    if (rc != D41F_OK) {
        return rc;
    }
    if (mode == D41F_SAMPLER_MAP_BY_KEY) {
        if (value_dtype != kDtypeF32) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "map_lookup: BY_KEY needs floating-point values (upstream assertion), "
                         "value_dtype is %d",
                         static_cast<int>(value_dtype));
        }
        rc = require_matrix(key, "key", kDtypeI32, rows, force_topk);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    const int32_t *queries = static_cast<const int32_t *>(query->data);
    const int64_t query_stride = query->stride[0];
    const int64_t out_stride = out->stride[0];

    if (mode == D41F_SAMPLER_MAP_BY_INDEX) {
        const int64_t value_stride = value->stride[0];
        if (value_dtype == kDtypeF32) {
            const float *values = static_cast<const float *>(value->data);
            float *destination = static_cast<float *>(out->data);
            for (int64_t row = 0; row < rows; ++row) {
                const int32_t col = queries[row * query_stride];
                destination[row * out_stride] =
                    (col >= 0 && col < force_topk) ? values[row * value_stride + col] : kNegInf;
            }
        } else {
            const int32_t *values = static_cast<const int32_t *>(value->data);
            int32_t *destination = static_cast<int32_t *>(out->data);
            for (int64_t row = 0; row < rows; ++row) {
                const int32_t col = queries[row * query_stride];
                destination[row * out_stride] =
                    (col >= 0 && col < force_topk) ? values[row * value_stride + col] : -1;
            }
        }
        return D41F_OK;
    }

    const int32_t *keys = static_cast<const int32_t *>(key->data);
    const int64_t key_stride = key->stride[0];
    const int64_t value_stride = value->stride[0];
    const float *values = static_cast<const float *>(value->data);
    float *destination = static_cast<float *>(out->data);
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t wanted = queries[row * query_stride];
        bool found = false;
        float best = kNegInf;
        for (int32_t col = 0; col < force_topk; ++col) {
            if (keys[row * key_stride + col] != wanted) {
                continue;
            }
            const float candidate = values[row * value_stride + col];
            // torch.max propagates NaN, so any NaN among the matches wins.
            if (!found || std::isnan(candidate) ||
                (!std::isnan(best) && candidate > best)) {
                best = candidate;
            }
            found = true;
        }
        destination[row * out_stride] = found ? best : kNegInf;
    }
    return D41F_OK;
}

// -------------------------------------------------------- remap_draft_topk ---

int32_t d41f_sampler_remap_draft_topk_ref(const d41f_tensor *draft_topk_index,
                                      const d41f_tensor *draft_topk_logprobs,
                                      const d41f_tensor *draft_token_ids_pool,
                                      const d41f_tensor *target_topk_index,
                                      const d41f_tensor *read_rows,
                                      d41f_tensor *aligned_logprobs,
                                      d41f_tensor *draft_local_ids, d41f_tensor *identity_rows,
                                      int32_t force_topk, int32_t vocab_size, void *stream) {
    (void)stream;

    if (force_topk < 1 || force_topk > kMaxForceTopk) {
        return failf(D41F_ERR_INVALID, "remap_draft_topk: force_topk must be in [1, %d], got %d",
                     static_cast<int>(kMaxForceTopk), static_cast<int>(force_topk));
    }
    if (vocab_size < 1) {
        return failf(D41F_ERR_INVALID, "remap_draft_topk: vocab_size must be >= 1, got %d",
                     static_cast<int>(vocab_size));
    }
    int32_t rc = require_desc(draft_topk_index, "draft_topk_index");
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t pool_rows = draft_topk_index->shape[0];
    rc = require_matrix(draft_topk_index, "draft_topk_index", kDtypeI32, pool_rows, force_topk);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_matrix(draft_topk_logprobs, "draft_topk_logprobs", kDtypeF32, pool_rows,
                        force_topk);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(draft_token_ids_pool, "draft_token_ids_pool", kDtypeI32, pool_rows);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_desc(target_topk_index, "target_topk_index");
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = target_topk_index->shape[0];
    rc = require_matrix(target_topk_index, "target_topk_index", kDtypeI32, total_q, force_topk);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(read_rows, "read_rows", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_matrix(aligned_logprobs, "aligned_logprobs", kDtypeF32, total_q, force_topk);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(draft_local_ids, "draft_local_ids", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(identity_rows, "identity_rows", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *pool_ids = static_cast<const int32_t *>(draft_token_ids_pool->data);
    const int32_t *sources = static_cast<const int32_t *>(read_rows->data);
    const int32_t *draft_index = static_cast<const int32_t *>(draft_topk_index->data);
    const int64_t draft_index_stride = draft_topk_index->stride[0];
    const float *draft_values = static_cast<const float *>(draft_topk_logprobs->data);
    const int64_t draft_value_stride = draft_topk_logprobs->stride[0];
    const int32_t *targets = static_cast<const int32_t *>(target_topk_index->data);
    const int64_t target_stride = target_topk_index->stride[0];

    // Every referenced index has to be a column of the pool: upstream leaves a
    // target index outside [0, vocab_size) unwritten (torch.empty) and the
    // reference wrapper's gather/scatter raise, so the port rejects instead of
    // emitting undefined bytes.
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t source = sources[row];
        if (source < 0 || source >= pool_rows) {
            return failf(D41F_ERR_INVALID, "remap_draft_topk: read_rows[%lld] = %d is outside "
                                           "[0, %lld)",
                         static_cast<long long>(row), static_cast<int>(source),
                         static_cast<long long>(pool_rows));
        }
        for (int32_t col = 0; col < force_topk; ++col) {
            const int32_t draft_col = draft_index[source * draft_index_stride + col];
            if (draft_col < 0 || draft_col >= vocab_size) {
                return failf(D41F_ERR_INVALID,
                             "remap_draft_topk: draft_topk_index[%d, %d] = %d is outside "
                             "[0, %d)",
                             static_cast<int>(source), static_cast<int>(col),
                             static_cast<int>(draft_col), static_cast<int>(vocab_size));
            }
            const int32_t target_col = targets[row * target_stride + col];
            if (target_col < 0 || target_col >= vocab_size) {
                return failf(D41F_ERR_INVALID,
                             "remap_draft_topk: target_topk_index[%lld, %d] = %d is outside "
                             "[0, %d)",
                             static_cast<long long>(row), static_cast<int>(col),
                             static_cast<int>(target_col), static_cast<int>(vocab_size));
            }
        }
    }

    // Dense pool, generation-stamped so a row only pays for its own columns.
    std::vector<int32_t> stamp(static_cast<size_t>(vocab_size), -1);
    std::vector<float> pooled(static_cast<size_t>(vocab_size), kNegInf);
    float *aligned = static_cast<float *>(aligned_logprobs->data);
    const int64_t aligned_stride = aligned_logprobs->stride[0];
    int32_t *local_ids = static_cast<int32_t *>(draft_local_ids->data);
    int32_t *identities = static_cast<int32_t *>(identity_rows->data);

    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t source = sources[row];
        const int32_t draft = pool_ids[source];
        identities[row] = static_cast<int32_t>(row);
        // Lowest matching column, matching remap_draft_topk_ref's argmax of the
        // match mask. Duplicates are an upstream race.
        local_ids[row] = -1;
        for (int32_t col = 0; col < force_topk; ++col) {
            if (static_cast<uint32_t>(targets[row * target_stride + col]) ==
                static_cast<uint32_t>(draft)) {
                local_ids[row] = col;
                break;
            }
        }
        // The kernel's shared pool: -inf everywhere, then the draft scatter.
        for (int32_t col = 0; col < force_topk; ++col) {
            const int32_t draft_col = draft_index[source * draft_index_stride + col];
            if (stamp[static_cast<size_t>(draft_col)] == static_cast<int32_t>(row)) {
                continue;  // first (lowest) draft column wins
            }
            stamp[static_cast<size_t>(draft_col)] = static_cast<int32_t>(row);
            pooled[static_cast<size_t>(draft_col)] =
                draft_values[source * draft_value_stride + col];
        }
        for (int32_t col = 0; col < force_topk; ++col) {
            const int32_t target_col = targets[row * target_stride + col];
            aligned[row * aligned_stride + col] = stamp[static_cast<size_t>(target_col)] ==
                                                          static_cast<int32_t>(row)
                                                      ? pooled[static_cast<size_t>(target_col)]
                                                      : kNegInf;
        }
    }
    return D41F_OK;
}

// ------------------------------------------------------- get_accept_result ---

int32_t d41f_sampler_get_accept_result_ref(const d41f_tensor *raw_accept, const d41f_tensor *golden,
                                       const d41f_tensor *draft_token_ids_pool,
                                       const d41f_tensor *read_rows,
                                       const d41f_tensor *candidate_token_ids,
                                       const d41f_tensor *is_verify, const d41f_tensor *ftp,
                                       const d41f_tensor *row_to_req, d41f_tensor *token_ids_out,
                                       d41f_tensor *accept_out, d41f_tensor *is_final_out,
                                       int32_t has_golden, void *stream) {
    (void)stream;

    int32_t rc = require_flag(has_golden, "get_accept_result: has_golden");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_mask_1d(raw_accept, "raw_accept", raw_accept == nullptr ? 0 : raw_accept->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = raw_accept->shape[0];
    rc = require_1d(candidate_token_ids, "candidate_token_ids", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_mask_1d(is_verify, "is_verify", total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(ftp, "ftp", kDtypeI32, ftp == nullptr ? 0 : ftp->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t req_cnt = ftp->shape[0];
    rc = require_1d(row_to_req, "row_to_req", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(token_ids_out, "token_ids_out", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(accept_out, "accept_out", kDtypeU8, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(is_final_out, "is_final_out", kDtypeU8, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_ftp(ftp, req_cnt, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_row_to_req(row_to_req, total_q, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }

    const uint8_t *raw = static_cast<const uint8_t *>(raw_accept->data);
    const uint8_t *verify = static_cast<const uint8_t *>(is_verify->data);
    const int32_t *candidates = static_cast<const int32_t *>(candidate_token_ids->data);
    const int32_t *first = static_cast<const int32_t *>(ftp->data);
    const int32_t *rows = static_cast<const int32_t *>(row_to_req->data);

    const int32_t *golden_values = nullptr;
    const int32_t *pool_ids = nullptr;
    const int32_t *sources = nullptr;
    int64_t pool_rows = 0;
    if (has_golden != 0) {
        if (golden == nullptr) {
            return failf(D41F_ERR_INVALID, "get_accept_result: has_golden is 1 but golden is null");
        }
        rc = require_1d(golden, "golden", kDtypeI32, total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(draft_token_ids_pool, "draft_token_ids_pool", kDtypeI32,
                        draft_token_ids_pool == nullptr ? 0 : draft_token_ids_pool->shape[0]);
        if (rc != D41F_OK) {
            return rc;
        }
        pool_rows = draft_token_ids_pool->shape[0];
        rc = require_1d(read_rows, "read_rows", kDtypeI32, total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        golden_values = static_cast<const int32_t *>(golden->data);
        pool_ids = static_cast<const int32_t *>(draft_token_ids_pool->data);
        sources = static_cast<const int32_t *>(read_rows->data);
        for (int64_t row = 0; row < total_q; ++row) {
            if (sources[row] < 0 || sources[row] >= pool_rows) {
                return failf(D41F_ERR_INVALID,
                             "get_accept_result: read_rows[%lld] = %d is outside [0, %lld)",
                             static_cast<long long>(row), static_cast<int>(sources[row]),
                             static_cast<long long>(pool_rows));
            }
        }
    }

    // A row must not precede its request's first row: the kernel's `while` scan
    // then does nothing while get_accept_result_ref's prefix equality does not,
    // so the two disagree and the metadata is malformed.
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t start = first[rows[row]];
        if (static_cast<int64_t>(start) > row) {
            return failf(D41F_ERR_INVALID,
                         "get_accept_result: row %lld precedes ftp[row_to_req[%lld]] = %d",
                         static_cast<long long>(row), static_cast<long long>(row),
                         static_cast<int>(start));
        }
    }

    std::vector<uint8_t> effective(static_cast<size_t>(total_q));
    std::vector<int32_t> tokens(static_cast<size_t>(total_q));
    for (int64_t row = 0; row < total_q; ++row) {
        const bool overridden = has_golden != 0 && golden_values[row] != -1;
        effective[static_cast<size_t>(row)] =
            overridden ? static_cast<uint8_t>(golden_values[row] == pool_ids[sources[row]] ? 1 : 0)
                       : raw[row];
        tokens[static_cast<size_t>(row)] = overridden ? golden_values[row] : candidates[row];
    }

    int32_t *token_out = static_cast<int32_t *>(token_ids_out->data);
    uint8_t *accept_masks = static_cast<uint8_t *>(accept_out->data);
    uint8_t *final_masks = static_cast<uint8_t *>(is_final_out->data);
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t req = rows[row];
        bool alive = true;
        for (int64_t prev = first[req]; prev < row; ++prev) {
            if (verify[prev] == 0 || effective[static_cast<size_t>(prev)] == 0) {
                alive = false;
                break;
            }
        }
        const bool accepted = effective[static_cast<size_t>(row)] != 0;
        token_out[row] = tokens[static_cast<size_t>(row)];
        accept_masks[row] = alive && verify[row] != 0 && accepted ? 1 : 0;
        final_masks[row] = alive && (verify[row] == 0 || !accepted) ? 1 : 0;
    }
    return D41F_OK;
}

// --------------------------------------------------- finalize_verification ---

int32_t d41f_sampler_finalize_verification_ref(const d41f_sampler_finalize_verification_args *args,
                                           void *stream) {
    (void)stream;

    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "finalize_verification: args is null");
    }
    const uint32_t known_flags = D41F_SAMPLER_FINALIZE_HAS_SUM_SMALLER_PROBS |
                                 D41F_SAMPLER_FINALIZE_HAS_CONFIDENCE;
    if ((args->flags & ~known_flags) != 0) {
        return failf(D41F_ERR_INVALID, "finalize_verification: flags 0x%x has unknown bits (mask 0x%x)",
                     static_cast<unsigned>(args->flags), static_cast<unsigned>(known_flags));
    }
    const bool has_sum =
        (args->flags & D41F_SAMPLER_FINALIZE_HAS_SUM_SMALLER_PROBS) != 0;
    const bool has_confidence = (args->flags & D41F_SAMPLER_FINALIZE_HAS_CONFIDENCE) != 0;
    if (args->num_steps < 1) {
        return failf(D41F_ERR_INVALID,
                     "finalize_verification: num_steps must be >= 1, got %d",
                     static_cast<int>(args->num_steps));
    }
    if (args->num_stop_tokens < 0) {
        return failf(D41F_ERR_INVALID,
                     "finalize_verification: num_stop_tokens must be >= 0, got %d",
                     static_cast<int>(args->num_stop_tokens));
    }
    const int64_t num_steps = args->num_steps;

    int32_t rc = require_mask_1d(args->effective_accept, "effective_accept",
                                 args->effective_accept == nullptr ? 0
                                                                   : args->effective_accept->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = args->effective_accept->shape[0];
    rc = require_mask_1d(args->is_final_input, "is_final_input", total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->effective_token_ids, "effective_token_ids", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->token_logprobs, "token_logprobs", kDtypeF32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->ftp, "ftp", kDtypeI32, args->ftp == nullptr ? 0 : args->ftp->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t req_cnt = args->ftp->shape[0];
    rc = require_1d(args->seqlen_q, "seqlen_q", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->row_to_req, "row_to_req", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_mask_1d(args->is_verify, "is_verify", total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_ftp(args->ftp, req_cnt, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_row_to_req(args->row_to_req, total_q, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->last_valid_offset, "last_valid_offset", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->num_generated_tokens, "num_generated_tokens", kDtypeI32, num_steps);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->num_verified_tokens, "num_verified_tokens", kDtypeI32, num_steps);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->batch_confidence_error, "batch_confidence_error", kDtypeF32, 1);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->sampled_token_ids, "sampled_token_ids", kDtypeI32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->sampled_token_logprobs, "sampled_token_logprobs", kDtypeF32, req_cnt);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->verified_token_ids, "verified_token_ids", kDtypeI32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->verified_token_logprobs, "verified_token_logprobs", kDtypeF32, total_q);
    if (rc != D41F_OK) {
        return rc;
    }

    // The sum_smaller_probs group: all three or none.
    const d41f_tensor *sum_inputs[3] = {args->sum_smaller_probs, args->sampled_sum_smaller_probs,
                                        args->verified_sum_smaller_probs};
    const char *sum_roles[3] = {"sum_smaller_probs", "sampled_sum_smaller_probs",
                                "verified_sum_smaller_probs"};
    const int64_t sum_lengths[3] = {total_q, req_cnt, total_q};
    for (int index = 0; index < 3; ++index) {
        if (!has_sum) {
            if (sum_inputs[index] != nullptr) {
                return failf(D41F_ERR_INVALID,
                             "finalize_verification: %s must be null when has_sum_smaller_probs "
                             "is 0",
                             sum_roles[index]);
            }
            continue;
        }
        rc = require_1d(sum_inputs[index], sum_roles[index], kDtypeF32, sum_lengths[index]);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // The confidence group: accept_probs / confidence_pool / mtp rows / the
    // emitted_stop_token output all ride on has_confidence.
    const int32_t *mtp_rows = nullptr;
    const float *accept_probs = nullptr;
    const float *confidence_values = nullptr;
    if (has_confidence) {
        rc = require_1d(args->accept_probs, "accept_probs", kDtypeF32, total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_desc(args->confidence_pool, "confidence_pool");
        if (rc != D41F_OK) {
            return rc;
        }
        const int64_t pool_rows = args->confidence_pool->shape[0];
        rc = require_1d(args->confidence_pool, "confidence_pool", kDtypeF32, pool_rows);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->mtp_info_read_rows, "mtp_info_read_rows", kDtypeI32, total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->emitted_stop_token, "emitted_stop_token", kDtypeU8, req_cnt);
        if (rc != D41F_OK) {
            return rc;
        }
        accept_probs = static_cast<const float *>(args->accept_probs->data);
        confidence_values = static_cast<const float *>(args->confidence_pool->data);
        mtp_rows = static_cast<const int32_t *>(args->mtp_info_read_rows->data);
        for (int64_t row = 0; row < total_q; ++row) {
            if (mtp_rows[row] < 0 || mtp_rows[row] >= args->confidence_pool->shape[0]) {
                return failf(D41F_ERR_INVALID,
                             "finalize_verification: mtp_info_read_rows[%lld] = %d is outside "
                             "[0, %lld)",
                             static_cast<long long>(row), static_cast<int>(mtp_rows[row]),
                             static_cast<long long>(args->confidence_pool->shape[0]));
            }
        }
    } else {
        if (args->accept_probs != nullptr || args->confidence_pool != nullptr ||
            args->mtp_info_read_rows != nullptr || args->emitted_stop_token != nullptr) {
            return failf(D41F_ERR_INVALID,
                         "finalize_verification: accept_probs / confidence_pool / "
                         "mtp_info_read_rows / emitted_stop_token must be null when "
                         "has_confidence is 0");
        }
    }
    const int32_t *stop_ids = nullptr;
    if (args->num_stop_tokens > 0) {
        if (args->stop_token_ids == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "finalize_verification: num_stop_tokens is %d but stop_token_ids is null",
                         static_cast<int>(args->num_stop_tokens));
        }
        rc = require_matrix(args->stop_token_ids, "stop_token_ids", kDtypeI32, req_cnt,
                            args->num_stop_tokens);
        if (rc != D41F_OK) {
            return rc;
        }
        stop_ids = static_cast<const int32_t *>(args->stop_token_ids->data);
    } else if (args->stop_token_ids != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "finalize_verification: stop_token_ids must be null when num_stop_tokens is 0");
    }

    // The top-k payload: present together or absent together, width topk_n.
    int64_t topk_n = 0;
    if (args->top_logprobs != nullptr) {
        rc = require_desc(args->top_logprobs, "top_logprobs");
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->top_logprobs->ndim != 2) {
            return failf(D41F_ERR_SHAPE,
                         "finalize_verification: top_logprobs must be 2-D, got ndim %d",
                         static_cast<int>(args->top_logprobs->ndim));
        }
        topk_n = args->top_logprobs->shape[1];
    }
    d41f_tensor *top_outputs[4] = {args->sampled_top_logprobs, args->sampled_top_token_ids,
                                   args->verified_top_logprobs, args->verified_top_token_ids};
    const char *top_roles[4] = {"sampled_top_logprobs", "sampled_top_token_ids",
                                "verified_top_logprobs", "verified_top_token_ids"};
    if (topk_n == 0) {
        if (args->top_logprobs != nullptr || args->top_token_ids != nullptr) {
            return failf(D41F_ERR_SHAPE,
                         "finalize_verification: top_logprobs / top_token_ids must be null when "
                         "the top-k width is 0");
        }
        for (int index = 0; index < 4; ++index) {
            if (top_outputs[index] != nullptr) {
                return failf(D41F_ERR_INVALID,
                             "finalize_verification: %s must be null when the top-k width is 0",
                             top_roles[index]);
            }
        }
    } else {
        rc = require_matrix(args->top_logprobs, "top_logprobs", kDtypeF32, total_q, topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_matrix(args->top_token_ids, "top_token_ids", kDtypeI32, total_q, topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_matrix(args->sampled_top_logprobs, "sampled_top_logprobs", kDtypeF32, req_cnt,
                            topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_matrix(args->sampled_top_token_ids, "sampled_top_token_ids", kDtypeI32, req_cnt,
                            topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_matrix(args->verified_top_logprobs, "verified_top_logprobs", kDtypeF32,
                            total_q, topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_matrix(args->verified_top_token_ids, "verified_top_token_ids", kDtypeI32,
                            total_q, topk_n);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    const uint8_t *accepted = static_cast<const uint8_t *>(args->effective_accept->data);
    const uint8_t *is_final = static_cast<const uint8_t *>(args->is_final_input->data);
    const uint8_t *verify = static_cast<const uint8_t *>(args->is_verify->data);
    const int32_t *token_ids = static_cast<const int32_t *>(args->effective_token_ids->data);
    const float *logprobs = static_cast<const float *>(args->token_logprobs->data);
    const float *masses =
        has_sum ? static_cast<const float *>(args->sum_smaller_probs->data) : nullptr;
    const int32_t *first = static_cast<const int32_t *>(args->ftp->data);
    const int32_t *rows = static_cast<const int32_t *>(args->row_to_req->data);
    const float *top_logprobs =
        topk_n > 0 ? static_cast<const float *>(args->top_logprobs->data) : nullptr;
    const int64_t top_logprobs_stride =
        topk_n > 0 ? args->top_logprobs->stride[0] : 0;
    const int32_t *top_ids =
        topk_n > 0 ? static_cast<const int32_t *>(args->top_token_ids->data) : nullptr;
    const int64_t top_ids_stride = topk_n > 0 ? args->top_token_ids->stride[0] : 0;

    int32_t *verified_ids = static_cast<int32_t *>(args->verified_token_ids->data);
    float *verified_logprobs = static_cast<float *>(args->verified_token_logprobs->data);
    float *verified_masses =
        has_sum ? static_cast<float *>(args->verified_sum_smaller_probs->data) : nullptr;
    float *verified_top_logprobs =
        topk_n > 0 ? static_cast<float *>(args->verified_top_logprobs->data) : nullptr;
    const int64_t verified_top_logprobs_stride =
        topk_n > 0 ? args->verified_top_logprobs->stride[0] : 0;
    int32_t *verified_top_ids =
        topk_n > 0 ? static_cast<int32_t *>(args->verified_top_token_ids->data) : nullptr;
    const int64_t verified_top_ids_stride =
        topk_n > 0 ? args->verified_top_token_ids->stride[0] : 0;

    int32_t *last_valid = static_cast<int32_t *>(args->last_valid_offset->data);
    int32_t *generated = static_cast<int32_t *>(args->num_generated_tokens->data);
    int32_t *verified = static_cast<int32_t *>(args->num_verified_tokens->data);
    float *confidence_error = static_cast<float *>(args->batch_confidence_error->data);
    uint8_t *stop_masks = has_confidence ? static_cast<uint8_t *>(args->emitted_stop_token->data)
                                         : nullptr;
    int32_t *sampled_ids = static_cast<int32_t *>(args->sampled_token_ids->data);
    float *sampled_logprobs = static_cast<float *>(args->sampled_token_logprobs->data);
    float *sampled_masses =
        has_sum ? static_cast<float *>(args->sampled_sum_smaller_probs->data) : nullptr;
    float *sampled_top_logprobs =
        topk_n > 0 ? static_cast<float *>(args->sampled_top_logprobs->data) : nullptr;
    const int64_t sampled_top_logprobs_stride =
        topk_n > 0 ? args->sampled_top_logprobs->stride[0] : 0;
    int32_t *sampled_top_ids =
        topk_n > 0 ? static_cast<int32_t *>(args->sampled_top_token_ids->data) : nullptr;
    const int64_t sampled_top_ids_stride =
        topk_n > 0 ? args->sampled_top_token_ids->stride[0] : 0;

    // Launch 1: counters and the confidence scalar start at zero.
    std::vector<int32_t> generated_counts(static_cast<size_t>(num_steps), 0);
    std::vector<int32_t> verified_counts(static_cast<size_t>(num_steps), 0);
    float confidence_total = 0.0f;

    // Launch 2: one row per CTA; lane 0 owns every scalar payload and the
    // counter updates, all lanes split the top-k tile.
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t req = rows[row];
        const int64_t step = row - static_cast<int64_t>(first[req]);
        const bool row_accepted = accepted[row] != 0;
        const bool row_final = is_final[row] != 0;

        verified_ids[row] = row_accepted ? token_ids[row] : -1;
        verified_logprobs[row] = row_accepted ? logprobs[row] : 0.0f;
        if (has_sum) {
            verified_masses[row] = row_accepted ? masses[row] : 0.0f;
        }
        if (row_accepted && step < num_steps) {
            generated_counts[static_cast<size_t>(step)] += 1;
        }
        if (verify[row] != 0) {
            const int64_t index = step < num_steps ? step : num_steps - 1;
            verified_counts[static_cast<size_t>(index)] += 1;
            if (has_confidence) {
                // The only order-dependent addend stream in this group: the
                // device sums these with float atomics, the host in row order.
                confidence_total += std::fabs(accept_probs[row] - confidence_values[mtp_rows[row]]);
            }
        }
        if (row_final) {
            last_valid[req] = static_cast<int32_t>(step);
            sampled_ids[req] = token_ids[row];
            sampled_logprobs[req] = logprobs[row];
            if (has_sum) {
                sampled_masses[req] = masses[row];
            }
            if (has_confidence) {
                bool stop_hit = false;
                const int64_t scan_end = step < num_steps ? step : num_steps;
                for (int64_t scan = 0; scan <= scan_end; ++scan) {
                    const int32_t scan_token = token_ids[static_cast<int64_t>(first[req]) + scan];
                    for (int32_t stop_index = 0; stop_index < args->num_stop_tokens; ++stop_index) {
                        if (scan_token ==
                            stop_ids[req * args->stop_token_ids->stride[0] + stop_index]) {
                            stop_hit = true;
                        }
                    }
                }
                stop_masks[req] = stop_hit ? 1 : 0;
            }
        }
        for (int64_t k = 0; k < topk_n; ++k) {
            float logprob = 0.0f;
            int32_t token = 0;
            if (row_accepted || row_final) {
                logprob = top_logprobs[row * top_logprobs_stride + k];
                token = top_ids[row * top_ids_stride + k];
            }
            verified_top_logprobs[row * verified_top_logprobs_stride + k] =
                row_accepted ? logprob : 0.0f;
            verified_top_ids[row * verified_top_ids_stride + k] = row_accepted ? token : 0;
            if (row_final) {
                sampled_top_logprobs[req * sampled_top_logprobs_stride + k] = logprob;
                sampled_top_ids[req * sampled_top_ids_stride + k] = token;
            }
        }
    }

    for (int64_t step = 0; step < num_steps; ++step) {
        generated[step] = generated_counts[static_cast<size_t>(step)];
        verified[step] = verified_counts[static_cast<size_t>(step)];
    }
    confidence_error[0] = confidence_total;
    return D41F_OK;
}

/* Weak oracle fallbacks for the six dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w4c_sampling_cuda.cu) defines these entries
 * strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled CUDA kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested variant. Without the CUDA TU these
 * weak definitions are the only ones, so the entry is exactly the host reference
 * that the mock build and the oracle unit tests use. The switch is link-time;
 * there is no runtime fallback and no silently different arithmetic.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_sampler_prepare_verification_metadata(
    const d41f_tensor *ftp, const d41f_tensor *seqlen_q, d41f_tensor *row_to_req,
    d41f_tensor *local_step, d41f_tensor *is_verify, void *stream) {
    return d41f_sampler_prepare_verification_metadata_ref(ftp, seqlen_q, row_to_req, local_step,
                                                          is_verify, stream);
}

D41F_WEAK_ORACLE int32_t d41f_sampler_expand_sampling_params(
    const d41f_tensor *temperatures, const d41f_tensor *top_ps, const d41f_tensor *top_ks,
    const d41f_tensor *sample_positions, const d41f_tensor *seq_seeds,
    const d41f_tensor *row_to_req, const d41f_tensor *local_step, d41f_tensor *temperatures_q,
    d41f_tensor *top_ps_q, d41f_tensor *top_ks_q, d41f_tensor *sample_positions_q,
    d41f_tensor *seq_seeds_q, void *stream) {
    return d41f_sampler_expand_sampling_params_ref(
        temperatures, top_ps, top_ks, sample_positions, seq_seeds, row_to_req, local_step,
        temperatures_q, top_ps_q, top_ks_q, sample_positions_q, seq_seeds_q, stream);
}

D41F_WEAK_ORACLE int32_t d41f_sampler_map_lookup(const d41f_tensor *key, const d41f_tensor *value,
                                                 const d41f_tensor *query, d41f_tensor *out,
                                                 int32_t force_topk, int32_t mode,
                                                 int32_t value_dtype, void *stream) {
    return d41f_sampler_map_lookup_ref(key, value, query, out, force_topk, mode, value_dtype,
                                      stream);
}

D41F_WEAK_ORACLE int32_t d41f_sampler_remap_draft_topk(
    const d41f_tensor *draft_topk_index, const d41f_tensor *draft_topk_logprobs,
    const d41f_tensor *draft_token_ids_pool, const d41f_tensor *target_topk_index,
    const d41f_tensor *read_rows, d41f_tensor *aligned_logprobs, d41f_tensor *draft_local_ids,
    d41f_tensor *identity_rows, int32_t force_topk, int32_t vocab_size, void *stream) {
    return d41f_sampler_remap_draft_topk_ref(
        draft_topk_index, draft_topk_logprobs, draft_token_ids_pool, target_topk_index, read_rows,
        aligned_logprobs, draft_local_ids, identity_rows, force_topk, vocab_size, stream);
}

D41F_WEAK_ORACLE int32_t d41f_sampler_get_accept_result(
    const d41f_tensor *raw_accept, const d41f_tensor *golden,
    const d41f_tensor *draft_token_ids_pool, const d41f_tensor *read_rows,
    const d41f_tensor *candidate_token_ids, const d41f_tensor *is_verify, const d41f_tensor *ftp,
    const d41f_tensor *row_to_req, d41f_tensor *token_ids_out, d41f_tensor *accept_out,
    d41f_tensor *is_final_out, int32_t has_golden, void *stream) {
    return d41f_sampler_get_accept_result_ref(
        raw_accept, golden, draft_token_ids_pool, read_rows, candidate_token_ids, is_verify, ftp,
        row_to_req, token_ids_out, accept_out, is_final_out, has_golden, stream);
}

D41F_WEAK_ORACLE int32_t d41f_sampler_finalize_verification(
    const d41f_sampler_finalize_verification_args *args, void *stream) {
    return d41f_sampler_finalize_verification_ref(args, stream);
}

}  // extern "C"
