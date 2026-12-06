// w4c_fused_ops.cpp - host reference for the "fused" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   sum_smaller_probs.py  sum_smaller_probs_tl(vocab_size)
//                           -> d41f_sum_smaller_probs
//   structure_output.py   apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)
//                           -> d41f_apply_token_bitmask_by_step
//   fused_sample.py       fused_sample_tl(vocab_size, do_sample, do_reject_sampling)
//                           -> d41f_fused_sample
//
// `fused_transform.py` has no entry yet (see the note in csrc/d41f_abi_w4c_fused.h).
//
// Contract: csrc/d41f_abi_w4c_fused.h. These bodies are the host oracle: they
// reproduce the TileLang kernels element for element, so a parity harness can
// compare them on any machine. Each entry names the kernel that replaces its
// loops once the CUDA backing lands; the entry name, the signature and every
// per-element expression stay unchanged at that point.
//
// Every check runs before the first write. Where a value-dependent device
// `device_assert` exists (only fused_sample has any), the entry runs the whole
// computation once without storing ("dry pass"), so a rejected call leaves every
// output byte untouched instead of half-filled.
//
// CUDA takeover:
//   d41f_sum_smaller_probs -> sum_smaller_probs.py::_sum_smaller_probs, grid
//     num_tokens, 512 threads, one row per CTA, `block_size = 8192 if vocab >=
//     8192 else next_pow2(vocab)` wide chunks, `T.alloc_reducer` block sum,
//     thread 0 stores.
//   d41f_apply_token_bitmask_by_step -> structure_output.py::_apply_token_bitmask,
//     grid ceildiv(vocab, 8192) x num_rows, 128 threads, the per-row ftp guard
//     runs before the tile load and uses `T.thread_return()`.
//   d41f_fused_sample -> fused_sample.py::_fused_sample, two launches of grid
//     total_q: kernel 1 with LSE_BD wide chunks (max/sum reducers, lse stored by
//     thread 0), kernel 2 with the descending radix select over RADIX_BITS
//     slices (integer histograms), the filter/tie scan and
//     random_sampling.py::sample_offset / sample_select on the u32 fixed-point
//     lane sums.

#include "d41f_abi.h"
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
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;

// random_sampling.py::Config.scale (uint32, 31 bits).
constexpr uint32_t kFixedOne = 1u << 31;
constexpr float kFixedOneF = 2147483648.0f;
// tilelang_ops/common.py::DRAFT_PROB_PENALTY, verbatim.
constexpr float kDraftProbPenalty = 5e-5f;
// fused_sample.py's LSE reducer is initialised with this, not with -inf.
constexpr float kLseInitMax = -1e30f;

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

// Non-null, well formed, every extent positive (same contract as the w4b_*
// groups: d41f_check_tensor refuses a zero extent, so an entry's counts are
// always >= 1).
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
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld", role, static_cast<int>(axis),
                         static_cast<long long>(tensor->shape[axis]));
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

// A strided 2-D f32/f32-like tensor whose last axis is dense and whose row
// stride the kernel uses verbatim.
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

// The strided rows upstream feeds to a vectorised copy: `T.assume(stride % 8)`.
int32_t require_vector_row_stride(const d41f_tensor *tensor, const char *role) {
    if (tensor->stride[0] % 8 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: stride[0] %lld must be a multiple of 8 (upstream T.assume)", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

int32_t next_pow2(int32_t value) {
    int32_t result = 1;
    while (result < value && result < (1 << 30)) {
        result <<= 1;
    }
    return result;
}

// fused_sample.py: LSE_BD and SAMPLE_BD, derived from the factory's vocab_size.
int32_t lse_block_dim(int32_t vocab_size) {
    return vocab_size >= 8192 ? 8192 : next_pow2(vocab_size);
}

int32_t sample_block_dim(int32_t vocab_size) {
    return vocab_size >= 8192 ? 2048 : next_pow2(vocab_size);
}

// random_sampling.py::float_to_fixed, uint32 path: `T.cast(x * 2**31, uint32)`,
// i.e. a truncation toward zero of a non-negative value (floor).
uint32_t fixed_from_probability(float probability) {
    return static_cast<uint32_t>(probability * kFixedOneF);
}

float uniform_from_draw(uint32_t draw) {
    // T.rng_rand_float(32, "uniform"): a 24-bit mantissa in [0, 1), the mapping
    // documented in the header (the device generator is TileLang's).
    return static_cast<float>(draw >> 8) * 0x1p-24f;
}

// -------------------------------------------------------------------------
// sum_smaller_probs.py
// -------------------------------------------------------------------------

int32_t sum_smaller_probs_row(const float *row, int64_t stride, int32_t vocab_size,
                              int32_t sample_result, float *result) {
    if (sample_result < 0) {
        *result = 0.0f;
        return D41F_OK;
    }
    if (sample_result >= vocab_size) {
        return failf(D41F_ERR_INVALID,
                     "sum_smaller_probs: sample_result %d is outside [0, %d) of the row", 
                     static_cast<int>(sample_result), static_cast<int>(vocab_size));
    }
    const float limit = row[static_cast<int64_t>(sample_result) * stride];
    float sum = 0.0f;
    for (int32_t col = 0; col < vocab_size; ++col) {
        const float value = row[static_cast<int64_t>(col) * stride];
        const bool take = value < limit || (value == limit && col <= sample_result);
        if (take) {
            sum += std::exp(value);
        }
    }
    *result = sum;
    return D41F_OK;
}

// -------------------------------------------------------------------------
// structure_output.py
// -------------------------------------------------------------------------

// One row of the bitmask kernel. `logits_row` is -1 when the row is skipped.
int32_t bitmask_row_target(const d41f_tensor *logits, const d41f_tensor *indices,
                           const d41f_tensor *ftp, int64_t row, int32_t has_ftp, int32_t step,
                           int64_t *logits_row, int32_t *request) {
    const int64_t num_requests = ftp == nullptr ? 0 : ftp->shape[0];
    const int32_t req = static_cast<const int32_t *>(indices->data)[row];
    if (req < 0) {
        return failf(D41F_ERR_INVALID, "apply_token_bitmask: indices[%lld] is %d", 
                     static_cast<long long>(row), static_cast<int>(req));
    }
    *request = req;
    if (has_ftp == 0) {
        if (req >= logits->shape[0]) {
            return failf(D41F_ERR_INVALID,
                         "apply_token_bitmask: indices[%lld] = %d is outside the %lld logits rows",
                         static_cast<long long>(row), static_cast<int>(req),
                         static_cast<long long>(logits->shape[0]));
        }
        *logits_row = req;
        return D41F_OK;
    }
    if (req >= num_requests) {
        return failf(D41F_ERR_INVALID,
                     "apply_token_bitmask: indices[%lld] = %d is outside the %lld requests", 
                     static_cast<long long>(row), static_cast<int>(req),
                     static_cast<long long>(num_requests));
    }
    const int32_t *ftp_data = static_cast<const int32_t *>(ftp->data);
    const int64_t start = static_cast<int64_t>(ftp_data[req]) + static_cast<int64_t>(step);
    const int64_t end =
        req + 1 < num_requests ? static_cast<int64_t>(ftp_data[req + 1]) : logits->shape[0];
    if (start >= end) {
        *logits_row = -1;  // upstream T.thread_return() before the first store
        return D41F_OK;
    }
    if (start < 0 || start >= logits->shape[0]) {
        return failf(D41F_ERR_INVALID,
                     "apply_token_bitmask: ftp[%d] + step = %lld is outside the %lld logits rows",
                     static_cast<int>(req), static_cast<long long>(start),
                     static_cast<long long>(logits->shape[0]));
    }
    *logits_row = start;
    return D41F_OK;
}

// -------------------------------------------------------------------------
// fused_sample.py
// -------------------------------------------------------------------------

// Everything the per-row pass reads, flattened once per call.
struct SampleView {
    int64_t total_q = 0;
    int64_t vocab = 0;
    int64_t logits_stride = 0;
    int64_t logprobs_stride = 0;
    int64_t temp_stride = 0;
    int64_t p_stride = 0;
    int64_t k_stride = 0;
    int64_t last_nextn_stride = 0;
    int64_t pool_rows = 0;
    const float *logits = nullptr;
    const float *temperatures = nullptr;
    const float *top_p = nullptr;
    const int32_t *top_k = nullptr;
    const int32_t *sample_positions = nullptr;
    const uint64_t *seq_seeds = nullptr;
    const uint8_t *is_verify = nullptr;
    float *logprobs = nullptr;
    int32_t *candidate_token_ids = nullptr;
    const float *last_nextn = nullptr;
    const int32_t *mtp_rows = nullptr;
    const int32_t *last_ids = nullptr;
    uint8_t *accept_result = nullptr;
    float *draft_selected = nullptr;
    float *accept_probs = nullptr;
    float *lse_workspace = nullptr;
    const uint64_t *draws = nullptr;
    int64_t draw_count = 0;
    int64_t draw_cursor = 0;
    int32_t vocab_size = 0;
    int32_t seed_offset = 0;
    bool do_sample = false;
    bool do_reject = false;
    // Per-row LSE from the first launch: (lse0, lse1).
    std::vector<float> lse;
};

struct SampleScratch {
    std::vector<int32_t> order;
    std::vector<float> logprob_row;
    std::vector<uint8_t> dropped;
    std::vector<uint32_t> acc;
    std::vector<uint32_t> cdf;
    std::vector<float> slot_probs;
};

struct RowResult {
    int32_t candidate_id = 0;
    uint8_t accepted = 0;
    float draft_selected = 0.0f;
    float accept_prob = 0.0f;
};

int32_t take_draw(SampleView *view, uint32_t *draw) {
    if (view->draw_cursor >= view->draw_count) {
        return failf(D41F_ERR_INVALID,
                     "fused_sample: the call needs more than the %lld pre-drawn RNG words it was "
                     "given (row %lld)",
                     static_cast<long long>(view->draw_count),
                     static_cast<long long>(view->draw_cursor));
    }
    *draw = static_cast<uint32_t>(view->draws[view->draw_cursor++]);
    return D41F_OK;
}

// random_sampling.py::sample_offset. Returns the coarse lane offset, the
// remainder `rt0` and the total mass `rt1`; the caller reads both back.
int32_t sample_offset(SampleView *view, SampleScratch *scratch, int32_t bd, bool allow_zero,
                      uint32_t *rt0, uint32_t *rt1, int32_t *offset) {
    uint32_t running = 0;
    for (int32_t lane = 0; lane < bd; ++lane) {
        running += scratch->acc[static_cast<size_t>(lane)];
        scratch->cdf[static_cast<size_t>(lane)] = running;
    }
    const uint32_t total = running;
    *rt0 = 0;
    *rt1 = total;
    *offset = 0;
    if (!allow_zero && total == 0) {
        return failf(D41F_ERR_INVALID,
                     "fused_sample: cannot sample from an all-zero distribution");
    }
    const uint32_t target = allow_zero && total == 0 ? 1u : total;
    const uint32_t limit = (0xFFFFFFFFu / target) * target;
    uint32_t rnd = 0;
    do {
        int32_t rc = take_draw(view, &rnd);
        if (rc != D41F_OK) {
            return rc;
        }
    } while (rnd >= limit);
    const uint32_t r = rnd % target;
    for (int32_t lane = 0; lane < bd; ++lane) {
        const uint32_t previous = lane > 0 ? scratch->cdf[static_cast<size_t>(lane - 1)] : 0u;
        const uint32_t cumulative = scratch->cdf[static_cast<size_t>(lane)];
        if (previous <= r && cumulative > r) {
            *offset = lane;
            *rt0 = r - previous;
            break;
        }
    }
    return D41F_OK;
}

// random_sampling.py::sample_select.
int32_t sample_select(SampleScratch *scratch, int32_t bd, int32_t n_slots, int32_t offset,
                      uint32_t r2, int64_t vocab, int32_t *selected) {
    uint32_t running = 0;
    for (int32_t slot = 0; slot < n_slots; ++slot) {
        const int64_t col = static_cast<int64_t>(offset) + static_cast<int64_t>(slot) * bd;
        if (col < vocab) {
            running += fixed_from_probability(scratch->slot_probs[static_cast<size_t>(slot)]);
        }
        scratch->cdf[static_cast<size_t>(slot)] = running;
    }
    *selected = 0;
    for (int32_t slot = 0; slot < n_slots; ++slot) {
        const int64_t col = static_cast<int64_t>(offset) + static_cast<int64_t>(slot) * bd;
        const uint32_t previous = slot > 0 ? scratch->cdf[static_cast<size_t>(slot - 1)] : 0u;
        const uint32_t cumulative = scratch->cdf[static_cast<size_t>(slot)];
        if (col < vocab && previous <= r2 && cumulative > r2) {
            *selected = static_cast<int32_t>(col);
        }
    }
    return D41F_OK;
}

int32_t compute_lse(SampleView *view) {
    const int32_t vocab_size = view->vocab_size;
    const int32_t lse_bd = lse_block_dim(vocab_size);
    const int64_t n_chunks = (view->vocab + lse_bd - 1) / lse_bd;
    view->lse.assign(static_cast<size_t>(view->total_q * 2), 0.0f);
    std::vector<float> chunk(static_cast<size_t>(lse_bd));
    for (int64_t row = 0; row < view->total_q; ++row) {
        const float *source = view->logits + row * view->logits_stride;
        const float temperature = view->temperatures[row * view->temp_stride];
        if (!std::isfinite(temperature) || !(temperature > 0.0f)) {
            return failf(D41F_ERR_INVALID,
                         "fused_sample: temperatures[%lld] = %g must be finite and > 0", 
                         static_cast<long long>(row), static_cast<double>(temperature));
        }
        const float inv_temperature = 1.0f / temperature;
        float max_v = kLseInitMax;
        float sum_v = 0.0f;
        for (int64_t chunk_index = 0; chunk_index < n_chunks; ++chunk_index) {
            const int64_t base = chunk_index * lse_bd;
            for (int32_t lane = 0; lane < lse_bd; ++lane) {
                const int64_t col = base + lane;
                chunk[static_cast<size_t>(lane)] =
                    col < view->vocab ? source[col] : -INFINITY;
            }
            float block_max = max_v;
            for (int32_t lane = 0; lane < lse_bd; ++lane) {
                block_max = std::max(block_max, chunk[static_cast<size_t>(lane)]);
            }
            const float new_max = block_max;
            float block_sum = 0.0f;
            for (int32_t lane = 0; lane < lse_bd; ++lane) {
                block_sum += std::exp((chunk[static_cast<size_t>(lane)] - new_max) * inv_temperature);
            }
            sum_v = std::exp((max_v - new_max) * inv_temperature) * sum_v + block_sum;
            max_v = new_max;
        }
        if (!std::isfinite(sum_v) || !(sum_v > 0.0f)) {
            return failf(D41F_ERR_INVALID,
                         "fused_sample: row %lld has no finite probability mass (NaN/+inf logits "
                         "or an all -inf row), sum_exp = %g",
                         static_cast<long long>(row), static_cast<double>(sum_v));
        }
        view->lse[static_cast<size_t>(row * 2)] = -std::log(sum_v);
        view->lse[static_cast<size_t>(row * 2 + 1)] = -max_v;
    }
    return D41F_OK;
}

// One row of the second launch. `write == false` is the validating dry pass: it
// performs the same arithmetic and stores nothing.
int32_t sample_row(SampleView *view, SampleScratch *scratch, int64_t row, bool write,
                   RowResult *result) {
    const int64_t vocab = view->vocab;
    const int32_t vocab_size = view->vocab_size;
    const float *source = view->logits + row * view->logits_stride;
    const float inv_temperature = 1.0f / view->temperatures[row * view->temp_stride];
    const float lse0 = view->lse[static_cast<size_t>(row * 2)];
    const float lse1 = view->lse[static_cast<size_t>(row * 2 + 1)];
    const float max_v = -lse1;

    const float row_top_p = view->top_p[row * view->p_stride];
    if (!std::isfinite(row_top_p) || row_top_p < 0.0f) {
        return failf(D41F_ERR_INVALID, "fused_sample: top_p[%lld] = %g must be finite and >= 0",
                     static_cast<long long>(row), static_cast<double>(row_top_p));
    }
    const int32_t row_top_k = view->top_k[row * view->k_stride];

    const bool top_p_active = row_top_p < 1.0f;
    const bool top_k_active = row_top_k >= 0 && row_top_k < vocab_size;
    const uint32_t ps = top_p_active ? static_cast<uint32_t>(row_top_p * kFixedOneF) + 1u : kFixedOne;
    const uint32_t ks =
        top_k_active ? static_cast<uint32_t>(row_top_k) : static_cast<uint32_t>(vocab_size + 1);

    // --- threshold: exactly the radix select result, in closed form ---------
    float threshold = -INFINITY;
    int32_t cut = vocab_size;  // "no column is beyond the tie cut"
    int32_t sel_f = 0;
    bool masked = top_p_active || top_k_active;

    if (masked) {
        std::vector<int32_t> &order = scratch->order;
        order.resize(static_cast<size_t>(vocab));
        for (int64_t col = 0; col < vocab; ++col) {
            order[static_cast<size_t>(col)] = static_cast<int32_t>(col);
        }
        std::sort(order.begin(), order.end(), [source](int32_t lhs, int32_t rhs) {
            const float a = source[lhs];
            const float b = source[rhs];
            if (a != b) {
                return a > b;
            }
            return lhs < rhs;
        });
        float crossing_p = -INFINITY;
        float crossing_k = -INFINITY;
        bool found_p = !top_p_active;
        bool found_k = !top_k_active;
        uint32_t cumulative_mass = 0;
        uint32_t cumulative_count = 0;
        for (int64_t index = 0; index < vocab;) {
            const float value = source[order[static_cast<size_t>(index)]];
            int64_t stop = index;
            uint32_t group_mass = 0;
            while (stop < vocab && source[order[static_cast<size_t>(stop)]] == value) {
                if (top_p_active) {
                    const int64_t col = order[static_cast<size_t>(stop)];
                    group_mass += fixed_from_probability(
                        std::exp((source[col] + lse1) * inv_temperature + lse0));
                }
                ++stop;
            }
            cumulative_count += static_cast<uint32_t>(stop - index);
            cumulative_mass += group_mass;
            if (!found_p && cumulative_mass >= ps) {
                crossing_p = value;
                found_p = true;
            }
            if (!found_k && cumulative_count >= ks) {
                crossing_k = value;
                found_k = true;
            }
            if (found_p && found_k) {
                break;
            }
            index = stop;
        }
        // Both crossings are descending-order prefixes, so the stricter one wins.
        threshold = std::max(crossing_p, crossing_k);
        uint32_t mass_above = 0;
        uint32_t count_above = 0;
        for (int64_t col = 0; col < vocab; ++col) {
            const float value = source[col];
            if (value > threshold) {
                ++count_above;
                if (top_p_active) {
                    mass_above += fixed_from_probability(
                        std::exp((value + lse1) * inv_temperature + lse0));
                }
            }
        }
        if (count_above >= ks) {
            return failf(D41F_ERR_INVALID, "fused_sample: row %lld threshold count %u exceeds ks %u",
                         static_cast<long long>(row), count_above, ks);
        }
        if (top_p_active && mass_above >= ps) {
            return failf(D41F_ERR_INVALID, "fused_sample: row %lld threshold mass %u exceeds ps %u",
                         static_cast<long long>(row), mass_above, ps);
        }
        const uint32_t ks_s = ks - count_above;
        const uint32_t ps_s = ps - mass_above;
        sel_f = static_cast<int32_t>(std::min<uint32_t>(ks_s, static_cast<uint32_t>(vocab_size)));
        const float threshold_p = std::exp((threshold + lse1) * inv_temperature + lse0);
        if (top_p_active) {
            if (threshold_p > 0.0f) {
                const float ps_norm = static_cast<float>(ps_s) / kFixedOneF;
                float ratio = ps_norm / threshold_p;
                if (ratio > static_cast<float>(vocab_size)) {
                    ratio = static_cast<float>(vocab_size);
                }
                const int32_t cap = static_cast<int32_t>(std::ceil(ratio));
                sel_f = std::min(sel_f, cap);
            } else {
                sel_f = 0;
            }
        }
        if (sel_f > 0) {
            int32_t kept = 0;
            int32_t last_tie = -1;
            for (int64_t col = 0; col < vocab; ++col) {
                if (source[col] == threshold) {
                    last_tie = static_cast<int32_t>(col);
                    if (++kept == sel_f) {
                        break;
                    }
                }
            }
            cut = kept == sel_f ? last_tie : vocab_size;
        }
    }

    // --- retained set, mass and the normalised log-probabilities ------------
    std::vector<float> &logprob_row = scratch->logprob_row;
    std::vector<uint8_t> &dropped = scratch->dropped;
    logprob_row.resize(static_cast<size_t>(vocab));
    dropped.assign(static_cast<size_t>(vocab), 0);
    float mass = 0.0f;
    for (int64_t col = 0; col < vocab; ++col) {
        const float value = source[col];
        bool drop = false;
        if (masked) {
            if (sel_f <= 0) {
                drop = value <= threshold;
            } else {
                drop = value < threshold || (value == threshold && col > cut);
            }
        }
        dropped[static_cast<size_t>(col)] = drop ? 1 : 0;
        if (!drop) {
            mass += std::exp((value + lse1) * inv_temperature + lse0);
        }
    }
    float scaled_lse0 = lse0;
    if (masked) {
        if (!std::isfinite(mass) || !(mass > 0.0f)) {
            return failf(D41F_ERR_INVALID,
                         "fused_sample: row %lld retains no probability mass (mass = %g)", 
                         static_cast<long long>(row), static_cast<double>(mass));
        }
        scaled_lse0 = lse0 - std::log(mass);
    }
    for (int64_t col = 0; col < vocab; ++col) {
        logprob_row[static_cast<size_t>(col)] =
            dropped[static_cast<size_t>(col)]
                ? -INFINITY
                : (source[col] + lse1) * inv_temperature + scaled_lse0;
    }
    if (write) {
        float *destination = view->logprobs + row * view->logprobs_stride;
        for (int64_t col = 0; col < vocab; ++col) {
            destination[col] = logprob_row[static_cast<size_t>(col)];
        }
    }

    // --- fixed-point lane sums (the two-level sampler's level 1) ------------
    const int32_t bd = sample_block_dim(vocab_size);
    const int32_t n_slots = static_cast<int32_t>((vocab + bd - 1) / bd);
    std::vector<uint32_t> &acc = scratch->acc;
    acc.assign(static_cast<size_t>(bd), 0u);
    scratch->cdf.resize(static_cast<size_t>(std::max<int32_t>(bd, n_slots)));
    scratch->slot_probs.resize(static_cast<size_t>(n_slots));
    const bool verify_row = view->is_verify[row] != 0;
    const bool reject_branch = view->do_reject && verify_row;
    int64_t draft_row = 0;
    int32_t draft_tid = -1;
    if (view->do_reject) {
        draft_row = view->mtp_rows[row];
        draft_tid = view->last_ids[draft_row];
    }
    float draft_selected = 0.0f;
    if (view->do_reject) {
        draft_selected = draft_tid >= 0
                             ? view->last_nextn[draft_row * view->last_nextn_stride + draft_tid]
                             : -INFINITY;
    }
    for (int64_t col = 0; col < vocab; ++col) {
        float probability = std::exp(logprob_row[static_cast<size_t>(col)]);
        if (reject_branch) {
            const float draft_logprob =
                view->last_nextn[draft_row * view->last_nextn_stride + col];
            probability = std::max(probability - std::exp(draft_logprob - kDraftProbPenalty), 0.0f);
        }
        acc[static_cast<size_t>(col % bd)] += fixed_from_probability(probability);
    }

    // --- selection ----------------------------------------------------------
    RowResult local;
    local.draft_selected = draft_selected;
    bool accepted = true;
    if (view->do_reject) {
        accepted = false;
        if (verify_row) {
            if (draft_tid >= 0) {
                const float draft_logprob =
                    view->last_nextn[draft_row * view->last_nextn_stride + draft_tid];
                const float draft_logit = source[draft_tid];
                float target = (draft_logit + lse1) * inv_temperature + scaled_lse0;
                if (masked && (draft_logit < threshold ||
                               (draft_logit == threshold && draft_tid > cut))) {
                    target = -INFINITY;
                }
                const float accept_lp = std::min(target - draft_logprob, 0.0f);
                uint32_t draw = 0;
                int32_t rc = take_draw(view, &draw);
                if (rc != D41F_OK) {
                    return rc;
                }
                accepted = uniform_from_draw(draw) < std::exp(accept_lp);
            }
            local.accepted = accepted ? 1 : 0;
            if (accepted && write) {
                view->candidate_token_ids[row] = draft_tid;
            }
        } else {
            local.accepted = 1;
        }
        if (write && verify_row) {
            view->accept_result[row] = local.accepted;
        }
    }

    if (view->do_sample && !(view->do_reject && verify_row)) {
        uint32_t rt0 = 0;
        uint32_t rt1 = 0;
        int32_t offset = 0;
        int32_t rc = sample_offset(view, scratch, bd, false, &rt0, &rt1, &offset);
        if (rc != D41F_OK) {
            return rc;
        }
        int32_t index = offset;
        if (n_slots > 1) {
            for (int32_t slot = 0; slot < n_slots; ++slot) {
                const int64_t col = static_cast<int64_t>(offset) + static_cast<int64_t>(slot) * bd;
                scratch->slot_probs[static_cast<size_t>(slot)] =
                    col < vocab ? std::exp(logprob_row[static_cast<size_t>(col)]) : 0.0f;
            }
            sample_select(scratch, bd, n_slots, offset, rt0, vocab, &index);
        }
        local.candidate_id = index;
        local.accept_prob = 1.0f;
        if (write) {
            view->candidate_token_ids[row] = index;
            if (view->do_reject) {
                view->accept_probs[row] = 1.0f;
                view->accept_result[row] = 1;
            }
        }
    } else if (view->do_reject && verify_row) {
        if (accepted) {
            uint32_t residual = 0;
            for (int32_t lane = 0; lane < bd; ++lane) {
                residual += acc[static_cast<size_t>(lane)];
            }
            local.accept_prob = std::max(1.0f - static_cast<float>(residual) / kFixedOneF, 0.0f);
            if (write) {
                view->accept_probs[row] = local.accept_prob;
            }
        } else {
            uint32_t rt0 = 0;
            uint32_t rt1 = 0;
            int32_t offset = 0;
            int32_t rc = sample_offset(view, scratch, bd, true, &rt0, &rt1, &offset);
            if (rc != D41F_OK) {
                return rc;
            }
            int32_t index = offset;
            if (n_slots > 1) {
                for (int32_t slot = 0; slot < n_slots; ++slot) {
                    const int64_t col =
                        static_cast<int64_t>(offset) + static_cast<int64_t>(slot) * bd;
                    if (col < vocab) {
                        const float target = std::exp(logprob_row[static_cast<size_t>(col)]);
                        const float draft_logprob =
                            view->last_nextn[draft_row * view->last_nextn_stride + col];
                        scratch->slot_probs[static_cast<size_t>(slot)] = std::max(
                            target - std::exp(draft_logprob - kDraftProbPenalty), 0.0f);
                    } else {
                        scratch->slot_probs[static_cast<size_t>(slot)] = 0.0f;
                    }
                }
                sample_select(scratch, bd, n_slots, offset, rt0, vocab, &index);
            }
            if (rt1 == 0) {
                // Zero residual mass falls back to the first maximum logit.
                int32_t fallback = vocab_size;
                for (int64_t col = 0; col < vocab; ++col) {
                    if (source[col] == max_v) {
                        fallback = static_cast<int32_t>(col);
                        break;
                    }
                }
                if (fallback >= vocab_size) {
                    return failf(D41F_ERR_INVALID,
                                 "fused_sample: row %lld has no column at the row max for the "
                                 "zero-residual fallback",
                                 static_cast<long long>(row));
                }
                index = fallback;
            }
            local.candidate_id = index;
            local.accept_prob = std::max(1.0f - static_cast<float>(rt1) / kFixedOneF, 0.0f);
            if (write) {
                view->candidate_token_ids[row] = index;
                view->accept_probs[row] = local.accept_prob;
            }
        }
    }
    if (write && view->do_reject) {
        view->draft_selected[row] = local.draft_selected;
    }
    *result = local;
    return D41F_OK;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------- sum_smaller_probs ---

int32_t d41f_sum_smaller_probs_ref(const d41f_tensor *logprobs, const d41f_tensor *sample_results,
                               d41f_tensor *output, int32_t vocab_size, void *stream) {
    (void)stream;

    if (vocab_size < 1) {
        return failf(D41F_ERR_INVALID, "sum_smaller_probs: vocab_size must be >= 1, got %d",
                     static_cast<int>(vocab_size));
    }
    int32_t rc = require_desc(logprobs, "logprobs");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(logprobs, "logprobs", kDtypeF32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (logprobs->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "sum_smaller_probs: logprobs must be 2-D, got ndim %d",
                     static_cast<int>(logprobs->ndim));
    }
    const int64_t num_tokens = logprobs->shape[0];
    if (logprobs->shape[1] != vocab_size) {
        return failf(D41F_ERR_SHAPE,
                     "sum_smaller_probs: logprobs has %lld columns, vocab_size is %d", 
                     static_cast<long long>(logprobs->shape[1]), static_cast<int>(vocab_size));
    }
    if (logprobs->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "sum_smaller_probs: logprobs last axis must be dense, stride[1] is %lld", 
                     static_cast<long long>(logprobs->stride[1]));
    }
    if (logprobs->stride[0] < vocab_size) {
        return failf(D41F_ERR_SHAPE,
                     "sum_smaller_probs: logprobs stride[0] %lld is smaller than the row width %d", 
                     static_cast<long long>(logprobs->stride[0]), static_cast<int>(vocab_size));
    }
    rc = require_vector_row_stride(logprobs, "logprobs");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(sample_results, "sample_results", kDtypeI32, num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(output, "output", kDtypeF32, num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }

    std::vector<float> sums(static_cast<size_t>(num_tokens));
    const int32_t *results = static_cast<const int32_t *>(sample_results->data);
    for (int64_t row = 0; row < num_tokens; ++row) {
        rc = sum_smaller_probs_row(static_cast<const float *>(logprobs->data) +
                                       row * logprobs->stride[0],
                                   logprobs->stride[1], vocab_size, results[row],
                                   &sums[static_cast<size_t>(row)]);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    float *destination = static_cast<float *>(output->data);
    for (int64_t row = 0; row < num_tokens; ++row) {
        destination[row] = sums[static_cast<size_t>(row)];
    }
    return D41F_OK;
}

// ---------------------------------------------------- apply_token_bitmask_by_step ---

int32_t d41f_apply_token_bitmask_by_step_ref(const d41f_tensor *logits, const d41f_tensor *bitmask,
                                         const d41f_tensor *indices, const d41f_tensor *ftp,
                                         int32_t vocab_size, int32_t has_ftp, int32_t step,
                                         void *stream) {
    (void)stream;

    if (vocab_size < 1) {
        return failf(D41F_ERR_INVALID,
                     "apply_token_bitmask: vocab_size must be >= 1, got %d",
                     static_cast<int>(vocab_size));
    }
    if (has_ftp != 0 && has_ftp != 1) {
        return failf(D41F_ERR_INVALID, "apply_token_bitmask: has_ftp must be 0 or 1, got %d",
                     static_cast<int>(has_ftp));
    }
    if (has_ftp != 0 && ftp == nullptr) {
        return failf(D41F_ERR_INVALID, "apply_token_bitmask: has_ftp requires the ftp descriptor");
    }
    if (has_ftp == 0 && ftp != nullptr) {
        return failf(D41F_ERR_INVALID, "apply_token_bitmask: ftp must be null when has_ftp is 0");
    }
    if (has_ftp != 0 && step < 0) {
        return failf(D41F_ERR_INVALID, "apply_token_bitmask: step must be >= 0, got %d",
                     static_cast<int>(step));
    }
    int32_t rc = require_desc(logits, "logits");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(logits, "logits", kDtypeF32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (logits->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "apply_token_bitmask: logits must be 2-D, got ndim %d",
                     static_cast<int>(logits->ndim));
    }
    if (logits->shape[1] != vocab_size) {
        return failf(D41F_ERR_SHAPE,
                     "apply_token_bitmask: logits has %lld columns, vocab_size is %d",
                     static_cast<long long>(logits->shape[1]), static_cast<int>(vocab_size));
    }
    if (logits->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "apply_token_bitmask: logits last axis must be dense, stride[1] is %lld",
                     static_cast<long long>(logits->stride[1]));
    }
    if (logits->stride[0] < vocab_size) {
        return failf(D41F_ERR_SHAPE,
                     "apply_token_bitmask: logits stride[0] %lld is smaller than the row width %d",
                     static_cast<long long>(logits->stride[0]), static_cast<int>(vocab_size));
    }
    const int64_t words_per_row = (static_cast<int64_t>(vocab_size) + 31) / 32;
    rc = require_desc(bitmask, "bitmask");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(bitmask, "bitmask", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (bitmask->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "apply_token_bitmask: bitmask must be 2-D, got ndim %d",
                     static_cast<int>(bitmask->ndim));
    }
    if (bitmask->shape[1] != words_per_row) {
        return failf(D41F_ERR_SHAPE,
                     "apply_token_bitmask: bitmask has %lld words per row, ceil(vocab/32) is %lld",
                     static_cast<long long>(bitmask->shape[1]),
                     static_cast<long long>(words_per_row));
    }
    if (bitmask->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "apply_token_bitmask: bitmask last axis must be dense, stride[1] is %lld",
                     static_cast<long long>(bitmask->stride[1]));
    }
    if (bitmask->stride[0] < words_per_row) {
        return failf(D41F_ERR_SHAPE,
                     "apply_token_bitmask: bitmask stride[0] %lld is smaller than %lld words",
                     static_cast<long long>(bitmask->stride[0]),
                     static_cast<long long>(words_per_row));
    }
    rc = require_desc(indices, "indices");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(indices, "indices", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (indices->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "apply_token_bitmask: indices must be 1-D, got ndim %d",
                     static_cast<int>(indices->ndim));
    }
    if (indices->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "apply_token_bitmask: indices must be contiguous, stride[0] is %lld",
                     static_cast<long long>(indices->stride[0]));
    }
    if (has_ftp != 0) {
        rc = require_desc(ftp, "ftp");
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dtype(ftp, "ftp", kDtypeI32);
        if (rc != D41F_OK) {
            return rc;
        }
        if (ftp->ndim != 1 || ftp->stride[0] != 1) {
            return failf(D41F_ERR_SHAPE, "apply_token_bitmask: ftp must be a contiguous 1-D i32");
        }
    }
    const int32_t *ftp_data =
        has_ftp != 0 ? static_cast<const int32_t *>(ftp->data) : nullptr;
    if (has_ftp != 0) {
        for (int64_t request = 0; request < ftp->shape[0]; ++request) {
            if (ftp_data[request] < 0 || ftp_data[request] > logits->shape[0]) {
                return failf(D41F_ERR_INVALID,
                             "apply_token_bitmask: ftp[%lld] = %d is outside [0, %lld]", 
                             static_cast<long long>(request), static_cast<int>(ftp_data[request]),
                             static_cast<long long>(logits->shape[0]));
            }
        }
    }

    // Validate every row before the first store: a rejected call must not leave a
    // half-masked logits buffer behind.
    const int64_t num_rows = indices->shape[0];
    std::vector<int32_t> targets(static_cast<size_t>(num_rows));
    std::vector<int32_t> requests(static_cast<size_t>(num_rows));
    for (int64_t row = 0; row < num_rows; ++row) {
        int64_t target = 0;
        int32_t request = 0;
        rc = bitmask_row_target(logits, indices, ftp, row, has_ftp, step, &target, &request);
        if (rc != D41F_OK) {
            return rc;
        }
        if (request >= bitmask->shape[0]) {
            return failf(D41F_ERR_INVALID,
                         "apply_token_bitmask: indices[%lld] = %d is outside the %lld bitmask rows",
                         static_cast<long long>(row), static_cast<int>(request),
                         static_cast<long long>(bitmask->shape[0]));
        }
        targets[static_cast<size_t>(row)] = static_cast<int32_t>(target);
        requests[static_cast<size_t>(row)] = request;
    }

    for (int64_t row = 0; row < num_rows; ++row) {
        const int32_t target = targets[static_cast<size_t>(row)];
        if (target < 0) {
            continue;  // upstream T.thread_return() before the tile load
        }
        const int32_t request = requests[static_cast<size_t>(row)];
        const uint32_t *mask_words = static_cast<const uint32_t *>(bitmask->data) +
                                     static_cast<int64_t>(request) * bitmask->stride[0];
        float *row_data = static_cast<float *>(logits->data) +
                          static_cast<int64_t>(target) * logits->stride[0];
        for (int32_t col = 0; col < vocab_size; ++col) {
            const uint32_t word = mask_words[col >> 5];
            if (((word >> (col & 31)) & 1u) == 0u) {
                row_data[col] = -INFINITY;
            }
        }
    }
    return D41F_OK;
}

// ---------------------------------------------------------------- fused_sample ---

int32_t d41f_fused_sample_ref(const d41f_fused_sample_args *args, void *stream) {
    (void)stream;

    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "fused_sample: args is null");
    }
    if (args->flags & ~(D41F_FUSED_SAMPLE_DO_SAMPLE | D41F_FUSED_SAMPLE_DO_REJECT_SAMPLING)) {
        return failf(D41F_ERR_INVALID, "fused_sample: unknown flags 0x%x",
                     static_cast<unsigned>(args->flags));
    }
    const bool do_sample = (args->flags & D41F_FUSED_SAMPLE_DO_SAMPLE) != 0;
    const bool do_reject = (args->flags & D41F_FUSED_SAMPLE_DO_REJECT_SAMPLING) != 0;
    if (do_reject && !do_sample) {
        return failf(D41F_ERR_INVALID,
                     "fused_sample: do_reject_sampling requires do_sample (upstream assert)");
    }
    if (args->vocab_size < 32) {
        return failf(D41F_ERR_INVALID,
                     "fused_sample: vocab_size must be >= 32 (upstream assert), got %d",
                     static_cast<int>(args->vocab_size));
    }
    if (args->rng_draws < 0) {
        return failf(D41F_ERR_INVALID, "fused_sample: rng_draws must be >= 0, got %lld",
                     static_cast<long long>(args->rng_draws));
    }

    SampleView view;
    view.vocab_size = args->vocab_size;
    view.seed_offset = args->seed_offset;
    view.do_sample = do_sample;
    view.do_reject = do_reject;

    int32_t rc = require_desc(args->logits, "logits");
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->logits->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "fused_sample: logits must be 2-D, got ndim %d",
                     static_cast<int>(args->logits->ndim));
    }
    view.total_q = args->logits->shape[0];
    view.vocab = args->logits->shape[1];
    if (view.vocab != args->vocab_size) {
        return failf(D41F_ERR_SHAPE, "fused_sample: logits has %lld columns, vocab_size is %d",
                     static_cast<long long>(view.vocab), static_cast<int>(args->vocab_size));
    }
    rc = require_matrix(args->logits, "logits", kDtypeF32, view.total_q, view.vocab);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_vector_row_stride(args->logits, "logits");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_matrix(args->logprobs, "logprobs", kDtypeF32, view.total_q, view.vocab);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_vector_row_stride(args->logprobs, "logprobs");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_desc(args->temperatures, "temperatures");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(args->temperatures, "temperatures", kDtypeF32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->temperatures->ndim != 1 || args->temperatures->shape[0] != view.total_q) {
        return failf(D41F_ERR_SHAPE, "fused_sample: temperatures must be 1-D of %lld elements",
                     static_cast<long long>(view.total_q));
    }
    rc = require_desc(args->top_p, "top_p");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(args->top_p, "top_p", kDtypeF32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->top_p->ndim != 1 || args->top_p->shape[0] != view.total_q) {
        return failf(D41F_ERR_SHAPE, "fused_sample: top_p must be 1-D of %lld elements",
                     static_cast<long long>(view.total_q));
    }
    rc = require_1d(args->top_k, "top_k", kDtypeI32, view.total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->sample_positions, "sample_positions", kDtypeI32, view.total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->is_verify, "is_verify", kDtypeU8, view.total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->seq_seeds, "seq_seeds", kDtypeU8, view.total_q * 8);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->lse_workspace, "lse_workspace", kDtypeF32, view.total_q * 2);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(args->candidate_token_ids, "candidate_token_ids", kDtypeI32, view.total_q);
    if (rc != D41F_OK) {
        return rc;
    }
    if (do_reject) {
        rc = require_desc(args->last_nextn_token_logprobs, "last_nextn_token_logprobs");
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->last_nextn_token_logprobs->ndim != 2 ||
            args->last_nextn_token_logprobs->shape[1] != view.vocab) {
            return failf(D41F_ERR_SHAPE,
                         "fused_sample: last_nextn_token_logprobs must be [pool_rows, %d]",
                         static_cast<int>(view.vocab));
        }
        rc = require_matrix(args->last_nextn_token_logprobs, "last_nextn_token_logprobs",
                            kDtypeF32, args->last_nextn_token_logprobs->shape[0], view.vocab);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_vector_row_stride(args->last_nextn_token_logprobs,
                                       "last_nextn_token_logprobs");
        if (rc != D41F_OK) {
            return rc;
        }
        view.pool_rows = args->last_nextn_token_logprobs->shape[0];
        rc = require_1d(args->mtp_info_read_rows, "mtp_info_read_rows", kDtypeI32, view.total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->last_next_n_token_ids, "last_next_n_token_ids", kDtypeI32,
                        view.pool_rows);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->accept_result_verify, "accept_result_verify", kDtypeU8, view.total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->draft_selected_logprobs, "draft_selected_logprobs", kDtypeF32,
                        view.total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_1d(args->accept_probs, "accept_probs", kDtypeF32, view.total_q);
        if (rc != D41F_OK) {
            return rc;
        }
        view.last_nextn = static_cast<const float *>(args->last_nextn_token_logprobs->data);
        view.last_nextn_stride = args->last_nextn_token_logprobs->stride[0];
        view.mtp_rows = static_cast<const int32_t *>(args->mtp_info_read_rows->data);
        view.last_ids = static_cast<const int32_t *>(args->last_next_n_token_ids->data);
        view.accept_result = static_cast<uint8_t *>(args->accept_result_verify->data);
        view.draft_selected = static_cast<float *>(args->draft_selected_logprobs->data);
        view.accept_probs = static_cast<float *>(args->accept_probs->data);
    }
    if (do_sample || do_reject) {
        rc = require_1d(args->rng_uniforms, "rng_uniforms", kDtypeU8, args->rng_draws * 8);
        if (rc != D41F_OK) {
            return rc;
        }
        view.draws = reinterpret_cast<const uint64_t *>(args->rng_uniforms->data);
        view.draw_count = args->rng_draws;
    }

    view.logits = static_cast<const float *>(args->logits->data);
    view.logits_stride = args->logits->stride[0];
    view.logprobs = static_cast<float *>(args->logprobs->data);
    view.logprobs_stride = args->logprobs->stride[0];
    view.temperatures = static_cast<const float *>(args->temperatures->data);
    view.temp_stride = args->temperatures->stride[0];
    view.top_p = static_cast<const float *>(args->top_p->data);
    view.p_stride = args->top_p->stride[0];
    view.top_k = static_cast<const int32_t *>(args->top_k->data);
    view.k_stride = args->top_k->stride[0];
    view.sample_positions = static_cast<const int32_t *>(args->sample_positions->data);
    view.seq_seeds = reinterpret_cast<const uint64_t *>(args->seq_seeds->data);
    view.is_verify = static_cast<const uint8_t *>(args->is_verify->data);
    view.candidate_token_ids = static_cast<int32_t *>(args->candidate_token_ids->data);
    view.lse_workspace = static_cast<float *>(args->lse_workspace->data);

    // Field values the kernels assume: masks are exactly 0/1 and every
    // mtp_info_read_rows entry addresses a pool row.
    for (int64_t row = 0; row < view.total_q; ++row) {
        const uint8_t verify = view.is_verify[row];
        if (verify != 0 && verify != 1) {
            return failf(D41F_ERR_INVALID, "fused_sample: is_verify[%lld] is %u, expected 0 or 1",
                         static_cast<long long>(row), static_cast<unsigned>(verify));
        }
        if (view.sample_positions[row] < 0) {
            return failf(D41F_ERR_INVALID,
                         "fused_sample: sample_positions[%lld] = %d must be >= 0",
                         static_cast<long long>(row),
                         static_cast<int>(view.sample_positions[row]));
        }
        if (view.do_reject) {
            const int32_t draft_row = view.mtp_rows[row];
            if (draft_row < 0 || draft_row >= view.pool_rows) {
                return failf(D41F_ERR_INVALID,
                             "fused_sample: mtp_info_read_rows[%lld] = %d is outside [0, %lld)",
                             static_cast<long long>(row), static_cast<int>(draft_row),
                             static_cast<long long>(view.pool_rows));
            }
            const int32_t draft_tid = view.last_ids[draft_row];
            if (draft_tid >= view.vocab_size) {
                return failf(D41F_ERR_INVALID,
                             "fused_sample: last_next_n_token_ids[%d] = %d is outside the %lld "
                             "vocabulary (or -1)",
                             static_cast<int>(draft_row), static_cast<int>(draft_tid),
                             static_cast<long long>(view.vocab));
            }
        }
        // NaN/+inf logits make the LSE assert fire on the device; reject early.
        const float *source = view.logits + row * view.logits_stride;
        for (int64_t col = 0; col < view.vocab; ++col) {
            if (std::isnan(source[col]) || source[col] == INFINITY) {
                return failf(D41F_ERR_INVALID,
                             "fused_sample: logits[%lld, %lld] is NaN or +inf", 
                             static_cast<long long>(row), static_cast<long long>(col));
            }
        }
    }

    rc = compute_lse(&view);
    if (rc != D41F_OK) {
        return rc;
    }

    SampleScratch scratch;
    RowResult result;
    // Dry pass: reproduces every device assert without storing anything.
    view.draw_cursor = 0;
    for (int64_t row = 0; row < view.total_q; ++row) {
        rc = sample_row(&view, &scratch, row, false, &result);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    const int64_t draws_needed = view.draw_cursor;

    // Write pass.
    view.draw_cursor = 0;
    for (int64_t row = 0; row < view.total_q; ++row) {
        rc = sample_row(&view, &scratch, row, true, &result);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (view.draw_cursor != draws_needed) {
        return failf(D41F_ERR_INVALID,
                     "fused_sample: the RNG stream is not deterministic (%lld vs %lld draws)",
                     static_cast<long long>(draws_needed),
                     static_cast<long long>(view.draw_cursor));
    }
    for (int64_t row = 0; row < view.total_q; ++row) {
        view.lse_workspace[row * 2] = view.lse[static_cast<size_t>(row * 2)];
        view.lse_workspace[row * 2 + 1] = view.lse[static_cast<size_t>(row * 2 + 1)];
    }
    return D41F_OK;
}

/* Weak oracle fallbacks for the three dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w4c_fused_cuda.cu) defines these entries
 * strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled kernel or is rejected with
 * D41F_ERR_UNSUPPORTED naming the tuple. Without the CUDA TU these weak
 * definitions are the only ones, so the entry is exactly the host reference the
 * mock build and the oracle unit tests use. The switch is link-time.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_sum_smaller_probs(const d41f_tensor *logprobs,
                                               const d41f_tensor *sample_results,
                                               d41f_tensor *output, int32_t vocab_size,
                                               void *stream) {
    return d41f_sum_smaller_probs_ref(logprobs, sample_results, output, vocab_size, stream);
}

D41F_WEAK_ORACLE int32_t d41f_apply_token_bitmask_by_step(
    const d41f_tensor *logits, const d41f_tensor *bitmask, const d41f_tensor *indices,
    const d41f_tensor *ftp, int32_t vocab_size, int32_t has_ftp, int32_t step, void *stream) {
    return d41f_apply_token_bitmask_by_step_ref(logits, bitmask, indices, ftp, vocab_size,
                                               has_ftp, step, stream);
}

D41F_WEAK_ORACLE int32_t d41f_fused_sample(const d41f_fused_sample_args *args, void *stream) {
    return d41f_fused_sample_ref(args, stream);
}

}  // extern "C"
