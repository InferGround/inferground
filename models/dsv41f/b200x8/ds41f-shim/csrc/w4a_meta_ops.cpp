// w4a_meta_ops.cpp - host reference for the "meta" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   store_mtp_info.py   store_mtp_info_tl(nextn, vocab_size, has_index, ...)
//                       -> d41f_store_mtp_info
//   candidate_blocks.py candidate_block_max_tl(max_model_len, block_size)
//                       -> d41f_candidate_block_max
//   candidate_blocks.py get_candidate_compact_lens_tl(topk_blocks, block_size)
//                       -> d41f_candidate_compact_lens
//   candidate_blocks.py restore_candidate_indices_inplace_tl(topk_tokens,
//                       topk_blocks, block_size, has_offset)
//                       -> d41f_candidate_restore_indices
//
// Contract: csrc/d41f_abi_w4a_meta.h. These bodies are the
// host oracle: they reproduce the per-element expressions, the int32 wrap and
// the guards of the TileLang kernels element for element, so a parity harness
// can compare them on any machine. Each entry names the kernel that replaces its
// loops once the CUDA backing lands; the entry name and signature do not change
// at that point. Every entry validates all descriptors and scalars before it
// writes anything, so a rejected call leaves the outputs untouched.

#include "d41f_abi.h"
#include "d41f_abi_w4a_meta.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeBF16 = 1;
constexpr int32_t kDtypeI32 = 5;

// candidate_block_max_tl packs 2 requests per CTA and gives each request
// 2 * 8192 tokens of work, so one task tile is 16384 tokens. The constant is
// part of the task-id encoding, not an ABI scalar (see the header).
constexpr int64_t kRequestTileTokens = 2 * 8192;
constexpr int64_t kRequestsPerCta = 2;

// Largest finite bf16 value (0x7F7F); the upstream call wrapper clamps every
// block score to it, so +inf logits cannot leak into block_scores.
constexpr uint16_t kBF16MaxBits = 0x7F7F;
constexpr uint16_t kBF16PosInfBits = 0x7F80;
constexpr uint16_t kBF16NegInfBits = 0xFF80;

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
        case kDtypeI32:
            return "i32";
        default:
            return "other";
    }
}

// The device kernels compute in int32 and the TileLang reducers wrap on
// overflow; the host reference must do the same instead of widening.
int32_t i32_add(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
}

int32_t i32_sub(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
}

int32_t i32_mul(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) * static_cast<uint32_t>(rhs));
}

// bf16 is the high half of an f32. The host reference only converts values that
// are exactly bf16-representable (the inputs, the two infinities and
// kBF16MaxBits), so both directions are exact and the truncating conversion is
// all that is needed.
float bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

uint16_t f32_to_bf16_bits(float value) {
    uint32_t word = 0;
    std::memcpy(&word, &value, sizeof(word));
    return static_cast<uint16_t>(word >> 16);
}

int64_t ceildiv(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

int64_t align_up(int64_t value, int64_t multiple) {
    return ceildiv(value, multiple) * multiple;
}

// Descriptor gate shared by every entry: null, well formed, group dtype, rank.
// d41f_check_tensor owns the reason for a malformed descriptor.
int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    // Name the argument for the two conditions the generic checker reports
    // without context; the remaining checks already say what is wrong.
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

// 1-D, contiguous, length not pinned (the caller reads shape[0] afterwards).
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

// 1-D, contiguous, exactly `length` elements.
int32_t require_vector(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t length) {
    int32_t rc = require_flat(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != length) {
        return failf(D41F_ERR_SHAPE, "%s: expected %lld elements, got %lld", role,
                     static_cast<long long>(length),
                     static_cast<long long>(tensor->shape[0]));
    }
    return D41F_OK;
}

// 1-D output capacity: at least `length` elements. Entries past the logical end
// are documented as untouched.
int32_t require_capacity(const d41f_tensor *tensor, const char *role, int32_t dtype,
                         int64_t length) {
    int32_t rc = require_flat(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] < length) {
        return failf(D41F_ERR_SHAPE, "%s: needs at least %lld elements, got %lld", role,
                     static_cast<long long>(length),
                     static_cast<long long>(tensor->shape[0]));
    }
    return D41F_OK;
}

// 2-D, row-major, shape not pinned (the caller reads shape[0] afterwards).
int32_t require_rows(const d41f_tensor *tensor, const char *role, int32_t dtype) {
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

// 2-D, exact shape, row-major with a possible row pad.
int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t rows,
                       int64_t cols) {
    int32_t rc = require_tensor(tensor, role, dtype, 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        return failf(D41F_ERR_SHAPE, "%s: expected [%lld,%lld], got [%lld,%lld]", role,
                     static_cast<long long>(rows), static_cast<long long>(cols),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]));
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

// 3-D, exact shape, row-major with a possible row pad.
int32_t require_batch(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t dim0,
                      int64_t dim1, int64_t dim2) {
    int32_t rc = require_tensor(tensor, role, dtype, 3);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != dim0 || tensor->shape[1] != dim1 || tensor->shape[2] != dim2) {
        return failf(D41F_ERR_SHAPE, "%s: expected [%lld,%lld,%lld], got [%lld,%lld,%lld]", role,
                     static_cast<long long>(dim0), static_cast<long long>(dim1),
                     static_cast<long long>(dim2), static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    if (tensor->stride[2] != 1 || tensor->stride[1] < tensor->shape[2] ||
        tensor->stride[0] < tensor->shape[1] * tensor->stride[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: row-major layout required, got stride (%lld,%lld,%lld)", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->stride[2]));
    }
    return D41F_OK;
}

int32_t require_flag(int32_t value, const char *name) {
    if (value != 0 && value != 1) {
        return failf(D41F_ERR_INVALID, "%s must be 0 or 1, got %d", name,
                     static_cast<int>(value));
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_store_mtp_info_ref(const d41f_tensor *write_slots, const d41f_tensor *token_ids,
                            const d41f_tensor *logprobs, const d41f_tensor *logprobs_index,
                            const d41f_tensor *confidence, d41f_tensor *token_ids_pool,
                            d41f_tensor *logprobs_pool, d41f_tensor *logprobs_index_pool,
                            d41f_tensor *confidence_pool, int32_t nextn, int32_t vocab_size,
                            int32_t has_index, int32_t has_confidence, void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    int32_t rc = require_flag(has_index, "store_mtp_info: has_index");
    if (rc == D41F_OK) {
        rc = require_flag(has_confidence, "store_mtp_info: has_confidence");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (nextn < 1) {
        return failf(D41F_ERR_INVALID, "store_mtp_info: nextn must be positive, got %d",
                     static_cast<int>(nextn));
    }
    if (vocab_size < 1) {
        return failf(D41F_ERR_INVALID, "store_mtp_info: vocab_size must be positive, got %d",
                     static_cast<int>(vocab_size));
    }

    rc = require_flat(write_slots, "store_mtp_info: write_slots", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t req_cnt = write_slots->shape[0];

    rc = require_matrix(token_ids, "store_mtp_info: token_ids", kDtypeI32, req_cnt, nextn);
    if (rc == D41F_OK) {
        rc = require_batch(logprobs, "store_mtp_info: logprobs", kDtypeF32, req_cnt, nextn,
                           vocab_size);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_index != 0) {
        rc = require_batch(logprobs_index, "store_mtp_info: logprobs_index", kDtypeI32, req_cnt,
                           nextn, vocab_size);
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (logprobs_index != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "store_mtp_info: has_index is 0 but logprobs_index is not null");
    }
    if (has_confidence != 0) {
        rc = require_matrix(confidence, "store_mtp_info: confidence", kDtypeF32, req_cnt, nextn);
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (confidence != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "store_mtp_info: has_confidence is 0 but confidence is not null");
    }

    // The pool row count is carried by logprobs_pool; the other pools must agree.
    rc = require_tensor(logprobs_pool, "store_mtp_info: logprobs_pool", kDtypeF32, 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (logprobs_pool->shape[1] != vocab_size) {
        return failf(D41F_ERR_SHAPE,
                     "store_mtp_info: logprobs_pool must have vocab_size %d columns, got %lld",
                     static_cast<int>(vocab_size),
                     static_cast<long long>(logprobs_pool->shape[1]));
    }
    if (logprobs_pool->stride[1] != 1 || logprobs_pool->stride[0] < logprobs_pool->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "store_mtp_info: logprobs_pool row-major layout required, got stride "
                     "(%lld,%lld)",
                     static_cast<long long>(logprobs_pool->stride[0]),
                     static_cast<long long>(logprobs_pool->stride[1]));
    }
    const int64_t pool_rows = logprobs_pool->shape[0];

    rc = require_vector(token_ids_pool, "store_mtp_info: token_ids_pool", kDtypeI32, pool_rows);
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_index != 0) {
        rc = require_matrix(logprobs_index_pool, "store_mtp_info: logprobs_index_pool",
                            kDtypeI32, pool_rows, vocab_size);
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (logprobs_index_pool != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "store_mtp_info: has_index is 0 but logprobs_index_pool is not null");
    }
    if (has_confidence != 0) {
        rc = require_vector(confidence_pool, "store_mtp_info: confidence_pool", kDtypeF32,
                            pool_rows);
        if (rc != D41F_OK) {
            return rc;
        }
    } else if (confidence_pool != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "store_mtp_info: has_confidence is 0 but confidence_pool is not null");
    }

    if (pool_rows % nextn != 0) {
        return failf(D41F_ERR_SHAPE,
                     "store_mtp_info: pool_rows %lld is not a multiple of nextn %d",
                     static_cast<long long>(pool_rows), static_cast<int>(nextn));
    }
    const int64_t slot_count = pool_rows / nextn;

    // Validate every slot before writing: a negative or out-of-range slot would
    // send the pool writes outside the buffer, and a rejected call must leave
    // the pools unchanged.
    const int32_t *slots = static_cast<const int32_t *>(write_slots->data);
    for (int64_t req = 0; req < req_cnt; ++req) {
        const int64_t slot = slots[req];
        if (slot < 0 || slot >= slot_count) {
            return failf(D41F_ERR_INVALID,
                         "store_mtp_info: write_slots[%lld]=%lld is outside [0,%lld)",
                         static_cast<long long>(req), static_cast<long long>(slot),
                         static_cast<long long>(slot_count));
        }
    }

    const int32_t *token_ids_data = static_cast<const int32_t *>(token_ids->data);
    const float *logprobs_data = static_cast<const float *>(logprobs->data);
    const int32_t *index_data =
        (has_index != 0) ? static_cast<const int32_t *>(logprobs_index->data) : nullptr;
    const float *confidence_data =
        (has_confidence != 0) ? static_cast<const float *>(confidence->data) : nullptr;
    int32_t *tokens_out = static_cast<int32_t *>(token_ids_pool->data);
    float *logprobs_out = static_cast<float *>(logprobs_pool->data);
    int32_t *index_out =
        (has_index != 0) ? static_cast<int32_t *>(logprobs_index_pool->data) : nullptr;
    float *confidence_out =
        (has_confidence != 0) ? static_cast<float *>(confidence_pool->data) : nullptr;

    // CUDA backing: store_mtp_info_tl(nextn, vocab_size, has_index,
    // has_confidence) takes over here. Upstream launches req_cnt * nextn CTAs of
    // 256 threads (vocab_size <= 4096) or 512 threads and copies
    // ceildiv(vocab_size, B) tiles of B = min(threads * 16,
    // next_pow2(vocab_size)) elements per row with a predicate on the last tile.
    // The host reference copies each row once: every (request, step) writes a
    // distinct pool row, so the copy order does not change the result.
    for (int64_t req = 0; req < req_cnt; ++req) {
        const int32_t slot = slots[req];
        if (slot == 0) {
            continue;  // reserved padding row: skip the whole request
        }
        const int64_t base = static_cast<int64_t>(slot) * nextn;
        // token_ids/confidence are written by the step == 0 CTA only.
        int32_t *tokens_dst = tokens_out + base;
        const int32_t *tokens_src = token_ids_data + req * token_ids->stride[0];
        for (int64_t step = 0; step < nextn; ++step) {
            tokens_dst[step] = tokens_src[step];
        }
        if (has_confidence != 0) {
            float *confidence_dst = confidence_out + base;
            const float *confidence_src = confidence_data + req * confidence->stride[0];
            for (int64_t step = 0; step < nextn; ++step) {
                confidence_dst[step] = confidence_src[step];
            }
        }
        for (int64_t step = 0; step < nextn; ++step) {
            const int64_t pool_row = base + step;
            const float *logprobs_src =
                logprobs_data + req * logprobs->stride[0] + step * logprobs->stride[1];
            float *logprobs_dst = logprobs_out + pool_row * logprobs_pool->stride[0];
            for (int64_t col = 0; col < vocab_size; ++col) {
                logprobs_dst[col] = logprobs_src[col];
            }
            if (has_index != 0) {
                const int32_t *index_src =
                    index_data + req * logprobs_index->stride[0] +
                    step * logprobs_index->stride[1];
                int32_t *index_dst = index_out + pool_row * logprobs_index_pool->stride[0];
                for (int64_t col = 0; col < vocab_size; ++col) {
                    index_dst[col] = index_src[col];
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_candidate_block_max_ref(const d41f_tensor *logits, const d41f_tensor *valid_lens,
                                 d41f_tensor *block_scores, d41f_tensor *valid_blocks,
                                 d41f_tensor *task_ids, d41f_tensor *num_tasks,
                                 int32_t max_model_len, int32_t block_size, void *stream) {
    (void)stream;  // see d41f_store_mtp_info

    if (max_model_len < 1) {
        return failf(D41F_ERR_INVALID, "candidate_block_max: max_model_len must be positive, got %d",
                     static_cast<int>(max_model_len));
    }
    if (block_size < 1 || static_cast<int64_t>(block_size) > kRequestTileTokens) {
        return failf(D41F_ERR_INVALID,
                     "candidate_block_max: block_size must be in [1,%lld], got %d",
                     static_cast<long long>(kRequestTileTokens), static_cast<int>(block_size));
    }

    int32_t rc = require_flat(valid_lens, "candidate_block_max: valid_lens", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_rows = valid_lens->shape[0];
    const int64_t max_len = max_model_len;
    const int64_t num_blocks = ceildiv(max_len, block_size);

    rc = require_matrix(logits, "candidate_block_max: logits", kDtypeBF16, num_rows, max_len);
    if (rc == D41F_OK) {
        rc = require_matrix(block_scores, "candidate_block_max: block_scores", kDtypeBF16, num_rows,
                            num_blocks);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    // The device prep kernel walks the declared valid_blocks size in 2-row
    // chunks (the chunk-start guard is `< valid_blocks->shape[0]`), so an odd
    // declared size lets the last chunk write one element past the end; the
    // reduce kernel also reads the two valid_blocks entries of every 2-row
    // group. Upstream therefore rounds the buffer up to align(num_rows,4) and
    // assumes the size is a multiple of 4. The ABI requires the same, so a
    // caller cannot rely on allocation padding: the entry rejects a buffer that
    // is too small (or whose declared size is not a multiple of 4) before any
    // write. block_scores, task_ids and num_tasks need no such padding: the
    // reduce store is predicated on row < num_rows and the task-table writes are
    // bounded by num_tasks.
    rc = require_flat(valid_blocks, "candidate_block_max: valid_blocks", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t valid_blocks_required = align_up(num_rows, 4);
    const int64_t valid_blocks_declared = valid_blocks->shape[0];
    if (valid_blocks_declared % 4 != 0 || valid_blocks_declared < valid_blocks_required) {
        return failf(D41F_ERR_SHAPE,
                     "candidate_block_max: valid_blocks needs align(num_rows,4)=%lld entries "
                     "and a size that is a multiple of 4, got %lld",
                     static_cast<long long>(valid_blocks_required),
                     static_cast<long long>(valid_blocks_declared));
    }
    rc = require_vector(num_tasks, "candidate_block_max: num_tasks", kDtypeI32, 1);
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t blocks_per_request = kRequestTileTokens / block_size;
    const int64_t tokens_per_request = blocks_per_request * block_size;
    const int64_t max_tasks_per_group = ceildiv(max_len, tokens_per_request);
    const int64_t num_groups = ceildiv(num_rows, kRequestsPerCta);
    const int64_t task_capacity = num_groups * max_tasks_per_group;
    rc = require_capacity(task_ids, "candidate_block_max: task_ids", kDtypeI32, task_capacity);
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *valid_lens_data = static_cast<const int32_t *>(valid_lens->data);
    for (int64_t row = 0; row < num_rows; ++row) {
        const int64_t value = valid_lens_data[row];
        if (value < 0 || value > max_len) {
            return failf(D41F_ERR_INVALID,
                         "candidate_block_max: valid_lens[%lld]=%lld is outside [0,%lld]",
                         static_cast<long long>(row), static_cast<long long>(value),
                         static_cast<long long>(max_len));
        }
    }

    const uint16_t *logits_data = static_cast<const uint16_t *>(logits->data);
    uint16_t *block_scores_data = static_cast<uint16_t *>(block_scores->data);
    int32_t *valid_blocks_data = static_cast<int32_t *>(valid_blocks->data);
    const float kF32Max = bf16_to_f32(kBF16MaxBits);
    const float plus_inf = bf16_to_f32(kBF16PosInfBits);
    const float minus_inf = bf16_to_f32(kBF16NegInfBits);

    // CUDA backing: candidate_block_max_tl(max_model_len, block_size) takes over
    // here with the 1024-thread CTA that reduces 2 requests x
    // blocks_per_request blocks per tile; the grid order does not matter, so the
    // host reference walks the rows once.
    for (int64_t row = 0; row < num_rows; ++row) {
        const int64_t valid_len = valid_lens_data[row];
        const int64_t valid_count = ceildiv(valid_len, block_size);
        valid_blocks_data[row] =
            static_cast<int32_t>(valid_count < num_blocks ? valid_count : num_blocks);
        const uint16_t *logits_row = logits_data + row * logits->stride[0];
        uint16_t *scores_row = block_scores_data + row * block_scores->stride[0];
        for (int64_t block = 0; block < num_blocks; ++block) {
            const int64_t col_start = block * block_size;
            const int64_t col_end = col_start + block_size;
            // Columns at or past valid_len are padding: they are masked to -inf
            // exactly like the upstream call wrapper does, and col_end is also
            // clamped to max_model_len because the logits row ends there.
            const int64_t stop = (col_end < valid_len) ? col_end : valid_len;
            float best = minus_inf;
            for (int64_t col = col_start; col < stop; ++col) {
                const float value = bf16_to_f32(logits_row[col]);
                if (value > best) {
                    best = value;
                }
            }
            if (best > kF32Max) {
                best = kF32Max;
            }
            // The partial block is always the last valid one, so it is never
            // observable through the mask; the +inf marker makes candidate
            // selection include it.
            if (valid_len > 0 && block == valid_count - 1) {
                best = plus_inf;
            }
            scores_row[block] = f32_to_bf16_bits(best);
        }
    }

    // The prep kernel writes every declared valid_blocks entry: rows at or past
    // num_rows keep a zero group length, so their value is 0. Mirror that here
    // so the host oracle and the device are byte-exact over the whole
    // align(num_rows,4) buffer the contract requires.
    for (int64_t row = num_rows; row < valid_blocks_declared; ++row) {
        valid_blocks_data[row] = 0;
    }

    // CUDA backing: the 128-thread prep kernel builds the same compacted task
    // table. Group g packs rows 2g and 2g+1; its task count follows the longer
    // of the two rows and the table is the exclusive prefix sum of those
    // counts, laid out group by group.
    int32_t *task_ids_data = static_cast<int32_t *>(task_ids->data);
    int64_t total_tasks = 0;
    for (int64_t group = 0; group < num_groups; ++group) {
        const int64_t first = group * kRequestsPerCta;
        int64_t group_max = valid_lens_data[first];
        if (first + 1 < num_rows && valid_lens_data[first + 1] > group_max) {
            group_max = valid_lens_data[first + 1];
        }
        const int64_t count = ceildiv(group_max, tokens_per_request);
        for (int64_t task = 0; task < count; ++task) {
            task_ids_data[total_tasks + task] =
                static_cast<int32_t>(group * max_tasks_per_group + task);
        }
        total_tasks += count;
    }
    static_cast<int32_t *>(num_tasks->data)[0] = static_cast<int32_t>(total_tasks);

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_candidate_compact_lens_ref(const d41f_tensor *candidate_blocks,
                                    const d41f_tensor *valid_lens, d41f_tensor *compact_lens,
                                    int32_t topk_blocks, int32_t block_size, void *stream) {
    (void)stream;  // see d41f_store_mtp_info

    if (topk_blocks < 1) {
        return failf(D41F_ERR_INVALID, "candidate_compact_lens: topk_blocks must be positive, got %d",
                     static_cast<int>(topk_blocks));
    }
    if (block_size < 1) {
        return failf(D41F_ERR_INVALID, "candidate_compact_lens: block_size must be positive, got %d",
                     static_cast<int>(block_size));
    }

    int32_t rc = require_flat(valid_lens, "candidate_compact_lens: valid_lens", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_rows = valid_lens->shape[0];
    rc = require_matrix(candidate_blocks, "candidate_compact_lens: candidate_blocks", kDtypeI32,
                        num_rows, topk_blocks);
    if (rc == D41F_OK) {
        rc = require_vector(compact_lens, "candidate_compact_lens: compact_lens", kDtypeI32,
                            num_rows);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *candidates = static_cast<const int32_t *>(candidate_blocks->data);
    const int32_t *valid_lens_data = static_cast<const int32_t *>(valid_lens->data);
    int32_t *compact_data = static_cast<int32_t *>(compact_lens->data);

    // CUDA backing: get_candidate_compact_lens_tl(topk_blocks, block_size) takes
    // over here; one 32-thread CTA per row reduces 128 candidate slots per
    // chunk. The int32 accumulation below matches the device reducer, including
    // its wraparound.
    for (int64_t row = 0; row < num_rows; ++row) {
        const int32_t valid_len = valid_lens_data[row];
        const int32_t *candidate_row = candidates + row * candidate_blocks->stride[0];
        int32_t token_sum = 0;
        for (int64_t slot = 0; slot < topk_blocks; ++slot) {
            const int32_t block_id = candidate_row[slot];
            if (block_id < 0) {
                continue;
            }
            int32_t remaining = i32_sub(valid_len, i32_mul(block_id, block_size));
            if (remaining < 0) {
                remaining = 0;
            } else if (remaining > block_size) {
                remaining = block_size;
            }
            token_sum = i32_add(token_sum, remaining);
        }
        compact_data[row] = token_sum;
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_candidate_restore_indices_ref(d41f_tensor *compact_indices,
                                       const d41f_tensor *candidate_blocks,
                                       const d41f_tensor *output_idx_offset, int32_t topk_tokens,
                                       int32_t topk_blocks, int32_t block_size,
                                       int32_t has_offset, void *stream) {
    (void)stream;  // see d41f_store_mtp_info

    if (topk_tokens < 1) {
        return failf(D41F_ERR_INVALID,
                     "candidate_restore_indices: topk_tokens must be positive, got %d",
                     static_cast<int>(topk_tokens));
    }
    if (topk_blocks < 1) {
        return failf(D41F_ERR_INVALID,
                     "candidate_restore_indices: topk_blocks must be positive, got %d",
                     static_cast<int>(topk_blocks));
    }
    if (block_size < 1) {
        return failf(D41F_ERR_INVALID,
                     "candidate_restore_indices: block_size must be positive, got %d",
                     static_cast<int>(block_size));
    }
    int32_t rc = require_flag(has_offset, "candidate_restore_indices: has_offset");
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_rows(candidate_blocks, "candidate_restore_indices: candidate_blocks", kDtypeI32);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_rows = candidate_blocks->shape[0];
    rc = require_matrix(compact_indices, "candidate_restore_indices: compact_indices", kDtypeI32,
                        num_rows, topk_tokens);
    if (rc == D41F_OK) {
        rc = require_matrix(candidate_blocks, "candidate_restore_indices: candidate_blocks",
                            kDtypeI32, num_rows, topk_blocks);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_offset != 0) {
        rc = require_vector(output_idx_offset, "candidate_restore_indices: output_idx_offset",
                            kDtypeI32, num_rows);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    const int64_t capacity = static_cast<int64_t>(topk_blocks) * block_size;
    const int32_t *candidates = static_cast<const int32_t *>(candidate_blocks->data);
    const int32_t *offsets =
        (has_offset != 0) ? static_cast<const int32_t *>(output_idx_offset->data) : nullptr;
    int32_t *indices = static_cast<int32_t *>(compact_indices->data);

    // CUDA backing: restore_candidate_indices_inplace_tl(topk_tokens, topk_blocks,
    // block_size, has_offset) takes over here; one CTA per (512-token chunk,
    // row) reads the chunk, restores it and writes it back, so the host
    // reference is the same read-modify-write per element.
    for (int64_t row = 0; row < num_rows; ++row) {
        const int32_t offset = (offsets != nullptr) ? offsets[row] : 0;
        const int32_t *candidate_row = candidates + row * candidate_blocks->stride[0];
        int32_t *index_row = indices + row * compact_indices->stride[0];
        for (int64_t token = 0; token < topk_tokens; ++token) {
            const int32_t compact_idx = index_row[token];
            int32_t restored = -1;
            if (compact_idx >= 0 && static_cast<int64_t>(compact_idx) < capacity) {
                const int64_t slot = compact_idx / block_size;
                const int32_t block_id = candidate_row[slot];
                if (block_id >= 0) {
                    restored = i32_add(i32_mul(block_id, block_size),
                                       static_cast<int32_t>(compact_idx % block_size));
                    if (has_offset != 0) {
                        restored = i32_add(restored, offset);
                    }
                }
            }
            index_row[token] = restored;
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

}  // extern "C"
