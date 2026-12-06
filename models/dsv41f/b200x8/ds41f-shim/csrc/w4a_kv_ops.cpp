/* w4a_kv_ops.cpp - host reference for the "kv" group (get_kv_index.py).
 *
 * Contract: csrc/d41f_abi_w4a_kv.h.
 *
 * Two entries:
 *   - d41f_load_kv_index: expand per-row (offset, len) into kv index rows;
 *   - d41f_dflash_get_input: draft-token metadata plus one kv index row per
 *     (request, draft slot).
 *
 * These bodies are host loops that mirror the TileLang kernels element for
 * element, because the mock build has no CUDA backend. The per-element
 * expressions, the validation and the ABI stay unchanged when the CUDA body
 * replaces them. CUDA takeover: the first entry maps to one CTA per row (grid
 * n, 128 threads, 1024 columns per tile); the second maps to one CTA per
 * (request, draft slot) (grid real_cnt x dflash_block_size, 32 threads, 128
 * columns per tile). Both write only the elements described here.
 */

#include "d41f_abi.h"
#include "d41f_abi_w4a_kv.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>

namespace {

/* Formats the reason and leaves it in the shim's single thread-local slot. */
int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* Row-major contiguous for the first `ndim` dims. The CUDA kernels consume
 * contiguous buffers, so a strided view is rejected instead of mis-indexed. */
bool is_contiguous(const d41f_tensor *tensor) {
    int64_t expected = 1;
    for (int32_t i = tensor->ndim - 1; i >= 0; --i) {
        if (tensor->stride[i] != expected) {
            return false;
        }
        expected *= tensor->shape[i];
    }
    return true;
}

/* Non-null, well formed, `dtype_code` and contiguous. d41f_check_tensor owns
 * the reason for a malformed descriptor. */
int32_t require_dtype(const d41f_tensor *tensor, const char *name, int32_t dtype_code,
                      const char *dtype_name) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s is null", name);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != dtype_code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s must be %s (dtype %d), got %d", name, dtype_name,
                     dtype_code, tensor->dtype);
    }
    if (!is_contiguous(tensor)) {
        return failf(D41F_ERR_UNSUPPORTED, "%s must be contiguous", name);
    }
    return D41F_OK;
}

int32_t require_i32(const d41f_tensor *tensor, const char *name) {
    return require_dtype(tensor, name, D41F_DTYPE_I32, "i32");
}

/* The two mask outputs are one-byte booleans (D41F_DTYPE_U8, values 0/1). */
int32_t require_u8(const d41f_tensor *tensor, const char *name) {
    return require_dtype(tensor, name, D41F_DTYPE_U8, "u8");
}

int32_t require_1d(const d41f_tensor *tensor, const char *name) {
    if (tensor->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "%s must be 1-D, got ndim %d", name, tensor->ndim);
    }
    return D41F_OK;
}

int32_t require_same_shape(const d41f_tensor *a, const char *a_name, const d41f_tensor *b,
                           const char *b_name) {
    if (a->ndim != b->ndim) {
        return failf(D41F_ERR_SHAPE, "%s and %s must have the same rank", a_name, b_name);
    }
    for (int32_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return failf(D41F_ERR_SHAPE,
                         "%s and %s shapes disagree on dim %d (%lld vs %lld)", a_name, b_name, i,
                         static_cast<long long>(a->shape[i]),
                         static_cast<long long>(b->shape[i]));
        }
    }
    return D41F_OK;
}

/* The single-source expansion of one column. `table` is null unless the paged
 * mode is active; col is only evaluated below `length`, exactly like upstream,
 * so no caller can trigger an out-of-range table read through this entry. */
inline int32_t kv_index_value(int32_t offset, int32_t length, int64_t col, int32_t block_size,
                              const int32_t *table, int64_t table_stride) {
    if (col >= length) {
        return -1;
    }
    const int64_t pos = static_cast<int64_t>(offset) + col;
    if (table != nullptr) {
        const int64_t block = pos / block_size;
        return static_cast<int32_t>(static_cast<int64_t>(table[block * table_stride]) * block_size +
                                    pos % block_size);
    }
    if (block_size == 0) {
        return static_cast<int32_t>(pos);
    }
    const int64_t base = (static_cast<int64_t>(offset) / block_size) * block_size;
    return static_cast<int32_t>(base + pos % block_size);
}

}  // namespace

extern "C" {

int32_t d41f_load_kv_index_ref(const d41f_tensor *kv_index_offset_len,
                           const d41f_tensor *flatten_block_tables,
                           d41f_tensor *kv_index, int32_t index_length, int32_t block_size,
                           int32_t has_block_tables, void *stream) {
    (void)stream;

    int32_t rc = require_i32(kv_index_offset_len, "load_kv_index: kv_index_offset_len");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(kv_index, "load_kv_index: kv_index");
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_block_tables != 0 && has_block_tables != 1) {
        return failf(D41F_ERR_INVALID, "load_kv_index: has_block_tables must be 0 or 1, got %d",
                     has_block_tables);
    }
    if (has_block_tables) {
        rc = require_i32(flatten_block_tables, "load_kv_index: flatten_block_tables");
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (kv_index_offset_len->ndim != 2 || kv_index_offset_len->shape[1] != 2) {
        return failf(D41F_ERR_SHAPE,
                     "load_kv_index: kv_index_offset_len must be (n, 2), got ndim %d with last "
                     "dim %lld",
                     kv_index_offset_len->ndim,
                     static_cast<long long>(kv_index_offset_len->ndim == 2
                                                ? kv_index_offset_len->shape[1]
                                                : 0));
    }
    if (kv_index->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "load_kv_index: kv_index must be 2-D, got ndim %d",
                     kv_index->ndim);
    }
    if (index_length <= 0 || kv_index->shape[1] != index_length) {
        return failf(D41F_ERR_SHAPE,
                     "load_kv_index: index_length %d does not match the kv_index width %lld",
                     index_length, static_cast<long long>(kv_index->shape[1]));
    }
    if (kv_index->shape[0] != kv_index_offset_len->shape[0]) {
        return failf(D41F_ERR_SHAPE,
                     "load_kv_index: kv_index has %lld rows but kv_index_offset_len has %lld",
                     static_cast<long long>(kv_index->shape[0]),
                     static_cast<long long>(kv_index_offset_len->shape[0]));
    }
    if (block_size < 0) {
        return failf(D41F_ERR_INVALID, "load_kv_index: block_size must be >= 0, got %d",
                     block_size);
    }
    if (has_block_tables && block_size == 0) {
        return failf(D41F_ERR_INVALID,
                     "load_kv_index: has_block_tables requires block_size > 0");
    }
    if (has_block_tables && flatten_block_tables->ndim != 1) {
        return failf(D41F_ERR_SHAPE,
                     "load_kv_index: flatten_block_tables must be 1-D, got ndim %d",
                     flatten_block_tables->ndim);
    }

    const int64_t rows = kv_index->shape[0];
    const int64_t width = kv_index->shape[1];
    const int32_t *offset_len = static_cast<const int32_t *>(kv_index_offset_len->data);
    const int32_t *table =
        has_block_tables ? static_cast<const int32_t *>(flatten_block_tables->data) : nullptr;
    const int64_t table_stride = has_block_tables ? flatten_block_tables->stride[0] : 1;
    const int64_t num_blocks = has_block_tables ? flatten_block_tables->shape[0] : 0;
    int32_t *out = static_cast<int32_t *>(kv_index->data);

    /* Pass 1 validates every row before anything is written, so a rejection
     * never leaves a half-filled output behind. The bound is the highest block
     * the kernel can read: the last column below `length` (clamped to the row
     * width) sits at offset + used - 1. */
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t offset = offset_len[r * 2];
        const int32_t length = offset_len[r * 2 + 1];
        if (offset < 0 || length < 0) {
            return failf(D41F_ERR_INVALID,
                         "load_kv_index: row %lld has offset %d and len %d; both must be >= 0",
                         static_cast<long long>(r), offset, length);
        }
        if (!has_block_tables) {
            continue;
        }
        const int64_t used = length < width ? length : width;
        if (used == 0) {
            continue;
        }
        const int64_t last_block =
            (static_cast<int64_t>(offset) + used - 1) / static_cast<int64_t>(block_size);
        if (last_block >= num_blocks) {
            return failf(D41F_ERR_SHAPE,
                         "load_kv_index: block table has %lld entries but row %lld needs block "
                         "%lld",
                         static_cast<long long>(num_blocks), static_cast<long long>(r),
                         static_cast<long long>(last_block));
        }
    }

    /* Pass 2 is the host stand-in for the kernel body. */
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t offset = offset_len[r * 2];
        const int32_t length = offset_len[r * 2 + 1];
        for (int64_t col = 0; col < width; ++col) {
            out[r * width + col] =
                kv_index_value(offset, length, col, block_size, table, table_stride);
        }
    }
    return D41F_OK;
}

int32_t d41f_dflash_get_input_ref(
    const d41f_tensor *slot_mapping_swa, const d41f_tensor *positions, const d41f_tensor *ftp,
    const d41f_tensor *last_valid_offset, d41f_tensor *newx_slot_mapping_out,
    d41f_tensor *positions_out, d41f_tensor *input_ids_out, d41f_tensor *valid_token_mask_out,
    d41f_tensor *gate_force_random_out, d41f_tensor *kv_index_out, int32_t swa_block_size,
    int32_t padded_kv_len, int32_t has_valid_token_mask, int32_t has_gate_force_random,
    int32_t kv_len, int32_t window_size, void *stream) {
    (void)stream;

    int32_t rc = require_i32(slot_mapping_swa, "dflash_get_input: slot_mapping_swa");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(positions, "dflash_get_input: positions");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(ftp, "dflash_get_input: ftp");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(last_valid_offset, "dflash_get_input: last_valid_offset");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(newx_slot_mapping_out, "dflash_get_input: newx_slot_mapping_out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(positions_out, "dflash_get_input: positions_out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(input_ids_out, "dflash_get_input: input_ids_out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_i32(kv_index_out, "dflash_get_input: kv_index_out");
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_valid_token_mask != 0 && has_valid_token_mask != 1) {
        return failf(D41F_ERR_INVALID,
                     "dflash_get_input: has_valid_token_mask must be 0 or 1, got %d",
                     has_valid_token_mask);
    }
    if (has_gate_force_random != 0 && has_gate_force_random != 1) {
        return failf(D41F_ERR_INVALID,
                     "dflash_get_input: has_gate_force_random must be 0 or 1, got %d",
                     has_gate_force_random);
    }
    /* Disabled mask outputs are optional and are never written; an enabled one
     * must be a well-formed u8 tensor of the same shape as the other outputs. */
    if (has_valid_token_mask) {
        rc = require_u8(valid_token_mask_out, "dflash_get_input: valid_token_mask_out");
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (has_gate_force_random) {
        rc = require_u8(gate_force_random_out, "dflash_get_input: gate_force_random_out");
        if (rc != D41F_OK) {
            return rc;
        }
    }

    rc = require_1d(slot_mapping_swa, "dflash_get_input: slot_mapping_swa");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(positions, "dflash_get_input: positions");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(ftp, "dflash_get_input: ftp");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_1d(last_valid_offset, "dflash_get_input: last_valid_offset");
    if (rc != D41F_OK) {
        return rc;
    }
    if (positions->shape[0] != slot_mapping_swa->shape[0]) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: positions has %lld rows but slot_mapping_swa has %lld",
                     static_cast<long long>(positions->shape[0]),
                     static_cast<long long>(slot_mapping_swa->shape[0]));
    }
    if (last_valid_offset->shape[0] != ftp->shape[0]) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: last_valid_offset has %lld rows but ftp has %lld",
                     static_cast<long long>(last_valid_offset->shape[0]),
                     static_cast<long long>(ftp->shape[0]));
    }
    if (newx_slot_mapping_out->ndim != 2) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: newx_slot_mapping_out must be 2-D, got ndim %d",
                     newx_slot_mapping_out->ndim);
    }
    const int64_t real_cnt = ftp->shape[0];
    const int64_t total_q = slot_mapping_swa->shape[0];
    const int64_t slots = newx_slot_mapping_out->shape[1];
    if (newx_slot_mapping_out->shape[0] != real_cnt) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: newx_slot_mapping_out has %lld rows but ftp has %lld",
                     static_cast<long long>(newx_slot_mapping_out->shape[0]),
                     static_cast<long long>(real_cnt));
    }
    rc = require_same_shape(positions_out, "dflash_get_input: positions_out",
                            newx_slot_mapping_out, "dflash_get_input: newx_slot_mapping_out");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_same_shape(input_ids_out, "dflash_get_input: input_ids_out",
                            newx_slot_mapping_out, "dflash_get_input: newx_slot_mapping_out");
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_valid_token_mask) {
        rc = require_same_shape(valid_token_mask_out, "dflash_get_input: valid_token_mask_out",
                                newx_slot_mapping_out,
                                "dflash_get_input: newx_slot_mapping_out");
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (has_gate_force_random) {
        rc = require_same_shape(gate_force_random_out, "dflash_get_input: gate_force_random_out",
                                newx_slot_mapping_out,
                                "dflash_get_input: newx_slot_mapping_out");
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (kv_index_out->ndim != 2 || kv_index_out->shape[1] != padded_kv_len) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: kv_index_out must be (rows, padded_kv_len=%d), got ndim "
                     "%d with last dim %lld",
                     padded_kv_len, kv_index_out->ndim,
                     static_cast<long long>(kv_index_out->ndim == 2 ? kv_index_out->shape[1] : 0));
    }
    if (kv_index_out->shape[0] / slots != real_cnt || kv_index_out->shape[0] % slots != 0) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: kv_index_out has %lld rows, expected real_cnt %lld * "
                     "dflash_block_size %lld",
                     static_cast<long long>(kv_index_out->shape[0]),
                     static_cast<long long>(real_cnt), static_cast<long long>(slots));
    }
    if (swa_block_size <= 0) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: swa_block_size must be > 0, got %d",
                     swa_block_size);
    }
    if (padded_kv_len <= 0) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: padded_kv_len must be > 0, got %d",
                     padded_kv_len);
    }
    if (kv_len < 0 || kv_len > padded_kv_len) {
        return failf(D41F_ERR_INVALID,
                     "dflash_get_input: kv_len must be in [0, padded_kv_len=%d], got %d",
                     padded_kv_len, kv_len);
    }
    if (window_size < 0) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: window_size must be >= 0, got %d",
                     window_size);
    }

    const int32_t *slot = static_cast<const int32_t *>(slot_mapping_swa->data);
    const int32_t *pos = static_cast<const int32_t *>(positions->data);
    const int32_t *ftp_data = static_cast<const int32_t *>(ftp->data);
    const int32_t *offset = static_cast<const int32_t *>(last_valid_offset->data);

    /* Pass 1: every request must be readable before anything is written. A
     * padding request (ftp < 0) clamps to row 0 like upstream and its values are
     * discarded, so only valid requests are required to be non-negative. The
     * modulo taken by the kernel needs a non-negative operand to be defined. */
    for (int64_t req = 0; req < real_cnt; ++req) {
        const int32_t ftp_value = ftp_data[req];
        const int64_t idx = ftp_value >= 0 ? static_cast<int64_t>(ftp_value) : 0;
        if (idx >= total_q) {
            return failf(D41F_ERR_SHAPE,
                         "dflash_get_input: ftp[%lld] = %d indexes row %lld of %lld",
                         static_cast<long long>(req), ftp_value, static_cast<long long>(idx),
                         static_cast<long long>(total_q));
        }
        if (ftp_value < 0) {
            continue;
        }
        if (slot[idx] < 0 || pos[idx] < 0 || offset[req] < 0) {
            return failf(D41F_ERR_INVALID,
                         "dflash_get_input: request %lld needs non-negative slot %d, position %d "
                         "and last_valid_offset %d",
                         static_cast<long long>(req), slot[idx], pos[idx], offset[req]);
        }
    }

    int32_t *newx = static_cast<int32_t *>(newx_slot_mapping_out->data);
    int32_t *pos_out = static_cast<int32_t *>(positions_out->data);
    int32_t *ids_out = static_cast<int32_t *>(input_ids_out->data);
    uint8_t *mask_out =
        has_valid_token_mask ? static_cast<uint8_t *>(valid_token_mask_out->data) : nullptr;
    uint8_t *gate_out =
        has_gate_force_random ? static_cast<uint8_t *>(gate_force_random_out->data) : nullptr;
    int32_t *kv_out = static_cast<int32_t *>(kv_index_out->data);

    /* Pass 2: the host stand-in for one CTA per (request, draft slot). Every
     * slot of a request gets its own kv_index row; the rows are identical
     * because the upstream expression only depends on the request. */
    for (int64_t req = 0; req < real_cnt; ++req) {
        const int32_t ftp_value = ftp_data[req];
        const bool is_valid = ftp_value >= 0;
        const int64_t idx = is_valid ? static_cast<int64_t>(ftp_value) : 0;
        const int32_t so = slot[idx] - pos[idx] % swa_block_size;
        const int64_t ap = static_cast<int64_t>(pos[idx]) + offset[req];
        const int64_t start_pos = ap - (static_cast<int64_t>(window_size) - 1);
        for (int64_t bx = 0; bx < slots; ++bx) {
            const int64_t step = ap + 1 + bx;
            const int64_t row = req * slots + bx;
            newx[row] =
                is_valid ? static_cast<int32_t>(step % swa_block_size + so) : -1;
            pos_out[row] = is_valid ? static_cast<int32_t>(step) : 0;
            ids_out[row] = 0;
            if (mask_out != nullptr) {
                mask_out[row] = is_valid ? 1 : 0;
            }
            if (gate_out != nullptr) {
                gate_out[row] = 0;
            }
            for (int64_t col = 0; col < padded_kv_len; ++col) {
                const int64_t value = start_pos + col;
                const bool keep = is_valid && col < kv_len && value >= 0;
                kv_out[row * padded_kv_len + col] =
                    keep ? static_cast<int32_t>(value % swa_block_size + so) : -1;
            }
        }
    }
    return D41F_OK;
}

/* Weak oracle fallbacks; see the identical block in w4a_idx_ops.cpp. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_load_kv_index(const d41f_tensor *kv_index_offset_len,
                                            const d41f_tensor *flatten_block_tables,
                                            d41f_tensor *kv_index, int32_t index_length,
                                            int32_t block_size, int32_t has_block_tables,
                                            void *stream) {
    return d41f_load_kv_index_ref(kv_index_offset_len, flatten_block_tables, kv_index,
                                  index_length, block_size, has_block_tables, stream);
}

D41F_WEAK_ORACLE int32_t d41f_dflash_get_input(
    const d41f_tensor *slot_mapping_swa, const d41f_tensor *positions, const d41f_tensor *ftp,
    const d41f_tensor *last_valid_offset, d41f_tensor *newx_slot_mapping_out,
    d41f_tensor *positions_out, d41f_tensor *input_ids_out, d41f_tensor *valid_token_mask_out,
    d41f_tensor *gate_force_random_out, d41f_tensor *kv_index_out, int32_t swa_block_size,
    int32_t padded_kv_len, int32_t has_valid_token_mask, int32_t has_gate_force_random,
    int32_t kv_len, int32_t window_size, void *stream) {
    return d41f_dflash_get_input_ref(
        slot_mapping_swa, positions, ftp, last_valid_offset, newx_slot_mapping_out, positions_out,
        input_ids_out, valid_token_mask_out, gate_force_random_out, kv_index_out, swa_block_size,
        padded_kv_len, has_valid_token_mask, has_gate_force_random, kv_len, window_size, stream);
}

}  // extern "C"
