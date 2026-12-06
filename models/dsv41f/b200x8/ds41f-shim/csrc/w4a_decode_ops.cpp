// w4a_decode_ops.cpp - host reference for the "decode" metadata group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   prepare_decode_metadata.py  prepare_v4_decode_metadata_tl(...) -> d41f_prepare_decode_metadata
//                               copy_block_tables_tl(...)          -> d41f_copy_block_tables
//   prepare_cp_mirror.py        prepare_cp_mirror_tl(...)          -> d41f_prepare_cp_mirror_prefix
//                                                                     d41f_prepare_cp_mirror_scatter
//
// Contract: csrc/d41f_abi_w4a_decode.h (which also pins the shapes upstream
// leaves unannotated in prepare_cp_mirror.py).
//
// These bodies are host loops that mirror the TileLang kernels element for
// element, because the mock build has no CUDA backend. The per-element
// expressions, the validation and the ABI stay unchanged when the CUDA body
// replaces them. CUDA takeover points are marked on every write loop: the
// metadata entry maps to one 128-thread CTA per sequence (grid n_seq), the block
// table entry to grid n_seq x max_seqlen_q, and the two cp-mirror phases to the
// two upstream `T.Kernel` launches (num_rows CTAs, then nb_rev + nb_out CTAs with
// 256 threads). Each entry validates the complete call first, so a rejection
// leaves every output descriptor untouched.

#include "d41f_abi.h"
#include "d41f_abi_w4a_decode.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace {

// Element types of this group (see d41f_abi.h).
constexpr int32_t kDtypeI32 = 5;
constexpr int32_t kDtypeU8 = 6;

// Upstream sentinel written into query_indices for a placeholder sequence.
constexpr int32_t kPlaceholderQueryIndex = 998244353;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

// Layout rule of this group: innermost stride 1, inner dimensions packed, and
// an optional row pad on axis 0 only (upstream's independent row lengths).
bool padded_rows(const d41f_tensor *tensor) {
    const int32_t ndim = tensor->ndim;
    if (ndim < 1) {
        return false;
    }
    if (tensor->stride[ndim - 1] != 1) {
        return false;
    }
    for (int32_t axis = 1; axis + 1 < ndim; ++axis) {
        if (tensor->stride[axis] != tensor->shape[axis + 1] * tensor->stride[axis + 1]) {
            return false;
        }
    }
    if (ndim == 1) {
        return true;
    }
    return tensor->stride[0] >= tensor->shape[1] * tensor->stride[1];
}

int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role, static_cast<int>(ndim),
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s", role,
                     static_cast<int>(tensor->dtype), dtype == kDtypeU8 ? "u8 (6)" : "int32 (5)");
    }
    for (int32_t axis = 0; axis < ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be positive", role,
                         static_cast<int>(axis));
        }
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (!padded_rows(tensor)) {
        return failf(D41F_ERR_SHAPE, "%s: expected packed inner strides with an optional row pad",
                     role);
    }
    return D41F_OK;
}

int32_t require_extent(const d41f_tensor *tensor, const char *role, int64_t extent) {
    if (tensor->shape[0] != extent) {
        return failf(D41F_ERR_SHAPE, "%s: expected %lld rows, got %lld", role,
                     static_cast<long long>(extent), static_cast<long long>(tensor->shape[0]));
    }
    return D41F_OK;
}

// A ratio table: host memory the caller owns, `count` entries in [1, upper].
int32_t require_ratio_table(const d41f_ratio_table *table, const char *role, int32_t upper) {
    if (table == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: ratio table is null", role);
    }
    if (table->count < 0) {
        return failf(D41F_ERR_INVALID, "%s: count %d is negative", role, table->count);
    }
    if (table->count > 0 && table->values == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: %d values but a null table", role, table->count);
    }
    for (int32_t i = 0; i < table->count; ++i) {
        if (table->values[i] < 1 || table->values[i] > upper) {
            return failf(D41F_ERR_INVALID, "%s[%d] = %d is outside [1, %d]", role,
                         static_cast<int>(i), static_cast<int>(table->values[i]),
                         static_cast<int>(upper));
        }
    }
    return D41F_OK;
}

// Rows of a ratio family: upstream's `max(len(tuple), 1)` dummy-row rule.
int64_t rows_of(const d41f_ratio_table *table) {
    return table->count > 0 ? static_cast<int64_t>(table->count) : 1;
}

// Largest i in [0, batch) with prefix[i] <= target; the upstream binary search,
// valid because prefix[0] == 0 <= target and prefix is non-decreasing.
int64_t segment_of(const int32_t *prefix, int64_t batch, int64_t target) {
    int64_t seg = 0;
    int64_t hi = batch;
    while (seg < hi) {
        const int64_t mid = (seg + hi + 1) / 2;
        if (static_cast<int64_t>(prefix[mid]) <= target) {
            seg = mid;
        } else {
            hi = mid - 1;
        }
    }
    return seg;
}

// Non-negative, non-decreasing, starts at 0 (an exclusive prefix sum).
int32_t require_prefix(const d41f_tensor *tensor, const char *role) {
    const int32_t *data = static_cast<const int32_t *>(tensor->data);
    if (data[0] != 0) {
        return failf(D41F_ERR_INVALID, "%s: first entry is %d, expected 0", role,
                     static_cast<int>(data[0]));
    }
    for (int64_t i = 1; i < tensor->shape[0]; ++i) {
        if (data[i] < data[i - 1]) {
            return failf(D41F_ERR_INVALID, "%s: entry %lld = %d is below the previous one", role,
                         static_cast<long long>(i), static_cast<int>(data[i]));
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_prepare_decode_metadata_ref(
    const d41f_tensor *seqlens_q, const d41f_tensor *seqlens_k, const d41f_tensor *cu_seqlens_q,
    const d41f_tensor *block_tables_in, const d41f_tensor *block_tables_offsets,
    const d41f_tensor *state_block_idx_in, const d41f_tensor *is_placeholder,
    const d41f_ratio_table *ca_ratios, const d41f_ratio_table *dense_ratios,
    const d41f_ratio_table *sparse_ratios, int32_t max_seqlen_q, int32_t max_num_blocks,
    int32_t window_size, int32_t swa_block_size, int32_t block_size, int32_t force_load_balance,
    d41f_tensor *positions, d41f_tensor *valid_token_mask, d41f_tensor *gate_force_random,
    d41f_tensor *fix_routing_mask, d41f_tensor *context_lens, d41f_tensor *klen,
    d41f_tensor *kv_ca_index_offset_len, d41f_tensor *kv_swa_index_offset_len,
    d41f_tensor *slot_mapping_store_swa, d41f_tensor *query_indices,
    d41f_tensor *state_block_idx_out, d41f_tensor *positions_c,
    d41f_tensor *slot_mapping_store_ca, void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    // ---- descriptors ------------------------------------------------------
    struct Item {
        const d41f_tensor *tensor;
        const char *role;
        int32_t ndim;
        int32_t dtype;
    };
    const Item inputs[] = {
        {seqlens_q, "prepare_decode_metadata: seqlens_q", 1, kDtypeI32},
        {seqlens_k, "prepare_decode_metadata: seqlens_k", 1, kDtypeI32},
        {cu_seqlens_q, "prepare_decode_metadata: cu_seqlens_q", 1, kDtypeI32},
        {block_tables_in, "prepare_decode_metadata: block_tables_in", 1, kDtypeI32},
        {block_tables_offsets, "prepare_decode_metadata: block_tables_offsets", 1, kDtypeI32},
        {state_block_idx_in, "prepare_decode_metadata: state_block_idx_in", 1, kDtypeI32},
        {is_placeholder, "prepare_decode_metadata: is_placeholder", 1, kDtypeU8},
        {positions, "prepare_decode_metadata: positions", 1, kDtypeI32},
        {valid_token_mask, "prepare_decode_metadata: valid_token_mask", 1, kDtypeU8},
        {gate_force_random, "prepare_decode_metadata: gate_force_random", 1, kDtypeU8},
        {fix_routing_mask, "prepare_decode_metadata: fix_routing_mask", 1, kDtypeU8},
        {context_lens, "prepare_decode_metadata: context_lens", 1, kDtypeI32},
        {klen, "prepare_decode_metadata: klen", 2, kDtypeI32},
        {kv_ca_index_offset_len, "prepare_decode_metadata: kv_ca_index_offset_len", 3, kDtypeI32},
        {kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len", 2, kDtypeI32},
        {slot_mapping_store_swa, "prepare_decode_metadata: slot_mapping_store_swa", 1, kDtypeI32},
        {query_indices, "prepare_decode_metadata: query_indices", 1, kDtypeI32},
        {state_block_idx_out, "prepare_decode_metadata: state_block_idx_out", 1, kDtypeI32},
        {positions_c, "prepare_decode_metadata: positions_c", 2, kDtypeI32},
        {slot_mapping_store_ca, "prepare_decode_metadata: slot_mapping_store_ca", 2, kDtypeI32},
    };
    for (const Item &item : inputs) {
        const int32_t rc = require_tensor(item.tensor, item.role, item.ndim, item.dtype);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // ---- scalars and ratio tables ----------------------------------------
    // block_size first: it bounds every ratio, so it must be sane before the
    // tables are checked against it.
    if (block_size < 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: block_size %d must be >= 1",
                     static_cast<int>(block_size));
    }
    int32_t rc = require_ratio_table(ca_ratios, "prepare_decode_metadata: ca_ratios", block_size);
    if (rc == D41F_OK) {
        rc = require_ratio_table(dense_ratios, "prepare_decode_metadata: dense_ratios", block_size);
    }
    if (rc == D41F_OK) {
        rc = require_ratio_table(sparse_ratios, "prepare_decode_metadata: sparse_ratios", block_size);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: max_seqlen_q %d must be >= 1",
                     static_cast<int>(max_seqlen_q));
    }
    if (max_num_blocks < 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: max_num_blocks %d must be >= 1",
                     static_cast<int>(max_num_blocks));
    }
    if (window_size < 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: window_size %d must be >= 1",
                     static_cast<int>(window_size));
    }
    if (swa_block_size < 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: swa_block_size %d must be >= 1",
                     static_cast<int>(swa_block_size));
    }
    if (force_load_balance != 0 && force_load_balance != 1) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: force_load_balance %d is not 0/1",
                     static_cast<int>(force_load_balance));
    }

    // ---- shapes -----------------------------------------------------------
    const int64_t n_seq = seqlens_q->shape[0];
    const int64_t total_blocks = block_tables_in->shape[0];
    const int64_t total_q = positions->shape[0];
    struct ShapeCheck {
        const d41f_tensor *tensor;
        const char *role;
        int64_t extent;
    };
    const ShapeCheck seq_rows[] = {
        {seqlens_k, "prepare_decode_metadata: seqlens_k", n_seq},
        {cu_seqlens_q, "prepare_decode_metadata: cu_seqlens_q", n_seq},
        {state_block_idx_in, "prepare_decode_metadata: state_block_idx_in", n_seq},
        {is_placeholder, "prepare_decode_metadata: is_placeholder", n_seq},
        {block_tables_offsets, "prepare_decode_metadata: block_tables_offsets", n_seq + 1},
    };
    for (const ShapeCheck &check : seq_rows) {
        rc = require_extent(check.tensor, check.role, check.extent);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    const ShapeCheck token_rows[] = {
        {valid_token_mask, "prepare_decode_metadata: valid_token_mask", total_q},
        {gate_force_random, "prepare_decode_metadata: gate_force_random", total_q},
        {fix_routing_mask, "prepare_decode_metadata: fix_routing_mask", total_q},
        {context_lens, "prepare_decode_metadata: context_lens", total_q},
        {slot_mapping_store_swa, "prepare_decode_metadata: slot_mapping_store_swa", total_q},
        {query_indices, "prepare_decode_metadata: query_indices", total_q},
        {state_block_idx_out, "prepare_decode_metadata: state_block_idx_out", total_q},
        {kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len", total_q},
    };
    for (const ShapeCheck &check : token_rows) {
        rc = require_extent(check.tensor, check.role, check.extent);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (kv_swa_index_offset_len->shape[1] != 2) {
        return failf(D41F_ERR_SHAPE,
                     "prepare_decode_metadata: kv_swa_index_offset_len must be [%lld,2], got [%lld,%lld]",
                     static_cast<long long>(total_q),
                     static_cast<long long>(kv_swa_index_offset_len->shape[0]),
                     static_cast<long long>(kv_swa_index_offset_len->shape[1]));
    }
    // Ratio rows: upstream stacks one row per ratio, and pads the row length
    // (`*_stride`) independently of total_q, so the pad is legal but the written
    // token range must fit both the declared row and the row stride.
    const int64_t klen_rows = rows_of(sparse_ratios);
    const int64_t ca_rows = rows_of(ca_ratios);
    const int64_t dense_rows = rows_of(dense_ratios);
    struct RowCheck {
        const d41f_tensor *tensor;
        const char *role;
        int64_t rows;
        int64_t row_extent; /* declared columns per row, stride[1] multiplicities */
    };
    const RowCheck ratio_rows[] = {
        {klen, "prepare_decode_metadata: klen", klen_rows, 1},
        {positions_c, "prepare_decode_metadata: positions_c", ca_rows, 1},
        {slot_mapping_store_ca, "prepare_decode_metadata: slot_mapping_store_ca", ca_rows, 1},
        {kv_ca_index_offset_len, "prepare_decode_metadata: kv_ca_index_offset_len", dense_rows, 2},
    };
    for (const RowCheck &check : ratio_rows) {
        rc = require_extent(check.tensor, check.role, check.rows);
        if (rc != D41F_OK) {
            return rc;
        }
        const int64_t columns = check.tensor->shape[1];
        if (columns < total_q) {
            return failf(D41F_ERR_SHAPE, "%s: row length %lld is below total_q %lld", check.role,
                         static_cast<long long>(columns), static_cast<long long>(total_q));
        }
        if (check.row_extent != 1 && check.tensor->shape[2] != check.row_extent) {
            return failf(D41F_ERR_SHAPE, "%s: trailing extent must be %lld, got %lld", check.role,
                         static_cast<long long>(check.row_extent),
                         static_cast<long long>(check.tensor->shape[2]));
        }
        if (check.tensor->stride[0] < columns * check.tensor->stride[1]) {
            return failf(D41F_ERR_SHAPE, "%s: row stride %lld does not cover a row", check.role,
                         static_cast<long long>(check.tensor->stride[0]));
        }
    }

    // ---- domain pre-pass: reject before the first store -------------------
    const int32_t *sq_in = static_cast<const int32_t *>(seqlens_q->data);
    const int32_t *sk_in = static_cast<const int32_t *>(seqlens_k->data);
    const int32_t *cu_in = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *offsets_in = static_cast<const int32_t *>(block_tables_offsets->data);
    const int32_t *state_in = static_cast<const int32_t *>(state_block_idx_in->data);
    const int32_t *table_in = static_cast<const int32_t *>(block_tables_in->data);

    for (int64_t i = 0; i <= n_seq; ++i) {
        const int64_t current = offsets_in[i];
        if (current < 0 || current > total_blocks) {
            return failf(D41F_ERR_SHAPE,
                         "prepare_decode_metadata: block_tables_offsets[%lld] = %lld is outside "
                         "[0, %lld]",
                         static_cast<long long>(i), static_cast<long long>(current),
                         static_cast<long long>(total_blocks));
        }
        if (i > 0 && current < offsets_in[i - 1]) {
            return failf(D41F_ERR_SHAPE,
                         "prepare_decode_metadata: block_tables_offsets is not monotone at %lld",
                         static_cast<long long>(i));
        }
    }

    int64_t max_state_id = 0;
    for (int64_t i = 0; i < n_seq; ++i) {
        const int64_t sq = sq_in[i];
        const int64_t sk = sk_in[i];
        if (sq < 0) {
            return failf(D41F_ERR_SHAPE, "prepare_decode_metadata: seqlens_q[%lld] = %lld is negative",
                         static_cast<long long>(i), static_cast<long long>(sq));
        }
        if (sk < sq) {
            return failf(D41F_ERR_INVALID,
                         "prepare_decode_metadata: seqlens_k[%lld] = %lld is below seqlens_q[%lld] = "
                         "%lld (negative start position)",
                         static_cast<long long>(i), static_cast<long long>(sk),
                         static_cast<long long>(i), static_cast<long long>(sq));
        }
        const int64_t q_base = i == 0 ? 0 : cu_in[i - 1];
        if (q_base < 0) {
            return failf(D41F_ERR_SHAPE, "prepare_decode_metadata: cu_seqlens_q[%lld] = %lld is negative",
                         static_cast<long long>(i), static_cast<long long>(q_base));
        }
        const int64_t written = std::min<int64_t>(sq, max_seqlen_q);
        if (q_base + written > total_q) {
            return failf(D41F_ERR_SHAPE,
                         "prepare_decode_metadata: sequence %lld writes tokens [%lld,%lld) past "
                         "total_q %lld",
                         static_cast<long long>(i), static_cast<long long>(q_base),
                         static_cast<long long>(q_base + written), static_cast<long long>(total_q));
        }
        const int64_t state_id = state_in[i];
        if (state_id < 0) {
            return failf(D41F_ERR_SHAPE,
                         "prepare_decode_metadata: state_block_idx_in[%lld] = %lld is negative",
                         static_cast<long long>(i), static_cast<long long>(state_id));
        }
        if (written > 0) {
            max_state_id = std::max(max_state_id, state_id);
        }
        // The compressed slot of the last token of this sequence must stay
        // inside the sequence's own slice of the block table; upstream reads it
        // unbounded, the host reference refuses instead.
        const int64_t start_pos = sk - sq;
        const int64_t pos_max = start_pos + written - 1;
        for (int32_t ci = 0; written > 0 && ci < ca_ratios->count; ++ci) {
            const int64_t ratio = ca_ratios->values[ci];
            // Last position of the written range that closes a ratio group.
            const int64_t pos_c = ((pos_max + 1) / ratio) * ratio - 1;
            if (pos_c < start_pos) {
                continue;  // no compressed token at all: the table is not read
            }
            const int64_t cn = pos_c / ratio;
            const int64_t cbs = block_size / ratio;
            const int64_t block = cn / cbs;
            if (offsets_in[i] + block >= offsets_in[i + 1]) {
                return failf(D41F_ERR_INVALID,
                             "prepare_decode_metadata: ca_ratios[%d] needs block %lld of sequence "
                             "%lld, which its block table slice [%lld,%lld) does not hold",
                             static_cast<int>(ci), static_cast<long long>(block),
                             static_cast<long long>(i), static_cast<long long>(offsets_in[i]),
                             static_cast<long long>(offsets_in[i + 1]));
            }
        }
    }
    // Layout constants: the CA offset product and the SWA slot are pure
    // functions of the scalars, so refuse a layout that cannot be an int32.
    for (int32_t di = 0; di < dense_ratios->count; ++di) {
        const int64_t tpb = block_size / dense_ratios->values[di];
        const int64_t max_offset = (total_q - 1) * static_cast<int64_t>(max_num_blocks) * tpb;
        if (max_offset > INT32_MAX) {
            return failf(D41F_ERR_INVALID,
                         "prepare_decode_metadata: dense_ratios[%d] offset %lld overflows int32",
                         static_cast<int>(di), static_cast<long long>(max_offset));
        }
    }
    if (max_state_id * swa_block_size + swa_block_size - 1 > INT32_MAX) {
        return failf(D41F_ERR_INVALID, "prepare_decode_metadata: swa slot overflows int32");
    }

    // ---- writes -----------------------------------------------------------
    int32_t *positions_out = static_cast<int32_t *>(positions->data);
    uint8_t *valid_out = static_cast<uint8_t *>(valid_token_mask->data);
    uint8_t *gate_out = static_cast<uint8_t *>(gate_force_random->data);
    uint8_t *fix_out = static_cast<uint8_t *>(fix_routing_mask->data);
    int32_t *context_out = static_cast<int32_t *>(context_lens->data);
    int32_t *swa_index_out = static_cast<int32_t *>(kv_swa_index_offset_len->data);
    int32_t *slot_swa_out = static_cast<int32_t *>(slot_mapping_store_swa->data);
    int32_t *query_out = static_cast<int32_t *>(query_indices->data);
    int32_t *state_out = static_cast<int32_t *>(state_block_idx_out->data);
    const uint8_t *placeholder_in = static_cast<const uint8_t *>(is_placeholder->data);
    const int64_t swa_index_stride = kv_swa_index_offset_len->stride[0];

    // CUDA backing: prepare_v4_decode_metadata_tl(...) takes over here with
    // T.Kernel(n_seq, threads=128), one sequence per CTA; `sq`/`start_pos`
    // become the per-CTA scalars and `max_seqlen_q` the number of lanes. The
    // ratio tuples unroll into one write per row in the factory.
    for (int64_t i = 0; i < n_seq; ++i) {
        const int64_t sq = sq_in[i];
        const int64_t sk = sk_in[i];
        const int64_t q_base = i == 0 ? 0 : cu_in[i - 1];
        const int64_t state_id = state_in[i];
        const bool is_pad = placeholder_in[i] != 0;
        const int64_t start_pos = sk - sq;
        const int64_t bt_offset = offsets_in[i];
        const int64_t written = std::min<int64_t>(sq, max_seqlen_q);
        for (int64_t j = 0; j < written; ++j) {
            const int64_t pos = start_pos + j;
            const int64_t q_off = q_base + j;
            positions_out[q_off] = static_cast<int32_t>(pos);
            valid_out[q_off] = is_pad ? 0 : 1;
            gate_out[q_off] = static_cast<uint8_t>(force_load_balance);
            fix_out[q_off] = 0;
            context_out[q_off] = static_cast<int32_t>(pos + 1);
            for (int32_t si = 0; si < sparse_ratios->count; ++si) {
                int32_t *row = static_cast<int32_t *>(klen->data) + si * klen->stride[0];
                row[q_off] = static_cast<int32_t>((pos + 1) / sparse_ratios->values[si]);
            }
            for (int32_t di = 0; di < dense_ratios->count; ++di) {
                const int64_t ratio = dense_ratios->values[di];
                const int64_t tpb = block_size / ratio;
                int32_t *row = static_cast<int32_t *>(kv_ca_index_offset_len->data) +
                               di * kv_ca_index_offset_len->stride[0] + q_off * 2;
                row[0] = static_cast<int32_t>(q_off * max_num_blocks * tpb);
                row[1] = static_cast<int32_t>((pos + 1) / ratio);
            }
            const int64_t swa_len = std::min<int64_t>(pos + 1, window_size);
            const int64_t window_start = pos - swa_len + 1;
            int32_t *swa_pair = swa_index_out + q_off * swa_index_stride;
            swa_pair[0] = static_cast<int32_t>(state_id * swa_block_size +
                                               window_start % swa_block_size);
            swa_pair[1] = static_cast<int32_t>(swa_len);
            slot_swa_out[q_off] =
                static_cast<int32_t>(state_id * swa_block_size + pos % swa_block_size);
            query_out[q_off] = is_pad ? kPlaceholderQueryIndex : static_cast<int32_t>(i);
            state_out[q_off] = static_cast<int32_t>(state_id);
            for (int32_t ci = 0; ci < ca_ratios->count; ++ci) {
                const int64_t ratio = ca_ratios->values[ci];
                const int64_t cbs = block_size / ratio;
                int32_t *pos_row = static_cast<int32_t *>(positions_c->data) + ci * positions_c->stride[0];
                int32_t *slot_row =
                    static_cast<int32_t *>(slot_mapping_store_ca->data) + ci * slot_mapping_store_ca->stride[0];
                if ((pos + 1) % ratio == 0) {
                    const int64_t cn = pos / ratio;
                    pos_row[q_off] = static_cast<int32_t>(cn * ratio);
                    const int64_t block = table_in[bt_offset + cn / cbs];
                    slot_row[q_off] = static_cast<int32_t>(block * cbs + cn % cbs);
                } else {
                    // Every token that does not close a ratio group is a pad.
                    pos_row[q_off] = 0;
                    slot_row[q_off] = -1;
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_copy_block_tables_ref(const d41f_tensor *seqlens_q, const d41f_tensor *cu_seqlens_q,
                               const d41f_tensor *block_tables_in,
                               const d41f_tensor *block_tables_offsets,
                               d41f_tensor *block_tables_out, int32_t max_seqlen_q,
                               int32_t max_num_blocks, void *stream) {
    (void)stream;  // see d41f_prepare_decode_metadata

    int32_t rc = require_tensor(seqlens_q, "copy_block_tables: seqlens_q", 1, kDtypeI32);
    if (rc == D41F_OK) {
        rc = require_tensor(cu_seqlens_q, "copy_block_tables: cu_seqlens_q", 1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(block_tables_in, "copy_block_tables: block_tables_in", 1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(block_tables_offsets, "copy_block_tables: block_tables_offsets", 1,
                            kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(block_tables_out, "copy_block_tables: block_tables_out", 2, kDtypeI32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "copy_block_tables: max_seqlen_q %d must be >= 1",
                     static_cast<int>(max_seqlen_q));
    }
    if (max_num_blocks < 1) {
        return failf(D41F_ERR_INVALID, "copy_block_tables: max_num_blocks %d must be >= 1",
                     static_cast<int>(max_num_blocks));
    }
    const int64_t n_seq = seqlens_q->shape[0];
    const int64_t total_blocks = block_tables_in->shape[0];
    const int64_t total_q = block_tables_out->shape[0];
    if (cu_seqlens_q->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE, "copy_block_tables: cu_seqlens_q has %lld rows, seqlens_q %lld",
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(n_seq));
    }
    if (block_tables_offsets->shape[0] != n_seq + 1) {
        return failf(D41F_ERR_SHAPE,
                     "copy_block_tables: block_tables_offsets must have %lld entries, got %lld",
                     static_cast<long long>(n_seq + 1),
                     static_cast<long long>(block_tables_offsets->shape[0]));
    }
    if (block_tables_out->shape[1] != max_num_blocks) {
        return failf(D41F_ERR_SHAPE, "copy_block_tables: max_num_blocks %d does not match the %lld "
                     "columns of block_tables_out",
                     static_cast<int>(max_num_blocks),
                     static_cast<long long>(block_tables_out->shape[1]));
    }

    const int32_t *sq_in = static_cast<const int32_t *>(seqlens_q->data);
    const int32_t *cu_in = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *offsets_in = static_cast<const int32_t *>(block_tables_offsets->data);

    for (int64_t i = 0; i <= n_seq; ++i) {
        const int64_t current = offsets_in[i];
        if (current < 0 || current > total_blocks) {
            return failf(D41F_ERR_SHAPE,
                         "copy_block_tables: block_tables_offsets[%lld] = %lld is outside "
                         "[0, %lld]",
                         static_cast<long long>(i), static_cast<long long>(current),
                         static_cast<long long>(total_blocks));
        }
        if (i > 0 && current < offsets_in[i - 1]) {
            return failf(D41F_ERR_SHAPE, "copy_block_tables: block_tables_offsets is not monotone "
                         "at %lld",
                         static_cast<long long>(i));
        }
    }
    for (int64_t i = 0; i < n_seq; ++i) {
        const int64_t sq = sq_in[i];
        const int64_t q_base = i == 0 ? 0 : cu_in[i - 1];
        if (sq < 0) {
            return failf(D41F_ERR_SHAPE, "copy_block_tables: seqlens_q[%lld] = %lld is negative",
                         static_cast<long long>(i), static_cast<long long>(sq));
        }
        if (q_base < 0) {
            return failf(D41F_ERR_SHAPE, "copy_block_tables: cu_seqlens_q[%lld] = %lld is negative",
                         static_cast<long long>(i), static_cast<long long>(q_base));
        }
        if (q_base + std::min<int64_t>(sq, max_seqlen_q) > total_q) {
            return failf(D41F_ERR_SHAPE,
                         "copy_block_tables: sequence %lld writes rows past total_q %lld",
                         static_cast<long long>(i), static_cast<long long>(total_q));
        }
    }

    const int32_t *table_in = static_cast<const int32_t *>(block_tables_in->data);
    int32_t *table_out = static_cast<int32_t *>(block_tables_out->data);
    const int64_t out_stride = block_tables_out->stride[0];

    // CUDA backing: copy_block_tables_tl(max_seqlen_q, max_num_blocks, BLOCK_SIZE)
    // takes over here with T.Kernel(n_seq, max_seqlen_q, threads=128); BLOCK_SIZE
    // is the inner tile width (1024 upstream) and stays a grid detail.
    for (int64_t i = 0; i < n_seq; ++i) {
        const int64_t sq = sq_in[i];
        const int64_t q_base = i == 0 ? 0 : cu_in[i - 1];
        const int64_t offset_start = offsets_in[i];
        const int64_t num_blocks = offsets_in[i + 1] - offset_start;
        const int64_t copied = std::min<int64_t>(num_blocks, max_num_blocks);
        const int64_t written = std::min<int64_t>(sq, max_seqlen_q);
        for (int64_t j = 0; j < written; ++j) {
            int32_t *row = table_out + (q_base + j) * out_stride;
            for (int64_t block = 0; block < copied; ++block) {
                row[block] = table_in[offset_start + block];
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_prepare_cp_mirror_prefix_ref(const d41f_tensor *cu_seqlens_q,
                                      const d41f_tensor *cu_seqlens_k, d41f_tensor *cu_lens,
                                      int32_t cp_size, const d41f_ratio_table *compress_ratios,
                                      void *stream) {
    (void)stream;  // see d41f_prepare_decode_metadata

    int32_t rc = require_tensor(cu_seqlens_q, "cp_mirror_prefix: cu_seqlens_q", 1, kDtypeI32);
    if (rc == D41F_OK) {
        rc = require_tensor(cu_seqlens_k, "cp_mirror_prefix: cu_seqlens_k", 1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(cu_lens, "cp_mirror_prefix: cu_lens", 2, kDtypeI32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (cp_size < 1) {
        return failf(D41F_ERR_INVALID, "cp_mirror_prefix: cp_size %d must be >= 1",
                     static_cast<int>(cp_size));
    }
    if (cp_size > INT32_MAX / 2) {
        return failf(D41F_ERR_INVALID, "cp_mirror_prefix: cp_size %d is too large",
                     static_cast<int>(cp_size));
    }
    rc = require_ratio_table(compress_ratios, "cp_mirror_prefix: compress_ratios", INT32_MAX);
    if (rc != D41F_OK) {
        return rc;
    }
    if (compress_ratios->count < 1) {
        return failf(D41F_ERR_INVALID,
                     "cp_mirror_prefix: compress_ratios must hold at least one ratio");
    }
    const int64_t batch = cu_seqlens_q->shape[0] - 1;
    if (batch < 1) {
        return failf(D41F_ERR_SHAPE, "cp_mirror_prefix: batch_size %lld must be >= 1",
                     static_cast<long long>(batch));
    }
    if (cu_seqlens_k->shape[0] != batch + 1) {
        return failf(D41F_ERR_SHAPE,
                     "cp_mirror_prefix: cu_seqlens_k has %lld entries, cu_seqlens_q %lld",
                     static_cast<long long>(cu_seqlens_k->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]));
    }
    const int64_t num_rows = static_cast<int64_t>(compress_ratios->count) + 1;
    if (cu_lens->shape[0] != num_rows || cu_lens->shape[1] != batch + 1) {
        return failf(D41F_ERR_SHAPE,
                     "cp_mirror_prefix: cu_lens must be [%lld,%lld], got [%lld,%lld]",
                     static_cast<long long>(num_rows), static_cast<long long>(batch + 1),
                     static_cast<long long>(cu_lens->shape[0]),
                     static_cast<long long>(cu_lens->shape[1]));
    }
    rc = require_prefix(cu_seqlens_q, "cp_mirror_prefix: cu_seqlens_q");
    if (rc == D41F_OK) {
        rc = require_prefix(cu_seqlens_k, "cp_mirror_prefix: cu_seqlens_k");
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *cu_q = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *cu_k = static_cast<const int32_t *>(cu_seqlens_k->data);
    const int64_t cp2 = 2 * static_cast<int64_t>(cp_size);

    // Row totals are the only value that must fit the int32 table; refuse before
    // writing so a partially written cu_lens never exists.
    for (int64_t row = 0; row < num_rows; ++row) {
        int64_t total = 0;
        for (int64_t i = 0; i < batch; ++i) {
            if (row == num_rows - 1) {
                const int64_t sq = static_cast<int64_t>(cu_q[i + 1]) - cu_q[i];
                total += 2 * ((sq + cp2 - 1) / cp2);
            } else {
                const int64_t sk = static_cast<int64_t>(cu_k[i + 1]) - cu_k[i];
                total += std::max<int64_t>(1, sk / compress_ratios->values[row]);
            }
        }
        if (total > INT32_MAX) {
            return failf(D41F_ERR_INVALID, "cp_mirror_prefix: row %lld total %lld overflows int32",
                         static_cast<long long>(row), static_cast<long long>(total));
        }
    }

    // CUDA backing: the first upstream T.Kernel(num_rows, threads=256) launch,
    // one CTA per row. Its 256-wide shared-tile cumsum writes the same exclusive
    // prefix computed here (the tile tail is zero-filled, so it adds nothing).
    for (int64_t row = 0; row < num_rows; ++row) {
        int32_t *row_out = static_cast<int32_t *>(cu_lens->data) + row * cu_lens->stride[0];
        int64_t acc = 0;
        for (int64_t i = 0; i < batch; ++i) {
            row_out[i] = static_cast<int32_t>(acc);
            if (row == num_rows - 1) {
                const int64_t sq = static_cast<int64_t>(cu_q[i + 1]) - cu_q[i];
                acc += 2 * ((sq + cp2 - 1) / cp2);
            } else {
                const int64_t sk = static_cast<int64_t>(cu_k[i + 1]) - cu_k[i];
                acc += std::max<int64_t>(1, sk / compress_ratios->values[row]);
            }
        }
        row_out[batch] = static_cast<int32_t>(acc);
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_prepare_cp_mirror_scatter_ref(const d41f_tensor *cu_seqlens_q,
                                       const d41f_tensor *cu_seqlens_k,
                                       const d41f_tensor *cu_lens,
                                       d41f_tensor *mirror_cp_reverse_index,
                                       d41f_tensor *mirror_cp_index, d41f_tensor *ks_out,
                                       d41f_tensor *ke_out, int32_t cp_size, int32_t cp_rank,
                                       const d41f_ratio_table *compress_ratios, void *stream) {
    (void)stream;  // see d41f_prepare_decode_metadata

    int32_t rc = require_tensor(cu_seqlens_q, "cp_mirror_scatter: cu_seqlens_q", 1, kDtypeI32);
    if (rc == D41F_OK) {
        rc = require_tensor(cu_seqlens_k, "cp_mirror_scatter: cu_seqlens_k", 1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(cu_lens, "cp_mirror_scatter: cu_lens", 2, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(mirror_cp_reverse_index, "cp_mirror_scatter: mirror_cp_reverse_index",
                            1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(mirror_cp_index, "cp_mirror_scatter: mirror_cp_index", 1, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(ks_out, "cp_mirror_scatter: ks_out", 2, kDtypeI32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(ke_out, "cp_mirror_scatter: ke_out", 2, kDtypeI32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (cp_size < 1) {
        return failf(D41F_ERR_INVALID, "cp_mirror_scatter: cp_size %d must be >= 1",
                     static_cast<int>(cp_size));
    }
    if (cp_size > INT32_MAX / 2) {
        return failf(D41F_ERR_INVALID, "cp_mirror_scatter: cp_size %d is too large",
                     static_cast<int>(cp_size));
    }
    const int64_t cp2 = 2 * static_cast<int64_t>(cp_size);
    if (cp_rank < 0 || static_cast<int64_t>(cp_rank) >= cp2) {
        return failf(D41F_ERR_INVALID, "cp_mirror_scatter: cp_rank %d is outside [0,%lld)",
                     static_cast<int>(cp_rank), static_cast<long long>(cp2));
    }
    rc = require_ratio_table(compress_ratios, "cp_mirror_scatter: compress_ratios", INT32_MAX);
    if (rc != D41F_OK) {
        return rc;
    }
    if (compress_ratios->count < 1) {
        return failf(D41F_ERR_INVALID,
                     "cp_mirror_scatter: compress_ratios must hold at least one ratio");
    }
    const int64_t batch = cu_seqlens_q->shape[0] - 1;
    if (batch < 1) {
        return failf(D41F_ERR_SHAPE, "cp_mirror_scatter: batch_size %lld must be >= 1",
                     static_cast<long long>(batch));
    }
    if (cu_seqlens_k->shape[0] != batch + 1) {
        return failf(D41F_ERR_SHAPE,
                     "cp_mirror_scatter: cu_seqlens_k has %lld entries, cu_seqlens_q %lld",
                     static_cast<long long>(cu_seqlens_k->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]));
    }
    const int64_t num_ratios = compress_ratios->count;
    const int64_t num_rows = num_ratios + 1;
    if (cu_lens->shape[0] != num_rows || cu_lens->shape[1] != batch + 1) {
        return failf(D41F_ERR_SHAPE, "cp_mirror_scatter: cu_lens must be [%lld,%lld], got [%lld,%lld]",
                     static_cast<long long>(num_rows), static_cast<long long>(batch + 1),
                     static_cast<long long>(cu_lens->shape[0]),
                     static_cast<long long>(cu_lens->shape[1]));
    }
    const int64_t total_q = mirror_cp_reverse_index->shape[0];
    const int64_t output_len = mirror_cp_index->shape[0];
    if (ks_out->shape[0] != num_ratios || ks_out->shape[1] != output_len) {
        return failf(D41F_ERR_SHAPE, "cp_mirror_scatter: ks_out must be [%lld,%lld], got [%lld,%lld]",
                     static_cast<long long>(num_ratios), static_cast<long long>(output_len),
                     static_cast<long long>(ks_out->shape[0]),
                     static_cast<long long>(ks_out->shape[1]));
    }
    if (ke_out->shape[0] != num_ratios || ke_out->shape[1] != output_len) {
        return failf(D41F_ERR_SHAPE, "cp_mirror_scatter: ke_out must be [%lld,%lld], got [%lld,%lld]",
                     static_cast<long long>(num_ratios), static_cast<long long>(output_len),
                     static_cast<long long>(ke_out->shape[0]),
                     static_cast<long long>(ke_out->shape[1]));
    }
    rc = require_prefix(cu_seqlens_q, "cp_mirror_scatter: cu_seqlens_q");
    if (rc == D41F_OK) {
        rc = require_prefix(cu_seqlens_k, "cp_mirror_scatter: cu_seqlens_k");
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *cu_q = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *cu_k = static_cast<const int32_t *>(cu_seqlens_k->data);
    const int32_t *lens = static_cast<const int32_t *>(cu_lens->data);
    const int64_t lens_stride = cu_lens->stride[0];

    if (static_cast<int64_t>(cu_q[batch]) != total_q) {
        return failf(D41F_ERR_SHAPE,
                     "cp_mirror_scatter: mirror_cp_reverse_index has %lld entries, cu_seqlens_q "
                     "ends at %d",
                     static_cast<long long>(total_q), static_cast<int>(cu_q[batch]));
    }
    // Every row must be a non-negative, non-decreasing prefix whose total is the
    // value recomputed from the inputs: a stale cu_lens is refused instead of
    // read by the binary searches below.
    for (int64_t row = 0; row < num_rows; ++row) {
        const int32_t *row_in = lens + row * lens_stride;
        if (row_in[0] < 0) {
            return failf(D41F_ERR_INVALID, "cp_mirror_scatter: cu_lens[%lld][0] = %d is negative",
                         static_cast<long long>(row), static_cast<int>(row_in[0]));
        }
        for (int64_t i = 1; i <= batch; ++i) {
            if (row_in[i] < row_in[i - 1]) {
                return failf(D41F_ERR_INVALID,
                             "cp_mirror_scatter: cu_lens[%lld] is not monotone at %lld",
                             static_cast<long long>(row), static_cast<long long>(i));
            }
        }
        int64_t total = 0;
        for (int64_t i = 0; i < batch; ++i) {
            if (row == num_rows - 1) {
                const int64_t sq = static_cast<int64_t>(cu_q[i + 1]) - cu_q[i];
                total += 2 * ((sq + cp2 - 1) / cp2);
            } else {
                const int64_t sk = static_cast<int64_t>(cu_k[i + 1]) - cu_k[i];
                total += std::max<int64_t>(1, sk / compress_ratios->values[row]);
            }
        }
        if (static_cast<int64_t>(row_in[batch]) != total) {
            return failf(D41F_ERR_INVALID,
                         "cp_mirror_scatter: cu_lens[%lld] totals %d, expected %lld (stale or "
                         "foreign prefix table)",
                         static_cast<long long>(row), static_cast<int>(row_in[batch]),
                         static_cast<long long>(total));
        }
    }
    const int64_t row_total = lens[num_ratios * lens_stride + batch];
    if (output_len > row_total) {
        return failf(D41F_ERR_SHAPE,
                     "cp_mirror_scatter: output_len %lld exceeds the mirrored total %lld",
                     static_cast<long long>(output_len), static_cast<long long>(row_total));
    }

    // CUDA backing: the second upstream T.Kernel(nb_rev + nb_out, threads=256)
    // launch. bx < nb_rev fills mirror_cp_reverse_index, the rest fills
    // mirror_cp_index/ks_out/ke_out; the binary searches are the same.
    int32_t *reverse_out = static_cast<int32_t *>(mirror_cp_reverse_index->data);
    for (int64_t t = 0; t < total_q; ++t) {
        const int64_t seg = segment_of(cu_q, batch, t);
        const int64_t sq = static_cast<int64_t>(cu_q[seg + 1]) - cu_q[seg];
        const int64_t ps = (sq + cp2 - 1) / cp2;
        const int64_t local = t - cu_q[seg];
        const int64_t blk = local / ps;
        const int64_t half = blk / cp_size;
        const int64_t rank = blk + half * (cp2 - 1 - 2 * blk);
        const int64_t row_start =
            static_cast<int64_t>(lens[num_ratios * lens_stride + seg]);
        reverse_out[t] = static_cast<int32_t>(rank * row_total + row_start + half * ps +
                                              (local - ps * blk));
    }

    int32_t *mirror_out = static_cast<int32_t *>(mirror_cp_index->data);
    int32_t *ks_rows = static_cast<int32_t *>(ks_out->data);
    int32_t *ke_rows = static_cast<int32_t *>(ke_out->data);
    for (int64_t out_pos = 0; out_pos < output_len; ++out_pos) {
        const int64_t seg = segment_of(lens + num_ratios * lens_stride, batch, out_pos);
        const int64_t sq = static_cast<int64_t>(cu_q[seg + 1]) - cu_q[seg];
        const int64_t sk = static_cast<int64_t>(cu_k[seg + 1]) - cu_k[seg];
        const int64_t ps = (sq + cp2 - 1) / cp2;
        const int64_t off = out_pos - lens[num_ratios * lens_stride + seg];
        const int64_t half = off / ps;
        const int64_t blk = cp_rank + half * (cp2 - 1 - 2 * static_cast<int64_t>(cp_rank));
        const int64_t local = ps * blk + (off - half * ps);
        const bool valid = local < sq;
        mirror_out[out_pos] = valid ? static_cast<int32_t>(cu_q[seg] + local) : -1;
        const int64_t delta = valid ? sk - sq + local + 1 : 0;
        for (int64_t ri = 0; ri < num_ratios; ++ri) {
            const int32_t row_start = lens[ri * lens_stride + seg];
            ks_rows[ri * ks_out->stride[0] + out_pos] = row_start;
            ke_rows[ri * ke_out->stride[0] + out_pos] =
                static_cast<int32_t>(row_start + delta / compress_ratios->values[ri]);
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

}  // extern "C"
