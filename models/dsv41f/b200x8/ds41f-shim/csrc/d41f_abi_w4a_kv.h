/* d41f_abi_w4a_kv.h - KV-index entries, group "kv".
 *
 * Upstream module: get_kv_index.py (load_kv_index_tl, get_fused_dflash_get_input_tl).
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

/* Bool representation: one contract for the host reference and the future CUDA
 * body. Upstream writes two `bool` tensors (valid_token_mask_out and
 * gate_force_random_out), one byte per element. They cross this ABI as
 * D41F_DTYPE_U8 (6) holding exactly 0 (false) or 1 (true); any other dtype is
 * rejected with D41F_ERR_UNSUPPORTED, and a CUDA body must write the same 8-bit
 * 0/1 values. When the matching has_* scalar is 0 the output is optional (may
 * be null) and is left untouched, mirroring the upstream `if has_*` guard.
 */

#ifdef __cplusplus
extern "C" {
#endif

/* Expands per-row (offset, len) into kv index rows: kv_index[n, index_length].
 *
 *   kv_index_offset_len: (n, 2) i32, row r = {offset, len};
 *   flatten_block_tables: (num_blocks) i32, required iff has_block_tables;
 *   kv_index: (n, index_length) i32 output, contiguous row-major.
 *
 * For column j < len (columns >= len are -1):
 *   has_block_tables: table[(offset+j)/block_size]*block_size + (offset+j)%block_size;
 *   block_size == 0:  offset + j;
 *   otherwise (ring buffer inside offset's block):
 *                     (offset/block_size)*block_size + (offset+j)%block_size.
 *
 * index_length, block_size and has_block_tables are TileLang factory constants
 * upstream; here they are runtime scalars and the host reference dispatches on
 * them, so the ABI does not change when the CUDA body replaces the host loops.
 * `stream` is ignored by the host reference and is last for that reason.
 *
 * Returns D41F_ERR_SHAPE when index_length or the row count disagree with the
 * output, or when the block table cannot cover a row's index range;
 * D41F_ERR_UNSUPPORTED for a non-i32 or strided tensor.
 */
int32_t d41f_load_kv_index(const d41f_tensor *kv_index_offset_len,
                           const d41f_tensor *flatten_block_tables,
                           d41f_tensor *kv_index, int32_t index_length, int32_t block_size,
                           int32_t has_block_tables, void *stream);

/* Builds the fixed-stride draft-token inputs of every request: one CTA per
 * (request, draft slot) upstream, one output row per (request, draft slot).
 *
 *   slot_mapping_swa, positions: (total_q) i32;
 *   ftp, last_valid_offset: (real_cnt) i32;
 *   newx_slot_mapping_out, positions_out, input_ids_out: (real_cnt,
 *     dflash_block_size) i32, dflash_block_size taken from the first one;
 *   valid_token_mask_out, gate_force_random_out: same shape, u8
 *     (D41F_DTYPE_U8) holding exactly 0 or 1 (see the header comment);
 *     required only when the matching has_* scalar is 1;
 *   kv_index_out: (real_cnt*dflash_block_size, padded_kv_len) i32.
 *
 * ftp[req] < 0 marks a padding request: its row gets position 0, slot/index -1,
 * valid_token_mask 0 and gate_force_random 0, and input_ids 0.
 * swa_block_size, padded_kv_len and the two has_* values are TileLang factory
 * constants upstream; here they are runtime scalars validated against the
 * tensors. kv_len and window_size stay runtime scalars as upstream.
 * `stream` is ignored by the host reference and is last for that reason.
 */
int32_t d41f_dflash_get_input(
    const d41f_tensor *slot_mapping_swa, const d41f_tensor *positions, const d41f_tensor *ftp,
    const d41f_tensor *last_valid_offset, d41f_tensor *newx_slot_mapping_out,
    d41f_tensor *positions_out, d41f_tensor *input_ids_out, d41f_tensor *valid_token_mask_out,
    d41f_tensor *gate_force_random_out, d41f_tensor *kv_index_out, int32_t swa_block_size,
    int32_t padded_kv_len, int32_t has_valid_token_mask, int32_t has_gate_force_random,
    int32_t kv_len, int32_t window_size, void *stream);

/* Host references (oracles) for the two entries above; see the dispatch rule
 * documented in d41f_abi_w4a_idx.h. Under DS41F_WITH_CUDA_OPS=1 the launcher TU
 * csrc/cuda/w4a_idx_kv_cuda.cu defines d41f_<op> strongly and either launches a
 * bound variant or returns D41F_ERR_UNSUPPORTED naming the tuple; without it the
 * weak definition in w4a_kv_ops.cpp makes d41f_<op> the host reference. */
int32_t d41f_load_kv_index_ref(const d41f_tensor *kv_index_offset_len,
                               const d41f_tensor *flatten_block_tables, d41f_tensor *kv_index,
                               int32_t index_length, int32_t block_size, int32_t has_block_tables,
                               void *stream);
int32_t d41f_dflash_get_input_ref(
    const d41f_tensor *slot_mapping_swa, const d41f_tensor *positions, const d41f_tensor *ftp,
    const d41f_tensor *last_valid_offset, d41f_tensor *newx_slot_mapping_out,
    d41f_tensor *positions_out, d41f_tensor *input_ids_out, d41f_tensor *valid_token_mask_out,
    d41f_tensor *gate_force_random_out, d41f_tensor *kv_index_out, int32_t swa_block_size,
    int32_t padded_kv_len, int32_t has_valid_token_mask, int32_t has_gate_force_random,
    int32_t kv_len, int32_t window_size, void *stream);

#ifdef __cplusplus
}
#endif
