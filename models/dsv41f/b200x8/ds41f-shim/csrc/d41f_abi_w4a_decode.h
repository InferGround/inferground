/* d41f_abi_w4a_decode.h - decode-metadata entries, group "decode".
 *
 * Upstream modules: prepare_decode_metadata.py, prepare_cp_mirror.py.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1);
 *   - the entries are write-mostly: on rejection nothing is written, so a caller
 *     can retry with different arguments without a stale half-filled buffer.
 *     Every entry therefore validates the whole call (including domain bounds
 *     the device kernel would read unbounded) before its first store;
 *   - i32 tensors may carry a row pad: the innermost stride is 1, every inner
 *     dimension is packed, and only axis 0 may be padded (stride[0] >=
 *     shape[1] * stride[1]). Upstream grows the ratio-row length (`*_stride`)
 *     independently of the token count, so the pad is a real feature and is
 *     never written here.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime form of one TileLang factory ratio tuple (ca_ratios, dense_ratios,
 * sparse_ratios, compress_ratios).
 *
 * Upstream passes a Python tuple that the tracer unrolls at trace time, so the
 * values are compile-time constants and every per-ratio write is keyed by
 * `enumerate(tuple)`. Here the tuple is host memory the caller owns and the shim
 * only reads during the call (the same lifetime model as the strings in
 * d41f_backend_config): `values[i]` is the ratio of row i and `count` is the row
 * count. A CUDA body may stage the table on the device and keep the entry
 * signature, but must keep the row order.
 *
 * `count == 0` is the empty tuple: d41f_prepare_decode_metadata then leaves the
 * matching output's single dummy row (upstream `max(num_x, 1)`) untouched. The
 * cp-mirror entries require at least one ratio, because both address row
 * `count` of `cu_lens` and ks_out/ke_out are `[count, output_len]`.
 */
typedef struct d41f_ratio_table {
    const int32_t *values; /* `count` entries in host memory; null iff count == 0 */
    int32_t count;
} d41f_ratio_table;

/* 4.8 prepare_decode_metadata.py::prepare_v4_decode_metadata_tl(
 *        max_seqlen_q, max_num_blocks, window_size, swa_block_size, block_size,
 *        force_load_balance, ca_ratios, dense_ratios, sparse_ratios)
 *
 * The decode-step metadata assembly: 7 sequence-level inputs and 13 per-token
 * outputs, one 128-thread CTA per sequence upstream.
 *
 * Inputs (int32 unless noted):
 *   seqlens_q[n_seq], seqlens_k[n_seq]      query / KV length per sequence;
 *   cu_seqlens_q[n_seq]                     INCLUSIVE prefix of seqlens_q:
 *                                           q_base(i) = i == 0 ? 0 : cu[i-1]
 *                                           (that is how upstream indexes it,
 *                                           not the usual cu[0] == 0 form);
 *   block_tables_in[total_blocks]           compact concatenation of the per
 *                                           sequence block tables;
 *   block_tables_offsets[n_seq + 1]         offsets[i]..offsets[i+1] is sequence
 *                                           i's slice of block_tables_in;
 *   state_block_idx_in[n_seq]               sliding-window state slot;
 *   is_placeholder[n_seq]                   u8 (dtype 6); any non-zero byte is
 *                                           true (upstream loads it as T.bool).
 *
 * Outputs, indexed by the flat token index q_off = q_base(i) + j:
 *   positions[total_q]            pos = seqlens_k[i] - seqlens_q[i] + j
 *   valid_token_mask[total_q]     u8: is_placeholder ? 0 : 1
 *   gate_force_random[total_q]    u8: force_load_balance
 *   fix_routing_mask[total_q]     u8: 0
 *   context_lens[total_q]         pos + 1
 *   klen[ns, klen_stride]         klen[r][q_off] = (pos + 1) / sparse_ratios[r]
 *   kv_ca_index_offset_len[nd, kv_ca_stride, 2]
 *                                 [r][q_off] = {q_off * max_num_blocks * tpb,
 *                                              (pos + 1) / dense_ratios[r]}
 *                                 with tpb = block_size / dense_ratios[r]
 *   kv_swa_index_offset_len[total_q, 2]
 *                                 {state_id * swa_block_size
 *                                    + (pos - swa_len + 1) % swa_block_size,
 *                                  swa_len}, swa_len = min(pos + 1, window_size)
 *   slot_mapping_store_swa[total_q]
 *                                 state_id * swa_block_size + pos % swa_block_size
 *   query_indices[total_q]        is_placeholder ? 998244353 : i
 *   state_block_idx_out[total_q]  state_block_idx_in[i]
 *   positions_c[nc, pos_ca_stride]
 *                                 compressed position: (pos + 1) % ratio == 0 =>
 *                                 (pos / ratio) * ratio, else 0
 *   slot_mapping_store_ca[nc, slot_ca_stride]
 *                                 block_tables_in[offsets[i] + cn / cbs] * cbs
 *                                     + cn % cbs   with cn = pos / ratio and
 *                                 cbs = block_size / ratio, written only when
 *                                 (pos + 1) % ratio == 0; every other token is
 *                                 the -1 pad slot.
 * ns = max(len(sparse_ratios), 1), nd = max(len(dense_ratios), 1),
 * nc = max(len(ca_ratios), 1); the dummy row of an empty family is untouched.
 * `kv_ca_index_offset_len` is 3-D: stride[1] == 2 keeps the trailing (offset,
 * len) pair packed, and stride[0] is the row stride (>= 2 * total_q).
 *
 * Only min(seqlens_q[i], max_seqlen_q) tokens per sequence are written, exactly
 * like the upstream `for j in T.Parallel(max_seqlen_q): if j < sq`, so a longer
 * sequence is truncated and its tail elements keep their previous content. Every
 * element outside the written token set (row pads included) is untouched.
 *
 * Rejections (nothing is written): a descriptor that is null, not i32 (or not u8
 * for the three masks and the placeholder input), not packed-with-row-pad, or
 * whose extent disagrees with the call (all per-token outputs must share total_q,
 * and a ratio-row count must be max(len, 1) with a row stride >= total_q);
 * seqlens_q < 0; seqlens_k < seqlens_q (a negative start position would make
 * floor and truncating division disagree, so it is refused); min(sq,
 * max_seqlen_q) pushing a token past total_q; block_tables_offsets not monotone
 * inside [0, total_blocks]; a compression ratio outside [1, block_size] (cbs
 * would be 0); a CA block lookup past the sequence's own block-table slice; a
 * layout scalar whose int32 offset product overflows; or force_load_balance
 * outside {0, 1}.
 *
 * Factory arguments become runtime scalars: max_seqlen_q, max_num_blocks,
 * window_size, swa_block_size, block_size and force_load_balance are validated
 * against each other and against the descriptors, and the three ratio tuples are
 * d41f_ratio_table. `stream` is last, unused by this host reference, and kept so
 * the CUDA body needs no ABI change.
 */
int32_t d41f_prepare_decode_metadata(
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
    d41f_tensor *slot_mapping_store_ca, void *stream);

/* 4.8 prepare_decode_metadata.py::copy_block_tables_tl(max_seqlen_q,
 *        max_num_blocks, BLOCK_SIZE)
 *
 * Expands the compact block table into one row per token: block_tables_out
 * [total_q, max_num_blocks] gets, for every token q_off of sequence i, the first
 * min(offsets[i+1] - offsets[i], max_num_blocks) entries of its slice. The rest
 * of the row (the row pad, the clipped tail and every token of a truncated
 * sequence) keeps its previous content. seqlens_q/cu_seqlens_q use the inclusive
 * prefix of d41f_prepare_decode_metadata.
 *
 * BLOCK_SIZE is only the upstream inner tile width (it exists to keep the
 * register estimate small); it has no per-element meaning and is therefore not
 * part of the ABI. max_num_blocks is a runtime scalar and must equal the output
 * width. Rejections (nothing is written): a malformed/strided/foreign-dtype
 * descriptor, cu_seqlens_q not sharing n_seq, offsets not monotone inside
 * [0, total_blocks], a truncation that would pass total_q rows, or
 * max_seqlen_q < 1.
 */
int32_t d41f_copy_block_tables(const d41f_tensor *seqlens_q, const d41f_tensor *cu_seqlens_q,
                               const d41f_tensor *block_tables_in,
                               const d41f_tensor *block_tables_offsets,
                               d41f_tensor *block_tables_out, int32_t max_seqlen_q,
                               int32_t max_num_blocks, void *stream);

/* 4.9 prepare_cp_mirror.py::prepare_cp_mirror_tl(cp_size, compress_ratios),
 *     phase 1 of 2: the prefix scan ("cu_lens").
 *
 * Upstream compiles one prim_func that launches two kernels with a PDL
 * dependency between them: a prefix scan over `num_ratios + 1` rows, then an
 * output-parallel scatter that reads the table the first kernel wrote. The port
 * splits them into two entries because the intermediate table is a real
 * argument: the caller runs this entry once, then d41f_prepare_cp_mirror_scatter
 * (possibly several times, once per cp_rank).
 *
 * Shapes (all int32):
 *   cu_seqlens_q[batch_size + 1], cu_seqlens_k[batch_size + 1]
 *       exclusive prefix sums: cu[0] == 0 and the array is non-decreasing, so
 *       sequence i spans [cu[i], cu[i + 1]);
 *   cu_lens[num_ratios + 1, batch_size + 1]
 *       output. Row r < num_ratios is the exclusive prefix of
 *       max(1, sk_i / compress_ratios[r]) over the sequences; row num_ratios is
 *       the exclusive prefix of 2 * ceil(sq_i / (2 * cp_size)), the mirrored
 *       block layout. Column batch_size holds the row total. Upstream computes it
 *       with a 256-wide shared-tile cumsum; the host reference computes the same
 *       exclusive prefix directly, because the tail of every tile is zero-filled
 *       and therefore contributes nothing.
 *
 * Rejections (nothing is written): malformed descriptors, cp_size < 1 or
 * cp_size > INT32_MAX / 2, an empty compress_ratios table or a ratio < 1,
 * batch_size < 1, cu_seqlens_* not starting at 0 / not non-decreasing, a cu_lens
 * extent that is not [num_ratios + 1, batch_size + 1], or a row total that does
 * not fit in int32.
 */
int32_t d41f_prepare_cp_mirror_prefix(const d41f_tensor *cu_seqlens_q,
                                      const d41f_tensor *cu_seqlens_k, d41f_tensor *cu_lens,
                                      int32_t cp_size, const d41f_ratio_table *compress_ratios,
                                      void *stream);

/* 4.9 prepare_cp_mirror.py::prepare_cp_mirror_tl(cp_size, compress_ratios),
 *     phase 2 of 2: the output-parallel scatter.
 *
 * Args (all int32; cp_rank is the kernel argument upstream already has):
 *   cu_seqlens_q[batch_size + 1], cu_seqlens_k[batch_size + 1]  as in phase 1;
 *   cu_lens[num_ratios + 1, batch_size + 1]  phase 1's table, re-checked here;
 *   mirror_cp_reverse_index[total_q]  output, one entry per gathered token:
 *       seg   = last i with cu_seqlens_q[i] <= t   (binary search over [0, batch))
 *       ps    = ceil(sq_seg / (2 * cp_size))       (>= 1, the segment is non-empty)
 *       local = t - cu_seqlens_q[seg]; blk = local / ps; half = blk / cp_size
 *       rank  = blk + half * (2 * cp_size - 1 - 2 * blk)
 *       entry = rank * cu_lens[num_ratios][batch_size] + cu_lens[num_ratios][seg]
 *               + half * ps + (local - ps * blk)
 *     The value is a flat offset into the caller's
 *     [2 * cp_size, cu_lens[num_ratios][batch_size]] gather table, so it may
 *     exceed total_q; this entry only writes total_q entries of its output.
 *   mirror_cp_index[output_len]  output, the inverse mapping:
 *       seg   = last i with cu_lens[num_ratios][i] <= out_pos
 *       off   = out_pos - cu_lens[num_ratios][seg]; half = off / ps
 *       blk   = cp_rank + half * (2 * cp_size - 1 - 2 * cp_rank)
 *       local = ps * blk + (off - half * ps)
 *       entry = local < sq_seg ? cu_seqlens_q[seg] + local : -1
 *       (the -1 marks mirror padding: the block has no matching source token);
 *   ks_out[num_ratios, output_len], ke_out[num_ratios, output_len]  outputs:
 *       delta = local < sq_seg ? sk_seg - sq_seg + local + 1 : 0
 *       ks_out[r][out_pos] = cu_lens[r][seg]
 *       ke_out[r][out_pos] = cu_lens[r][seg] + delta / compress_ratios[r]
 *     with row pads allowed on axis 0 of every 2-D output.
 *
 * Contract decisions for the parts upstream does not annotate:
 *   - batch_size comes from cu_seqlens_q->shape[0] - 1 and the ratio count from
 *     compress_ratios; num_rows = num_ratios + 1 must match cu_lens->shape[0];
 *   - total_q must equal cu_seqlens_q[batch_size] (the reverse index covers
 *     exactly the gathered tokens) and output_len must be <= the
 *     cu_lens[num_ratios][batch_size] total (the scatter would otherwise walk
 *     past the last segment); a shorter output_len simply stops early;
 *   - cp_rank must be in [0, 2 * cp_size), which is what makes blk a valid block
 *     index and the reverse/forward maps mutual inverses;
 *   - the table is verified before use: every cu_lens row must be non-negative
 *     and non-decreasing, and each row total must equal the value recomputed
 *     from cu_seqlens_q/cu_seqlens_k, so a stale or foreign cu_lens (phase 1
 *     never ran for these inputs) is rejected instead of read.
 *
 * Rejections (nothing is written): the ones above plus cp_size < 1,
 * cp_size > INT32_MAX / 2, an empty compress_ratios table or a ratio < 1,
 * malformed or strided descriptors, and an output extent that disagrees with
 * output_len / num_ratios.
 */
int32_t d41f_prepare_cp_mirror_scatter(const d41f_tensor *cu_seqlens_q,
                                       const d41f_tensor *cu_seqlens_k,
                                       const d41f_tensor *cu_lens,
                                       d41f_tensor *mirror_cp_reverse_index,
                                       d41f_tensor *mirror_cp_index, d41f_tensor *ks_out,
                                       d41f_tensor *ke_out, int32_t cp_size, int32_t cp_rank,
                                       const d41f_ratio_table *compress_ratios, void *stream);

/* Host-oracle aliases: the same contract computed on the host. Always
 * linked, so a caller (and the parity harness) can compare the CUDA entry
 * against it. The d41f_<op> entry itself never falls back to these. */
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
    d41f_tensor *slot_mapping_store_ca, void *stream);
int32_t d41f_copy_block_tables_ref(const d41f_tensor *seqlens_q, const d41f_tensor *cu_seqlens_q,
                               const d41f_tensor *block_tables_in,
                               const d41f_tensor *block_tables_offsets,
                               d41f_tensor *block_tables_out, int32_t max_seqlen_q,
                               int32_t max_num_blocks, void *stream);
int32_t d41f_prepare_cp_mirror_prefix_ref(const d41f_tensor *cu_seqlens_q,
                                      const d41f_tensor *cu_seqlens_k, d41f_tensor *cu_lens,
                                      int32_t cp_size, const d41f_ratio_table *compress_ratios,
                                      void *stream);
int32_t d41f_prepare_cp_mirror_scatter_ref(const d41f_tensor *cu_seqlens_q,
                                       const d41f_tensor *cu_seqlens_k,
                                       const d41f_tensor *cu_lens,
                                       d41f_tensor *mirror_cp_reverse_index,
                                       d41f_tensor *mirror_cp_index, d41f_tensor *ks_out,
                                       d41f_tensor *ke_out, int32_t cp_size, int32_t cp_rank,
                                       const d41f_ratio_table *compress_ratios, void *stream);

#ifdef __cplusplus
}
#endif
