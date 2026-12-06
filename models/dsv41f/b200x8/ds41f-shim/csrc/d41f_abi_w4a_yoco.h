/* d41f_abi_w4a_yoco.h - "yoco" entries (YOCO CP boundary + KV index).
 *
 * Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
 *   prepare_cp_mirror.py  yoco_cp_boundary_fused_tl(cp_size)
 *                         -> d41f_yoco_cp_boundary_fused
 *   flash_mla_utils.py    convert_kv_index_tl(s, k, n, block_size)
 *                         -> d41f_convert_kv_index
 *
 * It reuses the cp-mirror family's exclusive-prefix convention and local-index
 * arithmetic (d41f_abi_w4a_decode.h); flash_mla_utils' contract, read off the
 * upstream source, is written out at d41f_convert_kv_index below.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - every int32 tensor is packed in the inner dimensions with an optional
 *     row pad on axis 0 only (stride[0] >= shape[1] * stride[1]); the innermost
 *     stride is 1;
 *   - both entries are write-mostly: the whole call is validated before the
 *     first store, so a rejected call leaves every output untouched and a
 *     caller can retry with different arguments. d41f_convert_kv_index rewrites
 *     its in/out tensor in place, so it validates the complete input in a first
 *     pass and only then converts in a second one;
 *   - factory arguments (cp_size, s, k, n, block_size) are runtime scalars,
 *     checked against each other and against the descriptors before any write.
 *
 * THE PREFIX CONVENTION: cu_seqlens_q / cu_seqlens_k / cu_seqlens_q_c are
 * `batch_size + 1` EXCLUSIVE prefix sums (cu[0] == 0, non-decreasing, sequence
 * i spans [cu[i], cu[i + 1])), exactly as in d41f_prepare_cp_mirror_prefix.
 * They are NOT the `n_seq` inclusive prefixes of
 * d41f_prepare_decode_metadata / d41f_copy_block_tables; the two forms are not
 * interchangeable (see the spec correction table).
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* prepare_cp_mirror.py::yoco_cp_boundary_fused_tl(cp_size)
 *
 * The YOCO consumer CP boundary: given the full-layout and compact-layout query
 * offsets, build the two redistribution tables that move this rank's retained
 * ("contributing") rows from the full mirror layout into the compact mirror
 * layout, and back.
 *
 * Inputs (int32, exclusive prefixes as above):
 *   cu_seqlens_q[batch_size + 1]    full-layout offsets; sequence i has
 *                                   sq_i = cu[i + 1] - cu[i] query tokens;
 *   cu_seqlens_q_c[batch_size + 1]  compact-layout offsets; sequence i keeps
 *                                   sq_c_i = cu_c[i + 1] - cu_c[i] tokens, so
 *                                   clip_i = sq_i - sq_c_i is the number of
 *                                   dropped (prefix) tokens.
 *
 * Outputs (int32):
 *   yoco_contrib_index[contrib_pad_len]
 *       slot pos of this rank's [cp_rank, contrib_pad_len] slice of the
 *       all-gathered flat table: the full-mirror block position
 *       (2*ceil(sq/(2*cp_size)) accumulated per sequence) of the kept token
 *       that this rank contributes, or -1 for a pad slot
 *       (pos >= the rank's own contribution total);
 *   yoco_gathered_reverse_index[total_q_c]
 *       for every compact token g, the flat offset
 *       cp_rank_of_the_token * contrib_pad_len + ordinal_inside_that_rank into
 *       the caller's all-gathered table; this is what the caller feeds to
 *       `gather(gathered_reverse_index, mirror_cp_index_c)`. The value may
 *       exceed total_q_c (it indexes a [cp_size, contrib_pad_len] table), so
 *       this entry only writes total_q_c slots of its output.
 *
 * Per-sequence arithmetic (ps = ceil(sq / (2 * cp_size)), cp2 = 2 * cp_size):
 *   the full-mirror layout splits sequence i into cp2 blocks of ps slots, block
 *   b covering local indices [ps*b, ps*(b+1)); cp_rank r owns blocks r and
 *   cp2 - 1 - r (first and second half, in that order). A local index is
 *   retained when clip <= local < sq. The entry's internal table
 *   cu_lens[cp_size + 1, batch_size + 1] holds, per row, the exclusive prefix
 *   over sequences of the row's contribution count: row r < cp_size counts
 *   kept0 + kept1 of blocks r and cp2 - 1 - r, row cp_size counts 2 * ps (the
 *   full-mirror sequence length); column batch_size holds the row total.
 *
 * Contract decisions:
 *   - ONE entry, both upstream `T.Kernel` launches inside. The upstream Python
 *     wrapper allocates `cu_lens` per call, never exposes it and calls the entry
 *     once per rank, so splitting would either duplicate the prefix scan or add
 *     a caller-owned scratch argument upstream does not have. Keeping one entry
 *     also keeps the PDL ordering (prefix, then output-parallel scatter) inside
 *     the callee instead of turning it into a caller-visible edge. The table
 *     layout above is pinned so the CUDA body can keep it private too; the host
 *     reference builds it in local storage, which is also why there is no
 *     stale-table failure mode here (nothing is read from the caller), unlike
 *     d41f_prepare_cp_mirror_scatter: the prefix inputs are re-validated and the
 *     totals are recomputed from them, never trusted.
 *   - batch_size comes from cu_seqlens_q->shape[0] - 1 and must be >= 1;
 *   - cp_rank must be in [0, cp_size) (upstream asserts the same, unlike the
 *     [0, 2*cp_size) rank space of d41f_prepare_cp_mirror_scatter);
 *   - total_q_c must equal cu_seqlens_q_c[batch_size]: a longer output would
 *     binary-search with seg == batch_size and read one entry past
 *     cu_seqlens_q, so it is refused instead;
 *   - contrib_pad_len must be the maximum contribution count over the ranks,
 *     i.e. the total of every rank row (0 .. cp_size - 1) must be
 *     <= contrib_pad_len. A smaller value would silently truncate a rank's
 *     slice (upstream writes only the requested slots), so it is refused. The
 *     full-mirror row (cp_size) is a sequence-length total, not a contribution
 *     count, and is not bounded by contrib_pad_len;
 *   - 0 <= sq_c_i <= sq_i for every sequence (a compact layout cannot keep more
 *     tokens than the full one); this is what keeps ps >= 1 on every segment the
 *     reverse pass indexes, so no division by zero is reachable;
 *   - cp_size * contrib_pad_len must fit in int32 (the flattened reverse index).
 *
 * Rejections (nothing is written): malformed or foreign-dtype descriptors,
 * cp_size < 1 or > INT32_MAX / 2, cp_rank outside [0, cp_size), batch_size < 1,
 * a prefix that does not start at 0 / is not non-decreasing, sq_c_i outside
 * [0, sq_i], total_q_c != cu_seqlens_q_c[batch_size], a row total that does not
 * fit in int32, cp_size * contrib_pad_len outside int32, or a rank row total
 * above contrib_pad_len.
 */
int32_t d41f_yoco_cp_boundary_fused(const d41f_tensor *cu_seqlens_q,
                                    const d41f_tensor *cu_seqlens_q_c,
                                    d41f_tensor *yoco_contrib_index,
                                    d41f_tensor *yoco_gathered_reverse_index, int32_t cp_size,
                                    int32_t cp_rank, void *stream);

/* flash_mla_utils.py::convert_kv_index_tl(s, k, n, block_size)
 *
 * Converts top-k logical token positions into physical paged-KV slots, in place:
 *
 *   topk_idxs[b, s, k]        in/out, int32. For every row (b, s) and every
 *                             top-k slot k_i:
 *                               k_i <  context_lens[b, s]:
 *                                   x = topk_idxs[b, s, k_i]
 *                                   topk_idxs[b, s, k_i] =
 *                                       block_tables[b, x / block_size] * block_size
 *                                       + x % block_size
 *                               k_i >= context_lens[b, s]: -1
 *   context_lens[b, s]        in, int32: number of live top-k slots of the row.
 *                             Slots at or past it are dead and are overwritten
 *                             with -1 (their previous content is not read).
 *   block_tables[b, n]        in, int32: logical block -> physical block id.
 *
 * s, k and n are the upstream factory arguments; here they must agree with the
 * descriptor extents (topk_idxs is [b, s, k], context_lens [b, s],
 * block_tables [b, n]) and block_size must be >= 1. The physical index is
 * computed as a page number times block_size plus the in-page offset: the page
 * stride is block_size, not 1, which is the whole point of the entry.
 *
 * Bounds (rejected, never clamped):
 *   - context_lens[b, s] must be in [0, n * block_size]; a larger value would
 *     make the kernel read a live topk entry it cannot map;
 *   - every LIVE topk index x must be in [0, n * block_size), so x / block_size
 *     is a valid column of block_tables. Out-of-range indices are refused
 *     instead of being clamped or skipped;
 *   - the mapped value block_tables[b, x / block_size] * block_size + x %
 *     block_size must fit in int32 (a hostile table entry is refused).
 *
 * Because the tensor is rewritten in place, the conversion happens in two
 * passes (validate all, then store all) so a rejected call writes nothing. A
 * second call over already-converted data is out of contract: physical slot ids
 * are only bounded by the paged cache, not by n * block_size, so they can be
 * rejected as out-of-range.
 *
 * Rejections (nothing is written): malformed or foreign-dtype descriptors, a
 * descriptor shape that disagrees with s / k / n, block_size < 1, a context
 * length outside [0, n * block_size], a live topk index outside
 * [0, n * block_size), or a mapped slot that does not fit in int32.
 */
int32_t d41f_convert_kv_index(const d41f_tensor *context_lens, const d41f_tensor *block_tables,
                              d41f_tensor *topk_idxs, int32_t s, int32_t k, int32_t n,
                              int32_t block_size, void *stream);

/* Host-oracle aliases: the same contract computed on the host. Always linked,
 * so a caller (and the parity harness) can compare the CUDA entry against it.
 * The d41f_<op> entry itself never falls back to these. */
int32_t d41f_yoco_cp_boundary_fused_ref(const d41f_tensor *cu_seqlens_q,
                                        const d41f_tensor *cu_seqlens_q_c,
                                        d41f_tensor *yoco_contrib_index,
                                        d41f_tensor *yoco_gathered_reverse_index, int32_t cp_size,
                                        int32_t cp_rank, void *stream);
int32_t d41f_convert_kv_index_ref(const d41f_tensor *context_lens,
                                  const d41f_tensor *block_tables, d41f_tensor *topk_idxs,
                                  int32_t s, int32_t k, int32_t n, int32_t block_size,
                                  void *stream);

#ifdef __cplusplus
}
#endif
