/* d41f_abi_w4b_gather.h - "gather" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1);
 *   - factory parameters become runtime scalars and are validated against the
 *     descriptors before the first write, so a rejected call writes nothing;
 *   - copy the ABI/dtype/layout decisions the earlier groups settled (see
 *     csrc/d41f_abi_w4a_idx.h for the house style) instead of inventing new ones.
 *
 *
 * Group-wide rules that fall out of the sources:
 *   - every value tensor here is int32 (dtype 5) except the byte gather, which
 *     is dtype 6 (u8) because upstream views both operands as int8 bytes;
 *   - 2-D tensors are row-major with an optional row pad: stride[1] == 1 and
 *     stride[0] >= shape[1]; 1-D tensors are contiguous: stride[0] == 1;
 *   - the two ZOS entries treat `cu_seqlens_q` as the n_seq-element INCLUSIVE
 *     prefix of `seqlens_q` (q_base(s) = cu[s-1], 0 for s == 0), not the
 *     batch+1 exclusive prefix prepare_cp_mirror uses. Both entries re-derive
 *     that prefix and require total_q == cu[n_seq-1], so a stale table is
 *     rejected instead of read;
 *   - a rejected call leaves every output element at its previous value: all
 *     shape, scalar and content checks (remap, accepted counts, table indices)
 *     run before the first write.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* gather.py::gather_tl(D, dtype, index_dtype, x_stride, threads)
 *
 * Bytewise row gather (upstream `gather(x, index)`), the row-copy used by the
 * speculative path. `x` is [n, D] and `y` is [m, D] with D counted in BYTES:
 * upstream flattens both operands with `_flat_dense_int8`, so one int8 kernel
 * serves every element type and the element dtype never reaches the kernel.
 * This entry therefore accepts dtype 6 (u8 = one raw byte) only, and a wider
 * descriptor is D41F_ERR_UNSUPPORTED rather than silently element-wise.
 * `index` is [m] int32; the ABI has no int64 dtype code, so upstream's int64
 * index variant is rejected here.
 *
 *   y[i, b] = x[index[i], b]   when 0 <= index[i] < n
 *   y[i, b] = 0                otherwise (out-of-range indices zero-fill)
 *
 * `x` may carry a row pad (upstream's `x[:, :d]` view): stride[0] >= D bytes is
 * honoured on read, and the pad is never copied. `y` is row-major with
 * stride[1] == 1 and stride[0] >= D; its row pad is left untouched.
 * `d` is the factory D and must equal both shape[1]s; `threads` is the CTA width
 * of the device kernel (32..1024, a multiple of 32) and does not change which
 * elements are written. Grid upstream: nbd * nbm blocks, with
 * nbd = ceildiv(D, BD), BD = min(next_pow2(D), C) and C = 1024 / 2048 / 16384
 * for D <= 4 / D <= 128 / larger D; each block writes one (row, column) tile.
 */
int32_t d41f_gather(const d41f_tensor *x, const d41f_tensor *index, d41f_tensor *y, int32_t d,
                    int32_t threads, void *stream);

/* gather_engram_tokens_zos.py::gather_engram_tokens_zos_tl(
 *     max_seqlen_q, max_ngram_size, engram_compressed_pad_token, image_sentinel)
 *
 * Builds the ngram lookback rows for the ZOS (no token-overlap scheduling)
 * decode step. nextn = max_seqlen_q - 1 and window_size = nextn +
 * max_ngram_size - 1. With q_base(s) = cu_seqlens_q[s-1] (0 for s == 0),
 * pidx = remap[s], nr = nextn - prev_num_accepted_tokens[pidx] when pidx >= 0
 * else nextn, base = window_size - nr, and q_off = q_base(s) + j, the kernel
 * walks r = 0..max_ngram_size-1 in order for every j < seqlens_q[s]:
 *
 *   once the image sentinel was hit at a lower r, every higher r is padded;
 *   j >= r, pidx <  0: token = curr_fresh[s, j-r]
 *   j >= r, pidx >= 0: token = lookup_table[prev_sampled_token_ids[pidx]]
 *                              when j == r, else
 *                              lookup_table[prev_predict_token_ids[pidx, j-r-1]]
 *   j <  r:            token = win_compressed[s, base + j - r]
 *   token == image_sentinel -> out_ngram_token_ids[q_off, r] =
 *                              engram_compressed_pad_token, and the remaining r
 *                              of that (s, j) are padded too;
 *   otherwise               out_ngram_token_ids[q_off, r] = token
 *
 * Shapes: win_compressed [n_seq, window_size], curr_fresh [n_seq, max_seqlen_q],
 * prev_sampled_token_ids and prev_num_accepted_tokens [prev_n_seq],
 * prev_predict_token_ids [prev_n_seq, nextn], remap / seqlens_q / cu_seqlens_q
 * [n_seq], lookup_table [vocab], out_ngram_token_ids [total_q, max_ngram_size].
 * The three prev_* tensors may be empty (prev_n_seq == 0) and
 * prev_predict_token_ids may have a zero-length second axis when nextn == 0, so
 * their shapes may be zero along the axes the kernel skips.
 *
 * Rejected before any write, with D41F_ERR_INVALID: seqlens_q[s] outside
 * [0, max_seqlen_q]; remap[s] outside [-1, prev_n_seq); a referenced
 * prev_num_accepted_tokens outside [0, nextn] (otherwise `base` leaves the
 * window); a referenced lookup index outside [0, vocab). D41F_ERR_SHAPE:
 * cu_seqlens_q is not the inclusive prefix of seqlens_q, total_q differs from
 * cu[n_seq-1], or a descriptor shape disagrees with a factory scalar. The
 * device kernel keeps the upstream unchecked loads; this host oracle refuses
 * them, and an out-of-window read cannot be reached through this entry.
 */
int32_t d41f_gather_engram_tokens_zos(
    const d41f_tensor *win_compressed, const d41f_tensor *curr_fresh,
    const d41f_tensor *prev_sampled_token_ids, const d41f_tensor *prev_predict_token_ids,
    const d41f_tensor *prev_num_accepted_tokens, const d41f_tensor *remap,
    const d41f_tensor *lookup_table, const d41f_tensor *seqlens_q,
    const d41f_tensor *cu_seqlens_q, d41f_tensor *out_ngram_token_ids, int32_t max_seqlen_q,
    int32_t max_ngram_size, int32_t engram_compressed_pad_token, int32_t image_sentinel,
    void *stream);

/* gather_input_ids_zos.py::gather_input_ids_zos_tl(max_seqlen_q)
 *
 * Materialises the token ids of the current decode step from either the fresh
 * token table or the previous batch's sampled/predicted ids. nextn =
 * max_seqlen_q - 1, and for every (s, j) with j < seqlens_q[s], with
 * q_base(s) = cu_seqlens_q[s-1] (0 for s == 0) and pidx = remap[s]:
 *
 *   pidx < 0:               out_input_ids[q_base + j] = fresh_tokens[s, j]
 *   pidx >= 0 and j == 0:   out_input_ids[q_base + j] = prev_sampled_token_ids[pidx]
 *   pidx >= 0 and j >  0:   out_input_ids[q_base + j] = prev_predict_token_ids[pidx, j-1]
 *
 * Shapes: fresh_tokens [n_seq, max_seqlen_q], prev_sampled_token_ids
 * [prev_n_seq], prev_predict_token_ids [prev_n_seq, nextn], remap / seqlens_q /
 * cu_seqlens_q [n_seq], out_input_ids [total_q]. prev_n_seq may be 0 when every
 * remap entry is -1, and prev_predict_token_ids has a zero-length second axis
 * when max_seqlen_q == 1; both are legal upstream (the reference wrapper has an
 * explicit empty-input path) and are accepted here.
 *
 * The same rejection rules as the engram entry apply, minus the lookup table:
 * seqlens_q[s] in [0, max_seqlen_q] and the cu prefix / total_q cross-checks
 * run before the first write.
 */
int32_t d41f_gather_input_ids_zos(const d41f_tensor *fresh_tokens,
                                  const d41f_tensor *prev_sampled_token_ids,
                                  const d41f_tensor *prev_predict_token_ids,
                                  const d41f_tensor *remap, const d41f_tensor *seqlens_q,
                                  const d41f_tensor *cu_seqlens_q, d41f_tensor *out_input_ids,
                                  int32_t max_seqlen_q, void *stream);

#ifdef __cplusplus
}
#endif
