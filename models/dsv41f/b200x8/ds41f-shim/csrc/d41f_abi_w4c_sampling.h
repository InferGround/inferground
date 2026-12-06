/* d41f_abi_w4c_sampling.h - "sampling" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1); float results that must be
 *     bit-comparable state their rounding mode in the header;
 *   - factory parameters become runtime scalars validated before the first
 *     write, so a rejected call writes nothing;
 *   - reuse the conventions the earlier groups already settled (see
 *     csrc/d41f_abi_w4b_kvcache.h for fp8/ue8m0, csrc/d41f_abi_w4b_quant.h for
 *     norm semantics) instead of inventing new ones.
 *
 * Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda)
 * and the entries this file declares:
 *   sampler.py  prepare_verification_metadata_tl(num_steps)
 *                 -> d41f_sampler_prepare_verification_metadata
 *               expand_sampling_params_tl()
 *                 -> d41f_sampler_expand_sampling_params
 *               map_lookup_tl(force_topk, mode, value_dtype)
 *                 -> d41f_sampler_map_lookup
 *               remap_draft_topk_tl(force_topk, vocab_size)
 *                 -> d41f_sampler_remap_draft_topk
 *               get_accept_result_tl(has_golden)
 *                 -> d41f_sampler_get_accept_result
 *               finalize_verification_tl(has_sum_smaller_probs, has_confidence,
 *                                        num_steps, num_stop_tokens)
 *                 -> d41f_sampler_finalize_verification
 * The Python wrapper that drives them is
 * deepinfer/model_executor/layers/tilelang_ops/sampler.py; where its `_ref`
 * functions and the kernels disagree the header says which one this port
 * follows (the kernel, because the kernel is what the ABI replaces).
 *
 * EXACT vs ORDER-DEPENDENT - what the parity stage may compare:
 *
 *   This group normalises nothing. It has no log-sum-exp, no top-p/top-k
 *   threshold and no probability CDF or fixed-point mass; those live in
 *   `random_sampling.py` / `fused_sample.py` and are reached through
 *   d41f_fused_sample (csrc/d41f_abi_w4c_fused.h, which documents the u32
 *   fixed-point selection and its RNG stream). Every expression here is one of:
 *
 *   (a) an integer index/mask computation - `row_to_req`, `local_step`,
 *       `is_verify`, `sample_positions_q` (a wrapping i32 hash multiply by
 *       DRAFT_POS_HASH_MUL = 10000019), the `map_lookup` selection,
 *       `draft_local_ids`, `identity_rows`, the accept/final prefix scan,
 *       `num_generated_tokens` / `num_verified_tokens`, `last_valid_offset`,
 *       `emitted_stop_token`. Integer arithmetic is two's complement and
 *       wraps, exactly like the device i32. These are BIT EXACT.
 *   (b) a bitwise copy of an f32 input (`temperatures_q`, `top_ps_q`,
 *       `aligned_logprobs`' pool values, `sampled_token_logprobs`,
 *       `verified_token_logprobs`, `sampled/verified_top_logprobs`,
 *       `sampled/verified_sum_smaller_probs`). No rounding happens, so these
 *       are BIT EXACT too.
 *   (c) exactly one order-dependent reduction: `batch_confidence_error`, a
 *       float sum whose addends `|accept_probs[row] - confidence_pool[mtp]|`
 *       are each bit exact but whose total depends on the device atomic-add
 *       order. The host reference sums the addends in ascending row order.
 *       A parity case must either pick addends whose running sum is exact in
 *       f32 (e.g. powers of two) or accept an ulp tolerance **for that one
 *       scalar**. Every other output must be compared bit for bit.
 *
 * A CUDA takeover therefore only has to reproduce kernel launch geometry; no
 * expression changes, and no rounding mode is renegotiated.
 */
#ifndef D41F_ABI_W4C_SAMPLING_H
#define D41F_ABI_W4C_SAMPLING_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* tilelang_ops/common.py::DRAFT_POS_HASH_MUL, verbatim. */
#define D41F_SAMPLER_DRAFT_POS_HASH_MUL 10000019

/* ---------------------------------- prepare_verification_metadata_tl --- */

/* sampler.py::prepare_verification_metadata_tl(num_steps)
 *
 *   ftp       [req_cnt] i32: first packed row of each request.
 *   seqlen_q  [req_cnt] i32: rows per request.
 *   row_to_req[total_q] i32 out.
 *   local_step[total_q] i32 out.
 *   is_verify [total_q] u8  out (0/1).
 *
 * Per request `req` and step `step` in [0, seqlen_q[req]):
 *   row = ftp[req] + step; row_to_req[row] = req; local_step[row] = step;
 *   is_verify[row] = (step + 1 < seqlen_q[req]).
 * So the last row of a request is its fresh-sampling row (mask 0) and every
 * earlier row is a verification row (mask 1).
 *
 * The factory argument `num_steps` is dropped upstream (`del num_steps`) and
 * only acts as a JIT cache key, so it is not an ABI scalar (as with
 * `state_cache`'s grid-only arguments).
 *
 * The metadata must tile `total_q`: ftp[0] == 0, ftp[r+1] == ftp[r] +
 * seqlen_q[r], ftp[req_cnt-1] + seqlen_q[req_cnt-1] == total_q. Upstream's
 * `prepare_verification_metadata_ref` packs rows with `repeat_interleave` and
 * therefore assumes exactly that; a hole or an overlap would silently leave
 * output rows unwritten (or let one request clobber another), so it is
 * rejected before the first write. Bit exact.
 */
int32_t d41f_sampler_prepare_verification_metadata(const d41f_tensor *ftp,
                                                   const d41f_tensor *seqlen_q,
                                                   d41f_tensor *row_to_req,
                                                   d41f_tensor *local_step,
                                                   d41f_tensor *is_verify, void *stream);

/* -------------------------------------- expand_sampling_params_tl --- */

/* sampler.py::expand_sampling_params_tl()
 *
 * Per-request [req_cnt] in, packed [total_q] out:
 *   temperatures  f32 -> temperatures_q  f32
 *   top_ps        f32 -> top_ps_q        f32
 *   top_ks        i32 -> top_ks_q        i32
 *   sample_positions i32 -> sample_positions_q i32
 *   seq_seeds     u64 -> seq_seeds_q     u64
 * and
 *   sample_positions_q[row] = sample_positions[row_to_req[row]]
 *                             + local_step[row] * 10000019   (i32, wrapping)
 *   seq_seeds_q[row]        = seq_seeds[row_to_req[row]]
 *
 * `seq_seeds` / `seq_seeds_q` are u64 tensors described as an 8-byte u8 view of
 * `8 * req_cnt` / `8 * total_q` elements, the convention dflash settled (the
 * ABI has no 64-bit dtype code).
 *
 * The multiply and the add are i32 two's complement (the device computes them
 * in i32), so the port does the arithmetic in u32 and casts back: overflow is
 * defined and bit identical to the device. `row_to_req[row]` outside
 * [0, req_cnt) would read outside the input vectors and is rejected. Every
 * copied field is a bitwise copy, so this entry is bit exact.
 */
int32_t d41f_sampler_expand_sampling_params(const d41f_tensor *temperatures,
                                            const d41f_tensor *top_ps,
                                            const d41f_tensor *top_ks,
                                            const d41f_tensor *sample_positions,
                                            const d41f_tensor *seq_seeds,
                                            const d41f_tensor *row_to_req,
                                            const d41f_tensor *local_step,
                                            d41f_tensor *temperatures_q,
                                            d41f_tensor *top_ps_q, d41f_tensor *top_ks_q,
                                            d41f_tensor *sample_positions_q,
                                            d41f_tensor *seq_seeds_q, void *stream);

/* ---------------------------------------------------- map_lookup_tl --- */

#define D41F_SAMPLER_MAP_BY_INDEX 0 /* has_key = false: query is a column */
#define D41F_SAMPLER_MAP_BY_KEY 1   /* has_key = true: match query in key */

/* sampler.py::map_lookup_tl(force_topk, mode, value_dtype)
 *
 *   key   [rows, force_topk] i32 strided (key_stride), only for BY_KEY.
 *   value [rows, force_topk] f32 or i32 strided (value_stride).
 *   query [rows, 1] i32 strided (query_stride).
 *   out   [rows, 1] value dtype strided (out_stride) out.
 *
 * All three factory arguments are runtime scalars. `value_dtype` must name the
 * dtype of both `value` and `out` (D41F_DTYPE_F32 or D41F_DTYPE_I32); a scalar
 * that disagrees with either descriptor is rejected instead of being trusted.
 *
 *   BY_INDEX: q = query[row, 0]; out = value[row, q] when 0 <= q < force_topk,
 *             otherwise the out-of-bounds filler (`-inf` for f32, -1 for i32).
 *             `key` is ignored and may be null (upstream passes None).
 *   BY_KEY:   only a floating-point value dtype is accepted (upstream asserts
 *             it). out = the largest `value[row, j]` over the columns with
 *             `key[row, j] == query[row, 0]`, or `-inf` when no column matches.
 *             A NaN among the matched values propagates (the `max` semantics of
 *             upstream's `map_lookup_ref`).
 *
 * Duplicate keys in one row are a data race in the kernel (every matching lane
 * stores). `map_lookup_ref` resolves them with `.max(-1)`, so the port takes
 * the maximum: a deterministic value that the reference also produces.
 * Selection is integer/exact, so out is bit exact given the inputs.
 */
int32_t d41f_sampler_map_lookup(const d41f_tensor *key, const d41f_tensor *value,
                                const d41f_tensor *query, d41f_tensor *out,
                                int32_t force_topk, int32_t mode, int32_t value_dtype,
                                void *stream);

/* ------------------------------------------------- remap_draft_topk_tl --- */

/* sampler.py::remap_draft_topk_tl(force_topk, vocab_size)
 *
 *   draft_topk_index    [pool_rows, force_topk] i32, dense.
 *   draft_topk_logprobs [pool_rows, force_topk] f32, dense.
 *   draft_token_ids_pool[pool_rows] i32.
 *   target_topk_index   [total_q, force_topk] i32 strided (target_stride).
 *   read_rows           [total_q] i32: pool row of each packed row.
 *   aligned_logprobs    [total_q, force_topk] f32 strided (aligned_stride) out.
 *   draft_local_ids     [total_q] i32 out.
 *   identity_rows       [total_q] i32 out.
 *
 * Per row, with `source = read_rows[row]`, `draft = draft_token_ids_pool[source]`:
 *   identity_rows[row]    = row
 *   draft_local_ids[row]  = the lowest j with
 *                           (u32)target_topk_index[row, j] == (u32)draft, else -1
 *   aligned_logprobs[row, j] = draft_topk_logprobs[source, j']
 *                              for the j' with draft_topk_index[source, j'] ==
 *                              target_topk_index[row, j], else -inf
 *
 * Both multi-match cases are data races upstream (the kernel lets every
 * matching lane store). `remap_draft_topk_ref` resolves `draft_local_ids` with
 * `argmax` over the match mask, i.e. the **lowest** index, which is what the
 * port does; for the pool copy it resolves nothing (torch `scatter_` with
 * duplicate indices is nondeterministic), so the port takes the **lowest**
 * index there too. A parity case must use unique draft indices.
 *
 * Upstream allocates the pool dense and initialises it to -inf, so a target
 * index that the draft row does not contain reads -inf; a target index outside
 * [0, vocab_size) is never gathered and keeps whatever `torch.empty` held. The
 * reference wrapper's `gather`/`scatter_` raise on such an index, so the port
 * rejects every referenced draft index and every target index outside
 * [0, vocab_size): that turns undefined output bytes into a rejection.
 *
 * `force_topk` is the row width (validated against both descriptors, upstream
 * caps it at 16384) and `vocab_size` the pool width; the kernel's shared-memory
 * `pool_size` (25856 / 44032) only selects how many chunks cover [0,
 * vocab_size) and is not an ABI scalar because the result does not depend on it.
 * Integer selection plus a bitwise value copy: bit exact.
 */
int32_t d41f_sampler_remap_draft_topk(const d41f_tensor *draft_topk_index,
                                      const d41f_tensor *draft_topk_logprobs,
                                      const d41f_tensor *draft_token_ids_pool,
                                      const d41f_tensor *target_topk_index,
                                      const d41f_tensor *read_rows,
                                      d41f_tensor *aligned_logprobs,
                                      d41f_tensor *draft_local_ids, d41f_tensor *identity_rows,
                                      int32_t force_topk, int32_t vocab_size, void *stream);

/* ----------------------------------------------- get_accept_result_tl --- */

/* sampler.py::get_accept_result_tl(has_golden)
 *
 *   raw_accept        [total_q] u8 (0/1).
 *   golden            [total_q] i32, required exactly when has_golden != 0
 *                     (upstream passes `candidate_token_ids` as a dummy when it
 *                     has no golden output; the ABI takes null instead).
 *   draft_token_ids_pool [pool_rows] i32, read only by the golden path.
 *   read_rows         [total_q] i32, read only by the golden path.
 *   candidate_token_ids [total_q] i32.
 *   is_verify         [total_q] u8 (0/1).
 *   ftp               [req_cnt] i32.
 *   row_to_req        [total_q] i32.
 *   token_ids_out     [total_q] i32 out.
 *   accept_out        [total_q] u8 out.
 *   is_final_out      [total_q] u8 out.
 *
 * Per row:
 *   accept = raw_accept[row]; token = candidate_token_ids[row]
 *   if has_golden and golden[row] != -1:
 *       accept = (golden[row] == draft_token_ids_pool[read_rows[row]])
 *       token  = golden[row]
 *   alive = no row q in [ftp[req], row) with
 *           is_verify[q] == 0 or effective_accept(q) == 0,   req = row_to_req[row]
 *   token_ids_out[row] = token
 *   accept_out[row]    = alive and is_verify[row] and accept
 *   is_final_out[row]  = alive and (not is_verify[row] or not accept)
 * where `effective_accept(q)` applies the same golden override as `accept`.
 * This is the kernel's serial `while` scan, which is equivalent to
 * `get_accept_result_ref`'s cumsum equality **when the metadata is consistent**
 * (ftp[req] <= row < ftp[req] + seqlen_q[req]); for a row before its request's
 * first row the two disagree, so that case is rejected. `read_rows` is only
 * range checked when the golden path is enabled.
 *
 * Bit exact: booleans and indices only. The kernel is O(total_q^2) per request
 * by construction (a serial prefix scan); the port is too.
 */
int32_t d41f_sampler_get_accept_result(const d41f_tensor *raw_accept, const d41f_tensor *golden,
                                       const d41f_tensor *draft_token_ids_pool,
                                       const d41f_tensor *read_rows,
                                       const d41f_tensor *candidate_token_ids,
                                       const d41f_tensor *is_verify, const d41f_tensor *ftp,
                                       const d41f_tensor *row_to_req, d41f_tensor *token_ids_out,
                                       d41f_tensor *accept_out, d41f_tensor *is_final_out,
                                       int32_t has_golden, void *stream);

/* -------------------------------------------- finalize_verification_tl --- */

/* `d41f_sampler_finalize_verification_args::flags` bits (boolean factory args). */
#define D41F_SAMPLER_FINALIZE_HAS_SUM_SMALLER_PROBS 1u /* has_sum_smaller_probs */
#define D41F_SAMPLER_FINALIZE_HAS_CONFIDENCE 2u        /* has_confidence */

/* sampler.py::finalize_verification_tl(has_sum_smaller_probs, has_confidence,
 *                                      num_steps, num_stop_tokens)
 *
 * Upstream launches twice: a one-CTA launch that zeroes the two step counters
 * and `batch_confidence_error`, then the per-row launch. This entry is the pair,
 * because the second launch reads the first one's stores.
 *
 * What must be present depends on the flags, and an absent tensor is a null
 * pointer here where upstream passes a fabricated placeholder:
 *   has_sum_smaller_probs: sum_smaller_probs [total_q], sampled_sum_smaller_probs
 *                          [req_cnt], verified_sum_smaller_probs [total_q].
 *   has_confidence:        accept_probs [total_q], confidence_pool
 *                          [confidence_pool_rows], mtp_info_read_rows [total_q]
 *                          and the emitted_stop_token output; `stop_token_ids`
 *                          is required iff num_stop_tokens > 0 (0 means "no stop
 *                          token can match" and is a legal request).
 *   topk_n > 0 (taken from the descriptors): top_logprobs / top_token_ids in and
 *                          all four top-k outputs must be present together;
 *                          topk_n == 0 means all seven are null and no top-k
 *                          store happens (upstream's zero-trip loop).
 *
 * Per row (one lane of the row's CTA):
 *   req = row_to_req[row]; step = row - ftp[req];
 *   accepted = effective_accept[row] != 0; is_final = is_final_input[row] != 0;
 *   verified_token_ids[row]        = accepted ? effective_token_ids[row] : -1
 *   verified_token_logprobs[row]   = accepted ? token_logprobs[row] : 0.0f
 *   verified_sum_smaller_probs[row]= accepted ? sum_smaller_probs[row] : 0.0f
 *   if accepted and step < num_steps:      num_generated_tokens[step] += 1
 *   if is_verify[row]:                     num_verified_tokens[min(step, num_steps-1)] += 1
 *   if has_confidence and is_verify[row]:
 *       batch_confidence_error += fabsf(accept_probs[row] - confidence_pool[mtp_info_read_rows[row]])
 *   if is_final:
 *       last_valid_offset[req] = step; sampled_token_ids[req] = effective_token_ids[row];
 *       sampled_token_logprobs[req] = token_logprobs[row]; (+ the sum_smaller output)
 *       if has_confidence:
 *           stop_hit = OR over scan in [0, min(step, num_steps)] of
 *                      (effective_token_ids[ftp[req] + scan] ==
 *                       stop_token_ids[req, s]) for any s in [0, num_stop_tokens)
 *           emitted_stop_token[req] = stop_hit
 *   for k in [0, topk_n):
 *       lp = (accepted or is_final) ? top_logprobs[row, k] : 0.0f
 *       id = (accepted or is_final) ? top_token_ids[row, k] : 0
 *       verified_top_logprobs[row, k] = accepted ? lp : 0.0f
 *       verified_top_token_ids[row, k] = accepted ? id : 0
 *       if is_final: sampled_top_logprobs[req, k] = lp; sampled_top_token_ids[req, k] = id
 *
 * Where the reference wrapper disagrees with the kernel, this port follows the
 * kernel (the kernel is what the ABI replaces) and a parity case must match the
 * kernel, not `finalize_verification_ref`:
 *   - `num_generated_tokens`: the kernel drops a row whose `step >= num_steps`;
 *     the reference clamps such rows into the last slot.
 *   - `emitted_stop_token`: the kernel scans *all* rows of the request up to
 *     `min(step, num_steps)` whether they were accepted or not; the reference
 *     only counts rows with `effective_accept | is_final`. The kernel's scan is
 *     additionally truncated at `num_steps` even when `step > num_steps`.
 *   - requests with no `is_final` row: the kernel writes nothing for them, so
 *     `last_valid_offset`, `sampled_*`, `emitted_stop_token` keep the caller's
 *     bytes. The port does the same (it does not invent values).
 *   - two `is_final` rows in one request: the kernel races; the port writes in
 *     ascending row order, so the highest such row wins.
 *
 * `num_steps` must be >= 1 (a 0 would index `num_verified_tokens[-1]` on the
 * device) and `num_stop_tokens` >= 0. `seqlen_q` is validated and then unused:
 * no expression in the kernel body reads it, but the exported prim_func takes
 * it, so the CUDA takeover needs it.
 *
 * Exactness: everything above is integer/mask/copy except
 * `batch_confidence_error`, the group's single order-dependent reduction (see
 * the header top). Parity: compare all outputs bit for bit except that scalar.
 */
typedef struct d41f_sampler_finalize_verification_args {
    const d41f_tensor *effective_accept;    /* [total_q] u8 */
    const d41f_tensor *is_final_input;      /* [total_q] u8 */
    const d41f_tensor *effective_token_ids; /* [total_q] i32 */
    const d41f_tensor *token_logprobs;      /* [total_q] f32 */
    const d41f_tensor *sum_smaller_probs;   /* [total_q] f32, iff HAS_SUM */
    const d41f_tensor *top_logprobs;        /* [total_q, topk_n] f32 strided, iff topk_n > 0 */
    const d41f_tensor *top_token_ids;       /* [total_q, topk_n] i32 strided, iff topk_n > 0 */
    const d41f_tensor *ftp;                 /* [req_cnt] i32 */
    const d41f_tensor *seqlen_q;            /* [req_cnt] i32, validated, unread */
    const d41f_tensor *row_to_req;          /* [total_q] i32 */
    const d41f_tensor *is_verify;           /* [total_q] u8 */
    const d41f_tensor *accept_probs;        /* [total_q] f32, iff HAS_CONFIDENCE */
    const d41f_tensor *confidence_pool;     /* [pool_rows] f32, iff HAS_CONFIDENCE */
    const d41f_tensor *mtp_info_read_rows;  /* [total_q] i32, iff HAS_CONFIDENCE */
    const d41f_tensor *stop_token_ids;      /* [req_cnt, num_stop_tokens] i32, iff > 0 */
    d41f_tensor *last_valid_offset;         /* [req_cnt] i32 out */
    d41f_tensor *num_generated_tokens;      /* [num_steps] i32 out */
    d41f_tensor *num_verified_tokens;       /* [num_steps] i32 out */
    d41f_tensor *batch_confidence_error;    /* [1] f32 out */
    d41f_tensor *emitted_stop_token;        /* [req_cnt] u8 out, iff HAS_CONFIDENCE */
    d41f_tensor *sampled_token_ids;         /* [req_cnt] i32 out */
    d41f_tensor *sampled_token_logprobs;    /* [req_cnt] f32 out */
    d41f_tensor *sampled_sum_smaller_probs; /* [req_cnt] f32, iff HAS_SUM */
    d41f_tensor *sampled_top_logprobs;      /* [req_cnt, topk_n] f32, iff topk_n > 0 */
    d41f_tensor *sampled_top_token_ids;     /* [req_cnt, topk_n] i32, iff topk_n > 0 */
    d41f_tensor *verified_token_ids;        /* [total_q] i32 out */
    d41f_tensor *verified_token_logprobs;   /* [total_q] f32 out */
    d41f_tensor *verified_sum_smaller_probs;/* [total_q] f32, iff HAS_SUM */
    d41f_tensor *verified_top_logprobs;     /* [total_q, topk_n] f32, iff topk_n > 0 */
    d41f_tensor *verified_top_token_ids;    /* [total_q, topk_n] i32, iff topk_n > 0 */
    int32_t num_steps;
    int32_t num_stop_tokens;
    uint32_t flags;
} d41f_sampler_finalize_verification_args;

int32_t d41f_sampler_finalize_verification(const d41f_sampler_finalize_verification_args *args,
                                           void *stream);

/* ----------------------------------------------- host oracles (d41f_*_ref) --- */

/* Every entry above has a host oracle with the same signature and the `_ref`
 * suffix. The oracles are always compiled; the dispatching names above are weak
 * aliases of them unless csrc/cuda/w4c_sampling_cuda.cu supplies a strong
 * definition (DS41F_WITH_CUDA_OPS=1). The oracles are what the unit tests and the
 * non-GPU parity comparator call, and they additionally validate the *values*
 * held in the buffers (metadata tiling, index ranges, 0/1 masks), which a CUDA
 * launch cannot do on the host. Same contract, same exactness boundary. */
int32_t d41f_sampler_prepare_verification_metadata_ref(const d41f_tensor *ftp,
                                                      const d41f_tensor *seqlen_q,
                                                      d41f_tensor *row_to_req,
                                                      d41f_tensor *local_step,
                                                      d41f_tensor *is_verify, void *stream);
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
                                                d41f_tensor *seq_seeds_q, void *stream);
int32_t d41f_sampler_map_lookup_ref(const d41f_tensor *key, const d41f_tensor *value,
                                    const d41f_tensor *query, d41f_tensor *out,
                                    int32_t force_topk, int32_t mode, int32_t value_dtype,
                                    void *stream);
int32_t d41f_sampler_remap_draft_topk_ref(const d41f_tensor *draft_topk_index,
                                          const d41f_tensor *draft_topk_logprobs,
                                          const d41f_tensor *draft_token_ids_pool,
                                          const d41f_tensor *target_topk_index,
                                          const d41f_tensor *read_rows,
                                          d41f_tensor *aligned_logprobs,
                                          d41f_tensor *draft_local_ids,
                                          d41f_tensor *identity_rows, int32_t force_topk,
                                          int32_t vocab_size, void *stream);
int32_t d41f_sampler_get_accept_result_ref(const d41f_tensor *raw_accept,
                                           const d41f_tensor *golden,
                                           const d41f_tensor *draft_token_ids_pool,
                                           const d41f_tensor *read_rows,
                                           const d41f_tensor *candidate_token_ids,
                                           const d41f_tensor *is_verify, const d41f_tensor *ftp,
                                           const d41f_tensor *row_to_req,
                                           d41f_tensor *token_ids_out, d41f_tensor *accept_out,
                                           d41f_tensor *is_final_out, int32_t has_golden,
                                           void *stream);
int32_t d41f_sampler_finalize_verification_ref(
    const d41f_sampler_finalize_verification_args *args, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_W4C_SAMPLING_H */
