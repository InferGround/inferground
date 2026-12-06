/* d41f_abi_w4a_meta.h - metadata entries, group "meta".
 *
 * Upstream modules: store_mtp_info.py, candidate_blocks.py.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - dtypes are pinned per tensor and anything else is rejected:
 *       bf16 (1)  logits, block_scores (upstream `T.bfloat16`);
 *       f32  (0)  logprobs, confidence and their pools;
 *       i32  (5)  every index/count tensor (write slots, token ids, valid lens,
 *                 valid blocks, task ids, candidate blocks, compact indices).
 *   - 1-D tensors are contiguous (stride[0] == 1); 2-D and 3-D tensors are
 *     row-major with a possible row pad, so the strided views upstream marks as
 *     `T.StridedTensor` are expressible without a copy:
 *       stride[last] == 1, stride[d] >= shape[d + 1] * stride[d + 1].
 *     The host reference indexes with the descriptor strides; a CUDA body may
 *     keep the same rule.
 *   - every TileLang factory argument is a runtime scalar here and is validated
 *     against the descriptors before anything is written, so a rejected call
 *     leaves every output untouched. A flag scalar must be exactly 0 or 1.
 *   - optional tensors follow the two upstream call wrappers exactly:
 *       store_mtp_info: absent means null, and a descriptor with the matching
 *         flag at 0 is a rejection (upstream passes None);
 *       candidate restore: output_idx_offset is always allocated upstream, so a
 *         descriptor supplied with has_offset == 0 is accepted and ignored.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 4.5 store_mtp_info.py::store_mtp_info_tl(nextn, vocab_size, has_index,
 *     has_confidence)
 *
 * Copies every request's `nextn` decode steps into the MTP row pools:
 *   write_slots[req_cnt]                       i32, destination slot per request;
 *   token_ids[req_cnt,nextn]                   i32;
 *   logprobs[req_cnt,nextn,vocab_size]         f32;
 *   logprobs_index[req_cnt,nextn,vocab_size]   i32, required iff has_index;
 *   confidence[req_cnt,nextn]                  f32, required iff has_confidence;
 *   token_ids_pool[pool_rows]                  i32 output;
 *   logprobs_pool[pool_rows,vocab_size]        f32 output;
 *   logprobs_index_pool[pool_rows,vocab_size]  i32 output, iff has_index;
 *   confidence_pool[pool_rows]                 f32 output, iff has_confidence.
 * with `base = write_slots[req] * nextn`:
 *   - write_slots[req] == 0 skips the whole request (slot 0 is the reserved
 *     padding row, so its contents survive);
 *   - otherwise pool row `base + step` receives logprobs[req, step, :] (and
 *     logprobs_index[req, step, :] when has_index);
 *   - pool rows `base .. base + nextn - 1` of token_ids_pool (and
 *     confidence_pool when has_confidence) receive token_ids[req, :] (and
 *     confidence[req, :]) exactly once, by the step == 0 CTA upstream.
 * `nextn` and `vocab_size` are the factory arguments; here they are runtime
 * scalars and must equal token_ids->shape[1] and logprobs->shape[2]. Every
 * written slot must satisfy 0 <= write_slots[req] < pool_rows / nextn and
 * pool_rows % nextn == 0 (the upstream pool is num_slots * nextn rows including
 * slot 0). Duplicate slots are outside the contract: the device CTAs would race
 * for one row, while the host reference applies requests in ascending order.
 *
 * Grid upstream: req_cnt * nextn CTAs, threads = 256 when vocab_size <= 4096
 * else 512, copying ceildiv(vocab_size, B) tiles of
 * B = min(threads * 16, next_pow2(vocab_size)) with a boundary predicate; the
 * per-request guard, the single-writer token/confidence rows and the row index
 * `write_slots[req] * nextn + step` are the parts the host reference below
 * reproduces. CUDA takeover: the body of that kernel replaces the copy loops;
 * the entry name and signature do not change.
 */
int32_t d41f_store_mtp_info(const d41f_tensor *write_slots, const d41f_tensor *token_ids,
                            const d41f_tensor *logprobs, const d41f_tensor *logprobs_index,
                            const d41f_tensor *confidence, d41f_tensor *token_ids_pool,
                            d41f_tensor *logprobs_pool, d41f_tensor *logprobs_index_pool,
                            d41f_tensor *confidence_pool, int32_t nextn, int32_t vocab_size,
                            int32_t has_index, int32_t has_confidence, void *stream);

/* 4.7.1 candidate_blocks.py::candidate_block_max_tl(max_model_len, block_size)
 *
 * Per row and per candidate block:
 *   block_scores[row, block] = max over the columns of the block that are
 *     below valid_lens[row], capped at the largest finite bf16 value
 *     (upstream's call wrapper `candidate_block_max_ref` clamps there);
 *   block_scores[row, valid_blocks[row] - 1] = +inf when valid_blocks[row] > 0,
 *     so candidate selection always includes the block that holds the newest
 *     tokens (the only partial block is exactly this one, which is why masking
 *     the partial block to valid_lens is unobservable in the contract region);
 *   columns at or past valid_blocks[row] are unspecified upstream; the host
 *     reference writes -inf there, which is also what the reference wrapper
 *     produces, and leaves the block_scores row pad untouched.
 *   valid_blocks[row] = min(ceildiv(valid_lens[row], block_size), num_blocks),
 *     num_blocks = ceildiv(max_model_len, block_size).
 *
 * Compacted task table (the two outputs whose task-id encoding matters):
 *   tokens_per_request = (2 * 8192 / block_size) * block_size, i.e. 16384 for
 *     the block sizes upstream allows (8 and 16); this port accepts any
 *     block_size in [1, 16384] so the oracle harness can sweep it;
 *   requests_per_cta = 2, max_tasks_per_group =
 *     ceildiv(max_model_len, tokens_per_request), num_groups =
 *     ceildiv(num_rows, 2); group g covers rows 2g and 2g+1;
 *   tasks_per_group(g) = ceildiv(max(valid_lens of the rows of g),
 *     tokens_per_request); num_tasks = sum over groups; task ids are laid out
 *     group by group as `g * max_tasks_per_group + t`, 0 <= t <
 *     tasks_per_group(g).
 * The 2-row packing and the 16384-token tile are upstream grid constants and
 * are part of the task-id encoding, so they are not ABI scalars.
 *
 * Descriptors:
 *   logits[num_rows,max_model_len]        bf16, strided rows;
 *   valid_lens[num_rows]                  i32, each in [0, max_model_len];
 *   block_scores[num_rows,num_blocks]     bf16 output, strided rows (no row
 *                                         padding: the reduce store is
 *                                         predicated on row < num_rows);
 *   valid_blocks[V]                       i32 output with V = shape[0], where
 *                                         V % 4 == 0 and V >= align(num_rows,4);
 *                                         the minimal valid V is
 *                                         align(num_rows,4). Entries
 *                                         [num_rows,V) are written 0, because
 *                                         the prep kernel walks every declared
 *                                         entry in 2-row chunks with a zero
 *                                         group length for the padding rows.
 *                                         V must be declared truthfully: the
 *                                         kernel writes V entries in 2-row
 *                                         chunks and the reduce step reads two
 *                                         entries per 2-row group, hence the
 *                                         multiple-of-4 rule above;
 *   task_ids[>= num_groups * max_tasks_per_group] i32 output (no padding is
 *                                         touched: the prep kernel writes only
 *                                         the num_tasks entries it filled);
 *   num_tasks[1]                          i32 output (exactly one element).
 *
 * ABI difference from upstream: the TileLang wrapper declares out_idx = [4, 5],
 * so it allocates task_ids and num_tasks itself. This C ABI has no allocation
 * channel, so the caller supplies descriptors for both and the reference
 * validates their capacity. block_scores and valid_blocks are caller-allocated
 * on both sides.
 *
 * Grid upstream: a 128-thread prep kernel over the task table plus
 * num_sms * ctas_per_sm CTAs of 1024 threads reducing 2 requests x
 * (2 * 8192 / block_size) blocks each; the tile order does not change the
 * result, so the host reference computes the same values in one pass. The
 * reduce kernel reads whole tokens_per_request (=16384) token tiles, so a CUDA
 * backing needs max_model_len to be a whole number of task tiles; the bound
 * variants in the CUDA ops build use 32768, which is.
 */
int32_t d41f_candidate_block_max(const d41f_tensor *logits, const d41f_tensor *valid_lens,
                                 d41f_tensor *block_scores, d41f_tensor *valid_blocks,
                                 d41f_tensor *task_ids, d41f_tensor *num_tasks,
                                 int32_t max_model_len, int32_t block_size, void *stream);

/* 4.7.2 candidate_blocks.py::get_candidate_compact_lens_tl(topk_blocks, block_size)
 *
 *   compact_lens[row] = sum over candidate slots of
 *     clamp(valid_lens[row] - candidate_blocks[row, slot] * block_size,
 *           0, block_size), skipping slots whose block id is negative.
 * All sums are int32 and wrap like the device reducer. candidate_blocks must be
 * [num_rows, topk_blocks] i32 strided rows; valid_lens and compact_lens are
 * [num_rows] i32 contiguous. `topk_blocks` (the factory argument) must equal
 * candidate_blocks->shape[1], `block_size` must be positive.
 *
 * Grid upstream: num_rows CTAs of 32 threads, 128 candidate slots per chunk.
 */
int32_t d41f_candidate_compact_lens(const d41f_tensor *candidate_blocks,
                                    const d41f_tensor *valid_lens, d41f_tensor *compact_lens,
                                    int32_t topk_blocks, int32_t block_size, void *stream);

/* 4.7.3 candidate_blocks.py::restore_candidate_indices_inplace_tl(topk_tokens,
 *     topk_blocks, block_size, has_offset)
 *
 * In-place restore of compact token indices to sequence-local (or gathered)
 * indices. For every element `compact_idx` of compact_indices[row, :]:
 *   restored = -1                                   when compact_idx < 0 or
 *                                                     compact_idx >= topk_blocks *
 *                                                     block_size, or when
 *                                                     candidate_blocks[row,
 *                                                     compact_idx / block_size] < 0;
 *   otherwise restored = block_id * block_size + compact_idx % block_size,
 *     plus output_idx_offset[row] when has_offset is non-zero.
 * The -1 sentinel never receives the offset. compact_indices must be
 * [num_rows, topk_tokens] i32 strided rows (read-modify-written),
 * candidate_blocks [num_rows, topk_blocks] i32 strided rows, and, when
 * has_offset is non-zero, output_idx_offset [num_rows] i32 contiguous. A
 * descriptor supplied with has_offset == 0 is accepted and ignored, because the
 * upstream wrapper always allocates one.
 *
 * Grid upstream: (ceildiv(topk_tokens, 512), num_rows) CTAs of 128 threads.
 */
int32_t d41f_candidate_restore_indices(d41f_tensor *compact_indices,
                                       const d41f_tensor *candidate_blocks,
                                       const d41f_tensor *output_idx_offset, int32_t topk_tokens,
                                       int32_t topk_blocks, int32_t block_size,
                                       int32_t has_offset, void *stream);

/* Host-oracle aliases: the same contract computed on the host. Always
 * linked, so a caller (and the parity harness) can compare the CUDA entry
 * against it. The d41f_<op> entry itself never falls back to these. */
int32_t d41f_store_mtp_info_ref(const d41f_tensor *write_slots, const d41f_tensor *token_ids,
                            const d41f_tensor *logprobs, const d41f_tensor *logprobs_index,
                            const d41f_tensor *confidence, d41f_tensor *token_ids_pool,
                            d41f_tensor *logprobs_pool, d41f_tensor *logprobs_index_pool,
                            d41f_tensor *confidence_pool, int32_t nextn, int32_t vocab_size,
                            int32_t has_index, int32_t has_confidence, void *stream);
int32_t d41f_candidate_block_max_ref(const d41f_tensor *logits, const d41f_tensor *valid_lens,
                                 d41f_tensor *block_scores, d41f_tensor *valid_blocks,
                                 d41f_tensor *task_ids, d41f_tensor *num_tasks,
                                 int32_t max_model_len, int32_t block_size, void *stream);
int32_t d41f_candidate_compact_lens_ref(const d41f_tensor *candidate_blocks,
                                    const d41f_tensor *valid_lens, d41f_tensor *compact_lens,
                                    int32_t topk_blocks, int32_t block_size, void *stream);
int32_t d41f_candidate_restore_indices_ref(d41f_tensor *compact_indices,
                                       const d41f_tensor *candidate_blocks,
                                       const d41f_tensor *output_idx_offset, int32_t topk_tokens,
                                       int32_t topk_blocks, int32_t block_size,
                                       int32_t has_offset, void *stream);

#ifdef __cplusplus
}
#endif
