/* d41f_abi_candidate_chain.h - one decode row's whole candidate chain, device-side
 * (a prerequisite for capturing the 512-token decode step in a graph).
 *
 * The chain the port runs on the host today (decode40.rs:1760-1850): block max
 * over the indexer's score row, the block top-k, the compact layout of the
 * selected blocks, the token top-k inside it, and the restore of the compact
 * indices to global token positions. On the host it starts with a full score-row
 * read-back, which is what a captured decode step cannot hold.
 *
 * Semantics: exactly the host chain's, stage for stage (`candidate_block_max_rows`
 * -> `candidate_block_select` -> `candidate_token_select`), including
 *   * block score = max over the block's valid columns, capped at the largest
 *     finite bf16, the last valid block overwritten with +inf, blocks past
 *     valid_lens -inf (`candidate_blocks.py:51-74`);
 *   * block top-k = min(valid_blocks, topk_blocks) blocks, ascending by index,
 *     -1 pads, ties resolved to the lower index (one reference-allowed choice);
 *   * the compact row is `topk_blocks * block_size` f32, -inf outside the
 *     visible columns, and the token top-k reads `compact_lens` of them;
 *   * the restored row is `[1, top_k]` i32, -1 pads, `selected[0]` entries valid.
 *
 * Descriptors are device tensors: `scores` bf16 [rows, valid] dense (one row per
 * query), `blocks` i32 [rows, topk_blocks], `valid_blocks` i32 [rows], `indices`
 * i32 [rows, top_k], `selected` i32 [rows], `extra_len` i32 [rows]. The decode
 * chain calls it with rows = 1; the prompt forward's chain runs every prompt row
 * in one call. `block_size` is 8 or 16.
 *
 * `workspace` is device scratch for a compact row wider than the kernel's shared
 * cap (bound = `topk_blocks * block_size` above 1024 columns, i.e. the prefill's
 * 2048-slot rows): `rows * (width * 4 + width)` bytes. A null workspace is fine
 * while the width fits in shared memory (the decode's 512-token shape).
 *
 * Two bodies, one per build: the host composition of the reference entries
 * (`csrc/candidate_chain_ops.cpp`) and the one-block-per-row kernel
 * (`csrc/cuda/candidate_chain_cuda.cu`).
 */
#ifndef D41F_ABI_CANDIDATE_CHAIN_H
#define D41F_ABI_CANDIDATE_CHAIN_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* `mode` 0 computes the block set from `scores` (a candidate source); mode 1
 * uses the given `blocks`/`valid_blocks` (a consumer reading its source's
 * published set) and leaves them untouched. Both modes write the token
 * selection and `extra_len[0] = selected[0]`, the count the sparse attention
 * takes as its extra length -- the chain's device copy of the reference's
 * `topk_lens`, so the host does not have to read it. */
/* `valid_lens` i32 [rows] is each query's causal end (the prompt forward's rows
 * see 1..n columns; the decode's single row sees all of them). */
int32_t d41f_candidate_chain_decode(const d41f_tensor *scores, const d41f_tensor *valid_lens,
                                    d41f_tensor *blocks, d41f_tensor *valid_blocks,
                                    d41f_tensor *indices, d41f_tensor *selected,
                                    d41f_tensor *extra_len, int32_t mode, int32_t block_size,
                                    int32_t topk_blocks, int32_t top_k, void *workspace,
                                    int64_t workspace_bytes, void *stream);

/* The shared gate both bodies run first. */
int32_t d41f_int_candidate_chain_validate(const d41f_tensor *scores,
                                          const d41f_tensor *valid_lens,
                                          const d41f_tensor *blocks, const d41f_tensor *valid_blocks,
                                          const d41f_tensor *indices, const d41f_tensor *selected,
                                          int32_t block_size, int32_t topk_blocks, int32_t top_k,
                                          int64_t *s_kv);

/* 1 when the compiled device body is linked, 0 for the host body build. */
int32_t d41f_candidate_chain_dispatch_kind(void);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_CANDIDATE_CHAIN_H */
