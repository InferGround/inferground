#ifndef DEEP_EP_DETERMINISTIC_H
#define DEEP_EP_DETERMINISTIC_H
/* deep_ep_deterministic.h -- N4-b deterministic carrier (default off,
 * IG_DETERMINISTIC=1). This is OUR adapter surface, not upstream code.
 *
 * Contrasting port of upstream DeepEP's deterministic dispatch sort:
 *   Upstream: deepseek-ai/DeepEP commit
 *             099d5f2bad488b9c534ea785062b12f2e91d1d41 (PR #674, 2026-07-03),
 *             deep_ep/buffers/elastic.py, EPHandle.deterministic_sort,
 *             non-expand branch.
 *   Ported algorithm (semantics mirrored exactly):
 *     - sort key = the source token global index (upstream sort_keys =
 *       cached_recv_src_metadata_before_sort[:, 0]; ours = recv_src_idx),
 *       ascending (upstream torch.sort ascending).
 *     - rows beyond the real receive count are "trailing tokens" and are
 *       keyed to the maximum (upstream sets sort_keys[oob] = iinfo.max), so
 *       they sort after every real row; ours sends masked/garbage-key rows
 *       to the tail the same way.
 *     - permuted arrays: recv_x, recv_topk_weights, recv_topk_idx and the
 *       source metadata (upstream permutes recv_x, recv_sf, recv_topk_weights,
 *       recv_topk_idx, recv_src_metadata; we have no recv_sf).
 *   Documented deviations (the pinned v1.2.1 intranode path lacks the
 *   post-v1.2.1 elastic-buffer internals 099d5f2's sort was written for):
 *     1. Host torch.sort -> device counting sort over the bounded key range
 *        [0, num_tokens). Same ascending order; ties are impossible for real
 *        rows (the vendored intranode dispatch sends exactly one row per
 *        (token, source rank), so src_idx is unique within a rank).
 *     2. channel_linked_list reverse-permutation rewrite -> combine-side
 *        un-permutation of x. Upstream's elastic combine locates rows through
 *        the per-channel linked list, so the sort rewrites those indices. The
 *        vendored intranode combine indexes x POSITIONALLY (send_head +
 *        recv_channel_prefix_matrix), so the wrapper restores the original x
 *        order on the same stream right before the untouched upstream combine
 *        kernel; every upstream kernel input stays bit-identical to the
 *        default path.
 *     3. Trailing-token tie order: upstream torch.sort (bitonic, not stable)
 *        leaves the order of the max-keyed trailing rows unspecified/input
 *        dependent; ours keeps their original relative order (strictly more
 *        deterministic; they are masked by the dispatch's -1 topk-id clean,
 *        so their content is outside the bitwise promise).
 *
 * What the wrapper passes through unchanged: the vendored DeepEP v1.2.1
 * kernels (runtime.cu / layout.cu / intranode.cu, pinned hashes) are called
 * with exactly the same arguments in both modes; dispatch inputs (x, topk_idx,
 * topk_weights, layout) and the combine metadata (send_head, rank/channel
 * prefix matrices, recv_src_idx, recv_topk_weights) reach them bit-identical
 * to the default path. The deterministic carrier only reorders the receive
 * rows the ENGINE consumes between dispatch and combine, and restores the
 * order at the combine boundary. The AgRs / counted-completion decode carriers
 * are already canonical by construction (fixed all-gather order, ascending
 * source rank reduce) and are unaffected.
 *
 * Capture safety: every launch below is stream-ordered and free of host
 * calls, allocation and synchronisation, so it is legal inside a CUDA-graph
 * capture region. The scratch is preallocated by deep_ep_handle_prewarm
 * (A2.10), exactly like the other handle scratch.
 */
#include <cstdint>

#include <cuda_runtime.h>

namespace deep_ep_a1 {
namespace det {

/* Phase 1: key histogram. hist is [num_tokens + 1] int32, zeroed by the
 * caller; hist[s] counts rows with src_idx == s, and hist[num_tokens] counts
 * out-of-range (trailing/masked) keys. */
bool hist_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens, int32_t* hist,
                 cudaStream_t stream);

/* Exclusive prefix sum over arr[0, n) in place (single block, grid-strided:
 * any n). Used for the key histogram (n = num_tokens, the trailing slot
 * untouched) and for the trailing-row prefix (n = num_recv). Every launcher
 * in this file no-ops on the zero case (n <= 0 / num_recv <= 0) instead of
 * issuing a <<<0, ...>>> launch. */
bool scan_launch(int32_t* arr, int32_t n, cudaStream_t stream);

/* Phase 2a: perm[r] = 1 when row r has an out-of-range key, else 0. */
bool mask_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens, int32_t* perm,
                 cudaStream_t stream);

/* Phase 2b: final inverse permutation. perm[r] = hist[src_idx[r]] for valid
 * rows (their ascending rank), num_valid + trailing_prefix for trailing rows.
 * num_valid = num_recv - hist[num_tokens] is read from the device histogram,
 * so no host round-trip is needed. */
bool finalize_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens,
                     const int32_t* hist, int32_t* perm, cudaStream_t stream);

/* Phase 3: scatter rows to canonical order into the scratch arrays
 * (dst[pos] = src[r] with pos = perm[r]). The source arrays are the caller's
 * dispatch outputs; they are still in their original order here. */
bool gather_launch(const uint16_t* src_x, const int64_t* src_topk, const float* src_weights,
                   const int32_t* src_idx, int32_t num_recv, int32_t hidden, int32_t num_topk,
                   const int32_t* perm, uint16_t* dst_x, int64_t* dst_topk, float* dst_weights,
                   int32_t* dst_idx, cudaStream_t stream);

/* Combine side: restore the original row order (orig[r] = sorted[perm[r]]) so
 * the untouched upstream combine kernel reads x positionally exactly as it
 * does on the default path. */
bool unsort_launch(const uint16_t* sorted_x, int32_t num_recv, int32_t hidden, const int32_t* perm,
                   uint16_t* orig_x, cudaStream_t stream);

} // namespace det
} // namespace deep_ep_a1

#endif /* DEEP_EP_DETERMINISTIC_H */
