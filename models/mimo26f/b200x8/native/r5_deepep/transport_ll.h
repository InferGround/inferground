#pragma once

#include <stdint.h>

#include "transport.h"

#ifdef __cplusplus
extern "C" {
#endif

/* DeepEP low-latency (NVSHMEM) expert transport for verify steps.
 *
 * One session per rank process, opened collectively by all eight ranks after the
 * normal-capacity session. Rows per rank are at most R10_EP_LL_MAX_TOKENS; every
 * received slab is [32 local experts, 8 * R10_EP_LL_MAX_TOKENS rows, 6144] FP8 with
 * UE8M0 scales [32, 12 words, 8 * R10_EP_LL_MAX_TOKENS] (MN-major), the layout the
 * masked grouped GEMM reads. A round is one dispatch followed by one combine on the
 * same stream; the combined rows stay valid until the next combine. */
#define R10_EP_LL_MAX_TOKENS 128

struct r10_ep_ll;

/* The NVSHMEM unique id travels over the rank's NCCL communicator. */
int r10_ep_ll_open(int rank, void *nccl_communicator, struct r10_ep_ll **out);
/* x: [rows, 6144] BF16; ids: [rows, 8] int64 expert ids (-1 skips a slot). Writes the
 * FP8 slab, its scales and the per-expert received row counts (int32 [32]). */
int r10_ep_ll_dispatch(struct r10_ep_ll *session, void *cuda_stream, int64_t rows,
                       const void *x, const void *ids, void *recv_fp8, void *recv_scales,
                       void *recv_counts);
/* expert_rows: [32, 8 * R10_EP_LL_MAX_TOKENS, 6144] BF16 expert outputs; weights:
 * [rows, 8] FP32. out is a session-owned [rows, 6144] BF16 matrix. */
int r10_ep_ll_combine(struct r10_ep_ll *session, void *cuda_stream, int64_t rows,
                      const void *expert_rows, const void *ids, const void *weights,
                      struct r5_ep_matrix *out);
int64_t r10_ep_ll_heap_bytes(void);
const char *r10_ep_ll_last_error(void);

#ifdef __cplusplus
}
#endif
