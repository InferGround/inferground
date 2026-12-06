#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct r5_ep_session;

struct r5_ep_matrix {
    void *data;
    uint64_t bytes;
    int64_t rows;
    int64_t columns;
    int64_t row_stride;
    int64_t column_stride;
};

struct r5_ep_dispatch_result {
    struct r5_ep_matrix activations;
    struct r5_ep_matrix scales;
    struct r5_ep_matrix weights;
    struct r5_ep_matrix expert_prefix;
};

struct r5_ep_prefill_result {
    struct r5_ep_dispatch_result tensors;
    struct r5_ep_matrix local_expert_ids;
    int64_t contiguous_rows;
};

/* The rank process retains the NCCL communicator until after close. */
int r5_ep_open(int rank, const char *deep_ep_root, const char *cuda_root,
               const char *nccl_root, void *communicator, struct r5_ep_session **out);

/* Input matrices are borrowed until retire. The session owns returned matrix views. */
int r5_ep_dispatch(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence,
                   const struct r5_ep_matrix *activations, const struct r5_ep_matrix *scales,
                   const struct r5_ep_matrix *expert_ids, const struct r5_ep_matrix *weights,
                   struct r5_ep_dispatch_result *out);
/* Exact prefill requires a real or zero-weight dummy source row on every rank. */
int r5_ep_dispatch_prefill(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence,
                           const struct r5_ep_matrix *activations, const struct r5_ep_matrix *scales,
                           const struct r5_ep_matrix *expert_ids, const struct r5_ep_matrix *weights,
                           struct r5_ep_prefill_result *out);
int r5_ep_combine(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence,
                  const struct r5_ep_matrix *weighted_rows, struct r5_ep_matrix *out);
int r5_ep_retire(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence);
/* Combine overlap: the prefill combine on the communication stream with `sms` SMs; wait before
 * reading `out`. */
int r10_ep_combine_async(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence,
                         const struct r5_ep_matrix *weighted_rows, struct r5_ep_matrix *out, int sms);
int r10_ep_combine_wait(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence);
/* A fixed frame must retain all storage until its captured graphs retire. */
int r5_ep_bind_frame(struct r5_ep_session *session, void *cuda_stream, void *fp8,
                     void *scales, void *ids, void *weights, void *weighted);
/* Call after enqueuing the last consumer of the combined output. */
int r5_ep_retire_ordered(struct r5_ep_session *session, void *cuda_stream, uint64_t sequence);
int r5_ep_close(struct r5_ep_session *session);
const char *r5_ep_last_error(void);

#ifdef __cplusplus
}
#endif
