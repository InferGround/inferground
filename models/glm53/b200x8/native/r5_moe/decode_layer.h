#pragma once

#include <cuda.h>
#include <stdint.h>

#include "transport.h"
#include "tvm_ffi_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*r5_moe_set_stream)(int32_t, int32_t, void *, void **);

struct r5_moe_layer_ops {
    int (*dispatch)(struct r5_ep_session *, void *, uint64_t, const struct r5_ep_matrix *,
                    const struct r5_ep_matrix *, const struct r5_ep_matrix *,
                    const struct r5_ep_matrix *, struct r5_ep_dispatch_result *);
    int (*combine)(struct r5_ep_session *, void *, uint64_t, const struct r5_ep_matrix *,
                   struct r5_ep_matrix *);
    int (*quantize)(TVMFFISafeCallType, r5_moe_set_stream, void *, DLTensor *, DLTensor *,
                    DLTensor *, DLTensor *, int64_t);
    CUresult (*expand)(CUfunction, CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr,
                       CUdeviceptr, CUdeviceptr, CUdeviceptr, int);
    CUresult (*compact)(CUfunction, CUstream, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr);
    int (*gemm)(TVMFFISafeCallType, void *const *, int, int64_t, int64_t, int64_t, int64_t, void *);
    TVMFFISafeCallType input_quant;
    TVMFFISafeCallType activation_quant;
    TVMFFISafeCallType masked_gemm;
    r5_moe_set_stream set_stream;
    CUfunction expand_kernel;
    CUfunction compact_kernel;
};

struct r5_moe_layer_workspace {
    void *input_fp8;
    void *input_scales;
    void *slab_fp8;
    void *slab_scales;
    void *expert_counts;
    void *overflow;
    void *gate_up;
    void *activation;
    void *activation_scales;
    void *down;
    void *weighted_rows;
};

struct r5_moe_layer_weights {
    void *gate_up;
    void *gate_up_scales;
    void *down;
    void *down_scales;
};

enum r5_moe_layer_stage {
    R5_MOE_INPUT = 1,
    R5_MOE_INPUT_QUANT,
    R5_MOE_DISPATCH,
    R5_MOE_EXPAND,
    R5_MOE_GATE_UP,
    R5_MOE_ACTIVATION,
    R5_MOE_DOWN,
    R5_MOE_COMPACT,
    R5_MOE_COMBINE,
};

struct r5_moe_layer_error {
    enum r5_moe_layer_stage stage;
    int status;
};

/* The low-latency (NVSHMEM) transport of transport_ll.h. */
struct r10_ep_ll;

struct r10_moe_ll_ops {
    int (*dispatch)(struct r10_ep_ll *, void *, int64_t, const void *, const void *, void *,
                    void *, void *);
    int (*combine)(struct r10_ep_ll *, void *, int64_t, const void *, const void *, const void *,
                   struct r5_ep_matrix *);
};

/* The layer's rows travel through the low-latency transport, which quantizes them, writes
 * the masked slab directly and applies the router weights in its combine; the expand,
 * compact and input-quantization stages of the eager layer do not run. out stays valid
 * until the next low-latency combine. */
int r10_moe_decode_ll(const struct r5_moe_layer_ops *ops, const struct r10_moe_ll_ops *ll_ops,
                      struct r10_ep_ll *session, int rank, void *stream, int64_t rows,
                      void *hidden_bf16, const struct r5_ep_matrix *ids,
                      const struct r5_ep_matrix *routing, const struct r5_moe_layer_weights *weights,
                      const struct r5_moe_layer_workspace *scratch, struct r5_ep_matrix *out,
                      struct r5_moe_layer_error *error);
/* The masked slab rows per expert the low-latency entry was built for. */
int r10_moe_decode_ll_slab_rows(void);

/* As r5_moe_decode_eager, with the input rows already quantized into
 * scratch->input_fp8 and scratch->input_scales by the caller. */
int r10_moe_decode_quantized(const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
                             int rank, void *stream, uint64_t sequence, int64_t rows,
                             void *hidden_bf16, const struct r5_ep_matrix *ids,
                             const struct r5_ep_matrix *routing,
                             const struct r5_moe_layer_weights *weights,
                             const struct r5_moe_layer_workspace *scratch, struct r5_ep_matrix *out,
                             struct r5_moe_layer_error *error);

/* On success, out borrows the transport ticket until its caller retires it. */
int r5_moe_decode_eager(const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
                       int rank, void *stream, uint64_t sequence, int64_t rows,
                       void *hidden_bf16, const struct r5_ep_matrix *ids,
                       const struct r5_ep_matrix *routing, const struct r5_moe_layer_weights *weights,
                       const struct r5_moe_layer_workspace *scratch, struct r5_ep_matrix *out,
                       struct r5_moe_layer_error *error);

#ifdef __cplusplus
}
#endif
