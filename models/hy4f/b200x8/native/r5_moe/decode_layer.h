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
