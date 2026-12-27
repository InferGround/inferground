// SPDX-License-Identifier: Apache-2.0
// Exact fixed-Q SDK argument plumbing with an explicit raw FP8 input profile.
// Hy4f: every call carries the layer's attention sinks (float32, one per head), passed to
// FlashInfer as attention_sinks, which the trtllm-gen kernel reads as ptrAttentionSinks
// (hy4f-engine's attention_sinks.rs reads them). A call without sinks is refused: the service has no other path.
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "tvm_ffi_c_api.h"

typedef int (*r5_set_stream)(int32_t, int32_t, void *, void **);

struct r5_mla_decode {
    DLTensor *out;
    DLTensor *query;
    DLTensor *kv;
    DLTensor *workspace;
    DLTensor *counter;
    DLTensor *tables;
    DLTensor *seq_lens;
    int64_t max_kv_len;
    int64_t sm_count;
    double scale;
    int32_t enable_pdl;
    /* Last, so the fields before it keep the layout of the BF16 adapter (r5_flashinfer/sparse_mla.c). */
    DLTensor *sinks;
};

static int is_tensor(const DLTensor *t, DLDevice device, int rank, int code, int bits) {
    if (!t || !t->data || !t->shape || t->byte_offset || t->device.device_type != kDLCUDA ||
        t->device.device_id != device.device_id || t->ndim != rank ||
        t->dtype.code != code || t->dtype.bits != bits || t->dtype.lanes != 1) {
        return 0;
    }
    int64_t stride = 1;
    for (int dim = rank - 1; dim >= 0; --dim) {
        if (t->shape[dim] <= 0 || t->shape[dim] > INT_MAX ||
            (t->strides && t->shape[dim] != 1 && t->strides[dim] != stride) ||
            stride > INT64_MAX / t->shape[dim]) {
            return 0;
        }
        stride *= t->shape[dim];
    }
    return 1;
}

static TVMFFIAny tensor(DLTensor *t) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = t};
}

static TVMFFIAny integer(int64_t i) {
    return (TVMFFIAny){.type_index = kTVMFFIInt, .v_int64 = i};
}

static TVMFFIAny boolean(int32_t b) {
    return (TVMFFIAny){.type_index = kTVMFFIBool, .v_int64 = b};
}

static TVMFFIAny floating(double x) {
    return (TVMFFIAny){.type_index = kTVMFFIFloat, .v_float64 = x};
}

/* Match FlashInfer's fixed-Q=1 raw FP8 sparse MLA with BF16 output runner, with the attention
 * sinks in its attention_sinks argument (FlashInfer 0.7.4 trtllm_paged_attention_decode, argument
 * 23 of 36). Caller owns all tensors. */
int hy4f_capacity_sparse_mla_fp8(TVMFFISafeCallType decode, r5_set_stream set_stream,
                            void *stream, const struct r5_mla_decode *p) {
    if (!decode || !set_stream || !stream || !p || !p->query) return -1001;
    DLDevice dev = p->query->device;
    if (dev.device_id < 0 || p->max_kv_len <= 0 || p->max_kv_len > INT_MAX ||
        p->sm_count <= 0 || p->sm_count > INT_MAX || !isfinite(p->scale) || p->scale <= 0 ||
        (p->enable_pdl != 0 && p->enable_pdl != 1) ||
        !is_tensor(p->out, dev, 4, kDLBfloat, 16) ||
        !is_tensor(p->query, dev, 3, kDLFloat8_e4m3fn, 8) ||
        !is_tensor(p->kv, dev, 4, kDLFloat8_e4m3fn, 8) ||
        !is_tensor(p->workspace, dev, 1, kDLUInt, 8) ||
        !is_tensor(p->counter, dev, 1, kDLUInt, 8) ||
        !is_tensor(p->tables, dev, 3, kDLInt, 32) ||
        !is_tensor(p->seq_lens, dev, 1, kDLInt, 32) ||
        !is_tensor(p->sinks, dev, 1, kDLFloat, 32)) {
        return -1001;
    }
    const int64_t batch = p->query->shape[0];
    const int64_t heads = p->query->shape[1];
    const int64_t topk = p->tables->shape[2];
    if (p->out->shape[0] != batch || p->out->shape[1] != 1 ||
        p->out->shape[2] != heads || p->out->shape[3] != 512 ||
        p->query->shape[2] != 576 ||
        p->kv->shape[1] != 1 || (p->kv->shape[2] != 32 && p->kv->shape[2] != 64) || p->kv->shape[3] != 576 ||
        p->tables->shape[0] != batch || p->tables->shape[1] != 1 || topk % 4 ||
        p->seq_lens->shape[0] != batch || p->sinks->shape[0] != heads) {
        return -1001;
    }
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    TVMFFIAny result = none;
    const TVMFFIAny args[] = {
        tensor(p->out), none, tensor(p->query), tensor(p->kv), tensor(p->kv),
        tensor(p->workspace), tensor(p->counter), tensor(p->tables), tensor(p->seq_lens),
        integer(1), integer(p->max_kv_len), floating(p->scale), floating(1.0),
        floating(-1.0), integer(-1), integer(0), integer(batch), integer(-1),
        integer(topk), integer(p->sm_count), boolean(p->enable_pdl),
        integer(p->workspace->shape[0]),
        tensor(p->sinks), none, none, none, none, boolean(1), none, floating(1.0),
        integer(0), integer(0), boolean(0), none, integer(0), none,
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 36, "Incorrect sparse MLA ABI arity");
    void *previous = NULL;
    if (set_stream(kDLCUDA, dev.device_id, stream, &previous)) return -1002;
    int status = decode(NULL, args, 36, &result);
    if (set_stream(kDLCUDA, dev.device_id, previous, NULL)) return -1003;
    return status;
}
