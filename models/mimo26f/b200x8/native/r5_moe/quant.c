#include <stddef.h>
#include <stdint.h>

#include "tvm_ffi_c_api.h"

typedef int (*r5_quant_set_stream)(int32_t, int32_t, void *, void **);

static int cuda_tensor(const DLTensor *t, int device, int dims, int code, int bits) {
    return t && t->shape && t->data && t->ndim == dims && t->byte_offset == 0 &&
           t->device.device_type == kDLCUDA && t->device.device_id == device &&
           t->dtype.code == code && t->dtype.bits == bits && t->dtype.lanes == 1;
}

static TVMFFIAny tensor(DLTensor *t) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = t};
}

/* The caller selects the pinned flat or fused masked module matching mask presence. */
int r5_moe_quantize(TVMFFISafeCallType entry, r5_quant_set_stream set_stream,
                    void *stream, DLTensor *input, DLTensor *values, DLTensor *scales,
                    DLTensor *mask, int64_t expected_m) {
    if (!entry || !set_stream || !stream || !input || input->device.device_id < 0) return -1001;
    const int dev = input->device.device_id;
    const int ndim = mask ? 3 : 2;
    if (!cuda_tensor(input, dev, ndim, kDLBfloat, 16) ||
        !cuda_tensor(values, dev, ndim, kDLFloat8_e4m3fn, 8) ||
        !cuda_tensor(scales, dev, ndim, kDLInt, 32)) {
        return -1001;
    }
    const int64_t hidden = mask ? 2048 : 6144;
    if (input->shape[ndim - 1] != hidden * (mask ? 2 : 1) ||
        values->shape[ndim - 1] != hidden || scales->shape[ndim - 1] != hidden / 512) {
        return -1001;
    }
    for (int dim = 0; dim < ndim - 1; ++dim) {
        if (input->shape[dim] != values->shape[dim] || input->shape[dim] != scales->shape[dim]) {
            return -1001;
        }
    }
    if (mask && (!cuda_tensor(mask, dev, 1, kDLInt, 32) || mask->shape[0] != 32 ||
                 input->shape[0] != 32 || input->shape[1] != 1024 ||
                 (expected_m != -1 && (expected_m <= 0 || expected_m > 1024)))) {
        return -1001;
    }
    if (!mask && (input->shape[0] <= 0 || input->shape[0] > 128)) return -1001;
    TVMFFIAny args[] = {
        tensor(input), tensor(values), tensor(scales), tensor(mask),
        {.type_index = kTVMFFIInt, .v_int64 = expected_m},
    };
    TVMFFIAny result = {.type_index = kTVMFFINone};
    void *previous = NULL;
    if (set_stream(kDLCUDA, dev, stream, &previous)) return -1002;
    int status = entry(NULL, args, mask ? 5 : 3, &result);
    if (set_stream(kDLCUDA, dev, previous, NULL)) return -1003;
    return status;
}
