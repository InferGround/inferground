// SPDX-License-Identifier: Apache-2.0
// Host wrappers of SGLang's SwiGLU-clamp + FP8 quantization modules for Hy4f's routed experts
// (clamp.h). Host code only: the device code is SGLang's module, built by SGLang's own loader.
#include "clamp.h"

#include <limits.h>
#include <stddef.h>

static int on_device(const DLTensor *t, int device, int ndim, uint8_t code, uint8_t bits) {
    return t && t->data && t->shape && !t->byte_offset && t->device.device_type == kDLCUDA &&
           t->device.device_id == device && t->ndim == ndim && t->dtype.code == code &&
           t->dtype.bits == bits && t->dtype.lanes == 1;
}

/* Row-major contiguous (strides NULL counts as contiguous). */
static int contiguous(const DLTensor *t) {
    if (!t->strides) return 1;
    int64_t stride = 1;
    for (int dim = t->ndim - 1; dim >= 0; --dim) {
        if (t->shape[dim] != 1 && t->strides[dim] != stride) return 0;
        stride *= t->shape[dim];
    }
    return 1;
}

static TVMFFIAny tensor(DLTensor *t) { return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = t}; }
static TVMFFIAny integer(int64_t v) { return (TVMFFIAny){.type_index = kTVMFFIInt, .v_int64 = v}; }
static TVMFFIAny boolean(int v) { return (TVMFFIAny){.type_index = kTVMFFIBool, .v_int64 = v}; }
static TVMFFIAny floating(double v) { return (TVMFFIAny){.type_index = kTVMFFIFloat, .v_float64 = v}; }

static int call(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream, int device,
                const TVMFFIAny *args, int32_t count) {
    TVMFFIAny result = {.type_index = kTVMFFINone};
    void *previous = NULL;
    if (set_stream(kDLCUDA, device, stream, &previous)) return -1002;
    const int status = run(NULL, args, count, &result);
    if (set_stream(kDLCUDA, device, previous, NULL)) return -1003;
    return status;
}

int hy4f_moe_clamp_masked(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream,
                         DLTensor *input, DLTensor *values, DLTensor *scales, DLTensor *masked_m) {
    if (!run || !set_stream || !stream || !input || input->device.device_id < 0) return -1001;
    const int device = input->device.device_id;
    if (!on_device(input, device, 3, kDLBfloat, 16) || !on_device(values, device, 3, kDLFloat8_e4m3fn, 8) ||
        !on_device(scales, device, 3, kDLInt, 32) || !on_device(masked_m, device, 1, kDLInt, 32) ||
        !contiguous(input) || !contiguous(values) || !contiguous(masked_m) || !scales->strides) {
        return -1001;
    }
    const int64_t experts = input->shape[0], tokens = input->shape[1], width = values->shape[2];
    if (experts <= 0 || tokens <= 0 || width <= 0 || width % 512 || input->shape[2] != 2 * width ||
        values->shape[0] != experts || values->shape[1] != tokens || masked_m->shape[0] != experts ||
        scales->shape[0] != experts || scales->shape[1] != tokens || scales->shape[2] != width / 512 ||
        scales->strides[0] != tokens * (width / 512) || scales->strides[1] != 1 ||
        scales->strides[2] != tokens) {
        return -1001;
    }
    /* The same bytes as SGLang allocates them: (E, N / 512, T) int32, contiguous. */
    int64_t shape[3] = {experts, width / 512, tokens};
    int64_t strides[3] = {(width / 512) * tokens, tokens, 1};
    DLTensor packed = *scales;
    packed.shape = shape;
    packed.strides = strides;
    const TVMFFIAny args[] = {
        tensor(input), tensor(values), tensor(&packed), tensor(masked_m),
        integer(HY4F_MOE_TOPK), boolean(1), floating(HY4F_MOE_SWIGLU_LIMIT),
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 7, "SiluAndMulMaskedPostQuantKernel::run takes 7 arguments");
    return call(run, set_stream, stream, device, args, 7);
}

int hy4f_moe_clamp_contig(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream, int device,
                         const void *input, void *output, void *scales, int64_t rows, int64_t width) {
    if (!run || !set_stream || !stream || device < 0 || !input || !output || !scales || rows <= 0 ||
        rows > INT_MAX || width <= 0 || width % 512 || (uintptr_t)input % 16 || (uintptr_t)output % 16) {
        return -1001;
    }
    const int64_t pitch = (rows + 3) & ~INT64_C(3);
    const DLDevice target = {kDLCUDA, device};
    int64_t in_shape[2] = {rows, 2 * width}, in_strides[2] = {2 * width, 1};
    int64_t out_shape[2] = {rows, width}, out_strides[2] = {width, 1};
    /* The `.transpose(-1, -2)[:rows, :]` view of (width / 512, pitch) int32, as SGLang passes it. */
    int64_t sf_shape[2] = {rows, width / 512}, sf_strides[2] = {1, pitch};
    DLTensor in = {(void *)input, target, 2, {kDLBfloat, 16, 1}, in_shape, in_strides, 0};
    DLTensor out = {output, target, 2, {kDLFloat8_e4m3fn, 8, 1}, out_shape, out_strides, 0};
    DLTensor sf = {scales, target, 2, {kDLInt, 32, 1}, sf_shape, sf_strides, 0};
    const TVMFFIAny args[] = {
        tensor(&in), tensor(&out), tensor(&sf), boolean(1), floating(HY4F_MOE_SWIGLU_LIMIT),
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 5, "SiluAndMulContigPostQuantKernel::run takes 5 arguments");
    return call(run, set_stream, stream, device, args, 5);
}
