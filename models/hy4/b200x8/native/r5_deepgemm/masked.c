/* Exercise the installed DeepGEMM masked-call ABI with CPU fixtures. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "tvm_ffi_c_api.h"

enum { EXPERTS = 32, ALIGN = 128, MAX_ROWS = 1024 };

static DLTensor tensor(void *address, int device, DLDataType dtype, int ndim,
                       int64_t *shape, int64_t *strides) {
    return (DLTensor){
        .data = address, .device = {.device_type = kDLCUDA, .device_id = device},
        .ndim = ndim, .dtype = dtype, .shape = shape, .strides = strides, .byte_offset = 0
    };
}

/* The caller owns the CUDA stream, valid per-expert mask, and all six buffers. */
static int call_masked(TVMFFISafeCallType call, void *const pointers[6], int device,
                       int64_t m, int64_t n, int64_t k, int64_t expected_m) {
    if (call == NULL || device < 0 || device >= 8 || m <= 0 || m > MAX_ROWS ||
        m % ALIGN != 0 || expected_m <= 0 || expected_m > m ||
        !((n == 4096 && k == 6144) || (n == 6144 && k == 2048))) return 2;
    for (int index = 0; index < 6; ++index) if (pointers[index] == NULL) return 2;

    int64_t words = k / 512;
    int64_t a_shape[] = {EXPERTS, m, k}, a_stride[] = {m*k, k, 1};
    int64_t b_shape[] = {EXPERTS, n, k}, b_stride[] = {n*k, k, 1};
    int64_t d_shape[] = {EXPERTS, m, n}, d_stride[] = {m*n, n, 1};
    int64_t a_scale_shape[] = {EXPERTS, m, words}, a_scale_stride[] = {m*words, 1, m};
    int64_t b_scale_shape[] = {EXPERTS, n, words}, b_scale_stride[] = {n*words, 1, n};
    int64_t mask_shape[] = {EXPERTS}, mask_stride[] = {1};
    DLDataType fp8 = {kDLFloat8_e4m3fn, 8, 1}, sf = {kDLInt, 32, 1}, bf16 = {kDLBfloat, 16, 1};

    DLTensor views[] = {
        tensor(pointers[0], device, fp8, 3, a_shape, a_stride),
        tensor(pointers[1], device, sf, 3, a_scale_shape, a_scale_stride),
        tensor(pointers[2], device, fp8, 3, b_shape, b_stride),
        tensor(pointers[3], device, sf, 3, b_scale_shape, b_scale_stride),
        tensor(pointers[4], device, bf16, 3, d_shape, d_stride),
        tensor(pointers[5], device, sf, 1, mask_shape, mask_stride)
    };
    TVMFFIAny args[12] = {0};
    for (int index = 0; index < 6; ++index) {
        args[index].type_index = kTVMFFIDLTensorPtr;
        args[index].v_ptr = &views[index];
    }
    args[6].type_index = kTVMFFIInt;
    args[6].v_int64 = expected_m;
    args[10].type_index = kTVMFFIRawStr;
    args[10].v_c_str = "nk";
    args[11].type_index = kTVMFFIBool;
    args[11].v_int64 = 0;
    TVMFFIAny result = {0};
    return call(NULL, args, 12, &result);
}

#ifdef R5_MASKED_LIBRARY
int r5_deepgemm_masked(TVMFFISafeCallType call, void *const pointers[6], int device,
                       int64_t m, int64_t n, int64_t k, int64_t expected_m) {
    return call_masked(call, pointers, device, m, n, k, expected_m);
}
#else
static int fixture(void *handle, const TVMFFIAny *args, int32_t nargs, TVMFFIAny *out) {
    if (handle != NULL || nargs != 12 || out->type_index != kTVMFFINone) return 1;
    const DLTensor *views[6];
    for (int index = 0; index < 6; ++index) {
        if (args[index].type_index != kTVMFFIDLTensorPtr) return 2;
        views[index] = args[index].v_ptr;
        if (views[index]->device.device_type != kDLCUDA ||
            views[index]->device.device_id != 7 || views[index]->shape[0] != EXPERTS) return 3;
    }
    if (args[6].type_index != kTVMFFIInt || args[6].v_int64 != 1) return 4;
    for (int index = 7; index <= 9; ++index)
        if (args[index].type_index != kTVMFFINone) return 5;
    if (args[10].type_index != kTVMFFIRawStr || strcmp(args[10].v_c_str, "nk") != 0 ||
        args[11].type_index != kTVMFFIBool || args[11].v_int64 != 0) return 6;
    if (views[0]->dtype.code != kDLFloat8_e4m3fn || views[2]->dtype.code != kDLFloat8_e4m3fn ||
        views[4]->dtype.code != kDLBfloat || views[5]->dtype.code != kDLInt) return 7;
    if (views[1]->shape[2] != views[0]->shape[2] / 512 ||
        views[1]->strides[1] != 1 || views[1]->strides[2] != views[0]->shape[1] ||
        views[3]->strides[1] != 1 || views[3]->strides[2] != views[2]->shape[1]) return 8;
    if (views[5]->ndim != 1 || views[5]->strides[0] != 1 ||
        views[4]->shape[1] != views[0]->shape[1] || views[4]->shape[2] != views[2]->shape[1]) return 9;
    return 0;
}

int main(void) {
    unsigned char storage[6] = {0};
    void *p[6] = {&storage[0], &storage[1], &storage[2], &storage[3], &storage[4], &storage[5]};
    if (call_masked(fixture, p, 7, 1024, 4096, 6144, 1) ||
        call_masked(fixture, p, 7, 1024, 6144, 2048, 1)) return 1;
    if (call_masked(fixture, p, 7, 1, 4096, 6144, 1) != 2 ||
        call_masked(fixture, p, 8, 1024, 4096, 6144, 1) != 2 ||
        call_masked(fixture, p, 7, 1024, 4096, 6144, 1025) != 2 ||
        call_masked(fixture, p, 7, 1024, 4096, 2048, 1) != 2) return 2;
    p[3] = NULL;
    if (call_masked(fixture, p, 7, 1024, 4096, 6144, 1) != 2) return 3;
    puts("R5_DEEPGEMM_NATIVE_MASKED_ARGUMENT_FIXTURES_PASS");
    return 0;
}
#endif
