#ifndef IG_MIMO26F_CAPACITY_INPUT_TOKENS
#define IG_MIMO26F_CAPACITY_INPUT_TOKENS 128
#endif
#include <stddef.h>
#include <stdint.h>
#include "tvm_ffi_c_api.h"

/* IG_MIMO26F_CAPACITY_GROUPED_ROWS bounds the grouped rows apart from the input rows
 * (see r5_moe/prefill_repack.c); without it the bound is the worst case of the input rows. */
enum { experts = 32, alignment = 128,
#ifdef IG_MIMO26F_CAPACITY_GROUPED_ROWS
       max_rows = IG_MIMO26F_CAPACITY_GROUPED_ROWS
#else
       max_rows = ((8 * IG_MIMO26F_CAPACITY_INPUT_TOKENS * 8 + 32 * 127 + 127) / 128) * 128
#endif
};

static DLTensor tensor_view(void *data, int device, int ndim, DLDataType dtype,
                            int64_t *shape, int64_t *strides) {
    return (DLTensor){.data = data, .device = {kDLCUDA, device}, .ndim = ndim,
                      .dtype = dtype, .shape = shape, .strides = strides};
}

static TVMFFIAny tensor_arg(DLTensor *tensor) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = tensor};
}

int r5_deepgemm_contiguous(TVMFFISafeCallType entry, void *const pointers[6],
                           int device, int64_t m, int64_t n, int64_t k) {
    if (!entry || !pointers || device < 0 || device >= 8 || m < 0 || m > max_rows ||
        m % alignment || !((n == 4096 && k == 6144) || (n == 6144 && k == 2048))) return -1001;
    if (!m) return 0;
    for (size_t i = 0; i < 6; ++i) if (!pointers[i]) return -1001;
    const int64_t scale_words = k / 512;
    int64_t a_shape[] = {m, k}, a_stride[] = {k, 1};
    int64_t sa_shape[] = {m, scale_words}, sa_stride[] = {1, m};
    int64_t b_shape[] = {experts, n, k}, b_stride[] = {n * k, k, 1};
    int64_t sb_shape[] = {experts, n, scale_words}, sb_stride[] = {n * scale_words, 1, n};
    int64_t d_shape[] = {m, n}, d_stride[] = {n, 1};
    int64_t group_shape[] = {m}, group_stride[] = {1};
    const DLDataType f8 = {kDLFloat8_e4m3fn, 8, 1}, bf16 = {kDLBfloat, 16, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    DLTensor a = tensor_view(pointers[0], device, 2, f8, a_shape, a_stride);
    DLTensor sa = tensor_view(pointers[1], device, 2, i32, sa_shape, sa_stride);
    DLTensor b = tensor_view(pointers[2], device, 3, f8, b_shape, b_stride);
    DLTensor sb = tensor_view(pointers[3], device, 3, i32, sb_shape, sb_stride);
    DLTensor d = tensor_view(pointers[4], device, 2, bf16, d_shape, d_stride);
    DLTensor indices = tensor_view(pointers[5], device, 1, i32, group_shape, group_stride);
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    const TVMFFIAny no = {.type_index = kTVMFFIBool, .v_int64 = 0};
    const TVMFFIAny yes = {.type_index = kTVMFFIBool, .v_int64 = 1};
    const TVMFFIAny args[] = {
        tensor_arg(&a), tensor_arg(&sa), tensor_arg(&b), tensor_arg(&sb), tensor_arg(&d),
        tensor_arg(&indices), none, none, none,
        {.type_index = kTVMFFIRawStr, .v_c_str = "nk"},
        no, no, yes, none,
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 14, "Incorrect contiguous ABI arity");
    TVMFFIAny result = none;
    return entry(NULL, args, 14, &result);
}

int r5_deepgemm_group_capacity(void) { return max_rows; }
