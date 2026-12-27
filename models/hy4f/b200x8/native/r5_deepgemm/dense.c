
#ifndef HY4F_CAPACITY_ROWS
#define HY4F_CAPACITY_ROWS 64
#endif
int r5_deepgemm_capacity_rows(void) { return HY4F_CAPACITY_ROWS; }
#include <stddef.h>
#include <stdint.h>
#include "tvm_ffi_c_api.h"

static TVMFFIAny tensor_arg(DLTensor *tensor) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = tensor};
}

int r5_deepgemm_dense(TVMFFISafeCallType entry, void *const pointers[5],
                      int device, int64_t m, int64_t n, int64_t k) {
    if (!entry || !pointers || device < 0 || device >= 8 || m < 1 || m > HY4F_CAPACITY_ROWS
        || n < 64 || n > 32768 || n % 64 || k < 512 || k > 32768 || k % 512) return -1001;
    for (size_t i = 0; i < 5; ++i) {
        if (!pointers[i]) return -1001;
    }
    const int64_t words = k / 512;
    const int64_t pitch = (m + 3) & ~INT64_C(3);
    int64_t a_shape[] = {m, k}, a_stride[] = {k, 1};
    int64_t sa_shape[] = {m, words}, sa_stride[] = {1, pitch};
    int64_t b_shape[] = {n, k}, b_stride[] = {k, 1};
    int64_t sb_shape[] = {n, words}, sb_stride[] = {1, n};
    int64_t d_shape[] = {m, n}, d_stride[] = {n, 1};
    const DLDataType f8 = {kDLFloat8_e4m3fn, 8, 1}, bf16 = {kDLBfloat, 16, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    const DLDevice target = {kDLCUDA, device};
    DLTensor a = {pointers[0], target, 2, f8, a_shape, a_stride, 0};
    DLTensor sa = {pointers[1], target, 2, i32, sa_shape, sa_stride, 0};
    DLTensor b = {pointers[2], target, 2, f8, b_shape, b_stride, 0};
    DLTensor sb = {pointers[3], target, 2, i32, sb_shape, sb_stride, 0};
    DLTensor d = {pointers[4], target, 2, bf16, d_shape, d_stride, 0};
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    const TVMFFIAny args[] = {
        tensor_arg(&a), tensor_arg(&sa), tensor_arg(&b), tensor_arg(&sb), tensor_arg(&d),
        none, none, none, none,
        {.type_index = kTVMFFIRawStr, .v_c_str = ""},
        {.type_index = kTVMFFIBool, .v_int64 = 0},
        none,
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 12, "Incorrect dense ABI arity");
    TVMFFIAny result = none;
    return entry(NULL, args, 12, &result);
}

typedef int (*SetStream)(int32_t, int32_t, void *, void **);

int r5_deepgemm_quant_dense(TVMFFISafeCallType quant, TVMFFISafeCallType gemm, SetStream set_stream,
                            void *stream, void *const ptrs[6], int rank,
                            int64_t m, int64_t n, int64_t k) {
    if (!quant || !gemm || !set_stream || !stream || !ptrs || rank < 0 || rank >= 8
        || m < 1 || m > HY4F_CAPACITY_ROWS || n < 64 || n > 32768 || n % 64
        || k < 512 || k > 32768 || k % 512) return -1001;
    for (size_t i = 0; i < 6; ++i) {
        if (!ptrs[i]) return -1001;
    }
    const DLDevice device = {kDLCUDA, rank};
    const DLDataType bf16 = {kDLBfloat, 16, 1}, fp8 = {kDLFloat8_e4m3fn, 8, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    int64_t data_shape[] = {m, k}, data_stride[] = {k, 1};
    int64_t scale_shape[] = {m, k / 512}, scale_stride[] = {1, (m + 3) & ~INT64_C(3)};
    DLTensor input = {ptrs[0], device, 2, bf16, data_shape, data_stride, 0};
    DLTensor values = {ptrs[1], device, 2, fp8, data_shape, data_stride, 0};
    DLTensor scales = {ptrs[2], device, 2, i32, scale_shape, scale_stride, 0};
    const TVMFFIAny args[] = {tensor_arg(&input), tensor_arg(&values), tensor_arg(&scales)};
    TVMFFIAny result = {.type_index = kTVMFFINone};
    void *previous = NULL;
    if (set_stream(kDLCUDA, rank, stream, &previous)) return -1002;
    int status = quant(NULL, args, 3, &result);
    if (!status) status = r5_deepgemm_dense(gemm, ptrs + 1, rank, m, n, k);
    if (set_stream(kDLCUDA, rank, previous, NULL)) return -1003;
    return status;
}

/* SiLU-and-mul of BF16 [rows, 2 * width] into [rows, width] through SGLang's generic act_and_mul
 * (the width is a run-time parameter; it must be a multiple of the kernel's vector, 16 bytes =
 * 8 BF16, which width % 512 implies). Up to 32768, the bound of this library's GEMMs: Hy4f's dense
 * layer activates 18432 (the source line's 16384 refused it). */
int r5_deepgemm_bf16_silu(TVMFFISafeCallType entry, SetStream set_stream, void *stream,
                         int rank, int64_t rows, int64_t width, void *gate_up, void *activated) {
    if (!entry || !set_stream || !stream || !gate_up || !activated || gate_up == activated
        || rank < 0 || rank >= 8 || rows < 1 || rows > HY4F_CAPACITY_ROWS
        || width < 512 || width > 32768 || width % 512) return -1001;
    const DLDevice device = {kDLCUDA, rank};
    const DLDataType bf16 = {kDLBfloat, 16, 1};
    int64_t in_shape[] = {rows, 2 * width}, in_stride[] = {2 * width, 1};
    int64_t out_shape[] = {rows, width}, out_stride[] = {width, 1};
    DLTensor input = {gate_up, device, 2, bf16, in_shape, in_stride, 0};
    DLTensor output = {activated, device, 2, bf16, out_shape, out_stride, 0};
    const TVMFFIAny args[] = {
        tensor_arg(&input), tensor_arg(&output),
        {.type_index = kTVMFFIRawStr, .v_c_str = "silu"},
    };
    TVMFFIAny result = {.type_index = kTVMFFINone};
    void *previous = NULL;
    if (set_stream(kDLCUDA, rank, stream, &previous)) return -1002;
    const int status = entry(NULL, args, 3, &result);
    if (set_stream(kDLCUDA, rank, previous, NULL)) return -1003;
    return status;
}
