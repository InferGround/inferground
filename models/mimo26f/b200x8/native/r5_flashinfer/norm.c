
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 64
#endif
int r5_norm_capacity_rows(void) { return IG_MIMO26F_CAPACITY_ROWS; }
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "tvm_ffi_c_api.h"

typedef int (*SetStream)(int32_t, int32_t, void *, void **);

static TVMFFIAny tensor_arg(DLTensor *tensor) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = tensor};
}

/*
 * Plain: input, weight, output. Fused: input/output, residual, weight.
 * Entries are the exported FlashInfer TVM FFI specializations for these views.
 */
int r5_cute_bf16_norm(TVMFFISafeCallType entry, SetStream set_stream, void *stream,
                      void *const ptrs[3], int rank, int64_t rows, int64_t width,
                      const int64_t strides[2], double eps, int fused) {
    if (!entry || !set_stream || !stream || !ptrs || !strides || rank < 0 || rank >= 8
        || rows < 1 || rows > IG_MIMO26F_CAPACITY_ROWS || !isfinite(eps) || eps <= 0.0
        || (fused != 0 && fused != 1)
        || (width != 4096 && width != 6144
            && (fused || (width != 512 && width != 2048)))) return -1001;
    const int compact = strides[0] == width && strides[1] == width;
    const uintptr_t alignment = compact ? 128 : 16;
    const size_t second = fused ? 1 : 2, weight = fused ? 2 : 1;
    if (!ptrs[0] || !ptrs[1] || !ptrs[2] || ptrs[0] == ptrs[second]
        || (uintptr_t)ptrs[0] % alignment || (uintptr_t)ptrs[second] % alignment
        || (uintptr_t)ptrs[weight] % 16) return -1001;
    for (size_t i = 0; i < 2; ++i) {
        if (strides[i] < width || strides[i] > 32768 || strides[i] % 8) return -1001;
    }
    const DLDevice device = {kDLCUDA, rank};
    const DLDataType bf16 = {kDLBfloat, 16, 1};
    int64_t shape[] = {rows, width};
    int64_t stride_x[] = {strides[0], 1}, stride_y[] = {strides[1], 1};
    int64_t weight_shape[] = {width}, weight_stride[] = {1};
    DLTensor x = {ptrs[0], device, 2, bf16, shape, stride_x, 0};
    DLTensor y = {ptrs[second], device, 2, bf16, shape, stride_y, 0};
    DLTensor w = {ptrs[weight], device, 1, bf16, weight_shape, weight_stride, 0};
    const TVMFFIAny args[] = {
        tensor_arg(&x), tensor_arg(fused ? &y : &w), tensor_arg(fused ? &w : &y),
        {.type_index = kTVMFFIInt, .v_int64 = rows},
        {.type_index = kTVMFFIFloat, .v_float64 = eps},
    };
    TVMFFIAny result = {.type_index = kTVMFFINone};
    void *previous = NULL;
    if (set_stream(kDLCUDA, rank, stream, &previous)) return -1002;
    int status = entry(NULL, args, 5, &result);
    if (set_stream(kDLCUDA, rank, previous, NULL)) return -1003;
    return status;
}
