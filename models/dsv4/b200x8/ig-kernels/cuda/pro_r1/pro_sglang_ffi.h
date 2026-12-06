// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: generic caller for SGLang 297e54fd's pinned JIT modules. Loads one
// exported tvm-ffi function (`__tvm_ffi_<name>`) from a cached module .so and
// invokes it on caller-owned buffers, so the device code and its host-side
// launch logic stay SGLang's own. Only functions that return nothing are
// accepted: a function that returns a value allocated it and cannot be
// replayed from a captured graph.
#ifndef DS_PRO_SGLANG_FFI_H
#define DS_PRO_SGLANG_FFI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define DS_SGL_FFI_MAX_DIMS 6

typedef enum {
    DS_SGL_FFI_NONE = 0,
    DS_SGL_FFI_TENSOR = 1,
    DS_SGL_FFI_INT = 2,
    DS_SGL_FFI_FLOAT = 3,
    DS_SGL_FFI_BOOL = 4,
} ig_sgl_ffi_kind;

// DLPack view of a caller buffer. device_type: 1 = host, 2 = CUDA (the call's
// device id is used). Strides are in elements.
typedef struct {
    void* data;
    int32_t device_type;
    uint8_t dtype_code;
    uint8_t dtype_bits;
    uint16_t dtype_lanes;
    int32_t ndim;
    int32_t reserved;
    int64_t shape[DS_SGL_FFI_MAX_DIMS];
    int64_t strides[DS_SGL_FFI_MAX_DIMS];
    uint64_t byte_offset;
} ig_sgl_ffi_tensor;

typedef struct {
    int32_t kind;
    int32_t reserved;
    int64_t i;  // DS_SGL_FFI_INT / DS_SGL_FFI_BOOL
    double f;   // DS_SGL_FFI_FLOAT
    ig_sgl_ffi_tensor tensor;
} ig_sgl_ffi_arg;

typedef struct ig_sgl_ffi_fn ig_sgl_ffi_fn;

const char* ds_sgl_ffi_last_error(void);
int ds_sgl_ffi_open(const char* module_path, const char* function, ig_sgl_ffi_fn** out);
// Sets the module's CUDA stream for the call, invokes, and restores the prior
// stream. Enqueue-only when the SGLang function is; capturable.
int ds_sgl_ffi_call(ig_sgl_ffi_fn*, int32_t device, const ig_sgl_ffi_arg* args, int32_t count,
                    void* stream);
void ds_sgl_ffi_close(ig_sgl_ffi_fn*);
#ifdef __cplusplus
}
#endif
#endif
