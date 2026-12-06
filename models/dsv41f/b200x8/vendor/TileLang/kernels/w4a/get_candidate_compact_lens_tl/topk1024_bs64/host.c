// tilelang target: {"kind":"c","tag":"","keys":["cpu"]}
#define TVM_EXPORTS
#include "tvm/runtime/base.h"
#include "tvm/runtime/c_backend_api.h"
#include "tvm/ffi/c_api.h"
#include <math.h>
#include <stdio.h>
#include <stdbool.h>
#if defined(_MSC_VER)
#define TL_ALIGN(N) __declspec(align(N))
#else
#define TL_ALIGN(N) __attribute__((aligned(N)))
#endif
#ifdef __OBJC__
#include "tvm/runtime/device_api.h"
#include "tvm/ffi/function.h"
#include <Metal/Metal.h>
#include <Foundation/Foundation.h>
#include <torch/mps.h>
#endif
void* __tvm_ffi__library_ctx = NULL;
static void* __tvm_set_device_packed = NULL;
static void* _get_candidate_compact_lens_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_candidate_compact_lens(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_candidate_compact_lens(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[10];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_get_candidate_compact_lens: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_candidate_compact_lens: args pointer is NULL");
    return -1;
  }
  int32_t candidate_blocks_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((candidate_blocks_handle_type_index == 0) || (candidate_blocks_handle_type_index == 4)) || (candidate_blocks_handle_type_index == 7)) || (64 <= candidate_blocks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input candidate_blocks expected pointer or tensor handle");
    return -1;
  }
  int32_t valid_lens_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((valid_lens_handle_type_index == 0) || (valid_lens_handle_type_index == 4)) || (valid_lens_handle_type_index == 7)) || (64 <= valid_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input valid_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t compact_lens_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((compact_lens_handle_type_index == 0) || (compact_lens_handle_type_index == 4)) || (compact_lens_handle_type_index == 7)) || (64 <= compact_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input compact_lens expected pointer or tensor handle");
    return -1;
  }
  void* candidate_blocks_handle = ((candidate_blocks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* valid_lens_handle = ((valid_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* compact_lens_handle = ((compact_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool _get_candidate_compact_lens_candidate_blocks_is_null = (candidate_blocks_handle == NULL);
  if (!(!_get_candidate_compact_lens_candidate_blocks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_candidate_compact_lens.candidate_blocks is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_candidate_compact_lens_valid_lens_is_null = (valid_lens_handle == NULL);
  if (!(!_get_candidate_compact_lens_valid_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_candidate_compact_lens.valid_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_candidate_compact_lens_compact_lens_is_null = (compact_lens_handle == NULL);
  if (!(!_get_candidate_compact_lens_compact_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_candidate_compact_lens.compact_lens is expected to have non-NULL pointer");
    return -1;
  }
  void* _get_candidate_compact_lens_candidate_blocks_shape = (((DLTensor*)candidate_blocks_handle)[0].shape);
  void* _get_candidate_compact_lens_valid_lens_shape = (((DLTensor*)valid_lens_handle)[0].shape);
  void* _get_candidate_compact_lens_compact_lens_shape = (((DLTensor*)compact_lens_handle)[0].shape);
  if (!(((((DLTensor*)candidate_blocks_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input candidate_blocks ndim mismatch, expected 2", (long long)((((DLTensor*)candidate_blocks_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_rows requires at least one non-null buffer among: _get_candidate_compact_lens.candidate_blocks, _get_candidate_compact_lens.valid_lens, _get_candidate_compact_lens.compact_lens");
    return -1;
  }
  int32_t num_rows = ((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[0]);
  void* _get_candidate_compact_lens_candidate_blocks_strides = (((DLTensor*)candidate_blocks_handle)[0].strides);
  int32_t condval;
  if ((_get_candidate_compact_lens_candidate_blocks_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_strides)[0]);
  }
  int32_t candidate_stride = condval;
  int32_t dev_id = (((DLTensor*)candidate_blocks_handle)[0].device.device_id);
  void* candidate_blocks = (((DLTensor*)candidate_blocks_handle)[0].data);
  if (!(((((DLTensor*)valid_lens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input valid_lens ndim mismatch, expected 1", (long long)((((DLTensor*)valid_lens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_candidate_compact_lens_valid_lens_strides = (((DLTensor*)valid_lens_handle)[0].strides);
  void* valid_lens = (((DLTensor*)valid_lens_handle)[0].data);
  if (!(((((DLTensor*)compact_lens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input compact_lens ndim mismatch, expected 1", (long long)((((DLTensor*)compact_lens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_candidate_compact_lens_compact_lens_strides = (((DLTensor*)compact_lens_handle)[0].strides);
  void* compact_lens = (((DLTensor*)compact_lens_handle)[0].data);
  if (!(((((((DLTensor*)candidate_blocks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)candidate_blocks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)candidate_blocks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input candidate_blocks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input candidate_blocks shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_get_candidate_compact_lens_candidate_blocks_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_strides)[1]);
  }
  if (!((condval_1 == 1))) {
    int32_t condval_2;
    if ((_get_candidate_compact_lens_candidate_blocks_strides == NULL)) {
      condval_2 = 1;
    } else {
      condval_2 = ((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input candidate_blocks strides[1] violates packed ABI constraint", (long long)(condval_2), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)candidate_blocks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input candidate_blocks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)candidate_blocks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_blocks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input candidate_blocks device_type mismatch, expected cuda", (long long)((((DLTensor*)candidate_blocks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(candidate_blocks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input candidate_blocks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)valid_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)valid_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)valid_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input valid_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[0]) == ((int32_t)((int64_t*)_get_candidate_compact_lens_valid_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input valid_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[0])), (long long)(((int32_t)((int64_t*)_get_candidate_compact_lens_valid_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_get_candidate_compact_lens_valid_lens_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_get_candidate_compact_lens_valid_lens_strides)[0]);
  }
  if (!(((condval_3 == 1) || (num_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input valid_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)valid_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input valid_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)valid_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_lens_handle)[0].device.device_id) == (((DLTensor*)candidate_blocks_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input valid_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)valid_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)candidate_blocks_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input valid_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)valid_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(valid_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input valid_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)compact_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)compact_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)compact_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input compact_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[0]) == ((int32_t)((int64_t*)_get_candidate_compact_lens_compact_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input compact_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_candidate_compact_lens_candidate_blocks_shape)[0])), (long long)(((int32_t)((int64_t*)_get_candidate_compact_lens_compact_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_get_candidate_compact_lens_compact_lens_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_get_candidate_compact_lens_compact_lens_strides)[0]);
  }
  if (!(((condval_4 == 1) || (num_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input compact_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)compact_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input compact_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)compact_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)compact_lens_handle)[0].device.device_id) == (((DLTensor*)candidate_blocks_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input compact_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)compact_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)candidate_blocks_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)compact_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_candidate_compact_lens input compact_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)compact_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(compact_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_candidate_compact_lens input compact_lens data pointer is NULL");
    return -1;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = ((int64_t)2);
  (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = ((int64_t)dev_id);
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = (int64_t)0;
  if (__tvm_set_device_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "__tvm_set_device", &__tvm_set_device_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_1;
  result_1.type_index = kTVMFFINone;
  result_1.zero_padding = 0;
  result_1.v_int64 = 0;
  if (TVMFFIFunctionCall(__tvm_set_device_packed, (TVMFFIAny*) stack_ffi_any, 2, &result_1) != 0) {
    return -1;
  }
  if (!(((candidate_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: candidate_stride % 8 == 0", (long long)((candidate_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (candidate_blocks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = candidate_blocks;
  if (compact_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = compact_lens;
  if (valid_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = valid_lens;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)candidate_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (_get_candidate_compact_lens_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_get_candidate_compact_lens_kernel", &_get_candidate_compact_lens_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_get_candidate_compact_lens_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__get_candidate_compact_lens(self, args, num_args, result);
}
