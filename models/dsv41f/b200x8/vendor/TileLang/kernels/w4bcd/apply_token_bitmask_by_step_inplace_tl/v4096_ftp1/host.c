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
static void* _apply_token_bitmask_by_step_inplace_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__apply_token_bitmask_by_step_inplace(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__apply_token_bitmask_by_step_inplace(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[18];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_apply_token_bitmask_by_step_inplace: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_apply_token_bitmask_by_step_inplace: args pointer is NULL");
    return -1;
  }
  int32_t logits_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((logits_handle_type_index == 0) || (logits_handle_type_index == 4)) || (logits_handle_type_index == 7)) || (64 <= logits_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input logits expected pointer or tensor handle");
    return -1;
  }
  int32_t bitmask_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((bitmask_handle_type_index == 0) || (bitmask_handle_type_index == 4)) || (bitmask_handle_type_index == 7)) || (64 <= bitmask_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input bitmask expected pointer or tensor handle");
    return -1;
  }
  int32_t indices_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((indices_handle_type_index == 0) || (indices_handle_type_index == 4)) || (indices_handle_type_index == 7)) || (64 <= indices_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input indices expected pointer or tensor handle");
    return -1;
  }
  int32_t ftp_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((ftp_handle_type_index == 0) || (ftp_handle_type_index == 4)) || (ftp_handle_type_index == 7)) || (64 <= ftp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input ftp expected pointer or tensor handle");
    return -1;
  }
  int32_t step_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((step_type_index == 1) || (step_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace scalar step expected integer");
    return -1;
  }
  void* logits_handle = ((logits_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* bitmask_handle = ((bitmask_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* indices_handle = ((indices_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* ftp_handle = ((ftp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  int32_t step = ((int32_t)(((TVMFFIAny*)args)[4].v_int64));
  bool _apply_token_bitmask_by_step_inplace_logits_is_null = (logits_handle == NULL);
  if (!(!_apply_token_bitmask_by_step_inplace_logits_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_apply_token_bitmask_by_step_inplace.logits is expected to have non-NULL pointer");
    return -1;
  }
  bool _apply_token_bitmask_by_step_inplace_bitmask_is_null = (bitmask_handle == NULL);
  if (!(!_apply_token_bitmask_by_step_inplace_bitmask_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_apply_token_bitmask_by_step_inplace.bitmask is expected to have non-NULL pointer");
    return -1;
  }
  bool _apply_token_bitmask_by_step_inplace_indices_is_null = (indices_handle == NULL);
  if (!(!_apply_token_bitmask_by_step_inplace_indices_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_apply_token_bitmask_by_step_inplace.indices is expected to have non-NULL pointer");
    return -1;
  }
  bool _apply_token_bitmask_by_step_inplace_ftp_is_null = (ftp_handle == NULL);
  if (!(!_apply_token_bitmask_by_step_inplace_ftp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_apply_token_bitmask_by_step_inplace.ftp is expected to have non-NULL pointer");
    return -1;
  }
  void* _apply_token_bitmask_by_step_inplace_logits_shape = (((DLTensor*)logits_handle)[0].shape);
  void* _apply_token_bitmask_by_step_inplace_bitmask_shape = (((DLTensor*)bitmask_handle)[0].shape);
  void* _apply_token_bitmask_by_step_inplace_indices_shape = (((DLTensor*)indices_handle)[0].shape);
  void* _apply_token_bitmask_by_step_inplace_ftp_shape = (((DLTensor*)ftp_handle)[0].shape);
  if (!(((((DLTensor*)logits_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input logits ndim mismatch, expected 2", (long long)((((DLTensor*)logits_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t logits_rows = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_shape)[0]);
  void* _apply_token_bitmask_by_step_inplace_logits_strides = (((DLTensor*)logits_handle)[0].strides);
  int32_t condval;
  if ((_apply_token_bitmask_by_step_inplace_logits_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_strides)[0]);
  }
  int32_t logits_stride = condval;
  int32_t dev_id = (((DLTensor*)logits_handle)[0].device.device_id);
  void* logits = (((DLTensor*)logits_handle)[0].data);
  if (!(((((DLTensor*)bitmask_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask ndim mismatch, expected 2", (long long)((((DLTensor*)bitmask_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t bitmask_rows = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_shape)[0]);
  void* _apply_token_bitmask_by_step_inplace_bitmask_strides = (((DLTensor*)bitmask_handle)[0].strides);
  int32_t condval_1;
  if ((_apply_token_bitmask_by_step_inplace_bitmask_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_strides)[0]);
  }
  int32_t bitmask_stride = condval_1;
  void* bitmask = (((DLTensor*)bitmask_handle)[0].data);
  if (!(((((DLTensor*)indices_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input indices ndim mismatch, expected 1", (long long)((((DLTensor*)indices_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_rows = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_indices_shape)[0]);
  void* _apply_token_bitmask_by_step_inplace_indices_strides = (((DLTensor*)indices_handle)[0].strides);
  void* indices = (((DLTensor*)indices_handle)[0].data);
  if (!(((((DLTensor*)ftp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input ftp ndim mismatch, expected 1", (long long)((((DLTensor*)ftp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_requests = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_ftp_shape)[0]);
  void* _apply_token_bitmask_by_step_inplace_ftp_strides = (((DLTensor*)ftp_handle)[0].strides);
  void* ftp = (((DLTensor*)ftp_handle)[0].data);
  if (!(((((((DLTensor*)logits_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logits_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logits_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input logits dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input logits shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_apply_token_bitmask_by_step_inplace_logits_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_strides)[1]);
  }
  if (!((condval_2 == 1))) {
    int32_t condval_3;
    if ((_apply_token_bitmask_by_step_inplace_logits_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_logits_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input logits strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logits_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input logits byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logits_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logits_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input logits device_type mismatch, expected cuda", (long long)((((DLTensor*)logits_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((logits_rows == 0) || !(logits == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input logits data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)bitmask_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)bitmask_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)bitmask_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input bitmask dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_shape)[1]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_shape)[1])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_apply_token_bitmask_by_step_inplace_bitmask_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_apply_token_bitmask_by_step_inplace_bitmask_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_bitmask_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)bitmask_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)bitmask_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)bitmask_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask device_id violates packed ABI constraint", (long long)((((DLTensor*)bitmask_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)bitmask_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input bitmask device_type mismatch, expected cuda", (long long)((((DLTensor*)bitmask_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((bitmask_rows == 0) || !(bitmask == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input bitmask data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)indices_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)indices_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)indices_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input indices dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_6;
  if ((_apply_token_bitmask_by_step_inplace_indices_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_indices_strides)[0]);
  }
  if (!(((condval_6 == 1) || (num_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input indices strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)indices_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input indices byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)indices_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)indices_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input indices device_id violates packed ABI constraint", (long long)((((DLTensor*)indices_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)indices_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input indices device_type mismatch, expected cuda", (long long)((((DLTensor*)indices_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(indices == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input indices data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ftp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ftp_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ftp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input ftp dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_7;
  if ((_apply_token_bitmask_by_step_inplace_ftp_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_apply_token_bitmask_by_step_inplace_ftp_strides)[0]);
  }
  if (!(((condval_7 == 1) || (num_requests == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input ftp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ftp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input ftp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ftp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input ftp device_id violates packed ABI constraint", (long long)((((DLTensor*)ftp_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _apply_token_bitmask_by_step_inplace input ftp device_type mismatch, expected cuda", (long long)((((DLTensor*)ftp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_requests == 0) || !(ftp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _apply_token_bitmask_by_step_inplace input ftp data pointer is NULL");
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
  if (bitmask == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = bitmask;
  if (ftp == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = ftp;
  if (indices == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = indices;
  if (logits == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = logits;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)bitmask_rows);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)bitmask_stride);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)logits_rows);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)logits_stride);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)num_requests);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)step);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)1024);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = (int64_t)0;
  if (_apply_token_bitmask_by_step_inplace_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_apply_token_bitmask_by_step_inplace_kernel", &_apply_token_bitmask_by_step_inplace_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_apply_token_bitmask_by_step_inplace_kernel_packed, (TVMFFIAny*) stack_ffi_any, 17, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__apply_token_bitmask_by_step_inplace(self, args, num_args, result);
}
