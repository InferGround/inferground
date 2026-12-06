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
static void* _compute_seqlens_k_zos_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compute_seqlens_k_zos(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compute_seqlens_k_zos(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[11];
  void* stack_ffi_any = stack;
  if (!((num_args == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_compute_seqlens_k_zos: num_args should be 4", (long long)(num_args), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_k_zos: args pointer is NULL");
    return -1;
  }
  int32_t seqlens_k_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((seqlens_k_handle_type_index == 0) || (seqlens_k_handle_type_index == 4)) || (seqlens_k_handle_type_index == 7)) || (64 <= seqlens_k_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_k expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlens_q_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((seqlens_q_handle_type_index == 0) || (seqlens_q_handle_type_index == 4)) || (seqlens_q_handle_type_index == 7)) || (64 <= seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t remap_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((remap_handle_type_index == 0) || (remap_handle_type_index == 4)) || (remap_handle_type_index == 7)) || (64 <= remap_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input remap expected pointer or tensor handle");
    return -1;
  }
  int32_t prev_num_accepted_tokens_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((prev_num_accepted_tokens_handle_type_index == 0) || (prev_num_accepted_tokens_handle_type_index == 4)) || (prev_num_accepted_tokens_handle_type_index == 7)) || (64 <= prev_num_accepted_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens expected pointer or tensor handle");
    return -1;
  }
  void* seqlens_k_handle = ((seqlens_k_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* seqlens_q_handle = ((seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* remap_handle = ((remap_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* prev_num_accepted_tokens_handle = ((prev_num_accepted_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  bool _compute_seqlens_k_zos_seqlens_k_is_null = (seqlens_k_handle == NULL);
  if (!(!_compute_seqlens_k_zos_seqlens_k_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_k_zos.seqlens_k is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_k_zos_seqlens_q_is_null = (seqlens_q_handle == NULL);
  if (!(!_compute_seqlens_k_zos_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_k_zos.seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_k_zos_remap_is_null = (remap_handle == NULL);
  if (!(!_compute_seqlens_k_zos_remap_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_k_zos.remap is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_k_zos_prev_num_accepted_tokens_is_null = (prev_num_accepted_tokens_handle == NULL);
  if (!(!_compute_seqlens_k_zos_prev_num_accepted_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_k_zos.prev_num_accepted_tokens is expected to have non-NULL pointer");
    return -1;
  }
  void* _compute_seqlens_k_zos_seqlens_k_shape = (((DLTensor*)seqlens_k_handle)[0].shape);
  void* _compute_seqlens_k_zos_seqlens_q_shape = (((DLTensor*)seqlens_q_handle)[0].shape);
  void* _compute_seqlens_k_zos_remap_shape = (((DLTensor*)remap_handle)[0].shape);
  void* _compute_seqlens_k_zos_prev_num_accepted_tokens_shape = (((DLTensor*)prev_num_accepted_tokens_handle)[0].shape);
  if (!(((((DLTensor*)seqlens_k_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_k ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_k_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n_seq requires at least one non-null buffer among: _compute_seqlens_k_zos.seqlens_k, _compute_seqlens_k_zos.seqlens_q, _compute_seqlens_k_zos.remap");
    return -1;
  }
  int32_t n_seq = ((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_shape)[0]);
  void* _compute_seqlens_k_zos_seqlens_k_strides = (((DLTensor*)seqlens_k_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)seqlens_k_handle)[0].device.device_id);
  void* seqlens_k = (((DLTensor*)seqlens_k_handle)[0].data);
  if (!(((((DLTensor*)seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compute_seqlens_k_zos_seqlens_q_strides = (((DLTensor*)seqlens_q_handle)[0].strides);
  void* seqlens_q = (((DLTensor*)seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)remap_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input remap ndim mismatch, expected 1", (long long)((((DLTensor*)remap_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compute_seqlens_k_zos_remap_strides = (((DLTensor*)remap_handle)[0].strides);
  void* remap = (((DLTensor*)remap_handle)[0].data);
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t n_prev_seq = ((int32_t)((int64_t*)_compute_seqlens_k_zos_prev_num_accepted_tokens_shape)[0]);
  void* _compute_seqlens_k_zos_prev_num_accepted_tokens_strides = (((DLTensor*)prev_num_accepted_tokens_handle)[0].strides);
  void* prev_num_accepted_tokens = (((DLTensor*)prev_num_accepted_tokens_handle)[0].data);
  if (!(((((((DLTensor*)seqlens_k_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_k_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_k_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_k dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval;
  if ((_compute_seqlens_k_zos_seqlens_k_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_strides)[0]);
  }
  if (!(((condval == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_k strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_k_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_k byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_k_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_k_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_k device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(seqlens_k == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_k data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_shape)[0]) == ((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_shape)[0])), (long long)(((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_compute_seqlens_k_zos_seqlens_q_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_q_strides)[0]);
  }
  if (!(((condval_1 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_id) == (((DLTensor*)seqlens_k_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_q device_id violates packed ABI constraint", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)remap_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)remap_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)remap_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input remap dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_shape)[0]) == ((int32_t)((int64_t*)_compute_seqlens_k_zos_remap_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input remap shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_k_zos_seqlens_k_shape)[0])), (long long)(((int32_t)((int64_t*)_compute_seqlens_k_zos_remap_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_compute_seqlens_k_zos_remap_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_compute_seqlens_k_zos_remap_strides)[0]);
  }
  if (!(((condval_2 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input remap strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)remap_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input remap byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)remap_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)remap_handle)[0].device.device_id) == (((DLTensor*)seqlens_k_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input remap device_id violates packed ABI constraint", (long long)((((DLTensor*)remap_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)remap_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input remap device_type mismatch, expected cuda", (long long)((((DLTensor*)remap_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(remap == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input remap data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_3;
  if ((_compute_seqlens_k_zos_prev_num_accepted_tokens_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_compute_seqlens_k_zos_prev_num_accepted_tokens_strides)[0]);
  }
  if (!(((condval_3 == 1) || (n_prev_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)prev_num_accepted_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_id) == (((DLTensor*)seqlens_k_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_prev_seq == 0) || !(prev_num_accepted_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_k_zos input prev_num_accepted_tokens data pointer is NULL");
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
  if (prev_num_accepted_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = prev_num_accepted_tokens;
  if (remap == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = remap;
  if (seqlens_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = seqlens_k;
  if (seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = seqlens_q;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)n_prev_seq);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)n_seq);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)((n_seq + 127) >> 7));
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)0;
  if (_compute_seqlens_k_zos_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_compute_seqlens_k_zos_kernel", &_compute_seqlens_k_zos_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_compute_seqlens_k_zos_kernel_packed, (TVMFFIAny*) stack_ffi_any, 10, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__compute_seqlens_k_zos(self, args, num_args, result);
}
