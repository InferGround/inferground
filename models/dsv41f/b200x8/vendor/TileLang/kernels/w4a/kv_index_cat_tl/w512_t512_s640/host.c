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
static void* _kv_index_cat_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__kv_index_cat(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__kv_index_cat(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 6))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_kv_index_cat: num_args should be 6", (long long)(num_args), (long long)(6));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_kv_index_cat: args pointer is NULL");
    return -1;
  }
  int32_t kv_index_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((kv_index_handle_type_index == 0) || (kv_index_handle_type_index == 4)) || (kv_index_handle_type_index == 7)) || (64 <= kv_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_ca_index_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((kv_ca_index_handle_type_index == 0) || (kv_ca_index_handle_type_index == 4)) || (kv_ca_index_handle_type_index == 7)) || (64 <= kv_ca_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_index_out_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((kv_index_out_handle_type_index == 0) || (kv_index_out_handle_type_index == 4)) || (kv_index_out_handle_type_index == 7)) || (64 <= kv_index_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index_out expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_ca_index_out_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((kv_ca_index_out_handle_type_index == 0) || (kv_ca_index_out_handle_type_index == 4)) || (kv_ca_index_out_handle_type_index == 7)) || (64 <= kv_ca_index_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index_out expected pointer or tensor handle");
    return -1;
  }
  int32_t total_k_swa_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((total_k_swa_type_index == 1) || (total_k_swa_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat scalar total_k_swa expected integer");
    return -1;
  }
  int32_t total_k_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((total_k_type_index == 1) || (total_k_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat scalar total_k expected integer");
    return -1;
  }
  void* kv_index_handle = ((kv_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* kv_ca_index_handle = ((kv_ca_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* kv_index_out_handle = ((kv_index_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* kv_ca_index_out_handle = ((kv_ca_index_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  int32_t total_k_swa = ((int32_t)(((TVMFFIAny*)args)[4].v_int64));
  int32_t total_k = ((int32_t)(((TVMFFIAny*)args)[5].v_int64));
  bool _kv_index_cat_kv_index_is_null = (kv_index_handle == NULL);
  if (!(!_kv_index_cat_kv_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_kv_index_cat.kv_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _kv_index_cat_kv_ca_index_is_null = (kv_ca_index_handle == NULL);
  if (!(!_kv_index_cat_kv_ca_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_kv_index_cat.kv_ca_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _kv_index_cat_kv_index_out_is_null = (kv_index_out_handle == NULL);
  if (!(!_kv_index_cat_kv_index_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_kv_index_cat.kv_index_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _kv_index_cat_kv_ca_index_out_is_null = (kv_ca_index_out_handle == NULL);
  if (!(!_kv_index_cat_kv_ca_index_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_kv_index_cat.kv_ca_index_out is expected to have non-NULL pointer");
    return -1;
  }
  void* _kv_index_cat_kv_index_shape = (((DLTensor*)kv_index_handle)[0].shape);
  void* _kv_index_cat_kv_ca_index_shape = (((DLTensor*)kv_ca_index_handle)[0].shape);
  void* _kv_index_cat_kv_index_out_shape = (((DLTensor*)kv_index_out_handle)[0].shape);
  void* _kv_index_cat_kv_ca_index_out_shape = (((DLTensor*)kv_ca_index_out_handle)[0].shape);
  if (!(((((DLTensor*)kv_index_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index ndim mismatch, expected 2", (long long)((((DLTensor*)kv_index_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _kv_index_cat.kv_index, _kv_index_cat.kv_ca_index, _kv_index_cat.kv_index_out, _kv_index_cat.kv_ca_index_out");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0]);
  void* _kv_index_cat_kv_index_strides = (((DLTensor*)kv_index_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)kv_index_handle)[0].device.device_id);
  void* kv_index = (((DLTensor*)kv_index_handle)[0].data);
  if (!(((((DLTensor*)kv_ca_index_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index ndim mismatch, expected 2", (long long)((((DLTensor*)kv_ca_index_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _kv_index_cat_kv_ca_index_strides = (((DLTensor*)kv_ca_index_handle)[0].strides);
  void* kv_ca_index = (((DLTensor*)kv_ca_index_handle)[0].data);
  if (!(((((DLTensor*)kv_index_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out ndim mismatch, expected 2", (long long)((((DLTensor*)kv_index_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _kv_index_cat_kv_index_out_strides = (((DLTensor*)kv_index_out_handle)[0].strides);
  void* kv_index_out = (((DLTensor*)kv_index_out_handle)[0].data);
  if (!(((((DLTensor*)kv_ca_index_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out ndim mismatch, expected 2", (long long)((((DLTensor*)kv_ca_index_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _kv_index_cat_kv_ca_index_out_strides = (((DLTensor*)kv_ca_index_out_handle)[0].strides);
  void* kv_ca_index_out = (((DLTensor*)kv_ca_index_out_handle)[0].data);
  if (!(((((((DLTensor*)kv_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((_kv_index_cat_kv_index_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_kv_index_cat_kv_index_strides)[1]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((_kv_index_cat_kv_index_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)_kv_index_cat_kv_index_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index strides[1] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_kv_index_cat_kv_index_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_kv_index_cat_kv_index_strides)[0]);
  }
  if (!(((condval_2 == 512) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_ca_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_ca_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_ca_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0]) == ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0])), (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_kv_index_cat_kv_ca_index_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_strides)[1]);
  }
  if (!((condval_3 == 1))) {
    int32_t condval_4;
    if ((_kv_index_cat_kv_ca_index_strides == NULL)) {
      condval_4 = 1;
    } else {
      condval_4 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index strides[1] violates packed ABI constraint", (long long)(condval_4), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_kv_index_cat_kv_ca_index_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_strides)[0]);
  }
  if (!(((condval_5 == 512) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_ca_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_ca_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_handle)[0].device.device_id) == (((DLTensor*)kv_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_ca_index_handle)[0].device.device_id)), (long long)((((DLTensor*)kv_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_ca_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_ca_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_index_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0]) == ((int32_t)((int64_t*)_kv_index_cat_kv_index_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0])), (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_index_out_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_out_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_kv_index_cat_kv_index_out_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_kv_index_cat_kv_index_out_strides)[1]);
  }
  if (!((condval_6 == 1))) {
    int32_t condval_7;
    if ((_kv_index_cat_kv_index_out_strides == NULL)) {
      condval_7 = 1;
    } else {
      condval_7 = ((int32_t)((int64_t*)_kv_index_cat_kv_index_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out strides[1] violates packed ABI constraint", (long long)(condval_7), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_kv_index_cat_kv_index_out_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_kv_index_cat_kv_index_out_strides)[0]);
  }
  if (!(((condval_8 == 640) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_index_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_index_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_out_handle)[0].device.device_id) == (((DLTensor*)kv_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_index_out_handle)[0].device.device_id)), (long long)((((DLTensor*)kv_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_index_out device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_index_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_index_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_index_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_ca_index_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_ca_index_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_ca_index_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0]) == ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_index_shape)[0])), (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_kv_index_cat_kv_ca_index_out_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_strides)[1]);
  }
  if (!((condval_9 == 1))) {
    int32_t condval_10;
    if ((_kv_index_cat_kv_ca_index_out_strides == NULL)) {
      condval_10 = 1;
    } else {
      condval_10 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out strides[1] violates packed ABI constraint", (long long)(condval_10), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_kv_index_cat_kv_ca_index_out_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_kv_index_cat_kv_ca_index_out_strides)[0]);
  }
  if (!(((condval_11 == 640) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_ca_index_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_ca_index_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_out_handle)[0].device.device_id) == (((DLTensor*)kv_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_ca_index_out_handle)[0].device.device_id)), (long long)((((DLTensor*)kv_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _kv_index_cat input kv_ca_index_out device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_ca_index_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_ca_index_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _kv_index_cat input kv_ca_index_out data pointer is NULL");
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
  if (kv_ca_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = kv_ca_index;
  if (kv_ca_index_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv_ca_index_out;
  if (kv_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = kv_index;
  if (kv_index_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = kv_index_out;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)total_k);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)total_k_swa);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)((total_q + 3) >> 2));
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_kv_index_cat_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_kv_index_cat_kernel", &_kv_index_cat_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_kv_index_cat_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__kv_index_cat(self, args, num_args, result);
}
