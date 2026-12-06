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
static void* _map_lookup_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__map_lookup(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__map_lookup(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_map_lookup: num_args should be 4", (long long)(num_args), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_map_lookup: args pointer is NULL");
    return -1;
  }
  int32_t key_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((key_handle_type_index == 0) || (key_handle_type_index == 4)) || (key_handle_type_index == 7)) || (64 <= key_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key expected pointer or tensor handle");
    return -1;
  }
  int32_t value_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((value_handle_type_index == 0) || (value_handle_type_index == 4)) || (value_handle_type_index == 7)) || (64 <= value_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input value expected pointer or tensor handle");
    return -1;
  }
  int32_t query_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((query_handle_type_index == 0) || (query_handle_type_index == 4)) || (query_handle_type_index == 7)) || (64 <= query_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input query expected pointer or tensor handle");
    return -1;
  }
  int32_t out_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((out_handle_type_index == 0) || (out_handle_type_index == 4)) || (out_handle_type_index == 7)) || (64 <= out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input out expected pointer or tensor handle");
    return -1;
  }
  void* key_handle = ((key_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* value_handle = ((value_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* query_handle = ((query_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* out_handle = ((out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  bool _map_lookup_key_is_null = (key_handle == NULL);
  bool _map_lookup_value_is_null = (value_handle == NULL);
  if (!(!_map_lookup_value_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_map_lookup.value is expected to have non-NULL pointer");
    return -1;
  }
  bool _map_lookup_query_is_null = (query_handle == NULL);
  if (!(!_map_lookup_query_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_map_lookup.query is expected to have non-NULL pointer");
    return -1;
  }
  bool _map_lookup_out_is_null = (out_handle == NULL);
  if (!(!_map_lookup_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_map_lookup.out is expected to have non-NULL pointer");
    return -1;
  }
  void* condval;
  if (!_map_lookup_key_is_null) {
    condval = (((DLTensor*)key_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _map_lookup_key_shape = condval;
  void* _map_lookup_value_shape = (((DLTensor*)value_handle)[0].shape);
  void* _map_lookup_query_shape = (((DLTensor*)query_handle)[0].shape);
  void* _map_lookup_out_shape = (((DLTensor*)out_handle)[0].shape);
  if (!((_map_lookup_key_is_null || ((((DLTensor*)key_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key ndim mismatch, expected 2");
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _map_lookup.key, _map_lookup.value, _map_lookup.query, _map_lookup.out");
    return -1;
  }
  int32_t condval_1;
  if (!_map_lookup_key_is_null) {
    condval_1 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
  } else {
    condval_1 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
  }
  int32_t total_q = condval_1;
  void* condval_2;
  if (!_map_lookup_key_is_null) {
    condval_2 = (((DLTensor*)key_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__1)));
  }
  void* _map_lookup_key_strides = condval_2;
  int32_t condval_3;
  if ((_map_lookup_key_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_map_lookup_key_strides)[0]);
  }
  int32_t key_stride = condval_3;
  int32_t condval_4;
  if (!_map_lookup_key_is_null) {
    condval_4 = (((DLTensor*)key_handle)[0].device.device_id);
  } else {
    condval_4 = 0;
  }
  int32_t dev_id = condval_4;
  void* condval_5;
  if (!_map_lookup_key_is_null) {
    condval_5 = (((DLTensor*)key_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__2)));
  }
  void* key = condval_5;
  if (!(((((DLTensor*)value_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value ndim mismatch, expected 2", (long long)((((DLTensor*)value_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _map_lookup_value_strides = (((DLTensor*)value_handle)[0].strides);
  int32_t condval_6;
  if ((_map_lookup_value_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_map_lookup_value_strides)[0]);
  }
  int32_t value_stride = condval_6;
  void* value = (((DLTensor*)value_handle)[0].data);
  if (!(((((DLTensor*)query_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query ndim mismatch, expected 2", (long long)((((DLTensor*)query_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _map_lookup_query_strides = (((DLTensor*)query_handle)[0].strides);
  int32_t condval_7;
  if ((_map_lookup_query_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_map_lookup_query_strides)[0]);
  }
  int32_t query_stride = condval_7;
  void* query = (((DLTensor*)query_handle)[0].data);
  if (!(((((DLTensor*)out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out ndim mismatch, expected 2", (long long)((((DLTensor*)out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _map_lookup_out_strides = (((DLTensor*)out_handle)[0].strides);
  int32_t condval_8;
  if ((_map_lookup_out_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_map_lookup_out_strides)[0]);
  }
  int32_t out_stride = condval_8;
  void* out = (((DLTensor*)out_handle)[0].data);
  uint8_t condval_9;
  if (!_map_lookup_key_is_null) {
    condval_9 = (((DLTensor*)key_handle)[0].dtype.code);
  } else {
    condval_9 = (uint8_t)0;
  }
  uint8_t condval_10;
  if (!_map_lookup_key_is_null) {
    condval_10 = (((DLTensor*)key_handle)[0].dtype.bits);
  } else {
    condval_10 = (uint8_t)32;
  }
  uint16_t condval_11;
  if (!_map_lookup_key_is_null) {
    condval_11 = (((DLTensor*)key_handle)[0].dtype.lanes);
  } else {
    condval_11 = (uint16_t)1;
  }
  if (!((_map_lookup_key_is_null || (((condval_9 == (uint8_t)0) && (condval_10 == (uint8_t)32)) && (condval_11 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_12;
  if (!_map_lookup_key_is_null) {
    condval_12 = ((int32_t)((int64_t*)_map_lookup_key_shape)[1]);
  } else {
    condval_12 = 0;
  }
  if (!((_map_lookup_key_is_null || (condval_12 == 32)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_13;
  if ((_map_lookup_key_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_map_lookup_key_strides)[1]);
  }
  if (!((_map_lookup_key_is_null || (condval_13 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key strides[1] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_14;
  if (!_map_lookup_key_is_null) {
    condval_14 = (((DLTensor*)key_handle)[0].byte_offset);
  } else {
    condval_14 = (uint64_t)0;
  }
  if (!((_map_lookup_key_is_null || ((uint64_t)0 == condval_14)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if (!_map_lookup_key_is_null) {
    condval_15 = (((DLTensor*)key_handle)[0].device.device_type);
  } else {
    condval_15 = 0;
  }
  if (!((_map_lookup_key_is_null || (condval_15 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_map_lookup_key_is_null || (total_q == 0)) || !(key == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input key data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)value_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)value_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)value_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input value dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_16;
  if (!_map_lookup_key_is_null) {
    condval_16 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
  } else {
    condval_16 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
  }
  if (!((condval_16 == ((int32_t)((int64_t*)_map_lookup_value_shape)[0])))) {
    int32_t condval_17;
    if (!_map_lookup_key_is_null) {
      condval_17 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
    } else {
      condval_17 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value shape[0] violates packed ABI constraint", (long long)(condval_17), (long long)(((int32_t)((int64_t*)_map_lookup_value_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_map_lookup_value_shape)[1]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_map_lookup_value_shape)[1])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((_map_lookup_value_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_map_lookup_value_strides)[1]);
  }
  if (!((condval_18 == 1))) {
    int32_t condval_19;
    if ((_map_lookup_value_strides == NULL)) {
      condval_19 = 1;
    } else {
      condval_19 = ((int32_t)((int64_t*)_map_lookup_value_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value strides[1] violates packed ABI constraint", (long long)(condval_19), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)value_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)value_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if (!_map_lookup_key_is_null) {
    condval_20 = (((DLTensor*)key_handle)[0].device.device_id);
  } else {
    condval_20 = 0;
  }
  if (!(((((DLTensor*)value_handle)[0].device.device_id) == condval_20))) {
    int32_t condval_21;
    if (!_map_lookup_key_is_null) {
      condval_21 = (((DLTensor*)key_handle)[0].device.device_id);
    } else {
      condval_21 = 0;
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value device_id violates packed ABI constraint", (long long)((((DLTensor*)value_handle)[0].device.device_id)), (long long)(condval_21));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)value_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input value device_type mismatch, expected cuda", (long long)((((DLTensor*)value_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(value == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input value data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)query_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)query_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)query_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input query dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_22;
  if (!_map_lookup_key_is_null) {
    condval_22 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
  } else {
    condval_22 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
  }
  if (!((condval_22 == ((int32_t)((int64_t*)_map_lookup_query_shape)[0])))) {
    int32_t condval_23;
    if (!_map_lookup_key_is_null) {
      condval_23 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
    } else {
      condval_23 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query shape[0] violates packed ABI constraint", (long long)(condval_23), (long long)(((int32_t)((int64_t*)_map_lookup_query_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_map_lookup_query_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_map_lookup_query_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)query_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)query_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if (!_map_lookup_key_is_null) {
    condval_24 = (((DLTensor*)key_handle)[0].device.device_id);
  } else {
    condval_24 = 0;
  }
  if (!(((((DLTensor*)query_handle)[0].device.device_id) == condval_24))) {
    int32_t condval_25;
    if (!_map_lookup_key_is_null) {
      condval_25 = (((DLTensor*)key_handle)[0].device.device_id);
    } else {
      condval_25 = 0;
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query device_id violates packed ABI constraint", (long long)((((DLTensor*)query_handle)[0].device.device_id)), (long long)(condval_25));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)query_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input query device_type mismatch, expected cuda", (long long)((((DLTensor*)query_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(query == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input query data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input out dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_26;
  if (!_map_lookup_key_is_null) {
    condval_26 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
  } else {
    condval_26 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
  }
  if (!((condval_26 == ((int32_t)((int64_t*)_map_lookup_out_shape)[0])))) {
    int32_t condval_27;
    if (!_map_lookup_key_is_null) {
      condval_27 = ((int32_t)((int64_t*)_map_lookup_key_shape)[0]);
    } else {
      condval_27 = ((int32_t)((int64_t*)_map_lookup_value_shape)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out shape[0] violates packed ABI constraint", (long long)(condval_27), (long long)(((int32_t)((int64_t*)_map_lookup_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_map_lookup_out_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_map_lookup_out_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_28;
  if (!_map_lookup_key_is_null) {
    condval_28 = (((DLTensor*)key_handle)[0].device.device_id);
  } else {
    condval_28 = 0;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_id) == condval_28))) {
    int32_t condval_29;
    if (!_map_lookup_key_is_null) {
      condval_29 = (((DLTensor*)key_handle)[0].device.device_id);
    } else {
      condval_29 = 0;
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out device_id violates packed ABI constraint", (long long)((((DLTensor*)out_handle)[0].device.device_id)), (long long)(condval_29));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _map_lookup input out device_type mismatch, expected cuda", (long long)((((DLTensor*)out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _map_lookup input out data pointer is NULL");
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
  if (out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = out;
  if (query == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = query;
  if (value == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = value;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)out_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)query_stride);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)value_stride);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)((total_q + 31) >> 5));
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_map_lookup_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_map_lookup_kernel", &_map_lookup_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_map_lookup_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__map_lookup(self, args, num_args, result);
}
