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
static void* _load_state_to_cache_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_state_to_cache(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_state_to_cache(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[13];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_load_state_to_cache: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_state_to_cache: args pointer is NULL");
    return -1;
  }
  int32_t state_tensor_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((state_tensor_handle_type_index == 0) || (state_tensor_handle_type_index == 4)) || (state_tensor_handle_type_index == 7)) || (64 <= state_tensor_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_tensor expected pointer or tensor handle");
    return -1;
  }
  int32_t state_cache_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((state_cache_handle_type_index == 0) || (state_cache_handle_type_index == 4)) || (state_cache_handle_type_index == 7)) || (64 <= state_cache_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_cache expected pointer or tensor handle");
    return -1;
  }
  int32_t last_hit_position_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((last_hit_position_type_index == 1) || (last_hit_position_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache scalar last_hit_position expected integer");
    return -1;
  }
  void* state_tensor_handle = ((state_tensor_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* state_cache_handle = ((state_cache_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  int32_t last_hit_position = ((int32_t)(((TVMFFIAny*)args)[2].v_int64));
  bool _load_state_to_cache_state_tensor_is_null = (state_tensor_handle == NULL);
  if (!(!_load_state_to_cache_state_tensor_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_state_to_cache.state_tensor is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_state_to_cache_state_cache_is_null = (state_cache_handle == NULL);
  if (!(!_load_state_to_cache_state_cache_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_state_to_cache.state_cache is expected to have non-NULL pointer");
    return -1;
  }
  void* _load_state_to_cache_state_tensor_shape = (((DLTensor*)state_tensor_handle)[0].shape);
  void* _load_state_to_cache_state_cache_shape = (((DLTensor*)state_cache_handle)[0].shape);
  if (!(((((DLTensor*)state_tensor_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor ndim mismatch, expected 3", (long long)((((DLTensor*)state_tensor_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _load_state_to_cache_state_tensor_strides = (((DLTensor*)state_tensor_handle)[0].strides);
  int32_t condval;
  if ((_load_state_to_cache_state_tensor_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_load_state_to_cache_state_tensor_strides)[1]);
  }
  int32_t tensor_token_stride = condval;
  int32_t condval_1;
  if ((_load_state_to_cache_state_tensor_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_load_state_to_cache_state_tensor_strides)[0]);
  }
  int32_t tensor_layer_stride = condval_1;
  int32_t dev_id = (((DLTensor*)state_tensor_handle)[0].device.device_id);
  void* state_tensor = (((DLTensor*)state_tensor_handle)[0].data);
  if (!(((((DLTensor*)state_cache_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache ndim mismatch, expected 3", (long long)((((DLTensor*)state_cache_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _load_state_to_cache_state_cache_strides = (((DLTensor*)state_cache_handle)[0].strides);
  int32_t condval_2;
  if ((_load_state_to_cache_state_cache_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_load_state_to_cache_state_cache_strides)[1]);
  }
  int32_t cache_token_stride = condval_2;
  int32_t condval_3;
  if ((_load_state_to_cache_state_cache_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_load_state_to_cache_state_cache_strides)[0]);
  }
  int32_t cache_layer_stride = condval_3;
  void* state_cache = (((DLTensor*)state_cache_handle)[0].data);
  if (!(((((((DLTensor*)state_tensor_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)state_tensor_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)state_tensor_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_tensor dtype mismatch, expected uint8");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[0]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[0])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[1]) == 256))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[1])), (long long)(256));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[2]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_tensor_shape)[2])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_load_state_to_cache_state_tensor_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_load_state_to_cache_state_tensor_strides)[2]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_load_state_to_cache_state_tensor_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_load_state_to_cache_state_tensor_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor strides[2] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_tensor_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_tensor_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_tensor_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_tensor device_type mismatch, expected cuda", (long long)((((DLTensor*)state_tensor_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(state_tensor == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_tensor data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)state_cache_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)state_cache_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)state_cache_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_cache dtype mismatch, expected uint8");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[0]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[0])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[2]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_state_to_cache_state_cache_shape)[2])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_load_state_to_cache_state_cache_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_load_state_to_cache_state_cache_strides)[2]);
  }
  if (!((condval_6 == 1))) {
    int32_t condval_7;
    if ((_load_state_to_cache_state_cache_strides == NULL)) {
      condval_7 = 1;
    } else {
      condval_7 = ((int32_t)((int64_t*)_load_state_to_cache_state_cache_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache strides[2] violates packed ABI constraint", (long long)(condval_7), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_cache_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_cache_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_cache_handle)[0].device.device_id) == (((DLTensor*)state_tensor_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache device_id violates packed ABI constraint", (long long)((((DLTensor*)state_cache_handle)[0].device.device_id)), (long long)((((DLTensor*)state_tensor_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_cache_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_state_to_cache input state_cache device_type mismatch, expected cuda", (long long)((((DLTensor*)state_cache_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(state_cache == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_state_to_cache input state_cache data pointer is NULL");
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
  if (!(((cache_layer_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: cache_layer_stride % 8 == 0", (long long)((cache_layer_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((cache_token_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: cache_token_stride % 8 == 0", (long long)((cache_token_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((tensor_layer_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: tensor_layer_stride % 8 == 0", (long long)((tensor_layer_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((tensor_token_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: tensor_token_stride % 8 == 0", (long long)((tensor_token_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (state_cache == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = state_cache;
  if (state_tensor == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = state_tensor;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)cache_layer_stride);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)cache_token_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)last_hit_position);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)tensor_layer_stride);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)tensor_token_stride);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)16);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = (int64_t)0;
  if (_load_state_to_cache_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_load_state_to_cache_kernel", &_load_state_to_cache_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_load_state_to_cache_kernel_packed, (TVMFFIAny*) stack_ffi_any, 12, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__load_state_to_cache(self, args, num_args, result);
}
