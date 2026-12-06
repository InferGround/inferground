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
static void* _rope_kernel_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__rope_kernel(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__rope_kernel(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[11];
  void* stack_ffi_any = stack;
  if (!((num_args == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_rope_kernel: num_args should be 4", (long long)(num_args), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rope_kernel: args pointer is NULL");
    return -1;
  }
  int32_t x_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x_handle_type_index == 0) || (x_handle_type_index == 4)) || (x_handle_type_index == 7)) || (64 <= x_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input x expected pointer or tensor handle");
    return -1;
  }
  int32_t cos_sin_cache_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((cos_sin_cache_handle_type_index == 0) || (cos_sin_cache_handle_type_index == 4)) || (cos_sin_cache_handle_type_index == 7)) || (64 <= cos_sin_cache_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input cos_sin_cache expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((positions_handle_type_index == 0) || (positions_handle_type_index == 4)) || (positions_handle_type_index == 7)) || (64 <= positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlen_offsets_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((seqlen_offsets_type_index == 1) || (seqlen_offsets_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel scalar seqlen_offsets expected integer");
    return -1;
  }
  void* x_handle = ((x_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* cos_sin_cache_handle = ((cos_sin_cache_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* positions_handle = ((positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  int32_t seqlen_offsets = ((int32_t)(((TVMFFIAny*)args)[3].v_int64));
  bool _rope_kernel_x_is_null = (x_handle == NULL);
  if (!(!_rope_kernel_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rope_kernel.x is expected to have non-NULL pointer");
    return -1;
  }
  bool _rope_kernel_cos_sin_cache_is_null = (cos_sin_cache_handle == NULL);
  if (!(!_rope_kernel_cos_sin_cache_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_rope_kernel.cos_sin_cache is expected to have non-NULL pointer");
    return -1;
  }
  bool _rope_kernel_positions_is_null = (positions_handle == NULL);
  void* _rope_kernel_x_shape = (((DLTensor*)x_handle)[0].shape);
  void* _rope_kernel_cos_sin_cache_shape = (((DLTensor*)cos_sin_cache_handle)[0].shape);
  void* condval;
  if (!_rope_kernel_positions_is_null) {
    condval = (((DLTensor*)positions_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _rope_kernel_positions_shape = condval;
  if (!(((((DLTensor*)x_handle)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x ndim mismatch, expected 4", (long long)((((DLTensor*)x_handle)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t batch = ((int32_t)((int64_t*)_rope_kernel_x_shape)[0]);
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable seqlen requires at least one non-null buffer among: _rope_kernel.x, _rope_kernel.positions");
    return -1;
  }
  int32_t seqlen = ((int32_t)((int64_t*)_rope_kernel_x_shape)[1]);
  void* _rope_kernel_x_strides = (((DLTensor*)x_handle)[0].strides);
  int32_t condval_1;
  if ((_rope_kernel_x_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[0]);
  }
  int32_t x_stride_b = condval_1;
  int32_t dev_id = (((DLTensor*)x_handle)[0].device.device_id);
  void* x = (((DLTensor*)x_handle)[0].data);
  if (!(((((DLTensor*)cos_sin_cache_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache ndim mismatch, expected 2", (long long)((((DLTensor*)cos_sin_cache_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t seqlen_ro = ((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_shape)[0]);
  void* _rope_kernel_cos_sin_cache_strides = (((DLTensor*)cos_sin_cache_handle)[0].strides);
  void* cos_sin_cache = (((DLTensor*)cos_sin_cache_handle)[0].data);
  if (!((_rope_kernel_positions_is_null || ((((DLTensor*)positions_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions ndim mismatch, expected 2");
    return -1;
  }
  void* condval_2;
  if (!_rope_kernel_positions_is_null) {
    condval_2 = (((DLTensor*)positions_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__1)));
  }
  void* _rope_kernel_positions_strides = condval_2;
  int32_t condval_3;
  if ((_rope_kernel_positions_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_rope_kernel_positions_strides)[0]);
  }
  int32_t positions_stride_b = condval_3;
  void* condval_4;
  if (!_rope_kernel_positions_is_null) {
    condval_4 = (((DLTensor*)positions_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__2)));
  }
  void* positions = condval_4;
  if (!(((((((DLTensor*)x_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rope_kernel_x_shape)[2]) == 16))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rope_kernel_x_shape)[2])), (long long)(16));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rope_kernel_x_shape)[3]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rope_kernel_x_shape)[3])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_rope_kernel_x_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[3]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_rope_kernel_x_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x strides[3] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_rope_kernel_x_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[2]);
  }
  if (!((condval_7 == 64))) {
    int32_t condval_8;
    if ((_rope_kernel_x_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x strides[2] violates packed ABI constraint", (long long)(condval_8), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_rope_kernel_x_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_rope_kernel_x_strides)[1]);
  }
  if (!(((condval_9 == 1024) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input x strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(x == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input x data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cos_sin_cache_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)cos_sin_cache_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cos_sin_cache_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input cos_sin_cache dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_rope_kernel_cos_sin_cache_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_strides)[1]);
  }
  if (!((condval_10 == 1))) {
    int32_t condval_11;
    if ((_rope_kernel_cos_sin_cache_strides == NULL)) {
      condval_11 = 1;
    } else {
      condval_11 = ((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache strides[1] violates packed ABI constraint", (long long)(condval_11), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_rope_kernel_cos_sin_cache_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_rope_kernel_cos_sin_cache_strides)[0]);
  }
  if (!(((condval_12 == 64) || (seqlen_ro == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input cos_sin_cache strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cos_sin_cache_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cos_sin_cache_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cos_sin_cache_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache device_id violates packed ABI constraint", (long long)((((DLTensor*)cos_sin_cache_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cos_sin_cache_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _rope_kernel input cos_sin_cache device_type mismatch, expected cuda", (long long)((((DLTensor*)cos_sin_cache_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((seqlen_ro == 0) || !(cos_sin_cache == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input cos_sin_cache data pointer is NULL");
    return -1;
  }
  uint8_t condval_13;
  if (!_rope_kernel_positions_is_null) {
    condval_13 = (((DLTensor*)positions_handle)[0].dtype.code);
  } else {
    condval_13 = (uint8_t)0;
  }
  uint8_t condval_14;
  if (!_rope_kernel_positions_is_null) {
    condval_14 = (((DLTensor*)positions_handle)[0].dtype.bits);
  } else {
    condval_14 = (uint8_t)32;
  }
  uint16_t condval_15;
  if (!_rope_kernel_positions_is_null) {
    condval_15 = (((DLTensor*)positions_handle)[0].dtype.lanes);
  } else {
    condval_15 = (uint16_t)1;
  }
  if (!((_rope_kernel_positions_is_null || (((condval_13 == (uint8_t)0) && (condval_14 == (uint8_t)32)) && (condval_15 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_16;
  if (!_rope_kernel_positions_is_null) {
    condval_16 = ((int32_t)((int64_t*)_rope_kernel_positions_shape)[0]);
  } else {
    condval_16 = 0;
  }
  if (!((_rope_kernel_positions_is_null || (((int32_t)((int64_t*)_rope_kernel_x_shape)[0]) == condval_16)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_17;
  if (!_rope_kernel_positions_is_null) {
    condval_17 = ((int32_t)((int64_t*)_rope_kernel_positions_shape)[1]);
  } else {
    condval_17 = 0;
  }
  if (!((_rope_kernel_positions_is_null || (((int32_t)((int64_t*)_rope_kernel_x_shape)[1]) == condval_17)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_18;
  if ((_rope_kernel_positions_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_rope_kernel_positions_strides)[1]);
  }
  if (!(((_rope_kernel_positions_is_null || (condval_18 == 1)) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions strides[1] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_19;
  if (!_rope_kernel_positions_is_null) {
    condval_19 = (((DLTensor*)positions_handle)[0].byte_offset);
  } else {
    condval_19 = (uint64_t)0;
  }
  if (!((_rope_kernel_positions_is_null || ((uint64_t)0 == condval_19)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_20;
  if (!_rope_kernel_positions_is_null) {
    condval_20 = (((DLTensor*)positions_handle)[0].device.device_id);
  } else {
    condval_20 = 0;
  }
  if (!((_rope_kernel_positions_is_null || (condval_20 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_21;
  if (!_rope_kernel_positions_is_null) {
    condval_21 = (((DLTensor*)positions_handle)[0].device.device_type);
  } else {
    condval_21 = 0;
  }
  if (!((_rope_kernel_positions_is_null || (condval_21 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions device_type mismatch, expected cuda");
    return -1;
  }
  if (!((((_rope_kernel_positions_is_null || (batch == 0)) || (seqlen == 0)) || !(positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _rope_kernel input positions data pointer is NULL");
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
  if (cos_sin_cache == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cos_sin_cache;
  if (x == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = x;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)seqlen);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)seqlen_offsets);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)seqlen_ro);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)seqlen);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)0;
  if (_rope_kernel_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_rope_kernel_kernel", &_rope_kernel_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_rope_kernel_kernel_packed, (TVMFFIAny*) stack_ffi_any, 10, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__rope_kernel(self, args, num_args, result);
}
