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
static void* _load_kv_index_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_kv_index(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_kv_index(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[8];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_load_kv_index: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_kv_index: args pointer is NULL");
    return -1;
  }
  int32_t kv_index_offset_len_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((kv_index_offset_len_handle_type_index == 0) || (kv_index_offset_len_handle_type_index == 4)) || (kv_index_offset_len_handle_type_index == 7)) || (64 <= kv_index_offset_len_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index_offset_len expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_index_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((kv_index_handle_type_index == 0) || (kv_index_handle_type_index == 4)) || (kv_index_handle_type_index == 7)) || (64 <= kv_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index expected pointer or tensor handle");
    return -1;
  }
  int32_t flatten_block_tables_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((flatten_block_tables_handle_type_index == 0) || (flatten_block_tables_handle_type_index == 4)) || (flatten_block_tables_handle_type_index == 7)) || (64 <= flatten_block_tables_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables expected pointer or tensor handle");
    return -1;
  }
  void* kv_index_offset_len_handle = ((kv_index_offset_len_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* kv_index_handle = ((kv_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* flatten_block_tables_handle = ((flatten_block_tables_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool _load_kv_index_kv_index_offset_len_is_null = (kv_index_offset_len_handle == NULL);
  if (!(!_load_kv_index_kv_index_offset_len_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_kv_index.kv_index_offset_len is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_kv_index_kv_index_is_null = (kv_index_handle == NULL);
  if (!(!_load_kv_index_kv_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_kv_index.kv_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_kv_index_flatten_block_tables_is_null = (flatten_block_tables_handle == NULL);
  void* _load_kv_index_kv_index_offset_len_shape = (((DLTensor*)kv_index_offset_len_handle)[0].shape);
  void* _load_kv_index_kv_index_shape = (((DLTensor*)kv_index_handle)[0].shape);
  void* condval;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval = (((DLTensor*)flatten_block_tables_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _load_kv_index_flatten_block_tables_shape = condval;
  if (!(((((DLTensor*)kv_index_offset_len_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index_offset_len ndim mismatch, expected 2", (long long)((((DLTensor*)kv_index_offset_len_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n requires at least one non-null buffer among: _load_kv_index.kv_index_offset_len, _load_kv_index.kv_index");
    return -1;
  }
  int32_t n = ((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_shape)[0]);
  void* _load_kv_index_kv_index_offset_len_strides = (((DLTensor*)kv_index_offset_len_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)kv_index_offset_len_handle)[0].device.device_id);
  void* kv_index_offset_len = (((DLTensor*)kv_index_offset_len_handle)[0].data);
  if (!(((((DLTensor*)kv_index_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index ndim mismatch, expected 2", (long long)((((DLTensor*)kv_index_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _load_kv_index_kv_index_strides = (((DLTensor*)kv_index_handle)[0].strides);
  void* kv_index = (((DLTensor*)kv_index_handle)[0].data);
  if (!((_load_kv_index_flatten_block_tables_is_null || ((((DLTensor*)flatten_block_tables_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables ndim mismatch, expected 1");
    return -1;
  }
  int32_t condval_1;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_1 = ((int32_t)((int64_t*)_load_kv_index_flatten_block_tables_shape)[0]);
  } else {
    condval_1 = 0;
  }
  int32_t num_blocks = condval_1;
  void* condval_2;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_2 = (((DLTensor*)flatten_block_tables_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__1)));
  }
  void* _load_kv_index_flatten_block_tables_strides = condval_2;
  void* condval_3;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_3 = (((DLTensor*)flatten_block_tables_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__2)));
  }
  void* flatten_block_tables = condval_3;
  if (!(((((((DLTensor*)kv_index_offset_len_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_offset_len_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_offset_len_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index_offset_len dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index_offset_len shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_load_kv_index_kv_index_offset_len_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_load_kv_index_kv_index_offset_len_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index_offset_len strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_load_kv_index_kv_index_offset_len_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_strides)[0]);
  }
  if (!(((condval_6 == 2) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index_offset_len strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_index_offset_len_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index_offset_len byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_index_offset_len_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_offset_len_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index_offset_len device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_index_offset_len_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(kv_index_offset_len == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index_offset_len data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_shape)[0]) == ((int32_t)((int64_t*)_load_kv_index_kv_index_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_kv_index_kv_index_offset_len_shape)[0])), (long long)(((int32_t)((int64_t*)_load_kv_index_kv_index_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_kv_index_kv_index_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_kv_index_kv_index_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_load_kv_index_kv_index_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_load_kv_index_kv_index_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_load_kv_index_kv_index_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_load_kv_index_kv_index_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_load_kv_index_kv_index_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_load_kv_index_kv_index_strides)[0]);
  }
  if (!(((condval_9 == 1024) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_handle)[0].device.device_id) == (((DLTensor*)kv_index_offset_len_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_index_handle)[0].device.device_id)), (long long)((((DLTensor*)kv_index_offset_len_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_kv_index input kv_index device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(kv_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input kv_index data pointer is NULL");
    return -1;
  }
  uint8_t condval_10;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_10 = (((DLTensor*)flatten_block_tables_handle)[0].dtype.code);
  } else {
    condval_10 = (uint8_t)0;
  }
  uint8_t condval_11;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_11 = (((DLTensor*)flatten_block_tables_handle)[0].dtype.bits);
  } else {
    condval_11 = (uint8_t)32;
  }
  uint16_t condval_12;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_12 = (((DLTensor*)flatten_block_tables_handle)[0].dtype.lanes);
  } else {
    condval_12 = (uint16_t)1;
  }
  if (!((_load_kv_index_flatten_block_tables_is_null || (((condval_10 == (uint8_t)0) && (condval_11 == (uint8_t)32)) && (condval_12 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_13;
  if ((_load_kv_index_flatten_block_tables_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_load_kv_index_flatten_block_tables_strides)[0]);
  }
  if (!(((_load_kv_index_flatten_block_tables_is_null || (condval_13 == 1)) || (num_blocks == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_14;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_14 = (((DLTensor*)flatten_block_tables_handle)[0].byte_offset);
  } else {
    condval_14 = (uint64_t)0;
  }
  if (!((_load_kv_index_flatten_block_tables_is_null || ((uint64_t)0 == condval_14)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_15 = (((DLTensor*)flatten_block_tables_handle)[0].device.device_id);
  } else {
    condval_15 = 0;
  }
  if (!((_load_kv_index_flatten_block_tables_is_null || (condval_15 == (((DLTensor*)kv_index_offset_len_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_16;
  if (!_load_kv_index_flatten_block_tables_is_null) {
    condval_16 = (((DLTensor*)flatten_block_tables_handle)[0].device.device_type);
  } else {
    condval_16 = 0;
  }
  if (!((_load_kv_index_flatten_block_tables_is_null || (condval_16 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_load_kv_index_flatten_block_tables_is_null || (num_blocks == 0)) || !(flatten_block_tables == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_kv_index input flatten_block_tables data pointer is NULL");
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
  if (kv_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = kv_index;
  if (kv_index_offset_len == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv_index_offset_len;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = (int64_t)0;
  if (_load_kv_index_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_load_kv_index_kernel", &_load_kv_index_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_load_kv_index_kernel_packed, (TVMFFIAny*) stack_ffi_any, 7, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__load_kv_index(self, args, num_args, result);
}
