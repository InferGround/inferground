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
static void* _restore_candidate_indices_inplace_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__restore_candidate_indices_inplace(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__restore_candidate_indices_inplace(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_restore_candidate_indices_inplace: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_restore_candidate_indices_inplace: args pointer is NULL");
    return -1;
  }
  int32_t compact_indices_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((compact_indices_handle_type_index == 0) || (compact_indices_handle_type_index == 4)) || (compact_indices_handle_type_index == 7)) || (64 <= compact_indices_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input compact_indices expected pointer or tensor handle");
    return -1;
  }
  int32_t candidate_blocks_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((candidate_blocks_handle_type_index == 0) || (candidate_blocks_handle_type_index == 4)) || (candidate_blocks_handle_type_index == 7)) || (64 <= candidate_blocks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input candidate_blocks expected pointer or tensor handle");
    return -1;
  }
  int32_t output_idx_offset_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((output_idx_offset_handle_type_index == 0) || (output_idx_offset_handle_type_index == 4)) || (output_idx_offset_handle_type_index == 7)) || (64 <= output_idx_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset expected pointer or tensor handle");
    return -1;
  }
  void* compact_indices_handle = ((compact_indices_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* candidate_blocks_handle = ((candidate_blocks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* output_idx_offset_handle = ((output_idx_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool _restore_candidate_indices_inplace_compact_indices_is_null = (compact_indices_handle == NULL);
  if (!(!_restore_candidate_indices_inplace_compact_indices_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_restore_candidate_indices_inplace.compact_indices is expected to have non-NULL pointer");
    return -1;
  }
  bool _restore_candidate_indices_inplace_candidate_blocks_is_null = (candidate_blocks_handle == NULL);
  if (!(!_restore_candidate_indices_inplace_candidate_blocks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_restore_candidate_indices_inplace.candidate_blocks is expected to have non-NULL pointer");
    return -1;
  }
  bool _restore_candidate_indices_inplace_output_idx_offset_is_null = (output_idx_offset_handle == NULL);
  void* _restore_candidate_indices_inplace_compact_indices_shape = (((DLTensor*)compact_indices_handle)[0].shape);
  void* _restore_candidate_indices_inplace_candidate_blocks_shape = (((DLTensor*)candidate_blocks_handle)[0].shape);
  void* condval;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval = (((DLTensor*)output_idx_offset_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _restore_candidate_indices_inplace_output_idx_offset_shape = condval;
  if (!(((((DLTensor*)compact_indices_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input compact_indices ndim mismatch, expected 2", (long long)((((DLTensor*)compact_indices_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_rows requires at least one non-null buffer among: _restore_candidate_indices_inplace.compact_indices, _restore_candidate_indices_inplace.candidate_blocks, _restore_candidate_indices_inplace.output_idx_offset");
    return -1;
  }
  int32_t num_rows = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[0]);
  void* _restore_candidate_indices_inplace_compact_indices_strides = (((DLTensor*)compact_indices_handle)[0].strides);
  int32_t condval_1;
  if ((_restore_candidate_indices_inplace_compact_indices_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_strides)[0]);
  }
  int32_t index_stride = condval_1;
  int32_t dev_id = (((DLTensor*)compact_indices_handle)[0].device.device_id);
  void* compact_indices = (((DLTensor*)compact_indices_handle)[0].data);
  if (!(((((DLTensor*)candidate_blocks_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks ndim mismatch, expected 2", (long long)((((DLTensor*)candidate_blocks_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _restore_candidate_indices_inplace_candidate_blocks_strides = (((DLTensor*)candidate_blocks_handle)[0].strides);
  int32_t condval_2;
  if ((_restore_candidate_indices_inplace_candidate_blocks_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_strides)[0]);
  }
  int32_t candidate_stride = condval_2;
  void* candidate_blocks = (((DLTensor*)candidate_blocks_handle)[0].data);
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || ((((DLTensor*)output_idx_offset_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset ndim mismatch, expected 1");
    return -1;
  }
  void* condval_3;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_3 = (((DLTensor*)output_idx_offset_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__1)));
  }
  void* _restore_candidate_indices_inplace_output_idx_offset_strides = condval_3;
  void* condval_4;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_4 = (((DLTensor*)output_idx_offset_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__2)));
  }
  void* output_idx_offset = condval_4;
  if (!(((((((DLTensor*)compact_indices_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)compact_indices_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)compact_indices_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input compact_indices dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[1]) == 2048))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input compact_indices shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[1])), (long long)(2048));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_restore_candidate_indices_inplace_compact_indices_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_restore_candidate_indices_inplace_compact_indices_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input compact_indices strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)compact_indices_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input compact_indices byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)compact_indices_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)compact_indices_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input compact_indices device_type mismatch, expected cuda", (long long)((((DLTensor*)compact_indices_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(compact_indices == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input compact_indices data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)candidate_blocks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)candidate_blocks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)candidate_blocks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input candidate_blocks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[0]) == ((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[0])), (long long)(((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_restore_candidate_indices_inplace_candidate_blocks_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_restore_candidate_indices_inplace_candidate_blocks_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_candidate_blocks_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)candidate_blocks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)candidate_blocks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_blocks_handle)[0].device.device_id) == (((DLTensor*)compact_indices_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks device_id violates packed ABI constraint", (long long)((((DLTensor*)candidate_blocks_handle)[0].device.device_id)), (long long)((((DLTensor*)compact_indices_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_blocks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _restore_candidate_indices_inplace input candidate_blocks device_type mismatch, expected cuda", (long long)((((DLTensor*)candidate_blocks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(candidate_blocks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input candidate_blocks data pointer is NULL");
    return -1;
  }
  uint8_t condval_9;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_9 = (((DLTensor*)output_idx_offset_handle)[0].dtype.code);
  } else {
    condval_9 = (uint8_t)0;
  }
  uint8_t condval_10;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_10 = (((DLTensor*)output_idx_offset_handle)[0].dtype.bits);
  } else {
    condval_10 = (uint8_t)32;
  }
  uint16_t condval_11;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_11 = (((DLTensor*)output_idx_offset_handle)[0].dtype.lanes);
  } else {
    condval_11 = (uint16_t)1;
  }
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || (((condval_9 == (uint8_t)0) && (condval_10 == (uint8_t)32)) && (condval_11 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_12;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_12 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_output_idx_offset_shape)[0]);
  } else {
    condval_12 = 0;
  }
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || (((int32_t)((int64_t*)_restore_candidate_indices_inplace_compact_indices_shape)[0]) == condval_12)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_13;
  if ((_restore_candidate_indices_inplace_output_idx_offset_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_restore_candidate_indices_inplace_output_idx_offset_strides)[0]);
  }
  if (!(((_restore_candidate_indices_inplace_output_idx_offset_is_null || (condval_13 == 1)) || (num_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_14;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_14 = (((DLTensor*)output_idx_offset_handle)[0].byte_offset);
  } else {
    condval_14 = (uint64_t)0;
  }
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || ((uint64_t)0 == condval_14)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_15 = (((DLTensor*)output_idx_offset_handle)[0].device.device_id);
  } else {
    condval_15 = 0;
  }
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || (condval_15 == (((DLTensor*)compact_indices_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_16;
  if (!_restore_candidate_indices_inplace_output_idx_offset_is_null) {
    condval_16 = (((DLTensor*)output_idx_offset_handle)[0].device.device_type);
  } else {
    condval_16 = 0;
  }
  if (!((_restore_candidate_indices_inplace_output_idx_offset_is_null || (condval_16 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_restore_candidate_indices_inplace_output_idx_offset_is_null || (num_rows == 0)) || !(output_idx_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _restore_candidate_indices_inplace input output_idx_offset data pointer is NULL");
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
  if (!(((index_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: index_stride % 8 == 0", (long long)((index_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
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
  if (compact_indices == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = compact_indices;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)candidate_stride);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)index_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)4);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)4096);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_restore_candidate_indices_inplace_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_restore_candidate_indices_inplace_kernel", &_restore_candidate_indices_inplace_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_restore_candidate_indices_inplace_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__restore_candidate_indices_inplace(self, args, num_args, result);
}
