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
static void* _random_sampling_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__random_sampling(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__random_sampling(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_random_sampling: num_args should be 4", (long long)(num_args), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_random_sampling: args pointer is NULL");
    return -1;
  }
  int32_t probs_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((probs_handle_type_index == 0) || (probs_handle_type_index == 4)) || (probs_handle_type_index == 7)) || (64 <= probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input probs expected pointer or tensor handle");
    return -1;
  }
  int32_t seq_seeds_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((seq_seeds_handle_type_index == 0) || (seq_seeds_handle_type_index == 4)) || (seq_seeds_handle_type_index == 7)) || (64 <= seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t sample_positions_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((sample_positions_handle_type_index == 0) || (sample_positions_handle_type_index == 4)) || (sample_positions_handle_type_index == 7)) || (64 <= sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t out_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((out_handle_type_index == 0) || (out_handle_type_index == 4)) || (out_handle_type_index == 7)) || (64 <= out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input out expected pointer or tensor handle");
    return -1;
  }
  void* probs_handle = ((probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* seq_seeds_handle = ((seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* sample_positions_handle = ((sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* out_handle = ((out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  bool _random_sampling_probs_is_null = (probs_handle == NULL);
  if (!(!_random_sampling_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_random_sampling.probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _random_sampling_seq_seeds_is_null = (seq_seeds_handle == NULL);
  if (!(!_random_sampling_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_random_sampling.seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _random_sampling_sample_positions_is_null = (sample_positions_handle == NULL);
  if (!(!_random_sampling_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_random_sampling.sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _random_sampling_out_is_null = (out_handle == NULL);
  if (!(!_random_sampling_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_random_sampling.out is expected to have non-NULL pointer");
    return -1;
  }
  void* _random_sampling_probs_shape = (((DLTensor*)probs_handle)[0].shape);
  void* _random_sampling_seq_seeds_shape = (((DLTensor*)seq_seeds_handle)[0].shape);
  void* _random_sampling_sample_positions_shape = (((DLTensor*)sample_positions_handle)[0].shape);
  void* _random_sampling_out_shape = (((DLTensor*)out_handle)[0].shape);
  if (!(((((DLTensor*)probs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input probs ndim mismatch, expected 2", (long long)((((DLTensor*)probs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: _random_sampling.probs, _random_sampling.seq_seeds, _random_sampling.sample_positions, _random_sampling.out");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)_random_sampling_probs_shape)[0]);
  void* _random_sampling_probs_strides = (((DLTensor*)probs_handle)[0].strides);
  int32_t condval;
  if ((_random_sampling_probs_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_random_sampling_probs_strides)[0]);
  }
  int32_t probs_stride = condval;
  int32_t dev_id = (((DLTensor*)probs_handle)[0].device.device_id);
  void* probs = (((DLTensor*)probs_handle)[0].data);
  if (!(((((DLTensor*)seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _random_sampling_seq_seeds_strides = (((DLTensor*)seq_seeds_handle)[0].strides);
  void* seq_seeds = (((DLTensor*)seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _random_sampling_sample_positions_strides = (((DLTensor*)sample_positions_handle)[0].strides);
  void* sample_positions = (((DLTensor*)sample_positions_handle)[0].data);
  if (!(((((DLTensor*)out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input out ndim mismatch, expected 1", (long long)((((DLTensor*)out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _random_sampling_out_strides = (((DLTensor*)out_handle)[0].strides);
  void* out = (((DLTensor*)out_handle)[0].data);
  if (!(((((((DLTensor*)probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_random_sampling_probs_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input probs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_random_sampling_probs_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_random_sampling_probs_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_random_sampling_probs_strides)[1]);
  }
  if (!((condval_1 == 1))) {
    int32_t condval_2;
    if ((_random_sampling_probs_strides == NULL)) {
      condval_2 = 1;
    } else {
      condval_2 = ((int32_t)((int64_t*)_random_sampling_probs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input probs strides[1] violates packed ABI constraint", (long long)(condval_2), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input probs device_type mismatch, expected cuda", (long long)((((DLTensor*)probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_random_sampling_probs_shape)[0]) == ((int32_t)((int64_t*)_random_sampling_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_random_sampling_probs_shape)[0])), (long long)(((int32_t)((int64_t*)_random_sampling_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_random_sampling_seq_seeds_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_random_sampling_seq_seeds_strides)[0]);
  }
  if (!(((condval_3 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_id) == (((DLTensor*)probs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)probs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input seq_seeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_random_sampling_probs_shape)[0]) == ((int32_t)((int64_t*)_random_sampling_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_random_sampling_probs_shape)[0])), (long long)(((int32_t)((int64_t*)_random_sampling_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_random_sampling_sample_positions_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_random_sampling_sample_positions_strides)[0]);
  }
  if (!(((condval_4 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_id) == (((DLTensor*)probs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)probs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_random_sampling_probs_shape)[0]) == ((int32_t)((int64_t*)_random_sampling_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_random_sampling_probs_shape)[0])), (long long)(((int32_t)((int64_t*)_random_sampling_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_random_sampling_out_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_random_sampling_out_strides)[0]);
  }
  if (!(((condval_5 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_id) == (((DLTensor*)probs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input out device_id violates packed ABI constraint", (long long)((((DLTensor*)out_handle)[0].device.device_id)), (long long)((((DLTensor*)probs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _random_sampling input out device_type mismatch, expected cuda", (long long)((((DLTensor*)out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _random_sampling input out data pointer is NULL");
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
  if (!(((probs_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((probs_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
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
  if (probs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = probs;
  if (sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = sample_positions;
  if (seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = seq_seeds;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)probs_stride);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_tokens);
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
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)16448);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_random_sampling_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_random_sampling_kernel", &_random_sampling_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_random_sampling_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__random_sampling(self, args, num_args, result);
}
