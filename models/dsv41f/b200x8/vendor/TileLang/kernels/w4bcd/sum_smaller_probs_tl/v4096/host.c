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
static void* _sum_smaller_probs_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__sum_smaller_probs(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__sum_smaller_probs(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[11];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_sum_smaller_probs: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_sum_smaller_probs: args pointer is NULL");
    return -1;
  }
  int32_t logprobs_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((logprobs_handle_type_index == 0) || (logprobs_handle_type_index == 4)) || (logprobs_handle_type_index == 7)) || (64 <= logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t sample_results_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((sample_results_handle_type_index == 0) || (sample_results_handle_type_index == 4)) || (sample_results_handle_type_index == 7)) || (64 <= sample_results_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input sample_results expected pointer or tensor handle");
    return -1;
  }
  int32_t output_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((output_handle_type_index == 0) || (output_handle_type_index == 4)) || (output_handle_type_index == 7)) || (64 <= output_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input output expected pointer or tensor handle");
    return -1;
  }
  void* logprobs_handle = ((logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* sample_results_handle = ((sample_results_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* output_handle = ((output_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool _sum_smaller_probs_logprobs_is_null = (logprobs_handle == NULL);
  if (!(!_sum_smaller_probs_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_sum_smaller_probs.logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _sum_smaller_probs_sample_results_is_null = (sample_results_handle == NULL);
  if (!(!_sum_smaller_probs_sample_results_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_sum_smaller_probs.sample_results is expected to have non-NULL pointer");
    return -1;
  }
  bool _sum_smaller_probs_output_is_null = (output_handle == NULL);
  if (!(!_sum_smaller_probs_output_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_sum_smaller_probs.output is expected to have non-NULL pointer");
    return -1;
  }
  void* _sum_smaller_probs_logprobs_shape = (((DLTensor*)logprobs_handle)[0].shape);
  void* _sum_smaller_probs_sample_results_shape = (((DLTensor*)sample_results_handle)[0].shape);
  void* _sum_smaller_probs_output_shape = (((DLTensor*)output_handle)[0].shape);
  if (!(((((DLTensor*)logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: _sum_smaller_probs.logprobs, _sum_smaller_probs.sample_results, _sum_smaller_probs.output");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[0]);
  void* _sum_smaller_probs_logprobs_strides = (((DLTensor*)logprobs_handle)[0].strides);
  int32_t condval;
  if ((_sum_smaller_probs_logprobs_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_sum_smaller_probs_logprobs_strides)[0]);
  }
  int32_t logprobs_stride = condval;
  int32_t dev_id = (((DLTensor*)logprobs_handle)[0].device.device_id);
  void* logprobs = (((DLTensor*)logprobs_handle)[0].data);
  if (!(((((DLTensor*)sample_results_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input sample_results ndim mismatch, expected 1", (long long)((((DLTensor*)sample_results_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _sum_smaller_probs_sample_results_strides = (((DLTensor*)sample_results_handle)[0].strides);
  void* sample_results = (((DLTensor*)sample_results_handle)[0].data);
  if (!(((((DLTensor*)output_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input output ndim mismatch, expected 1", (long long)((((DLTensor*)output_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _sum_smaller_probs_output_strides = (((DLTensor*)output_handle)[0].strides);
  void* output = (((DLTensor*)output_handle)[0].data);
  if (!(((((((DLTensor*)logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_sum_smaller_probs_logprobs_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_sum_smaller_probs_logprobs_strides)[1]);
  }
  if (!((condval_1 == 1))) {
    int32_t condval_2;
    if ((_sum_smaller_probs_logprobs_strides == NULL)) {
      condval_2 = 1;
    } else {
      condval_2 = ((int32_t)((int64_t*)_sum_smaller_probs_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input logprobs strides[1] violates packed ABI constraint", (long long)(condval_2), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sample_results_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sample_results_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sample_results_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input sample_results dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[0]) == ((int32_t)((int64_t*)_sum_smaller_probs_sample_results_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input sample_results shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[0])), (long long)(((int32_t)((int64_t*)_sum_smaller_probs_sample_results_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_sum_smaller_probs_sample_results_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_sum_smaller_probs_sample_results_strides)[0]);
  }
  if (!(((condval_3 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input sample_results strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sample_results_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input sample_results byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sample_results_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_results_handle)[0].device.device_id) == (((DLTensor*)logprobs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input sample_results device_id violates packed ABI constraint", (long long)((((DLTensor*)sample_results_handle)[0].device.device_id)), (long long)((((DLTensor*)logprobs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_results_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input sample_results device_type mismatch, expected cuda", (long long)((((DLTensor*)sample_results_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(sample_results == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input sample_results data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)output_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)output_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)output_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input output dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[0]) == ((int32_t)((int64_t*)_sum_smaller_probs_output_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input output shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_sum_smaller_probs_logprobs_shape)[0])), (long long)(((int32_t)((int64_t*)_sum_smaller_probs_output_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_sum_smaller_probs_output_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_sum_smaller_probs_output_strides)[0]);
  }
  if (!(((condval_4 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input output strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)output_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input output byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)output_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)output_handle)[0].device.device_id) == (((DLTensor*)logprobs_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input output device_id violates packed ABI constraint", (long long)((((DLTensor*)output_handle)[0].device.device_id)), (long long)((((DLTensor*)logprobs_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)output_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _sum_smaller_probs input output device_type mismatch, expected cuda", (long long)((((DLTensor*)output_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(output == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _sum_smaller_probs input output data pointer is NULL");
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
  if (!(((logprobs_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: logprobs_stride % 8 == 0", (long long)((logprobs_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = logprobs;
  if (output == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = output;
  if (sample_results == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = sample_results;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)logprobs_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)512);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)2048);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)0;
  if (_sum_smaller_probs_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_sum_smaller_probs_kernel", &_sum_smaller_probs_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_sum_smaller_probs_kernel_packed, (TVMFFIAny*) stack_ffi_any, 10, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__sum_smaller_probs(self, args, num_args, result);
}
