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
static void* mhc_sinkhorn_fwd_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_sinkhorn_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_sinkhorn_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[8];
  void* stack_ffi_any = stack;
  if (!((num_args == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "mhc_sinkhorn_fwd_cuda: num_args should be 2", (long long)(num_args), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_sinkhorn_fwd_cuda: args pointer is NULL");
    return -1;
  }
  int32_t comb_res_mix_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((comb_res_mix_type_index == 0) || (comb_res_mix_type_index == 4)) || (comb_res_mix_type_index == 7)) || (64 <= comb_res_mix_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix expected pointer or tensor handle");
    return -1;
  }
  int32_t comb_res_mix_out_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((comb_res_mix_out_type_index == 0) || (comb_res_mix_out_type_index == 4)) || (comb_res_mix_out_type_index == 7)) || (64 <= comb_res_mix_out_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out expected pointer or tensor handle");
    return -1;
  }
  void* comb_res_mix = ((comb_res_mix_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* comb_res_mix_out = ((comb_res_mix_out_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  bool mhc_sinkhorn_fwd_cuda_comb_res_mix_is_null = (comb_res_mix == NULL);
  if (!(!mhc_sinkhorn_fwd_cuda_comb_res_mix_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_sinkhorn_fwd_cuda.comb_res_mix is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_sinkhorn_fwd_cuda_comb_res_mix_out_is_null = (comb_res_mix_out == NULL);
  if (!(!mhc_sinkhorn_fwd_cuda_comb_res_mix_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_sinkhorn_fwd_cuda.comb_res_mix_out is expected to have non-NULL pointer");
    return -1;
  }
  void* mhc_sinkhorn_fwd_cuda_comb_res_mix_shape = (((DLTensor*)comb_res_mix)[0].shape);
  void* mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape = (((DLTensor*)comb_res_mix_out)[0].shape);
  if (!(((((DLTensor*)comb_res_mix)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix ndim mismatch, expected 3", (long long)((((DLTensor*)comb_res_mix)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: mhc_sinkhorn_fwd_cuda.comb_res_mix, mhc_sinkhorn_fwd_cuda.comb_res_mix_out");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[0]);
  void* mhc_sinkhorn_fwd_cuda_comb_res_mix_strides = (((DLTensor*)comb_res_mix)[0].strides);
  int32_t dev_id = (((DLTensor*)comb_res_mix)[0].device.device_id);
  void* comb_res_mix_1 = (((DLTensor*)comb_res_mix)[0].data);
  if (!(((((DLTensor*)comb_res_mix_out)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out ndim mismatch, expected 3", (long long)((((DLTensor*)comb_res_mix_out)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides = (((DLTensor*)comb_res_mix_out)[0].strides);
  void* comb_res_mix_out_1 = (((DLTensor*)comb_res_mix_out)[0].data);
  if (!(((((((DLTensor*)comb_res_mix)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)comb_res_mix)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)comb_res_mix)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[2]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[2])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_strides)[2]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix strides[2] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_strides)[1]);
  }
  if (!((condval_2 == 4))) {
    int32_t condval_3;
    if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_strides)[0]);
  }
  if (!(((condval_4 == 16) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)comb_res_mix)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)comb_res_mix)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)comb_res_mix)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix device_type mismatch, expected cuda", (long long)((((DLTensor*)comb_res_mix)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(comb_res_mix_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)comb_res_mix_out)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)comb_res_mix_out)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)comb_res_mix_out)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[0]) == ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[2]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_shape)[2])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides)[2]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out strides[2] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides)[1]);
  }
  if (!((condval_7 == 4))) {
    int32_t condval_8;
    if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)mhc_sinkhorn_fwd_cuda_comb_res_mix_out_strides)[0]);
  }
  if (!(((condval_9 == 16) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)comb_res_mix_out)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)comb_res_mix_out)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)comb_res_mix_out)[0].device.device_id) == (((DLTensor*)comb_res_mix)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out device_id violates packed ABI constraint", (long long)((((DLTensor*)comb_res_mix_out)[0].device.device_id)), (long long)((((DLTensor*)comb_res_mix)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)comb_res_mix_out)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out device_type mismatch, expected cuda", (long long)((((DLTensor*)comb_res_mix_out)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(comb_res_mix_out_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_sinkhorn_fwd_cuda input comb_res_mix_out data pointer is NULL");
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
  if (comb_res_mix_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = comb_res_mix_1;
  if (comb_res_mix_out_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = comb_res_mix_out_1;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)((num_tokens + 7) >> 3));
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
  if (mhc_sinkhorn_fwd_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "mhc_sinkhorn_fwd_cuda_kernel", &mhc_sinkhorn_fwd_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(mhc_sinkhorn_fwd_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 7, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_mhc_sinkhorn_fwd_cuda(self, args, num_args, result);
}
