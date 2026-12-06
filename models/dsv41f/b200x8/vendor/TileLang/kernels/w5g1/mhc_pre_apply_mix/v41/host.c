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
static void* mhc_pre_apply_mix_fwd_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_pre_apply_mix_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_pre_apply_mix_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[10];
  void* stack_ffi_any = stack;
  if (!((num_args == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "mhc_pre_apply_mix_fwd_cuda: num_args should be 3", (long long)(num_args), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_apply_mix_fwd_cuda: args pointer is NULL");
    return -1;
  }
  int32_t x_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x_type_index == 0) || (x_type_index == 4)) || (x_type_index == 7)) || (64 <= x_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input x expected pointer or tensor handle");
    return -1;
  }
  int32_t mix_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((mix_type_index == 0) || (mix_type_index == 4)) || (mix_type_index == 7)) || (64 <= mix_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input mix expected pointer or tensor handle");
    return -1;
  }
  int32_t o_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((o_type_index == 0) || (o_type_index == 4)) || (o_type_index == 7)) || (64 <= o_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input o expected pointer or tensor handle");
    return -1;
  }
  void* x = ((x_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* mix = ((mix_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* o = ((o_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  bool mhc_pre_apply_mix_fwd_cuda_x_is_null = (x == NULL);
  if (!(!mhc_pre_apply_mix_fwd_cuda_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_apply_mix_fwd_cuda.x is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_apply_mix_fwd_cuda_mix_is_null = (mix == NULL);
  if (!(!mhc_pre_apply_mix_fwd_cuda_mix_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_apply_mix_fwd_cuda.mix is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_apply_mix_fwd_cuda_o_is_null = (o == NULL);
  if (!(!mhc_pre_apply_mix_fwd_cuda_o_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_apply_mix_fwd_cuda.o is expected to have non-NULL pointer");
    return -1;
  }
  void* mhc_pre_apply_mix_fwd_cuda_x_shape = (((DLTensor*)x)[0].shape);
  void* mhc_pre_apply_mix_fwd_cuda_mix_shape = (((DLTensor*)mix)[0].shape);
  void* mhc_pre_apply_mix_fwd_cuda_o_shape = (((DLTensor*)o)[0].shape);
  if (!(((((DLTensor*)x)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x ndim mismatch, expected 3", (long long)((((DLTensor*)x)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n requires at least one non-null buffer among: mhc_pre_apply_mix_fwd_cuda.x, mhc_pre_apply_mix_fwd_cuda.mix, mhc_pre_apply_mix_fwd_cuda.o");
    return -1;
  }
  int32_t n = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[0]);
  void* mhc_pre_apply_mix_fwd_cuda_x_strides = (((DLTensor*)x)[0].strides);
  int32_t dev_id = (((DLTensor*)x)[0].device.device_id);
  void* x_1 = (((DLTensor*)x)[0].data);
  if (!(((((DLTensor*)mix)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix ndim mismatch, expected 2", (long long)((((DLTensor*)mix)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_apply_mix_fwd_cuda_mix_strides = (((DLTensor*)mix)[0].strides);
  void* mix_1 = (((DLTensor*)mix)[0].data);
  if (!(((((DLTensor*)o)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o ndim mismatch, expected 2", (long long)((((DLTensor*)o)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_apply_mix_fwd_cuda_o_strides = (((DLTensor*)o)[0].strides);
  void* o_1 = (((DLTensor*)o)[0].data);
  if (!(((((((DLTensor*)x)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[2]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[2])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((mhc_pre_apply_mix_fwd_cuda_x_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_strides)[2]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((mhc_pre_apply_mix_fwd_cuda_x_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x strides[2] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((mhc_pre_apply_mix_fwd_cuda_x_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_strides)[1]);
  }
  if (!((condval_2 == 5120))) {
    int32_t condval_3;
    if ((mhc_pre_apply_mix_fwd_cuda_x_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((mhc_pre_apply_mix_fwd_cuda_x_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_strides)[0]);
  }
  if (!(((condval_4 == 20480) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input x strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(x_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input x data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mix)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)mix)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mix)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input mix dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[0]) == ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((mhc_pre_apply_mix_fwd_cuda_mix_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((mhc_pre_apply_mix_fwd_cuda_mix_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((mhc_pre_apply_mix_fwd_cuda_mix_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_mix_strides)[0]);
  }
  if (!(((condval_7 == 4) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input mix strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mix)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mix)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mix)[0].device.device_id) == (((DLTensor*)x)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix device_id violates packed ABI constraint", (long long)((((DLTensor*)mix)[0].device.device_id)), (long long)((((DLTensor*)x)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mix)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input mix device_type mismatch, expected cuda", (long long)((((DLTensor*)mix)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(mix_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input mix data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)o)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)o)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)o)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input o dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[0]) == ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_x_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_shape)[1]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_shape)[1])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((mhc_pre_apply_mix_fwd_cuda_o_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_strides)[1]);
  }
  if (!((condval_8 == 1))) {
    int32_t condval_9;
    if ((mhc_pre_apply_mix_fwd_cuda_o_strides == NULL)) {
      condval_9 = 1;
    } else {
      condval_9 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o strides[1] violates packed ABI constraint", (long long)(condval_9), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((mhc_pre_apply_mix_fwd_cuda_o_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)mhc_pre_apply_mix_fwd_cuda_o_strides)[0]);
  }
  if (!(((condval_10 == 5120) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input o strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)o)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)o)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)o)[0].device.device_id) == (((DLTensor*)x)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o device_id violates packed ABI constraint", (long long)((((DLTensor*)o)[0].device.device_id)), (long long)((((DLTensor*)x)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)o)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_apply_mix_fwd_cuda input o device_type mismatch, expected cuda", (long long)((((DLTensor*)o)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(o_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_apply_mix_fwd_cuda input o data pointer is NULL");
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
  if (mix_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = mix_1;
  if (o_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = o_1;
  if (x_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = x_1;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)(n * 5));
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)64);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)8192);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (mhc_pre_apply_mix_fwd_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "mhc_pre_apply_mix_fwd_cuda_kernel", &mhc_pre_apply_mix_fwd_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(mhc_pre_apply_mix_fwd_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_mhc_pre_apply_mix_fwd_cuda(self, args, num_args, result);
}
