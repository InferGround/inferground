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
static void* mhc_pre_split_mixes_fwd_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_pre_split_mixes_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_mhc_pre_split_mixes_fwd_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 6))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "mhc_pre_split_mixes_fwd_cuda: num_args should be 6", (long long)(num_args), (long long)(6));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda: args pointer is NULL");
    return -1;
  }
  int32_t input_mixes_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((input_mixes_type_index == 0) || (input_mixes_type_index == 4)) || (input_mixes_type_index == 7)) || (64 <= input_mixes_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes expected pointer or tensor handle");
    return -1;
  }
  int32_t mhc_scale_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((mhc_scale_type_index == 0) || (mhc_scale_type_index == 4)) || (mhc_scale_type_index == 7)) || (64 <= mhc_scale_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale expected pointer or tensor handle");
    return -1;
  }
  int32_t mhc_base_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((mhc_base_type_index == 0) || (mhc_base_type_index == 4)) || (mhc_base_type_index == 7)) || (64 <= mhc_base_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base expected pointer or tensor handle");
    return -1;
  }
  int32_t pre_layer_mix_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((pre_layer_mix_type_index == 0) || (pre_layer_mix_type_index == 4)) || (pre_layer_mix_type_index == 7)) || (64 <= pre_layer_mix_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix expected pointer or tensor handle");
    return -1;
  }
  int32_t post_layer_mix_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((post_layer_mix_type_index == 0) || (post_layer_mix_type_index == 4)) || (post_layer_mix_type_index == 7)) || (64 <= post_layer_mix_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix expected pointer or tensor handle");
    return -1;
  }
  int32_t comb_res_mix_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((comb_res_mix_type_index == 0) || (comb_res_mix_type_index == 4)) || (comb_res_mix_type_index == 7)) || (64 <= comb_res_mix_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix expected pointer or tensor handle");
    return -1;
  }
  void* input_mixes = ((input_mixes_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* mhc_scale = ((mhc_scale_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* mhc_base = ((mhc_base_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* pre_layer_mix = ((pre_layer_mix_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* post_layer_mix = ((post_layer_mix_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* comb_res_mix = ((comb_res_mix_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  bool mhc_pre_split_mixes_fwd_cuda_input_mixes_is_null = (input_mixes == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_input_mixes_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.input_mixes is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_split_mixes_fwd_cuda_mhc_scale_is_null = (mhc_scale == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_mhc_scale_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.mhc_scale is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_split_mixes_fwd_cuda_mhc_base_is_null = (mhc_base == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_mhc_base_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.mhc_base is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_is_null = (pre_layer_mix == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.pre_layer_mix is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_split_mixes_fwd_cuda_post_layer_mix_is_null = (post_layer_mix == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_post_layer_mix_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.post_layer_mix is expected to have non-NULL pointer");
    return -1;
  }
  bool mhc_pre_split_mixes_fwd_cuda_comb_res_mix_is_null = (comb_res_mix == NULL);
  if (!(!mhc_pre_split_mixes_fwd_cuda_comb_res_mix_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "mhc_pre_split_mixes_fwd_cuda.comb_res_mix is expected to have non-NULL pointer");
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_input_mixes_shape = (((DLTensor*)input_mixes)[0].shape);
  void* mhc_pre_split_mixes_fwd_cuda_mhc_scale_shape = (((DLTensor*)mhc_scale)[0].shape);
  void* mhc_pre_split_mixes_fwd_cuda_mhc_base_shape = (((DLTensor*)mhc_base)[0].shape);
  void* mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_shape = (((DLTensor*)pre_layer_mix)[0].shape);
  void* mhc_pre_split_mixes_fwd_cuda_post_layer_mix_shape = (((DLTensor*)post_layer_mix)[0].shape);
  void* mhc_pre_split_mixes_fwd_cuda_comb_res_mix_shape = (((DLTensor*)comb_res_mix)[0].shape);
  if (!(((((DLTensor*)input_mixes)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes ndim mismatch, expected 2", (long long)((((DLTensor*)input_mixes)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: mhc_pre_split_mixes_fwd_cuda.input_mixes, mhc_pre_split_mixes_fwd_cuda.pre_layer_mix, mhc_pre_split_mixes_fwd_cuda.post_layer_mix, mhc_pre_split_mixes_fwd_cuda.comb_res_mix");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0]);
  void* mhc_pre_split_mixes_fwd_cuda_input_mixes_strides = (((DLTensor*)input_mixes)[0].strides);
  int32_t dev_id = (((DLTensor*)input_mixes)[0].device.device_id);
  void* input_mixes_1 = (((DLTensor*)input_mixes)[0].data);
  if (!(((((DLTensor*)mhc_scale)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale ndim mismatch, expected 1", (long long)((((DLTensor*)mhc_scale)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_mhc_scale_strides = (((DLTensor*)mhc_scale)[0].strides);
  void* mhc_scale_1 = (((DLTensor*)mhc_scale)[0].data);
  if (!(((((DLTensor*)mhc_base)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base ndim mismatch, expected 1", (long long)((((DLTensor*)mhc_base)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_mhc_base_strides = (((DLTensor*)mhc_base)[0].strides);
  void* mhc_base_1 = (((DLTensor*)mhc_base)[0].data);
  if (!(((((DLTensor*)pre_layer_mix)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix ndim mismatch, expected 2", (long long)((((DLTensor*)pre_layer_mix)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides = (((DLTensor*)pre_layer_mix)[0].strides);
  void* pre_layer_mix_1 = (((DLTensor*)pre_layer_mix)[0].data);
  if (!(((((DLTensor*)post_layer_mix)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix ndim mismatch, expected 2", (long long)((((DLTensor*)post_layer_mix)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides = (((DLTensor*)post_layer_mix)[0].strides);
  void* post_layer_mix_1 = (((DLTensor*)post_layer_mix)[0].data);
  if (!(((((DLTensor*)comb_res_mix)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix ndim mismatch, expected 2", (long long)((((DLTensor*)comb_res_mix)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides = (((DLTensor*)comb_res_mix)[0].strides);
  void* comb_res_mix_1 = (((DLTensor*)comb_res_mix)[0].data);
  if (!(((((((DLTensor*)input_mixes)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)input_mixes)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)input_mixes)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[1]) == 24))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[1])), (long long)(24));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((mhc_pre_split_mixes_fwd_cuda_input_mixes_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_strides)[1]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((mhc_pre_split_mixes_fwd_cuda_input_mixes_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes strides[1] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((mhc_pre_split_mixes_fwd_cuda_input_mixes_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_strides)[0]);
  }
  if (!(((condval_2 == 24) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)input_mixes)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)input_mixes)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_mixes)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes device_type mismatch, expected cuda", (long long)((((DLTensor*)input_mixes)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(input_mixes_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input input_mixes data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mhc_scale)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)mhc_scale)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mhc_scale)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_scale_shape)[0]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_scale_shape)[0])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((mhc_pre_split_mixes_fwd_cuda_mhc_scale_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_scale_strides)[0]);
  }
  if (!((condval_3 == 1))) {
    int32_t condval_4;
    if ((mhc_pre_split_mixes_fwd_cuda_mhc_scale_strides == NULL)) {
      condval_4 = 1;
    } else {
      condval_4 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_scale_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale strides[0] violates packed ABI constraint", (long long)(condval_4), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mhc_scale)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mhc_scale)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mhc_scale)[0].device.device_id) == (((DLTensor*)input_mixes)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale device_id violates packed ABI constraint", (long long)((((DLTensor*)mhc_scale)[0].device.device_id)), (long long)((((DLTensor*)input_mixes)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mhc_scale)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale device_type mismatch, expected cuda", (long long)((((DLTensor*)mhc_scale)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(mhc_scale_1 == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_scale data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mhc_base)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)mhc_base)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mhc_base)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_base_shape)[0]) == 24))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_base_shape)[0])), (long long)(24));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((mhc_pre_split_mixes_fwd_cuda_mhc_base_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_base_strides)[0]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((mhc_pre_split_mixes_fwd_cuda_mhc_base_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_mhc_base_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base strides[0] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mhc_base)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mhc_base)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mhc_base)[0].device.device_id) == (((DLTensor*)input_mixes)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base device_id violates packed ABI constraint", (long long)((((DLTensor*)mhc_base)[0].device.device_id)), (long long)((((DLTensor*)input_mixes)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mhc_base)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base device_type mismatch, expected cuda", (long long)((((DLTensor*)mhc_base)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(mhc_base_1 == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input mhc_base data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)pre_layer_mix)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)pre_layer_mix)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)pre_layer_mix)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0]) == ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_pre_layer_mix_strides)[0]);
  }
  if (!(((condval_9 == 4) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)pre_layer_mix)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)pre_layer_mix)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)pre_layer_mix)[0].device.device_id) == (((DLTensor*)input_mixes)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix device_id violates packed ABI constraint", (long long)((((DLTensor*)pre_layer_mix)[0].device.device_id)), (long long)((((DLTensor*)input_mixes)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)pre_layer_mix)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix device_type mismatch, expected cuda", (long long)((((DLTensor*)pre_layer_mix)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(pre_layer_mix_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input pre_layer_mix data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)post_layer_mix)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)post_layer_mix)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)post_layer_mix)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0]) == ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides)[1]);
  }
  if (!((condval_10 == 1))) {
    int32_t condval_11;
    if ((mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides == NULL)) {
      condval_11 = 1;
    } else {
      condval_11 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix strides[1] violates packed ABI constraint", (long long)(condval_11), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_post_layer_mix_strides)[0]);
  }
  if (!(((condval_12 == 4) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)post_layer_mix)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)post_layer_mix)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)post_layer_mix)[0].device.device_id) == (((DLTensor*)input_mixes)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix device_id violates packed ABI constraint", (long long)((((DLTensor*)post_layer_mix)[0].device.device_id)), (long long)((((DLTensor*)input_mixes)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)post_layer_mix)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix device_type mismatch, expected cuda", (long long)((((DLTensor*)post_layer_mix)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(post_layer_mix_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input post_layer_mix data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)comb_res_mix)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)comb_res_mix)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)comb_res_mix)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0]) == ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_input_mixes_shape)[0])), (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_shape)[1]) == 16))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_shape)[1])), (long long)(16));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides)[1]);
  }
  if (!((condval_13 == 1))) {
    int32_t condval_14;
    if ((mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides == NULL)) {
      condval_14 = 1;
    } else {
      condval_14 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix strides[1] violates packed ABI constraint", (long long)(condval_14), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)mhc_pre_split_mixes_fwd_cuda_comb_res_mix_strides)[0]);
  }
  if (!(((condval_15 == 16) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)comb_res_mix)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)comb_res_mix)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)comb_res_mix)[0].device.device_id) == (((DLTensor*)input_mixes)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix device_id violates packed ABI constraint", (long long)((((DLTensor*)comb_res_mix)[0].device.device_id)), (long long)((((DLTensor*)input_mixes)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)comb_res_mix)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix device_type mismatch, expected cuda", (long long)((((DLTensor*)comb_res_mix)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(comb_res_mix_1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel mhc_pre_split_mixes_fwd_cuda input comb_res_mix data pointer is NULL");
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
  if (input_mixes_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = input_mixes_1;
  if (mhc_base_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = mhc_base_1;
  if (mhc_scale_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = mhc_scale_1;
  if (post_layer_mix_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = post_layer_mix_1;
  if (pre_layer_mix_1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = pre_layer_mix_1;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)((num_tokens + 31) >> 5));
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
  if (mhc_pre_split_mixes_fwd_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "mhc_pre_split_mixes_fwd_cuda_kernel", &mhc_pre_split_mixes_fwd_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(mhc_pre_split_mixes_fwd_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_mhc_pre_split_mixes_fwd_cuda(self, args, num_args, result);
}
