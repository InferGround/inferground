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
static void* swiglu_forward_and_per_token_cast_kernel_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_swiglu_forward_and_per_token_cast_kernel_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_swiglu_forward_and_per_token_cast_kernel_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[8];
  void* stack_ffi_any = stack;
  if (!((num_args == 7))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "swiglu_forward_and_per_token_cast_kernel_cuda: num_args should be 7", (long long)(num_args), (long long)(7));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "swiglu_forward_and_per_token_cast_kernel_cuda: args pointer is NULL");
    return -1;
  }
  int32_t x_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x_handle_type_index == 0) || (x_handle_type_index == 4)) || (x_handle_type_index == 7)) || (64 <= x_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x expected pointer or tensor handle");
    return -1;
  }
  int32_t out_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((out_handle_type_index == 0) || (out_handle_type_index == 4)) || (out_handle_type_index == 7)) || (64 <= out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out expected pointer or tensor handle");
    return -1;
  }
  int32_t out_sf_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((out_sf_handle_type_index == 0) || (out_sf_handle_type_index == 4)) || (out_sf_handle_type_index == 7)) || (64 <= out_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf expected pointer or tensor handle");
    return -1;
  }
  int32_t psum_num_tokens_per_expert_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((psum_num_tokens_per_expert_handle_type_index == 0) || (psum_num_tokens_per_expert_handle_type_index == 4)) || (psum_num_tokens_per_expert_handle_type_index == 7)) || (64 <= psum_num_tokens_per_expert_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert expected pointer or tensor handle");
    return -1;
  }
  int32_t topk_weights_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((topk_weights_handle_type_index == 0) || (topk_weights_handle_type_index == 4)) || (topk_weights_handle_type_index == 7)) || (64 <= topk_weights_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights expected pointer or tensor handle");
    return -1;
  }
  int32_t routed_scaling_factor_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!((((routed_scaling_factor_type_index == 3) || (routed_scaling_factor_type_index == 1)) || (routed_scaling_factor_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda scalar routed_scaling_factor expected float");
    return -1;
  }
  int32_t clamped_count_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((clamped_count_handle_type_index == 0) || (clamped_count_handle_type_index == 4)) || (clamped_count_handle_type_index == 7)) || (64 <= clamped_count_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count expected pointer or tensor handle");
    return -1;
  }
  void* x_handle = ((x_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* out_handle = ((out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* out_sf_handle = ((out_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* psum_num_tokens_per_expert_handle = ((psum_num_tokens_per_expert_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* topk_weights_handle = ((topk_weights_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* clamped_count_handle = ((clamped_count_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  bool swiglu_forward_and_per_token_cast_kernel_cuda_x_is_null = (x_handle == NULL);
  if (!(!swiglu_forward_and_per_token_cast_kernel_cuda_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "swiglu_forward_and_per_token_cast_kernel_cuda.x is expected to have non-NULL pointer");
    return -1;
  }
  bool swiglu_forward_and_per_token_cast_kernel_cuda_out_is_null = (out_handle == NULL);
  if (!(!swiglu_forward_and_per_token_cast_kernel_cuda_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "swiglu_forward_and_per_token_cast_kernel_cuda.out is expected to have non-NULL pointer");
    return -1;
  }
  bool swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null = (out_sf_handle == NULL);
  bool swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null = (psum_num_tokens_per_expert_handle == NULL);
  bool swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null = (topk_weights_handle == NULL);
  bool swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null = (clamped_count_handle == NULL);
  void* swiglu_forward_and_per_token_cast_kernel_cuda_x_shape = (((DLTensor*)x_handle)[0].shape);
  void* swiglu_forward_and_per_token_cast_kernel_cuda_out_shape = (((DLTensor*)out_handle)[0].shape);
  void* condval;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval = (((DLTensor*)out_sf_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_shape = condval;
  void* condval_1;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_1 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_shape = condval_1;
  void* condval_2;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_2 = (((DLTensor*)topk_weights_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_shape = condval_2;
  void* condval_3;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_3 = (((DLTensor*)clamped_count_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_shape = condval_3;
  if (!(((((DLTensor*)x_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x ndim mismatch, expected 2", (long long)((((DLTensor*)x_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_expanded_tokens requires at least one non-null buffer among: swiglu_forward_and_per_token_cast_kernel_cuda.x, swiglu_forward_and_per_token_cast_kernel_cuda.out, swiglu_forward_and_per_token_cast_kernel_cuda.topk_weights");
    return -1;
  }
  int32_t num_expanded_tokens = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[0]);
  void* swiglu_forward_and_per_token_cast_kernel_cuda_x_strides = (((DLTensor*)x_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)x_handle)[0].device.device_id);
  void* x = (((DLTensor*)x_handle)[0].data);
  if (!(((((DLTensor*)out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out ndim mismatch, expected 2", (long long)((((DLTensor*)out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_out_strides = (((DLTensor*)out_handle)[0].strides);
  void* out = (((DLTensor*)out_handle)[0].data);
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || ((((DLTensor*)out_sf_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf ndim mismatch, expected 2");
    return -1;
  }
  void* condval_4;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_4 = (((DLTensor*)out_sf_handle)[0].strides);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_strides = condval_4;
  int32_t condval_5;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_strides)[0]);
  }
  int32_t sf_stride = condval_5;
  void* condval_6;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_6 = (((DLTensor*)out_sf_handle)[0].data);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__5)));
  }
  void* out_sf = condval_6;
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || ((((DLTensor*)psum_num_tokens_per_expert_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert ndim mismatch, expected 1");
    return -1;
  }
  void* condval_7;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_7 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].strides);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__6)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_strides = condval_7;
  void* condval_8;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_8 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].data);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__7)));
  }
  void* psum_num_tokens_per_expert = condval_8;
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || ((((DLTensor*)topk_weights_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights ndim mismatch, expected 1");
    return -1;
  }
  void* condval_9;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_9 = (((DLTensor*)topk_weights_handle)[0].strides);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_9 = (*(void* *)(&(v__8)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_strides = condval_9;
  void* condval_10;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_10 = (((DLTensor*)topk_weights_handle)[0].data);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_10 = (*(void* *)(&(v__9)));
  }
  void* topk_weights = condval_10;
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || ((((DLTensor*)clamped_count_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count ndim mismatch, expected 1");
    return -1;
  }
  void* condval_11;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_11 = (((DLTensor*)clamped_count_handle)[0].strides);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__10)));
  }
  void* swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_strides = condval_11;
  void* condval_12;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_12 = (((DLTensor*)clamped_count_handle)[0].data);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_12 = (*(void* *)(&(v__11)));
  }
  void* clamped_count = condval_12;
  if (!(((((((DLTensor*)x_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[1]) == 5632))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[1])), (long long)(5632));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_x_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_strides)[1]);
  }
  if (!((condval_13 == 1))) {
    int32_t condval_14;
    if ((swiglu_forward_and_per_token_cast_kernel_cuda_x_strides == NULL)) {
      condval_14 = 1;
    } else {
      condval_14 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x strides[1] violates packed ABI constraint", (long long)(condval_14), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_x_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_strides)[0]);
  }
  if (!(((condval_15 == 5632) || (num_expanded_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_expanded_tokens == 0) || !(x == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input x data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)out_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[0]) == ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[0])), (long long)(((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_shape)[1]) == 2816))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_shape)[1])), (long long)(2816));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_out_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_strides)[1]);
  }
  if (!((condval_16 == 1))) {
    int32_t condval_17;
    if ((swiglu_forward_and_per_token_cast_kernel_cuda_out_strides == NULL)) {
      condval_17 = 1;
    } else {
      condval_17 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out strides[1] violates packed ABI constraint", (long long)(condval_17), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_out_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_strides)[0]);
  }
  if (!(((condval_18 == 2816) || (num_expanded_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out device_id violates packed ABI constraint", (long long)((((DLTensor*)out_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out device_type mismatch, expected cuda", (long long)((((DLTensor*)out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_expanded_tokens == 0) || !(out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out data pointer is NULL");
    return -1;
  }
  uint8_t condval_19;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_19 = (((DLTensor*)out_sf_handle)[0].dtype.code);
  } else {
    condval_19 = (uint8_t)2;
  }
  uint8_t condval_20;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_20 = (((DLTensor*)out_sf_handle)[0].dtype.bits);
  } else {
    condval_20 = (uint8_t)32;
  }
  uint16_t condval_21;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_21 = (((DLTensor*)out_sf_handle)[0].dtype.lanes);
  } else {
    condval_21 = (uint16_t)1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || (((condval_19 == (uint8_t)2) && (condval_20 == (uint8_t)32)) && (condval_21 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_22;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_22 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_shape)[0]);
  } else {
    condval_22 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || (condval_22 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_23;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_23 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_shape)[1]);
  } else {
    condval_23 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || (condval_23 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_24;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_24 = (((DLTensor*)out_sf_handle)[0].byte_offset);
  } else {
    condval_24 = (uint64_t)0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || ((uint64_t)0 == condval_24)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_25;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_25 = (((DLTensor*)out_sf_handle)[0].device.device_id);
  } else {
    condval_25 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || (condval_25 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_26;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null) {
    condval_26 = (((DLTensor*)out_sf_handle)[0].device.device_type);
  } else {
    condval_26 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || (condval_26 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_out_sf_is_null || !(out_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input out_sf data pointer is NULL");
    return -1;
  }
  uint8_t condval_27;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_27 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].dtype.code);
  } else {
    condval_27 = (uint8_t)0;
  }
  uint8_t condval_28;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_28 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].dtype.bits);
  } else {
    condval_28 = (uint8_t)32;
  }
  uint16_t condval_29;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_29 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].dtype.lanes);
  } else {
    condval_29 = (uint16_t)1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || (((condval_27 == (uint8_t)0) && (condval_28 == (uint8_t)32)) && (condval_29 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_30;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_30 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_shape)[0]);
  } else {
    condval_30 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || (condval_30 == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_31;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_strides == NULL)) {
    condval_31 = 1;
  } else {
    condval_31 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_strides)[0]);
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || (condval_31 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_32;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_32 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].byte_offset);
  } else {
    condval_32 = (uint64_t)0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || ((uint64_t)0 == condval_32)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_33;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_33 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].device.device_id);
  } else {
    condval_33 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || (condval_33 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_34;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null) {
    condval_34 = (((DLTensor*)psum_num_tokens_per_expert_handle)[0].device.device_type);
  } else {
    condval_34 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_psum_num_tokens_per_expert_is_null || (condval_34 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert device_type mismatch, expected cuda");
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input psum_num_tokens_per_expert data pointer is NULL");
    return -1;
  }
  uint8_t condval_35;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_35 = (((DLTensor*)topk_weights_handle)[0].dtype.code);
  } else {
    condval_35 = (uint8_t)2;
  }
  uint8_t condval_36;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_36 = (((DLTensor*)topk_weights_handle)[0].dtype.bits);
  } else {
    condval_36 = (uint8_t)32;
  }
  uint16_t condval_37;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_37 = (((DLTensor*)topk_weights_handle)[0].dtype.lanes);
  } else {
    condval_37 = (uint16_t)1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (((condval_35 == (uint8_t)2) && (condval_36 == (uint8_t)32)) && (condval_37 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_38;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_38 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_shape)[0]);
  } else {
    condval_38 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_x_shape)[0]) == condval_38)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_39;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_strides == NULL)) {
    condval_39 = 1;
  } else {
    condval_39 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_strides)[0]);
  }
  if (!(((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (condval_39 == 1)) || (num_expanded_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_40;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_40 = (((DLTensor*)topk_weights_handle)[0].byte_offset);
  } else {
    condval_40 = (uint64_t)0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || ((uint64_t)0 == condval_40)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_41;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_41 = (((DLTensor*)topk_weights_handle)[0].device.device_id);
  } else {
    condval_41 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (condval_41 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_42;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null) {
    condval_42 = (((DLTensor*)topk_weights_handle)[0].device.device_type);
  } else {
    condval_42 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (condval_42 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((swiglu_forward_and_per_token_cast_kernel_cuda_topk_weights_is_null || (num_expanded_tokens == 0)) || !(topk_weights == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input topk_weights data pointer is NULL");
    return -1;
  }
  uint8_t condval_43;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_43 = (((DLTensor*)clamped_count_handle)[0].dtype.code);
  } else {
    condval_43 = (uint8_t)0;
  }
  uint8_t condval_44;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_44 = (((DLTensor*)clamped_count_handle)[0].dtype.bits);
  } else {
    condval_44 = (uint8_t)64;
  }
  uint16_t condval_45;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_45 = (((DLTensor*)clamped_count_handle)[0].dtype.lanes);
  } else {
    condval_45 = (uint16_t)1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || (((condval_43 == (uint8_t)0) && (condval_44 == (uint8_t)64)) && (condval_45 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count dtype mismatch, expected int64");
    return -1;
  }
  int32_t condval_46;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_46 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_shape)[0]);
  } else {
    condval_46 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || (condval_46 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_47;
  if ((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_strides == NULL)) {
    condval_47 = 1;
  } else {
    condval_47 = ((int32_t)((int64_t*)swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_strides)[0]);
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || (condval_47 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_48;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_48 = (((DLTensor*)clamped_count_handle)[0].byte_offset);
  } else {
    condval_48 = (uint64_t)0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || ((uint64_t)0 == condval_48)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_49;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_49 = (((DLTensor*)clamped_count_handle)[0].device.device_id);
  } else {
    condval_49 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || (condval_49 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_50;
  if (!swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null) {
    condval_50 = (((DLTensor*)clamped_count_handle)[0].device.device_type);
  } else {
    condval_50 = 0;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || (condval_50 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count device_type mismatch, expected cuda");
    return -1;
  }
  if (!((swiglu_forward_and_per_token_cast_kernel_cuda_clamped_count_is_null || !(clamped_count == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel swiglu_forward_and_per_token_cast_kernel_cuda input clamped_count data pointer is NULL");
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
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)num_expanded_tokens);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)148);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)1024);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = (int64_t)0;
  if (swiglu_forward_and_per_token_cast_kernel_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "swiglu_forward_and_per_token_cast_kernel_cuda_kernel", &swiglu_forward_and_per_token_cast_kernel_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(swiglu_forward_and_per_token_cast_kernel_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 7, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_swiglu_forward_and_per_token_cast_kernel_cuda(self, args, num_args, result);
}
