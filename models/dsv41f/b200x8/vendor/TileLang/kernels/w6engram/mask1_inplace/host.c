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
static void* engram_gate_fwd_kernel_cuda_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_engram_gate_fwd_kernel_cuda(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_engram_gate_fwd_kernel_cuda(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 9))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "engram_gate_fwd_kernel_cuda: num_args should be 9", (long long)(num_args), (long long)(9));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "engram_gate_fwd_kernel_cuda: args pointer is NULL");
    return -1;
  }
  int32_t hidden_states_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((hidden_states_handle_type_index == 0) || (hidden_states_handle_type_index == 4)) || (hidden_states_handle_type_index == 7)) || (64 <= hidden_states_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output_target expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((kv_handle_type_index == 0) || (kv_handle_type_index == 4)) || (kv_handle_type_index == 7)) || (64 <= kv_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input kv expected pointer or tensor handle");
    return -1;
  }
  int32_t weight_fused_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((weight_fused_handle_type_index == 0) || (weight_fused_handle_type_index == 4)) || (weight_fused_handle_type_index == 7)) || (64 <= weight_fused_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input weight_fused expected pointer or tensor handle");
    return -1;
  }
  int32_t image_token_mask_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((image_token_mask_handle_type_index == 0) || (image_token_mask_handle_type_index == 4)) || (image_token_mask_handle_type_index == 7)) || (64 <= image_token_mask_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input image_token_mask expected pointer or tensor handle");
    return -1;
  }
  int32_t output_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((output_handle_type_index == 0) || (output_handle_type_index == 4)) || (output_handle_type_index == 7)) || (64 <= output_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output expected pointer or tensor handle");
    return -1;
  }
  int32_t dot_out_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((dot_out_handle_type_index == 0) || (dot_out_handle_type_index == 4)) || (dot_out_handle_type_index == 7)) || (64 <= dot_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out expected pointer or tensor handle");
    return -1;
  }
  int32_t gate_score_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((gate_score_handle_type_index == 0) || (gate_score_handle_type_index == 4)) || (gate_score_handle_type_index == 7)) || (64 <= gate_score_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score expected pointer or tensor handle");
    return -1;
  }
  int32_t rstd_x_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((rstd_x_handle_type_index == 0) || (rstd_x_handle_type_index == 4)) || (rstd_x_handle_type_index == 7)) || (64 <= rstd_x_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x expected pointer or tensor handle");
    return -1;
  }
  int32_t rstd_k_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((rstd_k_handle_type_index == 0) || (rstd_k_handle_type_index == 4)) || (rstd_k_handle_type_index == 7)) || (64 <= rstd_k_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k expected pointer or tensor handle");
    return -1;
  }
  void* hidden_states_handle = ((hidden_states_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* kv_handle = ((kv_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* weight_fused_handle = ((weight_fused_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* image_token_mask_handle = ((image_token_mask_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* output_handle = ((output_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* dot_out_handle = ((dot_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* gate_score_handle = ((gate_score_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* rstd_x_handle = ((rstd_x_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* rstd_k_handle = ((rstd_k_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  bool engram_gate_fwd_kernel_cuda_output_target_is_null = (hidden_states_handle == NULL);
  if (!(!engram_gate_fwd_kernel_cuda_output_target_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "engram_gate_fwd_kernel_cuda.output_target is expected to have non-NULL pointer");
    return -1;
  }
  bool engram_gate_fwd_kernel_cuda_kv_is_null = (kv_handle == NULL);
  if (!(!engram_gate_fwd_kernel_cuda_kv_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "engram_gate_fwd_kernel_cuda.kv is expected to have non-NULL pointer");
    return -1;
  }
  bool engram_gate_fwd_kernel_cuda_weight_fused_is_null = (weight_fused_handle == NULL);
  if (!(!engram_gate_fwd_kernel_cuda_weight_fused_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "engram_gate_fwd_kernel_cuda.weight_fused is expected to have non-NULL pointer");
    return -1;
  }
  bool engram_gate_fwd_kernel_cuda_image_token_mask_is_null = (image_token_mask_handle == NULL);
  if (!(!engram_gate_fwd_kernel_cuda_image_token_mask_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "engram_gate_fwd_kernel_cuda.image_token_mask is expected to have non-NULL pointer");
    return -1;
  }
  bool engram_gate_fwd_kernel_cuda_output_is_null = (output_handle == NULL);
  bool engram_gate_fwd_kernel_cuda_dot_out_is_null = (dot_out_handle == NULL);
  bool engram_gate_fwd_kernel_cuda_gate_score_is_null = (gate_score_handle == NULL);
  bool engram_gate_fwd_kernel_cuda_rstd_x_is_null = (rstd_x_handle == NULL);
  bool engram_gate_fwd_kernel_cuda_rstd_k_is_null = (rstd_k_handle == NULL);
  void* engram_gate_fwd_kernel_cuda_output_target_shape = (((DLTensor*)hidden_states_handle)[0].shape);
  void* engram_gate_fwd_kernel_cuda_kv_shape = (((DLTensor*)kv_handle)[0].shape);
  void* engram_gate_fwd_kernel_cuda_weight_fused_shape = (((DLTensor*)weight_fused_handle)[0].shape);
  void* engram_gate_fwd_kernel_cuda_image_token_mask_shape = (((DLTensor*)image_token_mask_handle)[0].shape);
  void* condval;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval = (((DLTensor*)output_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* engram_gate_fwd_kernel_cuda_output_shape = condval;
  void* condval_1;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_1 = (((DLTensor*)dot_out_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* engram_gate_fwd_kernel_cuda_dot_out_shape = condval_1;
  void* condval_2;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_2 = (((DLTensor*)gate_score_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* engram_gate_fwd_kernel_cuda_gate_score_shape = condval_2;
  void* condval_3;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_3 = (((DLTensor*)rstd_x_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* engram_gate_fwd_kernel_cuda_rstd_x_shape = condval_3;
  void* condval_4;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_4 = (((DLTensor*)rstd_k_handle)[0].shape);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* engram_gate_fwd_kernel_cuda_rstd_k_shape = condval_4;
  if (!(((((DLTensor*)hidden_states_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target ndim mismatch, expected 3", (long long)((((DLTensor*)hidden_states_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_tokens requires at least one non-null buffer among: engram_gate_fwd_kernel_cuda.output_target, engram_gate_fwd_kernel_cuda.kv, engram_gate_fwd_kernel_cuda.image_token_mask, engram_gate_fwd_kernel_cuda.output, engram_gate_fwd_kernel_cuda.dot_out, engram_gate_fwd_kernel_cuda.gate_score, engram_gate_fwd_kernel_cuda.rstd_x, engram_gate_fwd_kernel_cuda.rstd_k");
    return -1;
  }
  int32_t num_tokens = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]);
  void* engram_gate_fwd_kernel_cuda_output_target_strides = (((DLTensor*)hidden_states_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)hidden_states_handle)[0].device.device_id);
  void* output_target = (((DLTensor*)hidden_states_handle)[0].data);
  if (!(((((DLTensor*)kv_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv ndim mismatch, expected 3", (long long)((((DLTensor*)kv_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* engram_gate_fwd_kernel_cuda_kv_strides = (((DLTensor*)kv_handle)[0].strides);
  void* kv = (((DLTensor*)kv_handle)[0].data);
  if (!(((((DLTensor*)weight_fused_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused ndim mismatch, expected 2", (long long)((((DLTensor*)weight_fused_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* engram_gate_fwd_kernel_cuda_weight_fused_strides = (((DLTensor*)weight_fused_handle)[0].strides);
  void* weight_fused = (((DLTensor*)weight_fused_handle)[0].data);
  if (!(((((DLTensor*)image_token_mask_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input image_token_mask ndim mismatch, expected 1", (long long)((((DLTensor*)image_token_mask_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* engram_gate_fwd_kernel_cuda_image_token_mask_strides = (((DLTensor*)image_token_mask_handle)[0].strides);
  void* image_token_mask = (((DLTensor*)image_token_mask_handle)[0].data);
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || ((((DLTensor*)output_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output ndim mismatch, expected 3");
    return -1;
  }
  void* condval_5;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_5 = (((DLTensor*)output_handle)[0].strides);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* engram_gate_fwd_kernel_cuda_output_strides = condval_5;
  void* condval_6;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_6 = (((DLTensor*)output_handle)[0].data);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__6)));
  }
  void* output = condval_6;
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || ((((DLTensor*)dot_out_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out ndim mismatch, expected 2");
    return -1;
  }
  void* condval_7;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_7 = (((DLTensor*)dot_out_handle)[0].strides);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__7)));
  }
  void* engram_gate_fwd_kernel_cuda_dot_out_strides = condval_7;
  void* condval_8;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_8 = (((DLTensor*)dot_out_handle)[0].data);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__8)));
  }
  void* dot_out = condval_8;
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || ((((DLTensor*)gate_score_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score ndim mismatch, expected 2");
    return -1;
  }
  void* condval_9;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_9 = (((DLTensor*)gate_score_handle)[0].strides);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_9 = (*(void* *)(&(v__9)));
  }
  void* engram_gate_fwd_kernel_cuda_gate_score_strides = condval_9;
  void* condval_10;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_10 = (((DLTensor*)gate_score_handle)[0].data);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_10 = (*(void* *)(&(v__10)));
  }
  void* gate_score = condval_10;
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || ((((DLTensor*)rstd_x_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x ndim mismatch, expected 2");
    return -1;
  }
  void* condval_11;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_11 = (((DLTensor*)rstd_x_handle)[0].strides);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__11)));
  }
  void* engram_gate_fwd_kernel_cuda_rstd_x_strides = condval_11;
  void* condval_12;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_12 = (((DLTensor*)rstd_x_handle)[0].data);
  } else {
    uint64_t v__12 = (uint64_t)0;
    condval_12 = (*(void* *)(&(v__12)));
  }
  void* rstd_x = condval_12;
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || ((((DLTensor*)rstd_k_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k ndim mismatch, expected 2");
    return -1;
  }
  void* condval_13;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_13 = (((DLTensor*)rstd_k_handle)[0].strides);
  } else {
    uint64_t v__13 = (uint64_t)0;
    condval_13 = (*(void* *)(&(v__13)));
  }
  void* engram_gate_fwd_kernel_cuda_rstd_k_strides = condval_13;
  void* condval_14;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_14 = (((DLTensor*)rstd_k_handle)[0].data);
  } else {
    uint64_t v__14 = (uint64_t)0;
    condval_14 = (*(void* *)(&(v__14)));
  }
  void* rstd_k = condval_14;
  if (!(((((((DLTensor*)hidden_states_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)hidden_states_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)hidden_states_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output_target dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[2]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[2])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((engram_gate_fwd_kernel_cuda_output_target_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_strides)[2]);
  }
  if (!((condval_15 == 1))) {
    int32_t condval_16;
    if ((engram_gate_fwd_kernel_cuda_output_target_strides == NULL)) {
      condval_16 = 1;
    } else {
      condval_16 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target strides[2] violates packed ABI constraint", (long long)(condval_16), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((engram_gate_fwd_kernel_cuda_output_target_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_strides)[1]);
  }
  if (!((condval_17 == 5120))) {
    int32_t condval_18;
    if ((engram_gate_fwd_kernel_cuda_output_target_strides == NULL)) {
      condval_18 = 1;
    } else {
      condval_18 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target strides[1] violates packed ABI constraint", (long long)(condval_18), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((engram_gate_fwd_kernel_cuda_output_target_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_strides)[0]);
  }
  if (!(((condval_19 == 20480) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output_target strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)hidden_states_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)hidden_states_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)hidden_states_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input output_target device_type mismatch, expected cuda", (long long)((((DLTensor*)hidden_states_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(output_target == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output_target data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)kv_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)kv_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input kv dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0])), (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[1]) == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[1])), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[2]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_shape)[2])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((engram_gate_fwd_kernel_cuda_kv_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_strides)[2]);
  }
  if (!((condval_20 == 1))) {
    int32_t condval_21;
    if ((engram_gate_fwd_kernel_cuda_kv_strides == NULL)) {
      condval_21 = 1;
    } else {
      condval_21 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv strides[2] violates packed ABI constraint", (long long)(condval_21), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((engram_gate_fwd_kernel_cuda_kv_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_strides)[1]);
  }
  if (!((condval_22 == 5120))) {
    int32_t condval_23;
    if ((engram_gate_fwd_kernel_cuda_kv_strides == NULL)) {
      condval_23 = 1;
    } else {
      condval_23 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv strides[1] violates packed ABI constraint", (long long)(condval_23), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if ((engram_gate_fwd_kernel_cuda_kv_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_kv_strides)[0]);
  }
  if (!(((condval_24 == 25600) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input kv strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_handle)[0].device.device_id) == (((DLTensor*)hidden_states_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_handle)[0].device.device_id)), (long long)((((DLTensor*)hidden_states_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input kv device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(kv == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input kv data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)weight_fused_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)weight_fused_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)weight_fused_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input weight_fused dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_shape)[0]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_shape)[0])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_shape)[1]) == 5120))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_shape)[1])), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_25;
  if ((engram_gate_fwd_kernel_cuda_weight_fused_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_strides)[1]);
  }
  if (!((condval_25 == 1))) {
    int32_t condval_26;
    if ((engram_gate_fwd_kernel_cuda_weight_fused_strides == NULL)) {
      condval_26 = 1;
    } else {
      condval_26 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused strides[1] violates packed ABI constraint", (long long)(condval_26), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_27;
  if ((engram_gate_fwd_kernel_cuda_weight_fused_strides == NULL)) {
    condval_27 = 1;
  } else {
    condval_27 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_strides)[0]);
  }
  if (!((condval_27 == 5120))) {
    int32_t condval_28;
    if ((engram_gate_fwd_kernel_cuda_weight_fused_strides == NULL)) {
      condval_28 = 1;
    } else {
      condval_28 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_weight_fused_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused strides[0] violates packed ABI constraint", (long long)(condval_28), (long long)(5120));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)weight_fused_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)weight_fused_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_fused_handle)[0].device.device_id) == (((DLTensor*)hidden_states_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused device_id violates packed ABI constraint", (long long)((((DLTensor*)weight_fused_handle)[0].device.device_id)), (long long)((((DLTensor*)hidden_states_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_fused_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input weight_fused device_type mismatch, expected cuda", (long long)((((DLTensor*)weight_fused_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(weight_fused == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input weight_fused data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)image_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)image_token_mask_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)image_token_mask_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)image_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)image_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)image_token_mask_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)image_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input image_token_mask dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_image_token_mask_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input image_token_mask shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0])), (long long)(((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_image_token_mask_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_29;
  if ((engram_gate_fwd_kernel_cuda_image_token_mask_strides == NULL)) {
    condval_29 = 1;
  } else {
    condval_29 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_image_token_mask_strides)[0]);
  }
  if (!(((condval_29 == 1) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input image_token_mask strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)image_token_mask_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input image_token_mask byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)image_token_mask_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_token_mask_handle)[0].device.device_id) == (((DLTensor*)hidden_states_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input image_token_mask device_id violates packed ABI constraint", (long long)((((DLTensor*)image_token_mask_handle)[0].device.device_id)), (long long)((((DLTensor*)hidden_states_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)image_token_mask_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel engram_gate_fwd_kernel_cuda input image_token_mask device_type mismatch, expected cuda", (long long)((((DLTensor*)image_token_mask_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_tokens == 0) || !(image_token_mask == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input image_token_mask data pointer is NULL");
    return -1;
  }
  uint8_t condval_30;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_30 = (((DLTensor*)output_handle)[0].dtype.code);
  } else {
    condval_30 = (uint8_t)4;
  }
  uint8_t condval_31;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_31 = (((DLTensor*)output_handle)[0].dtype.bits);
  } else {
    condval_31 = (uint8_t)16;
  }
  uint16_t condval_32;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_32 = (((DLTensor*)output_handle)[0].dtype.lanes);
  } else {
    condval_32 = (uint16_t)1;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (((condval_30 == (uint8_t)4) && (condval_31 == (uint8_t)16)) && (condval_32 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_33;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_33 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_shape)[0]);
  } else {
    condval_33 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == condval_33)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_34;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_34 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_shape)[1]);
  } else {
    condval_34 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_34 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_35;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_35 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_shape)[2]);
  } else {
    condval_35 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_35 == 5120)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_36;
  if ((engram_gate_fwd_kernel_cuda_output_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_strides)[2]);
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_36 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_37;
  if ((engram_gate_fwd_kernel_cuda_output_strides == NULL)) {
    condval_37 = 1;
  } else {
    condval_37 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_strides)[1]);
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_37 == 5120)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_38;
  if ((engram_gate_fwd_kernel_cuda_output_strides == NULL)) {
    condval_38 = 1;
  } else {
    condval_38 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_strides)[0]);
  }
  if (!(((engram_gate_fwd_kernel_cuda_output_is_null || (condval_38 == 20480)) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_39;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_39 = (((DLTensor*)output_handle)[0].byte_offset);
  } else {
    condval_39 = (uint64_t)0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || ((uint64_t)0 == condval_39)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_40;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_40 = (((DLTensor*)output_handle)[0].device.device_id);
  } else {
    condval_40 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_40 == (((DLTensor*)hidden_states_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_41;
  if (!engram_gate_fwd_kernel_cuda_output_is_null) {
    condval_41 = (((DLTensor*)output_handle)[0].device.device_type);
  } else {
    condval_41 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_output_is_null || (condval_41 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((engram_gate_fwd_kernel_cuda_output_is_null || (num_tokens == 0)) || !(output == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input output data pointer is NULL");
    return -1;
  }
  uint8_t condval_42;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_42 = (((DLTensor*)dot_out_handle)[0].dtype.code);
  } else {
    condval_42 = (uint8_t)2;
  }
  uint8_t condval_43;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_43 = (((DLTensor*)dot_out_handle)[0].dtype.bits);
  } else {
    condval_43 = (uint8_t)32;
  }
  uint16_t condval_44;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_44 = (((DLTensor*)dot_out_handle)[0].dtype.lanes);
  } else {
    condval_44 = (uint16_t)1;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (((condval_42 == (uint8_t)2) && (condval_43 == (uint8_t)32)) && (condval_44 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_45;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_45 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_dot_out_shape)[0]);
  } else {
    condval_45 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == condval_45)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_46;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_46 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_dot_out_shape)[1]);
  } else {
    condval_46 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (condval_46 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_47;
  if ((engram_gate_fwd_kernel_cuda_dot_out_strides == NULL)) {
    condval_47 = 1;
  } else {
    condval_47 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_dot_out_strides)[1]);
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (condval_47 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_48;
  if ((engram_gate_fwd_kernel_cuda_dot_out_strides == NULL)) {
    condval_48 = 1;
  } else {
    condval_48 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_dot_out_strides)[0]);
  }
  if (!(((engram_gate_fwd_kernel_cuda_dot_out_is_null || (condval_48 == 4)) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_49;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_49 = (((DLTensor*)dot_out_handle)[0].byte_offset);
  } else {
    condval_49 = (uint64_t)0;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || ((uint64_t)0 == condval_49)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_50;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_50 = (((DLTensor*)dot_out_handle)[0].device.device_id);
  } else {
    condval_50 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (condval_50 == (((DLTensor*)hidden_states_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_51;
  if (!engram_gate_fwd_kernel_cuda_dot_out_is_null) {
    condval_51 = (((DLTensor*)dot_out_handle)[0].device.device_type);
  } else {
    condval_51 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_dot_out_is_null || (condval_51 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((engram_gate_fwd_kernel_cuda_dot_out_is_null || (num_tokens == 0)) || !(dot_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input dot_out data pointer is NULL");
    return -1;
  }
  uint8_t condval_52;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_52 = (((DLTensor*)gate_score_handle)[0].dtype.code);
  } else {
    condval_52 = (uint8_t)2;
  }
  uint8_t condval_53;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_53 = (((DLTensor*)gate_score_handle)[0].dtype.bits);
  } else {
    condval_53 = (uint8_t)32;
  }
  uint16_t condval_54;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_54 = (((DLTensor*)gate_score_handle)[0].dtype.lanes);
  } else {
    condval_54 = (uint16_t)1;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (((condval_52 == (uint8_t)2) && (condval_53 == (uint8_t)32)) && (condval_54 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_55;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_55 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_gate_score_shape)[0]);
  } else {
    condval_55 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == condval_55)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_56;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_56 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_gate_score_shape)[1]);
  } else {
    condval_56 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (condval_56 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_57;
  if ((engram_gate_fwd_kernel_cuda_gate_score_strides == NULL)) {
    condval_57 = 1;
  } else {
    condval_57 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_gate_score_strides)[1]);
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (condval_57 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_58;
  if ((engram_gate_fwd_kernel_cuda_gate_score_strides == NULL)) {
    condval_58 = 1;
  } else {
    condval_58 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_gate_score_strides)[0]);
  }
  if (!(((engram_gate_fwd_kernel_cuda_gate_score_is_null || (condval_58 == 4)) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_59;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_59 = (((DLTensor*)gate_score_handle)[0].byte_offset);
  } else {
    condval_59 = (uint64_t)0;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || ((uint64_t)0 == condval_59)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_60;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_60 = (((DLTensor*)gate_score_handle)[0].device.device_id);
  } else {
    condval_60 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (condval_60 == (((DLTensor*)hidden_states_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_61;
  if (!engram_gate_fwd_kernel_cuda_gate_score_is_null) {
    condval_61 = (((DLTensor*)gate_score_handle)[0].device.device_type);
  } else {
    condval_61 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_gate_score_is_null || (condval_61 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((engram_gate_fwd_kernel_cuda_gate_score_is_null || (num_tokens == 0)) || !(gate_score == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input gate_score data pointer is NULL");
    return -1;
  }
  uint8_t condval_62;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_62 = (((DLTensor*)rstd_x_handle)[0].dtype.code);
  } else {
    condval_62 = (uint8_t)2;
  }
  uint8_t condval_63;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_63 = (((DLTensor*)rstd_x_handle)[0].dtype.bits);
  } else {
    condval_63 = (uint8_t)32;
  }
  uint16_t condval_64;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_64 = (((DLTensor*)rstd_x_handle)[0].dtype.lanes);
  } else {
    condval_64 = (uint16_t)1;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (((condval_62 == (uint8_t)2) && (condval_63 == (uint8_t)32)) && (condval_64 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_65;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_65 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_x_shape)[0]);
  } else {
    condval_65 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == condval_65)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_66;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_66 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_x_shape)[1]);
  } else {
    condval_66 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (condval_66 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_67;
  if ((engram_gate_fwd_kernel_cuda_rstd_x_strides == NULL)) {
    condval_67 = 1;
  } else {
    condval_67 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_x_strides)[1]);
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (condval_67 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_68;
  if ((engram_gate_fwd_kernel_cuda_rstd_x_strides == NULL)) {
    condval_68 = 1;
  } else {
    condval_68 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_x_strides)[0]);
  }
  if (!(((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (condval_68 == 4)) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_69;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_69 = (((DLTensor*)rstd_x_handle)[0].byte_offset);
  } else {
    condval_69 = (uint64_t)0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || ((uint64_t)0 == condval_69)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_70;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_70 = (((DLTensor*)rstd_x_handle)[0].device.device_id);
  } else {
    condval_70 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (condval_70 == (((DLTensor*)hidden_states_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_71;
  if (!engram_gate_fwd_kernel_cuda_rstd_x_is_null) {
    condval_71 = (((DLTensor*)rstd_x_handle)[0].device.device_type);
  } else {
    condval_71 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (condval_71 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((engram_gate_fwd_kernel_cuda_rstd_x_is_null || (num_tokens == 0)) || !(rstd_x == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_x data pointer is NULL");
    return -1;
  }
  uint8_t condval_72;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_72 = (((DLTensor*)rstd_k_handle)[0].dtype.code);
  } else {
    condval_72 = (uint8_t)2;
  }
  uint8_t condval_73;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_73 = (((DLTensor*)rstd_k_handle)[0].dtype.bits);
  } else {
    condval_73 = (uint8_t)32;
  }
  uint16_t condval_74;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_74 = (((DLTensor*)rstd_k_handle)[0].dtype.lanes);
  } else {
    condval_74 = (uint16_t)1;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (((condval_72 == (uint8_t)2) && (condval_73 == (uint8_t)32)) && (condval_74 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_75;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_75 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_k_shape)[0]);
  } else {
    condval_75 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_output_target_shape)[0]) == condval_75)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_76;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_76 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_k_shape)[1]);
  } else {
    condval_76 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (condval_76 == 4)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_77;
  if ((engram_gate_fwd_kernel_cuda_rstd_k_strides == NULL)) {
    condval_77 = 1;
  } else {
    condval_77 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_k_strides)[1]);
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (condval_77 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_78;
  if ((engram_gate_fwd_kernel_cuda_rstd_k_strides == NULL)) {
    condval_78 = 1;
  } else {
    condval_78 = ((int32_t)((int64_t*)engram_gate_fwd_kernel_cuda_rstd_k_strides)[0]);
  }
  if (!(((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (condval_78 == 4)) || (num_tokens == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_79;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_79 = (((DLTensor*)rstd_k_handle)[0].byte_offset);
  } else {
    condval_79 = (uint64_t)0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || ((uint64_t)0 == condval_79)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_80;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_80 = (((DLTensor*)rstd_k_handle)[0].device.device_id);
  } else {
    condval_80 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (condval_80 == (((DLTensor*)hidden_states_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_81;
  if (!engram_gate_fwd_kernel_cuda_rstd_k_is_null) {
    condval_81 = (((DLTensor*)rstd_k_handle)[0].device.device_type);
  } else {
    condval_81 = 0;
  }
  if (!((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (condval_81 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((engram_gate_fwd_kernel_cuda_rstd_k_is_null || (num_tokens == 0)) || !(rstd_k == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel engram_gate_fwd_kernel_cuda input rstd_k data pointer is NULL");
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
  if (image_token_mask == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = image_token_mask;
  if (kv == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv;
  if (output_target == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = output_target;
  if (weight_fused == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = weight_fused;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_tokens);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)4);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)592);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)14336);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (engram_gate_fwd_kernel_cuda_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "engram_gate_fwd_kernel_cuda_kernel", &engram_gate_fwd_kernel_cuda_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(engram_gate_fwd_kernel_cuda_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi_engram_gate_fwd_kernel_cuda(self, args, num_args, result);
}
