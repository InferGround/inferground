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
static void* _norm_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__norm(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__norm(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[20];
  void* stack_ffi_any = stack;
  if (!((num_args == 8))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_norm: num_args should be 8", (long long)(num_args), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm: args pointer is NULL");
    return -1;
  }
  int32_t x_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x_handle_type_index == 0) || (x_handle_type_index == 4)) || (x_handle_type_index == 7)) || (64 <= x_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input x expected pointer or tensor handle");
    return -1;
  }
  int32_t y_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((y_handle_type_index == 0) || (y_handle_type_index == 4)) || (y_handle_type_index == 7)) || (64 <= y_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y expected pointer or tensor handle");
    return -1;
  }
  int32_t w_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((w_handle_type_index == 0) || (w_handle_type_index == 4)) || (w_handle_type_index == 7)) || (64 <= w_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input w expected pointer or tensor handle");
    return -1;
  }
  int32_t residual_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((residual_handle_type_index == 0) || (residual_handle_type_index == 4)) || (residual_handle_type_index == 7)) || (64 <= residual_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual expected pointer or tensor handle");
    return -1;
  }
  int32_t residual_out_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((residual_out_handle_type_index == 0) || (residual_out_handle_type_index == 4)) || (residual_out_handle_type_index == 7)) || (64 <= residual_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual_out expected pointer or tensor handle");
    return -1;
  }
  int32_t sf_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((sf_handle_type_index == 0) || (sf_handle_type_index == 4)) || (sf_handle_type_index == 7)) || (64 <= sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf expected pointer or tensor handle");
    return -1;
  }
  int32_t shared_sf_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((shared_sf_handle_type_index == 0) || (shared_sf_handle_type_index == 4)) || (shared_sf_handle_type_index == 7)) || (64 <= shared_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf expected pointer or tensor handle");
    return -1;
  }
  int32_t y_origin_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((y_origin_handle_type_index == 0) || (y_origin_handle_type_index == 4)) || (y_origin_handle_type_index == 7)) || (64 <= y_origin_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y_origin expected pointer or tensor handle");
    return -1;
  }
  void* x_handle = ((x_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* y_handle = ((y_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* w_handle = ((w_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* residual_handle = ((residual_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* residual_out_handle = ((residual_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* sf_handle = ((sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* shared_sf_handle = ((shared_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* y_origin_handle = ((y_origin_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  bool _norm_x_is_null = (x_handle == NULL);
  if (!(!_norm_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.x is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_y_is_null = (y_handle == NULL);
  if (!(!_norm_y_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.y is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_w_is_null = (w_handle == NULL);
  if (!(!_norm_w_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.w is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_residual_is_null = (residual_handle == NULL);
  if (!(!_norm_residual_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.residual is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_residual_out_is_null = (residual_out_handle == NULL);
  if (!(!_norm_residual_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.residual_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_sf_is_null = (sf_handle == NULL);
  if (!(!_norm_sf_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.sf is expected to have non-NULL pointer");
    return -1;
  }
  bool _norm_shared_sf_is_null = (shared_sf_handle == NULL);
  bool _norm_y_origin_is_null = (y_origin_handle == NULL);
  if (!(!_norm_y_origin_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_norm.y_origin is expected to have non-NULL pointer");
    return -1;
  }
  void* _norm_x_shape = (((DLTensor*)x_handle)[0].shape);
  void* _norm_y_shape = (((DLTensor*)y_handle)[0].shape);
  void* _norm_w_shape = (((DLTensor*)w_handle)[0].shape);
  void* _norm_residual_shape = (((DLTensor*)residual_handle)[0].shape);
  void* _norm_residual_out_shape = (((DLTensor*)residual_out_handle)[0].shape);
  void* _norm_sf_shape = (((DLTensor*)sf_handle)[0].shape);
  void* condval;
  if (!_norm_shared_sf_is_null) {
    condval = (((DLTensor*)shared_sf_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _norm_shared_sf_shape = condval;
  void* _norm_y_origin_shape = (((DLTensor*)y_origin_handle)[0].shape);
  if (!(((((DLTensor*)x_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input x ndim mismatch, expected 3", (long long)((((DLTensor*)x_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable batch requires at least one non-null buffer among: _norm.x, _norm.y, _norm.residual, _norm.residual_out, _norm.sf, _norm.shared_sf, _norm.y_origin");
    return -1;
  }
  int32_t batch = ((int32_t)((int64_t*)_norm_x_shape)[0]);
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable seqlen requires at least one non-null buffer among: _norm.x, _norm.y, _norm.residual, _norm.residual_out, _norm.sf, _norm.shared_sf, _norm.y_origin");
    return -1;
  }
  int32_t seqlen = ((int32_t)((int64_t*)_norm_x_shape)[1]);
  void* _norm_x_strides = (((DLTensor*)x_handle)[0].strides);
  int32_t condval_1;
  if ((_norm_x_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_norm_x_strides)[0]);
  }
  int32_t x_stride_b = condval_1;
  int32_t dev_id = (((DLTensor*)x_handle)[0].device.device_id);
  void* x = (((DLTensor*)x_handle)[0].data);
  if (!(((((DLTensor*)y_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y ndim mismatch, expected 3", (long long)((((DLTensor*)y_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_y_strides = (((DLTensor*)y_handle)[0].strides);
  int32_t condval_2;
  if ((_norm_y_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_norm_y_strides)[0]);
  }
  int32_t y_stride_b = condval_2;
  void* y = (((DLTensor*)y_handle)[0].data);
  if (!(((((DLTensor*)w_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w ndim mismatch, expected 1", (long long)((((DLTensor*)w_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_w_strides = (((DLTensor*)w_handle)[0].strides);
  void* w = (((DLTensor*)w_handle)[0].data);
  if (!(((((DLTensor*)residual_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual ndim mismatch, expected 3", (long long)((((DLTensor*)residual_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_residual_strides = (((DLTensor*)residual_handle)[0].strides);
  int32_t condval_3;
  if ((_norm_residual_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_norm_residual_strides)[0]);
  }
  int32_t residual_stride_b = condval_3;
  void* residual = (((DLTensor*)residual_handle)[0].data);
  if (!(((((DLTensor*)residual_out_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out ndim mismatch, expected 3", (long long)((((DLTensor*)residual_out_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_residual_out_strides = (((DLTensor*)residual_out_handle)[0].strides);
  int32_t condval_4;
  if ((_norm_residual_out_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_norm_residual_out_strides)[0]);
  }
  int32_t residual_out_stride_b = condval_4;
  void* residual_out = (((DLTensor*)residual_out_handle)[0].data);
  if (!(((((DLTensor*)sf_handle)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf ndim mismatch, expected 4", (long long)((((DLTensor*)sf_handle)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_sf_strides = (((DLTensor*)sf_handle)[0].strides);
  void* sf = (((DLTensor*)sf_handle)[0].data);
  if (!((_norm_shared_sf_is_null || ((((DLTensor*)shared_sf_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf ndim mismatch, expected 3");
    return -1;
  }
  void* condval_5;
  if (!_norm_shared_sf_is_null) {
    condval_5 = (((DLTensor*)shared_sf_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__1)));
  }
  void* _norm_shared_sf_strides = condval_5;
  void* condval_6;
  if (!_norm_shared_sf_is_null) {
    condval_6 = (((DLTensor*)shared_sf_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__2)));
  }
  void* shared_sf = condval_6;
  if (!(((((DLTensor*)y_origin_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin ndim mismatch, expected 3", (long long)((((DLTensor*)y_origin_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _norm_y_origin_strides = (((DLTensor*)y_origin_handle)[0].strides);
  int32_t condval_7;
  if ((_norm_y_origin_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_norm_y_origin_strides)[0]);
  }
  int32_t y_origin_stride_b = condval_7;
  void* y_origin = (((DLTensor*)y_origin_handle)[0].data);
  if (!(((((((DLTensor*)x_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[2]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[2])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_norm_x_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_norm_x_strides)[2]);
  }
  if (!((condval_8 == 1))) {
    int32_t condval_9;
    if ((_norm_x_strides == NULL)) {
      condval_9 = 1;
    } else {
      condval_9 = ((int32_t)((int64_t*)_norm_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input x strides[2] violates packed ABI constraint", (long long)(condval_9), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_norm_x_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_norm_x_strides)[1]);
  }
  if (!(((condval_10 == 4096) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input x strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(x == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input x data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)y_handle)[0].dtype.code) == (uint8_t)10) && ((((DLTensor*)y_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)y_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y dtype mismatch, expected float8_e4m3fn");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[0]) == ((int32_t)((int64_t*)_norm_y_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[0])), (long long)(((int32_t)((int64_t*)_norm_y_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[1]) == ((int32_t)((int64_t*)_norm_y_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[1])), (long long)(((int32_t)((int64_t*)_norm_y_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_y_shape)[2]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_y_shape)[2])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_norm_y_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_norm_y_strides)[2]);
  }
  if (!((condval_11 == 1))) {
    int32_t condval_12;
    if ((_norm_y_strides == NULL)) {
      condval_12 = 1;
    } else {
      condval_12 = ((int32_t)((int64_t*)_norm_y_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y strides[2] violates packed ABI constraint", (long long)(condval_12), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_norm_y_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_norm_y_strides)[1]);
  }
  if (!(((condval_13 == 4096) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)y_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)y_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)y_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y device_id violates packed ABI constraint", (long long)((((DLTensor*)y_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)y_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y device_type mismatch, expected cuda", (long long)((((DLTensor*)y_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(y == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)w_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)w_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)w_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input w dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_w_shape)[0]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_w_shape)[0])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_norm_w_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_norm_w_strides)[0]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_norm_w_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_norm_w_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w strides[0] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)w_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)w_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)w_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w device_id violates packed ABI constraint", (long long)((((DLTensor*)w_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)w_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input w device_type mismatch, expected cuda", (long long)((((DLTensor*)w_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(w == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input w data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)residual_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)residual_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)residual_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[0]) == ((int32_t)((int64_t*)_norm_residual_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[0])), (long long)(((int32_t)((int64_t*)_norm_residual_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[1]) == ((int32_t)((int64_t*)_norm_residual_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[1])), (long long)(((int32_t)((int64_t*)_norm_residual_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_residual_shape)[2]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_residual_shape)[2])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_norm_residual_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_norm_residual_strides)[2]);
  }
  if (!((condval_16 == 1))) {
    int32_t condval_17;
    if ((_norm_residual_strides == NULL)) {
      condval_17 = 1;
    } else {
      condval_17 = ((int32_t)((int64_t*)_norm_residual_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual strides[2] violates packed ABI constraint", (long long)(condval_17), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((_norm_residual_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_norm_residual_strides)[1]);
  }
  if (!(((condval_18 == 4096) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)residual_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)residual_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)residual_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual device_id violates packed ABI constraint", (long long)((((DLTensor*)residual_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)residual_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual device_type mismatch, expected cuda", (long long)((((DLTensor*)residual_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(residual == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)residual_out_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)residual_out_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)residual_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual_out dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[0]) == ((int32_t)((int64_t*)_norm_residual_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[0])), (long long)(((int32_t)((int64_t*)_norm_residual_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[1]) == ((int32_t)((int64_t*)_norm_residual_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[1])), (long long)(((int32_t)((int64_t*)_norm_residual_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_residual_out_shape)[2]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_residual_out_shape)[2])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((_norm_residual_out_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)_norm_residual_out_strides)[2]);
  }
  if (!((condval_19 == 1))) {
    int32_t condval_20;
    if ((_norm_residual_out_strides == NULL)) {
      condval_20 = 1;
    } else {
      condval_20 = ((int32_t)((int64_t*)_norm_residual_out_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out strides[2] violates packed ABI constraint", (long long)(condval_20), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_norm_residual_out_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_norm_residual_out_strides)[1]);
  }
  if (!(((condval_21 == 4096) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual_out strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)residual_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)residual_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)residual_out_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out device_id violates packed ABI constraint", (long long)((((DLTensor*)residual_out_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)residual_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input residual_out device_type mismatch, expected cuda", (long long)((((DLTensor*)residual_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(residual_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input residual_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sf_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)sf_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)sf_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf dtype mismatch, expected uint8");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[0]) == ((int32_t)((int64_t*)_norm_sf_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[0])), (long long)(((int32_t)((int64_t*)_norm_sf_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[1]) == ((int32_t)((int64_t*)_norm_sf_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[1])), (long long)(((int32_t)((int64_t*)_norm_sf_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_sf_shape)[2]) == 8))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_sf_shape)[2])), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_sf_shape)[3]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_sf_shape)[3])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((_norm_sf_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_norm_sf_strides)[3]);
  }
  if (!((condval_22 == 1))) {
    int32_t condval_23;
    if ((_norm_sf_strides == NULL)) {
      condval_23 = 1;
    } else {
      condval_23 = ((int32_t)((int64_t*)_norm_sf_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf strides[3] violates packed ABI constraint", (long long)(condval_23), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if ((_norm_sf_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_norm_sf_strides)[2]);
  }
  if (!((((((seqlen + 3) >> 2) * 16) == condval_24) || (((seqlen + 3) >> 2) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_25;
  if ((_norm_sf_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_norm_sf_strides)[1]);
  }
  if (!(((condval_25 == 4) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_26;
  if ((_norm_sf_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_norm_sf_strides)[0]);
  }
  if (!(((((((seqlen + 3) >> 2) * 128) == condval_26) || (((seqlen + 3) >> 2) == 0)) || (batch == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sf_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sf_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sf_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf device_id violates packed ABI constraint", (long long)((((DLTensor*)sf_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sf_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input sf device_type mismatch, expected cuda", (long long)((((DLTensor*)sf_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input sf data pointer is NULL");
    return -1;
  }
  uint8_t condval_27;
  if (!_norm_shared_sf_is_null) {
    condval_27 = (((DLTensor*)shared_sf_handle)[0].dtype.code);
  } else {
    condval_27 = (uint8_t)4;
  }
  uint8_t condval_28;
  if (!_norm_shared_sf_is_null) {
    condval_28 = (((DLTensor*)shared_sf_handle)[0].dtype.bits);
  } else {
    condval_28 = (uint8_t)16;
  }
  uint16_t condval_29;
  if (!_norm_shared_sf_is_null) {
    condval_29 = (((DLTensor*)shared_sf_handle)[0].dtype.lanes);
  } else {
    condval_29 = (uint16_t)1;
  }
  if (!((_norm_shared_sf_is_null || (((condval_27 == (uint8_t)4) && (condval_28 == (uint8_t)16)) && (condval_29 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_30;
  if (!_norm_shared_sf_is_null) {
    condval_30 = ((int32_t)((int64_t*)_norm_shared_sf_shape)[0]);
  } else {
    condval_30 = 0;
  }
  if (!((_norm_shared_sf_is_null || (((int32_t)((int64_t*)_norm_x_shape)[0]) == condval_30)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_31;
  if (!_norm_shared_sf_is_null) {
    condval_31 = ((int32_t)((int64_t*)_norm_shared_sf_shape)[1]);
  } else {
    condval_31 = 0;
  }
  if (!((_norm_shared_sf_is_null || (((int32_t)((int64_t*)_norm_x_shape)[1]) == condval_31)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_32;
  if (!_norm_shared_sf_is_null) {
    condval_32 = ((int32_t)((int64_t*)_norm_shared_sf_shape)[2]);
  } else {
    condval_32 = 0;
  }
  if (!((_norm_shared_sf_is_null || (condval_32 == 4096)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_33;
  if ((_norm_shared_sf_strides == NULL)) {
    condval_33 = 1;
  } else {
    condval_33 = ((int32_t)((int64_t*)_norm_shared_sf_strides)[2]);
  }
  if (!((_norm_shared_sf_is_null || (condval_33 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_34;
  if ((_norm_shared_sf_strides == NULL)) {
    condval_34 = 1;
  } else {
    condval_34 = ((int32_t)((int64_t*)_norm_shared_sf_strides)[1]);
  }
  if (!(((_norm_shared_sf_is_null || (condval_34 == 4096)) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_35;
  if ((_norm_x_strides == NULL)) {
    condval_35 = 1;
  } else {
    condval_35 = ((int32_t)((int64_t*)_norm_x_strides)[0]);
  }
  int32_t condval_36;
  if ((_norm_shared_sf_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)_norm_shared_sf_strides)[0]);
  }
  int32_t condval_37;
  if ((_norm_x_strides == NULL)) {
    condval_37 = 1;
  } else {
    condval_37 = ((int32_t)((int64_t*)_norm_x_strides)[0]);
  }
  if (!((((_norm_shared_sf_is_null || (condval_35 == condval_36)) || (condval_37 == 0)) || (batch == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_38;
  if (!_norm_shared_sf_is_null) {
    condval_38 = (((DLTensor*)shared_sf_handle)[0].byte_offset);
  } else {
    condval_38 = (uint64_t)0;
  }
  if (!((_norm_shared_sf_is_null || ((uint64_t)0 == condval_38)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_39;
  if (!_norm_shared_sf_is_null) {
    condval_39 = (((DLTensor*)shared_sf_handle)[0].device.device_id);
  } else {
    condval_39 = 0;
  }
  if (!((_norm_shared_sf_is_null || (condval_39 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_40;
  if (!_norm_shared_sf_is_null) {
    condval_40 = (((DLTensor*)shared_sf_handle)[0].device.device_type);
  } else {
    condval_40 = 0;
  }
  if (!((_norm_shared_sf_is_null || (condval_40 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!((((_norm_shared_sf_is_null || (batch == 0)) || (seqlen == 0)) || !(shared_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input shared_sf data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)y_origin_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)y_origin_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)y_origin_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y_origin dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[0]) == ((int32_t)((int64_t*)_norm_y_origin_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[0])), (long long)(((int32_t)((int64_t*)_norm_y_origin_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_x_shape)[1]) == ((int32_t)((int64_t*)_norm_y_origin_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_x_shape)[1])), (long long)(((int32_t)((int64_t*)_norm_y_origin_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_norm_y_origin_shape)[2]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_norm_y_origin_shape)[2])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_41;
  if ((_norm_y_origin_strides == NULL)) {
    condval_41 = 1;
  } else {
    condval_41 = ((int32_t)((int64_t*)_norm_y_origin_strides)[2]);
  }
  if (!((condval_41 == 1))) {
    int32_t condval_42;
    if ((_norm_y_origin_strides == NULL)) {
      condval_42 = 1;
    } else {
      condval_42 = ((int32_t)((int64_t*)_norm_y_origin_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin strides[2] violates packed ABI constraint", (long long)(condval_42), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_43;
  if ((_norm_y_origin_strides == NULL)) {
    condval_43 = 1;
  } else {
    condval_43 = ((int32_t)((int64_t*)_norm_y_origin_strides)[1]);
  }
  if (!(((condval_43 == 4096) || (seqlen == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y_origin strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)y_origin_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)y_origin_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)y_origin_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin device_id violates packed ABI constraint", (long long)((((DLTensor*)y_origin_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)y_origin_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _norm input y_origin device_type mismatch, expected cuda", (long long)((((DLTensor*)y_origin_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch == 0) || (seqlen == 0)) || !(y_origin == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _norm input y_origin data pointer is NULL");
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
  if (!(((x_stride_b % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: x_stride_b % 16 == 0", (long long)((x_stride_b % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (!(((y_stride_b % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: y_stride_b % 16 == 0", (long long)((y_stride_b % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (!(((residual_stride_b % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: residual_stride_b % 16 == 0", (long long)((residual_stride_b % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (!(((residual_out_stride_b % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: residual_out_stride_b % 16 == 0", (long long)((residual_out_stride_b % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (!(((y_origin_stride_b % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: y_origin_stride_b % 16 == 0", (long long)((y_origin_stride_b % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (residual == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = residual;
  if (residual_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = residual_out;
  if (sf == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = sf;
  if (w == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = w;
  if (x == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = x;
  if (y == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = y;
  if (y_origin == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = y_origin;
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)batch);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)residual_out_stride_b);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)residual_stride_b);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)seqlen);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)x_stride_b);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)y_origin_stride_b);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)y_stride_b);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)seqlen);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)512);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = (int64_t)0;
  if (_norm_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_norm_kernel", &_norm_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_norm_kernel_packed, (TVMFFIAny*) stack_ffi_any, 19, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__norm(self, args, num_args, result);
}
