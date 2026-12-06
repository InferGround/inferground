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
static void* _confidence_head_fused_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__confidence_head_fused(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__confidence_head_fused(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[14];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_confidence_head_fused: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_confidence_head_fused: args pointer is NULL");
    return -1;
  }
  int32_t x0_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x0_handle_type_index == 0) || (x0_handle_type_index == 4)) || (x0_handle_type_index == 7)) || (64 <= x0_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x0 expected pointer or tensor handle");
    return -1;
  }
  int32_t x1_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((x1_handle_type_index == 0) || (x1_handle_type_index == 4)) || (x1_handle_type_index == 7)) || (64 <= x1_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x1 expected pointer or tensor handle");
    return -1;
  }
  int32_t weight_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((weight_handle_type_index == 0) || (weight_handle_type_index == 4)) || (weight_handle_type_index == 7)) || (64 <= weight_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input weight expected pointer or tensor handle");
    return -1;
  }
  int32_t out_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((out_handle_type_index == 0) || (out_handle_type_index == 4)) || (out_handle_type_index == 7)) || (64 <= out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input out expected pointer or tensor handle");
    return -1;
  }
  int32_t temp_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!((((temp_type_index == 3) || (temp_type_index == 1)) || (temp_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused scalar temp expected float");
    return -1;
  }
  void* x0_handle = ((x0_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* x1_handle = ((x1_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* weight_handle = ((weight_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* out_handle = ((out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  float temp = ((temp_type_index == 3) ? ((float)(((TVMFFIAny*)args)[4].v_float64)) : ((float)(((TVMFFIAny*)args)[4].v_int64)));
  bool _confidence_head_fused_x0_is_null = (x0_handle == NULL);
  if (!(!_confidence_head_fused_x0_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_confidence_head_fused.x0 is expected to have non-NULL pointer");
    return -1;
  }
  bool _confidence_head_fused_x1_is_null = (x1_handle == NULL);
  if (!(!_confidence_head_fused_x1_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_confidence_head_fused.x1 is expected to have non-NULL pointer");
    return -1;
  }
  bool _confidence_head_fused_weight_is_null = (weight_handle == NULL);
  if (!(!_confidence_head_fused_weight_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_confidence_head_fused.weight is expected to have non-NULL pointer");
    return -1;
  }
  bool _confidence_head_fused_out_is_null = (out_handle == NULL);
  if (!(!_confidence_head_fused_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_confidence_head_fused.out is expected to have non-NULL pointer");
    return -1;
  }
  void* _confidence_head_fused_x0_shape = (((DLTensor*)x0_handle)[0].shape);
  void* _confidence_head_fused_x1_shape = (((DLTensor*)x1_handle)[0].shape);
  void* _confidence_head_fused_weight_shape = (((DLTensor*)weight_handle)[0].shape);
  void* _confidence_head_fused_out_shape = (((DLTensor*)out_handle)[0].shape);
  if (!(((((DLTensor*)x0_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x0 ndim mismatch, expected 2", (long long)((((DLTensor*)x0_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n requires at least one non-null buffer among: _confidence_head_fused.x0, _confidence_head_fused.x1, _confidence_head_fused.out");
    return -1;
  }
  int32_t n = ((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[0]);
  void* _confidence_head_fused_x0_strides = (((DLTensor*)x0_handle)[0].strides);
  int32_t condval;
  if ((_confidence_head_fused_x0_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_confidence_head_fused_x0_strides)[0]);
  }
  int32_t hidden_stride = condval;
  int32_t dev_id = (((DLTensor*)x0_handle)[0].device.device_id);
  void* x0 = (((DLTensor*)x0_handle)[0].data);
  if (!(((((DLTensor*)x1_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 ndim mismatch, expected 2", (long long)((((DLTensor*)x1_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _confidence_head_fused_x1_strides = (((DLTensor*)x1_handle)[0].strides);
  void* x1 = (((DLTensor*)x1_handle)[0].data);
  if (!(((((DLTensor*)weight_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight ndim mismatch, expected 1", (long long)((((DLTensor*)weight_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _confidence_head_fused_weight_strides = (((DLTensor*)weight_handle)[0].strides);
  void* weight = (((DLTensor*)weight_handle)[0].data);
  if (!(((((DLTensor*)out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input out ndim mismatch, expected 1", (long long)((((DLTensor*)out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _confidence_head_fused_out_strides = (((DLTensor*)out_handle)[0].strides);
  int32_t condval_1;
  if ((_confidence_head_fused_out_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_confidence_head_fused_out_strides)[0]);
  }
  int32_t out_stride = condval_1;
  void* out = (((DLTensor*)out_handle)[0].data);
  if (!(((((((DLTensor*)x0_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x0_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x0_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x0 dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[1]) == 2048))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x0 shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[1])), (long long)(2048));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_confidence_head_fused_x0_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_confidence_head_fused_x0_strides)[1]);
  }
  if (!((condval_2 == 1))) {
    int32_t condval_3;
    if ((_confidence_head_fused_x0_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_confidence_head_fused_x0_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x0 strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x0_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x0 byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x0_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x0_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x0 device_type mismatch, expected cuda", (long long)((((DLTensor*)x0_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(x0 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x0 data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)x1_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x1_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x1_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x1 dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[0]) == ((int32_t)((int64_t*)_confidence_head_fused_x1_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[0])), (long long)(((int32_t)((int64_t*)_confidence_head_fused_x1_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_confidence_head_fused_x1_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_confidence_head_fused_x1_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_confidence_head_fused_x1_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_confidence_head_fused_x1_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_confidence_head_fused_x1_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_confidence_head_fused_x1_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_confidence_head_fused_x1_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_confidence_head_fused_x1_strides)[0]);
  }
  if (!(((condval_6 == 64) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x1 strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x1_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x1_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x1_handle)[0].device.device_id) == (((DLTensor*)x0_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 device_id violates packed ABI constraint", (long long)((((DLTensor*)x1_handle)[0].device.device_id)), (long long)((((DLTensor*)x0_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x1_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input x1 device_type mismatch, expected cuda", (long long)((((DLTensor*)x1_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(x1 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input x1 data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)weight_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)weight_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)weight_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input weight dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_confidence_head_fused_weight_shape)[0]) == 2112))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_confidence_head_fused_weight_shape)[0])), (long long)(2112));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_confidence_head_fused_weight_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_confidence_head_fused_weight_strides)[0]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_confidence_head_fused_weight_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_confidence_head_fused_weight_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight strides[0] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)weight_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)weight_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_handle)[0].device.device_id) == (((DLTensor*)x0_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight device_id violates packed ABI constraint", (long long)((((DLTensor*)weight_handle)[0].device.device_id)), (long long)((((DLTensor*)x0_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input weight device_type mismatch, expected cuda", (long long)((((DLTensor*)weight_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(weight == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input weight data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input out dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[0]) == ((int32_t)((int64_t*)_confidence_head_fused_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_confidence_head_fused_x0_shape)[0])), (long long)(((int32_t)((int64_t*)_confidence_head_fused_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_id) == (((DLTensor*)x0_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input out device_id violates packed ABI constraint", (long long)((((DLTensor*)out_handle)[0].device.device_id)), (long long)((((DLTensor*)x0_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _confidence_head_fused input out device_type mismatch, expected cuda", (long long)((((DLTensor*)out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _confidence_head_fused input out data pointer is NULL");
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
  if (!(((hidden_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: hidden_stride % 8 == 0", (long long)((hidden_stride % 8)), (long long)(0));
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
  if (weight == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = weight;
  if (x0 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = x0;
  if (x1 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = x1;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)hidden_stride);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)out_stride);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 3;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_float64) = ((double)temp);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)512);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = (int64_t)0;
  if (_confidence_head_fused_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_confidence_head_fused_kernel", &_confidence_head_fused_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_confidence_head_fused_kernel_packed, (TVMFFIAny*) stack_ffi_any, 13, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__confidence_head_fused(self, args, num_args, result);
}
