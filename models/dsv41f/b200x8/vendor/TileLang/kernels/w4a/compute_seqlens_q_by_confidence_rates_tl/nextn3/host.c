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
static void* _compute_seqlens_q_by_confidence_rates_kernel_packed = NULL;
static void* _compute_seqlens_q_by_confidence_rates_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compute_seqlens_q_by_confidence_rates(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compute_seqlens_q_by_confidence_rates(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[10];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_compute_seqlens_q_by_confidence_rates: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_q_by_confidence_rates: args pointer is NULL");
    return -1;
  }
  int32_t remap_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((remap_handle_type_index == 0) || (remap_handle_type_index == 4)) || (remap_handle_type_index == 7)) || (64 <= remap_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input remap expected pointer or tensor handle");
    return -1;
  }
  int32_t prev_confidence_rates_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((prev_confidence_rates_handle_type_index == 0) || (prev_confidence_rates_handle_type_index == 4)) || (prev_confidence_rates_handle_type_index == 7)) || (64 <= prev_confidence_rates_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates expected pointer or tensor handle");
    return -1;
  }
  int32_t cum_rates_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((cum_rates_handle_type_index == 0) || (cum_rates_handle_type_index == 4)) || (cum_rates_handle_type_index == 7)) || (64 <= cum_rates_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlens_q_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((seqlens_q_handle_type_index == 0) || (seqlens_q_handle_type_index == 4)) || (seqlens_q_handle_type_index == 7)) || (64 <= seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t total_q_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((total_q_type_index == 1) || (total_q_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates scalar total_q expected integer");
    return -1;
  }
  void* remap_handle = ((remap_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* prev_confidence_rates_handle = ((prev_confidence_rates_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* cum_rates_handle = ((cum_rates_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* seqlens_q_handle = ((seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  int32_t total_q = ((int32_t)(((TVMFFIAny*)args)[4].v_int64));
  bool _compute_seqlens_q_by_confidence_rates_remap_is_null = (remap_handle == NULL);
  if (!(!_compute_seqlens_q_by_confidence_rates_remap_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_q_by_confidence_rates.remap is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_q_by_confidence_rates_prev_confidence_rates_is_null = (prev_confidence_rates_handle == NULL);
  if (!(!_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_q_by_confidence_rates.prev_confidence_rates is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_q_by_confidence_rates_cum_rates_is_null = (cum_rates_handle == NULL);
  if (!(!_compute_seqlens_q_by_confidence_rates_cum_rates_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_q_by_confidence_rates.cum_rates is expected to have non-NULL pointer");
    return -1;
  }
  bool _compute_seqlens_q_by_confidence_rates_seqlens_q_is_null = (seqlens_q_handle == NULL);
  if (!(!_compute_seqlens_q_by_confidence_rates_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compute_seqlens_q_by_confidence_rates.seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  void* _compute_seqlens_q_by_confidence_rates_remap_shape = (((DLTensor*)remap_handle)[0].shape);
  void* _compute_seqlens_q_by_confidence_rates_prev_confidence_rates_shape = (((DLTensor*)prev_confidence_rates_handle)[0].shape);
  void* _compute_seqlens_q_by_confidence_rates_cum_rates_shape = (((DLTensor*)cum_rates_handle)[0].shape);
  void* _compute_seqlens_q_by_confidence_rates_seqlens_q_shape = (((DLTensor*)seqlens_q_handle)[0].shape);
  if (!(((((DLTensor*)remap_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input remap ndim mismatch, expected 1", (long long)((((DLTensor*)remap_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_seqs requires at least one non-null buffer among: _compute_seqlens_q_by_confidence_rates.remap, _compute_seqlens_q_by_confidence_rates.cum_rates, _compute_seqlens_q_by_confidence_rates.seqlens_q");
    return -1;
  }
  int32_t num_seqs = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_shape)[0]);
  void* _compute_seqlens_q_by_confidence_rates_remap_strides = (((DLTensor*)remap_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)remap_handle)[0].device.device_id);
  void* remap = (((DLTensor*)remap_handle)[0].data);
  if (!(((((DLTensor*)prev_confidence_rates_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates ndim mismatch, expected 2", (long long)((((DLTensor*)prev_confidence_rates_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t n_prev_seq = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_shape)[0]);
  void* _compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides = (((DLTensor*)prev_confidence_rates_handle)[0].strides);
  void* prev_confidence_rates = (((DLTensor*)prev_confidence_rates_handle)[0].data);
  if (!(((((DLTensor*)cum_rates_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates ndim mismatch, expected 2", (long long)((((DLTensor*)cum_rates_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compute_seqlens_q_by_confidence_rates_cum_rates_strides = (((DLTensor*)cum_rates_handle)[0].strides);
  void* cum_rates = (((DLTensor*)cum_rates_handle)[0].data);
  if (!(((((DLTensor*)seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compute_seqlens_q_by_confidence_rates_seqlens_q_strides = (((DLTensor*)seqlens_q_handle)[0].strides);
  void* seqlens_q = (((DLTensor*)seqlens_q_handle)[0].data);
  if (!(((((((DLTensor*)remap_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)remap_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)remap_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input remap dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval;
  if ((_compute_seqlens_q_by_confidence_rates_remap_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_strides)[0]);
  }
  if (!(((condval == 1) || (num_seqs == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input remap strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)remap_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input remap byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)remap_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)remap_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input remap device_type mismatch, expected cuda", (long long)((((DLTensor*)remap_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_seqs == 0) || !(remap == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input remap data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)prev_confidence_rates_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)prev_confidence_rates_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)prev_confidence_rates_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides)[1]);
  }
  if (!((condval_1 == 1))) {
    int32_t condval_2;
    if ((_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides == NULL)) {
      condval_2 = 1;
    } else {
      condval_2 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates strides[1] violates packed ABI constraint", (long long)(condval_2), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_prev_confidence_rates_strides)[0]);
  }
  if (!(((condval_3 == 3) || (n_prev_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)prev_confidence_rates_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)prev_confidence_rates_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_confidence_rates_handle)[0].device.device_id) == (((DLTensor*)remap_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates device_id violates packed ABI constraint", (long long)((((DLTensor*)prev_confidence_rates_handle)[0].device.device_id)), (long long)((((DLTensor*)remap_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_confidence_rates_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates device_type mismatch, expected cuda", (long long)((((DLTensor*)prev_confidence_rates_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_prev_seq == 0) || !(prev_confidence_rates == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input prev_confidence_rates data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cum_rates_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)cum_rates_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cum_rates_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_shape)[0]) == ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_shape)[0])), (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_compute_seqlens_q_by_confidence_rates_cum_rates_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_compute_seqlens_q_by_confidence_rates_cum_rates_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_compute_seqlens_q_by_confidence_rates_cum_rates_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_cum_rates_strides)[0]);
  }
  if (!(((condval_6 == 3) || (num_seqs == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cum_rates_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cum_rates_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cum_rates_handle)[0].device.device_id) == (((DLTensor*)remap_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates device_id violates packed ABI constraint", (long long)((((DLTensor*)cum_rates_handle)[0].device.device_id)), (long long)((((DLTensor*)remap_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cum_rates_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates device_type mismatch, expected cuda", (long long)((((DLTensor*)cum_rates_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_seqs == 0) || !(cum_rates == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input cum_rates data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_shape)[0]) == ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_seqlens_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_remap_shape)[0])), (long long)(((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_seqlens_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_compute_seqlens_q_by_confidence_rates_seqlens_q_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_compute_seqlens_q_by_confidence_rates_seqlens_q_strides)[0]);
  }
  if (!(((condval_7 == 1) || (num_seqs == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_id) == (((DLTensor*)remap_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q device_id violates packed ABI constraint", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)), (long long)((((DLTensor*)remap_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_seqs == 0) || !(seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compute_seqlens_q_by_confidence_rates input seqlens_q data pointer is NULL");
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
  if (cum_rates == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cum_rates;
  if (prev_confidence_rates == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = prev_confidence_rates;
  if (remap == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = remap;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)n_prev_seq);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_seqs);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)num_seqs);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (_compute_seqlens_q_by_confidence_rates_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_compute_seqlens_q_by_confidence_rates_kernel", &_compute_seqlens_q_by_confidence_rates_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_compute_seqlens_q_by_confidence_rates_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
    return -1;
  }
  if (cum_rates == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cum_rates;
  if (seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = seqlens_q;
  (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = ((int64_t)num_seqs);
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_seqs);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)512);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (_compute_seqlens_q_by_confidence_rates_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_compute_seqlens_q_by_confidence_rates_kernel_1", &_compute_seqlens_q_by_confidence_rates_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_compute_seqlens_q_by_confidence_rates_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__compute_seqlens_q_by_confidence_rates(self, args, num_args, result);
}
