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
static void* _prepare_cp_mirror_kernel_packed = NULL;
static void* _prepare_cp_mirror_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_cp_mirror(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_cp_mirror(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[16];
  void* stack_ffi_any = stack;
  if (!((num_args == 8))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_prepare_cp_mirror: num_args should be 8", (long long)(num_args), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror: args pointer is NULL");
    return -1;
  }
  int32_t cu_seqlens_q_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((cu_seqlens_q_handle_type_index == 0) || (cu_seqlens_q_handle_type_index == 4)) || (cu_seqlens_q_handle_type_index == 7)) || (64 <= cu_seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlens_k_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((cu_seqlens_k_handle_type_index == 0) || (cu_seqlens_k_handle_type_index == 4)) || (cu_seqlens_k_handle_type_index == 7)) || (64 <= cu_seqlens_k_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_k expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_lens_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((cu_lens_handle_type_index == 0) || (cu_lens_handle_type_index == 4)) || (cu_lens_handle_type_index == 7)) || (64 <= cu_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t mirror_cp_reverse_index_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((mirror_cp_reverse_index_handle_type_index == 0) || (mirror_cp_reverse_index_handle_type_index == 4)) || (mirror_cp_reverse_index_handle_type_index == 7)) || (64 <= mirror_cp_reverse_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_reverse_index expected pointer or tensor handle");
    return -1;
  }
  int32_t mirror_cp_index_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((mirror_cp_index_handle_type_index == 0) || (mirror_cp_index_handle_type_index == 4)) || (mirror_cp_index_handle_type_index == 7)) || (64 <= mirror_cp_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_index expected pointer or tensor handle");
    return -1;
  }
  int32_t ks_out_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((ks_out_handle_type_index == 0) || (ks_out_handle_type_index == 4)) || (ks_out_handle_type_index == 7)) || (64 <= ks_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ks_out expected pointer or tensor handle");
    return -1;
  }
  int32_t ke_out_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((ke_out_handle_type_index == 0) || (ke_out_handle_type_index == 4)) || (ke_out_handle_type_index == 7)) || (64 <= ke_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ke_out expected pointer or tensor handle");
    return -1;
  }
  int32_t cp_rank_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((cp_rank_type_index == 1) || (cp_rank_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror scalar cp_rank expected integer");
    return -1;
  }
  void* cu_seqlens_q_handle = ((cu_seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* cu_seqlens_k_handle = ((cu_seqlens_k_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* cu_lens_handle = ((cu_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* mirror_cp_reverse_index_handle = ((mirror_cp_reverse_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* mirror_cp_index_handle = ((mirror_cp_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* ks_out_handle = ((ks_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* ke_out_handle = ((ke_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  int32_t cp_rank = ((int32_t)(((TVMFFIAny*)args)[7].v_int64));
  bool _prepare_cp_mirror_cu_seqlens_q_is_null = (cu_seqlens_q_handle == NULL);
  if (!(!_prepare_cp_mirror_cu_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.cu_seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_cu_seqlens_k_is_null = (cu_seqlens_k_handle == NULL);
  if (!(!_prepare_cp_mirror_cu_seqlens_k_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.cu_seqlens_k is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_cu_lens_is_null = (cu_lens_handle == NULL);
  if (!(!_prepare_cp_mirror_cu_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.cu_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_mirror_cp_reverse_index_is_null = (mirror_cp_reverse_index_handle == NULL);
  if (!(!_prepare_cp_mirror_mirror_cp_reverse_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.mirror_cp_reverse_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_mirror_cp_index_is_null = (mirror_cp_index_handle == NULL);
  if (!(!_prepare_cp_mirror_mirror_cp_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.mirror_cp_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_ks_out_is_null = (ks_out_handle == NULL);
  if (!(!_prepare_cp_mirror_ks_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.ks_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_cp_mirror_ke_out_is_null = (ke_out_handle == NULL);
  if (!(!_prepare_cp_mirror_ke_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_cp_mirror.ke_out is expected to have non-NULL pointer");
    return -1;
  }
  void* _prepare_cp_mirror_cu_seqlens_q_shape = (((DLTensor*)cu_seqlens_q_handle)[0].shape);
  void* _prepare_cp_mirror_cu_seqlens_k_shape = (((DLTensor*)cu_seqlens_k_handle)[0].shape);
  void* _prepare_cp_mirror_cu_lens_shape = (((DLTensor*)cu_lens_handle)[0].shape);
  void* _prepare_cp_mirror_mirror_cp_reverse_index_shape = (((DLTensor*)mirror_cp_reverse_index_handle)[0].shape);
  void* _prepare_cp_mirror_mirror_cp_index_shape = (((DLTensor*)mirror_cp_index_handle)[0].shape);
  void* _prepare_cp_mirror_ks_out_shape = (((DLTensor*)ks_out_handle)[0].shape);
  void* _prepare_cp_mirror_ke_out_shape = (((DLTensor*)ke_out_handle)[0].shape);
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t batch_size = (((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_q_shape)[0]) - 1);
  void* _prepare_cp_mirror_cu_seqlens_q_strides = (((DLTensor*)cu_seqlens_q_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id);
  void* cu_seqlens_q = (((DLTensor*)cu_seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlens_k_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_k ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlens_k_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_cp_mirror_cu_seqlens_k_strides = (((DLTensor*)cu_seqlens_k_handle)[0].strides);
  void* cu_seqlens_k = (((DLTensor*)cu_seqlens_k_handle)[0].data);
  if (!(((((DLTensor*)cu_lens_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens ndim mismatch, expected 2", (long long)((((DLTensor*)cu_lens_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_cp_mirror_cu_lens_strides = (((DLTensor*)cu_lens_handle)[0].strides);
  void* cu_lens = (((DLTensor*)cu_lens_handle)[0].data);
  if (!(((((DLTensor*)mirror_cp_reverse_index_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_reverse_index ndim mismatch, expected 1", (long long)((((DLTensor*)mirror_cp_reverse_index_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_reverse_index_shape)[0]);
  void* _prepare_cp_mirror_mirror_cp_reverse_index_strides = (((DLTensor*)mirror_cp_reverse_index_handle)[0].strides);
  void* mirror_cp_reverse_index = (((DLTensor*)mirror_cp_reverse_index_handle)[0].data);
  if (!(((((DLTensor*)mirror_cp_index_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_index ndim mismatch, expected 1", (long long)((((DLTensor*)mirror_cp_index_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable output_len requires at least one non-null buffer among: _prepare_cp_mirror.mirror_cp_index, _prepare_cp_mirror.ks_out, _prepare_cp_mirror.ke_out");
    return -1;
  }
  int32_t output_len = ((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]);
  void* _prepare_cp_mirror_mirror_cp_index_strides = (((DLTensor*)mirror_cp_index_handle)[0].strides);
  void* mirror_cp_index = (((DLTensor*)mirror_cp_index_handle)[0].data);
  if (!(((((DLTensor*)ks_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out ndim mismatch, expected 2", (long long)((((DLTensor*)ks_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_cp_mirror_ks_out_strides = (((DLTensor*)ks_out_handle)[0].strides);
  void* ks_out = (((DLTensor*)ks_out_handle)[0].data);
  if (!(((((DLTensor*)ke_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out ndim mismatch, expected 2", (long long)((((DLTensor*)ke_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_cp_mirror_ke_out_strides = (((DLTensor*)ke_out_handle)[0].strides);
  void* ke_out = (((DLTensor*)ke_out_handle)[0].data);
  if (!(((((((DLTensor*)cu_seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_q_shape)[0]) == (batch_size + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_q_shape)[0])), (long long)((batch_size + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((_prepare_cp_mirror_cu_seqlens_q_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_q_strides)[0]);
  }
  if (!(((condval == 1) || (batch_size == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((batch_size == -1) || !(cu_seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlens_k_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlens_k_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_seqlens_k_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_k dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_k_shape)[0]) == (batch_size + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_k shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_k_shape)[0])), (long long)((batch_size + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_prepare_cp_mirror_cu_seqlens_k_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_prepare_cp_mirror_cu_seqlens_k_strides)[0]);
  }
  if (!(((condval_1 == 1) || (batch_size == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_k strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlens_k_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_k byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlens_k_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_k_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_k device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlens_k_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_k_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_seqlens_k device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlens_k_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((batch_size == -1) || !(cu_seqlens_k == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_seqlens_k data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_shape)[0]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_shape)[0])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_shape)[1]) == (batch_size + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_shape)[1])), (long long)((batch_size + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_prepare_cp_mirror_cu_lens_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_strides)[1]);
  }
  if (!(((condval_2 == 1) || (batch_size == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_lens strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_3;
  if ((_prepare_cp_mirror_cu_lens_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_prepare_cp_mirror_cu_lens_strides)[0]);
  }
  if (!((((batch_size + 1) == condval_3) || (batch_size == -1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_lens_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input cu_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((batch_size * 3) == -3) || !(cu_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input cu_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mirror_cp_reverse_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)mirror_cp_reverse_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mirror_cp_reverse_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_reverse_index dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_4;
  if ((_prepare_cp_mirror_mirror_cp_reverse_index_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_reverse_index_strides)[0]);
  }
  if (!(((condval_4 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_reverse_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mirror_cp_reverse_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_reverse_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mirror_cp_reverse_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mirror_cp_reverse_index_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_reverse_index device_id violates packed ABI constraint", (long long)((((DLTensor*)mirror_cp_reverse_index_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mirror_cp_reverse_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_reverse_index device_type mismatch, expected cuda", (long long)((((DLTensor*)mirror_cp_reverse_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(mirror_cp_reverse_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_reverse_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mirror_cp_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)mirror_cp_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mirror_cp_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_index dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_5;
  if ((_prepare_cp_mirror_mirror_cp_index_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_strides)[0]);
  }
  if (!(((condval_5 == 1) || (output_len == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mirror_cp_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mirror_cp_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mirror_cp_index_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_index device_id violates packed ABI constraint", (long long)((((DLTensor*)mirror_cp_index_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mirror_cp_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input mirror_cp_index device_type mismatch, expected cuda", (long long)((((DLTensor*)mirror_cp_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((output_len == 0) || !(mirror_cp_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input mirror_cp_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ks_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ks_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ks_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ks_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_shape)[0]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_shape)[0])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == ((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_prepare_cp_mirror_ks_out_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_strides)[1]);
  }
  if (!(((condval_6 == 1) || (output_len == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ks_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_7;
  if ((_prepare_cp_mirror_ks_out_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_prepare_cp_mirror_ks_out_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == condval_7) || (((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ks_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ks_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ks_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ks_out_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out device_id violates packed ABI constraint", (long long)((((DLTensor*)ks_out_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ks_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ks_out device_type mismatch, expected cuda", (long long)((((DLTensor*)ks_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((output_len == 0) || !(ks_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ks_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ke_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ke_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ke_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ke_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_shape)[0]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_shape)[0])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == ((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_prepare_cp_mirror_ke_out_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_strides)[1]);
  }
  if (!(((condval_8 == 1) || (output_len == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ke_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_9;
  if ((_prepare_cp_mirror_ke_out_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_prepare_cp_mirror_ke_out_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == condval_9) || (((int32_t)((int64_t*)_prepare_cp_mirror_mirror_cp_index_shape)[0]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ke_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ke_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ke_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ke_out_handle)[0].device.device_id) == (((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out device_id violates packed ABI constraint", (long long)((((DLTensor*)ke_out_handle)[0].device.device_id)), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ke_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_cp_mirror input ke_out device_type mismatch, expected cuda", (long long)((((DLTensor*)ke_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((output_len == 0) || !(ke_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_cp_mirror input ke_out data pointer is NULL");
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
  if (!((0 <= batch_size))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: batch_size >= 0");
    return -1;
  }
  if (cu_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cu_lens;
  if (cu_seqlens_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = cu_seqlens_k;
  if (cu_seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = cu_seqlens_q;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)batch_size);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)3);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1024);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (_prepare_cp_mirror_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_prepare_cp_mirror_kernel", &_prepare_cp_mirror_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_prepare_cp_mirror_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
    return -1;
  }
  if (cu_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cu_lens;
  if (cu_seqlens_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = cu_seqlens_k;
  if (cu_seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = cu_seqlens_q;
  if (ke_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = ke_out;
  if (ks_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = ks_out;
  if (mirror_cp_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = mirror_cp_index;
  if (mirror_cp_reverse_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = mirror_cp_reverse_index;
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)batch_size);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)cp_rank);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)output_len);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)(((total_q + 255) >> 8) + ((output_len + 255) >> 8)));
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = (int64_t)0;
  if (_prepare_cp_mirror_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_prepare_cp_mirror_kernel_1", &_prepare_cp_mirror_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_prepare_cp_mirror_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 15, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__prepare_cp_mirror(self, args, num_args, result);
}
