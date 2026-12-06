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
static void* _prepare_verification_metadata_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_verification_metadata(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_verification_metadata(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_prepare_verification_metadata: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata: args pointer is NULL");
    return -1;
  }
  int32_t ftp_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((ftp_handle_type_index == 0) || (ftp_handle_type_index == 4)) || (ftp_handle_type_index == 7)) || (64 <= ftp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input ftp expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlen_q_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((seqlen_q_handle_type_index == 0) || (seqlen_q_handle_type_index == 4)) || (seqlen_q_handle_type_index == 7)) || (64 <= seqlen_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input seqlen_q expected pointer or tensor handle");
    return -1;
  }
  int32_t row_to_req_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((row_to_req_handle_type_index == 0) || (row_to_req_handle_type_index == 4)) || (row_to_req_handle_type_index == 7)) || (64 <= row_to_req_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input row_to_req expected pointer or tensor handle");
    return -1;
  }
  int32_t local_step_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((local_step_handle_type_index == 0) || (local_step_handle_type_index == 4)) || (local_step_handle_type_index == 7)) || (64 <= local_step_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input local_step expected pointer or tensor handle");
    return -1;
  }
  int32_t is_verify_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((is_verify_handle_type_index == 0) || (is_verify_handle_type_index == 4)) || (is_verify_handle_type_index == 7)) || (64 <= is_verify_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input is_verify expected pointer or tensor handle");
    return -1;
  }
  void* ftp_handle = ((ftp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* seqlen_q_handle = ((seqlen_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* row_to_req_handle = ((row_to_req_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* local_step_handle = ((local_step_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* is_verify_handle = ((is_verify_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  bool _prepare_verification_metadata_ftp_is_null = (ftp_handle == NULL);
  if (!(!_prepare_verification_metadata_ftp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata.ftp is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_verification_metadata_seqlen_q_is_null = (seqlen_q_handle == NULL);
  if (!(!_prepare_verification_metadata_seqlen_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata.seqlen_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_verification_metadata_row_to_req_is_null = (row_to_req_handle == NULL);
  if (!(!_prepare_verification_metadata_row_to_req_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata.row_to_req is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_verification_metadata_local_step_is_null = (local_step_handle == NULL);
  if (!(!_prepare_verification_metadata_local_step_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata.local_step is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_verification_metadata_is_verify_is_null = (is_verify_handle == NULL);
  if (!(!_prepare_verification_metadata_is_verify_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_verification_metadata.is_verify is expected to have non-NULL pointer");
    return -1;
  }
  void* _prepare_verification_metadata_ftp_shape = (((DLTensor*)ftp_handle)[0].shape);
  void* _prepare_verification_metadata_seqlen_q_shape = (((DLTensor*)seqlen_q_handle)[0].shape);
  void* _prepare_verification_metadata_row_to_req_shape = (((DLTensor*)row_to_req_handle)[0].shape);
  void* _prepare_verification_metadata_local_step_shape = (((DLTensor*)local_step_handle)[0].shape);
  void* _prepare_verification_metadata_is_verify_shape = (((DLTensor*)is_verify_handle)[0].shape);
  if (!(((((DLTensor*)ftp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input ftp ndim mismatch, expected 1", (long long)((((DLTensor*)ftp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable req_cnt requires at least one non-null buffer among: _prepare_verification_metadata.ftp, _prepare_verification_metadata.seqlen_q");
    return -1;
  }
  int32_t req_cnt = ((int32_t)((int64_t*)_prepare_verification_metadata_ftp_shape)[0]);
  void* _prepare_verification_metadata_ftp_strides = (((DLTensor*)ftp_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)ftp_handle)[0].device.device_id);
  void* ftp = (((DLTensor*)ftp_handle)[0].data);
  if (!(((((DLTensor*)seqlen_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input seqlen_q ndim mismatch, expected 1", (long long)((((DLTensor*)seqlen_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_verification_metadata_seqlen_q_strides = (((DLTensor*)seqlen_q_handle)[0].strides);
  void* seqlen_q = (((DLTensor*)seqlen_q_handle)[0].data);
  if (!(((((DLTensor*)row_to_req_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input row_to_req ndim mismatch, expected 1", (long long)((((DLTensor*)row_to_req_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _prepare_verification_metadata.row_to_req, _prepare_verification_metadata.local_step, _prepare_verification_metadata.is_verify");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_shape)[0]);
  void* _prepare_verification_metadata_row_to_req_strides = (((DLTensor*)row_to_req_handle)[0].strides);
  void* row_to_req = (((DLTensor*)row_to_req_handle)[0].data);
  if (!(((((DLTensor*)local_step_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input local_step ndim mismatch, expected 1", (long long)((((DLTensor*)local_step_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_verification_metadata_local_step_strides = (((DLTensor*)local_step_handle)[0].strides);
  void* local_step = (((DLTensor*)local_step_handle)[0].data);
  if (!(((((DLTensor*)is_verify_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input is_verify ndim mismatch, expected 1", (long long)((((DLTensor*)is_verify_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_verification_metadata_is_verify_strides = (((DLTensor*)is_verify_handle)[0].strides);
  void* is_verify = (((DLTensor*)is_verify_handle)[0].data);
  if (!(((((((DLTensor*)ftp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ftp_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ftp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input ftp dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval;
  if ((_prepare_verification_metadata_ftp_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_prepare_verification_metadata_ftp_strides)[0]);
  }
  if (!(((condval == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input ftp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ftp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input ftp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ftp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input ftp device_type mismatch, expected cuda", (long long)((((DLTensor*)ftp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(ftp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input ftp data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seqlen_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlen_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlen_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input seqlen_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_verification_metadata_ftp_shape)[0]) == ((int32_t)((int64_t*)_prepare_verification_metadata_seqlen_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input seqlen_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_seqlen_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_prepare_verification_metadata_seqlen_q_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_prepare_verification_metadata_seqlen_q_strides)[0]);
  }
  if (!(((condval_1 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input seqlen_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlen_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input seqlen_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlen_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlen_q_handle)[0].device.device_id) == (((DLTensor*)ftp_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input seqlen_q device_id violates packed ABI constraint", (long long)((((DLTensor*)seqlen_q_handle)[0].device.device_id)), (long long)((((DLTensor*)ftp_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlen_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input seqlen_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlen_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(seqlen_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input seqlen_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)row_to_req_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)row_to_req_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)row_to_req_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input row_to_req dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_2;
  if ((_prepare_verification_metadata_row_to_req_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_strides)[0]);
  }
  if (!(((condval_2 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input row_to_req strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)row_to_req_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input row_to_req byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)row_to_req_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_id) == (((DLTensor*)ftp_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input row_to_req device_id violates packed ABI constraint", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_id)), (long long)((((DLTensor*)ftp_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input row_to_req device_type mismatch, expected cuda", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(row_to_req == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input row_to_req data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)local_step_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)local_step_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)local_step_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input local_step dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_prepare_verification_metadata_local_step_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input local_step shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_local_step_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_prepare_verification_metadata_local_step_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_prepare_verification_metadata_local_step_strides)[0]);
  }
  if (!(((condval_3 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input local_step strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)local_step_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input local_step byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)local_step_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)local_step_handle)[0].device.device_id) == (((DLTensor*)ftp_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input local_step device_id violates packed ABI constraint", (long long)((((DLTensor*)local_step_handle)[0].device.device_id)), (long long)((((DLTensor*)ftp_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)local_step_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input local_step device_type mismatch, expected cuda", (long long)((((DLTensor*)local_step_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(local_step == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input local_step data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input is_verify dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_prepare_verification_metadata_is_verify_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input is_verify shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_verification_metadata_is_verify_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_prepare_verification_metadata_is_verify_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_prepare_verification_metadata_is_verify_strides)[0]);
  }
  if (!(((condval_4 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input is_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_verify_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input is_verify byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_verify_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_id) == (((DLTensor*)ftp_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input is_verify device_id violates packed ABI constraint", (long long)((((DLTensor*)is_verify_handle)[0].device.device_id)), (long long)((((DLTensor*)ftp_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_verification_metadata input is_verify device_type mismatch, expected cuda", (long long)((((DLTensor*)is_verify_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_verification_metadata input is_verify data pointer is NULL");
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
  if (ftp == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = ftp;
  if (is_verify == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = is_verify;
  if (local_step == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = local_step;
  if (row_to_req == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = row_to_req;
  if (seqlen_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = seqlen_q;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_prepare_verification_metadata_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_prepare_verification_metadata_kernel", &_prepare_verification_metadata_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_prepare_verification_metadata_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__prepare_verification_metadata(self, args, num_args, result);
}
