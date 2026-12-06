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
static void* _remap_draft_topk_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__remap_draft_topk(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__remap_draft_topk(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[18];
  void* stack_ffi_any = stack;
  if (!((num_args == 8))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_remap_draft_topk: num_args should be 8", (long long)(num_args), (long long)(8));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk: args pointer is NULL");
    return -1;
  }
  int32_t draft_topk_index_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((draft_topk_index_handle_type_index == 0) || (draft_topk_index_handle_type_index == 4)) || (draft_topk_index_handle_type_index == 7)) || (64 <= draft_topk_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_index expected pointer or tensor handle");
    return -1;
  }
  int32_t draft_topk_logprobs_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((draft_topk_logprobs_handle_type_index == 0) || (draft_topk_logprobs_handle_type_index == 4)) || (draft_topk_logprobs_handle_type_index == 7)) || (64 <= draft_topk_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t draft_token_ids_pool_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((draft_token_ids_pool_handle_type_index == 0) || (draft_token_ids_pool_handle_type_index == 4)) || (draft_token_ids_pool_handle_type_index == 7)) || (64 <= draft_token_ids_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_token_ids_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t target_topk_index_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((target_topk_index_handle_type_index == 0) || (target_topk_index_handle_type_index == 4)) || (target_topk_index_handle_type_index == 7)) || (64 <= target_topk_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input target_topk_index expected pointer or tensor handle");
    return -1;
  }
  int32_t read_rows_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((read_rows_handle_type_index == 0) || (read_rows_handle_type_index == 4)) || (read_rows_handle_type_index == 7)) || (64 <= read_rows_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input read_rows expected pointer or tensor handle");
    return -1;
  }
  int32_t aligned_logprobs_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((aligned_logprobs_handle_type_index == 0) || (aligned_logprobs_handle_type_index == 4)) || (aligned_logprobs_handle_type_index == 7)) || (64 <= aligned_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input aligned_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t draft_local_ids_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((draft_local_ids_handle_type_index == 0) || (draft_local_ids_handle_type_index == 4)) || (draft_local_ids_handle_type_index == 7)) || (64 <= draft_local_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_local_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t identity_rows_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((identity_rows_handle_type_index == 0) || (identity_rows_handle_type_index == 4)) || (identity_rows_handle_type_index == 7)) || (64 <= identity_rows_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input identity_rows expected pointer or tensor handle");
    return -1;
  }
  void* draft_topk_index_handle = ((draft_topk_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* draft_topk_logprobs_handle = ((draft_topk_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* draft_token_ids_pool_handle = ((draft_token_ids_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* target_topk_index_handle = ((target_topk_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* read_rows_handle = ((read_rows_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* aligned_logprobs_handle = ((aligned_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* draft_local_ids_handle = ((draft_local_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* identity_rows_handle = ((identity_rows_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  bool _remap_draft_topk_draft_topk_index_is_null = (draft_topk_index_handle == NULL);
  if (!(!_remap_draft_topk_draft_topk_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.draft_topk_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_draft_topk_logprobs_is_null = (draft_topk_logprobs_handle == NULL);
  if (!(!_remap_draft_topk_draft_topk_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.draft_topk_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_draft_token_ids_pool_is_null = (draft_token_ids_pool_handle == NULL);
  if (!(!_remap_draft_topk_draft_token_ids_pool_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.draft_token_ids_pool is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_target_topk_index_is_null = (target_topk_index_handle == NULL);
  if (!(!_remap_draft_topk_target_topk_index_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.target_topk_index is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_read_rows_is_null = (read_rows_handle == NULL);
  if (!(!_remap_draft_topk_read_rows_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.read_rows is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_aligned_logprobs_is_null = (aligned_logprobs_handle == NULL);
  if (!(!_remap_draft_topk_aligned_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.aligned_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_draft_local_ids_is_null = (draft_local_ids_handle == NULL);
  if (!(!_remap_draft_topk_draft_local_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.draft_local_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _remap_draft_topk_identity_rows_is_null = (identity_rows_handle == NULL);
  if (!(!_remap_draft_topk_identity_rows_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_remap_draft_topk.identity_rows is expected to have non-NULL pointer");
    return -1;
  }
  void* _remap_draft_topk_draft_topk_index_shape = (((DLTensor*)draft_topk_index_handle)[0].shape);
  void* _remap_draft_topk_draft_topk_logprobs_shape = (((DLTensor*)draft_topk_logprobs_handle)[0].shape);
  void* _remap_draft_topk_draft_token_ids_pool_shape = (((DLTensor*)draft_token_ids_pool_handle)[0].shape);
  void* _remap_draft_topk_target_topk_index_shape = (((DLTensor*)target_topk_index_handle)[0].shape);
  void* _remap_draft_topk_read_rows_shape = (((DLTensor*)read_rows_handle)[0].shape);
  void* _remap_draft_topk_aligned_logprobs_shape = (((DLTensor*)aligned_logprobs_handle)[0].shape);
  void* _remap_draft_topk_draft_local_ids_shape = (((DLTensor*)draft_local_ids_handle)[0].shape);
  void* _remap_draft_topk_identity_rows_shape = (((DLTensor*)identity_rows_handle)[0].shape);
  if (!(((((DLTensor*)draft_topk_index_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_index ndim mismatch, expected 2", (long long)((((DLTensor*)draft_topk_index_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable pool_rows requires at least one non-null buffer among: _remap_draft_topk.draft_topk_index, _remap_draft_topk.draft_topk_logprobs, _remap_draft_topk.draft_token_ids_pool");
    return -1;
  }
  int32_t pool_rows = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[0]);
  void* _remap_draft_topk_draft_topk_index_strides = (((DLTensor*)draft_topk_index_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)draft_topk_index_handle)[0].device.device_id);
  void* draft_topk_index = (((DLTensor*)draft_topk_index_handle)[0].data);
  if (!(((((DLTensor*)draft_topk_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)draft_topk_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_draft_topk_logprobs_strides = (((DLTensor*)draft_topk_logprobs_handle)[0].strides);
  void* draft_topk_logprobs = (((DLTensor*)draft_topk_logprobs_handle)[0].data);
  if (!(((((DLTensor*)draft_token_ids_pool_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_token_ids_pool ndim mismatch, expected 1", (long long)((((DLTensor*)draft_token_ids_pool_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_draft_token_ids_pool_strides = (((DLTensor*)draft_token_ids_pool_handle)[0].strides);
  void* draft_token_ids_pool = (((DLTensor*)draft_token_ids_pool_handle)[0].data);
  if (!(((((DLTensor*)target_topk_index_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index ndim mismatch, expected 2", (long long)((((DLTensor*)target_topk_index_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _remap_draft_topk.target_topk_index, _remap_draft_topk.read_rows, _remap_draft_topk.aligned_logprobs, _remap_draft_topk.draft_local_ids, _remap_draft_topk.identity_rows");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0]);
  void* _remap_draft_topk_target_topk_index_strides = (((DLTensor*)target_topk_index_handle)[0].strides);
  int32_t condval;
  if ((_remap_draft_topk_target_topk_index_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_strides)[0]);
  }
  int32_t target_stride = condval;
  void* target_topk_index = (((DLTensor*)target_topk_index_handle)[0].data);
  if (!(((((DLTensor*)read_rows_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input read_rows ndim mismatch, expected 1", (long long)((((DLTensor*)read_rows_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_read_rows_strides = (((DLTensor*)read_rows_handle)[0].strides);
  void* read_rows = (((DLTensor*)read_rows_handle)[0].data);
  if (!(((((DLTensor*)aligned_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)aligned_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_aligned_logprobs_strides = (((DLTensor*)aligned_logprobs_handle)[0].strides);
  int32_t condval_1;
  if ((_remap_draft_topk_aligned_logprobs_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_strides)[0]);
  }
  int32_t aligned_stride = condval_1;
  void* aligned_logprobs = (((DLTensor*)aligned_logprobs_handle)[0].data);
  if (!(((((DLTensor*)draft_local_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_local_ids ndim mismatch, expected 1", (long long)((((DLTensor*)draft_local_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_draft_local_ids_strides = (((DLTensor*)draft_local_ids_handle)[0].strides);
  void* draft_local_ids = (((DLTensor*)draft_local_ids_handle)[0].data);
  if (!(((((DLTensor*)identity_rows_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input identity_rows ndim mismatch, expected 1", (long long)((((DLTensor*)identity_rows_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _remap_draft_topk_identity_rows_strides = (((DLTensor*)identity_rows_handle)[0].strides);
  void* identity_rows = (((DLTensor*)identity_rows_handle)[0].data);
  if (!(((((((DLTensor*)draft_topk_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)draft_topk_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)draft_topk_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_index dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_index shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_remap_draft_topk_draft_topk_index_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_strides)[1]);
  }
  if (!((condval_2 == 1))) {
    int32_t condval_3;
    if ((_remap_draft_topk_draft_topk_index_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_index strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_remap_draft_topk_draft_topk_index_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_strides)[0]);
  }
  if (!(((condval_4 == 64) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_index strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)draft_topk_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)draft_topk_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_topk_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_index device_type mismatch, expected cuda", (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(draft_topk_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)draft_topk_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)draft_topk_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)draft_topk_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_remap_draft_topk_draft_topk_logprobs_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_remap_draft_topk_draft_topk_logprobs_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_remap_draft_topk_draft_topk_logprobs_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_remap_draft_topk_draft_topk_logprobs_strides)[0]);
  }
  if (!(((condval_7 == 64) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)draft_topk_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)draft_topk_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_topk_logprobs_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)draft_topk_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_topk_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_topk_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)draft_topk_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(draft_topk_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_topk_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)draft_token_ids_pool_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)draft_token_ids_pool_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)draft_token_ids_pool_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_token_ids_pool dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_draft_token_ids_pool_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_token_ids_pool shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_token_ids_pool_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_remap_draft_topk_draft_token_ids_pool_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_remap_draft_topk_draft_token_ids_pool_strides)[0]);
  }
  if (!(((condval_8 == 1) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_token_ids_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)draft_token_ids_pool_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_token_ids_pool byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)draft_token_ids_pool_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_token_ids_pool_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_token_ids_pool device_id violates packed ABI constraint", (long long)((((DLTensor*)draft_token_ids_pool_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_token_ids_pool_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_token_ids_pool device_type mismatch, expected cuda", (long long)((((DLTensor*)draft_token_ids_pool_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(draft_token_ids_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_token_ids_pool data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)target_topk_index_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)target_topk_index_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)target_topk_index_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input target_topk_index dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_remap_draft_topk_target_topk_index_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_strides)[1]);
  }
  if (!((condval_9 == 1))) {
    int32_t condval_10;
    if ((_remap_draft_topk_target_topk_index_strides == NULL)) {
      condval_10 = 1;
    } else {
      condval_10 = ((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index strides[1] violates packed ABI constraint", (long long)(condval_10), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)target_topk_index_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)target_topk_index_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)target_topk_index_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index device_id violates packed ABI constraint", (long long)((((DLTensor*)target_topk_index_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)target_topk_index_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input target_topk_index device_type mismatch, expected cuda", (long long)((((DLTensor*)target_topk_index_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(target_topk_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input target_topk_index data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)read_rows_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)read_rows_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)read_rows_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input read_rows dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_read_rows_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input read_rows shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_read_rows_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_remap_draft_topk_read_rows_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_remap_draft_topk_read_rows_strides)[0]);
  }
  if (!(((condval_11 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input read_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)read_rows_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input read_rows byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)read_rows_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)read_rows_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input read_rows device_id violates packed ABI constraint", (long long)((((DLTensor*)read_rows_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)read_rows_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input read_rows device_type mismatch, expected cuda", (long long)((((DLTensor*)read_rows_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(read_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input read_rows data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)aligned_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)aligned_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)aligned_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input aligned_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_remap_draft_topk_aligned_logprobs_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_strides)[1]);
  }
  if (!((condval_12 == 1))) {
    int32_t condval_13;
    if ((_remap_draft_topk_aligned_logprobs_strides == NULL)) {
      condval_13 = 1;
    } else {
      condval_13 = ((int32_t)((int64_t*)_remap_draft_topk_aligned_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs strides[1] violates packed ABI constraint", (long long)(condval_13), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)aligned_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)aligned_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)aligned_logprobs_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)aligned_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)aligned_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input aligned_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)aligned_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(aligned_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input aligned_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)draft_local_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)draft_local_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)draft_local_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_local_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_draft_local_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_local_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_draft_local_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_remap_draft_topk_draft_local_ids_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_remap_draft_topk_draft_local_ids_strides)[0]);
  }
  if (!(((condval_14 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_local_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)draft_local_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_local_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)draft_local_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_local_ids_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_local_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)draft_local_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_local_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input draft_local_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)draft_local_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(draft_local_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input draft_local_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)identity_rows_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)identity_rows_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)identity_rows_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input identity_rows dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0]) == ((int32_t)((int64_t*)_remap_draft_topk_identity_rows_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input identity_rows shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_remap_draft_topk_target_topk_index_shape)[0])), (long long)(((int32_t)((int64_t*)_remap_draft_topk_identity_rows_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((_remap_draft_topk_identity_rows_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_remap_draft_topk_identity_rows_strides)[0]);
  }
  if (!(((condval_15 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input identity_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)identity_rows_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input identity_rows byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)identity_rows_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)identity_rows_handle)[0].device.device_id) == (((DLTensor*)draft_topk_index_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input identity_rows device_id violates packed ABI constraint", (long long)((((DLTensor*)identity_rows_handle)[0].device.device_id)), (long long)((((DLTensor*)draft_topk_index_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)identity_rows_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _remap_draft_topk input identity_rows device_type mismatch, expected cuda", (long long)((((DLTensor*)identity_rows_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(identity_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _remap_draft_topk input identity_rows data pointer is NULL");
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
  if (aligned_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = aligned_logprobs;
  if (draft_local_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = draft_local_ids;
  if (draft_token_ids_pool == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = draft_token_ids_pool;
  if (draft_topk_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = draft_topk_index;
  if (draft_topk_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = draft_topk_logprobs;
  if (identity_rows == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = identity_rows;
  if (read_rows == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = read_rows;
  if (target_topk_index == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = target_topk_index;
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)aligned_stride);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)pool_rows);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)target_stride);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)103424);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = (int64_t)0;
  if (_remap_draft_topk_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_remap_draft_topk_kernel", &_remap_draft_topk_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_remap_draft_topk_kernel_packed, (TVMFFIAny*) stack_ffi_any, 17, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__remap_draft_topk(self, args, num_args, result);
}
