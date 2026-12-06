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
static void* _candidate_block_max_kernel_packed = NULL;
static void* _candidate_block_max_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__candidate_block_max(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__candidate_block_max(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[13];
  void* stack_ffi_any = stack;
  if (!((num_args == 6))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_candidate_block_max: num_args should be 6", (long long)(num_args), (long long)(6));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max: args pointer is NULL");
    return -1;
  }
  int32_t logits_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((logits_handle_type_index == 0) || (logits_handle_type_index == 4)) || (logits_handle_type_index == 7)) || (64 <= logits_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input logits expected pointer or tensor handle");
    return -1;
  }
  int32_t valid_lens_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((valid_lens_handle_type_index == 0) || (valid_lens_handle_type_index == 4)) || (valid_lens_handle_type_index == 7)) || (64 <= valid_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t block_scores_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((block_scores_handle_type_index == 0) || (block_scores_handle_type_index == 4)) || (block_scores_handle_type_index == 7)) || (64 <= block_scores_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input block_scores expected pointer or tensor handle");
    return -1;
  }
  int32_t valid_blocks_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((valid_blocks_handle_type_index == 0) || (valid_blocks_handle_type_index == 4)) || (valid_blocks_handle_type_index == 7)) || (64 <= valid_blocks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_blocks expected pointer or tensor handle");
    return -1;
  }
  int32_t task_ids_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((task_ids_handle_type_index == 0) || (task_ids_handle_type_index == 4)) || (task_ids_handle_type_index == 7)) || (64 <= task_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input task_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t num_tasks_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((num_tasks_handle_type_index == 0) || (num_tasks_handle_type_index == 4)) || (num_tasks_handle_type_index == 7)) || (64 <= num_tasks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input num_tasks expected pointer or tensor handle");
    return -1;
  }
  void* logits_handle = ((logits_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* valid_lens_handle = ((valid_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* block_scores_handle = ((block_scores_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* valid_blocks_handle = ((valid_blocks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* task_ids_handle = ((task_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* num_tasks_handle = ((num_tasks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  bool _candidate_block_max_logits_is_null = (logits_handle == NULL);
  if (!(!_candidate_block_max_logits_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.logits is expected to have non-NULL pointer");
    return -1;
  }
  bool _candidate_block_max_valid_lens_is_null = (valid_lens_handle == NULL);
  if (!(!_candidate_block_max_valid_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.valid_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _candidate_block_max_block_scores_is_null = (block_scores_handle == NULL);
  if (!(!_candidate_block_max_block_scores_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.block_scores is expected to have non-NULL pointer");
    return -1;
  }
  bool _candidate_block_max_valid_blocks_is_null = (valid_blocks_handle == NULL);
  if (!(!_candidate_block_max_valid_blocks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.valid_blocks is expected to have non-NULL pointer");
    return -1;
  }
  bool _candidate_block_max_task_ids_is_null = (task_ids_handle == NULL);
  if (!(!_candidate_block_max_task_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.task_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _candidate_block_max_num_tasks_is_null = (num_tasks_handle == NULL);
  if (!(!_candidate_block_max_num_tasks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_candidate_block_max.num_tasks is expected to have non-NULL pointer");
    return -1;
  }
  void* _candidate_block_max_logits_shape = (((DLTensor*)logits_handle)[0].shape);
  void* _candidate_block_max_valid_lens_shape = (((DLTensor*)valid_lens_handle)[0].shape);
  void* _candidate_block_max_block_scores_shape = (((DLTensor*)block_scores_handle)[0].shape);
  void* _candidate_block_max_valid_blocks_shape = (((DLTensor*)valid_blocks_handle)[0].shape);
  void* _candidate_block_max_task_ids_shape = (((DLTensor*)task_ids_handle)[0].shape);
  void* _candidate_block_max_num_tasks_shape = (((DLTensor*)num_tasks_handle)[0].shape);
  if (!(((((DLTensor*)logits_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input logits ndim mismatch, expected 2", (long long)((((DLTensor*)logits_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_rows requires at least one non-null buffer among: _candidate_block_max.logits, _candidate_block_max.valid_lens, _candidate_block_max.block_scores");
    return -1;
  }
  int32_t num_rows = ((int32_t)((int64_t*)_candidate_block_max_logits_shape)[0]);
  void* _candidate_block_max_logits_strides = (((DLTensor*)logits_handle)[0].strides);
  int32_t condval;
  if ((_candidate_block_max_logits_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_candidate_block_max_logits_strides)[0]);
  }
  int32_t logits_stride = condval;
  int32_t dev_id = (((DLTensor*)logits_handle)[0].device.device_id);
  void* logits = (((DLTensor*)logits_handle)[0].data);
  if (!(((((DLTensor*)valid_lens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_lens ndim mismatch, expected 1", (long long)((((DLTensor*)valid_lens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _candidate_block_max_valid_lens_strides = (((DLTensor*)valid_lens_handle)[0].strides);
  void* valid_lens = (((DLTensor*)valid_lens_handle)[0].data);
  if (!(((((DLTensor*)block_scores_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores ndim mismatch, expected 2", (long long)((((DLTensor*)block_scores_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _candidate_block_max_block_scores_strides = (((DLTensor*)block_scores_handle)[0].strides);
  int32_t condval_1;
  if ((_candidate_block_max_block_scores_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_candidate_block_max_block_scores_strides)[0]);
  }
  int32_t score_stride = condval_1;
  void* block_scores = (((DLTensor*)block_scores_handle)[0].data);
  if (!(((((DLTensor*)valid_blocks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_blocks ndim mismatch, expected 1", (long long)((((DLTensor*)valid_blocks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t valid_blocks_size = ((int32_t)((int64_t*)_candidate_block_max_valid_blocks_shape)[0]);
  void* _candidate_block_max_valid_blocks_strides = (((DLTensor*)valid_blocks_handle)[0].strides);
  void* valid_blocks = (((DLTensor*)valid_blocks_handle)[0].data);
  if (!(((((DLTensor*)task_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids ndim mismatch, expected 1", (long long)((((DLTensor*)task_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _candidate_block_max_task_ids_strides = (((DLTensor*)task_ids_handle)[0].strides);
  void* task_ids = (((DLTensor*)task_ids_handle)[0].data);
  if (!(((((DLTensor*)num_tasks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input num_tasks ndim mismatch, expected 1", (long long)((((DLTensor*)num_tasks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _candidate_block_max_num_tasks_strides = (((DLTensor*)num_tasks_handle)[0].strides);
  void* num_tasks = (((DLTensor*)num_tasks_handle)[0].data);
  if (!(((((((DLTensor*)logits_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)logits_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)logits_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input logits dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_logits_shape)[1]) == 32768))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input logits shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_logits_shape)[1])), (long long)(32768));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_candidate_block_max_logits_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_candidate_block_max_logits_strides)[1]);
  }
  if (!((condval_2 == 1))) {
    int32_t condval_3;
    if ((_candidate_block_max_logits_strides == NULL)) {
      condval_3 = 1;
    } else {
      condval_3 = ((int32_t)((int64_t*)_candidate_block_max_logits_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input logits strides[1] violates packed ABI constraint", (long long)(condval_3), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logits_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input logits byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logits_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logits_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input logits device_type mismatch, expected cuda", (long long)((((DLTensor*)logits_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(logits == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input logits data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)valid_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)valid_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)valid_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_logits_shape)[0]) == ((int32_t)((int64_t*)_candidate_block_max_valid_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_candidate_block_max_valid_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_candidate_block_max_valid_lens_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_candidate_block_max_valid_lens_strides)[0]);
  }
  if (!(((condval_4 == 1) || (num_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)valid_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)valid_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_lens_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)valid_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)valid_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(valid_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)block_scores_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)block_scores_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)block_scores_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input block_scores dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_logits_shape)[0]) == ((int32_t)((int64_t*)_candidate_block_max_block_scores_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_candidate_block_max_block_scores_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_block_scores_shape)[1]) == 256))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_block_scores_shape)[1])), (long long)(256));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_candidate_block_max_block_scores_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_candidate_block_max_block_scores_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_candidate_block_max_block_scores_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_candidate_block_max_block_scores_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)block_scores_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)block_scores_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_scores_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores device_id violates packed ABI constraint", (long long)((((DLTensor*)block_scores_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_scores_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input block_scores device_type mismatch, expected cuda", (long long)((((DLTensor*)block_scores_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_rows == 0) || !(block_scores == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input block_scores data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)valid_blocks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)valid_blocks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)valid_blocks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_blocks dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_7;
  if ((_candidate_block_max_valid_blocks_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_candidate_block_max_valid_blocks_strides)[0]);
  }
  if (!(((condval_7 == 1) || (valid_blocks_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_blocks strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)valid_blocks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_blocks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)valid_blocks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_blocks_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_blocks device_id violates packed ABI constraint", (long long)((((DLTensor*)valid_blocks_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_blocks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input valid_blocks device_type mismatch, expected cuda", (long long)((((DLTensor*)valid_blocks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((valid_blocks_size == 0) || !(valid_blocks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input valid_blocks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)task_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)task_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)task_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input task_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_task_ids_shape)[0]) == (((num_rows + 1) >> 1) * 2)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_task_ids_shape)[0])), (long long)((((num_rows + 1) >> 1) * 2)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_candidate_block_max_task_ids_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_candidate_block_max_task_ids_strides)[0]);
  }
  if (!((condval_8 == 1))) {
    int32_t condval_9;
    if ((_candidate_block_max_task_ids_strides == NULL)) {
      condval_9 = 1;
    } else {
      condval_9 = ((int32_t)((int64_t*)_candidate_block_max_task_ids_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids strides[0] violates packed ABI constraint", (long long)(condval_9), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)task_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)task_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)task_ids_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)task_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)task_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input task_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)task_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((num_rows + 1) >> 1) == 0) || !(task_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input task_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)num_tasks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)num_tasks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)num_tasks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input num_tasks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_candidate_block_max_num_tasks_shape)[0]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input num_tasks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_candidate_block_max_num_tasks_shape)[0])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)num_tasks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input num_tasks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)num_tasks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_tasks_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input num_tasks device_id violates packed ABI constraint", (long long)((((DLTensor*)num_tasks_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_tasks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _candidate_block_max input num_tasks device_type mismatch, expected cuda", (long long)((((DLTensor*)num_tasks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(num_tasks == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _candidate_block_max input num_tasks data pointer is NULL");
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
  if (!((0 < num_rows))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: num_rows > 0");
    return -1;
  }
  if (!(((score_stride % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: score_stride % 16 == 0", (long long)((score_stride % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((logits_stride % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: logits_stride % 16 == 0", (long long)((logits_stride % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((valid_blocks_size % 4) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: valid_blocks_size % 4 == 0", (long long)((valid_blocks_size % 4)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((num_rows <= valid_blocks_size))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: valid_blocks_size >= num_rows");
    return -1;
  }
  if (num_tasks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = num_tasks;
  if (task_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = task_ids;
  if (valid_blocks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = valid_blocks;
  if (valid_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = valid_lens;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)valid_blocks_size);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)((num_rows + 255) >> 8));
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)512);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_candidate_block_max_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_candidate_block_max_kernel", &_candidate_block_max_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_candidate_block_max_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  if (block_scores == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = block_scores;
  if (logits == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = logits;
  if (num_tasks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = num_tasks;
  if (task_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = task_ids;
  if (valid_blocks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = valid_blocks;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)logits_stride);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_rows);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)score_stride);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)148);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1024);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = (int64_t)0;
  if (_candidate_block_max_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_candidate_block_max_kernel_1", &_candidate_block_max_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_candidate_block_max_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 12, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__candidate_block_max(self, args, num_args, result);
}
