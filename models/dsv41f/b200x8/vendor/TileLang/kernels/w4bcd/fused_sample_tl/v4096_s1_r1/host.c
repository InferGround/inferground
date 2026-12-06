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
static void* _fused_sample_kernel_packed = NULL;
static void* _fused_sample_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__fused_sample(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__fused_sample(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[31];
  void* stack_ffi_any = stack;
  if (!((num_args == 17))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_fused_sample: num_args should be 17", (long long)(num_args), (long long)(17));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample: args pointer is NULL");
    return -1;
  }
  int32_t logits_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((logits_handle_type_index == 0) || (logits_handle_type_index == 4)) || (logits_handle_type_index == 7)) || (64 <= logits_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logits expected pointer or tensor handle");
    return -1;
  }
  int32_t temperatures_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((temperatures_handle_type_index == 0) || (temperatures_handle_type_index == 4)) || (temperatures_handle_type_index == 7)) || (64 <= temperatures_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input temperatures expected pointer or tensor handle");
    return -1;
  }
  int32_t top_p_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((top_p_handle_type_index == 0) || (top_p_handle_type_index == 4)) || (top_p_handle_type_index == 7)) || (64 <= top_p_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_p expected pointer or tensor handle");
    return -1;
  }
  int32_t top_k_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((top_k_handle_type_index == 0) || (top_k_handle_type_index == 4)) || (top_k_handle_type_index == 7)) || (64 <= top_k_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_k expected pointer or tensor handle");
    return -1;
  }
  int32_t sample_positions_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((sample_positions_handle_type_index == 0) || (sample_positions_handle_type_index == 4)) || (sample_positions_handle_type_index == 7)) || (64 <= sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t seq_seeds_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((seq_seeds_handle_type_index == 0) || (seq_seeds_handle_type_index == 4)) || (seq_seeds_handle_type_index == 7)) || (64 <= seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t is_verify_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((is_verify_handle_type_index == 0) || (is_verify_handle_type_index == 4)) || (is_verify_handle_type_index == 7)) || (64 <= is_verify_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify expected pointer or tensor handle");
    return -1;
  }
  int32_t logprobs_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((logprobs_handle_type_index == 0) || (logprobs_handle_type_index == 4)) || (logprobs_handle_type_index == 7)) || (64 <= logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t candidate_token_ids_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((candidate_token_ids_handle_type_index == 0) || (candidate_token_ids_handle_type_index == 4)) || (candidate_token_ids_handle_type_index == 7)) || (64 <= candidate_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input candidate_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t last_nextn_token_logprobs_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((last_nextn_token_logprobs_handle_type_index == 0) || (last_nextn_token_logprobs_handle_type_index == 4)) || (last_nextn_token_logprobs_handle_type_index == 7)) || (64 <= last_nextn_token_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t mtp_info_read_rows_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((mtp_info_read_rows_handle_type_index == 0) || (mtp_info_read_rows_handle_type_index == 4)) || (mtp_info_read_rows_handle_type_index == 7)) || (64 <= mtp_info_read_rows_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows expected pointer or tensor handle");
    return -1;
  }
  int32_t last_next_n_token_ids_handle_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((((last_next_n_token_ids_handle_type_index == 0) || (last_next_n_token_ids_handle_type_index == 4)) || (last_next_n_token_ids_handle_type_index == 7)) || (64 <= last_next_n_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t accept_result_verify_handle_type_index = (((TVMFFIAny*)args)[12].type_index);
  if (!(((((accept_result_verify_handle_type_index == 0) || (accept_result_verify_handle_type_index == 4)) || (accept_result_verify_handle_type_index == 7)) || (64 <= accept_result_verify_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify expected pointer or tensor handle");
    return -1;
  }
  int32_t draft_selected_logprobs_handle_type_index = (((TVMFFIAny*)args)[13].type_index);
  if (!(((((draft_selected_logprobs_handle_type_index == 0) || (draft_selected_logprobs_handle_type_index == 4)) || (draft_selected_logprobs_handle_type_index == 7)) || (64 <= draft_selected_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t accept_probs_handle_type_index = (((TVMFFIAny*)args)[14].type_index);
  if (!(((((accept_probs_handle_type_index == 0) || (accept_probs_handle_type_index == 4)) || (accept_probs_handle_type_index == 7)) || (64 <= accept_probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs expected pointer or tensor handle");
    return -1;
  }
  int32_t seed_offset_type_index = (((TVMFFIAny*)args)[15].type_index);
  if (!(((seed_offset_type_index == 1) || (seed_offset_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample scalar seed_offset expected integer");
    return -1;
  }
  int32_t lse_workspace_handle_type_index = (((TVMFFIAny*)args)[16].type_index);
  if (!(((((lse_workspace_handle_type_index == 0) || (lse_workspace_handle_type_index == 4)) || (lse_workspace_handle_type_index == 7)) || (64 <= lse_workspace_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input lse_workspace expected pointer or tensor handle");
    return -1;
  }
  void* logits_handle = ((logits_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* temperatures_handle = ((temperatures_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* top_p_handle = ((top_p_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* top_k_handle = ((top_k_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* sample_positions_handle = ((sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* seq_seeds_handle = ((seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* is_verify_handle = ((is_verify_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* logprobs_handle = ((logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* candidate_token_ids_handle = ((candidate_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* last_nextn_token_logprobs_handle = ((last_nextn_token_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* mtp_info_read_rows_handle = ((mtp_info_read_rows_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  void* last_next_n_token_ids_handle = ((last_next_n_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[11].v_ptr) + 24)) : (((TVMFFIAny*)args)[11].v_ptr));
  void* accept_result_verify_handle = ((accept_result_verify_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[12].v_ptr) + 24)) : (((TVMFFIAny*)args)[12].v_ptr));
  void* draft_selected_logprobs_handle = ((draft_selected_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[13].v_ptr) + 24)) : (((TVMFFIAny*)args)[13].v_ptr));
  void* accept_probs_handle = ((accept_probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[14].v_ptr) + 24)) : (((TVMFFIAny*)args)[14].v_ptr));
  int32_t seed_offset = ((int32_t)(((TVMFFIAny*)args)[15].v_int64));
  void* lse_workspace_handle = ((lse_workspace_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[16].v_ptr) + 24)) : (((TVMFFIAny*)args)[16].v_ptr));
  bool _fused_sample_logits_is_null = (logits_handle == NULL);
  if (!(!_fused_sample_logits_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.logits is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_temperatures_is_null = (temperatures_handle == NULL);
  if (!(!_fused_sample_temperatures_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.temperatures is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_top_p_is_null = (top_p_handle == NULL);
  if (!(!_fused_sample_top_p_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.top_p is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_top_k_is_null = (top_k_handle == NULL);
  if (!(!_fused_sample_top_k_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.top_k is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_sample_positions_is_null = (sample_positions_handle == NULL);
  if (!(!_fused_sample_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_seq_seeds_is_null = (seq_seeds_handle == NULL);
  if (!(!_fused_sample_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_is_verify_is_null = (is_verify_handle == NULL);
  if (!(!_fused_sample_is_verify_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.is_verify is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_logprobs_is_null = (logprobs_handle == NULL);
  if (!(!_fused_sample_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_candidate_token_ids_is_null = (candidate_token_ids_handle == NULL);
  if (!(!_fused_sample_candidate_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.candidate_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_last_nextn_token_logprobs_is_null = (last_nextn_token_logprobs_handle == NULL);
  if (!(!_fused_sample_last_nextn_token_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.last_nextn_token_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_mtp_info_read_rows_is_null = (mtp_info_read_rows_handle == NULL);
  if (!(!_fused_sample_mtp_info_read_rows_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.mtp_info_read_rows is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_last_next_n_token_ids_is_null = (last_next_n_token_ids_handle == NULL);
  if (!(!_fused_sample_last_next_n_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.last_next_n_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_accept_result_verify_is_null = (accept_result_verify_handle == NULL);
  if (!(!_fused_sample_accept_result_verify_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.accept_result_verify is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_draft_selected_logprobs_is_null = (draft_selected_logprobs_handle == NULL);
  if (!(!_fused_sample_draft_selected_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.draft_selected_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_accept_probs_is_null = (accept_probs_handle == NULL);
  if (!(!_fused_sample_accept_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.accept_probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_sample_lse_workspace_is_null = (lse_workspace_handle == NULL);
  if (!(!_fused_sample_lse_workspace_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_sample.lse_workspace is expected to have non-NULL pointer");
    return -1;
  }
  void* _fused_sample_logits_shape = (((DLTensor*)logits_handle)[0].shape);
  void* _fused_sample_temperatures_shape = (((DLTensor*)temperatures_handle)[0].shape);
  void* _fused_sample_top_p_shape = (((DLTensor*)top_p_handle)[0].shape);
  void* _fused_sample_top_k_shape = (((DLTensor*)top_k_handle)[0].shape);
  void* _fused_sample_sample_positions_shape = (((DLTensor*)sample_positions_handle)[0].shape);
  void* _fused_sample_seq_seeds_shape = (((DLTensor*)seq_seeds_handle)[0].shape);
  void* _fused_sample_is_verify_shape = (((DLTensor*)is_verify_handle)[0].shape);
  void* _fused_sample_logprobs_shape = (((DLTensor*)logprobs_handle)[0].shape);
  void* _fused_sample_candidate_token_ids_shape = (((DLTensor*)candidate_token_ids_handle)[0].shape);
  void* _fused_sample_last_nextn_token_logprobs_shape = (((DLTensor*)last_nextn_token_logprobs_handle)[0].shape);
  void* _fused_sample_mtp_info_read_rows_shape = (((DLTensor*)mtp_info_read_rows_handle)[0].shape);
  void* _fused_sample_last_next_n_token_ids_shape = (((DLTensor*)last_next_n_token_ids_handle)[0].shape);
  void* _fused_sample_accept_result_verify_shape = (((DLTensor*)accept_result_verify_handle)[0].shape);
  void* _fused_sample_draft_selected_logprobs_shape = (((DLTensor*)draft_selected_logprobs_handle)[0].shape);
  void* _fused_sample_accept_probs_shape = (((DLTensor*)accept_probs_handle)[0].shape);
  void* _fused_sample_lse_workspace_shape = (((DLTensor*)lse_workspace_handle)[0].shape);
  if (!(((((DLTensor*)logits_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits ndim mismatch, expected 2", (long long)((((DLTensor*)logits_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _fused_sample.logits, _fused_sample.temperatures, _fused_sample.top_p, _fused_sample.top_k, _fused_sample.sample_positions, _fused_sample.seq_seeds, _fused_sample.is_verify, _fused_sample.logprobs, _fused_sample.candidate_token_ids, _fused_sample.mtp_info_read_rows, _fused_sample.accept_result_verify, _fused_sample.draft_selected_logprobs, _fused_sample.accept_probs, _fused_sample.lse_workspace");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_fused_sample_logits_shape)[0]);
  void* _fused_sample_logits_strides = (((DLTensor*)logits_handle)[0].strides);
  int32_t condval;
  if ((_fused_sample_logits_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_fused_sample_logits_strides)[0]);
  }
  int32_t logits_stride = condval;
  int32_t dev_id = (((DLTensor*)logits_handle)[0].device.device_id);
  void* logits = (((DLTensor*)logits_handle)[0].data);
  if (!(((((DLTensor*)temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_temperatures_strides = (((DLTensor*)temperatures_handle)[0].strides);
  int32_t condval_1;
  if ((_fused_sample_temperatures_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_fused_sample_temperatures_strides)[0]);
  }
  int32_t temp_stride = condval_1;
  void* temperatures = (((DLTensor*)temperatures_handle)[0].data);
  if (!(((((DLTensor*)top_p_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p ndim mismatch, expected 1", (long long)((((DLTensor*)top_p_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_top_p_strides = (((DLTensor*)top_p_handle)[0].strides);
  int32_t condval_2;
  if ((_fused_sample_top_p_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_fused_sample_top_p_strides)[0]);
  }
  int32_t p_stride = condval_2;
  void* top_p = (((DLTensor*)top_p_handle)[0].data);
  if (!(((((DLTensor*)top_k_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k ndim mismatch, expected 1", (long long)((((DLTensor*)top_k_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_top_k_strides = (((DLTensor*)top_k_handle)[0].strides);
  int32_t condval_3;
  if ((_fused_sample_top_k_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_fused_sample_top_k_strides)[0]);
  }
  int32_t k_stride = condval_3;
  void* top_k = (((DLTensor*)top_k_handle)[0].data);
  if (!(((((DLTensor*)sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_sample_positions_strides = (((DLTensor*)sample_positions_handle)[0].strides);
  void* sample_positions = (((DLTensor*)sample_positions_handle)[0].data);
  if (!(((((DLTensor*)seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_seq_seeds_strides = (((DLTensor*)seq_seeds_handle)[0].strides);
  void* seq_seeds = (((DLTensor*)seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)is_verify_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input is_verify ndim mismatch, expected 1", (long long)((((DLTensor*)is_verify_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_is_verify_strides = (((DLTensor*)is_verify_handle)[0].strides);
  void* is_verify = (((DLTensor*)is_verify_handle)[0].data);
  if (!(((((DLTensor*)logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_logprobs_strides = (((DLTensor*)logprobs_handle)[0].strides);
  int32_t condval_4;
  if ((_fused_sample_logprobs_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[0]);
  }
  int32_t logprobs_stride = condval_4;
  void* logprobs = (((DLTensor*)logprobs_handle)[0].data);
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)candidate_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_candidate_token_ids_strides = (((DLTensor*)candidate_token_ids_handle)[0].strides);
  void* candidate_token_ids = (((DLTensor*)candidate_token_ids_handle)[0].data);
  if (!(((((DLTensor*)last_nextn_token_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)last_nextn_token_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable pool_rows requires at least one non-null buffer among: _fused_sample.last_nextn_token_logprobs, _fused_sample.last_next_n_token_ids");
    return -1;
  }
  int32_t pool_rows = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[0]);
  void* _fused_sample_last_nextn_token_logprobs_strides = (((DLTensor*)last_nextn_token_logprobs_handle)[0].strides);
  int32_t condval_5;
  if ((_fused_sample_last_nextn_token_logprobs_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_strides)[0]);
  }
  int32_t last_nextn_llp_stride0 = condval_5;
  void* last_nextn_token_logprobs = (((DLTensor*)last_nextn_token_logprobs_handle)[0].data);
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input mtp_info_read_rows ndim mismatch, expected 1", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_mtp_info_read_rows_strides = (((DLTensor*)mtp_info_read_rows_handle)[0].strides);
  void* mtp_info_read_rows = (((DLTensor*)mtp_info_read_rows_handle)[0].data);
  if (!(((((DLTensor*)last_next_n_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_next_n_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)last_next_n_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_last_next_n_token_ids_strides = (((DLTensor*)last_next_n_token_ids_handle)[0].strides);
  void* last_next_n_token_ids = (((DLTensor*)last_next_n_token_ids_handle)[0].data);
  if (!(((((DLTensor*)accept_result_verify_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_result_verify ndim mismatch, expected 1", (long long)((((DLTensor*)accept_result_verify_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_accept_result_verify_strides = (((DLTensor*)accept_result_verify_handle)[0].strides);
  void* accept_result_verify = (((DLTensor*)accept_result_verify_handle)[0].data);
  if (!(((((DLTensor*)draft_selected_logprobs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input draft_selected_logprobs ndim mismatch, expected 1", (long long)((((DLTensor*)draft_selected_logprobs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_draft_selected_logprobs_strides = (((DLTensor*)draft_selected_logprobs_handle)[0].strides);
  void* draft_selected_logprobs = (((DLTensor*)draft_selected_logprobs_handle)[0].data);
  if (!(((((DLTensor*)accept_probs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_probs ndim mismatch, expected 1", (long long)((((DLTensor*)accept_probs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_accept_probs_strides = (((DLTensor*)accept_probs_handle)[0].strides);
  void* accept_probs = (((DLTensor*)accept_probs_handle)[0].data);
  if (!(((((DLTensor*)lse_workspace_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace ndim mismatch, expected 2", (long long)((((DLTensor*)lse_workspace_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_lse_workspace_strides = (((DLTensor*)lse_workspace_handle)[0].strides);
  void* lse_workspace = (((DLTensor*)lse_workspace_handle)[0].data);
  if (!(((((((DLTensor*)logits_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logits_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logits_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logits dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_fused_sample_logits_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_fused_sample_logits_strides)[1]);
  }
  if (!((condval_6 == 1))) {
    int32_t condval_7;
    if ((_fused_sample_logits_strides == NULL)) {
      condval_7 = 1;
    } else {
      condval_7 = ((int32_t)((int64_t*)_fused_sample_logits_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits strides[1] violates packed ABI constraint", (long long)(condval_7), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logits_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logits_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logits_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits device_type mismatch, expected cuda", (long long)((((DLTensor*)logits_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(logits == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logits data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)temperatures_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)temperatures_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)temperatures_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input temperatures dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_temperatures_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_temperatures_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)temperatures_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)temperatures_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)temperatures_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures device_id violates packed ABI constraint", (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)temperatures_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures device_type mismatch, expected cuda", (long long)((((DLTensor*)temperatures_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input temperatures data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_p_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)top_p_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_p_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_p dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_top_p_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_top_p_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_p_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_p_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_p_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p device_id violates packed ABI constraint", (long long)((((DLTensor*)top_p_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_p_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p device_type mismatch, expected cuda", (long long)((((DLTensor*)top_p_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(top_p == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_p data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_k_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)top_k_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_k_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_k dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_top_k_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_top_k_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_k_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_k_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_k_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k device_id violates packed ABI constraint", (long long)((((DLTensor*)top_k_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_k_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k device_type mismatch, expected cuda", (long long)((((DLTensor*)top_k_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(top_k == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input top_k data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_fused_sample_sample_positions_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_fused_sample_sample_positions_strides)[0]);
  }
  if (!(((condval_8 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_fused_sample_seq_seeds_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_fused_sample_seq_seeds_strides)[0]);
  }
  if (!(((condval_9 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input seq_seeds data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_is_verify_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input is_verify shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_is_verify_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_fused_sample_is_verify_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_fused_sample_is_verify_strides)[0]);
  }
  if (!(((condval_10 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_verify_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input is_verify byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_verify_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input is_verify device_id violates packed ABI constraint", (long long)((((DLTensor*)is_verify_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input is_verify device_type mismatch, expected cuda", (long long)((((DLTensor*)is_verify_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logprobs_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logprobs_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_fused_sample_logprobs_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[1]);
  }
  if (!((condval_11 == 1))) {
    int32_t condval_12;
    if ((_fused_sample_logprobs_strides == NULL)) {
      condval_12 = 1;
    } else {
      condval_12 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs strides[1] violates packed ABI constraint", (long long)(condval_12), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)candidate_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)candidate_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)candidate_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input candidate_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_candidate_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_candidate_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_fused_sample_candidate_token_ids_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_fused_sample_candidate_token_ids_strides)[0]);
  }
  if (!(((condval_13 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input candidate_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)candidate_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)candidate_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)candidate_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)candidate_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(candidate_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input candidate_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[1]) == 4096))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[1])), (long long)(4096));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_fused_sample_last_nextn_token_logprobs_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_strides)[1]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_fused_sample_last_nextn_token_logprobs_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs strides[1] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)last_nextn_token_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)last_nextn_token_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_nextn_token_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(last_nextn_token_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_mtp_info_read_rows_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input mtp_info_read_rows shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_mtp_info_read_rows_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_fused_sample_mtp_info_read_rows_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_fused_sample_mtp_info_read_rows_strides)[0]);
  }
  if (!(((condval_16 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mtp_info_read_rows_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input mtp_info_read_rows byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input mtp_info_read_rows device_id violates packed ABI constraint", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input mtp_info_read_rows device_type mismatch, expected cuda", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(mtp_info_read_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)last_next_n_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)last_next_n_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)last_next_n_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_next_n_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((_fused_sample_last_next_n_token_ids_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_strides)[0]);
  }
  if (!(((condval_17 == 1) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)last_next_n_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_next_n_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)last_next_n_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_next_n_token_ids_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_next_n_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)last_next_n_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_next_n_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input last_next_n_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)last_next_n_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(last_next_n_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)accept_result_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)accept_result_verify_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_result_verify_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_result_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_result_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)accept_result_verify_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)accept_result_verify_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_accept_result_verify_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_result_verify shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_accept_result_verify_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((_fused_sample_accept_result_verify_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_fused_sample_accept_result_verify_strides)[0]);
  }
  if (!(((condval_18 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)accept_result_verify_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_result_verify byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)accept_result_verify_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_result_verify_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_result_verify device_id violates packed ABI constraint", (long long)((((DLTensor*)accept_result_verify_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_result_verify_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_result_verify device_type mismatch, expected cuda", (long long)((((DLTensor*)accept_result_verify_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(accept_result_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)draft_selected_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)draft_selected_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)draft_selected_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_draft_selected_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input draft_selected_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_draft_selected_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((_fused_sample_draft_selected_logprobs_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)_fused_sample_draft_selected_logprobs_strides)[0]);
  }
  if (!(((condval_19 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)draft_selected_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input draft_selected_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)draft_selected_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_selected_logprobs_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input draft_selected_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)draft_selected_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)draft_selected_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input draft_selected_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)draft_selected_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(draft_selected_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)accept_probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)accept_probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)accept_probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_accept_probs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_probs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_accept_probs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((_fused_sample_accept_probs_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)_fused_sample_accept_probs_strides)[0]);
  }
  if (!(((condval_20 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)accept_probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)accept_probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_probs_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_probs device_id violates packed ABI constraint", (long long)((((DLTensor*)accept_probs_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input accept_probs device_type mismatch, expected cuda", (long long)((((DLTensor*)accept_probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(accept_probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)lse_workspace_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)lse_workspace_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)lse_workspace_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input lse_workspace dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == ((int32_t)((int64_t*)_fused_sample_lse_workspace_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_logits_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_sample_lse_workspace_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_sample_lse_workspace_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_sample_lse_workspace_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_fused_sample_lse_workspace_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[1]);
  }
  if (!((condval_21 == 1))) {
    int32_t condval_22;
    if ((_fused_sample_lse_workspace_strides == NULL)) {
      condval_22 = 1;
    } else {
      condval_22 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace strides[1] violates packed ABI constraint", (long long)(condval_22), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_23;
  if ((_fused_sample_lse_workspace_strides == NULL)) {
    condval_23 = 1;
  } else {
    condval_23 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[0]);
  }
  if (!(((condval_23 == 2) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input lse_workspace strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)lse_workspace_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)lse_workspace_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)lse_workspace_handle)[0].device.device_id) == (((DLTensor*)logits_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace device_id violates packed ABI constraint", (long long)((((DLTensor*)lse_workspace_handle)[0].device.device_id)), (long long)((((DLTensor*)logits_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)lse_workspace_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace device_type mismatch, expected cuda", (long long)((((DLTensor*)lse_workspace_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(lse_workspace == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input lse_workspace data pointer is NULL");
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
  if (!(((logits_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((logits_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((logprobs_stride % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((logprobs_stride % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((last_nextn_llp_stride0 % 8) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((last_nextn_llp_stride0 % 8)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (logits == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = logits;
  if (lse_workspace == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = lse_workspace;
  if (temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = temperatures;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)logits_stride);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)temp_stride);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)total_q);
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
  if (_fused_sample_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_fused_sample_kernel", &_fused_sample_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_fused_sample_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  if (accept_probs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = accept_probs;
  if (accept_result_verify == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = accept_result_verify;
  if (candidate_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = candidate_token_ids;
  if (draft_selected_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = draft_selected_logprobs;
  if (is_verify == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = is_verify;
  if (last_next_n_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = last_next_n_token_ids;
  if (last_nextn_token_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = last_nextn_token_logprobs;
  if (logits == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = logits;
  if (logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = logprobs;
  if (lse_workspace == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = lse_workspace;
  if (mtp_info_read_rows == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_ptr) = mtp_info_read_rows;
  if (sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_ptr) = sample_positions;
  if (seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_ptr) = seq_seeds;
  if (temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_ptr) = temperatures;
  if (top_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_ptr) = top_k;
  if (top_p == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_ptr) = top_p;
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)k_stride);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)last_nextn_llp_stride0);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)logits_stride);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = ((int64_t)logprobs_stride);
  (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = ((int64_t)p_stride);
  (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = ((int64_t)pool_rows);
  (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[22].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_int64) = ((int64_t)seed_offset);
  (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[23].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_int64) = ((int64_t)temp_stride);
  (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[24].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[25].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[26].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[27].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[27].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[27].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[28].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[28].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[28].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[29].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[29].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[29].v_int64) = ((int64_t)33920);
  (((TVMFFIAny*)stack_ffi_any)[30].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[30].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[30].v_int64) = (int64_t)0;
  if (_fused_sample_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_fused_sample_kernel_1", &_fused_sample_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_fused_sample_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 30, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__fused_sample(self, args, num_args, result);
}
