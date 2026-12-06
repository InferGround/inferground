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
  TL_ALIGN(128) TVMFFIAny stack[22];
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
  bool _fused_sample_mtp_info_read_rows_is_null = (mtp_info_read_rows_handle == NULL);
  bool _fused_sample_last_next_n_token_ids_is_null = (last_next_n_token_ids_handle == NULL);
  bool _fused_sample_accept_result_verify_is_null = (accept_result_verify_handle == NULL);
  bool _fused_sample_draft_selected_logprobs_is_null = (draft_selected_logprobs_handle == NULL);
  bool _fused_sample_accept_probs_is_null = (accept_probs_handle == NULL);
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
  void* condval;
  if (!_fused_sample_is_verify_is_null) {
    condval = (((DLTensor*)is_verify_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _fused_sample_is_verify_shape = condval;
  void* _fused_sample_logprobs_shape = (((DLTensor*)logprobs_handle)[0].shape);
  void* _fused_sample_candidate_token_ids_shape = (((DLTensor*)candidate_token_ids_handle)[0].shape);
  void* condval_1;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_1 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _fused_sample_last_nextn_token_logprobs_shape = condval_1;
  void* condval_2;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_2 = (((DLTensor*)mtp_info_read_rows_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _fused_sample_mtp_info_read_rows_shape = condval_2;
  void* condval_3;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_3 = (((DLTensor*)last_next_n_token_ids_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* _fused_sample_last_next_n_token_ids_shape = condval_3;
  void* condval_4;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_4 = (((DLTensor*)accept_result_verify_handle)[0].shape);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* _fused_sample_accept_result_verify_shape = condval_4;
  void* condval_5;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_5 = (((DLTensor*)draft_selected_logprobs_handle)[0].shape);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* _fused_sample_draft_selected_logprobs_shape = condval_5;
  void* condval_6;
  if (!_fused_sample_accept_probs_is_null) {
    condval_6 = (((DLTensor*)accept_probs_handle)[0].shape);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__6)));
  }
  void* _fused_sample_accept_probs_shape = condval_6;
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
  int32_t condval_7;
  if ((_fused_sample_logits_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_fused_sample_logits_strides)[0]);
  }
  int32_t logits_stride = condval_7;
  int32_t dev_id = (((DLTensor*)logits_handle)[0].device.device_id);
  void* logits = (((DLTensor*)logits_handle)[0].data);
  if (!(((((DLTensor*)temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_temperatures_strides = (((DLTensor*)temperatures_handle)[0].strides);
  int32_t condval_8;
  if ((_fused_sample_temperatures_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_fused_sample_temperatures_strides)[0]);
  }
  int32_t temp_stride = condval_8;
  void* temperatures = (((DLTensor*)temperatures_handle)[0].data);
  if (!(((((DLTensor*)top_p_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_p ndim mismatch, expected 1", (long long)((((DLTensor*)top_p_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_top_p_strides = (((DLTensor*)top_p_handle)[0].strides);
  int32_t condval_9;
  if ((_fused_sample_top_p_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_fused_sample_top_p_strides)[0]);
  }
  int32_t p_stride = condval_9;
  void* top_p = (((DLTensor*)top_p_handle)[0].data);
  if (!(((((DLTensor*)top_k_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input top_k ndim mismatch, expected 1", (long long)((((DLTensor*)top_k_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_top_k_strides = (((DLTensor*)top_k_handle)[0].strides);
  int32_t condval_10;
  if ((_fused_sample_top_k_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_fused_sample_top_k_strides)[0]);
  }
  int32_t k_stride = condval_10;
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
  if (!((_fused_sample_is_verify_is_null || ((((DLTensor*)is_verify_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify ndim mismatch, expected 1");
    return -1;
  }
  void* condval_11;
  if (!_fused_sample_is_verify_is_null) {
    condval_11 = (((DLTensor*)is_verify_handle)[0].strides);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__7)));
  }
  void* _fused_sample_is_verify_strides = condval_11;
  void* condval_12;
  if (!_fused_sample_is_verify_is_null) {
    condval_12 = (((DLTensor*)is_verify_handle)[0].data);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_12 = (*(void* *)(&(v__8)));
  }
  void* is_verify = condval_12;
  if (!(((((DLTensor*)logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_logprobs_strides = (((DLTensor*)logprobs_handle)[0].strides);
  int32_t condval_13;
  if ((_fused_sample_logprobs_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[0]);
  }
  int32_t logprobs_stride = condval_13;
  void* logprobs = (((DLTensor*)logprobs_handle)[0].data);
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input candidate_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)candidate_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_sample_candidate_token_ids_strides = (((DLTensor*)candidate_token_ids_handle)[0].strides);
  void* candidate_token_ids = (((DLTensor*)candidate_token_ids_handle)[0].data);
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || ((((DLTensor*)last_nextn_token_logprobs_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs ndim mismatch, expected 2");
    return -1;
  }
  int32_t condval_14;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_14 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[0]);
  } else {
    int32_t condval_15;
    if (!_fused_sample_last_next_n_token_ids_is_null) {
      condval_15 = ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_shape)[0]);
    } else {
      condval_15 = 0;
    }
    condval_14 = condval_15;
  }
  int32_t pool_rows = condval_14;
  void* condval_16;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_16 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].strides);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_16 = (*(void* *)(&(v__9)));
  }
  void* _fused_sample_last_nextn_token_logprobs_strides = condval_16;
  int32_t condval_17;
  if ((_fused_sample_last_nextn_token_logprobs_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_strides)[0]);
  }
  int32_t last_nextn_llp_stride0 = condval_17;
  void* condval_18;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_18 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].data);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_18 = (*(void* *)(&(v__10)));
  }
  void* last_nextn_token_logprobs = condval_18;
  if (!((_fused_sample_mtp_info_read_rows_is_null || ((((DLTensor*)mtp_info_read_rows_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows ndim mismatch, expected 1");
    return -1;
  }
  void* condval_19;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_19 = (((DLTensor*)mtp_info_read_rows_handle)[0].strides);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_19 = (*(void* *)(&(v__11)));
  }
  void* _fused_sample_mtp_info_read_rows_strides = condval_19;
  void* condval_20;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_20 = (((DLTensor*)mtp_info_read_rows_handle)[0].data);
  } else {
    uint64_t v__12 = (uint64_t)0;
    condval_20 = (*(void* *)(&(v__12)));
  }
  void* mtp_info_read_rows = condval_20;
  if (!((_fused_sample_last_next_n_token_ids_is_null || ((((DLTensor*)last_next_n_token_ids_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids ndim mismatch, expected 1");
    return -1;
  }
  void* condval_21;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_21 = (((DLTensor*)last_next_n_token_ids_handle)[0].strides);
  } else {
    uint64_t v__13 = (uint64_t)0;
    condval_21 = (*(void* *)(&(v__13)));
  }
  void* _fused_sample_last_next_n_token_ids_strides = condval_21;
  void* condval_22;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_22 = (((DLTensor*)last_next_n_token_ids_handle)[0].data);
  } else {
    uint64_t v__14 = (uint64_t)0;
    condval_22 = (*(void* *)(&(v__14)));
  }
  void* last_next_n_token_ids = condval_22;
  if (!((_fused_sample_accept_result_verify_is_null || ((((DLTensor*)accept_result_verify_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify ndim mismatch, expected 1");
    return -1;
  }
  void* condval_23;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_23 = (((DLTensor*)accept_result_verify_handle)[0].strides);
  } else {
    uint64_t v__15 = (uint64_t)0;
    condval_23 = (*(void* *)(&(v__15)));
  }
  void* _fused_sample_accept_result_verify_strides = condval_23;
  void* condval_24;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_24 = (((DLTensor*)accept_result_verify_handle)[0].data);
  } else {
    uint64_t v__16 = (uint64_t)0;
    condval_24 = (*(void* *)(&(v__16)));
  }
  void* accept_result_verify = condval_24;
  if (!((_fused_sample_draft_selected_logprobs_is_null || ((((DLTensor*)draft_selected_logprobs_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs ndim mismatch, expected 1");
    return -1;
  }
  void* condval_25;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_25 = (((DLTensor*)draft_selected_logprobs_handle)[0].strides);
  } else {
    uint64_t v__17 = (uint64_t)0;
    condval_25 = (*(void* *)(&(v__17)));
  }
  void* _fused_sample_draft_selected_logprobs_strides = condval_25;
  void* condval_26;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_26 = (((DLTensor*)draft_selected_logprobs_handle)[0].data);
  } else {
    uint64_t v__18 = (uint64_t)0;
    condval_26 = (*(void* *)(&(v__18)));
  }
  void* draft_selected_logprobs = condval_26;
  if (!((_fused_sample_accept_probs_is_null || ((((DLTensor*)accept_probs_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs ndim mismatch, expected 1");
    return -1;
  }
  void* condval_27;
  if (!_fused_sample_accept_probs_is_null) {
    condval_27 = (((DLTensor*)accept_probs_handle)[0].strides);
  } else {
    uint64_t v__19 = (uint64_t)0;
    condval_27 = (*(void* *)(&(v__19)));
  }
  void* _fused_sample_accept_probs_strides = condval_27;
  void* condval_28;
  if (!_fused_sample_accept_probs_is_null) {
    condval_28 = (((DLTensor*)accept_probs_handle)[0].data);
  } else {
    uint64_t v__20 = (uint64_t)0;
    condval_28 = (*(void* *)(&(v__20)));
  }
  void* accept_probs = condval_28;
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
  int32_t condval_29;
  if ((_fused_sample_logits_strides == NULL)) {
    condval_29 = 1;
  } else {
    condval_29 = ((int32_t)((int64_t*)_fused_sample_logits_strides)[1]);
  }
  if (!((condval_29 == 1))) {
    int32_t condval_30;
    if ((_fused_sample_logits_strides == NULL)) {
      condval_30 = 1;
    } else {
      condval_30 = ((int32_t)((int64_t*)_fused_sample_logits_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logits strides[1] violates packed ABI constraint", (long long)(condval_30), (long long)(1));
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
  int32_t condval_31;
  if ((_fused_sample_sample_positions_strides == NULL)) {
    condval_31 = 1;
  } else {
    condval_31 = ((int32_t)((int64_t*)_fused_sample_sample_positions_strides)[0]);
  }
  if (!(((condval_31 == 1) || (total_q == 1)))) {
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
  int32_t condval_32;
  if ((_fused_sample_seq_seeds_strides == NULL)) {
    condval_32 = 1;
  } else {
    condval_32 = ((int32_t)((int64_t*)_fused_sample_seq_seeds_strides)[0]);
  }
  if (!(((condval_32 == 1) || (total_q == 1)))) {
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
  uint8_t condval_33;
  if (!_fused_sample_is_verify_is_null) {
    condval_33 = (((DLTensor*)is_verify_handle)[0].dtype.code);
  } else {
    condval_33 = (uint8_t)6;
  }
  uint8_t condval_34;
  if (!_fused_sample_is_verify_is_null) {
    condval_34 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_34 = (uint8_t)8;
  }
  uint16_t condval_35;
  if (!_fused_sample_is_verify_is_null) {
    condval_35 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_35 = (uint16_t)1;
  }
  uint8_t condval_36;
  if (!_fused_sample_is_verify_is_null) {
    condval_36 = (((DLTensor*)is_verify_handle)[0].dtype.code);
  } else {
    condval_36 = (uint8_t)6;
  }
  uint8_t condval_37;
  if (!_fused_sample_is_verify_is_null) {
    condval_37 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_37 = (uint8_t)8;
  }
  uint16_t condval_38;
  if (!_fused_sample_is_verify_is_null) {
    condval_38 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_38 = (uint16_t)1;
  }
  uint8_t condval_39;
  if (!_fused_sample_is_verify_is_null) {
    condval_39 = (((DLTensor*)is_verify_handle)[0].dtype.code);
  } else {
    condval_39 = (uint8_t)6;
  }
  uint8_t condval_40;
  if (!_fused_sample_is_verify_is_null) {
    condval_40 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_40 = (uint8_t)8;
  }
  uint16_t condval_41;
  if (!_fused_sample_is_verify_is_null) {
    condval_41 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_41 = (uint16_t)1;
  }
  uint8_t condval_42;
  if (!_fused_sample_is_verify_is_null) {
    condval_42 = (((DLTensor*)is_verify_handle)[0].dtype.code);
  } else {
    condval_42 = (uint8_t)6;
  }
  uint8_t condval_43;
  if (!_fused_sample_is_verify_is_null) {
    condval_43 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_43 = (uint8_t)8;
  }
  uint16_t condval_44;
  if (!_fused_sample_is_verify_is_null) {
    condval_44 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_44 = (uint16_t)1;
  }
  uint8_t condval_45;
  if (!_fused_sample_is_verify_is_null) {
    condval_45 = (((DLTensor*)is_verify_handle)[0].dtype.code);
  } else {
    condval_45 = (uint8_t)6;
  }
  uint8_t condval_46;
  if (!_fused_sample_is_verify_is_null) {
    condval_46 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_46 = (uint8_t)8;
  }
  uint16_t condval_47;
  if (!_fused_sample_is_verify_is_null) {
    condval_47 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_47 = (uint16_t)1;
  }
  uint8_t condval_48;
  if (!_fused_sample_is_verify_is_null) {
    condval_48 = (((DLTensor*)is_verify_handle)[0].dtype.bits);
  } else {
    condval_48 = (uint8_t)8;
  }
  uint16_t condval_49;
  if (!_fused_sample_is_verify_is_null) {
    condval_49 = (((DLTensor*)is_verify_handle)[0].dtype.lanes);
  } else {
    condval_49 = (uint16_t)1;
  }
  if (!(((((((_fused_sample_is_verify_is_null || (((condval_33 == (uint8_t)6) && (condval_34 == (uint8_t)8)) && (condval_35 == (uint16_t)1))) || (((condval_36 == (uint8_t)0) && (condval_37 == (uint8_t)8)) && (condval_38 == (uint16_t)1))) || (((condval_39 == (uint8_t)1) && (condval_40 == (uint8_t)8)) && (condval_41 == (uint16_t)1))) || (((condval_42 == (uint8_t)6) && (condval_43 == (uint8_t)8)) && (condval_44 == (uint16_t)1))) || (((condval_45 == (uint8_t)6) && (condval_46 == (uint8_t)1)) && (condval_47 == (uint16_t)1))) || ((condval_48 == (uint8_t)1) && (condval_49 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_50;
  if (!_fused_sample_is_verify_is_null) {
    condval_50 = ((int32_t)((int64_t*)_fused_sample_is_verify_shape)[0]);
  } else {
    condval_50 = 0;
  }
  if (!((_fused_sample_is_verify_is_null || (((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == condval_50)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_51;
  if ((_fused_sample_is_verify_strides == NULL)) {
    condval_51 = 1;
  } else {
    condval_51 = ((int32_t)((int64_t*)_fused_sample_is_verify_strides)[0]);
  }
  if (!(((_fused_sample_is_verify_is_null || (condval_51 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_52;
  if (!_fused_sample_is_verify_is_null) {
    condval_52 = (((DLTensor*)is_verify_handle)[0].byte_offset);
  } else {
    condval_52 = (uint64_t)0;
  }
  if (!((_fused_sample_is_verify_is_null || ((uint64_t)0 == condval_52)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_53;
  if (!_fused_sample_is_verify_is_null) {
    condval_53 = (((DLTensor*)is_verify_handle)[0].device.device_id);
  } else {
    condval_53 = 0;
  }
  if (!((_fused_sample_is_verify_is_null || (condval_53 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_54;
  if (!_fused_sample_is_verify_is_null) {
    condval_54 = (((DLTensor*)is_verify_handle)[0].device.device_type);
  } else {
    condval_54 = 0;
  }
  if (!((_fused_sample_is_verify_is_null || (condval_54 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input is_verify device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_is_verify_is_null || (total_q == 0)) || !(is_verify == NULL)))) {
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
  int32_t condval_55;
  if ((_fused_sample_logprobs_strides == NULL)) {
    condval_55 = 1;
  } else {
    condval_55 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[1]);
  }
  if (!((condval_55 == 1))) {
    int32_t condval_56;
    if ((_fused_sample_logprobs_strides == NULL)) {
      condval_56 = 1;
    } else {
      condval_56 = ((int32_t)((int64_t*)_fused_sample_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input logprobs strides[1] violates packed ABI constraint", (long long)(condval_56), (long long)(1));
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
  int32_t condval_57;
  if ((_fused_sample_candidate_token_ids_strides == NULL)) {
    condval_57 = 1;
  } else {
    condval_57 = ((int32_t)((int64_t*)_fused_sample_candidate_token_ids_strides)[0]);
  }
  if (!(((condval_57 == 1) || (total_q == 1)))) {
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
  uint8_t condval_58;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_58 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.code);
  } else {
    condval_58 = (uint8_t)2;
  }
  uint8_t condval_59;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_59 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.bits);
  } else {
    condval_59 = (uint8_t)32;
  }
  uint16_t condval_60;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_60 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].dtype.lanes);
  } else {
    condval_60 = (uint16_t)1;
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || (((condval_58 == (uint8_t)2) && (condval_59 == (uint8_t)32)) && (condval_60 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_61;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_61 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[1]);
  } else {
    condval_61 = 0;
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || (condval_61 == 4096)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_62;
  if ((_fused_sample_last_nextn_token_logprobs_strides == NULL)) {
    condval_62 = 1;
  } else {
    condval_62 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_strides)[1]);
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || (condval_62 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs strides[1] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_63;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_63 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].byte_offset);
  } else {
    condval_63 = (uint64_t)0;
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || ((uint64_t)0 == condval_63)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_64;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_64 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_id);
  } else {
    condval_64 = 0;
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || (condval_64 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_65;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_65 = (((DLTensor*)last_nextn_token_logprobs_handle)[0].device.device_type);
  } else {
    condval_65 = 0;
  }
  if (!((_fused_sample_last_nextn_token_logprobs_is_null || (condval_65 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_last_nextn_token_logprobs_is_null || (pool_rows == 0)) || !(last_nextn_token_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_nextn_token_logprobs data pointer is NULL");
    return -1;
  }
  uint8_t condval_66;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_66 = (((DLTensor*)mtp_info_read_rows_handle)[0].dtype.code);
  } else {
    condval_66 = (uint8_t)0;
  }
  uint8_t condval_67;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_67 = (((DLTensor*)mtp_info_read_rows_handle)[0].dtype.bits);
  } else {
    condval_67 = (uint8_t)32;
  }
  uint16_t condval_68;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_68 = (((DLTensor*)mtp_info_read_rows_handle)[0].dtype.lanes);
  } else {
    condval_68 = (uint16_t)1;
  }
  if (!((_fused_sample_mtp_info_read_rows_is_null || (((condval_66 == (uint8_t)0) && (condval_67 == (uint8_t)32)) && (condval_68 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_69;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_69 = ((int32_t)((int64_t*)_fused_sample_mtp_info_read_rows_shape)[0]);
  } else {
    condval_69 = 0;
  }
  if (!((_fused_sample_mtp_info_read_rows_is_null || (((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == condval_69)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_70;
  if ((_fused_sample_mtp_info_read_rows_strides == NULL)) {
    condval_70 = 1;
  } else {
    condval_70 = ((int32_t)((int64_t*)_fused_sample_mtp_info_read_rows_strides)[0]);
  }
  if (!(((_fused_sample_mtp_info_read_rows_is_null || (condval_70 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_71;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_71 = (((DLTensor*)mtp_info_read_rows_handle)[0].byte_offset);
  } else {
    condval_71 = (uint64_t)0;
  }
  if (!((_fused_sample_mtp_info_read_rows_is_null || ((uint64_t)0 == condval_71)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_72;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_72 = (((DLTensor*)mtp_info_read_rows_handle)[0].device.device_id);
  } else {
    condval_72 = 0;
  }
  if (!((_fused_sample_mtp_info_read_rows_is_null || (condval_72 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_73;
  if (!_fused_sample_mtp_info_read_rows_is_null) {
    condval_73 = (((DLTensor*)mtp_info_read_rows_handle)[0].device.device_type);
  } else {
    condval_73 = 0;
  }
  if (!((_fused_sample_mtp_info_read_rows_is_null || (condval_73 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_mtp_info_read_rows_is_null || (total_q == 0)) || !(mtp_info_read_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input mtp_info_read_rows data pointer is NULL");
    return -1;
  }
  uint8_t condval_74;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_74 = (((DLTensor*)last_next_n_token_ids_handle)[0].dtype.code);
  } else {
    condval_74 = (uint8_t)0;
  }
  uint8_t condval_75;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_75 = (((DLTensor*)last_next_n_token_ids_handle)[0].dtype.bits);
  } else {
    condval_75 = (uint8_t)32;
  }
  uint16_t condval_76;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_76 = (((DLTensor*)last_next_n_token_ids_handle)[0].dtype.lanes);
  } else {
    condval_76 = (uint16_t)1;
  }
  if (!((_fused_sample_last_next_n_token_ids_is_null || (((condval_74 == (uint8_t)0) && (condval_75 == (uint8_t)32)) && (condval_76 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_77;
  if (!_fused_sample_last_nextn_token_logprobs_is_null) {
    condval_77 = ((int32_t)((int64_t*)_fused_sample_last_nextn_token_logprobs_shape)[0]);
  } else {
    int32_t condval_78;
    if (!_fused_sample_last_next_n_token_ids_is_null) {
      condval_78 = ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_shape)[0]);
    } else {
      condval_78 = 0;
    }
    condval_77 = condval_78;
  }
  int32_t condval_79;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_79 = ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_shape)[0]);
  } else {
    condval_79 = 0;
  }
  if (!((_fused_sample_last_next_n_token_ids_is_null || (condval_77 == condval_79)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_80;
  if ((_fused_sample_last_next_n_token_ids_strides == NULL)) {
    condval_80 = 1;
  } else {
    condval_80 = ((int32_t)((int64_t*)_fused_sample_last_next_n_token_ids_strides)[0]);
  }
  if (!(((_fused_sample_last_next_n_token_ids_is_null || (condval_80 == 1)) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_81;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_81 = (((DLTensor*)last_next_n_token_ids_handle)[0].byte_offset);
  } else {
    condval_81 = (uint64_t)0;
  }
  if (!((_fused_sample_last_next_n_token_ids_is_null || ((uint64_t)0 == condval_81)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_82;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_82 = (((DLTensor*)last_next_n_token_ids_handle)[0].device.device_id);
  } else {
    condval_82 = 0;
  }
  if (!((_fused_sample_last_next_n_token_ids_is_null || (condval_82 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_83;
  if (!_fused_sample_last_next_n_token_ids_is_null) {
    condval_83 = (((DLTensor*)last_next_n_token_ids_handle)[0].device.device_type);
  } else {
    condval_83 = 0;
  }
  if (!((_fused_sample_last_next_n_token_ids_is_null || (condval_83 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_last_next_n_token_ids_is_null || (pool_rows == 0)) || !(last_next_n_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input last_next_n_token_ids data pointer is NULL");
    return -1;
  }
  uint8_t condval_84;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_84 = (((DLTensor*)accept_result_verify_handle)[0].dtype.code);
  } else {
    condval_84 = (uint8_t)6;
  }
  uint8_t condval_85;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_85 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_85 = (uint8_t)8;
  }
  uint16_t condval_86;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_86 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_86 = (uint16_t)1;
  }
  uint8_t condval_87;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_87 = (((DLTensor*)accept_result_verify_handle)[0].dtype.code);
  } else {
    condval_87 = (uint8_t)6;
  }
  uint8_t condval_88;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_88 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_88 = (uint8_t)8;
  }
  uint16_t condval_89;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_89 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_89 = (uint16_t)1;
  }
  uint8_t condval_90;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_90 = (((DLTensor*)accept_result_verify_handle)[0].dtype.code);
  } else {
    condval_90 = (uint8_t)6;
  }
  uint8_t condval_91;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_91 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_91 = (uint8_t)8;
  }
  uint16_t condval_92;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_92 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_92 = (uint16_t)1;
  }
  uint8_t condval_93;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_93 = (((DLTensor*)accept_result_verify_handle)[0].dtype.code);
  } else {
    condval_93 = (uint8_t)6;
  }
  uint8_t condval_94;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_94 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_94 = (uint8_t)8;
  }
  uint16_t condval_95;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_95 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_95 = (uint16_t)1;
  }
  uint8_t condval_96;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_96 = (((DLTensor*)accept_result_verify_handle)[0].dtype.code);
  } else {
    condval_96 = (uint8_t)6;
  }
  uint8_t condval_97;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_97 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_97 = (uint8_t)8;
  }
  uint16_t condval_98;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_98 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_98 = (uint16_t)1;
  }
  uint8_t condval_99;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_99 = (((DLTensor*)accept_result_verify_handle)[0].dtype.bits);
  } else {
    condval_99 = (uint8_t)8;
  }
  uint16_t condval_100;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_100 = (((DLTensor*)accept_result_verify_handle)[0].dtype.lanes);
  } else {
    condval_100 = (uint16_t)1;
  }
  if (!(((((((_fused_sample_accept_result_verify_is_null || (((condval_84 == (uint8_t)6) && (condval_85 == (uint8_t)8)) && (condval_86 == (uint16_t)1))) || (((condval_87 == (uint8_t)0) && (condval_88 == (uint8_t)8)) && (condval_89 == (uint16_t)1))) || (((condval_90 == (uint8_t)1) && (condval_91 == (uint8_t)8)) && (condval_92 == (uint16_t)1))) || (((condval_93 == (uint8_t)6) && (condval_94 == (uint8_t)8)) && (condval_95 == (uint16_t)1))) || (((condval_96 == (uint8_t)6) && (condval_97 == (uint8_t)1)) && (condval_98 == (uint16_t)1))) || ((condval_99 == (uint8_t)1) && (condval_100 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_101;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_101 = ((int32_t)((int64_t*)_fused_sample_accept_result_verify_shape)[0]);
  } else {
    condval_101 = 0;
  }
  if (!((_fused_sample_accept_result_verify_is_null || (((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == condval_101)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_102;
  if ((_fused_sample_accept_result_verify_strides == NULL)) {
    condval_102 = 1;
  } else {
    condval_102 = ((int32_t)((int64_t*)_fused_sample_accept_result_verify_strides)[0]);
  }
  if (!(((_fused_sample_accept_result_verify_is_null || (condval_102 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_103;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_103 = (((DLTensor*)accept_result_verify_handle)[0].byte_offset);
  } else {
    condval_103 = (uint64_t)0;
  }
  if (!((_fused_sample_accept_result_verify_is_null || ((uint64_t)0 == condval_103)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_104;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_104 = (((DLTensor*)accept_result_verify_handle)[0].device.device_id);
  } else {
    condval_104 = 0;
  }
  if (!((_fused_sample_accept_result_verify_is_null || (condval_104 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_105;
  if (!_fused_sample_accept_result_verify_is_null) {
    condval_105 = (((DLTensor*)accept_result_verify_handle)[0].device.device_type);
  } else {
    condval_105 = 0;
  }
  if (!((_fused_sample_accept_result_verify_is_null || (condval_105 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_accept_result_verify_is_null || (total_q == 0)) || !(accept_result_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_result_verify data pointer is NULL");
    return -1;
  }
  uint8_t condval_106;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_106 = (((DLTensor*)draft_selected_logprobs_handle)[0].dtype.code);
  } else {
    condval_106 = (uint8_t)2;
  }
  uint8_t condval_107;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_107 = (((DLTensor*)draft_selected_logprobs_handle)[0].dtype.bits);
  } else {
    condval_107 = (uint8_t)32;
  }
  uint16_t condval_108;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_108 = (((DLTensor*)draft_selected_logprobs_handle)[0].dtype.lanes);
  } else {
    condval_108 = (uint16_t)1;
  }
  if (!((_fused_sample_draft_selected_logprobs_is_null || (((condval_106 == (uint8_t)2) && (condval_107 == (uint8_t)32)) && (condval_108 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_109;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_109 = ((int32_t)((int64_t*)_fused_sample_draft_selected_logprobs_shape)[0]);
  } else {
    condval_109 = 0;
  }
  if (!((_fused_sample_draft_selected_logprobs_is_null || (((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == condval_109)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_110;
  if ((_fused_sample_draft_selected_logprobs_strides == NULL)) {
    condval_110 = 1;
  } else {
    condval_110 = ((int32_t)((int64_t*)_fused_sample_draft_selected_logprobs_strides)[0]);
  }
  if (!(((_fused_sample_draft_selected_logprobs_is_null || (condval_110 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_111;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_111 = (((DLTensor*)draft_selected_logprobs_handle)[0].byte_offset);
  } else {
    condval_111 = (uint64_t)0;
  }
  if (!((_fused_sample_draft_selected_logprobs_is_null || ((uint64_t)0 == condval_111)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_112;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_112 = (((DLTensor*)draft_selected_logprobs_handle)[0].device.device_id);
  } else {
    condval_112 = 0;
  }
  if (!((_fused_sample_draft_selected_logprobs_is_null || (condval_112 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_113;
  if (!_fused_sample_draft_selected_logprobs_is_null) {
    condval_113 = (((DLTensor*)draft_selected_logprobs_handle)[0].device.device_type);
  } else {
    condval_113 = 0;
  }
  if (!((_fused_sample_draft_selected_logprobs_is_null || (condval_113 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_draft_selected_logprobs_is_null || (total_q == 0)) || !(draft_selected_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input draft_selected_logprobs data pointer is NULL");
    return -1;
  }
  uint8_t condval_114;
  if (!_fused_sample_accept_probs_is_null) {
    condval_114 = (((DLTensor*)accept_probs_handle)[0].dtype.code);
  } else {
    condval_114 = (uint8_t)2;
  }
  uint8_t condval_115;
  if (!_fused_sample_accept_probs_is_null) {
    condval_115 = (((DLTensor*)accept_probs_handle)[0].dtype.bits);
  } else {
    condval_115 = (uint8_t)32;
  }
  uint16_t condval_116;
  if (!_fused_sample_accept_probs_is_null) {
    condval_116 = (((DLTensor*)accept_probs_handle)[0].dtype.lanes);
  } else {
    condval_116 = (uint16_t)1;
  }
  if (!((_fused_sample_accept_probs_is_null || (((condval_114 == (uint8_t)2) && (condval_115 == (uint8_t)32)) && (condval_116 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_117;
  if (!_fused_sample_accept_probs_is_null) {
    condval_117 = ((int32_t)((int64_t*)_fused_sample_accept_probs_shape)[0]);
  } else {
    condval_117 = 0;
  }
  if (!((_fused_sample_accept_probs_is_null || (((int32_t)((int64_t*)_fused_sample_logits_shape)[0]) == condval_117)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_118;
  if ((_fused_sample_accept_probs_strides == NULL)) {
    condval_118 = 1;
  } else {
    condval_118 = ((int32_t)((int64_t*)_fused_sample_accept_probs_strides)[0]);
  }
  if (!(((_fused_sample_accept_probs_is_null || (condval_118 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_119;
  if (!_fused_sample_accept_probs_is_null) {
    condval_119 = (((DLTensor*)accept_probs_handle)[0].byte_offset);
  } else {
    condval_119 = (uint64_t)0;
  }
  if (!((_fused_sample_accept_probs_is_null || ((uint64_t)0 == condval_119)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_120;
  if (!_fused_sample_accept_probs_is_null) {
    condval_120 = (((DLTensor*)accept_probs_handle)[0].device.device_id);
  } else {
    condval_120 = 0;
  }
  if (!((_fused_sample_accept_probs_is_null || (condval_120 == (((DLTensor*)logits_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_121;
  if (!_fused_sample_accept_probs_is_null) {
    condval_121 = (((DLTensor*)accept_probs_handle)[0].device.device_type);
  } else {
    condval_121 = 0;
  }
  if (!((_fused_sample_accept_probs_is_null || (condval_121 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_sample input accept_probs device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_sample_accept_probs_is_null || (total_q == 0)) || !(accept_probs == NULL)))) {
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
  int32_t condval_122;
  if ((_fused_sample_lse_workspace_strides == NULL)) {
    condval_122 = 1;
  } else {
    condval_122 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[1]);
  }
  if (!((condval_122 == 1))) {
    int32_t condval_123;
    if ((_fused_sample_lse_workspace_strides == NULL)) {
      condval_123 = 1;
    } else {
      condval_123 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_sample input lse_workspace strides[1] violates packed ABI constraint", (long long)(condval_123), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_124;
  if ((_fused_sample_lse_workspace_strides == NULL)) {
    condval_124 = 1;
  } else {
    condval_124 = ((int32_t)((int64_t*)_fused_sample_lse_workspace_strides)[0]);
  }
  if (!(((condval_124 == 2) || (total_q == 1)))) {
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
  if (candidate_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = candidate_token_ids;
  if (logits == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = logits;
  if (logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = logprobs;
  if (lse_workspace == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = lse_workspace;
  if (sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = sample_positions;
  if (seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = seq_seeds;
  if (temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = temperatures;
  if (top_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = top_k;
  if (top_p == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = top_p;
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)k_stride);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)logits_stride);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)logprobs_stride);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)p_stride);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)seed_offset);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)temp_stride);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = ((int64_t)18544);
  (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = (int64_t)0;
  if (_fused_sample_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_fused_sample_kernel_1", &_fused_sample_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_fused_sample_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 21, &result_3) != 0) {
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
