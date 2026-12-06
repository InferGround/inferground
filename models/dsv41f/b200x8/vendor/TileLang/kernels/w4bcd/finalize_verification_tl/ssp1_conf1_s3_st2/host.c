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
static void* _finalize_verification_kernel_packed = NULL;
static void* _finalize_verification_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__finalize_verification(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__finalize_verification(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[40];
  void* stack_ffi_any = stack;
  if (!((num_args == 30))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_finalize_verification: num_args should be 30", (long long)(num_args), (long long)(30));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification: args pointer is NULL");
    return -1;
  }
  int32_t effective_accept_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((effective_accept_handle_type_index == 0) || (effective_accept_handle_type_index == 4)) || (effective_accept_handle_type_index == 7)) || (64 <= effective_accept_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_accept expected pointer or tensor handle");
    return -1;
  }
  int32_t is_final_input_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((is_final_input_handle_type_index == 0) || (is_final_input_handle_type_index == 4)) || (is_final_input_handle_type_index == 7)) || (64 <= is_final_input_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_final_input expected pointer or tensor handle");
    return -1;
  }
  int32_t effective_token_ids_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((effective_token_ids_handle_type_index == 0) || (effective_token_ids_handle_type_index == 4)) || (effective_token_ids_handle_type_index == 7)) || (64 <= effective_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t token_logprobs_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((token_logprobs_handle_type_index == 0) || (token_logprobs_handle_type_index == 4)) || (token_logprobs_handle_type_index == 7)) || (64 <= token_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input token_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t sum_smaller_probs_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((sum_smaller_probs_handle_type_index == 0) || (sum_smaller_probs_handle_type_index == 4)) || (sum_smaller_probs_handle_type_index == 7)) || (64 <= sum_smaller_probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sum_smaller_probs expected pointer or tensor handle");
    return -1;
  }
  int32_t top_logprobs_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((top_logprobs_handle_type_index == 0) || (top_logprobs_handle_type_index == 4)) || (top_logprobs_handle_type_index == 7)) || (64 <= top_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t top_token_ids_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((top_token_ids_handle_type_index == 0) || (top_token_ids_handle_type_index == 4)) || (top_token_ids_handle_type_index == 7)) || (64 <= top_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t ftp_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((ftp_handle_type_index == 0) || (ftp_handle_type_index == 4)) || (ftp_handle_type_index == 7)) || (64 <= ftp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input ftp expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlen_q_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((seqlen_q_handle_type_index == 0) || (seqlen_q_handle_type_index == 4)) || (seqlen_q_handle_type_index == 7)) || (64 <= seqlen_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q expected pointer or tensor handle");
    return -1;
  }
  int32_t row_to_req_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((row_to_req_handle_type_index == 0) || (row_to_req_handle_type_index == 4)) || (row_to_req_handle_type_index == 7)) || (64 <= row_to_req_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input row_to_req expected pointer or tensor handle");
    return -1;
  }
  int32_t is_verify_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((is_verify_handle_type_index == 0) || (is_verify_handle_type_index == 4)) || (is_verify_handle_type_index == 7)) || (64 <= is_verify_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_verify expected pointer or tensor handle");
    return -1;
  }
  int32_t accept_probs_handle_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((((accept_probs_handle_type_index == 0) || (accept_probs_handle_type_index == 4)) || (accept_probs_handle_type_index == 7)) || (64 <= accept_probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input accept_probs expected pointer or tensor handle");
    return -1;
  }
  int32_t confidence_pool_handle_type_index = (((TVMFFIAny*)args)[12].type_index);
  if (!(((((confidence_pool_handle_type_index == 0) || (confidence_pool_handle_type_index == 4)) || (confidence_pool_handle_type_index == 7)) || (64 <= confidence_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input confidence_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t mtp_info_read_rows_handle_type_index = (((TVMFFIAny*)args)[13].type_index);
  if (!(((((mtp_info_read_rows_handle_type_index == 0) || (mtp_info_read_rows_handle_type_index == 4)) || (mtp_info_read_rows_handle_type_index == 7)) || (64 <= mtp_info_read_rows_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input mtp_info_read_rows expected pointer or tensor handle");
    return -1;
  }
  int32_t stop_token_ids_handle_type_index = (((TVMFFIAny*)args)[14].type_index);
  if (!(((((stop_token_ids_handle_type_index == 0) || (stop_token_ids_handle_type_index == 4)) || (stop_token_ids_handle_type_index == 7)) || (64 <= stop_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input stop_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t last_valid_offset_handle_type_index = (((TVMFFIAny*)args)[15].type_index);
  if (!(((((last_valid_offset_handle_type_index == 0) || (last_valid_offset_handle_type_index == 4)) || (last_valid_offset_handle_type_index == 7)) || (64 <= last_valid_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input last_valid_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t num_generated_tokens_handle_type_index = (((TVMFFIAny*)args)[16].type_index);
  if (!(((((num_generated_tokens_handle_type_index == 0) || (num_generated_tokens_handle_type_index == 4)) || (num_generated_tokens_handle_type_index == 7)) || (64 <= num_generated_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_generated_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t num_verified_tokens_handle_type_index = (((TVMFFIAny*)args)[17].type_index);
  if (!(((((num_verified_tokens_handle_type_index == 0) || (num_verified_tokens_handle_type_index == 4)) || (num_verified_tokens_handle_type_index == 7)) || (64 <= num_verified_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_verified_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t batch_confidence_error_handle_type_index = (((TVMFFIAny*)args)[18].type_index);
  if (!(((((batch_confidence_error_handle_type_index == 0) || (batch_confidence_error_handle_type_index == 4)) || (batch_confidence_error_handle_type_index == 7)) || (64 <= batch_confidence_error_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input batch_confidence_error expected pointer or tensor handle");
    return -1;
  }
  int32_t emitted_stop_token_handle_type_index = (((TVMFFIAny*)args)[19].type_index);
  if (!(((((emitted_stop_token_handle_type_index == 0) || (emitted_stop_token_handle_type_index == 4)) || (emitted_stop_token_handle_type_index == 7)) || (64 <= emitted_stop_token_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input emitted_stop_token expected pointer or tensor handle");
    return -1;
  }
  int32_t sampled_token_ids_handle_type_index = (((TVMFFIAny*)args)[20].type_index);
  if (!(((((sampled_token_ids_handle_type_index == 0) || (sampled_token_ids_handle_type_index == 4)) || (sampled_token_ids_handle_type_index == 7)) || (64 <= sampled_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t sampled_token_logprobs_handle_type_index = (((TVMFFIAny*)args)[21].type_index);
  if (!(((((sampled_token_logprobs_handle_type_index == 0) || (sampled_token_logprobs_handle_type_index == 4)) || (sampled_token_logprobs_handle_type_index == 7)) || (64 <= sampled_token_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t sampled_sum_smaller_probs_handle_type_index = (((TVMFFIAny*)args)[22].type_index);
  if (!(((((sampled_sum_smaller_probs_handle_type_index == 0) || (sampled_sum_smaller_probs_handle_type_index == 4)) || (sampled_sum_smaller_probs_handle_type_index == 7)) || (64 <= sampled_sum_smaller_probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_sum_smaller_probs expected pointer or tensor handle");
    return -1;
  }
  int32_t sampled_top_logprobs_handle_type_index = (((TVMFFIAny*)args)[23].type_index);
  if (!(((((sampled_top_logprobs_handle_type_index == 0) || (sampled_top_logprobs_handle_type_index == 4)) || (sampled_top_logprobs_handle_type_index == 7)) || (64 <= sampled_top_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t sampled_top_token_ids_handle_type_index = (((TVMFFIAny*)args)[24].type_index);
  if (!(((((sampled_top_token_ids_handle_type_index == 0) || (sampled_top_token_ids_handle_type_index == 4)) || (sampled_top_token_ids_handle_type_index == 7)) || (64 <= sampled_top_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t verified_token_ids_handle_type_index = (((TVMFFIAny*)args)[25].type_index);
  if (!(((((verified_token_ids_handle_type_index == 0) || (verified_token_ids_handle_type_index == 4)) || (verified_token_ids_handle_type_index == 7)) || (64 <= verified_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t verified_token_logprobs_handle_type_index = (((TVMFFIAny*)args)[26].type_index);
  if (!(((((verified_token_logprobs_handle_type_index == 0) || (verified_token_logprobs_handle_type_index == 4)) || (verified_token_logprobs_handle_type_index == 7)) || (64 <= verified_token_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t verified_sum_smaller_probs_handle_type_index = (((TVMFFIAny*)args)[27].type_index);
  if (!(((((verified_sum_smaller_probs_handle_type_index == 0) || (verified_sum_smaller_probs_handle_type_index == 4)) || (verified_sum_smaller_probs_handle_type_index == 7)) || (64 <= verified_sum_smaller_probs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_sum_smaller_probs expected pointer or tensor handle");
    return -1;
  }
  int32_t verified_top_logprobs_handle_type_index = (((TVMFFIAny*)args)[28].type_index);
  if (!(((((verified_top_logprobs_handle_type_index == 0) || (verified_top_logprobs_handle_type_index == 4)) || (verified_top_logprobs_handle_type_index == 7)) || (64 <= verified_top_logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t verified_top_token_ids_handle_type_index = (((TVMFFIAny*)args)[29].type_index);
  if (!(((((verified_top_token_ids_handle_type_index == 0) || (verified_top_token_ids_handle_type_index == 4)) || (verified_top_token_ids_handle_type_index == 7)) || (64 <= verified_top_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_token_ids expected pointer or tensor handle");
    return -1;
  }
  void* effective_accept_handle = ((effective_accept_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* is_final_input_handle = ((is_final_input_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* effective_token_ids_handle = ((effective_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* token_logprobs_handle = ((token_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* sum_smaller_probs_handle = ((sum_smaller_probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* top_logprobs_handle = ((top_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* top_token_ids_handle = ((top_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* ftp_handle = ((ftp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* seqlen_q_handle = ((seqlen_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* row_to_req_handle = ((row_to_req_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* is_verify_handle = ((is_verify_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  void* accept_probs_handle = ((accept_probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[11].v_ptr) + 24)) : (((TVMFFIAny*)args)[11].v_ptr));
  void* confidence_pool_handle = ((confidence_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[12].v_ptr) + 24)) : (((TVMFFIAny*)args)[12].v_ptr));
  void* mtp_info_read_rows_handle = ((mtp_info_read_rows_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[13].v_ptr) + 24)) : (((TVMFFIAny*)args)[13].v_ptr));
  void* stop_token_ids_handle = ((stop_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[14].v_ptr) + 24)) : (((TVMFFIAny*)args)[14].v_ptr));
  void* last_valid_offset_handle = ((last_valid_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[15].v_ptr) + 24)) : (((TVMFFIAny*)args)[15].v_ptr));
  void* num_generated_tokens_handle = ((num_generated_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[16].v_ptr) + 24)) : (((TVMFFIAny*)args)[16].v_ptr));
  void* num_verified_tokens_handle = ((num_verified_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[17].v_ptr) + 24)) : (((TVMFFIAny*)args)[17].v_ptr));
  void* batch_confidence_error_handle = ((batch_confidence_error_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[18].v_ptr) + 24)) : (((TVMFFIAny*)args)[18].v_ptr));
  void* emitted_stop_token_handle = ((emitted_stop_token_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[19].v_ptr) + 24)) : (((TVMFFIAny*)args)[19].v_ptr));
  void* sampled_token_ids_handle = ((sampled_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[20].v_ptr) + 24)) : (((TVMFFIAny*)args)[20].v_ptr));
  void* sampled_token_logprobs_handle = ((sampled_token_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[21].v_ptr) + 24)) : (((TVMFFIAny*)args)[21].v_ptr));
  void* sampled_sum_smaller_probs_handle = ((sampled_sum_smaller_probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[22].v_ptr) + 24)) : (((TVMFFIAny*)args)[22].v_ptr));
  void* sampled_top_logprobs_handle = ((sampled_top_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[23].v_ptr) + 24)) : (((TVMFFIAny*)args)[23].v_ptr));
  void* sampled_top_token_ids_handle = ((sampled_top_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[24].v_ptr) + 24)) : (((TVMFFIAny*)args)[24].v_ptr));
  void* verified_token_ids_handle = ((verified_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[25].v_ptr) + 24)) : (((TVMFFIAny*)args)[25].v_ptr));
  void* verified_token_logprobs_handle = ((verified_token_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[26].v_ptr) + 24)) : (((TVMFFIAny*)args)[26].v_ptr));
  void* verified_sum_smaller_probs_handle = ((verified_sum_smaller_probs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[27].v_ptr) + 24)) : (((TVMFFIAny*)args)[27].v_ptr));
  void* verified_top_logprobs_handle = ((verified_top_logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[28].v_ptr) + 24)) : (((TVMFFIAny*)args)[28].v_ptr));
  void* verified_top_token_ids_handle = ((verified_top_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[29].v_ptr) + 24)) : (((TVMFFIAny*)args)[29].v_ptr));
  bool _finalize_verification_effective_accept_is_null = (effective_accept_handle == NULL);
  if (!(!_finalize_verification_effective_accept_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.effective_accept is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_is_final_input_is_null = (is_final_input_handle == NULL);
  if (!(!_finalize_verification_is_final_input_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.is_final_input is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_effective_token_ids_is_null = (effective_token_ids_handle == NULL);
  if (!(!_finalize_verification_effective_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.effective_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_token_logprobs_is_null = (token_logprobs_handle == NULL);
  if (!(!_finalize_verification_token_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.token_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sum_smaller_probs_is_null = (sum_smaller_probs_handle == NULL);
  if (!(!_finalize_verification_sum_smaller_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sum_smaller_probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_top_logprobs_is_null = (top_logprobs_handle == NULL);
  if (!(!_finalize_verification_top_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.top_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_top_token_ids_is_null = (top_token_ids_handle == NULL);
  if (!(!_finalize_verification_top_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.top_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_ftp_is_null = (ftp_handle == NULL);
  if (!(!_finalize_verification_ftp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.ftp is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_seqlen_q_is_null = (seqlen_q_handle == NULL);
  bool _finalize_verification_row_to_req_is_null = (row_to_req_handle == NULL);
  if (!(!_finalize_verification_row_to_req_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.row_to_req is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_is_verify_is_null = (is_verify_handle == NULL);
  if (!(!_finalize_verification_is_verify_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.is_verify is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_accept_probs_is_null = (accept_probs_handle == NULL);
  if (!(!_finalize_verification_accept_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.accept_probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_confidence_pool_is_null = (confidence_pool_handle == NULL);
  if (!(!_finalize_verification_confidence_pool_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.confidence_pool is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_mtp_info_read_rows_is_null = (mtp_info_read_rows_handle == NULL);
  if (!(!_finalize_verification_mtp_info_read_rows_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.mtp_info_read_rows is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_stop_token_ids_is_null = (stop_token_ids_handle == NULL);
  if (!(!_finalize_verification_stop_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.stop_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_last_valid_offset_is_null = (last_valid_offset_handle == NULL);
  if (!(!_finalize_verification_last_valid_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.last_valid_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_num_generated_tokens_is_null = (num_generated_tokens_handle == NULL);
  if (!(!_finalize_verification_num_generated_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.num_generated_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_num_verified_tokens_is_null = (num_verified_tokens_handle == NULL);
  if (!(!_finalize_verification_num_verified_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.num_verified_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_batch_confidence_error_is_null = (batch_confidence_error_handle == NULL);
  if (!(!_finalize_verification_batch_confidence_error_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.batch_confidence_error is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_emitted_stop_token_is_null = (emitted_stop_token_handle == NULL);
  if (!(!_finalize_verification_emitted_stop_token_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.emitted_stop_token is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sampled_token_ids_is_null = (sampled_token_ids_handle == NULL);
  if (!(!_finalize_verification_sampled_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sampled_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sampled_token_logprobs_is_null = (sampled_token_logprobs_handle == NULL);
  if (!(!_finalize_verification_sampled_token_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sampled_token_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sampled_sum_smaller_probs_is_null = (sampled_sum_smaller_probs_handle == NULL);
  if (!(!_finalize_verification_sampled_sum_smaller_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sampled_sum_smaller_probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sampled_top_logprobs_is_null = (sampled_top_logprobs_handle == NULL);
  if (!(!_finalize_verification_sampled_top_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sampled_top_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_sampled_top_token_ids_is_null = (sampled_top_token_ids_handle == NULL);
  if (!(!_finalize_verification_sampled_top_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.sampled_top_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_verified_token_ids_is_null = (verified_token_ids_handle == NULL);
  if (!(!_finalize_verification_verified_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.verified_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_verified_token_logprobs_is_null = (verified_token_logprobs_handle == NULL);
  if (!(!_finalize_verification_verified_token_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.verified_token_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_verified_sum_smaller_probs_is_null = (verified_sum_smaller_probs_handle == NULL);
  if (!(!_finalize_verification_verified_sum_smaller_probs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.verified_sum_smaller_probs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_verified_top_logprobs_is_null = (verified_top_logprobs_handle == NULL);
  if (!(!_finalize_verification_verified_top_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.verified_top_logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _finalize_verification_verified_top_token_ids_is_null = (verified_top_token_ids_handle == NULL);
  if (!(!_finalize_verification_verified_top_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_finalize_verification.verified_top_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  void* _finalize_verification_effective_accept_shape = (((DLTensor*)effective_accept_handle)[0].shape);
  void* _finalize_verification_is_final_input_shape = (((DLTensor*)is_final_input_handle)[0].shape);
  void* _finalize_verification_effective_token_ids_shape = (((DLTensor*)effective_token_ids_handle)[0].shape);
  void* _finalize_verification_token_logprobs_shape = (((DLTensor*)token_logprobs_handle)[0].shape);
  void* _finalize_verification_sum_smaller_probs_shape = (((DLTensor*)sum_smaller_probs_handle)[0].shape);
  void* _finalize_verification_top_logprobs_shape = (((DLTensor*)top_logprobs_handle)[0].shape);
  void* _finalize_verification_top_token_ids_shape = (((DLTensor*)top_token_ids_handle)[0].shape);
  void* _finalize_verification_ftp_shape = (((DLTensor*)ftp_handle)[0].shape);
  void* condval;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval = (((DLTensor*)seqlen_q_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _finalize_verification_seqlen_q_shape = condval;
  void* _finalize_verification_row_to_req_shape = (((DLTensor*)row_to_req_handle)[0].shape);
  void* _finalize_verification_is_verify_shape = (((DLTensor*)is_verify_handle)[0].shape);
  void* _finalize_verification_accept_probs_shape = (((DLTensor*)accept_probs_handle)[0].shape);
  void* _finalize_verification_confidence_pool_shape = (((DLTensor*)confidence_pool_handle)[0].shape);
  void* _finalize_verification_mtp_info_read_rows_shape = (((DLTensor*)mtp_info_read_rows_handle)[0].shape);
  void* _finalize_verification_stop_token_ids_shape = (((DLTensor*)stop_token_ids_handle)[0].shape);
  void* _finalize_verification_last_valid_offset_shape = (((DLTensor*)last_valid_offset_handle)[0].shape);
  void* _finalize_verification_num_generated_tokens_shape = (((DLTensor*)num_generated_tokens_handle)[0].shape);
  void* _finalize_verification_num_verified_tokens_shape = (((DLTensor*)num_verified_tokens_handle)[0].shape);
  void* _finalize_verification_batch_confidence_error_shape = (((DLTensor*)batch_confidence_error_handle)[0].shape);
  void* _finalize_verification_emitted_stop_token_shape = (((DLTensor*)emitted_stop_token_handle)[0].shape);
  void* _finalize_verification_sampled_token_ids_shape = (((DLTensor*)sampled_token_ids_handle)[0].shape);
  void* _finalize_verification_sampled_token_logprobs_shape = (((DLTensor*)sampled_token_logprobs_handle)[0].shape);
  void* _finalize_verification_sampled_sum_smaller_probs_shape = (((DLTensor*)sampled_sum_smaller_probs_handle)[0].shape);
  void* _finalize_verification_sampled_top_logprobs_shape = (((DLTensor*)sampled_top_logprobs_handle)[0].shape);
  void* _finalize_verification_sampled_top_token_ids_shape = (((DLTensor*)sampled_top_token_ids_handle)[0].shape);
  void* _finalize_verification_verified_token_ids_shape = (((DLTensor*)verified_token_ids_handle)[0].shape);
  void* _finalize_verification_verified_token_logprobs_shape = (((DLTensor*)verified_token_logprobs_handle)[0].shape);
  void* _finalize_verification_verified_sum_smaller_probs_shape = (((DLTensor*)verified_sum_smaller_probs_handle)[0].shape);
  void* _finalize_verification_verified_top_logprobs_shape = (((DLTensor*)verified_top_logprobs_handle)[0].shape);
  void* _finalize_verification_verified_top_token_ids_shape = (((DLTensor*)verified_top_token_ids_handle)[0].shape);
  if (!(((((DLTensor*)effective_accept_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_accept ndim mismatch, expected 1", (long long)((((DLTensor*)effective_accept_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _finalize_verification.effective_accept, _finalize_verification.is_final_input, _finalize_verification.effective_token_ids, _finalize_verification.token_logprobs, _finalize_verification.sum_smaller_probs, _finalize_verification.top_logprobs, _finalize_verification.top_token_ids, _finalize_verification.row_to_req, _finalize_verification.is_verify, _finalize_verification.accept_probs, _finalize_verification.mtp_info_read_rows, _finalize_verification.verified_token_ids, _finalize_verification.verified_token_logprobs, _finalize_verification.verified_sum_smaller_probs, _finalize_verification.verified_top_logprobs, _finalize_verification.verified_top_token_ids");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]);
  void* _finalize_verification_effective_accept_strides = (((DLTensor*)effective_accept_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)effective_accept_handle)[0].device.device_id);
  void* effective_accept = (((DLTensor*)effective_accept_handle)[0].data);
  if (!(((((DLTensor*)is_final_input_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_final_input ndim mismatch, expected 1", (long long)((((DLTensor*)is_final_input_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_is_final_input_strides = (((DLTensor*)is_final_input_handle)[0].strides);
  void* is_final_input = (((DLTensor*)is_final_input_handle)[0].data);
  if (!(((((DLTensor*)effective_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)effective_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_effective_token_ids_strides = (((DLTensor*)effective_token_ids_handle)[0].strides);
  void* effective_token_ids = (((DLTensor*)effective_token_ids_handle)[0].data);
  if (!(((((DLTensor*)token_logprobs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input token_logprobs ndim mismatch, expected 1", (long long)((((DLTensor*)token_logprobs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_token_logprobs_strides = (((DLTensor*)token_logprobs_handle)[0].strides);
  void* token_logprobs = (((DLTensor*)token_logprobs_handle)[0].data);
  if (!(((((DLTensor*)sum_smaller_probs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sum_smaller_probs ndim mismatch, expected 1", (long long)((((DLTensor*)sum_smaller_probs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sum_smaller_probs_strides = (((DLTensor*)sum_smaller_probs_handle)[0].strides);
  void* sum_smaller_probs = (((DLTensor*)sum_smaller_probs_handle)[0].data);
  if (!(((((DLTensor*)top_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)top_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable topk_n requires at least one non-null buffer among: _finalize_verification.top_logprobs, _finalize_verification.top_token_ids, _finalize_verification.sampled_top_logprobs, _finalize_verification.sampled_top_token_ids, _finalize_verification.verified_top_logprobs, _finalize_verification.verified_top_token_ids");
    return -1;
  }
  int32_t topk_n = ((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]);
  void* _finalize_verification_top_logprobs_strides = (((DLTensor*)top_logprobs_handle)[0].strides);
  int32_t condval_1;
  if ((_finalize_verification_top_logprobs_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_finalize_verification_top_logprobs_strides)[0]);
  }
  int32_t top_logprobs_stride = condval_1;
  void* top_logprobs = (((DLTensor*)top_logprobs_handle)[0].data);
  if (!(((((DLTensor*)top_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)top_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_top_token_ids_strides = (((DLTensor*)top_token_ids_handle)[0].strides);
  int32_t condval_2;
  if ((_finalize_verification_top_token_ids_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_finalize_verification_top_token_ids_strides)[0]);
  }
  int32_t top_token_ids_stride = condval_2;
  void* top_token_ids = (((DLTensor*)top_token_ids_handle)[0].data);
  if (!(((((DLTensor*)ftp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input ftp ndim mismatch, expected 1", (long long)((((DLTensor*)ftp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable req_cnt requires at least one non-null buffer among: _finalize_verification.ftp, _finalize_verification.seqlen_q, _finalize_verification.stop_token_ids, _finalize_verification.last_valid_offset, _finalize_verification.emitted_stop_token, _finalize_verification.sampled_token_ids, _finalize_verification.sampled_token_logprobs, _finalize_verification.sampled_sum_smaller_probs, _finalize_verification.sampled_top_logprobs, _finalize_verification.sampled_top_token_ids");
    return -1;
  }
  int32_t req_cnt = ((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]);
  void* _finalize_verification_ftp_strides = (((DLTensor*)ftp_handle)[0].strides);
  void* ftp = (((DLTensor*)ftp_handle)[0].data);
  if (!((_finalize_verification_seqlen_q_is_null || ((((DLTensor*)seqlen_q_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q ndim mismatch, expected 1");
    return -1;
  }
  void* condval_3;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_3 = (((DLTensor*)seqlen_q_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__1)));
  }
  void* _finalize_verification_seqlen_q_strides = condval_3;
  void* condval_4;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_4 = (((DLTensor*)seqlen_q_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__2)));
  }
  void* seqlen_q = condval_4;
  if (!(((((DLTensor*)row_to_req_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input row_to_req ndim mismatch, expected 1", (long long)((((DLTensor*)row_to_req_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_row_to_req_strides = (((DLTensor*)row_to_req_handle)[0].strides);
  void* row_to_req = (((DLTensor*)row_to_req_handle)[0].data);
  if (!(((((DLTensor*)is_verify_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_verify ndim mismatch, expected 1", (long long)((((DLTensor*)is_verify_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_is_verify_strides = (((DLTensor*)is_verify_handle)[0].strides);
  void* is_verify = (((DLTensor*)is_verify_handle)[0].data);
  if (!(((((DLTensor*)accept_probs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input accept_probs ndim mismatch, expected 1", (long long)((((DLTensor*)accept_probs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_accept_probs_strides = (((DLTensor*)accept_probs_handle)[0].strides);
  void* accept_probs = (((DLTensor*)accept_probs_handle)[0].data);
  if (!(((((DLTensor*)confidence_pool_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input confidence_pool ndim mismatch, expected 1", (long long)((((DLTensor*)confidence_pool_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t confidence_pool_rows = ((int32_t)((int64_t*)_finalize_verification_confidence_pool_shape)[0]);
  void* _finalize_verification_confidence_pool_strides = (((DLTensor*)confidence_pool_handle)[0].strides);
  void* confidence_pool = (((DLTensor*)confidence_pool_handle)[0].data);
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input mtp_info_read_rows ndim mismatch, expected 1", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_mtp_info_read_rows_strides = (((DLTensor*)mtp_info_read_rows_handle)[0].strides);
  void* mtp_info_read_rows = (((DLTensor*)mtp_info_read_rows_handle)[0].data);
  if (!(((((DLTensor*)stop_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)stop_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_stop_token_ids_strides = (((DLTensor*)stop_token_ids_handle)[0].strides);
  void* stop_token_ids = (((DLTensor*)stop_token_ids_handle)[0].data);
  if (!(((((DLTensor*)last_valid_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input last_valid_offset ndim mismatch, expected 1", (long long)((((DLTensor*)last_valid_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_last_valid_offset_strides = (((DLTensor*)last_valid_offset_handle)[0].strides);
  void* last_valid_offset = (((DLTensor*)last_valid_offset_handle)[0].data);
  if (!(((((DLTensor*)num_generated_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)num_generated_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_num_generated_tokens_strides = (((DLTensor*)num_generated_tokens_handle)[0].strides);
  void* num_generated_tokens = (((DLTensor*)num_generated_tokens_handle)[0].data);
  if (!(((((DLTensor*)num_verified_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)num_verified_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_num_verified_tokens_strides = (((DLTensor*)num_verified_tokens_handle)[0].strides);
  void* num_verified_tokens = (((DLTensor*)num_verified_tokens_handle)[0].data);
  if (!(((((DLTensor*)batch_confidence_error_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input batch_confidence_error ndim mismatch, expected 1", (long long)((((DLTensor*)batch_confidence_error_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_batch_confidence_error_strides = (((DLTensor*)batch_confidence_error_handle)[0].strides);
  void* batch_confidence_error = (((DLTensor*)batch_confidence_error_handle)[0].data);
  if (!(((((DLTensor*)emitted_stop_token_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input emitted_stop_token ndim mismatch, expected 1", (long long)((((DLTensor*)emitted_stop_token_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_emitted_stop_token_strides = (((DLTensor*)emitted_stop_token_handle)[0].strides);
  void* emitted_stop_token = (((DLTensor*)emitted_stop_token_handle)[0].data);
  if (!(((((DLTensor*)sampled_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)sampled_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sampled_token_ids_strides = (((DLTensor*)sampled_token_ids_handle)[0].strides);
  void* sampled_token_ids = (((DLTensor*)sampled_token_ids_handle)[0].data);
  if (!(((((DLTensor*)sampled_token_logprobs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_logprobs ndim mismatch, expected 1", (long long)((((DLTensor*)sampled_token_logprobs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sampled_token_logprobs_strides = (((DLTensor*)sampled_token_logprobs_handle)[0].strides);
  void* sampled_token_logprobs = (((DLTensor*)sampled_token_logprobs_handle)[0].data);
  if (!(((((DLTensor*)sampled_sum_smaller_probs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_sum_smaller_probs ndim mismatch, expected 1", (long long)((((DLTensor*)sampled_sum_smaller_probs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sampled_sum_smaller_probs_strides = (((DLTensor*)sampled_sum_smaller_probs_handle)[0].strides);
  void* sampled_sum_smaller_probs = (((DLTensor*)sampled_sum_smaller_probs_handle)[0].data);
  if (!(((((DLTensor*)sampled_top_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)sampled_top_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sampled_top_logprobs_strides = (((DLTensor*)sampled_top_logprobs_handle)[0].strides);
  void* sampled_top_logprobs = (((DLTensor*)sampled_top_logprobs_handle)[0].data);
  if (!(((((DLTensor*)sampled_top_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)sampled_top_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_sampled_top_token_ids_strides = (((DLTensor*)sampled_top_token_ids_handle)[0].strides);
  void* sampled_top_token_ids = (((DLTensor*)sampled_top_token_ids_handle)[0].data);
  if (!(((((DLTensor*)verified_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)verified_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_verified_token_ids_strides = (((DLTensor*)verified_token_ids_handle)[0].strides);
  void* verified_token_ids = (((DLTensor*)verified_token_ids_handle)[0].data);
  if (!(((((DLTensor*)verified_token_logprobs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_logprobs ndim mismatch, expected 1", (long long)((((DLTensor*)verified_token_logprobs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_verified_token_logprobs_strides = (((DLTensor*)verified_token_logprobs_handle)[0].strides);
  void* verified_token_logprobs = (((DLTensor*)verified_token_logprobs_handle)[0].data);
  if (!(((((DLTensor*)verified_sum_smaller_probs_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_sum_smaller_probs ndim mismatch, expected 1", (long long)((((DLTensor*)verified_sum_smaller_probs_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_verified_sum_smaller_probs_strides = (((DLTensor*)verified_sum_smaller_probs_handle)[0].strides);
  void* verified_sum_smaller_probs = (((DLTensor*)verified_sum_smaller_probs_handle)[0].data);
  if (!(((((DLTensor*)verified_top_logprobs_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs ndim mismatch, expected 2", (long long)((((DLTensor*)verified_top_logprobs_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_verified_top_logprobs_strides = (((DLTensor*)verified_top_logprobs_handle)[0].strides);
  void* verified_top_logprobs = (((DLTensor*)verified_top_logprobs_handle)[0].data);
  if (!(((((DLTensor*)verified_top_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)verified_top_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _finalize_verification_verified_top_token_ids_strides = (((DLTensor*)verified_top_token_ids_handle)[0].strides);
  void* verified_top_token_ids = (((DLTensor*)verified_top_token_ids_handle)[0].data);
  if (!((((((((((((DLTensor*)effective_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)effective_accept_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)effective_accept_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)effective_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)effective_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)effective_accept_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)effective_accept_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_accept dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_5;
  if ((_finalize_verification_effective_accept_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_finalize_verification_effective_accept_strides)[0]);
  }
  if (!(((condval_5 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_accept strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)effective_accept_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_accept byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)effective_accept_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)effective_accept_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_accept device_type mismatch, expected cuda", (long long)((((DLTensor*)effective_accept_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(effective_accept == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_accept data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_final_input_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_final_input_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_input_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_input_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_input_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_final_input_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_final_input_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_final_input dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_is_final_input_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_final_input shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_is_final_input_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_finalize_verification_is_final_input_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_finalize_verification_is_final_input_strides)[0]);
  }
  if (!(((condval_6 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_final_input strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_final_input_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_final_input byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_final_input_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_final_input_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_final_input device_id violates packed ABI constraint", (long long)((((DLTensor*)is_final_input_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_final_input_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_final_input device_type mismatch, expected cuda", (long long)((((DLTensor*)is_final_input_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_final_input == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_final_input data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)effective_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)effective_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)effective_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_effective_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_effective_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_finalize_verification_effective_token_ids_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_finalize_verification_effective_token_ids_strides)[0]);
  }
  if (!(((condval_7 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)effective_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)effective_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)effective_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)effective_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)effective_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input effective_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)effective_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(effective_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input effective_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)token_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)token_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)token_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input token_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_token_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input token_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_token_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_finalize_verification_token_logprobs_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_finalize_verification_token_logprobs_strides)[0]);
  }
  if (!(((condval_8 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input token_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)token_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input token_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)token_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input token_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)token_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input token_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)token_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(token_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input token_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sum_smaller_probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sum_smaller_probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sum_smaller_probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sum_smaller_probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sum_smaller_probs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sum_smaller_probs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sum_smaller_probs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_finalize_verification_sum_smaller_probs_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_finalize_verification_sum_smaller_probs_strides)[0]);
  }
  if (!(((condval_9 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sum_smaller_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sum_smaller_probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sum_smaller_probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sum_smaller_probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sum_smaller_probs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sum_smaller_probs device_id violates packed ABI constraint", (long long)((((DLTensor*)sum_smaller_probs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sum_smaller_probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sum_smaller_probs device_type mismatch, expected cuda", (long long)((((DLTensor*)sum_smaller_probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(sum_smaller_probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sum_smaller_probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)top_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_finalize_verification_top_logprobs_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_finalize_verification_top_logprobs_strides)[1]);
  }
  if (!(((condval_10 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_logprobs strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)top_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)top_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((total_q == 0) || (topk_n == 0)) || !(top_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)top_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_top_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_top_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == ((int32_t)((int64_t*)_finalize_verification_top_token_ids_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1])), (long long)(((int32_t)((int64_t*)_finalize_verification_top_token_ids_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_finalize_verification_top_token_ids_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_finalize_verification_top_token_ids_strides)[1]);
  }
  if (!(((condval_11 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_token_ids strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)top_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input top_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)top_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((total_q == 0) || (topk_n == 0)) || !(top_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input top_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ftp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ftp_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ftp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input ftp dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_12;
  if ((_finalize_verification_ftp_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_finalize_verification_ftp_strides)[0]);
  }
  if (!(((condval_12 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input ftp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ftp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input ftp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ftp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input ftp device_id violates packed ABI constraint", (long long)((((DLTensor*)ftp_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input ftp device_type mismatch, expected cuda", (long long)((((DLTensor*)ftp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(ftp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input ftp data pointer is NULL");
    return -1;
  }
  uint8_t condval_13;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_13 = (((DLTensor*)seqlen_q_handle)[0].dtype.code);
  } else {
    condval_13 = (uint8_t)0;
  }
  uint8_t condval_14;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_14 = (((DLTensor*)seqlen_q_handle)[0].dtype.bits);
  } else {
    condval_14 = (uint8_t)32;
  }
  uint16_t condval_15;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_15 = (((DLTensor*)seqlen_q_handle)[0].dtype.lanes);
  } else {
    condval_15 = (uint16_t)1;
  }
  if (!((_finalize_verification_seqlen_q_is_null || (((condval_13 == (uint8_t)0) && (condval_14 == (uint8_t)32)) && (condval_15 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_16;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_16 = ((int32_t)((int64_t*)_finalize_verification_seqlen_q_shape)[0]);
  } else {
    condval_16 = 0;
  }
  if (!((_finalize_verification_seqlen_q_is_null || (((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == condval_16)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_17;
  if ((_finalize_verification_seqlen_q_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_finalize_verification_seqlen_q_strides)[0]);
  }
  if (!(((_finalize_verification_seqlen_q_is_null || (condval_17 == 1)) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_18;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_18 = (((DLTensor*)seqlen_q_handle)[0].byte_offset);
  } else {
    condval_18 = (uint64_t)0;
  }
  if (!((_finalize_verification_seqlen_q_is_null || ((uint64_t)0 == condval_18)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_19;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_19 = (((DLTensor*)seqlen_q_handle)[0].device.device_id);
  } else {
    condval_19 = 0;
  }
  if (!((_finalize_verification_seqlen_q_is_null || (condval_19 == (((DLTensor*)effective_accept_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_20;
  if (!_finalize_verification_seqlen_q_is_null) {
    condval_20 = (((DLTensor*)seqlen_q_handle)[0].device.device_type);
  } else {
    condval_20 = 0;
  }
  if (!((_finalize_verification_seqlen_q_is_null || (condval_20 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_finalize_verification_seqlen_q_is_null || (req_cnt == 0)) || !(seqlen_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input seqlen_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)row_to_req_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)row_to_req_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)row_to_req_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input row_to_req dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_row_to_req_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input row_to_req shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_row_to_req_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_finalize_verification_row_to_req_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_finalize_verification_row_to_req_strides)[0]);
  }
  if (!(((condval_21 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input row_to_req strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)row_to_req_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input row_to_req byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)row_to_req_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input row_to_req device_id violates packed ABI constraint", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input row_to_req device_type mismatch, expected cuda", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(row_to_req == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input row_to_req data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_verify dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_is_verify_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_verify shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_is_verify_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((_finalize_verification_is_verify_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_finalize_verification_is_verify_strides)[0]);
  }
  if (!(((condval_22 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_verify_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_verify byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_verify_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_verify device_id violates packed ABI constraint", (long long)((((DLTensor*)is_verify_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input is_verify device_type mismatch, expected cuda", (long long)((((DLTensor*)is_verify_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input is_verify data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)accept_probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)accept_probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)accept_probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input accept_probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_accept_probs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input accept_probs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_accept_probs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_23;
  if ((_finalize_verification_accept_probs_strides == NULL)) {
    condval_23 = 1;
  } else {
    condval_23 = ((int32_t)((int64_t*)_finalize_verification_accept_probs_strides)[0]);
  }
  if (!(((condval_23 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input accept_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)accept_probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input accept_probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)accept_probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_probs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input accept_probs device_id violates packed ABI constraint", (long long)((((DLTensor*)accept_probs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input accept_probs device_type mismatch, expected cuda", (long long)((((DLTensor*)accept_probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(accept_probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input accept_probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)confidence_pool_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)confidence_pool_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)confidence_pool_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input confidence_pool dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_24;
  if ((_finalize_verification_confidence_pool_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_finalize_verification_confidence_pool_strides)[0]);
  }
  if (!(((condval_24 == 1) || (confidence_pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input confidence_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)confidence_pool_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input confidence_pool byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)confidence_pool_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)confidence_pool_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input confidence_pool device_id violates packed ABI constraint", (long long)((((DLTensor*)confidence_pool_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)confidence_pool_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input confidence_pool device_type mismatch, expected cuda", (long long)((((DLTensor*)confidence_pool_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((confidence_pool_rows == 0) || !(confidence_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input confidence_pool data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)mtp_info_read_rows_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input mtp_info_read_rows dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_mtp_info_read_rows_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input mtp_info_read_rows shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_mtp_info_read_rows_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_25;
  if ((_finalize_verification_mtp_info_read_rows_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_finalize_verification_mtp_info_read_rows_strides)[0]);
  }
  if (!(((condval_25 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input mtp_info_read_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)mtp_info_read_rows_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input mtp_info_read_rows byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input mtp_info_read_rows device_id violates packed ABI constraint", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input mtp_info_read_rows device_type mismatch, expected cuda", (long long)((((DLTensor*)mtp_info_read_rows_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(mtp_info_read_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input mtp_info_read_rows data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)stop_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)stop_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)stop_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input stop_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_stop_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_stop_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_stop_token_ids_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_stop_token_ids_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_26;
  if ((_finalize_verification_stop_token_ids_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_finalize_verification_stop_token_ids_strides)[1]);
  }
  if (!((condval_26 == 1))) {
    int32_t condval_27;
    if ((_finalize_verification_stop_token_ids_strides == NULL)) {
      condval_27 = 1;
    } else {
      condval_27 = ((int32_t)((int64_t*)_finalize_verification_stop_token_ids_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids strides[1] violates packed ABI constraint", (long long)(condval_27), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_28;
  if ((_finalize_verification_stop_token_ids_strides == NULL)) {
    condval_28 = 1;
  } else {
    condval_28 = ((int32_t)((int64_t*)_finalize_verification_stop_token_ids_strides)[0]);
  }
  if (!(((condval_28 == 2) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input stop_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)stop_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)stop_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)stop_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)stop_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)stop_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input stop_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)stop_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(stop_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input stop_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)last_valid_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)last_valid_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)last_valid_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_last_valid_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input last_valid_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_last_valid_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_29;
  if ((_finalize_verification_last_valid_offset_strides == NULL)) {
    condval_29 = 1;
  } else {
    condval_29 = ((int32_t)((int64_t*)_finalize_verification_last_valid_offset_strides)[0]);
  }
  if (!(((condval_29 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)last_valid_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input last_valid_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)last_valid_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_valid_offset_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input last_valid_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)last_valid_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_valid_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input last_valid_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)last_valid_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input last_valid_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)num_generated_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)num_generated_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)num_generated_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_generated_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_num_generated_tokens_shape)[0]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_num_generated_tokens_shape)[0])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_30;
  if ((_finalize_verification_num_generated_tokens_strides == NULL)) {
    condval_30 = 1;
  } else {
    condval_30 = ((int32_t)((int64_t*)_finalize_verification_num_generated_tokens_strides)[0]);
  }
  if (!((condval_30 == 1))) {
    int32_t condval_31;
    if ((_finalize_verification_num_generated_tokens_strides == NULL)) {
      condval_31 = 1;
    } else {
      condval_31 = ((int32_t)((int64_t*)_finalize_verification_num_generated_tokens_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens strides[0] violates packed ABI constraint", (long long)(condval_31), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)num_generated_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)num_generated_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_generated_tokens_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)num_generated_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_generated_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_generated_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)num_generated_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(num_generated_tokens == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_generated_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)num_verified_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)num_verified_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)num_verified_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_verified_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_num_verified_tokens_shape)[0]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_num_verified_tokens_shape)[0])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_32;
  if ((_finalize_verification_num_verified_tokens_strides == NULL)) {
    condval_32 = 1;
  } else {
    condval_32 = ((int32_t)((int64_t*)_finalize_verification_num_verified_tokens_strides)[0]);
  }
  if (!((condval_32 == 1))) {
    int32_t condval_33;
    if ((_finalize_verification_num_verified_tokens_strides == NULL)) {
      condval_33 = 1;
    } else {
      condval_33 = ((int32_t)((int64_t*)_finalize_verification_num_verified_tokens_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens strides[0] violates packed ABI constraint", (long long)(condval_33), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)num_verified_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)num_verified_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_verified_tokens_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)num_verified_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)num_verified_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input num_verified_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)num_verified_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(num_verified_tokens == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input num_verified_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)batch_confidence_error_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)batch_confidence_error_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)batch_confidence_error_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input batch_confidence_error dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_batch_confidence_error_shape)[0]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input batch_confidence_error shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_batch_confidence_error_shape)[0])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)batch_confidence_error_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input batch_confidence_error byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)batch_confidence_error_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)batch_confidence_error_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input batch_confidence_error device_id violates packed ABI constraint", (long long)((((DLTensor*)batch_confidence_error_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)batch_confidence_error_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input batch_confidence_error device_type mismatch, expected cuda", (long long)((((DLTensor*)batch_confidence_error_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(batch_confidence_error == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input batch_confidence_error data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)emitted_stop_token_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)emitted_stop_token_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)emitted_stop_token_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)emitted_stop_token_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)emitted_stop_token_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)emitted_stop_token_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)emitted_stop_token_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input emitted_stop_token dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_emitted_stop_token_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input emitted_stop_token shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_emitted_stop_token_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_34;
  if ((_finalize_verification_emitted_stop_token_strides == NULL)) {
    condval_34 = 1;
  } else {
    condval_34 = ((int32_t)((int64_t*)_finalize_verification_emitted_stop_token_strides)[0]);
  }
  if (!(((condval_34 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input emitted_stop_token strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)emitted_stop_token_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input emitted_stop_token byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)emitted_stop_token_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)emitted_stop_token_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input emitted_stop_token device_id violates packed ABI constraint", (long long)((((DLTensor*)emitted_stop_token_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)emitted_stop_token_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input emitted_stop_token device_type mismatch, expected cuda", (long long)((((DLTensor*)emitted_stop_token_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(emitted_stop_token == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input emitted_stop_token data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sampled_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sampled_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sampled_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sampled_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_35;
  if ((_finalize_verification_sampled_token_ids_strides == NULL)) {
    condval_35 = 1;
  } else {
    condval_35 = ((int32_t)((int64_t*)_finalize_verification_sampled_token_ids_strides)[0]);
  }
  if (!(((condval_35 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sampled_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sampled_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)sampled_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)sampled_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(sampled_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sampled_token_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sampled_token_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sampled_token_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sampled_token_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_token_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_36;
  if ((_finalize_verification_sampled_token_logprobs_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)_finalize_verification_sampled_token_logprobs_strides)[0]);
  }
  if (!(((condval_36 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sampled_token_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sampled_token_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_token_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)sampled_token_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_token_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_token_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)sampled_token_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(sampled_token_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_token_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sampled_sum_smaller_probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sampled_sum_smaller_probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sampled_sum_smaller_probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_sum_smaller_probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sampled_sum_smaller_probs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_sum_smaller_probs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_sum_smaller_probs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_37;
  if ((_finalize_verification_sampled_sum_smaller_probs_strides == NULL)) {
    condval_37 = 1;
  } else {
    condval_37 = ((int32_t)((int64_t*)_finalize_verification_sampled_sum_smaller_probs_strides)[0]);
  }
  if (!(((condval_37 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_sum_smaller_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sampled_sum_smaller_probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_sum_smaller_probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sampled_sum_smaller_probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_sum_smaller_probs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_sum_smaller_probs device_id violates packed ABI constraint", (long long)((((DLTensor*)sampled_sum_smaller_probs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_sum_smaller_probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_sum_smaller_probs device_type mismatch, expected cuda", (long long)((((DLTensor*)sampled_sum_smaller_probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(sampled_sum_smaller_probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_sum_smaller_probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sampled_top_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sampled_top_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sampled_top_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == ((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_38;
  if ((_finalize_verification_sampled_top_logprobs_strides == NULL)) {
    condval_38 = 1;
  } else {
    condval_38 = ((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_strides)[1]);
  }
  if (!(((condval_38 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_logprobs strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_39;
  if ((_finalize_verification_sampled_top_logprobs_strides == NULL)) {
    condval_39 = 1;
  } else {
    condval_39 = ((int32_t)((int64_t*)_finalize_verification_sampled_top_logprobs_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == condval_39) || (((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == 0)) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sampled_top_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sampled_top_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_top_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)sampled_top_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_top_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)sampled_top_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((req_cnt == 0) || (topk_n == 0)) || !(sampled_top_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sampled_top_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sampled_top_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sampled_top_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == ((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1])), (long long)(((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_40;
  if ((_finalize_verification_sampled_top_token_ids_strides == NULL)) {
    condval_40 = 1;
  } else {
    condval_40 = ((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_strides)[1]);
  }
  if (!(((condval_40 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_token_ids strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_41;
  if ((_finalize_verification_sampled_top_token_ids_strides == NULL)) {
    condval_41 = 1;
  } else {
    condval_41 = ((int32_t)((int64_t*)_finalize_verification_sampled_top_token_ids_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == condval_41) || (((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == 0)) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sampled_top_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sampled_top_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_top_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)sampled_top_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sampled_top_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input sampled_top_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)sampled_top_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((req_cnt == 0) || (topk_n == 0)) || !(sampled_top_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input sampled_top_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)verified_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)verified_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)verified_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_verified_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_42;
  if ((_finalize_verification_verified_token_ids_strides == NULL)) {
    condval_42 = 1;
  } else {
    condval_42 = ((int32_t)((int64_t*)_finalize_verification_verified_token_ids_strides)[0]);
  }
  if (!(((condval_42 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)verified_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)verified_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)verified_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)verified_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(verified_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)verified_token_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)verified_token_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)verified_token_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_verified_token_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_token_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_43;
  if ((_finalize_verification_verified_token_logprobs_strides == NULL)) {
    condval_43 = 1;
  } else {
    condval_43 = ((int32_t)((int64_t*)_finalize_verification_verified_token_logprobs_strides)[0]);
  }
  if (!(((condval_43 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)verified_token_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)verified_token_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_token_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)verified_token_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_token_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_token_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)verified_token_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(verified_token_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_token_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)verified_sum_smaller_probs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)verified_sum_smaller_probs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)verified_sum_smaller_probs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_sum_smaller_probs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_verified_sum_smaller_probs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_sum_smaller_probs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_sum_smaller_probs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_44;
  if ((_finalize_verification_verified_sum_smaller_probs_strides == NULL)) {
    condval_44 = 1;
  } else {
    condval_44 = ((int32_t)((int64_t*)_finalize_verification_verified_sum_smaller_probs_strides)[0]);
  }
  if (!(((condval_44 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_sum_smaller_probs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)verified_sum_smaller_probs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_sum_smaller_probs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)verified_sum_smaller_probs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_sum_smaller_probs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_sum_smaller_probs device_id violates packed ABI constraint", (long long)((((DLTensor*)verified_sum_smaller_probs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_sum_smaller_probs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_sum_smaller_probs device_type mismatch, expected cuda", (long long)((((DLTensor*)verified_sum_smaller_probs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(verified_sum_smaller_probs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_sum_smaller_probs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)verified_top_logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)verified_top_logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)verified_top_logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == ((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_45;
  if ((_finalize_verification_verified_top_logprobs_strides == NULL)) {
    condval_45 = 1;
  } else {
    condval_45 = ((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_strides)[1]);
  }
  if (!(((condval_45 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_logprobs strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_46;
  if ((_finalize_verification_verified_top_logprobs_strides == NULL)) {
    condval_46 = 1;
  } else {
    condval_46 = ((int32_t)((int64_t*)_finalize_verification_verified_top_logprobs_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == condval_46) || (((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == 0)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)verified_top_logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)verified_top_logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_top_logprobs_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)verified_top_logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_top_logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)verified_top_logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((total_q == 0) || (topk_n == 0)) || !(verified_top_logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_logprobs data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)verified_top_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)verified_top_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)verified_top_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0]) == ((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_effective_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == ((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1])), (long long)(((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_47;
  if ((_finalize_verification_verified_top_token_ids_strides == NULL)) {
    condval_47 = 1;
  } else {
    condval_47 = ((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_strides)[1]);
  }
  if (!(((condval_47 == 1) || (topk_n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_token_ids strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_48;
  if ((_finalize_verification_verified_top_token_ids_strides == NULL)) {
    condval_48 = 1;
  } else {
    condval_48 = ((int32_t)((int64_t*)_finalize_verification_verified_top_token_ids_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == condval_48) || (((int32_t)((int64_t*)_finalize_verification_top_logprobs_shape)[1]) == 0)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)verified_top_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)verified_top_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_top_token_ids_handle)[0].device.device_id) == (((DLTensor*)effective_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)verified_top_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)effective_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)verified_top_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _finalize_verification input verified_top_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)verified_top_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((total_q == 0) || (topk_n == 0)) || !(verified_top_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _finalize_verification input verified_top_token_ids data pointer is NULL");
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
  if (batch_confidence_error == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = batch_confidence_error;
  if (num_generated_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = num_generated_tokens;
  if (num_verified_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = num_verified_tokens;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = (int64_t)0;
  if (_finalize_verification_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_finalize_verification_kernel", &_finalize_verification_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_finalize_verification_kernel_packed, (TVMFFIAny*) stack_ffi_any, 7, &result_2) != 0) {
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
  if (batch_confidence_error == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = batch_confidence_error;
  if (confidence_pool == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = confidence_pool;
  if (effective_accept == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = effective_accept;
  if (effective_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = effective_token_ids;
  if (emitted_stop_token == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = emitted_stop_token;
  if (ftp == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = ftp;
  if (is_final_input == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = is_final_input;
  if (is_verify == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = is_verify;
  if (last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = last_valid_offset;
  if (mtp_info_read_rows == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_ptr) = mtp_info_read_rows;
  if (num_generated_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_ptr) = num_generated_tokens;
  if (num_verified_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_ptr) = num_verified_tokens;
  if (row_to_req == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_ptr) = row_to_req;
  if (sampled_sum_smaller_probs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_ptr) = sampled_sum_smaller_probs;
  if (sampled_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_ptr) = sampled_token_ids;
  if (sampled_token_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_ptr) = sampled_token_logprobs;
  if (sampled_top_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_ptr) = sampled_top_logprobs;
  if (sampled_top_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_ptr) = sampled_top_token_ids;
  if (stop_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_ptr) = stop_token_ids;
  if (sum_smaller_probs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_ptr) = sum_smaller_probs;
  if (token_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_ptr) = token_logprobs;
  if (top_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[22].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_ptr) = top_logprobs;
  if (top_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[23].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_ptr) = top_token_ids;
  if (verified_sum_smaller_probs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[24].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_ptr) = verified_sum_smaller_probs;
  if (verified_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[25].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_ptr) = verified_token_ids;
  if (verified_token_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[26].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_ptr) = verified_token_logprobs;
  if (verified_top_logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[27].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[27].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[27].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[27].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[27].v_ptr) = verified_top_logprobs;
  if (verified_top_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[28].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[28].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[28].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[28].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[28].v_ptr) = verified_top_token_ids;
  (((TVMFFIAny*)stack_ffi_any)[29].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[29].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[29].v_int64) = ((int64_t)confidence_pool_rows);
  (((TVMFFIAny*)stack_ffi_any)[30].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[30].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[30].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[31].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[31].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[31].v_int64) = ((int64_t)top_logprobs_stride);
  (((TVMFFIAny*)stack_ffi_any)[32].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[32].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[32].v_int64) = ((int64_t)top_token_ids_stride);
  (((TVMFFIAny*)stack_ffi_any)[33].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[33].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[33].v_int64) = ((int64_t)topk_n);
  (((TVMFFIAny*)stack_ffi_any)[34].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[34].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[34].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[35].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[35].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[35].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[36].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[36].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[36].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[37].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[37].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[37].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[38].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[38].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[38].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[39].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[39].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[39].v_int64) = (int64_t)0;
  if (_finalize_verification_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_finalize_verification_kernel_1", &_finalize_verification_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_finalize_verification_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 39, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__finalize_verification(self, args, num_args, result);
}
