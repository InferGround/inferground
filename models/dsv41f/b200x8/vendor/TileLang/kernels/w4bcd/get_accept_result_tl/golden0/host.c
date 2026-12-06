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
static void* _get_accept_result_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_accept_result(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_accept_result(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[15];
  void* stack_ffi_any = stack;
  if (!((num_args == 11))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_get_accept_result: num_args should be 11", (long long)(num_args), (long long)(11));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result: args pointer is NULL");
    return -1;
  }
  int32_t raw_accept_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((raw_accept_handle_type_index == 0) || (raw_accept_handle_type_index == 4)) || (raw_accept_handle_type_index == 7)) || (64 <= raw_accept_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input raw_accept expected pointer or tensor handle");
    return -1;
  }
  int32_t golden_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((golden_handle_type_index == 0) || (golden_handle_type_index == 4)) || (golden_handle_type_index == 7)) || (64 <= golden_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden expected pointer or tensor handle");
    return -1;
  }
  int32_t draft_token_ids_pool_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((draft_token_ids_pool_handle_type_index == 0) || (draft_token_ids_pool_handle_type_index == 4)) || (draft_token_ids_pool_handle_type_index == 7)) || (64 <= draft_token_ids_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t read_rows_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((read_rows_handle_type_index == 0) || (read_rows_handle_type_index == 4)) || (read_rows_handle_type_index == 7)) || (64 <= read_rows_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows expected pointer or tensor handle");
    return -1;
  }
  int32_t candidate_token_ids_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((candidate_token_ids_handle_type_index == 0) || (candidate_token_ids_handle_type_index == 4)) || (candidate_token_ids_handle_type_index == 7)) || (64 <= candidate_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input candidate_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t is_verify_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((is_verify_handle_type_index == 0) || (is_verify_handle_type_index == 4)) || (is_verify_handle_type_index == 7)) || (64 <= is_verify_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_verify expected pointer or tensor handle");
    return -1;
  }
  int32_t ftp_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((ftp_handle_type_index == 0) || (ftp_handle_type_index == 4)) || (ftp_handle_type_index == 7)) || (64 <= ftp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input ftp expected pointer or tensor handle");
    return -1;
  }
  int32_t row_to_req_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((row_to_req_handle_type_index == 0) || (row_to_req_handle_type_index == 4)) || (row_to_req_handle_type_index == 7)) || (64 <= row_to_req_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input row_to_req expected pointer or tensor handle");
    return -1;
  }
  int32_t token_ids_out_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((token_ids_out_handle_type_index == 0) || (token_ids_out_handle_type_index == 4)) || (token_ids_out_handle_type_index == 7)) || (64 <= token_ids_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input token_ids_out expected pointer or tensor handle");
    return -1;
  }
  int32_t accept_out_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((accept_out_handle_type_index == 0) || (accept_out_handle_type_index == 4)) || (accept_out_handle_type_index == 7)) || (64 <= accept_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input accept_out expected pointer or tensor handle");
    return -1;
  }
  int32_t is_final_out_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((is_final_out_handle_type_index == 0) || (is_final_out_handle_type_index == 4)) || (is_final_out_handle_type_index == 7)) || (64 <= is_final_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_final_out expected pointer or tensor handle");
    return -1;
  }
  void* raw_accept_handle = ((raw_accept_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* golden_handle = ((golden_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* draft_token_ids_pool_handle = ((draft_token_ids_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* read_rows_handle = ((read_rows_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* candidate_token_ids_handle = ((candidate_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* is_verify_handle = ((is_verify_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* ftp_handle = ((ftp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* row_to_req_handle = ((row_to_req_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* token_ids_out_handle = ((token_ids_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* accept_out_handle = ((accept_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* is_final_out_handle = ((is_final_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  bool _get_accept_result_raw_accept_is_null = (raw_accept_handle == NULL);
  if (!(!_get_accept_result_raw_accept_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.raw_accept is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_golden_is_null = (golden_handle == NULL);
  bool _get_accept_result_draft_token_ids_pool_is_null = (draft_token_ids_pool_handle == NULL);
  bool _get_accept_result_read_rows_is_null = (read_rows_handle == NULL);
  bool _get_accept_result_candidate_token_ids_is_null = (candidate_token_ids_handle == NULL);
  if (!(!_get_accept_result_candidate_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.candidate_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_is_verify_is_null = (is_verify_handle == NULL);
  if (!(!_get_accept_result_is_verify_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.is_verify is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_ftp_is_null = (ftp_handle == NULL);
  if (!(!_get_accept_result_ftp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.ftp is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_row_to_req_is_null = (row_to_req_handle == NULL);
  if (!(!_get_accept_result_row_to_req_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.row_to_req is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_token_ids_out_is_null = (token_ids_out_handle == NULL);
  if (!(!_get_accept_result_token_ids_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.token_ids_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_accept_out_is_null = (accept_out_handle == NULL);
  if (!(!_get_accept_result_accept_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.accept_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_accept_result_is_final_out_is_null = (is_final_out_handle == NULL);
  if (!(!_get_accept_result_is_final_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_accept_result.is_final_out is expected to have non-NULL pointer");
    return -1;
  }
  void* _get_accept_result_raw_accept_shape = (((DLTensor*)raw_accept_handle)[0].shape);
  void* condval;
  if (!_get_accept_result_golden_is_null) {
    condval = (((DLTensor*)golden_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _get_accept_result_golden_shape = condval;
  void* condval_1;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_1 = (((DLTensor*)draft_token_ids_pool_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _get_accept_result_draft_token_ids_pool_shape = condval_1;
  void* condval_2;
  if (!_get_accept_result_read_rows_is_null) {
    condval_2 = (((DLTensor*)read_rows_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _get_accept_result_read_rows_shape = condval_2;
  void* _get_accept_result_candidate_token_ids_shape = (((DLTensor*)candidate_token_ids_handle)[0].shape);
  void* _get_accept_result_is_verify_shape = (((DLTensor*)is_verify_handle)[0].shape);
  void* _get_accept_result_ftp_shape = (((DLTensor*)ftp_handle)[0].shape);
  void* _get_accept_result_row_to_req_shape = (((DLTensor*)row_to_req_handle)[0].shape);
  void* _get_accept_result_token_ids_out_shape = (((DLTensor*)token_ids_out_handle)[0].shape);
  void* _get_accept_result_accept_out_shape = (((DLTensor*)accept_out_handle)[0].shape);
  void* _get_accept_result_is_final_out_shape = (((DLTensor*)is_final_out_handle)[0].shape);
  if (!(((((DLTensor*)raw_accept_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input raw_accept ndim mismatch, expected 1", (long long)((((DLTensor*)raw_accept_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _get_accept_result.raw_accept, _get_accept_result.golden, _get_accept_result.read_rows, _get_accept_result.candidate_token_ids, _get_accept_result.is_verify, _get_accept_result.row_to_req, _get_accept_result.token_ids_out, _get_accept_result.accept_out, _get_accept_result.is_final_out");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]);
  void* _get_accept_result_raw_accept_strides = (((DLTensor*)raw_accept_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)raw_accept_handle)[0].device.device_id);
  void* raw_accept = (((DLTensor*)raw_accept_handle)[0].data);
  if (!((_get_accept_result_golden_is_null || ((((DLTensor*)golden_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden ndim mismatch, expected 1");
    return -1;
  }
  void* condval_3;
  if (!_get_accept_result_golden_is_null) {
    condval_3 = (((DLTensor*)golden_handle)[0].strides);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* _get_accept_result_golden_strides = condval_3;
  void* condval_4;
  if (!_get_accept_result_golden_is_null) {
    condval_4 = (((DLTensor*)golden_handle)[0].data);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* golden = condval_4;
  if (!((_get_accept_result_draft_token_ids_pool_is_null || ((((DLTensor*)draft_token_ids_pool_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool ndim mismatch, expected 1");
    return -1;
  }
  int32_t condval_5;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_5 = ((int32_t)((int64_t*)_get_accept_result_draft_token_ids_pool_shape)[0]);
  } else {
    condval_5 = 0;
  }
  int32_t pool_rows = condval_5;
  void* condval_6;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_6 = (((DLTensor*)draft_token_ids_pool_handle)[0].strides);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__5)));
  }
  void* _get_accept_result_draft_token_ids_pool_strides = condval_6;
  void* condval_7;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_7 = (((DLTensor*)draft_token_ids_pool_handle)[0].data);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__6)));
  }
  void* draft_token_ids_pool = condval_7;
  if (!((_get_accept_result_read_rows_is_null || ((((DLTensor*)read_rows_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows ndim mismatch, expected 1");
    return -1;
  }
  void* condval_8;
  if (!_get_accept_result_read_rows_is_null) {
    condval_8 = (((DLTensor*)read_rows_handle)[0].strides);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__7)));
  }
  void* _get_accept_result_read_rows_strides = condval_8;
  void* condval_9;
  if (!_get_accept_result_read_rows_is_null) {
    condval_9 = (((DLTensor*)read_rows_handle)[0].data);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_9 = (*(void* *)(&(v__8)));
  }
  void* read_rows = condval_9;
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input candidate_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)candidate_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_candidate_token_ids_strides = (((DLTensor*)candidate_token_ids_handle)[0].strides);
  void* candidate_token_ids = (((DLTensor*)candidate_token_ids_handle)[0].data);
  if (!(((((DLTensor*)is_verify_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_verify ndim mismatch, expected 1", (long long)((((DLTensor*)is_verify_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_is_verify_strides = (((DLTensor*)is_verify_handle)[0].strides);
  void* is_verify = (((DLTensor*)is_verify_handle)[0].data);
  if (!(((((DLTensor*)ftp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input ftp ndim mismatch, expected 1", (long long)((((DLTensor*)ftp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t req_cnt = ((int32_t)((int64_t*)_get_accept_result_ftp_shape)[0]);
  void* _get_accept_result_ftp_strides = (((DLTensor*)ftp_handle)[0].strides);
  void* ftp = (((DLTensor*)ftp_handle)[0].data);
  if (!(((((DLTensor*)row_to_req_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input row_to_req ndim mismatch, expected 1", (long long)((((DLTensor*)row_to_req_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_row_to_req_strides = (((DLTensor*)row_to_req_handle)[0].strides);
  void* row_to_req = (((DLTensor*)row_to_req_handle)[0].data);
  if (!(((((DLTensor*)token_ids_out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input token_ids_out ndim mismatch, expected 1", (long long)((((DLTensor*)token_ids_out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_token_ids_out_strides = (((DLTensor*)token_ids_out_handle)[0].strides);
  void* token_ids_out = (((DLTensor*)token_ids_out_handle)[0].data);
  if (!(((((DLTensor*)accept_out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input accept_out ndim mismatch, expected 1", (long long)((((DLTensor*)accept_out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_accept_out_strides = (((DLTensor*)accept_out_handle)[0].strides);
  void* accept_out = (((DLTensor*)accept_out_handle)[0].data);
  if (!(((((DLTensor*)is_final_out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_final_out ndim mismatch, expected 1", (long long)((((DLTensor*)is_final_out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_accept_result_is_final_out_strides = (((DLTensor*)is_final_out_handle)[0].strides);
  void* is_final_out = (((DLTensor*)is_final_out_handle)[0].data);
  if (!((((((((((((DLTensor*)raw_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)raw_accept_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)raw_accept_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)raw_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)raw_accept_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)raw_accept_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)raw_accept_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input raw_accept dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_10;
  if ((_get_accept_result_raw_accept_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_get_accept_result_raw_accept_strides)[0]);
  }
  if (!(((condval_10 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input raw_accept strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)raw_accept_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input raw_accept byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)raw_accept_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)raw_accept_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input raw_accept device_type mismatch, expected cuda", (long long)((((DLTensor*)raw_accept_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(raw_accept == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input raw_accept data pointer is NULL");
    return -1;
  }
  uint8_t condval_11;
  if (!_get_accept_result_golden_is_null) {
    condval_11 = (((DLTensor*)golden_handle)[0].dtype.code);
  } else {
    condval_11 = (uint8_t)0;
  }
  uint8_t condval_12;
  if (!_get_accept_result_golden_is_null) {
    condval_12 = (((DLTensor*)golden_handle)[0].dtype.bits);
  } else {
    condval_12 = (uint8_t)32;
  }
  uint16_t condval_13;
  if (!_get_accept_result_golden_is_null) {
    condval_13 = (((DLTensor*)golden_handle)[0].dtype.lanes);
  } else {
    condval_13 = (uint16_t)1;
  }
  if (!((_get_accept_result_golden_is_null || (((condval_11 == (uint8_t)0) && (condval_12 == (uint8_t)32)) && (condval_13 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_14;
  if (!_get_accept_result_golden_is_null) {
    condval_14 = ((int32_t)((int64_t*)_get_accept_result_golden_shape)[0]);
  } else {
    condval_14 = 0;
  }
  if (!((_get_accept_result_golden_is_null || (((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == condval_14)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if ((_get_accept_result_golden_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_get_accept_result_golden_strides)[0]);
  }
  if (!(((_get_accept_result_golden_is_null || (condval_15 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_16;
  if (!_get_accept_result_golden_is_null) {
    condval_16 = (((DLTensor*)golden_handle)[0].byte_offset);
  } else {
    condval_16 = (uint64_t)0;
  }
  if (!((_get_accept_result_golden_is_null || ((uint64_t)0 == condval_16)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_17;
  if (!_get_accept_result_golden_is_null) {
    condval_17 = (((DLTensor*)golden_handle)[0].device.device_id);
  } else {
    condval_17 = 0;
  }
  if (!((_get_accept_result_golden_is_null || (condval_17 == (((DLTensor*)raw_accept_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_18;
  if (!_get_accept_result_golden_is_null) {
    condval_18 = (((DLTensor*)golden_handle)[0].device.device_type);
  } else {
    condval_18 = 0;
  }
  if (!((_get_accept_result_golden_is_null || (condval_18 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_get_accept_result_golden_is_null || (total_q == 0)) || !(golden == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input golden data pointer is NULL");
    return -1;
  }
  uint8_t condval_19;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_19 = (((DLTensor*)draft_token_ids_pool_handle)[0].dtype.code);
  } else {
    condval_19 = (uint8_t)0;
  }
  uint8_t condval_20;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_20 = (((DLTensor*)draft_token_ids_pool_handle)[0].dtype.bits);
  } else {
    condval_20 = (uint8_t)32;
  }
  uint16_t condval_21;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_21 = (((DLTensor*)draft_token_ids_pool_handle)[0].dtype.lanes);
  } else {
    condval_21 = (uint16_t)1;
  }
  if (!((_get_accept_result_draft_token_ids_pool_is_null || (((condval_19 == (uint8_t)0) && (condval_20 == (uint8_t)32)) && (condval_21 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_22;
  if ((_get_accept_result_draft_token_ids_pool_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_get_accept_result_draft_token_ids_pool_strides)[0]);
  }
  if (!(((_get_accept_result_draft_token_ids_pool_is_null || (condval_22 == 1)) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_23;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_23 = (((DLTensor*)draft_token_ids_pool_handle)[0].byte_offset);
  } else {
    condval_23 = (uint64_t)0;
  }
  if (!((_get_accept_result_draft_token_ids_pool_is_null || ((uint64_t)0 == condval_23)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_24;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_24 = (((DLTensor*)draft_token_ids_pool_handle)[0].device.device_id);
  } else {
    condval_24 = 0;
  }
  if (!((_get_accept_result_draft_token_ids_pool_is_null || (condval_24 == (((DLTensor*)raw_accept_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_25;
  if (!_get_accept_result_draft_token_ids_pool_is_null) {
    condval_25 = (((DLTensor*)draft_token_ids_pool_handle)[0].device.device_type);
  } else {
    condval_25 = 0;
  }
  if (!((_get_accept_result_draft_token_ids_pool_is_null || (condval_25 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_get_accept_result_draft_token_ids_pool_is_null || (pool_rows == 0)) || !(draft_token_ids_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input draft_token_ids_pool data pointer is NULL");
    return -1;
  }
  uint8_t condval_26;
  if (!_get_accept_result_read_rows_is_null) {
    condval_26 = (((DLTensor*)read_rows_handle)[0].dtype.code);
  } else {
    condval_26 = (uint8_t)0;
  }
  uint8_t condval_27;
  if (!_get_accept_result_read_rows_is_null) {
    condval_27 = (((DLTensor*)read_rows_handle)[0].dtype.bits);
  } else {
    condval_27 = (uint8_t)32;
  }
  uint16_t condval_28;
  if (!_get_accept_result_read_rows_is_null) {
    condval_28 = (((DLTensor*)read_rows_handle)[0].dtype.lanes);
  } else {
    condval_28 = (uint16_t)1;
  }
  if (!((_get_accept_result_read_rows_is_null || (((condval_26 == (uint8_t)0) && (condval_27 == (uint8_t)32)) && (condval_28 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_29;
  if (!_get_accept_result_read_rows_is_null) {
    condval_29 = ((int32_t)((int64_t*)_get_accept_result_read_rows_shape)[0]);
  } else {
    condval_29 = 0;
  }
  if (!((_get_accept_result_read_rows_is_null || (((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == condval_29)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_30;
  if ((_get_accept_result_read_rows_strides == NULL)) {
    condval_30 = 1;
  } else {
    condval_30 = ((int32_t)((int64_t*)_get_accept_result_read_rows_strides)[0]);
  }
  if (!(((_get_accept_result_read_rows_is_null || (condval_30 == 1)) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_31;
  if (!_get_accept_result_read_rows_is_null) {
    condval_31 = (((DLTensor*)read_rows_handle)[0].byte_offset);
  } else {
    condval_31 = (uint64_t)0;
  }
  if (!((_get_accept_result_read_rows_is_null || ((uint64_t)0 == condval_31)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_32;
  if (!_get_accept_result_read_rows_is_null) {
    condval_32 = (((DLTensor*)read_rows_handle)[0].device.device_id);
  } else {
    condval_32 = 0;
  }
  if (!((_get_accept_result_read_rows_is_null || (condval_32 == (((DLTensor*)raw_accept_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_33;
  if (!_get_accept_result_read_rows_is_null) {
    condval_33 = (((DLTensor*)read_rows_handle)[0].device.device_type);
  } else {
    condval_33 = 0;
  }
  if (!((_get_accept_result_read_rows_is_null || (condval_33 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_get_accept_result_read_rows_is_null || (total_q == 0)) || !(read_rows == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input read_rows data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)candidate_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)candidate_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)candidate_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input candidate_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_candidate_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input candidate_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_candidate_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_34;
  if ((_get_accept_result_candidate_token_ids_strides == NULL)) {
    condval_34 = 1;
  } else {
    condval_34 = ((int32_t)((int64_t*)_get_accept_result_candidate_token_ids_strides)[0]);
  }
  if (!(((condval_34 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input candidate_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)candidate_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input candidate_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)candidate_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input candidate_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)candidate_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)candidate_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input candidate_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)candidate_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(candidate_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input candidate_token_ids data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_verify_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_verify_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_verify_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_verify dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_is_verify_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_verify shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_is_verify_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_35;
  if ((_get_accept_result_is_verify_strides == NULL)) {
    condval_35 = 1;
  } else {
    condval_35 = ((int32_t)((int64_t*)_get_accept_result_is_verify_strides)[0]);
  }
  if (!(((condval_35 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_verify strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_verify_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_verify byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_verify_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_verify device_id violates packed ABI constraint", (long long)((((DLTensor*)is_verify_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_verify_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_verify device_type mismatch, expected cuda", (long long)((((DLTensor*)is_verify_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_verify == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_verify data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ftp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ftp_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ftp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input ftp dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_36;
  if ((_get_accept_result_ftp_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)_get_accept_result_ftp_strides)[0]);
  }
  if (!(((condval_36 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input ftp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ftp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input ftp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ftp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input ftp device_id violates packed ABI constraint", (long long)((((DLTensor*)ftp_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input ftp device_type mismatch, expected cuda", (long long)((((DLTensor*)ftp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(ftp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input ftp data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)row_to_req_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)row_to_req_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)row_to_req_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input row_to_req dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_row_to_req_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input row_to_req shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_row_to_req_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_37;
  if ((_get_accept_result_row_to_req_strides == NULL)) {
    condval_37 = 1;
  } else {
    condval_37 = ((int32_t)((int64_t*)_get_accept_result_row_to_req_strides)[0]);
  }
  if (!(((condval_37 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input row_to_req strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)row_to_req_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input row_to_req byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)row_to_req_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input row_to_req device_id violates packed ABI constraint", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input row_to_req device_type mismatch, expected cuda", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(row_to_req == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input row_to_req data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)token_ids_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)token_ids_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)token_ids_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input token_ids_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_token_ids_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input token_ids_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_token_ids_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_38;
  if ((_get_accept_result_token_ids_out_strides == NULL)) {
    condval_38 = 1;
  } else {
    condval_38 = ((int32_t)((int64_t*)_get_accept_result_token_ids_out_strides)[0]);
  }
  if (!(((condval_38 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input token_ids_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)token_ids_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input token_ids_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)token_ids_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_out_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input token_ids_out device_id violates packed ABI constraint", (long long)((((DLTensor*)token_ids_out_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input token_ids_out device_type mismatch, expected cuda", (long long)((((DLTensor*)token_ids_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(token_ids_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input token_ids_out data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)accept_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)accept_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_out_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)accept_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)accept_out_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)accept_out_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input accept_out dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_accept_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input accept_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_accept_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_39;
  if ((_get_accept_result_accept_out_strides == NULL)) {
    condval_39 = 1;
  } else {
    condval_39 = ((int32_t)((int64_t*)_get_accept_result_accept_out_strides)[0]);
  }
  if (!(((condval_39 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input accept_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)accept_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input accept_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)accept_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_out_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input accept_out device_id violates packed ABI constraint", (long long)((((DLTensor*)accept_out_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)accept_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input accept_out device_type mismatch, expected cuda", (long long)((((DLTensor*)accept_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(accept_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input accept_out data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_final_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_final_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_out_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_final_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_final_out_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_final_out_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_final_out dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0]) == ((int32_t)((int64_t*)_get_accept_result_is_final_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_final_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_accept_result_raw_accept_shape)[0])), (long long)(((int32_t)((int64_t*)_get_accept_result_is_final_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_40;
  if ((_get_accept_result_is_final_out_strides == NULL)) {
    condval_40 = 1;
  } else {
    condval_40 = ((int32_t)((int64_t*)_get_accept_result_is_final_out_strides)[0]);
  }
  if (!(((condval_40 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_final_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_final_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_final_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_final_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_final_out_handle)[0].device.device_id) == (((DLTensor*)raw_accept_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_final_out device_id violates packed ABI constraint", (long long)((((DLTensor*)is_final_out_handle)[0].device.device_id)), (long long)((((DLTensor*)raw_accept_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_final_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_accept_result input is_final_out device_type mismatch, expected cuda", (long long)((((DLTensor*)is_final_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(is_final_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_accept_result input is_final_out data pointer is NULL");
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
  if (accept_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = accept_out;
  if (candidate_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = candidate_token_ids;
  if (ftp == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = ftp;
  if (is_final_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = is_final_out;
  if (is_verify == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = is_verify;
  if (raw_accept == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = raw_accept;
  if (row_to_req == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = row_to_req;
  if (token_ids_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = token_ids_out;
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)((total_q + 31) >> 5));
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = (int64_t)0;
  if (_get_accept_result_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_get_accept_result_kernel", &_get_accept_result_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_get_accept_result_kernel_packed, (TVMFFIAny*) stack_ffi_any, 14, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__get_accept_result(self, args, num_args, result);
}
