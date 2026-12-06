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
static void* _gather_engram_tokens_zos_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__gather_engram_tokens_zos(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__gather_engram_tokens_zos(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[19];
  void* stack_ffi_any = stack;
  if (!((num_args == 10))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_gather_engram_tokens_zos: num_args should be 10", (long long)(num_args), (long long)(10));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos: args pointer is NULL");
    return -1;
  }
  int32_t win_compressed_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((win_compressed_handle_type_index == 0) || (win_compressed_handle_type_index == 4)) || (win_compressed_handle_type_index == 7)) || (64 <= win_compressed_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input win_compressed expected pointer or tensor handle");
    return -1;
  }
  int32_t curr_fresh_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((curr_fresh_handle_type_index == 0) || (curr_fresh_handle_type_index == 4)) || (curr_fresh_handle_type_index == 7)) || (64 <= curr_fresh_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input curr_fresh expected pointer or tensor handle");
    return -1;
  }
  int32_t prev_sampled_token_ids_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((prev_sampled_token_ids_handle_type_index == 0) || (prev_sampled_token_ids_handle_type_index == 4)) || (prev_sampled_token_ids_handle_type_index == 7)) || (64 <= prev_sampled_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t prev_predict_token_ids_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((prev_predict_token_ids_handle_type_index == 0) || (prev_predict_token_ids_handle_type_index == 4)) || (prev_predict_token_ids_handle_type_index == 7)) || (64 <= prev_predict_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_predict_token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t prev_num_accepted_tokens_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((prev_num_accepted_tokens_handle_type_index == 0) || (prev_num_accepted_tokens_handle_type_index == 4)) || (prev_num_accepted_tokens_handle_type_index == 7)) || (64 <= prev_num_accepted_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t remap_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((remap_handle_type_index == 0) || (remap_handle_type_index == 4)) || (remap_handle_type_index == 7)) || (64 <= remap_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input remap expected pointer or tensor handle");
    return -1;
  }
  int32_t lookup_table_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((lookup_table_handle_type_index == 0) || (lookup_table_handle_type_index == 4)) || (lookup_table_handle_type_index == 7)) || (64 <= lookup_table_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input lookup_table expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlens_q_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((seqlens_q_handle_type_index == 0) || (seqlens_q_handle_type_index == 4)) || (seqlens_q_handle_type_index == 7)) || (64 <= seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlens_q_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((cu_seqlens_q_handle_type_index == 0) || (cu_seqlens_q_handle_type_index == 4)) || (cu_seqlens_q_handle_type_index == 7)) || (64 <= cu_seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input cu_seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t out_ngram_token_ids_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((out_ngram_token_ids_handle_type_index == 0) || (out_ngram_token_ids_handle_type_index == 4)) || (out_ngram_token_ids_handle_type_index == 7)) || (64 <= out_ngram_token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input out_ngram_token_ids expected pointer or tensor handle");
    return -1;
  }
  void* win_compressed_handle = ((win_compressed_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* curr_fresh_handle = ((curr_fresh_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* prev_sampled_token_ids_handle = ((prev_sampled_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* prev_predict_token_ids_handle = ((prev_predict_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* prev_num_accepted_tokens_handle = ((prev_num_accepted_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* remap_handle = ((remap_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* lookup_table_handle = ((lookup_table_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* seqlens_q_handle = ((seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* cu_seqlens_q_handle = ((cu_seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* out_ngram_token_ids_handle = ((out_ngram_token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  bool _gather_engram_tokens_zos_win_compressed_is_null = (win_compressed_handle == NULL);
  if (!(!_gather_engram_tokens_zos_win_compressed_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.win_compressed is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_curr_fresh_is_null = (curr_fresh_handle == NULL);
  if (!(!_gather_engram_tokens_zos_curr_fresh_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.curr_fresh is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_prev_sampled_token_ids_is_null = (prev_sampled_token_ids_handle == NULL);
  if (!(!_gather_engram_tokens_zos_prev_sampled_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.prev_sampled_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_prev_predict_token_ids_is_null = (prev_predict_token_ids_handle == NULL);
  if (!(!_gather_engram_tokens_zos_prev_predict_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.prev_predict_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_prev_num_accepted_tokens_is_null = (prev_num_accepted_tokens_handle == NULL);
  if (!(!_gather_engram_tokens_zos_prev_num_accepted_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.prev_num_accepted_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_remap_is_null = (remap_handle == NULL);
  if (!(!_gather_engram_tokens_zos_remap_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.remap is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_lookup_table_is_null = (lookup_table_handle == NULL);
  if (!(!_gather_engram_tokens_zos_lookup_table_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.lookup_table is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_seqlens_q_is_null = (seqlens_q_handle == NULL);
  if (!(!_gather_engram_tokens_zos_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_cu_seqlens_q_is_null = (cu_seqlens_q_handle == NULL);
  if (!(!_gather_engram_tokens_zos_cu_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.cu_seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _gather_engram_tokens_zos_out_ngram_token_ids_is_null = (out_ngram_token_ids_handle == NULL);
  if (!(!_gather_engram_tokens_zos_out_ngram_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_gather_engram_tokens_zos.out_ngram_token_ids is expected to have non-NULL pointer");
    return -1;
  }
  void* _gather_engram_tokens_zos_win_compressed_shape = (((DLTensor*)win_compressed_handle)[0].shape);
  void* _gather_engram_tokens_zos_curr_fresh_shape = (((DLTensor*)curr_fresh_handle)[0].shape);
  void* _gather_engram_tokens_zos_prev_sampled_token_ids_shape = (((DLTensor*)prev_sampled_token_ids_handle)[0].shape);
  void* _gather_engram_tokens_zos_prev_predict_token_ids_shape = (((DLTensor*)prev_predict_token_ids_handle)[0].shape);
  void* _gather_engram_tokens_zos_prev_num_accepted_tokens_shape = (((DLTensor*)prev_num_accepted_tokens_handle)[0].shape);
  void* _gather_engram_tokens_zos_remap_shape = (((DLTensor*)remap_handle)[0].shape);
  void* _gather_engram_tokens_zos_lookup_table_shape = (((DLTensor*)lookup_table_handle)[0].shape);
  void* _gather_engram_tokens_zos_seqlens_q_shape = (((DLTensor*)seqlens_q_handle)[0].shape);
  void* _gather_engram_tokens_zos_cu_seqlens_q_shape = (((DLTensor*)cu_seqlens_q_handle)[0].shape);
  void* _gather_engram_tokens_zos_out_ngram_token_ids_shape = (((DLTensor*)out_ngram_token_ids_handle)[0].shape);
  if (!(((((DLTensor*)win_compressed_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input win_compressed ndim mismatch, expected 2", (long long)((((DLTensor*)win_compressed_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n_seq requires at least one non-null buffer among: _gather_engram_tokens_zos.win_compressed, _gather_engram_tokens_zos.curr_fresh, _gather_engram_tokens_zos.remap, _gather_engram_tokens_zos.seqlens_q, _gather_engram_tokens_zos.cu_seqlens_q");
    return -1;
  }
  int32_t n_seq = ((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0]);
  void* _gather_engram_tokens_zos_win_compressed_strides = (((DLTensor*)win_compressed_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)win_compressed_handle)[0].device.device_id);
  void* win_compressed = (((DLTensor*)win_compressed_handle)[0].data);
  if (!(((((DLTensor*)curr_fresh_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh ndim mismatch, expected 2", (long long)((((DLTensor*)curr_fresh_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_curr_fresh_strides = (((DLTensor*)curr_fresh_handle)[0].strides);
  void* curr_fresh = (((DLTensor*)curr_fresh_handle)[0].data);
  if (!(((((DLTensor*)prev_sampled_token_ids_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids ndim mismatch, expected 1", (long long)((((DLTensor*)prev_sampled_token_ids_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable prev_n_seq requires at least one non-null buffer among: _gather_engram_tokens_zos.prev_sampled_token_ids, _gather_engram_tokens_zos.prev_predict_token_ids, _gather_engram_tokens_zos.prev_num_accepted_tokens");
    return -1;
  }
  int32_t prev_n_seq = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_shape)[0]);
  void* _gather_engram_tokens_zos_prev_sampled_token_ids_strides = (((DLTensor*)prev_sampled_token_ids_handle)[0].strides);
  void* prev_sampled_token_ids = (((DLTensor*)prev_sampled_token_ids_handle)[0].data);
  if (!(((((DLTensor*)prev_predict_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)prev_predict_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_prev_predict_token_ids_strides = (((DLTensor*)prev_predict_token_ids_handle)[0].strides);
  void* prev_predict_token_ids = (((DLTensor*)prev_predict_token_ids_handle)[0].data);
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_prev_num_accepted_tokens_strides = (((DLTensor*)prev_num_accepted_tokens_handle)[0].strides);
  void* prev_num_accepted_tokens = (((DLTensor*)prev_num_accepted_tokens_handle)[0].data);
  if (!(((((DLTensor*)remap_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input remap ndim mismatch, expected 1", (long long)((((DLTensor*)remap_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_remap_strides = (((DLTensor*)remap_handle)[0].strides);
  void* remap = (((DLTensor*)remap_handle)[0].data);
  if (!(((((DLTensor*)lookup_table_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input lookup_table ndim mismatch, expected 1", (long long)((((DLTensor*)lookup_table_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t vocab = ((int32_t)((int64_t*)_gather_engram_tokens_zos_lookup_table_shape)[0]);
  void* _gather_engram_tokens_zos_lookup_table_strides = (((DLTensor*)lookup_table_handle)[0].strides);
  void* lookup_table = (((DLTensor*)lookup_table_handle)[0].data);
  if (!(((((DLTensor*)seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_seqlens_q_strides = (((DLTensor*)seqlens_q_handle)[0].strides);
  void* seqlens_q = (((DLTensor*)seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input cu_seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _gather_engram_tokens_zos_cu_seqlens_q_strides = (((DLTensor*)cu_seqlens_q_handle)[0].strides);
  void* cu_seqlens_q = (((DLTensor*)cu_seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)out_ngram_token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)out_ngram_token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_shape)[0]);
  void* _gather_engram_tokens_zos_out_ngram_token_ids_strides = (((DLTensor*)out_ngram_token_ids_handle)[0].strides);
  void* out_ngram_token_ids = (((DLTensor*)out_ngram_token_ids_handle)[0].data);
  if (!(((((((DLTensor*)win_compressed_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)win_compressed_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)win_compressed_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input win_compressed dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[1]) == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input win_compressed shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[1])), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval;
  if ((_gather_engram_tokens_zos_win_compressed_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_strides)[1]);
  }
  if (!((condval == 1))) {
    int32_t condval_1;
    if ((_gather_engram_tokens_zos_win_compressed_strides == NULL)) {
      condval_1 = 1;
    } else {
      condval_1 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input win_compressed strides[1] violates packed ABI constraint", (long long)(condval_1), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_gather_engram_tokens_zos_win_compressed_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_strides)[0]);
  }
  if (!(((condval_2 == 5) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input win_compressed strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)win_compressed_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input win_compressed byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)win_compressed_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)win_compressed_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input win_compressed device_type mismatch, expected cuda", (long long)((((DLTensor*)win_compressed_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(win_compressed == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input win_compressed data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)curr_fresh_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)curr_fresh_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)curr_fresh_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input curr_fresh dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_gather_engram_tokens_zos_curr_fresh_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_strides)[1]);
  }
  if (!((condval_3 == 1))) {
    int32_t condval_4;
    if ((_gather_engram_tokens_zos_curr_fresh_strides == NULL)) {
      condval_4 = 1;
    } else {
      condval_4 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh strides[1] violates packed ABI constraint", (long long)(condval_4), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_gather_engram_tokens_zos_curr_fresh_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_curr_fresh_strides)[0]);
  }
  if (!(((condval_5 == 4) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input curr_fresh strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)curr_fresh_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)curr_fresh_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)curr_fresh_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh device_id violates packed ABI constraint", (long long)((((DLTensor*)curr_fresh_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)curr_fresh_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input curr_fresh device_type mismatch, expected cuda", (long long)((((DLTensor*)curr_fresh_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(curr_fresh == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input curr_fresh data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)prev_sampled_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)prev_sampled_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)prev_sampled_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_6;
  if ((_gather_engram_tokens_zos_prev_sampled_token_ids_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_strides)[0]);
  }
  if (!(((condval_6 == 1) || (prev_n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)prev_sampled_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)prev_sampled_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_sampled_token_ids_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)prev_sampled_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_sampled_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)prev_sampled_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((prev_n_seq == 0) || !(prev_sampled_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_sampled_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)prev_predict_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)prev_predict_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)prev_predict_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_predict_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_gather_engram_tokens_zos_prev_predict_token_ids_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_gather_engram_tokens_zos_prev_predict_token_ids_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_gather_engram_tokens_zos_prev_predict_token_ids_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_predict_token_ids_strides)[0]);
  }
  if (!(((condval_9 == 3) || (prev_n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_predict_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)prev_predict_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)prev_predict_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_predict_token_ids_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)prev_predict_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_predict_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_predict_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)prev_predict_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((prev_n_seq == 0) || !(prev_predict_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_predict_token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)prev_num_accepted_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_num_accepted_tokens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_sampled_token_ids_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_num_accepted_tokens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_gather_engram_tokens_zos_prev_num_accepted_tokens_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_prev_num_accepted_tokens_strides)[0]);
  }
  if (!(((condval_10 == 1) || (prev_n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)prev_num_accepted_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)prev_num_accepted_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((prev_n_seq == 0) || !(prev_num_accepted_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input prev_num_accepted_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)remap_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)remap_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)remap_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input remap dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_remap_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input remap shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_remap_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_gather_engram_tokens_zos_remap_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_remap_strides)[0]);
  }
  if (!(((condval_11 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input remap strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)remap_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input remap byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)remap_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)remap_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input remap device_id violates packed ABI constraint", (long long)((((DLTensor*)remap_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)remap_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input remap device_type mismatch, expected cuda", (long long)((((DLTensor*)remap_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(remap == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input remap data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)lookup_table_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)lookup_table_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)lookup_table_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input lookup_table dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_12;
  if ((_gather_engram_tokens_zos_lookup_table_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_lookup_table_strides)[0]);
  }
  if (!(((condval_12 == 1) || (vocab == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input lookup_table strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)lookup_table_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input lookup_table byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)lookup_table_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)lookup_table_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input lookup_table device_id violates packed ABI constraint", (long long)((((DLTensor*)lookup_table_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)lookup_table_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input lookup_table device_type mismatch, expected cuda", (long long)((((DLTensor*)lookup_table_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((vocab == 0) || !(lookup_table == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input lookup_table data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_seqlens_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_seqlens_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_gather_engram_tokens_zos_seqlens_q_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_seqlens_q_strides)[0]);
  }
  if (!(((condval_13 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input seqlens_q device_id violates packed ABI constraint", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input cu_seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0]) == ((int32_t)((int64_t*)_gather_engram_tokens_zos_cu_seqlens_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input cu_seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_win_compressed_shape)[0])), (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_cu_seqlens_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_gather_engram_tokens_zos_cu_seqlens_q_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_cu_seqlens_q_strides)[0]);
  }
  if (!(((condval_14 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input cu_seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input cu_seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input cu_seqlens_q device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input cu_seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(cu_seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input cu_seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_ngram_token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)out_ngram_token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)out_ngram_token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input out_ngram_token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((_gather_engram_tokens_zos_out_ngram_token_ids_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_strides)[1]);
  }
  if (!((condval_15 == 1))) {
    int32_t condval_16;
    if ((_gather_engram_tokens_zos_out_ngram_token_ids_strides == NULL)) {
      condval_16 = 1;
    } else {
      condval_16 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids strides[1] violates packed ABI constraint", (long long)(condval_16), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((_gather_engram_tokens_zos_out_ngram_token_ids_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_gather_engram_tokens_zos_out_ngram_token_ids_strides)[0]);
  }
  if (!(((condval_17 == 3) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input out_ngram_token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_ngram_token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_ngram_token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_ngram_token_ids_handle)[0].device.device_id) == (((DLTensor*)win_compressed_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)out_ngram_token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)win_compressed_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_ngram_token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _gather_engram_tokens_zos input out_ngram_token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)out_ngram_token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(out_ngram_token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _gather_engram_tokens_zos input out_ngram_token_ids data pointer is NULL");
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
  if (!((0 < n_seq))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: n_seq > 0");
    return -1;
  }
  if (cu_seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cu_seqlens_q;
  if (curr_fresh == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = curr_fresh;
  if (lookup_table == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = lookup_table;
  if (out_ngram_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = out_ngram_token_ids;
  if (prev_num_accepted_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = prev_num_accepted_tokens;
  if (prev_predict_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = prev_predict_token_ids;
  if (prev_sampled_token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = prev_sampled_token_ids;
  if (remap == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = remap;
  if (seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = seqlens_q;
  if (win_compressed == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = win_compressed;
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)n_seq);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)prev_n_seq);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)vocab);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)n_seq);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = (int64_t)0;
  if (_gather_engram_tokens_zos_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_gather_engram_tokens_zos_kernel", &_gather_engram_tokens_zos_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_gather_engram_tokens_zos_kernel_packed, (TVMFFIAny*) stack_ffi_any, 18, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__gather_engram_tokens_zos(self, args, num_args, result);
}
