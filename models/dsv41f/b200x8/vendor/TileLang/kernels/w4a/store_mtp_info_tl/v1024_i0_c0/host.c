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
static void* _store_mtp_info_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__store_mtp_info(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__store_mtp_info(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 9))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_store_mtp_info: num_args should be 9", (long long)(num_args), (long long)(9));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info: args pointer is NULL");
    return -1;
  }
  int32_t write_slots_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((write_slots_handle_type_index == 0) || (write_slots_handle_type_index == 4)) || (write_slots_handle_type_index == 7)) || (64 <= write_slots_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input write_slots expected pointer or tensor handle");
    return -1;
  }
  int32_t token_ids_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((token_ids_handle_type_index == 0) || (token_ids_handle_type_index == 4)) || (token_ids_handle_type_index == 7)) || (64 <= token_ids_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids expected pointer or tensor handle");
    return -1;
  }
  int32_t logprobs_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((logprobs_handle_type_index == 0) || (logprobs_handle_type_index == 4)) || (logprobs_handle_type_index == 7)) || (64 <= logprobs_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs expected pointer or tensor handle");
    return -1;
  }
  int32_t logprobs_index_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((logprobs_index_handle_type_index == 0) || (logprobs_index_handle_type_index == 4)) || (logprobs_index_handle_type_index == 7)) || (64 <= logprobs_index_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index expected pointer or tensor handle");
    return -1;
  }
  int32_t confidence_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((confidence_handle_type_index == 0) || (confidence_handle_type_index == 4)) || (confidence_handle_type_index == 7)) || (64 <= confidence_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence expected pointer or tensor handle");
    return -1;
  }
  int32_t token_ids_pool_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((token_ids_pool_handle_type_index == 0) || (token_ids_pool_handle_type_index == 4)) || (token_ids_pool_handle_type_index == 7)) || (64 <= token_ids_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t logprobs_pool_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((logprobs_pool_handle_type_index == 0) || (logprobs_pool_handle_type_index == 4)) || (logprobs_pool_handle_type_index == 7)) || (64 <= logprobs_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t logprobs_index_pool_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((logprobs_index_pool_handle_type_index == 0) || (logprobs_index_pool_handle_type_index == 4)) || (logprobs_index_pool_handle_type_index == 7)) || (64 <= logprobs_index_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool expected pointer or tensor handle");
    return -1;
  }
  int32_t confidence_pool_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((confidence_pool_handle_type_index == 0) || (confidence_pool_handle_type_index == 4)) || (confidence_pool_handle_type_index == 7)) || (64 <= confidence_pool_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool expected pointer or tensor handle");
    return -1;
  }
  void* write_slots_handle = ((write_slots_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* token_ids_handle = ((token_ids_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* logprobs_handle = ((logprobs_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* logprobs_index_handle = ((logprobs_index_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* confidence_handle = ((confidence_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* token_ids_pool_handle = ((token_ids_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* logprobs_pool_handle = ((logprobs_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* logprobs_index_pool_handle = ((logprobs_index_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* confidence_pool_handle = ((confidence_pool_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  bool _store_mtp_info_write_slots_is_null = (write_slots_handle == NULL);
  if (!(!_store_mtp_info_write_slots_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info.write_slots is expected to have non-NULL pointer");
    return -1;
  }
  bool _store_mtp_info_token_ids_is_null = (token_ids_handle == NULL);
  if (!(!_store_mtp_info_token_ids_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info.token_ids is expected to have non-NULL pointer");
    return -1;
  }
  bool _store_mtp_info_logprobs_is_null = (logprobs_handle == NULL);
  if (!(!_store_mtp_info_logprobs_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info.logprobs is expected to have non-NULL pointer");
    return -1;
  }
  bool _store_mtp_info_logprobs_index_is_null = (logprobs_index_handle == NULL);
  bool _store_mtp_info_confidence_is_null = (confidence_handle == NULL);
  bool _store_mtp_info_token_ids_pool_is_null = (token_ids_pool_handle == NULL);
  if (!(!_store_mtp_info_token_ids_pool_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info.token_ids_pool is expected to have non-NULL pointer");
    return -1;
  }
  bool _store_mtp_info_logprobs_pool_is_null = (logprobs_pool_handle == NULL);
  if (!(!_store_mtp_info_logprobs_pool_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_store_mtp_info.logprobs_pool is expected to have non-NULL pointer");
    return -1;
  }
  bool _store_mtp_info_logprobs_index_pool_is_null = (logprobs_index_pool_handle == NULL);
  bool _store_mtp_info_confidence_pool_is_null = (confidence_pool_handle == NULL);
  void* _store_mtp_info_write_slots_shape = (((DLTensor*)write_slots_handle)[0].shape);
  void* _store_mtp_info_token_ids_shape = (((DLTensor*)token_ids_handle)[0].shape);
  void* _store_mtp_info_logprobs_shape = (((DLTensor*)logprobs_handle)[0].shape);
  void* condval;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval = (((DLTensor*)logprobs_index_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _store_mtp_info_logprobs_index_shape = condval;
  void* condval_1;
  if (!_store_mtp_info_confidence_is_null) {
    condval_1 = (((DLTensor*)confidence_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _store_mtp_info_confidence_shape = condval_1;
  void* _store_mtp_info_token_ids_pool_shape = (((DLTensor*)token_ids_pool_handle)[0].shape);
  void* _store_mtp_info_logprobs_pool_shape = (((DLTensor*)logprobs_pool_handle)[0].shape);
  void* condval_2;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_2 = (((DLTensor*)logprobs_index_pool_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _store_mtp_info_logprobs_index_pool_shape = condval_2;
  void* condval_3;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_3 = (((DLTensor*)confidence_pool_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* _store_mtp_info_confidence_pool_shape = condval_3;
  if (!(((((DLTensor*)write_slots_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input write_slots ndim mismatch, expected 1", (long long)((((DLTensor*)write_slots_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable req_cnt requires at least one non-null buffer among: _store_mtp_info.write_slots, _store_mtp_info.token_ids, _store_mtp_info.logprobs, _store_mtp_info.logprobs_index, _store_mtp_info.confidence");
    return -1;
  }
  int32_t req_cnt = ((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0]);
  void* _store_mtp_info_write_slots_strides = (((DLTensor*)write_slots_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)write_slots_handle)[0].device.device_id);
  void* write_slots = (((DLTensor*)write_slots_handle)[0].data);
  if (!(((((DLTensor*)token_ids_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids ndim mismatch, expected 2", (long long)((((DLTensor*)token_ids_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _store_mtp_info_token_ids_strides = (((DLTensor*)token_ids_handle)[0].strides);
  void* token_ids = (((DLTensor*)token_ids_handle)[0].data);
  if (!(((((DLTensor*)logprobs_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs ndim mismatch, expected 3", (long long)((((DLTensor*)logprobs_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _store_mtp_info_logprobs_strides = (((DLTensor*)logprobs_handle)[0].strides);
  void* logprobs = (((DLTensor*)logprobs_handle)[0].data);
  if (!((_store_mtp_info_logprobs_index_is_null || ((((DLTensor*)logprobs_index_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index ndim mismatch, expected 3");
    return -1;
  }
  void* condval_4;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_4 = (((DLTensor*)logprobs_index_handle)[0].strides);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* _store_mtp_info_logprobs_index_strides = condval_4;
  void* condval_5;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_5 = (((DLTensor*)logprobs_index_handle)[0].data);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* logprobs_index = condval_5;
  if (!((_store_mtp_info_confidence_is_null || ((((DLTensor*)confidence_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence ndim mismatch, expected 2");
    return -1;
  }
  void* condval_6;
  if (!_store_mtp_info_confidence_is_null) {
    condval_6 = (((DLTensor*)confidence_handle)[0].strides);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__6)));
  }
  void* _store_mtp_info_confidence_strides = condval_6;
  void* condval_7;
  if (!_store_mtp_info_confidence_is_null) {
    condval_7 = (((DLTensor*)confidence_handle)[0].data);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__7)));
  }
  void* confidence = condval_7;
  if (!(((((DLTensor*)token_ids_pool_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids_pool ndim mismatch, expected 1", (long long)((((DLTensor*)token_ids_pool_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable pool_rows requires at least one non-null buffer among: _store_mtp_info.token_ids_pool, _store_mtp_info.logprobs_pool, _store_mtp_info.logprobs_index_pool, _store_mtp_info.confidence_pool");
    return -1;
  }
  int32_t pool_rows = ((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_shape)[0]);
  void* _store_mtp_info_token_ids_pool_strides = (((DLTensor*)token_ids_pool_handle)[0].strides);
  void* token_ids_pool = (((DLTensor*)token_ids_pool_handle)[0].data);
  if (!(((((DLTensor*)logprobs_pool_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool ndim mismatch, expected 2", (long long)((((DLTensor*)logprobs_pool_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _store_mtp_info_logprobs_pool_strides = (((DLTensor*)logprobs_pool_handle)[0].strides);
  void* logprobs_pool = (((DLTensor*)logprobs_pool_handle)[0].data);
  if (!((_store_mtp_info_logprobs_index_pool_is_null || ((((DLTensor*)logprobs_index_pool_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool ndim mismatch, expected 2");
    return -1;
  }
  void* condval_8;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_8 = (((DLTensor*)logprobs_index_pool_handle)[0].strides);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__8)));
  }
  void* _store_mtp_info_logprobs_index_pool_strides = condval_8;
  void* condval_9;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_9 = (((DLTensor*)logprobs_index_pool_handle)[0].data);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_9 = (*(void* *)(&(v__9)));
  }
  void* logprobs_index_pool = condval_9;
  if (!((_store_mtp_info_confidence_pool_is_null || ((((DLTensor*)confidence_pool_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool ndim mismatch, expected 1");
    return -1;
  }
  void* condval_10;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_10 = (((DLTensor*)confidence_pool_handle)[0].strides);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_10 = (*(void* *)(&(v__10)));
  }
  void* _store_mtp_info_confidence_pool_strides = condval_10;
  void* condval_11;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_11 = (((DLTensor*)confidence_pool_handle)[0].data);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__11)));
  }
  void* confidence_pool = condval_11;
  if (!(((((((DLTensor*)write_slots_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)write_slots_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)write_slots_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input write_slots dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_12;
  if ((_store_mtp_info_write_slots_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_store_mtp_info_write_slots_strides)[0]);
  }
  if (!(((condval_12 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)write_slots_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input write_slots byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)write_slots_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)write_slots_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input write_slots device_type mismatch, expected cuda", (long long)((((DLTensor*)write_slots_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input write_slots data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)token_ids_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)token_ids_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)token_ids_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0]) == ((int32_t)((int64_t*)_store_mtp_info_token_ids_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0])), (long long)(((int32_t)((int64_t*)_store_mtp_info_token_ids_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_token_ids_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_token_ids_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_store_mtp_info_token_ids_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_store_mtp_info_token_ids_strides)[1]);
  }
  if (!((condval_13 == 1))) {
    int32_t condval_14;
    if ((_store_mtp_info_token_ids_strides == NULL)) {
      condval_14 = 1;
    } else {
      condval_14 = ((int32_t)((int64_t*)_store_mtp_info_token_ids_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids strides[1] violates packed ABI constraint", (long long)(condval_14), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((_store_mtp_info_token_ids_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_store_mtp_info_token_ids_strides)[0]);
  }
  if (!(((condval_15 == 3) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)token_ids_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)token_ids_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_handle)[0].device.device_id) == (((DLTensor*)write_slots_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids device_id violates packed ABI constraint", (long long)((((DLTensor*)token_ids_handle)[0].device.device_id)), (long long)((((DLTensor*)write_slots_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids device_type mismatch, expected cuda", (long long)((((DLTensor*)token_ids_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(token_ids == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)logprobs_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logprobs_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logprobs_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0]) == ((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0])), (long long)(((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[1]) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[1])), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[2]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_logprobs_shape)[2])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_store_mtp_info_logprobs_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_strides)[2]);
  }
  if (!((condval_16 == 1))) {
    int32_t condval_17;
    if ((_store_mtp_info_logprobs_strides == NULL)) {
      condval_17 = 1;
    } else {
      condval_17 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs strides[2] violates packed ABI constraint", (long long)(condval_17), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_18;
  if ((_store_mtp_info_logprobs_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_strides)[1]);
  }
  if (!((condval_18 == 1024))) {
    int32_t condval_19;
    if ((_store_mtp_info_logprobs_strides == NULL)) {
      condval_19 = 1;
    } else {
      condval_19 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs strides[1] violates packed ABI constraint", (long long)(condval_19), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((_store_mtp_info_logprobs_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_strides)[0]);
  }
  if (!(((condval_20 == 3072) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logprobs_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logprobs_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_handle)[0].device.device_id) == (((DLTensor*)write_slots_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs device_id violates packed ABI constraint", (long long)((((DLTensor*)logprobs_handle)[0].device.device_id)), (long long)((((DLTensor*)write_slots_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs device_type mismatch, expected cuda", (long long)((((DLTensor*)logprobs_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(logprobs == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs data pointer is NULL");
    return -1;
  }
  uint8_t condval_21;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_21 = (((DLTensor*)logprobs_index_handle)[0].dtype.code);
  } else {
    condval_21 = (uint8_t)0;
  }
  uint8_t condval_22;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_22 = (((DLTensor*)logprobs_index_handle)[0].dtype.bits);
  } else {
    condval_22 = (uint8_t)32;
  }
  uint16_t condval_23;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_23 = (((DLTensor*)logprobs_index_handle)[0].dtype.lanes);
  } else {
    condval_23 = (uint16_t)1;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (((condval_21 == (uint8_t)0) && (condval_22 == (uint8_t)32)) && (condval_23 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_24;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_24 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_shape)[0]);
  } else {
    condval_24 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0]) == condval_24)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_25;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_25 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_shape)[1]);
  } else {
    condval_25 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_25 == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_26;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_26 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_shape)[2]);
  } else {
    condval_26 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_26 == 1024)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_27;
  if ((_store_mtp_info_logprobs_index_strides == NULL)) {
    condval_27 = 1;
  } else {
    condval_27 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_strides)[2]);
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_27 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_28;
  if ((_store_mtp_info_logprobs_index_strides == NULL)) {
    condval_28 = 1;
  } else {
    condval_28 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_strides)[1]);
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_28 == 1024)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_29;
  if ((_store_mtp_info_logprobs_index_strides == NULL)) {
    condval_29 = 1;
  } else {
    condval_29 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_strides)[0]);
  }
  if (!(((_store_mtp_info_logprobs_index_is_null || (condval_29 == 3072)) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_30;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_30 = (((DLTensor*)logprobs_index_handle)[0].byte_offset);
  } else {
    condval_30 = (uint64_t)0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || ((uint64_t)0 == condval_30)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_31;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_31 = (((DLTensor*)logprobs_index_handle)[0].device.device_id);
  } else {
    condval_31 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_31 == (((DLTensor*)write_slots_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_32;
  if (!_store_mtp_info_logprobs_index_is_null) {
    condval_32 = (((DLTensor*)logprobs_index_handle)[0].device.device_type);
  } else {
    condval_32 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_is_null || (condval_32 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_store_mtp_info_logprobs_index_is_null || (req_cnt == 0)) || !(logprobs_index == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index data pointer is NULL");
    return -1;
  }
  uint8_t condval_33;
  if (!_store_mtp_info_confidence_is_null) {
    condval_33 = (((DLTensor*)confidence_handle)[0].dtype.code);
  } else {
    condval_33 = (uint8_t)2;
  }
  uint8_t condval_34;
  if (!_store_mtp_info_confidence_is_null) {
    condval_34 = (((DLTensor*)confidence_handle)[0].dtype.bits);
  } else {
    condval_34 = (uint8_t)32;
  }
  uint16_t condval_35;
  if (!_store_mtp_info_confidence_is_null) {
    condval_35 = (((DLTensor*)confidence_handle)[0].dtype.lanes);
  } else {
    condval_35 = (uint16_t)1;
  }
  if (!((_store_mtp_info_confidence_is_null || (((condval_33 == (uint8_t)2) && (condval_34 == (uint8_t)32)) && (condval_35 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_36;
  if (!_store_mtp_info_confidence_is_null) {
    condval_36 = ((int32_t)((int64_t*)_store_mtp_info_confidence_shape)[0]);
  } else {
    condval_36 = 0;
  }
  if (!((_store_mtp_info_confidence_is_null || (((int32_t)((int64_t*)_store_mtp_info_write_slots_shape)[0]) == condval_36)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_37;
  if (!_store_mtp_info_confidence_is_null) {
    condval_37 = ((int32_t)((int64_t*)_store_mtp_info_confidence_shape)[1]);
  } else {
    condval_37 = 0;
  }
  if (!((_store_mtp_info_confidence_is_null || (condval_37 == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_38;
  if ((_store_mtp_info_confidence_strides == NULL)) {
    condval_38 = 1;
  } else {
    condval_38 = ((int32_t)((int64_t*)_store_mtp_info_confidence_strides)[1]);
  }
  if (!((_store_mtp_info_confidence_is_null || (condval_38 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_39;
  if ((_store_mtp_info_confidence_strides == NULL)) {
    condval_39 = 1;
  } else {
    condval_39 = ((int32_t)((int64_t*)_store_mtp_info_confidence_strides)[0]);
  }
  if (!(((_store_mtp_info_confidence_is_null || (condval_39 == 3)) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_40;
  if (!_store_mtp_info_confidence_is_null) {
    condval_40 = (((DLTensor*)confidence_handle)[0].byte_offset);
  } else {
    condval_40 = (uint64_t)0;
  }
  if (!((_store_mtp_info_confidence_is_null || ((uint64_t)0 == condval_40)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_41;
  if (!_store_mtp_info_confidence_is_null) {
    condval_41 = (((DLTensor*)confidence_handle)[0].device.device_id);
  } else {
    condval_41 = 0;
  }
  if (!((_store_mtp_info_confidence_is_null || (condval_41 == (((DLTensor*)write_slots_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_42;
  if (!_store_mtp_info_confidence_is_null) {
    condval_42 = (((DLTensor*)confidence_handle)[0].device.device_type);
  } else {
    condval_42 = 0;
  }
  if (!((_store_mtp_info_confidence_is_null || (condval_42 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_store_mtp_info_confidence_is_null || (req_cnt == 0)) || !(confidence == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)token_ids_pool_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)token_ids_pool_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)token_ids_pool_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids_pool dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_43;
  if ((_store_mtp_info_token_ids_pool_strides == NULL)) {
    condval_43 = 1;
  } else {
    condval_43 = ((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_strides)[0]);
  }
  if (!(((condval_43 == 1) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)token_ids_pool_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids_pool byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)token_ids_pool_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_pool_handle)[0].device.device_id) == (((DLTensor*)write_slots_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids_pool device_id violates packed ABI constraint", (long long)((((DLTensor*)token_ids_pool_handle)[0].device.device_id)), (long long)((((DLTensor*)write_slots_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)token_ids_pool_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input token_ids_pool device_type mismatch, expected cuda", (long long)((((DLTensor*)token_ids_pool_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(token_ids_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input token_ids_pool data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)logprobs_pool_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)logprobs_pool_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)logprobs_pool_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_pool dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_shape)[0]) == ((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_shape)[0])), (long long)(((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_shape)[1]) == 1024))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_shape)[1])), (long long)(1024));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_44;
  if ((_store_mtp_info_logprobs_pool_strides == NULL)) {
    condval_44 = 1;
  } else {
    condval_44 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_strides)[1]);
  }
  if (!((condval_44 == 1))) {
    int32_t condval_45;
    if ((_store_mtp_info_logprobs_pool_strides == NULL)) {
      condval_45 = 1;
    } else {
      condval_45 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool strides[1] violates packed ABI constraint", (long long)(condval_45), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_46;
  if ((_store_mtp_info_logprobs_pool_strides == NULL)) {
    condval_46 = 1;
  } else {
    condval_46 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_pool_strides)[0]);
  }
  if (!(((condval_46 == 1024) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)logprobs_pool_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)logprobs_pool_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_pool_handle)[0].device.device_id) == (((DLTensor*)write_slots_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool device_id violates packed ABI constraint", (long long)((((DLTensor*)logprobs_pool_handle)[0].device.device_id)), (long long)((((DLTensor*)write_slots_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)logprobs_pool_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _store_mtp_info input logprobs_pool device_type mismatch, expected cuda", (long long)((((DLTensor*)logprobs_pool_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pool_rows == 0) || !(logprobs_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_pool data pointer is NULL");
    return -1;
  }
  uint8_t condval_47;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_47 = (((DLTensor*)logprobs_index_pool_handle)[0].dtype.code);
  } else {
    condval_47 = (uint8_t)0;
  }
  uint8_t condval_48;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_48 = (((DLTensor*)logprobs_index_pool_handle)[0].dtype.bits);
  } else {
    condval_48 = (uint8_t)32;
  }
  uint16_t condval_49;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_49 = (((DLTensor*)logprobs_index_pool_handle)[0].dtype.lanes);
  } else {
    condval_49 = (uint16_t)1;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (((condval_47 == (uint8_t)0) && (condval_48 == (uint8_t)32)) && (condval_49 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_50;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_50 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_pool_shape)[0]);
  } else {
    condval_50 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_shape)[0]) == condval_50)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_51;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_51 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_pool_shape)[1]);
  } else {
    condval_51 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (condval_51 == 1024)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_52;
  if ((_store_mtp_info_logprobs_index_pool_strides == NULL)) {
    condval_52 = 1;
  } else {
    condval_52 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_pool_strides)[1]);
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (condval_52 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_53;
  if ((_store_mtp_info_logprobs_index_pool_strides == NULL)) {
    condval_53 = 1;
  } else {
    condval_53 = ((int32_t)((int64_t*)_store_mtp_info_logprobs_index_pool_strides)[0]);
  }
  if (!(((_store_mtp_info_logprobs_index_pool_is_null || (condval_53 == 1024)) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_54;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_54 = (((DLTensor*)logprobs_index_pool_handle)[0].byte_offset);
  } else {
    condval_54 = (uint64_t)0;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || ((uint64_t)0 == condval_54)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_55;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_55 = (((DLTensor*)logprobs_index_pool_handle)[0].device.device_id);
  } else {
    condval_55 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (condval_55 == (((DLTensor*)write_slots_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_56;
  if (!_store_mtp_info_logprobs_index_pool_is_null) {
    condval_56 = (((DLTensor*)logprobs_index_pool_handle)[0].device.device_type);
  } else {
    condval_56 = 0;
  }
  if (!((_store_mtp_info_logprobs_index_pool_is_null || (condval_56 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_store_mtp_info_logprobs_index_pool_is_null || (pool_rows == 0)) || !(logprobs_index_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input logprobs_index_pool data pointer is NULL");
    return -1;
  }
  uint8_t condval_57;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_57 = (((DLTensor*)confidence_pool_handle)[0].dtype.code);
  } else {
    condval_57 = (uint8_t)2;
  }
  uint8_t condval_58;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_58 = (((DLTensor*)confidence_pool_handle)[0].dtype.bits);
  } else {
    condval_58 = (uint8_t)32;
  }
  uint16_t condval_59;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_59 = (((DLTensor*)confidence_pool_handle)[0].dtype.lanes);
  } else {
    condval_59 = (uint16_t)1;
  }
  if (!((_store_mtp_info_confidence_pool_is_null || (((condval_57 == (uint8_t)2) && (condval_58 == (uint8_t)32)) && (condval_59 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_60;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_60 = ((int32_t)((int64_t*)_store_mtp_info_confidence_pool_shape)[0]);
  } else {
    condval_60 = 0;
  }
  if (!((_store_mtp_info_confidence_pool_is_null || (((int32_t)((int64_t*)_store_mtp_info_token_ids_pool_shape)[0]) == condval_60)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_61;
  if ((_store_mtp_info_confidence_pool_strides == NULL)) {
    condval_61 = 1;
  } else {
    condval_61 = ((int32_t)((int64_t*)_store_mtp_info_confidence_pool_strides)[0]);
  }
  if (!(((_store_mtp_info_confidence_pool_is_null || (condval_61 == 1)) || (pool_rows == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_62;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_62 = (((DLTensor*)confidence_pool_handle)[0].byte_offset);
  } else {
    condval_62 = (uint64_t)0;
  }
  if (!((_store_mtp_info_confidence_pool_is_null || ((uint64_t)0 == condval_62)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_63;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_63 = (((DLTensor*)confidence_pool_handle)[0].device.device_id);
  } else {
    condval_63 = 0;
  }
  if (!((_store_mtp_info_confidence_pool_is_null || (condval_63 == (((DLTensor*)write_slots_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_64;
  if (!_store_mtp_info_confidence_pool_is_null) {
    condval_64 = (((DLTensor*)confidence_pool_handle)[0].device.device_type);
  } else {
    condval_64 = 0;
  }
  if (!((_store_mtp_info_confidence_pool_is_null || (condval_64 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_store_mtp_info_confidence_pool_is_null || (pool_rows == 0)) || !(confidence_pool == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _store_mtp_info input confidence_pool data pointer is NULL");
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
  if (logprobs == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = logprobs;
  if (logprobs_pool == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = logprobs_pool;
  if (token_ids == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = token_ids;
  if (token_ids_pool == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = token_ids_pool;
  if (write_slots == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = write_slots;
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)pool_rows);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)(req_cnt * 3));
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)256);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = (int64_t)0;
  if (_store_mtp_info_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_store_mtp_info_kernel", &_store_mtp_info_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_store_mtp_info_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__store_mtp_info(self, args, num_args, result);
}
