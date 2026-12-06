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
static void* _get_fused_dflash_get_input_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_fused_dflash_get_input(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__get_fused_dflash_get_input(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[20];
  void* stack_ffi_any = stack;
  if (!((num_args == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_get_fused_dflash_get_input: num_args should be 12", (long long)(num_args), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input: args pointer is NULL");
    return -1;
  }
  int32_t slot_mapping_swa_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((slot_mapping_swa_handle_type_index == 0) || (slot_mapping_swa_handle_type_index == 4)) || (slot_mapping_swa_handle_type_index == 7)) || (64 <= slot_mapping_swa_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input slot_mapping_swa expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((positions_handle_type_index == 0) || (positions_handle_type_index == 4)) || (positions_handle_type_index == 7)) || (64 <= positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions expected pointer or tensor handle");
    return -1;
  }
  int32_t ftp_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((ftp_handle_type_index == 0) || (ftp_handle_type_index == 4)) || (ftp_handle_type_index == 7)) || (64 <= ftp_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input ftp expected pointer or tensor handle");
    return -1;
  }
  int32_t last_valid_offset_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((last_valid_offset_handle_type_index == 0) || (last_valid_offset_handle_type_index == 4)) || (last_valid_offset_handle_type_index == 7)) || (64 <= last_valid_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input last_valid_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t newx_slot_mapping_out_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((newx_slot_mapping_out_handle_type_index == 0) || (newx_slot_mapping_out_handle_type_index == 4)) || (newx_slot_mapping_out_handle_type_index == 7)) || (64 <= newx_slot_mapping_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_out_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((positions_out_handle_type_index == 0) || (positions_out_handle_type_index == 4)) || (positions_out_handle_type_index == 7)) || (64 <= positions_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out expected pointer or tensor handle");
    return -1;
  }
  int32_t input_ids_out_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((input_ids_out_handle_type_index == 0) || (input_ids_out_handle_type_index == 4)) || (input_ids_out_handle_type_index == 7)) || (64 <= input_ids_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out expected pointer or tensor handle");
    return -1;
  }
  int32_t valid_token_mask_out_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((valid_token_mask_out_handle_type_index == 0) || (valid_token_mask_out_handle_type_index == 4)) || (valid_token_mask_out_handle_type_index == 7)) || (64 <= valid_token_mask_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out expected pointer or tensor handle");
    return -1;
  }
  int32_t gate_force_random_out_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((gate_force_random_out_handle_type_index == 0) || (gate_force_random_out_handle_type_index == 4)) || (gate_force_random_out_handle_type_index == 7)) || (64 <= gate_force_random_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_index_out_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((kv_index_out_handle_type_index == 0) || (kv_index_out_handle_type_index == 4)) || (kv_index_out_handle_type_index == 7)) || (64 <= kv_index_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input kv_index_out expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_len_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((kv_len_type_index == 1) || (kv_len_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input scalar kv_len expected integer");
    return -1;
  }
  int32_t window_size_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((window_size_type_index == 1) || (window_size_type_index == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input scalar window_size expected integer");
    return -1;
  }
  void* slot_mapping_swa_handle = ((slot_mapping_swa_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* positions_handle = ((positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* ftp_handle = ((ftp_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* last_valid_offset_handle = ((last_valid_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* newx_slot_mapping_out_handle = ((newx_slot_mapping_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* positions_out_handle = ((positions_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* input_ids_out_handle = ((input_ids_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* valid_token_mask_out_handle = ((valid_token_mask_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* gate_force_random_out_handle = ((gate_force_random_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* kv_index_out_handle = ((kv_index_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  int32_t kv_len = ((int32_t)(((TVMFFIAny*)args)[10].v_int64));
  int32_t window_size = ((int32_t)(((TVMFFIAny*)args)[11].v_int64));
  bool _get_fused_dflash_get_input_slot_mapping_swa_is_null = (slot_mapping_swa_handle == NULL);
  if (!(!_get_fused_dflash_get_input_slot_mapping_swa_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.slot_mapping_swa is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_positions_is_null = (positions_handle == NULL);
  if (!(!_get_fused_dflash_get_input_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_ftp_is_null = (ftp_handle == NULL);
  if (!(!_get_fused_dflash_get_input_ftp_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.ftp is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_last_valid_offset_is_null = (last_valid_offset_handle == NULL);
  if (!(!_get_fused_dflash_get_input_last_valid_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.last_valid_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_newx_slot_mapping_out_is_null = (newx_slot_mapping_out_handle == NULL);
  if (!(!_get_fused_dflash_get_input_newx_slot_mapping_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.newx_slot_mapping_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_positions_out_is_null = (positions_out_handle == NULL);
  if (!(!_get_fused_dflash_get_input_positions_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.positions_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_input_ids_out_is_null = (input_ids_out_handle == NULL);
  if (!(!_get_fused_dflash_get_input_input_ids_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.input_ids_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_valid_token_mask_out_is_null = (valid_token_mask_out_handle == NULL);
  bool _get_fused_dflash_get_input_gate_force_random_out_is_null = (gate_force_random_out_handle == NULL);
  bool _get_fused_dflash_get_input_kv_index_out_is_null = (kv_index_out_handle == NULL);
  if (!(!_get_fused_dflash_get_input_kv_index_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.kv_index_out is expected to have non-NULL pointer");
    return -1;
  }
  void* _get_fused_dflash_get_input_slot_mapping_swa_shape = (((DLTensor*)slot_mapping_swa_handle)[0].shape);
  void* _get_fused_dflash_get_input_positions_shape = (((DLTensor*)positions_handle)[0].shape);
  void* _get_fused_dflash_get_input_ftp_shape = (((DLTensor*)ftp_handle)[0].shape);
  void* _get_fused_dflash_get_input_last_valid_offset_shape = (((DLTensor*)last_valid_offset_handle)[0].shape);
  void* _get_fused_dflash_get_input_newx_slot_mapping_out_shape = (((DLTensor*)newx_slot_mapping_out_handle)[0].shape);
  void* _get_fused_dflash_get_input_positions_out_shape = (((DLTensor*)positions_out_handle)[0].shape);
  void* _get_fused_dflash_get_input_input_ids_out_shape = (((DLTensor*)input_ids_out_handle)[0].shape);
  void* condval;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval = (((DLTensor*)valid_token_mask_out_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _get_fused_dflash_get_input_valid_token_mask_out_shape = condval;
  void* condval_1;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_1 = (((DLTensor*)gate_force_random_out_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _get_fused_dflash_get_input_gate_force_random_out_shape = condval_1;
  void* _get_fused_dflash_get_input_kv_index_out_shape = (((DLTensor*)kv_index_out_handle)[0].shape);
  if (!(((((DLTensor*)slot_mapping_swa_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input slot_mapping_swa ndim mismatch, expected 1", (long long)((((DLTensor*)slot_mapping_swa_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _get_fused_dflash_get_input.slot_mapping_swa, _get_fused_dflash_get_input.positions");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_get_fused_dflash_get_input_slot_mapping_swa_shape)[0]);
  void* _get_fused_dflash_get_input_slot_mapping_swa_strides = (((DLTensor*)slot_mapping_swa_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id);
  void* slot_mapping_swa = (((DLTensor*)slot_mapping_swa_handle)[0].data);
  if (!(((((DLTensor*)positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions ndim mismatch, expected 1", (long long)((((DLTensor*)positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_positions_strides = (((DLTensor*)positions_handle)[0].strides);
  void* positions = (((DLTensor*)positions_handle)[0].data);
  if (!(((((DLTensor*)ftp_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input ftp ndim mismatch, expected 1", (long long)((((DLTensor*)ftp_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable real_cnt requires at least one non-null buffer among: _get_fused_dflash_get_input.ftp, _get_fused_dflash_get_input.last_valid_offset, _get_fused_dflash_get_input.newx_slot_mapping_out, _get_fused_dflash_get_input.positions_out, _get_fused_dflash_get_input.input_ids_out, _get_fused_dflash_get_input.valid_token_mask_out, _get_fused_dflash_get_input.gate_force_random_out");
    return -1;
  }
  int32_t real_cnt = ((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]);
  void* _get_fused_dflash_get_input_ftp_strides = (((DLTensor*)ftp_handle)[0].strides);
  void* ftp = (((DLTensor*)ftp_handle)[0].data);
  if (!(((((DLTensor*)last_valid_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input last_valid_offset ndim mismatch, expected 1", (long long)((((DLTensor*)last_valid_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_last_valid_offset_strides = (((DLTensor*)last_valid_offset_handle)[0].strides);
  void* last_valid_offset = (((DLTensor*)last_valid_offset_handle)[0].data);
  if (!(((((DLTensor*)newx_slot_mapping_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out ndim mismatch, expected 2", (long long)((((DLTensor*)newx_slot_mapping_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable dflash_block_size requires at least one non-null buffer among: _get_fused_dflash_get_input.newx_slot_mapping_out, _get_fused_dflash_get_input.positions_out, _get_fused_dflash_get_input.input_ids_out, _get_fused_dflash_get_input.valid_token_mask_out, _get_fused_dflash_get_input.gate_force_random_out");
    return -1;
  }
  int32_t dflash_block_size = ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]);
  void* _get_fused_dflash_get_input_newx_slot_mapping_out_strides = (((DLTensor*)newx_slot_mapping_out_handle)[0].strides);
  void* newx_slot_mapping_out = (((DLTensor*)newx_slot_mapping_out_handle)[0].data);
  if (!(((((DLTensor*)positions_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out ndim mismatch, expected 2", (long long)((((DLTensor*)positions_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_positions_out_strides = (((DLTensor*)positions_out_handle)[0].strides);
  void* positions_out = (((DLTensor*)positions_out_handle)[0].data);
  if (!(((((DLTensor*)input_ids_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out ndim mismatch, expected 2", (long long)((((DLTensor*)input_ids_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_input_ids_out_strides = (((DLTensor*)input_ids_out_handle)[0].strides);
  void* input_ids_out = (((DLTensor*)input_ids_out_handle)[0].data);
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || ((((DLTensor*)valid_token_mask_out_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out ndim mismatch, expected 2");
    return -1;
  }
  void* condval_2;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_2 = (((DLTensor*)valid_token_mask_out_handle)[0].strides);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _get_fused_dflash_get_input_valid_token_mask_out_strides = condval_2;
  void* condval_3;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_3 = (((DLTensor*)valid_token_mask_out_handle)[0].data);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* valid_token_mask_out = condval_3;
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || ((((DLTensor*)gate_force_random_out_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out ndim mismatch, expected 2");
    return -1;
  }
  void* condval_4;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_4 = (((DLTensor*)gate_force_random_out_handle)[0].strides);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* _get_fused_dflash_get_input_gate_force_random_out_strides = condval_4;
  void* condval_5;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_5 = (((DLTensor*)gate_force_random_out_handle)[0].data);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* gate_force_random_out = condval_5;
  if (!(((((DLTensor*)kv_index_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out ndim mismatch, expected 2", (long long)((((DLTensor*)kv_index_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t kv_index_out_shape0 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_shape)[0]);
  void* _get_fused_dflash_get_input_kv_index_out_strides = (((DLTensor*)kv_index_out_handle)[0].strides);
  void* kv_index_out = (((DLTensor*)kv_index_out_handle)[0].data);
  if (!(((((((DLTensor*)slot_mapping_swa_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)slot_mapping_swa_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)slot_mapping_swa_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input slot_mapping_swa dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_6;
  if ((_get_fused_dflash_get_input_slot_mapping_swa_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_slot_mapping_swa_strides)[0]);
  }
  if (!(((condval_6 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input slot_mapping_swa strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)slot_mapping_swa_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input slot_mapping_swa byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_swa_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input slot_mapping_swa device_type mismatch, expected cuda", (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(slot_mapping_swa == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input slot_mapping_swa data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_slot_mapping_swa_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_slot_mapping_swa_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_get_fused_dflash_get_input_positions_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_strides)[0]);
  }
  if (!(((condval_7 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions device_id violates packed ABI constraint", (long long)((((DLTensor*)positions_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions device_type mismatch, expected cuda", (long long)((((DLTensor*)positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)ftp_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)ftp_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)ftp_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input ftp dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_8;
  if ((_get_fused_dflash_get_input_ftp_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_strides)[0]);
  }
  if (!(((condval_8 == 1) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input ftp strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)ftp_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input ftp byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)ftp_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input ftp device_id violates packed ABI constraint", (long long)((((DLTensor*)ftp_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)ftp_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input ftp device_type mismatch, expected cuda", (long long)((((DLTensor*)ftp_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((real_cnt == 0) || !(ftp == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input ftp data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)last_valid_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)last_valid_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)last_valid_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_last_valid_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input last_valid_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_last_valid_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_get_fused_dflash_get_input_last_valid_offset_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_last_valid_offset_strides)[0]);
  }
  if (!(((condval_9 == 1) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)last_valid_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input last_valid_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)last_valid_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_valid_offset_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input last_valid_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)last_valid_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)last_valid_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input last_valid_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)last_valid_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((real_cnt == 0) || !(last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input last_valid_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)newx_slot_mapping_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)newx_slot_mapping_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)newx_slot_mapping_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_get_fused_dflash_get_input_newx_slot_mapping_out_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_strides)[1]);
  }
  if (!(((condval_10 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_11;
  if ((_get_fused_dflash_get_input_newx_slot_mapping_out_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_11) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)newx_slot_mapping_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)newx_slot_mapping_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)newx_slot_mapping_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out device_id violates packed ABI constraint", (long long)((((DLTensor*)newx_slot_mapping_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)newx_slot_mapping_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out device_type mismatch, expected cuda", (long long)((((DLTensor*)newx_slot_mapping_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((real_cnt == 0) || (dflash_block_size == 0)) || !(newx_slot_mapping_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)positions_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)positions_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)positions_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_get_fused_dflash_get_input_positions_out_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_strides)[1]);
  }
  if (!(((condval_12 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_13;
  if ((_get_fused_dflash_get_input_positions_out_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_13) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)positions_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)positions_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out device_id violates packed ABI constraint", (long long)((((DLTensor*)positions_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input positions_out device_type mismatch, expected cuda", (long long)((((DLTensor*)positions_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((real_cnt == 0) || (dflash_block_size == 0)) || !(positions_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)input_ids_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)input_ids_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)input_ids_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_get_fused_dflash_get_input_input_ids_out_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_strides)[1]);
  }
  if (!(((condval_14 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if ((_get_fused_dflash_get_input_input_ids_out_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_15) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)input_ids_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)input_ids_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_ids_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out device_id violates packed ABI constraint", (long long)((((DLTensor*)input_ids_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)input_ids_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input input_ids_out device_type mismatch, expected cuda", (long long)((((DLTensor*)input_ids_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((real_cnt == 0) || (dflash_block_size == 0)) || !(input_ids_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out data pointer is NULL");
    return -1;
  }
  uint8_t condval_16;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_16 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.code);
  } else {
    condval_16 = (uint8_t)6;
  }
  uint8_t condval_17;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_17 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_17 = (uint8_t)8;
  }
  uint16_t condval_18;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_18 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_18 = (uint16_t)1;
  }
  uint8_t condval_19;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_19 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.code);
  } else {
    condval_19 = (uint8_t)6;
  }
  uint8_t condval_20;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_20 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_20 = (uint8_t)8;
  }
  uint16_t condval_21;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_21 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_21 = (uint16_t)1;
  }
  uint8_t condval_22;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_22 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.code);
  } else {
    condval_22 = (uint8_t)6;
  }
  uint8_t condval_23;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_23 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_23 = (uint8_t)8;
  }
  uint16_t condval_24;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_24 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_24 = (uint16_t)1;
  }
  uint8_t condval_25;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_25 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.code);
  } else {
    condval_25 = (uint8_t)6;
  }
  uint8_t condval_26;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_26 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_26 = (uint8_t)8;
  }
  uint16_t condval_27;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_27 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_27 = (uint16_t)1;
  }
  uint8_t condval_28;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_28 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.code);
  } else {
    condval_28 = (uint8_t)6;
  }
  uint8_t condval_29;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_29 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_29 = (uint8_t)8;
  }
  uint16_t condval_30;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_30 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_30 = (uint16_t)1;
  }
  uint8_t condval_31;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_31 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits);
  } else {
    condval_31 = (uint8_t)8;
  }
  uint16_t condval_32;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_32 = (((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes);
  } else {
    condval_32 = (uint16_t)1;
  }
  if (!(((((((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (((condval_16 == (uint8_t)6) && (condval_17 == (uint8_t)8)) && (condval_18 == (uint16_t)1))) || (((condval_19 == (uint8_t)0) && (condval_20 == (uint8_t)8)) && (condval_21 == (uint16_t)1))) || (((condval_22 == (uint8_t)1) && (condval_23 == (uint8_t)8)) && (condval_24 == (uint16_t)1))) || (((condval_25 == (uint8_t)6) && (condval_26 == (uint8_t)8)) && (condval_27 == (uint16_t)1))) || (((condval_28 == (uint8_t)6) && (condval_29 == (uint8_t)1)) && (condval_30 == (uint16_t)1))) || ((condval_31 == (uint8_t)1) && (condval_32 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_33;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_33 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[0]);
  } else {
    condval_33 = 0;
  }
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == condval_33)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_34;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_34 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[1]);
  } else {
    condval_34 = 0;
  }
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_34)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_35;
  if ((_get_fused_dflash_get_input_valid_token_mask_out_strides == NULL)) {
    condval_35 = 1;
  } else {
    condval_35 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_strides)[1]);
  }
  if (!(((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (condval_35 == 1)) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_36;
  if ((_get_fused_dflash_get_input_valid_token_mask_out_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_strides)[0]);
  }
  if (!((((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_36)) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_37;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_37 = (((DLTensor*)valid_token_mask_out_handle)[0].byte_offset);
  } else {
    condval_37 = (uint64_t)0;
  }
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || ((uint64_t)0 == condval_37)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_38;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_38 = (((DLTensor*)valid_token_mask_out_handle)[0].device.device_id);
  } else {
    condval_38 = 0;
  }
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (condval_38 == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_39;
  if (!_get_fused_dflash_get_input_valid_token_mask_out_is_null) {
    condval_39 = (((DLTensor*)valid_token_mask_out_handle)[0].device.device_type);
  } else {
    condval_39 = 0;
  }
  if (!((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (condval_39 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out device_type mismatch, expected cuda");
    return -1;
  }
  if (!((((_get_fused_dflash_get_input_valid_token_mask_out_is_null || (real_cnt == 0)) || (dflash_block_size == 0)) || !(valid_token_mask_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out data pointer is NULL");
    return -1;
  }
  uint8_t condval_40;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_40 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.code);
  } else {
    condval_40 = (uint8_t)6;
  }
  uint8_t condval_41;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_41 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_41 = (uint8_t)8;
  }
  uint16_t condval_42;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_42 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_42 = (uint16_t)1;
  }
  uint8_t condval_43;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_43 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.code);
  } else {
    condval_43 = (uint8_t)6;
  }
  uint8_t condval_44;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_44 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_44 = (uint8_t)8;
  }
  uint16_t condval_45;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_45 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_45 = (uint16_t)1;
  }
  uint8_t condval_46;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_46 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.code);
  } else {
    condval_46 = (uint8_t)6;
  }
  uint8_t condval_47;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_47 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_47 = (uint8_t)8;
  }
  uint16_t condval_48;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_48 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_48 = (uint16_t)1;
  }
  uint8_t condval_49;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_49 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.code);
  } else {
    condval_49 = (uint8_t)6;
  }
  uint8_t condval_50;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_50 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_50 = (uint8_t)8;
  }
  uint16_t condval_51;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_51 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_51 = (uint16_t)1;
  }
  uint8_t condval_52;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_52 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.code);
  } else {
    condval_52 = (uint8_t)6;
  }
  uint8_t condval_53;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_53 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_53 = (uint8_t)8;
  }
  uint16_t condval_54;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_54 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_54 = (uint16_t)1;
  }
  uint8_t condval_55;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_55 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.bits);
  } else {
    condval_55 = (uint8_t)8;
  }
  uint16_t condval_56;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_56 = (((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes);
  } else {
    condval_56 = (uint16_t)1;
  }
  if (!(((((((_get_fused_dflash_get_input_gate_force_random_out_is_null || (((condval_40 == (uint8_t)6) && (condval_41 == (uint8_t)8)) && (condval_42 == (uint16_t)1))) || (((condval_43 == (uint8_t)0) && (condval_44 == (uint8_t)8)) && (condval_45 == (uint16_t)1))) || (((condval_46 == (uint8_t)1) && (condval_47 == (uint8_t)8)) && (condval_48 == (uint16_t)1))) || (((condval_49 == (uint8_t)6) && (condval_50 == (uint8_t)8)) && (condval_51 == (uint16_t)1))) || (((condval_52 == (uint8_t)6) && (condval_53 == (uint8_t)1)) && (condval_54 == (uint16_t)1))) || ((condval_55 == (uint8_t)1) && (condval_56 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out dtype mismatch, expected bool");
    return -1;
  }
  int32_t condval_57;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_57 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[0]);
  } else {
    condval_57 = 0;
  }
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == condval_57)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_58;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_58 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[1]);
  } else {
    condval_58 = 0;
  }
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_58)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_59;
  if ((_get_fused_dflash_get_input_gate_force_random_out_strides == NULL)) {
    condval_59 = 1;
  } else {
    condval_59 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_strides)[1]);
  }
  if (!(((_get_fused_dflash_get_input_gate_force_random_out_is_null || (condval_59 == 1)) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_60;
  if ((_get_fused_dflash_get_input_gate_force_random_out_strides == NULL)) {
    condval_60 = 1;
  } else {
    condval_60 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_strides)[0]);
  }
  if (!((((_get_fused_dflash_get_input_gate_force_random_out_is_null || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_60)) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_61;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_61 = (((DLTensor*)gate_force_random_out_handle)[0].byte_offset);
  } else {
    condval_61 = (uint64_t)0;
  }
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || ((uint64_t)0 == condval_61)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_62;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_62 = (((DLTensor*)gate_force_random_out_handle)[0].device.device_id);
  } else {
    condval_62 = 0;
  }
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || (condval_62 == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_63;
  if (!_get_fused_dflash_get_input_gate_force_random_out_is_null) {
    condval_63 = (((DLTensor*)gate_force_random_out_handle)[0].device.device_type);
  } else {
    condval_63 = 0;
  }
  if (!((_get_fused_dflash_get_input_gate_force_random_out_is_null || (condval_63 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out device_type mismatch, expected cuda");
    return -1;
  }
  if (!((((_get_fused_dflash_get_input_gate_force_random_out_is_null || (real_cnt == 0)) || (dflash_block_size == 0)) || !(gate_force_random_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_index_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input kv_index_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_shape)[1]) == 256))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_shape)[1])), (long long)(256));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_64;
  if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
    condval_64 = 1;
  } else {
    condval_64 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[1]);
  }
  if (!((condval_64 == 1))) {
    int32_t condval_65;
    if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
      condval_65 = 1;
    } else {
      condval_65 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out strides[1] violates packed ABI constraint", (long long)(condval_65), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_66;
  if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
    condval_66 = 1;
  } else {
    condval_66 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[0]);
  }
  if (!(((condval_66 == 256) || (kv_index_out_shape0 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input kv_index_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_index_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_index_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_index_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_index_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_index_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((kv_index_out_shape0 == 0) || !(kv_index_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input kv_index_out data pointer is NULL");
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
  if (input_ids_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = input_ids_out;
  if (kv_index_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = kv_index_out;
  if (last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = last_valid_offset;
  if (newx_slot_mapping_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = newx_slot_mapping_out;
  if (positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = positions;
  if (positions_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = positions_out;
  if (slot_mapping_swa == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = slot_mapping_swa;
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)dflash_block_size);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)kv_index_out_shape0);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)kv_len);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)real_cnt);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)window_size);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)real_cnt);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)dflash_block_size);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = (int64_t)0;
  if (_get_fused_dflash_get_input_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_get_fused_dflash_get_input_kernel", &_get_fused_dflash_get_input_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_get_fused_dflash_get_input_kernel_packed, (TVMFFIAny*) stack_ffi_any, 19, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__get_fused_dflash_get_input(self, args, num_args, result);
}
