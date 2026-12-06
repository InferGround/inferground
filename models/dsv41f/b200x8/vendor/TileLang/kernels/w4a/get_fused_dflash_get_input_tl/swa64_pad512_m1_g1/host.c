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
  TL_ALIGN(128) TVMFFIAny stack[22];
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
  if (!(!_get_fused_dflash_get_input_valid_token_mask_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.valid_token_mask_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _get_fused_dflash_get_input_gate_force_random_out_is_null = (gate_force_random_out_handle == NULL);
  if (!(!_get_fused_dflash_get_input_gate_force_random_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_get_fused_dflash_get_input.gate_force_random_out is expected to have non-NULL pointer");
    return -1;
  }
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
  void* _get_fused_dflash_get_input_valid_token_mask_out_shape = (((DLTensor*)valid_token_mask_out_handle)[0].shape);
  void* _get_fused_dflash_get_input_gate_force_random_out_shape = (((DLTensor*)gate_force_random_out_handle)[0].shape);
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
  if (!(((((DLTensor*)valid_token_mask_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out ndim mismatch, expected 2", (long long)((((DLTensor*)valid_token_mask_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_valid_token_mask_out_strides = (((DLTensor*)valid_token_mask_out_handle)[0].strides);
  void* valid_token_mask_out = (((DLTensor*)valid_token_mask_out_handle)[0].data);
  if (!(((((DLTensor*)gate_force_random_out_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out ndim mismatch, expected 2", (long long)((((DLTensor*)gate_force_random_out_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _get_fused_dflash_get_input_gate_force_random_out_strides = (((DLTensor*)gate_force_random_out_handle)[0].strides);
  void* gate_force_random_out = (((DLTensor*)gate_force_random_out_handle)[0].data);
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
  int32_t condval;
  if ((_get_fused_dflash_get_input_slot_mapping_swa_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_get_fused_dflash_get_input_slot_mapping_swa_strides)[0]);
  }
  if (!(((condval == 1) || (total_q == 1)))) {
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
  int32_t condval_1;
  if ((_get_fused_dflash_get_input_positions_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_strides)[0]);
  }
  if (!(((condval_1 == 1) || (total_q == 1)))) {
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
  int32_t condval_2;
  if ((_get_fused_dflash_get_input_ftp_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_strides)[0]);
  }
  if (!(((condval_2 == 1) || (real_cnt == 1)))) {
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
  int32_t condval_3;
  if ((_get_fused_dflash_get_input_last_valid_offset_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_last_valid_offset_strides)[0]);
  }
  if (!(((condval_3 == 1) || (real_cnt == 1)))) {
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
  int32_t condval_4;
  if ((_get_fused_dflash_get_input_newx_slot_mapping_out_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_strides)[1]);
  }
  if (!(((condval_4 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input newx_slot_mapping_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_5;
  if ((_get_fused_dflash_get_input_newx_slot_mapping_out_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_5) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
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
  int32_t condval_6;
  if ((_get_fused_dflash_get_input_positions_out_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_strides)[1]);
  }
  if (!(((condval_6 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input positions_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_7;
  if ((_get_fused_dflash_get_input_positions_out_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_positions_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_7) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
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
  int32_t condval_8;
  if ((_get_fused_dflash_get_input_input_ids_out_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_strides)[1]);
  }
  if (!(((condval_8 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input input_ids_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_9;
  if ((_get_fused_dflash_get_input_input_ids_out_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_input_ids_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_9) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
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
  if (!((((((((((((DLTensor*)valid_token_mask_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)valid_token_mask_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_out_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)valid_token_mask_out_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)valid_token_mask_out_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_get_fused_dflash_get_input_valid_token_mask_out_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_strides)[1]);
  }
  if (!(((condval_10 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_11;
  if ((_get_fused_dflash_get_input_valid_token_mask_out_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_valid_token_mask_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_11) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)valid_token_mask_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)valid_token_mask_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_token_mask_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out device_id violates packed ABI constraint", (long long)((((DLTensor*)valid_token_mask_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_token_mask_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input valid_token_mask_out device_type mismatch, expected cuda", (long long)((((DLTensor*)valid_token_mask_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((real_cnt == 0) || (dflash_block_size == 0)) || !(valid_token_mask_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input valid_token_mask_out data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)gate_force_random_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)gate_force_random_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_out_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_out_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)gate_force_random_out_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)gate_force_random_out_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_ftp_shape)[0])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[1])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1])), (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_shape)[1])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_get_fused_dflash_get_input_gate_force_random_out_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_strides)[1]);
  }
  if (!(((condval_12 == 1) || (dflash_block_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_13;
  if ((_get_fused_dflash_get_input_gate_force_random_out_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_gate_force_random_out_strides)[0]);
  }
  if (!((((((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == condval_13) || (((int32_t)((int64_t*)_get_fused_dflash_get_input_newx_slot_mapping_out_shape)[1]) == 0)) || (real_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)gate_force_random_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)gate_force_random_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gate_force_random_out_handle)[0].device.device_id) == (((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out device_id violates packed ABI constraint", (long long)((((DLTensor*)gate_force_random_out_handle)[0].device.device_id)), (long long)((((DLTensor*)slot_mapping_swa_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gate_force_random_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input gate_force_random_out device_type mismatch, expected cuda", (long long)((((DLTensor*)gate_force_random_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((real_cnt == 0) || (dflash_block_size == 0)) || !(gate_force_random_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input gate_force_random_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_index_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_index_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_index_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _get_fused_dflash_get_input input kv_index_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[1]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _get_fused_dflash_get_input input kv_index_out strides[1] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_get_fused_dflash_get_input_kv_index_out_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_get_fused_dflash_get_input_kv_index_out_strides)[0]);
  }
  if (!(((condval_16 == 512) || (kv_index_out_shape0 == 1)))) {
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
  if (gate_force_random_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = gate_force_random_out;
  if (input_ids_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = input_ids_out;
  if (kv_index_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = kv_index_out;
  if (last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = last_valid_offset;
  if (newx_slot_mapping_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = newx_slot_mapping_out;
  if (positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = positions;
  if (positions_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = positions_out;
  if (slot_mapping_swa == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = slot_mapping_swa;
  if (valid_token_mask_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = valid_token_mask_out;
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)dflash_block_size);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)kv_index_out_shape0);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)kv_len);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)real_cnt);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)window_size);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)real_cnt);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)dflash_block_size);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = (int64_t)0;
  if (_get_fused_dflash_get_input_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_get_fused_dflash_get_input_kernel", &_get_fused_dflash_get_input_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_get_fused_dflash_get_input_kernel_packed, (TVMFFIAny*) stack_ffi_any, 21, &result_2) != 0) {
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
