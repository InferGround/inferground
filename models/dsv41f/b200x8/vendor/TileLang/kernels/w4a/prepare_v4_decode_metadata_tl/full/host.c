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
static void* _prepare_v4_decode_metadata_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_v4_decode_metadata(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__prepare_v4_decode_metadata(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[32];
  void* stack_ffi_any = stack;
  if (!((num_args == 20))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_prepare_v4_decode_metadata: num_args should be 20", (long long)(num_args), (long long)(20));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata: args pointer is NULL");
    return -1;
  }
  int32_t seqlens_q_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((seqlens_q_handle_type_index == 0) || (seqlens_q_handle_type_index == 4)) || (seqlens_q_handle_type_index == 7)) || (64 <= seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t seqlens_k_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((seqlens_k_handle_type_index == 0) || (seqlens_k_handle_type_index == 4)) || (seqlens_k_handle_type_index == 7)) || (64 <= seqlens_k_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_k expected pointer or tensor handle");
    return -1;
  }
  int32_t cu_seqlens_q_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((cu_seqlens_q_handle_type_index == 0) || (cu_seqlens_q_handle_type_index == 4)) || (cu_seqlens_q_handle_type_index == 7)) || (64 <= cu_seqlens_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input cu_seqlens_q expected pointer or tensor handle");
    return -1;
  }
  int32_t block_tables_in_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((block_tables_in_handle_type_index == 0) || (block_tables_in_handle_type_index == 4)) || (block_tables_in_handle_type_index == 7)) || (64 <= block_tables_in_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_in expected pointer or tensor handle");
    return -1;
  }
  int32_t block_tables_offsets_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((block_tables_offsets_handle_type_index == 0) || (block_tables_offsets_handle_type_index == 4)) || (block_tables_offsets_handle_type_index == 7)) || (64 <= block_tables_offsets_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_offsets expected pointer or tensor handle");
    return -1;
  }
  int32_t state_block_idx_in_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((state_block_idx_in_handle_type_index == 0) || (state_block_idx_in_handle_type_index == 4)) || (state_block_idx_in_handle_type_index == 7)) || (64 <= state_block_idx_in_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_in expected pointer or tensor handle");
    return -1;
  }
  int32_t is_placeholder_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((is_placeholder_handle_type_index == 0) || (is_placeholder_handle_type_index == 4)) || (is_placeholder_handle_type_index == 7)) || (64 <= is_placeholder_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input is_placeholder expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((positions_handle_type_index == 0) || (positions_handle_type_index == 4)) || (positions_handle_type_index == 7)) || (64 <= positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions expected pointer or tensor handle");
    return -1;
  }
  int32_t valid_token_mask_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((valid_token_mask_handle_type_index == 0) || (valid_token_mask_handle_type_index == 4)) || (valid_token_mask_handle_type_index == 7)) || (64 <= valid_token_mask_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input valid_token_mask expected pointer or tensor handle");
    return -1;
  }
  int32_t gate_force_random_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((gate_force_random_handle_type_index == 0) || (gate_force_random_handle_type_index == 4)) || (gate_force_random_handle_type_index == 7)) || (64 <= gate_force_random_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input gate_force_random expected pointer or tensor handle");
    return -1;
  }
  int32_t fix_routing_mask_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((fix_routing_mask_handle_type_index == 0) || (fix_routing_mask_handle_type_index == 4)) || (fix_routing_mask_handle_type_index == 7)) || (64 <= fix_routing_mask_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input fix_routing_mask expected pointer or tensor handle");
    return -1;
  }
  int32_t context_lens_handle_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((((context_lens_handle_type_index == 0) || (context_lens_handle_type_index == 4)) || (context_lens_handle_type_index == 7)) || (64 <= context_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input context_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t klen_handle_type_index = (((TVMFFIAny*)args)[12].type_index);
  if (!(((((klen_handle_type_index == 0) || (klen_handle_type_index == 4)) || (klen_handle_type_index == 7)) || (64 <= klen_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input klen expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_ca_index_offset_len_handle_type_index = (((TVMFFIAny*)args)[13].type_index);
  if (!(((((kv_ca_index_offset_len_handle_type_index == 0) || (kv_ca_index_offset_len_handle_type_index == 4)) || (kv_ca_index_offset_len_handle_type_index == 7)) || (64 <= kv_ca_index_offset_len_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_swa_index_offset_len_handle_type_index = (((TVMFFIAny*)args)[14].type_index);
  if (!(((((kv_swa_index_offset_len_handle_type_index == 0) || (kv_swa_index_offset_len_handle_type_index == 4)) || (kv_swa_index_offset_len_handle_type_index == 7)) || (64 <= kv_swa_index_offset_len_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len expected pointer or tensor handle");
    return -1;
  }
  int32_t slot_mapping_store_swa_handle_type_index = (((TVMFFIAny*)args)[15].type_index);
  if (!(((((slot_mapping_store_swa_handle_type_index == 0) || (slot_mapping_store_swa_handle_type_index == 4)) || (slot_mapping_store_swa_handle_type_index == 7)) || (64 <= slot_mapping_store_swa_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa expected pointer or tensor handle");
    return -1;
  }
  int32_t query_indices_handle_type_index = (((TVMFFIAny*)args)[16].type_index);
  if (!(((((query_indices_handle_type_index == 0) || (query_indices_handle_type_index == 4)) || (query_indices_handle_type_index == 7)) || (64 <= query_indices_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input query_indices expected pointer or tensor handle");
    return -1;
  }
  int32_t state_block_idx_out_handle_type_index = (((TVMFFIAny*)args)[17].type_index);
  if (!(((((state_block_idx_out_handle_type_index == 0) || (state_block_idx_out_handle_type_index == 4)) || (state_block_idx_out_handle_type_index == 7)) || (64 <= state_block_idx_out_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_out expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_c_handle_type_index = (((TVMFFIAny*)args)[18].type_index);
  if (!(((((positions_c_handle_type_index == 0) || (positions_c_handle_type_index == 4)) || (positions_c_handle_type_index == 7)) || (64 <= positions_c_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions_c expected pointer or tensor handle");
    return -1;
  }
  int32_t slot_mapping_store_ca_handle_type_index = (((TVMFFIAny*)args)[19].type_index);
  if (!(((((slot_mapping_store_ca_handle_type_index == 0) || (slot_mapping_store_ca_handle_type_index == 4)) || (slot_mapping_store_ca_handle_type_index == 7)) || (64 <= slot_mapping_store_ca_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca expected pointer or tensor handle");
    return -1;
  }
  void* seqlens_q_handle = ((seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* seqlens_k_handle = ((seqlens_k_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* cu_seqlens_q_handle = ((cu_seqlens_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* block_tables_in_handle = ((block_tables_in_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* block_tables_offsets_handle = ((block_tables_offsets_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* state_block_idx_in_handle = ((state_block_idx_in_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* is_placeholder_handle = ((is_placeholder_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* positions_handle = ((positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* valid_token_mask_handle = ((valid_token_mask_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* gate_force_random_handle = ((gate_force_random_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* fix_routing_mask_handle = ((fix_routing_mask_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  void* context_lens_handle = ((context_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[11].v_ptr) + 24)) : (((TVMFFIAny*)args)[11].v_ptr));
  void* klen_handle = ((klen_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[12].v_ptr) + 24)) : (((TVMFFIAny*)args)[12].v_ptr));
  void* kv_ca_index_offset_len_handle = ((kv_ca_index_offset_len_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[13].v_ptr) + 24)) : (((TVMFFIAny*)args)[13].v_ptr));
  void* kv_swa_index_offset_len_handle = ((kv_swa_index_offset_len_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[14].v_ptr) + 24)) : (((TVMFFIAny*)args)[14].v_ptr));
  void* slot_mapping_store_swa_handle = ((slot_mapping_store_swa_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[15].v_ptr) + 24)) : (((TVMFFIAny*)args)[15].v_ptr));
  void* query_indices_handle = ((query_indices_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[16].v_ptr) + 24)) : (((TVMFFIAny*)args)[16].v_ptr));
  void* state_block_idx_out_handle = ((state_block_idx_out_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[17].v_ptr) + 24)) : (((TVMFFIAny*)args)[17].v_ptr));
  void* positions_c_handle = ((positions_c_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[18].v_ptr) + 24)) : (((TVMFFIAny*)args)[18].v_ptr));
  void* slot_mapping_store_ca_handle = ((slot_mapping_store_ca_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[19].v_ptr) + 24)) : (((TVMFFIAny*)args)[19].v_ptr));
  bool _prepare_v4_decode_metadata_seqlens_q_is_null = (seqlens_q_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_seqlens_k_is_null = (seqlens_k_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_seqlens_k_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.seqlens_k is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_cu_seqlens_q_is_null = (cu_seqlens_q_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_cu_seqlens_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.cu_seqlens_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_block_tables_in_is_null = (block_tables_in_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_block_tables_in_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.block_tables_in is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_block_tables_offsets_is_null = (block_tables_offsets_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_block_tables_offsets_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.block_tables_offsets is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_state_block_idx_in_is_null = (state_block_idx_in_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_state_block_idx_in_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.state_block_idx_in is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_is_placeholder_is_null = (is_placeholder_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_is_placeholder_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.is_placeholder is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_positions_is_null = (positions_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_valid_token_mask_is_null = (valid_token_mask_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_valid_token_mask_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.valid_token_mask is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_gate_force_random_is_null = (gate_force_random_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_gate_force_random_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.gate_force_random is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_fix_routing_mask_is_null = (fix_routing_mask_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_fix_routing_mask_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.fix_routing_mask is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_context_lens_is_null = (context_lens_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_context_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.context_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_klen_is_null = (klen_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_klen_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.klen is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_kv_ca_index_offset_len_is_null = (kv_ca_index_offset_len_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_kv_ca_index_offset_len_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.kv_ca_index_offset_len is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_kv_swa_index_offset_len_is_null = (kv_swa_index_offset_len_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_kv_swa_index_offset_len_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.kv_swa_index_offset_len is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_slot_mapping_store_swa_is_null = (slot_mapping_store_swa_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_slot_mapping_store_swa_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.slot_mapping_store_swa is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_query_indices_is_null = (query_indices_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_query_indices_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.query_indices is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_state_block_idx_out_is_null = (state_block_idx_out_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_state_block_idx_out_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.state_block_idx_out is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_positions_c_is_null = (positions_c_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_positions_c_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.positions_c is expected to have non-NULL pointer");
    return -1;
  }
  bool _prepare_v4_decode_metadata_slot_mapping_store_ca_is_null = (slot_mapping_store_ca_handle == NULL);
  if (!(!_prepare_v4_decode_metadata_slot_mapping_store_ca_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_prepare_v4_decode_metadata.slot_mapping_store_ca is expected to have non-NULL pointer");
    return -1;
  }
  void* _prepare_v4_decode_metadata_seqlens_q_shape = (((DLTensor*)seqlens_q_handle)[0].shape);
  void* _prepare_v4_decode_metadata_seqlens_k_shape = (((DLTensor*)seqlens_k_handle)[0].shape);
  void* _prepare_v4_decode_metadata_cu_seqlens_q_shape = (((DLTensor*)cu_seqlens_q_handle)[0].shape);
  void* _prepare_v4_decode_metadata_block_tables_in_shape = (((DLTensor*)block_tables_in_handle)[0].shape);
  void* _prepare_v4_decode_metadata_block_tables_offsets_shape = (((DLTensor*)block_tables_offsets_handle)[0].shape);
  void* _prepare_v4_decode_metadata_state_block_idx_in_shape = (((DLTensor*)state_block_idx_in_handle)[0].shape);
  void* _prepare_v4_decode_metadata_is_placeholder_shape = (((DLTensor*)is_placeholder_handle)[0].shape);
  void* _prepare_v4_decode_metadata_positions_shape = (((DLTensor*)positions_handle)[0].shape);
  void* _prepare_v4_decode_metadata_valid_token_mask_shape = (((DLTensor*)valid_token_mask_handle)[0].shape);
  void* _prepare_v4_decode_metadata_gate_force_random_shape = (((DLTensor*)gate_force_random_handle)[0].shape);
  void* _prepare_v4_decode_metadata_fix_routing_mask_shape = (((DLTensor*)fix_routing_mask_handle)[0].shape);
  void* _prepare_v4_decode_metadata_context_lens_shape = (((DLTensor*)context_lens_handle)[0].shape);
  void* _prepare_v4_decode_metadata_klen_shape = (((DLTensor*)klen_handle)[0].shape);
  void* _prepare_v4_decode_metadata_kv_ca_index_offset_len_shape = (((DLTensor*)kv_ca_index_offset_len_handle)[0].shape);
  void* _prepare_v4_decode_metadata_kv_swa_index_offset_len_shape = (((DLTensor*)kv_swa_index_offset_len_handle)[0].shape);
  void* _prepare_v4_decode_metadata_slot_mapping_store_swa_shape = (((DLTensor*)slot_mapping_store_swa_handle)[0].shape);
  void* _prepare_v4_decode_metadata_query_indices_shape = (((DLTensor*)query_indices_handle)[0].shape);
  void* _prepare_v4_decode_metadata_state_block_idx_out_shape = (((DLTensor*)state_block_idx_out_handle)[0].shape);
  void* _prepare_v4_decode_metadata_positions_c_shape = (((DLTensor*)positions_c_handle)[0].shape);
  void* _prepare_v4_decode_metadata_slot_mapping_store_ca_shape = (((DLTensor*)slot_mapping_store_ca_handle)[0].shape);
  if (!(((((DLTensor*)seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n_seq requires at least one non-null buffer among: _prepare_v4_decode_metadata.seqlens_q, _prepare_v4_decode_metadata.seqlens_k, _prepare_v4_decode_metadata.cu_seqlens_q, _prepare_v4_decode_metadata.state_block_idx_in, _prepare_v4_decode_metadata.is_placeholder");
    return -1;
  }
  int32_t n_seq = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0]);
  void* _prepare_v4_decode_metadata_seqlens_q_strides = (((DLTensor*)seqlens_q_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)seqlens_q_handle)[0].device.device_id);
  void* seqlens_q = (((DLTensor*)seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)seqlens_k_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_k ndim mismatch, expected 1", (long long)((((DLTensor*)seqlens_k_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_seqlens_k_strides = (((DLTensor*)seqlens_k_handle)[0].strides);
  void* seqlens_k = (((DLTensor*)seqlens_k_handle)[0].data);
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input cu_seqlens_q ndim mismatch, expected 1", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_cu_seqlens_q_strides = (((DLTensor*)cu_seqlens_q_handle)[0].strides);
  void* cu_seqlens_q = (((DLTensor*)cu_seqlens_q_handle)[0].data);
  if (!(((((DLTensor*)block_tables_in_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_in ndim mismatch, expected 1", (long long)((((DLTensor*)block_tables_in_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t total_blocks = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_block_tables_in_shape)[0]);
  void* _prepare_v4_decode_metadata_block_tables_in_strides = (((DLTensor*)block_tables_in_handle)[0].strides);
  void* block_tables_in = (((DLTensor*)block_tables_in_handle)[0].data);
  if (!(((((DLTensor*)block_tables_offsets_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_offsets ndim mismatch, expected 1", (long long)((((DLTensor*)block_tables_offsets_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_block_tables_offsets_strides = (((DLTensor*)block_tables_offsets_handle)[0].strides);
  void* block_tables_offsets = (((DLTensor*)block_tables_offsets_handle)[0].data);
  if (!(((((DLTensor*)state_block_idx_in_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_in ndim mismatch, expected 1", (long long)((((DLTensor*)state_block_idx_in_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_state_block_idx_in_strides = (((DLTensor*)state_block_idx_in_handle)[0].strides);
  void* state_block_idx_in = (((DLTensor*)state_block_idx_in_handle)[0].data);
  if (!(((((DLTensor*)is_placeholder_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input is_placeholder ndim mismatch, expected 1", (long long)((((DLTensor*)is_placeholder_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_is_placeholder_strides = (((DLTensor*)is_placeholder_handle)[0].strides);
  void* is_placeholder = (((DLTensor*)is_placeholder_handle)[0].data);
  if (!(((((DLTensor*)positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions ndim mismatch, expected 1", (long long)((((DLTensor*)positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _prepare_v4_decode_metadata.positions, _prepare_v4_decode_metadata.valid_token_mask, _prepare_v4_decode_metadata.gate_force_random, _prepare_v4_decode_metadata.fix_routing_mask, _prepare_v4_decode_metadata.context_lens, _prepare_v4_decode_metadata.kv_swa_index_offset_len, _prepare_v4_decode_metadata.slot_mapping_store_swa, _prepare_v4_decode_metadata.query_indices, _prepare_v4_decode_metadata.state_block_idx_out");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]);
  void* _prepare_v4_decode_metadata_positions_strides = (((DLTensor*)positions_handle)[0].strides);
  void* positions = (((DLTensor*)positions_handle)[0].data);
  if (!(((((DLTensor*)valid_token_mask_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input valid_token_mask ndim mismatch, expected 1", (long long)((((DLTensor*)valid_token_mask_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_valid_token_mask_strides = (((DLTensor*)valid_token_mask_handle)[0].strides);
  void* valid_token_mask = (((DLTensor*)valid_token_mask_handle)[0].data);
  if (!(((((DLTensor*)gate_force_random_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input gate_force_random ndim mismatch, expected 1", (long long)((((DLTensor*)gate_force_random_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_gate_force_random_strides = (((DLTensor*)gate_force_random_handle)[0].strides);
  void* gate_force_random = (((DLTensor*)gate_force_random_handle)[0].data);
  if (!(((((DLTensor*)fix_routing_mask_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input fix_routing_mask ndim mismatch, expected 1", (long long)((((DLTensor*)fix_routing_mask_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_fix_routing_mask_strides = (((DLTensor*)fix_routing_mask_handle)[0].strides);
  void* fix_routing_mask = (((DLTensor*)fix_routing_mask_handle)[0].data);
  if (!(((((DLTensor*)context_lens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input context_lens ndim mismatch, expected 1", (long long)((((DLTensor*)context_lens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_context_lens_strides = (((DLTensor*)context_lens_handle)[0].strides);
  void* context_lens = (((DLTensor*)context_lens_handle)[0].data);
  if (!(((((DLTensor*)klen_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input klen ndim mismatch, expected 2", (long long)((((DLTensor*)klen_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t klen_stride = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_shape)[1]);
  void* _prepare_v4_decode_metadata_klen_strides = (((DLTensor*)klen_handle)[0].strides);
  void* klen = (((DLTensor*)klen_handle)[0].data);
  if (!(((((DLTensor*)kv_ca_index_offset_len_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len ndim mismatch, expected 3", (long long)((((DLTensor*)kv_ca_index_offset_len_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t kv_ca_stride = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_shape)[1]);
  void* _prepare_v4_decode_metadata_kv_ca_index_offset_len_strides = (((DLTensor*)kv_ca_index_offset_len_handle)[0].strides);
  void* kv_ca_index_offset_len = (((DLTensor*)kv_ca_index_offset_len_handle)[0].data);
  if (!(((((DLTensor*)kv_swa_index_offset_len_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len ndim mismatch, expected 2", (long long)((((DLTensor*)kv_swa_index_offset_len_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_kv_swa_index_offset_len_strides = (((DLTensor*)kv_swa_index_offset_len_handle)[0].strides);
  void* kv_swa_index_offset_len = (((DLTensor*)kv_swa_index_offset_len_handle)[0].data);
  if (!(((((DLTensor*)slot_mapping_store_swa_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa ndim mismatch, expected 1", (long long)((((DLTensor*)slot_mapping_store_swa_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_slot_mapping_store_swa_strides = (((DLTensor*)slot_mapping_store_swa_handle)[0].strides);
  void* slot_mapping_store_swa = (((DLTensor*)slot_mapping_store_swa_handle)[0].data);
  if (!(((((DLTensor*)query_indices_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input query_indices ndim mismatch, expected 1", (long long)((((DLTensor*)query_indices_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_query_indices_strides = (((DLTensor*)query_indices_handle)[0].strides);
  void* query_indices = (((DLTensor*)query_indices_handle)[0].data);
  if (!(((((DLTensor*)state_block_idx_out_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_out ndim mismatch, expected 1", (long long)((((DLTensor*)state_block_idx_out_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _prepare_v4_decode_metadata_state_block_idx_out_strides = (((DLTensor*)state_block_idx_out_handle)[0].strides);
  void* state_block_idx_out = (((DLTensor*)state_block_idx_out_handle)[0].data);
  if (!(((((DLTensor*)positions_c_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions_c ndim mismatch, expected 2", (long long)((((DLTensor*)positions_c_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t pos_ca_stride = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_shape)[1]);
  void* _prepare_v4_decode_metadata_positions_c_strides = (((DLTensor*)positions_c_handle)[0].strides);
  void* positions_c = (((DLTensor*)positions_c_handle)[0].data);
  if (!(((((DLTensor*)slot_mapping_store_ca_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca ndim mismatch, expected 2", (long long)((((DLTensor*)slot_mapping_store_ca_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t slot_ca_stride = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_shape)[1]);
  void* _prepare_v4_decode_metadata_slot_mapping_store_ca_strides = (((DLTensor*)slot_mapping_store_ca_handle)[0].strides);
  void* slot_mapping_store_ca = (((DLTensor*)slot_mapping_store_ca_handle)[0].data);
  if (!(((((((DLTensor*)seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval;
  if ((_prepare_v4_decode_metadata_seqlens_q_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_strides)[0]);
  }
  if (!(((condval == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seqlens_k_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)seqlens_k_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)seqlens_k_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_k dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_k_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_k shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_k_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_prepare_v4_decode_metadata_seqlens_k_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_k_strides)[0]);
  }
  if (!(((condval_1 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_k strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seqlens_k_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_k byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seqlens_k_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_k_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_k device_id violates packed ABI constraint", (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seqlens_k_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input seqlens_k device_type mismatch, expected cuda", (long long)((((DLTensor*)seqlens_k_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(seqlens_k == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input seqlens_k data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cu_seqlens_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cu_seqlens_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input cu_seqlens_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_cu_seqlens_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input cu_seqlens_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_cu_seqlens_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_prepare_v4_decode_metadata_cu_seqlens_q_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_cu_seqlens_q_strides)[0]);
  }
  if (!(((condval_2 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input cu_seqlens_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input cu_seqlens_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cu_seqlens_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input cu_seqlens_q device_id violates packed ABI constraint", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input cu_seqlens_q device_type mismatch, expected cuda", (long long)((((DLTensor*)cu_seqlens_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(cu_seqlens_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input cu_seqlens_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)block_tables_in_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)block_tables_in_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)block_tables_in_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_in dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_3;
  if ((_prepare_v4_decode_metadata_block_tables_in_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_block_tables_in_strides)[0]);
  }
  if (!(((condval_3 == 1) || (total_blocks == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_in strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)block_tables_in_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_in byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)block_tables_in_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_in_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_in device_id violates packed ABI constraint", (long long)((((DLTensor*)block_tables_in_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_in_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_in device_type mismatch, expected cuda", (long long)((((DLTensor*)block_tables_in_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_blocks == 0) || !(block_tables_in == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_in data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)block_tables_offsets_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)block_tables_offsets_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)block_tables_offsets_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_offsets dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_block_tables_offsets_shape)[0]) == (n_seq + 1)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_offsets shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_block_tables_offsets_shape)[0])), (long long)((n_seq + 1)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_prepare_v4_decode_metadata_block_tables_offsets_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_block_tables_offsets_strides)[0]);
  }
  if (!(((condval_4 == 1) || (n_seq == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_offsets strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)block_tables_offsets_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_offsets byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)block_tables_offsets_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_offsets_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_offsets device_id violates packed ABI constraint", (long long)((((DLTensor*)block_tables_offsets_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)block_tables_offsets_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input block_tables_offsets device_type mismatch, expected cuda", (long long)((((DLTensor*)block_tables_offsets_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == -1) || !(block_tables_offsets == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input block_tables_offsets data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)state_block_idx_in_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)state_block_idx_in_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)state_block_idx_in_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_in dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_in_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_in shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_in_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_prepare_v4_decode_metadata_state_block_idx_in_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_in_strides)[0]);
  }
  if (!(((condval_5 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_in strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_block_idx_in_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_in byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_block_idx_in_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_in_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_in device_id violates packed ABI constraint", (long long)((((DLTensor*)state_block_idx_in_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_in_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_in device_type mismatch, expected cuda", (long long)((((DLTensor*)state_block_idx_in_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(state_block_idx_in == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_in data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)is_placeholder_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)is_placeholder_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_placeholder_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_placeholder_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)is_placeholder_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)is_placeholder_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)is_placeholder_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input is_placeholder dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_is_placeholder_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input is_placeholder shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_seqlens_q_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_is_placeholder_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_prepare_v4_decode_metadata_is_placeholder_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_is_placeholder_strides)[0]);
  }
  if (!(((condval_6 == 1) || (n_seq == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input is_placeholder strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)is_placeholder_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input is_placeholder byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)is_placeholder_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_placeholder_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input is_placeholder device_id violates packed ABI constraint", (long long)((((DLTensor*)is_placeholder_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)is_placeholder_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input is_placeholder device_type mismatch, expected cuda", (long long)((((DLTensor*)is_placeholder_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n_seq == 0) || !(is_placeholder == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input is_placeholder data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_7;
  if ((_prepare_v4_decode_metadata_positions_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_strides)[0]);
  }
  if (!(((condval_7 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions device_id violates packed ABI constraint", (long long)((((DLTensor*)positions_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions device_type mismatch, expected cuda", (long long)((((DLTensor*)positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)valid_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)valid_token_mask_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)valid_token_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)valid_token_mask_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)valid_token_mask_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input valid_token_mask dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_valid_token_mask_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input valid_token_mask shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_valid_token_mask_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_prepare_v4_decode_metadata_valid_token_mask_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_valid_token_mask_strides)[0]);
  }
  if (!(((condval_8 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input valid_token_mask strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)valid_token_mask_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input valid_token_mask byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)valid_token_mask_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_token_mask_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input valid_token_mask device_id violates packed ABI constraint", (long long)((((DLTensor*)valid_token_mask_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)valid_token_mask_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input valid_token_mask device_type mismatch, expected cuda", (long long)((((DLTensor*)valid_token_mask_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(valid_token_mask == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input valid_token_mask data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)gate_force_random_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)gate_force_random_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)gate_force_random_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)gate_force_random_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)gate_force_random_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input gate_force_random dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_gate_force_random_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input gate_force_random shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_gate_force_random_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_prepare_v4_decode_metadata_gate_force_random_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_gate_force_random_strides)[0]);
  }
  if (!(((condval_9 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input gate_force_random strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)gate_force_random_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input gate_force_random byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)gate_force_random_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gate_force_random_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input gate_force_random device_id violates packed ABI constraint", (long long)((((DLTensor*)gate_force_random_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)gate_force_random_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input gate_force_random device_type mismatch, expected cuda", (long long)((((DLTensor*)gate_force_random_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(gate_force_random == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input gate_force_random data pointer is NULL");
    return -1;
  }
  if (!((((((((((((DLTensor*)fix_routing_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1)) || ((((((DLTensor*)fix_routing_mask_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)fix_routing_mask_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)fix_routing_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || ((((((DLTensor*)fix_routing_mask_handle)[0].dtype.code) == (uint8_t)6) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)1)) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1))) || (((((DLTensor*)fix_routing_mask_handle)[0].dtype.bits) == (uint8_t)1) && ((((DLTensor*)fix_routing_mask_handle)[0].dtype.lanes) == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input fix_routing_mask dtype mismatch, expected bool");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_fix_routing_mask_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input fix_routing_mask shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_fix_routing_mask_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_prepare_v4_decode_metadata_fix_routing_mask_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_fix_routing_mask_strides)[0]);
  }
  if (!(((condval_10 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input fix_routing_mask strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)fix_routing_mask_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input fix_routing_mask byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)fix_routing_mask_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)fix_routing_mask_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input fix_routing_mask device_id violates packed ABI constraint", (long long)((((DLTensor*)fix_routing_mask_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)fix_routing_mask_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input fix_routing_mask device_type mismatch, expected cuda", (long long)((((DLTensor*)fix_routing_mask_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(fix_routing_mask == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input fix_routing_mask data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)context_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)context_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)context_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input context_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_context_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input context_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_context_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_prepare_v4_decode_metadata_context_lens_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_context_lens_strides)[0]);
  }
  if (!(((condval_11 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input context_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)context_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input context_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)context_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input context_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)context_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input context_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)context_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(context_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input context_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)klen_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)klen_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)klen_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input klen dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_shape)[0]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input klen shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_shape)[0])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_prepare_v4_decode_metadata_klen_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_strides)[1]);
  }
  if (!(((condval_12 == 1) || (klen_stride == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input klen strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_13;
  if ((_prepare_v4_decode_metadata_klen_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_shape)[1]) == condval_13) || (((int32_t)((int64_t*)_prepare_v4_decode_metadata_klen_shape)[1]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input klen strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)klen_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input klen byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)klen_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)klen_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input klen device_id violates packed ABI constraint", (long long)((((DLTensor*)klen_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)klen_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input klen device_type mismatch, expected cuda", (long long)((((DLTensor*)klen_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((klen_stride == 0) || !(klen == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input klen data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_ca_index_offset_len_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_ca_index_offset_len_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_ca_index_offset_len_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_shape)[0]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_shape)[0])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_shape)[2]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_shape)[2])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides)[2]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len strides[2] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_ca_index_offset_len_strides)[1]);
  }
  if (!(((condval_16 == 2) || (kv_ca_stride == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_ca_index_offset_len_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_ca_index_offset_len_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_offset_len_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_ca_index_offset_len_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_ca_index_offset_len_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_ca_index_offset_len_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((kv_ca_stride == 0) || !(kv_ca_index_offset_len == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_ca_index_offset_len data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_swa_index_offset_len_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)kv_swa_index_offset_len_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)kv_swa_index_offset_len_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_shape)[1]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_shape)[1])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides)[1]);
  }
  if (!((condval_17 == 1))) {
    int32_t condval_18;
    if ((_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides == NULL)) {
      condval_18 = 1;
    } else {
      condval_18 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len strides[1] violates packed ABI constraint", (long long)(condval_18), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_kv_swa_index_offset_len_strides)[0]);
  }
  if (!(((condval_19 == 2) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_swa_index_offset_len_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_swa_index_offset_len_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_swa_index_offset_len_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_swa_index_offset_len_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_swa_index_offset_len_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_swa_index_offset_len_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_swa_index_offset_len == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input kv_swa_index_offset_len data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)slot_mapping_store_swa_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)slot_mapping_store_swa_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)slot_mapping_store_swa_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_swa_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_swa_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((_prepare_v4_decode_metadata_slot_mapping_store_swa_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_swa_strides)[0]);
  }
  if (!(((condval_20 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)slot_mapping_store_swa_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)slot_mapping_store_swa_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_store_swa_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa device_id violates packed ABI constraint", (long long)((((DLTensor*)slot_mapping_store_swa_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_store_swa_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa device_type mismatch, expected cuda", (long long)((((DLTensor*)slot_mapping_store_swa_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(slot_mapping_store_swa == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_swa data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)query_indices_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)query_indices_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)query_indices_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input query_indices dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_query_indices_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input query_indices shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_query_indices_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_prepare_v4_decode_metadata_query_indices_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_query_indices_strides)[0]);
  }
  if (!(((condval_21 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input query_indices strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)query_indices_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input query_indices byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)query_indices_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)query_indices_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input query_indices device_id violates packed ABI constraint", (long long)((((DLTensor*)query_indices_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)query_indices_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input query_indices device_type mismatch, expected cuda", (long long)((((DLTensor*)query_indices_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(query_indices == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input query_indices data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)state_block_idx_out_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)state_block_idx_out_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)state_block_idx_out_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_out dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0]) == ((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_out_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_out shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_out_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((_prepare_v4_decode_metadata_state_block_idx_out_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_state_block_idx_out_strides)[0]);
  }
  if (!(((condval_22 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_out strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_block_idx_out_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_out byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_block_idx_out_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_out_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_out device_id violates packed ABI constraint", (long long)((((DLTensor*)state_block_idx_out_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_out_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input state_block_idx_out device_type mismatch, expected cuda", (long long)((((DLTensor*)state_block_idx_out_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(state_block_idx_out == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input state_block_idx_out data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)positions_c_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)positions_c_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)positions_c_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions_c dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_shape)[0]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions_c shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_shape)[0])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_23;
  if ((_prepare_v4_decode_metadata_positions_c_strides == NULL)) {
    condval_23 = 1;
  } else {
    condval_23 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_strides)[1]);
  }
  if (!(((condval_23 == 1) || (pos_ca_stride == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions_c strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_24;
  if ((_prepare_v4_decode_metadata_positions_c_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_shape)[1]) == condval_24) || (((int32_t)((int64_t*)_prepare_v4_decode_metadata_positions_c_shape)[1]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions_c strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)positions_c_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions_c byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)positions_c_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_c_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions_c device_id violates packed ABI constraint", (long long)((((DLTensor*)positions_c_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_c_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input positions_c device_type mismatch, expected cuda", (long long)((((DLTensor*)positions_c_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((pos_ca_stride == 0) || !(positions_c == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input positions_c data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)slot_mapping_store_ca_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)slot_mapping_store_ca_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)slot_mapping_store_ca_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_shape)[0]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_shape)[0])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_25;
  if ((_prepare_v4_decode_metadata_slot_mapping_store_ca_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_strides)[1]);
  }
  if (!(((condval_25 == 1) || (slot_ca_stride == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_26;
  if ((_prepare_v4_decode_metadata_slot_mapping_store_ca_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_strides)[0]);
  }
  if (!(((((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_shape)[1]) == condval_26) || (((int32_t)((int64_t*)_prepare_v4_decode_metadata_slot_mapping_store_ca_shape)[1]) == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)slot_mapping_store_ca_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)slot_mapping_store_ca_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_store_ca_handle)[0].device.device_id) == (((DLTensor*)seqlens_q_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca device_id violates packed ABI constraint", (long long)((((DLTensor*)slot_mapping_store_ca_handle)[0].device.device_id)), (long long)((((DLTensor*)seqlens_q_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_store_ca_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca device_type mismatch, expected cuda", (long long)((((DLTensor*)slot_mapping_store_ca_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((slot_ca_stride == 0) || !(slot_mapping_store_ca == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _prepare_v4_decode_metadata input slot_mapping_store_ca data pointer is NULL");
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
  if (block_tables_in == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = block_tables_in;
  if (block_tables_offsets == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = block_tables_offsets;
  if (context_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = context_lens;
  if (cu_seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = cu_seqlens_q;
  if (fix_routing_mask == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = fix_routing_mask;
  if (gate_force_random == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = gate_force_random;
  if (is_placeholder == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = is_placeholder;
  if (klen == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = klen;
  if (kv_ca_index_offset_len == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = kv_ca_index_offset_len;
  if (kv_swa_index_offset_len == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = kv_swa_index_offset_len;
  if (positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_ptr) = positions;
  if (positions_c == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_ptr) = positions_c;
  if (query_indices == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_ptr) = query_indices;
  if (seqlens_k == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_ptr) = seqlens_k;
  if (seqlens_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_ptr) = seqlens_q;
  if (slot_mapping_store_ca == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_ptr) = slot_mapping_store_ca;
  if (slot_mapping_store_swa == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_ptr) = slot_mapping_store_swa;
  if (state_block_idx_in == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_ptr) = state_block_idx_in;
  if (state_block_idx_out == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_ptr) = state_block_idx_out;
  if (valid_token_mask == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_ptr) = valid_token_mask;
  (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = ((int64_t)klen_stride);
  (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = ((int64_t)kv_ca_stride);
  (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[22].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_int64) = ((int64_t)n_seq);
  (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[23].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_int64) = ((int64_t)pos_ca_stride);
  (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[24].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_int64) = ((int64_t)slot_ca_stride);
  (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[25].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_int64) = ((int64_t)total_blocks);
  (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[26].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[27].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[27].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[27].v_int64) = ((int64_t)n_seq);
  (((TVMFFIAny*)stack_ffi_any)[28].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[28].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[28].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[29].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[29].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[29].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[30].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[30].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[30].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[31].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[31].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[31].v_int64) = (int64_t)0;
  if (_prepare_v4_decode_metadata_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_prepare_v4_decode_metadata_kernel", &_prepare_v4_decode_metadata_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_prepare_v4_decode_metadata_kernel_packed, (TVMFFIAny*) stack_ffi_any, 31, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__prepare_v4_decode_metadata(self, args, num_args, result);
}
