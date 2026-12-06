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
static void* _copy_dflash_decode_input_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__copy_dflash_decode_input(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__copy_dflash_decode_input(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[35];
  void* stack_ffi_any = stack;
  if (!((num_args == 27))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_copy_dflash_decode_input: num_args should be 27", (long long)(num_args), (long long)(27));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input: args pointer is NULL");
    return -1;
  }
  int32_t src_first_token_positions_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((src_first_token_positions_handle_type_index == 0) || (src_first_token_positions_handle_type_index == 4)) || (src_first_token_positions_handle_type_index == 7)) || (64 <= src_first_token_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_first_token_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t src_last_valid_offset_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((src_last_valid_offset_handle_type_index == 0) || (src_last_valid_offset_handle_type_index == 4)) || (src_last_valid_offset_handle_type_index == 7)) || (64 <= src_last_valid_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t src_golden_tokens_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((src_golden_tokens_handle_type_index == 0) || (src_golden_tokens_handle_type_index == 4)) || (src_golden_tokens_handle_type_index == 7)) || (64 <= src_golden_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t src_sample_positions_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((src_sample_positions_handle_type_index == 0) || (src_sample_positions_handle_type_index == 4)) || (src_sample_positions_handle_type_index == 7)) || (64 <= src_sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t src_temperatures_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((src_temperatures_handle_type_index == 0) || (src_temperatures_handle_type_index == 4)) || (src_temperatures_handle_type_index == 7)) || (64 <= src_temperatures_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures expected pointer or tensor handle");
    return -1;
  }
  int32_t src_top_ps_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((src_top_ps_handle_type_index == 0) || (src_top_ps_handle_type_index == 4)) || (src_top_ps_handle_type_index == 7)) || (64 <= src_top_ps_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps expected pointer or tensor handle");
    return -1;
  }
  int32_t src_top_ks_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((src_top_ks_handle_type_index == 0) || (src_top_ks_handle_type_index == 4)) || (src_top_ks_handle_type_index == 7)) || (64 <= src_top_ks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks expected pointer or tensor handle");
    return -1;
  }
  int32_t src_seq_seeds_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((src_seq_seeds_handle_type_index == 0) || (src_seq_seeds_handle_type_index == 4)) || (src_seq_seeds_handle_type_index == 7)) || (64 <= src_seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t src_mtp_info_write_slots_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((src_mtp_info_write_slots_handle_type_index == 0) || (src_mtp_info_write_slots_handle_type_index == 4)) || (src_mtp_info_write_slots_handle_type_index == 7)) || (64 <= src_mtp_info_write_slots_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_first_token_positions_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((padding_first_token_positions_handle_type_index == 0) || (padding_first_token_positions_handle_type_index == 4)) || (padding_first_token_positions_handle_type_index == 7)) || (64 <= padding_first_token_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_first_token_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_last_valid_offset_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((padding_last_valid_offset_handle_type_index == 0) || (padding_last_valid_offset_handle_type_index == 4)) || (padding_last_valid_offset_handle_type_index == 7)) || (64 <= padding_last_valid_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_golden_tokens_handle_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((((padding_golden_tokens_handle_type_index == 0) || (padding_golden_tokens_handle_type_index == 4)) || (padding_golden_tokens_handle_type_index == 7)) || (64 <= padding_golden_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_sample_positions_handle_type_index = (((TVMFFIAny*)args)[12].type_index);
  if (!(((((padding_sample_positions_handle_type_index == 0) || (padding_sample_positions_handle_type_index == 4)) || (padding_sample_positions_handle_type_index == 7)) || (64 <= padding_sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_temperatures_handle_type_index = (((TVMFFIAny*)args)[13].type_index);
  if (!(((((padding_temperatures_handle_type_index == 0) || (padding_temperatures_handle_type_index == 4)) || (padding_temperatures_handle_type_index == 7)) || (64 <= padding_temperatures_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_top_ps_handle_type_index = (((TVMFFIAny*)args)[14].type_index);
  if (!(((((padding_top_ps_handle_type_index == 0) || (padding_top_ps_handle_type_index == 4)) || (padding_top_ps_handle_type_index == 7)) || (64 <= padding_top_ps_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_top_ks_handle_type_index = (((TVMFFIAny*)args)[15].type_index);
  if (!(((((padding_top_ks_handle_type_index == 0) || (padding_top_ks_handle_type_index == 4)) || (padding_top_ks_handle_type_index == 7)) || (64 <= padding_top_ks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_seq_seeds_handle_type_index = (((TVMFFIAny*)args)[16].type_index);
  if (!(((((padding_seq_seeds_handle_type_index == 0) || (padding_seq_seeds_handle_type_index == 4)) || (padding_seq_seeds_handle_type_index == 7)) || (64 <= padding_seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t padding_mtp_info_write_slots_handle_type_index = (((TVMFFIAny*)args)[17].type_index);
  if (!(((((padding_mtp_info_write_slots_handle_type_index == 0) || (padding_mtp_info_write_slots_handle_type_index == 4)) || (padding_mtp_info_write_slots_handle_type_index == 7)) || (64 <= padding_mtp_info_write_slots_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_first_token_positions_handle_type_index = (((TVMFFIAny*)args)[18].type_index);
  if (!(((((dst_first_token_positions_handle_type_index == 0) || (dst_first_token_positions_handle_type_index == 4)) || (dst_first_token_positions_handle_type_index == 7)) || (64 <= dst_first_token_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_first_token_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_last_valid_offset_handle_type_index = (((TVMFFIAny*)args)[19].type_index);
  if (!(((((dst_last_valid_offset_handle_type_index == 0) || (dst_last_valid_offset_handle_type_index == 4)) || (dst_last_valid_offset_handle_type_index == 7)) || (64 <= dst_last_valid_offset_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_golden_tokens_handle_type_index = (((TVMFFIAny*)args)[20].type_index);
  if (!(((((dst_golden_tokens_handle_type_index == 0) || (dst_golden_tokens_handle_type_index == 4)) || (dst_golden_tokens_handle_type_index == 7)) || (64 <= dst_golden_tokens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_sample_positions_handle_type_index = (((TVMFFIAny*)args)[21].type_index);
  if (!(((((dst_sample_positions_handle_type_index == 0) || (dst_sample_positions_handle_type_index == 4)) || (dst_sample_positions_handle_type_index == 7)) || (64 <= dst_sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_temperatures_handle_type_index = (((TVMFFIAny*)args)[22].type_index);
  if (!(((((dst_temperatures_handle_type_index == 0) || (dst_temperatures_handle_type_index == 4)) || (dst_temperatures_handle_type_index == 7)) || (64 <= dst_temperatures_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_top_ps_handle_type_index = (((TVMFFIAny*)args)[23].type_index);
  if (!(((((dst_top_ps_handle_type_index == 0) || (dst_top_ps_handle_type_index == 4)) || (dst_top_ps_handle_type_index == 7)) || (64 <= dst_top_ps_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_top_ks_handle_type_index = (((TVMFFIAny*)args)[24].type_index);
  if (!(((((dst_top_ks_handle_type_index == 0) || (dst_top_ks_handle_type_index == 4)) || (dst_top_ks_handle_type_index == 7)) || (64 <= dst_top_ks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_seq_seeds_handle_type_index = (((TVMFFIAny*)args)[25].type_index);
  if (!(((((dst_seq_seeds_handle_type_index == 0) || (dst_seq_seeds_handle_type_index == 4)) || (dst_seq_seeds_handle_type_index == 7)) || (64 <= dst_seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t dst_mtp_info_write_slots_handle_type_index = (((TVMFFIAny*)args)[26].type_index);
  if (!(((((dst_mtp_info_write_slots_handle_type_index == 0) || (dst_mtp_info_write_slots_handle_type_index == 4)) || (dst_mtp_info_write_slots_handle_type_index == 7)) || (64 <= dst_mtp_info_write_slots_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots expected pointer or tensor handle");
    return -1;
  }
  void* src_first_token_positions_handle = ((src_first_token_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* src_last_valid_offset_handle = ((src_last_valid_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* src_golden_tokens_handle = ((src_golden_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* src_sample_positions_handle = ((src_sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* src_temperatures_handle = ((src_temperatures_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* src_top_ps_handle = ((src_top_ps_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* src_top_ks_handle = ((src_top_ks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* src_seq_seeds_handle = ((src_seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* src_mtp_info_write_slots_handle = ((src_mtp_info_write_slots_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* padding_first_token_positions_handle = ((padding_first_token_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* padding_last_valid_offset_handle = ((padding_last_valid_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  void* padding_golden_tokens_handle = ((padding_golden_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[11].v_ptr) + 24)) : (((TVMFFIAny*)args)[11].v_ptr));
  void* padding_sample_positions_handle = ((padding_sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[12].v_ptr) + 24)) : (((TVMFFIAny*)args)[12].v_ptr));
  void* padding_temperatures_handle = ((padding_temperatures_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[13].v_ptr) + 24)) : (((TVMFFIAny*)args)[13].v_ptr));
  void* padding_top_ps_handle = ((padding_top_ps_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[14].v_ptr) + 24)) : (((TVMFFIAny*)args)[14].v_ptr));
  void* padding_top_ks_handle = ((padding_top_ks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[15].v_ptr) + 24)) : (((TVMFFIAny*)args)[15].v_ptr));
  void* padding_seq_seeds_handle = ((padding_seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[16].v_ptr) + 24)) : (((TVMFFIAny*)args)[16].v_ptr));
  void* padding_mtp_info_write_slots_handle = ((padding_mtp_info_write_slots_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[17].v_ptr) + 24)) : (((TVMFFIAny*)args)[17].v_ptr));
  void* dst_first_token_positions_handle = ((dst_first_token_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[18].v_ptr) + 24)) : (((TVMFFIAny*)args)[18].v_ptr));
  void* dst_last_valid_offset_handle = ((dst_last_valid_offset_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[19].v_ptr) + 24)) : (((TVMFFIAny*)args)[19].v_ptr));
  void* dst_golden_tokens_handle = ((dst_golden_tokens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[20].v_ptr) + 24)) : (((TVMFFIAny*)args)[20].v_ptr));
  void* dst_sample_positions_handle = ((dst_sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[21].v_ptr) + 24)) : (((TVMFFIAny*)args)[21].v_ptr));
  void* dst_temperatures_handle = ((dst_temperatures_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[22].v_ptr) + 24)) : (((TVMFFIAny*)args)[22].v_ptr));
  void* dst_top_ps_handle = ((dst_top_ps_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[23].v_ptr) + 24)) : (((TVMFFIAny*)args)[23].v_ptr));
  void* dst_top_ks_handle = ((dst_top_ks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[24].v_ptr) + 24)) : (((TVMFFIAny*)args)[24].v_ptr));
  void* dst_seq_seeds_handle = ((dst_seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[25].v_ptr) + 24)) : (((TVMFFIAny*)args)[25].v_ptr));
  void* dst_mtp_info_write_slots_handle = ((dst_mtp_info_write_slots_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[26].v_ptr) + 24)) : (((TVMFFIAny*)args)[26].v_ptr));
  bool _copy_dflash_decode_input_src_first_token_positions_is_null = (src_first_token_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_first_token_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_first_token_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_last_valid_offset_is_null = (src_last_valid_offset_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_last_valid_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_last_valid_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_golden_tokens_is_null = (src_golden_tokens_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_golden_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_golden_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_sample_positions_is_null = (src_sample_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_temperatures_is_null = (src_temperatures_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_temperatures_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_temperatures is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_top_ps_is_null = (src_top_ps_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_top_ps_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_top_ps is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_top_ks_is_null = (src_top_ks_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_top_ks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_top_ks is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_seq_seeds_is_null = (src_seq_seeds_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_src_mtp_info_write_slots_is_null = (src_mtp_info_write_slots_handle == NULL);
  if (!(!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.src_mtp_info_write_slots is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_first_token_positions_is_null = (padding_first_token_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_first_token_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_first_token_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_last_valid_offset_is_null = (padding_last_valid_offset_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_last_valid_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_last_valid_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_golden_tokens_is_null = (padding_golden_tokens_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_golden_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_golden_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_sample_positions_is_null = (padding_sample_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_temperatures_is_null = (padding_temperatures_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_temperatures_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_temperatures is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_top_ps_is_null = (padding_top_ps_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_top_ps_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_top_ps is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_top_ks_is_null = (padding_top_ks_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_top_ks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_top_ks is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_seq_seeds_is_null = (padding_seq_seeds_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_mtp_info_write_slots_is_null = (padding_mtp_info_write_slots_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_mtp_info_write_slots is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_first_token_positions_is_null = (dst_first_token_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_first_token_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_first_token_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_last_valid_offset_is_null = (dst_last_valid_offset_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_last_valid_offset_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_last_valid_offset is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_golden_tokens_is_null = (dst_golden_tokens_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_golden_tokens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_golden_tokens is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_sample_positions_is_null = (dst_sample_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_temperatures_is_null = (dst_temperatures_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_temperatures_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_temperatures is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_top_ps_is_null = (dst_top_ps_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_top_ps_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_top_ps is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_top_ks_is_null = (dst_top_ks_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_top_ks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_top_ks is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_seq_seeds_is_null = (dst_seq_seeds_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_mtp_info_write_slots_is_null = (dst_mtp_info_write_slots_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_mtp_info_write_slots is expected to have non-NULL pointer");
    return -1;
  }
  void* _copy_dflash_decode_input_src_first_token_positions_shape = (((DLTensor*)src_first_token_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_src_last_valid_offset_shape = (((DLTensor*)src_last_valid_offset_handle)[0].shape);
  void* _copy_dflash_decode_input_src_golden_tokens_shape = (((DLTensor*)src_golden_tokens_handle)[0].shape);
  void* _copy_dflash_decode_input_src_sample_positions_shape = (((DLTensor*)src_sample_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_src_temperatures_shape = (((DLTensor*)src_temperatures_handle)[0].shape);
  void* _copy_dflash_decode_input_src_top_ps_shape = (((DLTensor*)src_top_ps_handle)[0].shape);
  void* _copy_dflash_decode_input_src_top_ks_shape = (((DLTensor*)src_top_ks_handle)[0].shape);
  void* _copy_dflash_decode_input_src_seq_seeds_shape = (((DLTensor*)src_seq_seeds_handle)[0].shape);
  void* _copy_dflash_decode_input_src_mtp_info_write_slots_shape = (((DLTensor*)src_mtp_info_write_slots_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_first_token_positions_shape = (((DLTensor*)padding_first_token_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_last_valid_offset_shape = (((DLTensor*)padding_last_valid_offset_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_golden_tokens_shape = (((DLTensor*)padding_golden_tokens_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_sample_positions_shape = (((DLTensor*)padding_sample_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_temperatures_shape = (((DLTensor*)padding_temperatures_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_top_ps_shape = (((DLTensor*)padding_top_ps_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_top_ks_shape = (((DLTensor*)padding_top_ks_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_seq_seeds_shape = (((DLTensor*)padding_seq_seeds_handle)[0].shape);
  void* _copy_dflash_decode_input_padding_mtp_info_write_slots_shape = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_first_token_positions_shape = (((DLTensor*)dst_first_token_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_last_valid_offset_shape = (((DLTensor*)dst_last_valid_offset_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_golden_tokens_shape = (((DLTensor*)dst_golden_tokens_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_sample_positions_shape = (((DLTensor*)dst_sample_positions_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_temperatures_shape = (((DLTensor*)dst_temperatures_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_top_ps_shape = (((DLTensor*)dst_top_ps_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_top_ks_shape = (((DLTensor*)dst_top_ks_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_seq_seeds_shape = (((DLTensor*)dst_seq_seeds_handle)[0].shape);
  void* _copy_dflash_decode_input_dst_mtp_info_write_slots_shape = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].shape);
  if (!(((((DLTensor*)src_first_token_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_first_token_positions ndim mismatch, expected 1", (long long)((((DLTensor*)src_first_token_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable src_req_cnt requires at least one non-null buffer among: _copy_dflash_decode_input.src_first_token_positions, _copy_dflash_decode_input.src_last_valid_offset, _copy_dflash_decode_input.src_golden_tokens, _copy_dflash_decode_input.src_sample_positions, _copy_dflash_decode_input.src_temperatures, _copy_dflash_decode_input.src_top_ps, _copy_dflash_decode_input.src_top_ks, _copy_dflash_decode_input.src_seq_seeds, _copy_dflash_decode_input.src_mtp_info_write_slots");
    return -1;
  }
  int32_t src_req_cnt = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]);
  void* _copy_dflash_decode_input_src_first_token_positions_strides = (((DLTensor*)src_first_token_positions_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)src_first_token_positions_handle)[0].device.device_id);
  void* src_first_token_positions = (((DLTensor*)src_first_token_positions_handle)[0].data);
  if (!(((((DLTensor*)src_last_valid_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_last_valid_offset ndim mismatch, expected 1", (long long)((((DLTensor*)src_last_valid_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_last_valid_offset_strides = (((DLTensor*)src_last_valid_offset_handle)[0].strides);
  void* src_last_valid_offset = (((DLTensor*)src_last_valid_offset_handle)[0].data);
  if (!(((((DLTensor*)src_golden_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_golden_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)src_golden_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_golden_tokens_strides = (((DLTensor*)src_golden_tokens_handle)[0].strides);
  void* src_golden_tokens = (((DLTensor*)src_golden_tokens_handle)[0].data);
  if (!(((((DLTensor*)src_sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)src_sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_sample_positions_strides = (((DLTensor*)src_sample_positions_handle)[0].strides);
  void* src_sample_positions = (((DLTensor*)src_sample_positions_handle)[0].data);
  if (!(((((DLTensor*)src_temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)src_temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_temperatures_strides = (((DLTensor*)src_temperatures_handle)[0].strides);
  void* src_temperatures = (((DLTensor*)src_temperatures_handle)[0].data);
  if (!(((((DLTensor*)src_top_ps_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ps ndim mismatch, expected 1", (long long)((((DLTensor*)src_top_ps_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_top_ps_strides = (((DLTensor*)src_top_ps_handle)[0].strides);
  void* src_top_ps = (((DLTensor*)src_top_ps_handle)[0].data);
  if (!(((((DLTensor*)src_top_ks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ks ndim mismatch, expected 1", (long long)((((DLTensor*)src_top_ks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_top_ks_strides = (((DLTensor*)src_top_ks_handle)[0].strides);
  void* src_top_ks = (((DLTensor*)src_top_ks_handle)[0].data);
  if (!(((((DLTensor*)src_seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)src_seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_seq_seeds_strides = (((DLTensor*)src_seq_seeds_handle)[0].strides);
  void* src_seq_seeds = (((DLTensor*)src_seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)src_mtp_info_write_slots_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots ndim mismatch, expected 1", (long long)((((DLTensor*)src_mtp_info_write_slots_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_src_mtp_info_write_slots_strides = (((DLTensor*)src_mtp_info_write_slots_handle)[0].strides);
  void* src_mtp_info_write_slots = (((DLTensor*)src_mtp_info_write_slots_handle)[0].data);
  if (!(((((DLTensor*)padding_first_token_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_first_token_positions ndim mismatch, expected 1", (long long)((((DLTensor*)padding_first_token_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable padding_req_cnt requires at least one non-null buffer among: _copy_dflash_decode_input.padding_first_token_positions, _copy_dflash_decode_input.padding_last_valid_offset, _copy_dflash_decode_input.padding_golden_tokens, _copy_dflash_decode_input.padding_sample_positions, _copy_dflash_decode_input.padding_temperatures, _copy_dflash_decode_input.padding_top_ps, _copy_dflash_decode_input.padding_top_ks, _copy_dflash_decode_input.padding_seq_seeds, _copy_dflash_decode_input.padding_mtp_info_write_slots");
    return -1;
  }
  int32_t padding_req_cnt = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]);
  void* _copy_dflash_decode_input_padding_first_token_positions_strides = (((DLTensor*)padding_first_token_positions_handle)[0].strides);
  void* padding_first_token_positions = (((DLTensor*)padding_first_token_positions_handle)[0].data);
  if (!(((((DLTensor*)padding_last_valid_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_last_valid_offset ndim mismatch, expected 1", (long long)((((DLTensor*)padding_last_valid_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_last_valid_offset_strides = (((DLTensor*)padding_last_valid_offset_handle)[0].strides);
  void* padding_last_valid_offset = (((DLTensor*)padding_last_valid_offset_handle)[0].data);
  if (!(((((DLTensor*)padding_golden_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_golden_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)padding_golden_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_golden_tokens_strides = (((DLTensor*)padding_golden_tokens_handle)[0].strides);
  void* padding_golden_tokens = (((DLTensor*)padding_golden_tokens_handle)[0].data);
  if (!(((((DLTensor*)padding_sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)padding_sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_sample_positions_strides = (((DLTensor*)padding_sample_positions_handle)[0].strides);
  void* padding_sample_positions = (((DLTensor*)padding_sample_positions_handle)[0].data);
  if (!(((((DLTensor*)padding_temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)padding_temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_temperatures_strides = (((DLTensor*)padding_temperatures_handle)[0].strides);
  void* padding_temperatures = (((DLTensor*)padding_temperatures_handle)[0].data);
  if (!(((((DLTensor*)padding_top_ps_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ps ndim mismatch, expected 1", (long long)((((DLTensor*)padding_top_ps_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_top_ps_strides = (((DLTensor*)padding_top_ps_handle)[0].strides);
  void* padding_top_ps = (((DLTensor*)padding_top_ps_handle)[0].data);
  if (!(((((DLTensor*)padding_top_ks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ks ndim mismatch, expected 1", (long long)((((DLTensor*)padding_top_ks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_top_ks_strides = (((DLTensor*)padding_top_ks_handle)[0].strides);
  void* padding_top_ks = (((DLTensor*)padding_top_ks_handle)[0].data);
  if (!(((((DLTensor*)padding_seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)padding_seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_seq_seeds_strides = (((DLTensor*)padding_seq_seeds_handle)[0].strides);
  void* padding_seq_seeds = (((DLTensor*)padding_seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)padding_mtp_info_write_slots_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots ndim mismatch, expected 1", (long long)((((DLTensor*)padding_mtp_info_write_slots_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_padding_mtp_info_write_slots_strides = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].strides);
  void* padding_mtp_info_write_slots = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].data);
  if (!(((((DLTensor*)dst_first_token_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_first_token_positions ndim mismatch, expected 1", (long long)((((DLTensor*)dst_first_token_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable dst_req_cnt requires at least one non-null buffer among: _copy_dflash_decode_input.dst_first_token_positions, _copy_dflash_decode_input.dst_last_valid_offset, _copy_dflash_decode_input.dst_golden_tokens, _copy_dflash_decode_input.dst_sample_positions, _copy_dflash_decode_input.dst_temperatures, _copy_dflash_decode_input.dst_top_ps, _copy_dflash_decode_input.dst_top_ks, _copy_dflash_decode_input.dst_seq_seeds, _copy_dflash_decode_input.dst_mtp_info_write_slots");
    return -1;
  }
  int32_t dst_req_cnt = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]);
  void* _copy_dflash_decode_input_dst_first_token_positions_strides = (((DLTensor*)dst_first_token_positions_handle)[0].strides);
  void* dst_first_token_positions = (((DLTensor*)dst_first_token_positions_handle)[0].data);
  if (!(((((DLTensor*)dst_last_valid_offset_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_last_valid_offset ndim mismatch, expected 1", (long long)((((DLTensor*)dst_last_valid_offset_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_last_valid_offset_strides = (((DLTensor*)dst_last_valid_offset_handle)[0].strides);
  void* dst_last_valid_offset = (((DLTensor*)dst_last_valid_offset_handle)[0].data);
  if (!(((((DLTensor*)dst_golden_tokens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_golden_tokens ndim mismatch, expected 1", (long long)((((DLTensor*)dst_golden_tokens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_golden_tokens_strides = (((DLTensor*)dst_golden_tokens_handle)[0].strides);
  void* dst_golden_tokens = (((DLTensor*)dst_golden_tokens_handle)[0].data);
  if (!(((((DLTensor*)dst_sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)dst_sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_sample_positions_strides = (((DLTensor*)dst_sample_positions_handle)[0].strides);
  void* dst_sample_positions = (((DLTensor*)dst_sample_positions_handle)[0].data);
  if (!(((((DLTensor*)dst_temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)dst_temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_temperatures_strides = (((DLTensor*)dst_temperatures_handle)[0].strides);
  void* dst_temperatures = (((DLTensor*)dst_temperatures_handle)[0].data);
  if (!(((((DLTensor*)dst_top_ps_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ps ndim mismatch, expected 1", (long long)((((DLTensor*)dst_top_ps_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_top_ps_strides = (((DLTensor*)dst_top_ps_handle)[0].strides);
  void* dst_top_ps = (((DLTensor*)dst_top_ps_handle)[0].data);
  if (!(((((DLTensor*)dst_top_ks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ks ndim mismatch, expected 1", (long long)((((DLTensor*)dst_top_ks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_top_ks_strides = (((DLTensor*)dst_top_ks_handle)[0].strides);
  void* dst_top_ks = (((DLTensor*)dst_top_ks_handle)[0].data);
  if (!(((((DLTensor*)dst_seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)dst_seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_seq_seeds_strides = (((DLTensor*)dst_seq_seeds_handle)[0].strides);
  void* dst_seq_seeds = (((DLTensor*)dst_seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)dst_mtp_info_write_slots_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots ndim mismatch, expected 1", (long long)((((DLTensor*)dst_mtp_info_write_slots_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _copy_dflash_decode_input_dst_mtp_info_write_slots_strides = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].strides);
  void* dst_mtp_info_write_slots = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].data);
  if (!(((((((DLTensor*)src_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval;
  if ((_copy_dflash_decode_input_src_first_token_positions_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_strides)[0]);
  }
  if (!(((condval == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_first_token_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_first_token_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_first_token_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_first_token_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_first_token_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_first_token_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_first_token_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_first_token_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_last_valid_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_last_valid_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_last_valid_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_last_valid_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_last_valid_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_last_valid_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_copy_dflash_decode_input_src_last_valid_offset_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_last_valid_offset_strides)[0]);
  }
  if (!(((condval_1 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_last_valid_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_last_valid_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_last_valid_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_last_valid_offset_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_last_valid_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)src_last_valid_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_last_valid_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_last_valid_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)src_last_valid_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_golden_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_golden_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_golden_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_golden_tokens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_golden_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_golden_tokens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_copy_dflash_decode_input_src_golden_tokens_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_golden_tokens_strides)[0]);
  }
  if (!(((condval_2 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_golden_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_golden_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_golden_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_golden_tokens_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_golden_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)src_golden_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_golden_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_golden_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)src_golden_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_copy_dflash_decode_input_src_sample_positions_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_sample_positions_strides)[0]);
  }
  if (!(((condval_3 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_sample_positions_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)src_sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)src_sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_temperatures_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)src_temperatures_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_temperatures_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_temperatures_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_temperatures shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_temperatures_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_copy_dflash_decode_input_src_temperatures_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_temperatures_strides)[0]);
  }
  if (!(((condval_4 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_temperatures_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_temperatures byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_temperatures_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_temperatures_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_temperatures device_id violates packed ABI constraint", (long long)((((DLTensor*)src_temperatures_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_temperatures_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_temperatures device_type mismatch, expected cuda", (long long)((((DLTensor*)src_temperatures_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_top_ps_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)src_top_ps_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_top_ps_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ps_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ps shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ps_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_copy_dflash_decode_input_src_top_ps_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ps_strides)[0]);
  }
  if (!(((condval_5 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_top_ps_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ps byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_top_ps_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_top_ps_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ps device_id violates packed ABI constraint", (long long)((((DLTensor*)src_top_ps_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_top_ps_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ps device_type mismatch, expected cuda", (long long)((((DLTensor*)src_top_ps_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_top_ks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_top_ks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_top_ks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ks_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ks_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_copy_dflash_decode_input_src_top_ks_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ks_strides)[0]);
  }
  if (!(((condval_6 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_top_ks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_top_ks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_top_ks_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ks device_id violates packed ABI constraint", (long long)((((DLTensor*)src_top_ks_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_top_ks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_top_ks device_type mismatch, expected cuda", (long long)((((DLTensor*)src_top_ks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)src_seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)src_seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_copy_dflash_decode_input_src_seq_seeds_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_seq_seeds_strides)[0]);
  }
  if (!(((condval_7 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_seq_seeds_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)src_seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)src_seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_src_mtp_info_write_slots_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_src_mtp_info_write_slots_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_copy_dflash_decode_input_src_mtp_info_write_slots_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_mtp_info_write_slots_strides)[0]);
  }
  if (!(((condval_8 == 1) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)src_mtp_info_write_slots_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)src_mtp_info_write_slots_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots device_id violates packed ABI constraint", (long long)((((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots device_type mismatch, expected cuda", (long long)((((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((src_req_cnt == 0) || !(src_mtp_info_write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_9;
  if ((_copy_dflash_decode_input_padding_first_token_positions_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_strides)[0]);
  }
  if (!(((condval_9 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_first_token_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_first_token_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_first_token_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_first_token_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_first_token_positions_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_first_token_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_first_token_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_first_token_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_first_token_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_first_token_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_first_token_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_first_token_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_last_valid_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_last_valid_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_last_valid_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_last_valid_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_last_valid_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_last_valid_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_copy_dflash_decode_input_padding_last_valid_offset_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_last_valid_offset_strides)[0]);
  }
  if (!(((condval_10 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_last_valid_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_last_valid_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_last_valid_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_last_valid_offset_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_last_valid_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_last_valid_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_last_valid_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_last_valid_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_last_valid_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_golden_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_golden_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_golden_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_golden_tokens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_golden_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_golden_tokens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_copy_dflash_decode_input_padding_golden_tokens_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_golden_tokens_strides)[0]);
  }
  if (!(((condval_11 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_golden_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_golden_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_golden_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_golden_tokens_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_golden_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_golden_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_golden_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_golden_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_golden_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_copy_dflash_decode_input_padding_sample_positions_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_sample_positions_strides)[0]);
  }
  if (!(((condval_12 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_sample_positions_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_temperatures_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)padding_temperatures_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_temperatures_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_temperatures_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_temperatures shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_temperatures_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_copy_dflash_decode_input_padding_temperatures_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_temperatures_strides)[0]);
  }
  if (!(((condval_13 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_temperatures_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_temperatures byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_temperatures_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_temperatures_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_temperatures device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_temperatures_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_temperatures_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_temperatures device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_temperatures_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_top_ps_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)padding_top_ps_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_top_ps_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ps_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ps shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ps_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_copy_dflash_decode_input_padding_top_ps_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ps_strides)[0]);
  }
  if (!(((condval_14 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_top_ps_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ps byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_top_ps_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_top_ps_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ps device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_top_ps_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_top_ps_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ps device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_top_ps_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_top_ks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_top_ks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_top_ks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ks_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ks_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_15;
  if ((_copy_dflash_decode_input_padding_top_ks_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ks_strides)[0]);
  }
  if (!(((condval_15 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_top_ks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_top_ks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_top_ks_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ks device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_top_ks_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_top_ks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_top_ks device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_top_ks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)padding_seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)padding_seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_copy_dflash_decode_input_padding_seq_seeds_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_seq_seeds_strides)[0]);
  }
  if (!(((condval_16 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_seq_seeds_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_mtp_info_write_slots_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_padding_mtp_info_write_slots_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((_copy_dflash_decode_input_padding_mtp_info_write_slots_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_mtp_info_write_slots_strides)[0]);
  }
  if (!(((condval_17 == 1) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)padding_mtp_info_write_slots_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)padding_mtp_info_write_slots_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots device_id violates packed ABI constraint", (long long)((((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots device_type mismatch, expected cuda", (long long)((((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((padding_req_cnt == 0) || !(padding_mtp_info_write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_18;
  if ((_copy_dflash_decode_input_dst_first_token_positions_strides == NULL)) {
    condval_18 = 1;
  } else {
    condval_18 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_strides)[0]);
  }
  if (!(((condval_18 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_first_token_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_first_token_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_first_token_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_first_token_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_first_token_positions_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_first_token_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_first_token_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_first_token_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_first_token_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_first_token_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_first_token_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_first_token_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_last_valid_offset_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_last_valid_offset_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_last_valid_offset_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_last_valid_offset_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_last_valid_offset shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_last_valid_offset_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((_copy_dflash_decode_input_dst_last_valid_offset_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_last_valid_offset_strides)[0]);
  }
  if (!(((condval_19 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_last_valid_offset_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_last_valid_offset byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_last_valid_offset_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_last_valid_offset_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_last_valid_offset device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_last_valid_offset_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_last_valid_offset_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_last_valid_offset device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_last_valid_offset_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_golden_tokens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_golden_tokens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_golden_tokens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_golden_tokens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_golden_tokens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_golden_tokens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((_copy_dflash_decode_input_dst_golden_tokens_strides == NULL)) {
    condval_20 = 1;
  } else {
    condval_20 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_golden_tokens_strides)[0]);
  }
  if (!(((condval_20 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_golden_tokens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_golden_tokens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_golden_tokens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_golden_tokens_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_golden_tokens device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_golden_tokens_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_golden_tokens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_golden_tokens device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_golden_tokens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_copy_dflash_decode_input_dst_sample_positions_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_sample_positions_strides)[0]);
  }
  if (!(((condval_21 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_sample_positions_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_temperatures_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)dst_temperatures_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_temperatures_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_temperatures_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_temperatures shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_temperatures_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((_copy_dflash_decode_input_dst_temperatures_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_temperatures_strides)[0]);
  }
  if (!(((condval_22 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_temperatures_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_temperatures byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_temperatures_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_temperatures_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_temperatures device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_temperatures_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_temperatures_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_temperatures device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_temperatures_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_top_ps_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)dst_top_ps_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_top_ps_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ps_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ps shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ps_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_23;
  if ((_copy_dflash_decode_input_dst_top_ps_strides == NULL)) {
    condval_23 = 1;
  } else {
    condval_23 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ps_strides)[0]);
  }
  if (!(((condval_23 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_top_ps_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ps byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_top_ps_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_top_ps_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ps device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_top_ps_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_top_ps_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ps device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_top_ps_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_top_ks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_top_ks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_top_ks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ks_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ks_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if ((_copy_dflash_decode_input_dst_top_ks_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ks_strides)[0]);
  }
  if (!(((condval_24 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_top_ks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_top_ks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_top_ks_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ks device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_top_ks_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_top_ks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_top_ks device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_top_ks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)dst_seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)dst_seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_25;
  if ((_copy_dflash_decode_input_dst_seq_seeds_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_seq_seeds_strides)[0]);
  }
  if (!(((condval_25 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_seq_seeds_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_mtp_info_write_slots_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0])), (long long)(((int32_t)((int64_t*)_copy_dflash_decode_input_dst_mtp_info_write_slots_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_26;
  if ((_copy_dflash_decode_input_dst_mtp_info_write_slots_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_mtp_info_write_slots_strides)[0]);
  }
  if (!(((condval_26 == 1) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)dst_mtp_info_write_slots_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)dst_mtp_info_write_slots_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_id) == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots device_id violates packed ABI constraint", (long long)((((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_id)), (long long)((((DLTensor*)src_first_token_positions_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots device_type mismatch, expected cuda", (long long)((((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((dst_req_cnt == 0) || !(dst_mtp_info_write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots data pointer is NULL");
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
  if (dst_first_token_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = dst_first_token_positions;
  if (dst_golden_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = dst_golden_tokens;
  if (dst_last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = dst_last_valid_offset;
  if (dst_mtp_info_write_slots == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = dst_mtp_info_write_slots;
  if (dst_sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = dst_sample_positions;
  if (dst_seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = dst_seq_seeds;
  if (dst_temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = dst_temperatures;
  if (dst_top_ks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = dst_top_ks;
  if (dst_top_ps == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = dst_top_ps;
  if (padding_first_token_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = padding_first_token_positions;
  if (padding_golden_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_ptr) = padding_golden_tokens;
  if (padding_last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_ptr) = padding_last_valid_offset;
  if (padding_mtp_info_write_slots == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_ptr) = padding_mtp_info_write_slots;
  if (padding_sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_ptr) = padding_sample_positions;
  if (padding_seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_ptr) = padding_seq_seeds;
  if (padding_temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_ptr) = padding_temperatures;
  if (padding_top_ks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_ptr) = padding_top_ks;
  if (padding_top_ps == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_ptr) = padding_top_ps;
  if (src_first_token_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_ptr) = src_first_token_positions;
  if (src_golden_tokens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_ptr) = src_golden_tokens;
  if (src_last_valid_offset == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_ptr) = src_last_valid_offset;
  if (src_mtp_info_write_slots == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_ptr) = src_mtp_info_write_slots;
  if (src_sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[22].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[22].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[22].v_ptr) = src_sample_positions;
  if (src_seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[23].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[23].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[23].v_ptr) = src_seq_seeds;
  if (src_temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[24].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[24].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[24].v_ptr) = src_temperatures;
  if (src_top_ks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[25].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[25].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[25].v_ptr) = src_top_ks;
  if (src_top_ps == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[26].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[26].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[26].v_ptr) = src_top_ps;
  (((TVMFFIAny*)stack_ffi_any)[27].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[27].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[27].v_int64) = ((int64_t)dst_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[28].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[28].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[28].v_int64) = ((int64_t)padding_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[29].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[29].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[29].v_int64) = ((int64_t)src_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[30].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[30].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[30].v_int64) = ((int64_t)((dst_req_cnt + 127) >> 7));
  (((TVMFFIAny*)stack_ffi_any)[31].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[31].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[31].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[32].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[32].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[32].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[33].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[33].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[33].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[34].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[34].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[34].v_int64) = (int64_t)0;
  if (_copy_dflash_decode_input_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_copy_dflash_decode_input_kernel", &_copy_dflash_decode_input_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_copy_dflash_decode_input_kernel_packed, (TVMFFIAny*) stack_ffi_any, 34, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__copy_dflash_decode_input(self, args, num_args, result);
}
