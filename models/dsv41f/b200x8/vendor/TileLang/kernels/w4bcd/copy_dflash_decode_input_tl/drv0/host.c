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
  TL_ALIGN(128) TVMFFIAny stack[11];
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
  bool _copy_dflash_decode_input_src_golden_tokens_is_null = (src_golden_tokens_handle == NULL);
  bool _copy_dflash_decode_input_src_sample_positions_is_null = (src_sample_positions_handle == NULL);
  bool _copy_dflash_decode_input_src_temperatures_is_null = (src_temperatures_handle == NULL);
  bool _copy_dflash_decode_input_src_top_ps_is_null = (src_top_ps_handle == NULL);
  bool _copy_dflash_decode_input_src_top_ks_is_null = (src_top_ks_handle == NULL);
  bool _copy_dflash_decode_input_src_seq_seeds_is_null = (src_seq_seeds_handle == NULL);
  bool _copy_dflash_decode_input_src_mtp_info_write_slots_is_null = (src_mtp_info_write_slots_handle == NULL);
  bool _copy_dflash_decode_input_padding_first_token_positions_is_null = (padding_first_token_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_padding_first_token_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.padding_first_token_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_padding_last_valid_offset_is_null = (padding_last_valid_offset_handle == NULL);
  bool _copy_dflash_decode_input_padding_golden_tokens_is_null = (padding_golden_tokens_handle == NULL);
  bool _copy_dflash_decode_input_padding_sample_positions_is_null = (padding_sample_positions_handle == NULL);
  bool _copy_dflash_decode_input_padding_temperatures_is_null = (padding_temperatures_handle == NULL);
  bool _copy_dflash_decode_input_padding_top_ps_is_null = (padding_top_ps_handle == NULL);
  bool _copy_dflash_decode_input_padding_top_ks_is_null = (padding_top_ks_handle == NULL);
  bool _copy_dflash_decode_input_padding_seq_seeds_is_null = (padding_seq_seeds_handle == NULL);
  bool _copy_dflash_decode_input_padding_mtp_info_write_slots_is_null = (padding_mtp_info_write_slots_handle == NULL);
  bool _copy_dflash_decode_input_dst_first_token_positions_is_null = (dst_first_token_positions_handle == NULL);
  if (!(!_copy_dflash_decode_input_dst_first_token_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_copy_dflash_decode_input.dst_first_token_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _copy_dflash_decode_input_dst_last_valid_offset_is_null = (dst_last_valid_offset_handle == NULL);
  bool _copy_dflash_decode_input_dst_golden_tokens_is_null = (dst_golden_tokens_handle == NULL);
  bool _copy_dflash_decode_input_dst_sample_positions_is_null = (dst_sample_positions_handle == NULL);
  bool _copy_dflash_decode_input_dst_temperatures_is_null = (dst_temperatures_handle == NULL);
  bool _copy_dflash_decode_input_dst_top_ps_is_null = (dst_top_ps_handle == NULL);
  bool _copy_dflash_decode_input_dst_top_ks_is_null = (dst_top_ks_handle == NULL);
  bool _copy_dflash_decode_input_dst_seq_seeds_is_null = (dst_seq_seeds_handle == NULL);
  bool _copy_dflash_decode_input_dst_mtp_info_write_slots_is_null = (dst_mtp_info_write_slots_handle == NULL);
  void* _copy_dflash_decode_input_src_first_token_positions_shape = (((DLTensor*)src_first_token_positions_handle)[0].shape);
  void* condval;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval = (((DLTensor*)src_last_valid_offset_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _copy_dflash_decode_input_src_last_valid_offset_shape = condval;
  void* condval_1;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_1 = (((DLTensor*)src_golden_tokens_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _copy_dflash_decode_input_src_golden_tokens_shape = condval_1;
  void* condval_2;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_2 = (((DLTensor*)src_sample_positions_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _copy_dflash_decode_input_src_sample_positions_shape = condval_2;
  void* condval_3;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_3 = (((DLTensor*)src_temperatures_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* _copy_dflash_decode_input_src_temperatures_shape = condval_3;
  void* condval_4;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_4 = (((DLTensor*)src_top_ps_handle)[0].shape);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* _copy_dflash_decode_input_src_top_ps_shape = condval_4;
  void* condval_5;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_5 = (((DLTensor*)src_top_ks_handle)[0].shape);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* _copy_dflash_decode_input_src_top_ks_shape = condval_5;
  void* condval_6;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_6 = (((DLTensor*)src_seq_seeds_handle)[0].shape);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__6)));
  }
  void* _copy_dflash_decode_input_src_seq_seeds_shape = condval_6;
  void* condval_7;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_7 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].shape);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__7)));
  }
  void* _copy_dflash_decode_input_src_mtp_info_write_slots_shape = condval_7;
  void* _copy_dflash_decode_input_padding_first_token_positions_shape = (((DLTensor*)padding_first_token_positions_handle)[0].shape);
  void* condval_8;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_8 = (((DLTensor*)padding_last_valid_offset_handle)[0].shape);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__8)));
  }
  void* _copy_dflash_decode_input_padding_last_valid_offset_shape = condval_8;
  void* condval_9;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_9 = (((DLTensor*)padding_golden_tokens_handle)[0].shape);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_9 = (*(void* *)(&(v__9)));
  }
  void* _copy_dflash_decode_input_padding_golden_tokens_shape = condval_9;
  void* condval_10;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_10 = (((DLTensor*)padding_sample_positions_handle)[0].shape);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_10 = (*(void* *)(&(v__10)));
  }
  void* _copy_dflash_decode_input_padding_sample_positions_shape = condval_10;
  void* condval_11;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_11 = (((DLTensor*)padding_temperatures_handle)[0].shape);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__11)));
  }
  void* _copy_dflash_decode_input_padding_temperatures_shape = condval_11;
  void* condval_12;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_12 = (((DLTensor*)padding_top_ps_handle)[0].shape);
  } else {
    uint64_t v__12 = (uint64_t)0;
    condval_12 = (*(void* *)(&(v__12)));
  }
  void* _copy_dflash_decode_input_padding_top_ps_shape = condval_12;
  void* condval_13;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_13 = (((DLTensor*)padding_top_ks_handle)[0].shape);
  } else {
    uint64_t v__13 = (uint64_t)0;
    condval_13 = (*(void* *)(&(v__13)));
  }
  void* _copy_dflash_decode_input_padding_top_ks_shape = condval_13;
  void* condval_14;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_14 = (((DLTensor*)padding_seq_seeds_handle)[0].shape);
  } else {
    uint64_t v__14 = (uint64_t)0;
    condval_14 = (*(void* *)(&(v__14)));
  }
  void* _copy_dflash_decode_input_padding_seq_seeds_shape = condval_14;
  void* condval_15;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_15 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].shape);
  } else {
    uint64_t v__15 = (uint64_t)0;
    condval_15 = (*(void* *)(&(v__15)));
  }
  void* _copy_dflash_decode_input_padding_mtp_info_write_slots_shape = condval_15;
  void* _copy_dflash_decode_input_dst_first_token_positions_shape = (((DLTensor*)dst_first_token_positions_handle)[0].shape);
  void* condval_16;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_16 = (((DLTensor*)dst_last_valid_offset_handle)[0].shape);
  } else {
    uint64_t v__16 = (uint64_t)0;
    condval_16 = (*(void* *)(&(v__16)));
  }
  void* _copy_dflash_decode_input_dst_last_valid_offset_shape = condval_16;
  void* condval_17;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_17 = (((DLTensor*)dst_golden_tokens_handle)[0].shape);
  } else {
    uint64_t v__17 = (uint64_t)0;
    condval_17 = (*(void* *)(&(v__17)));
  }
  void* _copy_dflash_decode_input_dst_golden_tokens_shape = condval_17;
  void* condval_18;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_18 = (((DLTensor*)dst_sample_positions_handle)[0].shape);
  } else {
    uint64_t v__18 = (uint64_t)0;
    condval_18 = (*(void* *)(&(v__18)));
  }
  void* _copy_dflash_decode_input_dst_sample_positions_shape = condval_18;
  void* condval_19;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_19 = (((DLTensor*)dst_temperatures_handle)[0].shape);
  } else {
    uint64_t v__19 = (uint64_t)0;
    condval_19 = (*(void* *)(&(v__19)));
  }
  void* _copy_dflash_decode_input_dst_temperatures_shape = condval_19;
  void* condval_20;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_20 = (((DLTensor*)dst_top_ps_handle)[0].shape);
  } else {
    uint64_t v__20 = (uint64_t)0;
    condval_20 = (*(void* *)(&(v__20)));
  }
  void* _copy_dflash_decode_input_dst_top_ps_shape = condval_20;
  void* condval_21;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_21 = (((DLTensor*)dst_top_ks_handle)[0].shape);
  } else {
    uint64_t v__21 = (uint64_t)0;
    condval_21 = (*(void* *)(&(v__21)));
  }
  void* _copy_dflash_decode_input_dst_top_ks_shape = condval_21;
  void* condval_22;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_22 = (((DLTensor*)dst_seq_seeds_handle)[0].shape);
  } else {
    uint64_t v__22 = (uint64_t)0;
    condval_22 = (*(void* *)(&(v__22)));
  }
  void* _copy_dflash_decode_input_dst_seq_seeds_shape = condval_22;
  void* condval_23;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_23 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].shape);
  } else {
    uint64_t v__23 = (uint64_t)0;
    condval_23 = (*(void* *)(&(v__23)));
  }
  void* _copy_dflash_decode_input_dst_mtp_info_write_slots_shape = condval_23;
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
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || ((((DLTensor*)src_last_valid_offset_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset ndim mismatch, expected 1");
    return -1;
  }
  void* condval_24;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_24 = (((DLTensor*)src_last_valid_offset_handle)[0].strides);
  } else {
    uint64_t v__24 = (uint64_t)0;
    condval_24 = (*(void* *)(&(v__24)));
  }
  void* _copy_dflash_decode_input_src_last_valid_offset_strides = condval_24;
  void* condval_25;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_25 = (((DLTensor*)src_last_valid_offset_handle)[0].data);
  } else {
    uint64_t v__25 = (uint64_t)0;
    condval_25 = (*(void* *)(&(v__25)));
  }
  void* src_last_valid_offset = condval_25;
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || ((((DLTensor*)src_golden_tokens_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens ndim mismatch, expected 1");
    return -1;
  }
  void* condval_26;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_26 = (((DLTensor*)src_golden_tokens_handle)[0].strides);
  } else {
    uint64_t v__26 = (uint64_t)0;
    condval_26 = (*(void* *)(&(v__26)));
  }
  void* _copy_dflash_decode_input_src_golden_tokens_strides = condval_26;
  void* condval_27;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_27 = (((DLTensor*)src_golden_tokens_handle)[0].data);
  } else {
    uint64_t v__27 = (uint64_t)0;
    condval_27 = (*(void* *)(&(v__27)));
  }
  void* src_golden_tokens = condval_27;
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || ((((DLTensor*)src_sample_positions_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions ndim mismatch, expected 1");
    return -1;
  }
  void* condval_28;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_28 = (((DLTensor*)src_sample_positions_handle)[0].strides);
  } else {
    uint64_t v__28 = (uint64_t)0;
    condval_28 = (*(void* *)(&(v__28)));
  }
  void* _copy_dflash_decode_input_src_sample_positions_strides = condval_28;
  void* condval_29;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_29 = (((DLTensor*)src_sample_positions_handle)[0].data);
  } else {
    uint64_t v__29 = (uint64_t)0;
    condval_29 = (*(void* *)(&(v__29)));
  }
  void* src_sample_positions = condval_29;
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || ((((DLTensor*)src_temperatures_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures ndim mismatch, expected 1");
    return -1;
  }
  void* condval_30;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_30 = (((DLTensor*)src_temperatures_handle)[0].strides);
  } else {
    uint64_t v__30 = (uint64_t)0;
    condval_30 = (*(void* *)(&(v__30)));
  }
  void* _copy_dflash_decode_input_src_temperatures_strides = condval_30;
  void* condval_31;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_31 = (((DLTensor*)src_temperatures_handle)[0].data);
  } else {
    uint64_t v__31 = (uint64_t)0;
    condval_31 = (*(void* *)(&(v__31)));
  }
  void* src_temperatures = condval_31;
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || ((((DLTensor*)src_top_ps_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps ndim mismatch, expected 1");
    return -1;
  }
  void* condval_32;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_32 = (((DLTensor*)src_top_ps_handle)[0].strides);
  } else {
    uint64_t v__32 = (uint64_t)0;
    condval_32 = (*(void* *)(&(v__32)));
  }
  void* _copy_dflash_decode_input_src_top_ps_strides = condval_32;
  void* condval_33;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_33 = (((DLTensor*)src_top_ps_handle)[0].data);
  } else {
    uint64_t v__33 = (uint64_t)0;
    condval_33 = (*(void* *)(&(v__33)));
  }
  void* src_top_ps = condval_33;
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || ((((DLTensor*)src_top_ks_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks ndim mismatch, expected 1");
    return -1;
  }
  void* condval_34;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_34 = (((DLTensor*)src_top_ks_handle)[0].strides);
  } else {
    uint64_t v__34 = (uint64_t)0;
    condval_34 = (*(void* *)(&(v__34)));
  }
  void* _copy_dflash_decode_input_src_top_ks_strides = condval_34;
  void* condval_35;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_35 = (((DLTensor*)src_top_ks_handle)[0].data);
  } else {
    uint64_t v__35 = (uint64_t)0;
    condval_35 = (*(void* *)(&(v__35)));
  }
  void* src_top_ks = condval_35;
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || ((((DLTensor*)src_seq_seeds_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds ndim mismatch, expected 1");
    return -1;
  }
  void* condval_36;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_36 = (((DLTensor*)src_seq_seeds_handle)[0].strides);
  } else {
    uint64_t v__36 = (uint64_t)0;
    condval_36 = (*(void* *)(&(v__36)));
  }
  void* _copy_dflash_decode_input_src_seq_seeds_strides = condval_36;
  void* condval_37;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_37 = (((DLTensor*)src_seq_seeds_handle)[0].data);
  } else {
    uint64_t v__37 = (uint64_t)0;
    condval_37 = (*(void* *)(&(v__37)));
  }
  void* src_seq_seeds = condval_37;
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || ((((DLTensor*)src_mtp_info_write_slots_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots ndim mismatch, expected 1");
    return -1;
  }
  void* condval_38;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_38 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].strides);
  } else {
    uint64_t v__38 = (uint64_t)0;
    condval_38 = (*(void* *)(&(v__38)));
  }
  void* _copy_dflash_decode_input_src_mtp_info_write_slots_strides = condval_38;
  void* condval_39;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_39 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].data);
  } else {
    uint64_t v__39 = (uint64_t)0;
    condval_39 = (*(void* *)(&(v__39)));
  }
  void* src_mtp_info_write_slots = condval_39;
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
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || ((((DLTensor*)padding_last_valid_offset_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset ndim mismatch, expected 1");
    return -1;
  }
  void* condval_40;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_40 = (((DLTensor*)padding_last_valid_offset_handle)[0].strides);
  } else {
    uint64_t v__40 = (uint64_t)0;
    condval_40 = (*(void* *)(&(v__40)));
  }
  void* _copy_dflash_decode_input_padding_last_valid_offset_strides = condval_40;
  void* condval_41;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_41 = (((DLTensor*)padding_last_valid_offset_handle)[0].data);
  } else {
    uint64_t v__41 = (uint64_t)0;
    condval_41 = (*(void* *)(&(v__41)));
  }
  void* padding_last_valid_offset = condval_41;
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || ((((DLTensor*)padding_golden_tokens_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens ndim mismatch, expected 1");
    return -1;
  }
  void* condval_42;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_42 = (((DLTensor*)padding_golden_tokens_handle)[0].strides);
  } else {
    uint64_t v__42 = (uint64_t)0;
    condval_42 = (*(void* *)(&(v__42)));
  }
  void* _copy_dflash_decode_input_padding_golden_tokens_strides = condval_42;
  void* condval_43;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_43 = (((DLTensor*)padding_golden_tokens_handle)[0].data);
  } else {
    uint64_t v__43 = (uint64_t)0;
    condval_43 = (*(void* *)(&(v__43)));
  }
  void* padding_golden_tokens = condval_43;
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || ((((DLTensor*)padding_sample_positions_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions ndim mismatch, expected 1");
    return -1;
  }
  void* condval_44;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_44 = (((DLTensor*)padding_sample_positions_handle)[0].strides);
  } else {
    uint64_t v__44 = (uint64_t)0;
    condval_44 = (*(void* *)(&(v__44)));
  }
  void* _copy_dflash_decode_input_padding_sample_positions_strides = condval_44;
  void* condval_45;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_45 = (((DLTensor*)padding_sample_positions_handle)[0].data);
  } else {
    uint64_t v__45 = (uint64_t)0;
    condval_45 = (*(void* *)(&(v__45)));
  }
  void* padding_sample_positions = condval_45;
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || ((((DLTensor*)padding_temperatures_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures ndim mismatch, expected 1");
    return -1;
  }
  void* condval_46;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_46 = (((DLTensor*)padding_temperatures_handle)[0].strides);
  } else {
    uint64_t v__46 = (uint64_t)0;
    condval_46 = (*(void* *)(&(v__46)));
  }
  void* _copy_dflash_decode_input_padding_temperatures_strides = condval_46;
  void* condval_47;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_47 = (((DLTensor*)padding_temperatures_handle)[0].data);
  } else {
    uint64_t v__47 = (uint64_t)0;
    condval_47 = (*(void* *)(&(v__47)));
  }
  void* padding_temperatures = condval_47;
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || ((((DLTensor*)padding_top_ps_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps ndim mismatch, expected 1");
    return -1;
  }
  void* condval_48;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_48 = (((DLTensor*)padding_top_ps_handle)[0].strides);
  } else {
    uint64_t v__48 = (uint64_t)0;
    condval_48 = (*(void* *)(&(v__48)));
  }
  void* _copy_dflash_decode_input_padding_top_ps_strides = condval_48;
  void* condval_49;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_49 = (((DLTensor*)padding_top_ps_handle)[0].data);
  } else {
    uint64_t v__49 = (uint64_t)0;
    condval_49 = (*(void* *)(&(v__49)));
  }
  void* padding_top_ps = condval_49;
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || ((((DLTensor*)padding_top_ks_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks ndim mismatch, expected 1");
    return -1;
  }
  void* condval_50;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_50 = (((DLTensor*)padding_top_ks_handle)[0].strides);
  } else {
    uint64_t v__50 = (uint64_t)0;
    condval_50 = (*(void* *)(&(v__50)));
  }
  void* _copy_dflash_decode_input_padding_top_ks_strides = condval_50;
  void* condval_51;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_51 = (((DLTensor*)padding_top_ks_handle)[0].data);
  } else {
    uint64_t v__51 = (uint64_t)0;
    condval_51 = (*(void* *)(&(v__51)));
  }
  void* padding_top_ks = condval_51;
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || ((((DLTensor*)padding_seq_seeds_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds ndim mismatch, expected 1");
    return -1;
  }
  void* condval_52;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_52 = (((DLTensor*)padding_seq_seeds_handle)[0].strides);
  } else {
    uint64_t v__52 = (uint64_t)0;
    condval_52 = (*(void* *)(&(v__52)));
  }
  void* _copy_dflash_decode_input_padding_seq_seeds_strides = condval_52;
  void* condval_53;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_53 = (((DLTensor*)padding_seq_seeds_handle)[0].data);
  } else {
    uint64_t v__53 = (uint64_t)0;
    condval_53 = (*(void* *)(&(v__53)));
  }
  void* padding_seq_seeds = condval_53;
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || ((((DLTensor*)padding_mtp_info_write_slots_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots ndim mismatch, expected 1");
    return -1;
  }
  void* condval_54;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_54 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].strides);
  } else {
    uint64_t v__54 = (uint64_t)0;
    condval_54 = (*(void* *)(&(v__54)));
  }
  void* _copy_dflash_decode_input_padding_mtp_info_write_slots_strides = condval_54;
  void* condval_55;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_55 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].data);
  } else {
    uint64_t v__55 = (uint64_t)0;
    condval_55 = (*(void* *)(&(v__55)));
  }
  void* padding_mtp_info_write_slots = condval_55;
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
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || ((((DLTensor*)dst_last_valid_offset_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset ndim mismatch, expected 1");
    return -1;
  }
  void* condval_56;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_56 = (((DLTensor*)dst_last_valid_offset_handle)[0].strides);
  } else {
    uint64_t v__56 = (uint64_t)0;
    condval_56 = (*(void* *)(&(v__56)));
  }
  void* _copy_dflash_decode_input_dst_last_valid_offset_strides = condval_56;
  void* condval_57;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_57 = (((DLTensor*)dst_last_valid_offset_handle)[0].data);
  } else {
    uint64_t v__57 = (uint64_t)0;
    condval_57 = (*(void* *)(&(v__57)));
  }
  void* dst_last_valid_offset = condval_57;
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || ((((DLTensor*)dst_golden_tokens_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens ndim mismatch, expected 1");
    return -1;
  }
  void* condval_58;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_58 = (((DLTensor*)dst_golden_tokens_handle)[0].strides);
  } else {
    uint64_t v__58 = (uint64_t)0;
    condval_58 = (*(void* *)(&(v__58)));
  }
  void* _copy_dflash_decode_input_dst_golden_tokens_strides = condval_58;
  void* condval_59;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_59 = (((DLTensor*)dst_golden_tokens_handle)[0].data);
  } else {
    uint64_t v__59 = (uint64_t)0;
    condval_59 = (*(void* *)(&(v__59)));
  }
  void* dst_golden_tokens = condval_59;
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || ((((DLTensor*)dst_sample_positions_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions ndim mismatch, expected 1");
    return -1;
  }
  void* condval_60;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_60 = (((DLTensor*)dst_sample_positions_handle)[0].strides);
  } else {
    uint64_t v__60 = (uint64_t)0;
    condval_60 = (*(void* *)(&(v__60)));
  }
  void* _copy_dflash_decode_input_dst_sample_positions_strides = condval_60;
  void* condval_61;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_61 = (((DLTensor*)dst_sample_positions_handle)[0].data);
  } else {
    uint64_t v__61 = (uint64_t)0;
    condval_61 = (*(void* *)(&(v__61)));
  }
  void* dst_sample_positions = condval_61;
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || ((((DLTensor*)dst_temperatures_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures ndim mismatch, expected 1");
    return -1;
  }
  void* condval_62;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_62 = (((DLTensor*)dst_temperatures_handle)[0].strides);
  } else {
    uint64_t v__62 = (uint64_t)0;
    condval_62 = (*(void* *)(&(v__62)));
  }
  void* _copy_dflash_decode_input_dst_temperatures_strides = condval_62;
  void* condval_63;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_63 = (((DLTensor*)dst_temperatures_handle)[0].data);
  } else {
    uint64_t v__63 = (uint64_t)0;
    condval_63 = (*(void* *)(&(v__63)));
  }
  void* dst_temperatures = condval_63;
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || ((((DLTensor*)dst_top_ps_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps ndim mismatch, expected 1");
    return -1;
  }
  void* condval_64;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_64 = (((DLTensor*)dst_top_ps_handle)[0].strides);
  } else {
    uint64_t v__64 = (uint64_t)0;
    condval_64 = (*(void* *)(&(v__64)));
  }
  void* _copy_dflash_decode_input_dst_top_ps_strides = condval_64;
  void* condval_65;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_65 = (((DLTensor*)dst_top_ps_handle)[0].data);
  } else {
    uint64_t v__65 = (uint64_t)0;
    condval_65 = (*(void* *)(&(v__65)));
  }
  void* dst_top_ps = condval_65;
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || ((((DLTensor*)dst_top_ks_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks ndim mismatch, expected 1");
    return -1;
  }
  void* condval_66;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_66 = (((DLTensor*)dst_top_ks_handle)[0].strides);
  } else {
    uint64_t v__66 = (uint64_t)0;
    condval_66 = (*(void* *)(&(v__66)));
  }
  void* _copy_dflash_decode_input_dst_top_ks_strides = condval_66;
  void* condval_67;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_67 = (((DLTensor*)dst_top_ks_handle)[0].data);
  } else {
    uint64_t v__67 = (uint64_t)0;
    condval_67 = (*(void* *)(&(v__67)));
  }
  void* dst_top_ks = condval_67;
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || ((((DLTensor*)dst_seq_seeds_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds ndim mismatch, expected 1");
    return -1;
  }
  void* condval_68;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_68 = (((DLTensor*)dst_seq_seeds_handle)[0].strides);
  } else {
    uint64_t v__68 = (uint64_t)0;
    condval_68 = (*(void* *)(&(v__68)));
  }
  void* _copy_dflash_decode_input_dst_seq_seeds_strides = condval_68;
  void* condval_69;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_69 = (((DLTensor*)dst_seq_seeds_handle)[0].data);
  } else {
    uint64_t v__69 = (uint64_t)0;
    condval_69 = (*(void* *)(&(v__69)));
  }
  void* dst_seq_seeds = condval_69;
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || ((((DLTensor*)dst_mtp_info_write_slots_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots ndim mismatch, expected 1");
    return -1;
  }
  void* condval_70;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_70 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].strides);
  } else {
    uint64_t v__70 = (uint64_t)0;
    condval_70 = (*(void* *)(&(v__70)));
  }
  void* _copy_dflash_decode_input_dst_mtp_info_write_slots_strides = condval_70;
  void* condval_71;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_71 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].data);
  } else {
    uint64_t v__71 = (uint64_t)0;
    condval_71 = (*(void* *)(&(v__71)));
  }
  void* dst_mtp_info_write_slots = condval_71;
  if (!(((((((DLTensor*)src_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)src_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)src_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_72;
  if ((_copy_dflash_decode_input_src_first_token_positions_strides == NULL)) {
    condval_72 = 1;
  } else {
    condval_72 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_strides)[0]);
  }
  if (!(((condval_72 == 1) || (src_req_cnt == 1)))) {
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
  uint8_t condval_73;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_73 = (((DLTensor*)src_last_valid_offset_handle)[0].dtype.code);
  } else {
    condval_73 = (uint8_t)0;
  }
  uint8_t condval_74;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_74 = (((DLTensor*)src_last_valid_offset_handle)[0].dtype.bits);
  } else {
    condval_74 = (uint8_t)32;
  }
  uint16_t condval_75;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_75 = (((DLTensor*)src_last_valid_offset_handle)[0].dtype.lanes);
  } else {
    condval_75 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || (((condval_73 == (uint8_t)0) && (condval_74 == (uint8_t)32)) && (condval_75 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_76;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_76 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_last_valid_offset_shape)[0]);
  } else {
    condval_76 = 0;
  }
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_76)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_77;
  if ((_copy_dflash_decode_input_src_last_valid_offset_strides == NULL)) {
    condval_77 = 1;
  } else {
    condval_77 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_last_valid_offset_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_last_valid_offset_is_null || (condval_77 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_78;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_78 = (((DLTensor*)src_last_valid_offset_handle)[0].byte_offset);
  } else {
    condval_78 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || ((uint64_t)0 == condval_78)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_79;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_79 = (((DLTensor*)src_last_valid_offset_handle)[0].device.device_id);
  } else {
    condval_79 = 0;
  }
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || (condval_79 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_80;
  if (!_copy_dflash_decode_input_src_last_valid_offset_is_null) {
    condval_80 = (((DLTensor*)src_last_valid_offset_handle)[0].device.device_type);
  } else {
    condval_80 = 0;
  }
  if (!((_copy_dflash_decode_input_src_last_valid_offset_is_null || (condval_80 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_last_valid_offset_is_null || (src_req_cnt == 0)) || !(src_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_last_valid_offset data pointer is NULL");
    return -1;
  }
  uint8_t condval_81;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_81 = (((DLTensor*)src_golden_tokens_handle)[0].dtype.code);
  } else {
    condval_81 = (uint8_t)0;
  }
  uint8_t condval_82;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_82 = (((DLTensor*)src_golden_tokens_handle)[0].dtype.bits);
  } else {
    condval_82 = (uint8_t)32;
  }
  uint16_t condval_83;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_83 = (((DLTensor*)src_golden_tokens_handle)[0].dtype.lanes);
  } else {
    condval_83 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || (((condval_81 == (uint8_t)0) && (condval_82 == (uint8_t)32)) && (condval_83 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_84;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_84 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_golden_tokens_shape)[0]);
  } else {
    condval_84 = 0;
  }
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_84)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_85;
  if ((_copy_dflash_decode_input_src_golden_tokens_strides == NULL)) {
    condval_85 = 1;
  } else {
    condval_85 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_golden_tokens_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_golden_tokens_is_null || (condval_85 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_86;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_86 = (((DLTensor*)src_golden_tokens_handle)[0].byte_offset);
  } else {
    condval_86 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || ((uint64_t)0 == condval_86)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_87;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_87 = (((DLTensor*)src_golden_tokens_handle)[0].device.device_id);
  } else {
    condval_87 = 0;
  }
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || (condval_87 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_88;
  if (!_copy_dflash_decode_input_src_golden_tokens_is_null) {
    condval_88 = (((DLTensor*)src_golden_tokens_handle)[0].device.device_type);
  } else {
    condval_88 = 0;
  }
  if (!((_copy_dflash_decode_input_src_golden_tokens_is_null || (condval_88 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_golden_tokens_is_null || (src_req_cnt == 0)) || !(src_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_golden_tokens data pointer is NULL");
    return -1;
  }
  uint8_t condval_89;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_89 = (((DLTensor*)src_sample_positions_handle)[0].dtype.code);
  } else {
    condval_89 = (uint8_t)0;
  }
  uint8_t condval_90;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_90 = (((DLTensor*)src_sample_positions_handle)[0].dtype.bits);
  } else {
    condval_90 = (uint8_t)32;
  }
  uint16_t condval_91;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_91 = (((DLTensor*)src_sample_positions_handle)[0].dtype.lanes);
  } else {
    condval_91 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || (((condval_89 == (uint8_t)0) && (condval_90 == (uint8_t)32)) && (condval_91 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_92;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_92 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_sample_positions_shape)[0]);
  } else {
    condval_92 = 0;
  }
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_92)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_93;
  if ((_copy_dflash_decode_input_src_sample_positions_strides == NULL)) {
    condval_93 = 1;
  } else {
    condval_93 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_sample_positions_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_sample_positions_is_null || (condval_93 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_94;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_94 = (((DLTensor*)src_sample_positions_handle)[0].byte_offset);
  } else {
    condval_94 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || ((uint64_t)0 == condval_94)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_95;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_95 = (((DLTensor*)src_sample_positions_handle)[0].device.device_id);
  } else {
    condval_95 = 0;
  }
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || (condval_95 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_96;
  if (!_copy_dflash_decode_input_src_sample_positions_is_null) {
    condval_96 = (((DLTensor*)src_sample_positions_handle)[0].device.device_type);
  } else {
    condval_96 = 0;
  }
  if (!((_copy_dflash_decode_input_src_sample_positions_is_null || (condval_96 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_sample_positions_is_null || (src_req_cnt == 0)) || !(src_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_sample_positions data pointer is NULL");
    return -1;
  }
  uint8_t condval_97;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_97 = (((DLTensor*)src_temperatures_handle)[0].dtype.code);
  } else {
    condval_97 = (uint8_t)2;
  }
  uint8_t condval_98;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_98 = (((DLTensor*)src_temperatures_handle)[0].dtype.bits);
  } else {
    condval_98 = (uint8_t)32;
  }
  uint16_t condval_99;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_99 = (((DLTensor*)src_temperatures_handle)[0].dtype.lanes);
  } else {
    condval_99 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || (((condval_97 == (uint8_t)2) && (condval_98 == (uint8_t)32)) && (condval_99 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_100;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_100 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_temperatures_shape)[0]);
  } else {
    condval_100 = 0;
  }
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_100)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_101;
  if ((_copy_dflash_decode_input_src_temperatures_strides == NULL)) {
    condval_101 = 1;
  } else {
    condval_101 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_temperatures_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_temperatures_is_null || (condval_101 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_102;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_102 = (((DLTensor*)src_temperatures_handle)[0].byte_offset);
  } else {
    condval_102 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || ((uint64_t)0 == condval_102)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_103;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_103 = (((DLTensor*)src_temperatures_handle)[0].device.device_id);
  } else {
    condval_103 = 0;
  }
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || (condval_103 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_104;
  if (!_copy_dflash_decode_input_src_temperatures_is_null) {
    condval_104 = (((DLTensor*)src_temperatures_handle)[0].device.device_type);
  } else {
    condval_104 = 0;
  }
  if (!((_copy_dflash_decode_input_src_temperatures_is_null || (condval_104 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_temperatures_is_null || (src_req_cnt == 0)) || !(src_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_temperatures data pointer is NULL");
    return -1;
  }
  uint8_t condval_105;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_105 = (((DLTensor*)src_top_ps_handle)[0].dtype.code);
  } else {
    condval_105 = (uint8_t)2;
  }
  uint8_t condval_106;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_106 = (((DLTensor*)src_top_ps_handle)[0].dtype.bits);
  } else {
    condval_106 = (uint8_t)32;
  }
  uint16_t condval_107;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_107 = (((DLTensor*)src_top_ps_handle)[0].dtype.lanes);
  } else {
    condval_107 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || (((condval_105 == (uint8_t)2) && (condval_106 == (uint8_t)32)) && (condval_107 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_108;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_108 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ps_shape)[0]);
  } else {
    condval_108 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_108)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_109;
  if ((_copy_dflash_decode_input_src_top_ps_strides == NULL)) {
    condval_109 = 1;
  } else {
    condval_109 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ps_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_top_ps_is_null || (condval_109 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_110;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_110 = (((DLTensor*)src_top_ps_handle)[0].byte_offset);
  } else {
    condval_110 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || ((uint64_t)0 == condval_110)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_111;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_111 = (((DLTensor*)src_top_ps_handle)[0].device.device_id);
  } else {
    condval_111 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || (condval_111 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_112;
  if (!_copy_dflash_decode_input_src_top_ps_is_null) {
    condval_112 = (((DLTensor*)src_top_ps_handle)[0].device.device_type);
  } else {
    condval_112 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ps_is_null || (condval_112 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_top_ps_is_null || (src_req_cnt == 0)) || !(src_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ps data pointer is NULL");
    return -1;
  }
  uint8_t condval_113;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_113 = (((DLTensor*)src_top_ks_handle)[0].dtype.code);
  } else {
    condval_113 = (uint8_t)0;
  }
  uint8_t condval_114;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_114 = (((DLTensor*)src_top_ks_handle)[0].dtype.bits);
  } else {
    condval_114 = (uint8_t)32;
  }
  uint16_t condval_115;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_115 = (((DLTensor*)src_top_ks_handle)[0].dtype.lanes);
  } else {
    condval_115 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || (((condval_113 == (uint8_t)0) && (condval_114 == (uint8_t)32)) && (condval_115 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_116;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_116 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ks_shape)[0]);
  } else {
    condval_116 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_116)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_117;
  if ((_copy_dflash_decode_input_src_top_ks_strides == NULL)) {
    condval_117 = 1;
  } else {
    condval_117 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_top_ks_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_top_ks_is_null || (condval_117 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_118;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_118 = (((DLTensor*)src_top_ks_handle)[0].byte_offset);
  } else {
    condval_118 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || ((uint64_t)0 == condval_118)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_119;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_119 = (((DLTensor*)src_top_ks_handle)[0].device.device_id);
  } else {
    condval_119 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || (condval_119 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_120;
  if (!_copy_dflash_decode_input_src_top_ks_is_null) {
    condval_120 = (((DLTensor*)src_top_ks_handle)[0].device.device_type);
  } else {
    condval_120 = 0;
  }
  if (!((_copy_dflash_decode_input_src_top_ks_is_null || (condval_120 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_top_ks_is_null || (src_req_cnt == 0)) || !(src_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_top_ks data pointer is NULL");
    return -1;
  }
  uint8_t condval_121;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_121 = (((DLTensor*)src_seq_seeds_handle)[0].dtype.code);
  } else {
    condval_121 = (uint8_t)1;
  }
  uint8_t condval_122;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_122 = (((DLTensor*)src_seq_seeds_handle)[0].dtype.bits);
  } else {
    condval_122 = (uint8_t)64;
  }
  uint16_t condval_123;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_123 = (((DLTensor*)src_seq_seeds_handle)[0].dtype.lanes);
  } else {
    condval_123 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || (((condval_121 == (uint8_t)1) && (condval_122 == (uint8_t)64)) && (condval_123 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  int32_t condval_124;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_124 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_seq_seeds_shape)[0]);
  } else {
    condval_124 = 0;
  }
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_124)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_125;
  if ((_copy_dflash_decode_input_src_seq_seeds_strides == NULL)) {
    condval_125 = 1;
  } else {
    condval_125 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_seq_seeds_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_seq_seeds_is_null || (condval_125 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_126;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_126 = (((DLTensor*)src_seq_seeds_handle)[0].byte_offset);
  } else {
    condval_126 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || ((uint64_t)0 == condval_126)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_127;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_127 = (((DLTensor*)src_seq_seeds_handle)[0].device.device_id);
  } else {
    condval_127 = 0;
  }
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || (condval_127 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_128;
  if (!_copy_dflash_decode_input_src_seq_seeds_is_null) {
    condval_128 = (((DLTensor*)src_seq_seeds_handle)[0].device.device_type);
  } else {
    condval_128 = 0;
  }
  if (!((_copy_dflash_decode_input_src_seq_seeds_is_null || (condval_128 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_seq_seeds_is_null || (src_req_cnt == 0)) || !(src_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_seq_seeds data pointer is NULL");
    return -1;
  }
  uint8_t condval_129;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_129 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.code);
  } else {
    condval_129 = (uint8_t)0;
  }
  uint8_t condval_130;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_130 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.bits);
  } else {
    condval_130 = (uint8_t)32;
  }
  uint16_t condval_131;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_131 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].dtype.lanes);
  } else {
    condval_131 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (((condval_129 == (uint8_t)0) && (condval_130 == (uint8_t)32)) && (condval_131 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_132;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_132 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_mtp_info_write_slots_shape)[0]);
  } else {
    condval_132 = 0;
  }
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_src_first_token_positions_shape)[0]) == condval_132)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_133;
  if ((_copy_dflash_decode_input_src_mtp_info_write_slots_strides == NULL)) {
    condval_133 = 1;
  } else {
    condval_133 = ((int32_t)((int64_t*)_copy_dflash_decode_input_src_mtp_info_write_slots_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (condval_133 == 1)) || (src_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_134;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_134 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].byte_offset);
  } else {
    condval_134 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || ((uint64_t)0 == condval_134)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_135;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_135 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_id);
  } else {
    condval_135 = 0;
  }
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (condval_135 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_136;
  if (!_copy_dflash_decode_input_src_mtp_info_write_slots_is_null) {
    condval_136 = (((DLTensor*)src_mtp_info_write_slots_handle)[0].device.device_type);
  } else {
    condval_136 = 0;
  }
  if (!((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (condval_136 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_src_mtp_info_write_slots_is_null || (src_req_cnt == 0)) || !(src_mtp_info_write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input src_mtp_info_write_slots data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)padding_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)padding_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)padding_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_137;
  if ((_copy_dflash_decode_input_padding_first_token_positions_strides == NULL)) {
    condval_137 = 1;
  } else {
    condval_137 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_strides)[0]);
  }
  if (!(((condval_137 == 1) || (padding_req_cnt == 1)))) {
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
  uint8_t condval_138;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_138 = (((DLTensor*)padding_last_valid_offset_handle)[0].dtype.code);
  } else {
    condval_138 = (uint8_t)0;
  }
  uint8_t condval_139;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_139 = (((DLTensor*)padding_last_valid_offset_handle)[0].dtype.bits);
  } else {
    condval_139 = (uint8_t)32;
  }
  uint16_t condval_140;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_140 = (((DLTensor*)padding_last_valid_offset_handle)[0].dtype.lanes);
  } else {
    condval_140 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (((condval_138 == (uint8_t)0) && (condval_139 == (uint8_t)32)) && (condval_140 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_141;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_141 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_last_valid_offset_shape)[0]);
  } else {
    condval_141 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_141)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_142;
  if ((_copy_dflash_decode_input_padding_last_valid_offset_strides == NULL)) {
    condval_142 = 1;
  } else {
    condval_142 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_last_valid_offset_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (condval_142 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_143;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_143 = (((DLTensor*)padding_last_valid_offset_handle)[0].byte_offset);
  } else {
    condval_143 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || ((uint64_t)0 == condval_143)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_144;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_144 = (((DLTensor*)padding_last_valid_offset_handle)[0].device.device_id);
  } else {
    condval_144 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (condval_144 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_145;
  if (!_copy_dflash_decode_input_padding_last_valid_offset_is_null) {
    condval_145 = (((DLTensor*)padding_last_valid_offset_handle)[0].device.device_type);
  } else {
    condval_145 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (condval_145 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_last_valid_offset_is_null || (padding_req_cnt == 0)) || !(padding_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_last_valid_offset data pointer is NULL");
    return -1;
  }
  uint8_t condval_146;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_146 = (((DLTensor*)padding_golden_tokens_handle)[0].dtype.code);
  } else {
    condval_146 = (uint8_t)0;
  }
  uint8_t condval_147;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_147 = (((DLTensor*)padding_golden_tokens_handle)[0].dtype.bits);
  } else {
    condval_147 = (uint8_t)32;
  }
  uint16_t condval_148;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_148 = (((DLTensor*)padding_golden_tokens_handle)[0].dtype.lanes);
  } else {
    condval_148 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || (((condval_146 == (uint8_t)0) && (condval_147 == (uint8_t)32)) && (condval_148 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_149;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_149 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_golden_tokens_shape)[0]);
  } else {
    condval_149 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_149)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_150;
  if ((_copy_dflash_decode_input_padding_golden_tokens_strides == NULL)) {
    condval_150 = 1;
  } else {
    condval_150 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_golden_tokens_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_golden_tokens_is_null || (condval_150 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_151;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_151 = (((DLTensor*)padding_golden_tokens_handle)[0].byte_offset);
  } else {
    condval_151 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || ((uint64_t)0 == condval_151)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_152;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_152 = (((DLTensor*)padding_golden_tokens_handle)[0].device.device_id);
  } else {
    condval_152 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || (condval_152 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_153;
  if (!_copy_dflash_decode_input_padding_golden_tokens_is_null) {
    condval_153 = (((DLTensor*)padding_golden_tokens_handle)[0].device.device_type);
  } else {
    condval_153 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_golden_tokens_is_null || (condval_153 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_golden_tokens_is_null || (padding_req_cnt == 0)) || !(padding_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_golden_tokens data pointer is NULL");
    return -1;
  }
  uint8_t condval_154;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_154 = (((DLTensor*)padding_sample_positions_handle)[0].dtype.code);
  } else {
    condval_154 = (uint8_t)0;
  }
  uint8_t condval_155;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_155 = (((DLTensor*)padding_sample_positions_handle)[0].dtype.bits);
  } else {
    condval_155 = (uint8_t)32;
  }
  uint16_t condval_156;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_156 = (((DLTensor*)padding_sample_positions_handle)[0].dtype.lanes);
  } else {
    condval_156 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || (((condval_154 == (uint8_t)0) && (condval_155 == (uint8_t)32)) && (condval_156 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_157;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_157 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_sample_positions_shape)[0]);
  } else {
    condval_157 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_157)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_158;
  if ((_copy_dflash_decode_input_padding_sample_positions_strides == NULL)) {
    condval_158 = 1;
  } else {
    condval_158 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_sample_positions_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_sample_positions_is_null || (condval_158 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_159;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_159 = (((DLTensor*)padding_sample_positions_handle)[0].byte_offset);
  } else {
    condval_159 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || ((uint64_t)0 == condval_159)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_160;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_160 = (((DLTensor*)padding_sample_positions_handle)[0].device.device_id);
  } else {
    condval_160 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || (condval_160 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_161;
  if (!_copy_dflash_decode_input_padding_sample_positions_is_null) {
    condval_161 = (((DLTensor*)padding_sample_positions_handle)[0].device.device_type);
  } else {
    condval_161 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_sample_positions_is_null || (condval_161 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_sample_positions_is_null || (padding_req_cnt == 0)) || !(padding_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_sample_positions data pointer is NULL");
    return -1;
  }
  uint8_t condval_162;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_162 = (((DLTensor*)padding_temperatures_handle)[0].dtype.code);
  } else {
    condval_162 = (uint8_t)2;
  }
  uint8_t condval_163;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_163 = (((DLTensor*)padding_temperatures_handle)[0].dtype.bits);
  } else {
    condval_163 = (uint8_t)32;
  }
  uint16_t condval_164;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_164 = (((DLTensor*)padding_temperatures_handle)[0].dtype.lanes);
  } else {
    condval_164 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || (((condval_162 == (uint8_t)2) && (condval_163 == (uint8_t)32)) && (condval_164 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_165;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_165 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_temperatures_shape)[0]);
  } else {
    condval_165 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_165)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_166;
  if ((_copy_dflash_decode_input_padding_temperatures_strides == NULL)) {
    condval_166 = 1;
  } else {
    condval_166 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_temperatures_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_temperatures_is_null || (condval_166 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_167;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_167 = (((DLTensor*)padding_temperatures_handle)[0].byte_offset);
  } else {
    condval_167 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || ((uint64_t)0 == condval_167)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_168;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_168 = (((DLTensor*)padding_temperatures_handle)[0].device.device_id);
  } else {
    condval_168 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || (condval_168 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_169;
  if (!_copy_dflash_decode_input_padding_temperatures_is_null) {
    condval_169 = (((DLTensor*)padding_temperatures_handle)[0].device.device_type);
  } else {
    condval_169 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_temperatures_is_null || (condval_169 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_temperatures_is_null || (padding_req_cnt == 0)) || !(padding_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_temperatures data pointer is NULL");
    return -1;
  }
  uint8_t condval_170;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_170 = (((DLTensor*)padding_top_ps_handle)[0].dtype.code);
  } else {
    condval_170 = (uint8_t)2;
  }
  uint8_t condval_171;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_171 = (((DLTensor*)padding_top_ps_handle)[0].dtype.bits);
  } else {
    condval_171 = (uint8_t)32;
  }
  uint16_t condval_172;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_172 = (((DLTensor*)padding_top_ps_handle)[0].dtype.lanes);
  } else {
    condval_172 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || (((condval_170 == (uint8_t)2) && (condval_171 == (uint8_t)32)) && (condval_172 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_173;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_173 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ps_shape)[0]);
  } else {
    condval_173 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_173)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_174;
  if ((_copy_dflash_decode_input_padding_top_ps_strides == NULL)) {
    condval_174 = 1;
  } else {
    condval_174 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ps_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_top_ps_is_null || (condval_174 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_175;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_175 = (((DLTensor*)padding_top_ps_handle)[0].byte_offset);
  } else {
    condval_175 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || ((uint64_t)0 == condval_175)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_176;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_176 = (((DLTensor*)padding_top_ps_handle)[0].device.device_id);
  } else {
    condval_176 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || (condval_176 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_177;
  if (!_copy_dflash_decode_input_padding_top_ps_is_null) {
    condval_177 = (((DLTensor*)padding_top_ps_handle)[0].device.device_type);
  } else {
    condval_177 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ps_is_null || (condval_177 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_top_ps_is_null || (padding_req_cnt == 0)) || !(padding_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ps data pointer is NULL");
    return -1;
  }
  uint8_t condval_178;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_178 = (((DLTensor*)padding_top_ks_handle)[0].dtype.code);
  } else {
    condval_178 = (uint8_t)0;
  }
  uint8_t condval_179;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_179 = (((DLTensor*)padding_top_ks_handle)[0].dtype.bits);
  } else {
    condval_179 = (uint8_t)32;
  }
  uint16_t condval_180;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_180 = (((DLTensor*)padding_top_ks_handle)[0].dtype.lanes);
  } else {
    condval_180 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || (((condval_178 == (uint8_t)0) && (condval_179 == (uint8_t)32)) && (condval_180 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_181;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_181 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ks_shape)[0]);
  } else {
    condval_181 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_181)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_182;
  if ((_copy_dflash_decode_input_padding_top_ks_strides == NULL)) {
    condval_182 = 1;
  } else {
    condval_182 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_top_ks_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_top_ks_is_null || (condval_182 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_183;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_183 = (((DLTensor*)padding_top_ks_handle)[0].byte_offset);
  } else {
    condval_183 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || ((uint64_t)0 == condval_183)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_184;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_184 = (((DLTensor*)padding_top_ks_handle)[0].device.device_id);
  } else {
    condval_184 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || (condval_184 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_185;
  if (!_copy_dflash_decode_input_padding_top_ks_is_null) {
    condval_185 = (((DLTensor*)padding_top_ks_handle)[0].device.device_type);
  } else {
    condval_185 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_top_ks_is_null || (condval_185 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_top_ks_is_null || (padding_req_cnt == 0)) || !(padding_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_top_ks data pointer is NULL");
    return -1;
  }
  uint8_t condval_186;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_186 = (((DLTensor*)padding_seq_seeds_handle)[0].dtype.code);
  } else {
    condval_186 = (uint8_t)1;
  }
  uint8_t condval_187;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_187 = (((DLTensor*)padding_seq_seeds_handle)[0].dtype.bits);
  } else {
    condval_187 = (uint8_t)64;
  }
  uint16_t condval_188;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_188 = (((DLTensor*)padding_seq_seeds_handle)[0].dtype.lanes);
  } else {
    condval_188 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || (((condval_186 == (uint8_t)1) && (condval_187 == (uint8_t)64)) && (condval_188 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  int32_t condval_189;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_189 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_seq_seeds_shape)[0]);
  } else {
    condval_189 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_189)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_190;
  if ((_copy_dflash_decode_input_padding_seq_seeds_strides == NULL)) {
    condval_190 = 1;
  } else {
    condval_190 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_seq_seeds_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_seq_seeds_is_null || (condval_190 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_191;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_191 = (((DLTensor*)padding_seq_seeds_handle)[0].byte_offset);
  } else {
    condval_191 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || ((uint64_t)0 == condval_191)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_192;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_192 = (((DLTensor*)padding_seq_seeds_handle)[0].device.device_id);
  } else {
    condval_192 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || (condval_192 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_193;
  if (!_copy_dflash_decode_input_padding_seq_seeds_is_null) {
    condval_193 = (((DLTensor*)padding_seq_seeds_handle)[0].device.device_type);
  } else {
    condval_193 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_seq_seeds_is_null || (condval_193 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_seq_seeds_is_null || (padding_req_cnt == 0)) || !(padding_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_seq_seeds data pointer is NULL");
    return -1;
  }
  uint8_t condval_194;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_194 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.code);
  } else {
    condval_194 = (uint8_t)0;
  }
  uint8_t condval_195;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_195 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.bits);
  } else {
    condval_195 = (uint8_t)32;
  }
  uint16_t condval_196;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_196 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].dtype.lanes);
  } else {
    condval_196 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (((condval_194 == (uint8_t)0) && (condval_195 == (uint8_t)32)) && (condval_196 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_197;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_197 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_mtp_info_write_slots_shape)[0]);
  } else {
    condval_197 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_padding_first_token_positions_shape)[0]) == condval_197)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_198;
  if ((_copy_dflash_decode_input_padding_mtp_info_write_slots_strides == NULL)) {
    condval_198 = 1;
  } else {
    condval_198 = ((int32_t)((int64_t*)_copy_dflash_decode_input_padding_mtp_info_write_slots_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (condval_198 == 1)) || (padding_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_199;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_199 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].byte_offset);
  } else {
    condval_199 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || ((uint64_t)0 == condval_199)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_200;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_200 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_id);
  } else {
    condval_200 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (condval_200 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_201;
  if (!_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null) {
    condval_201 = (((DLTensor*)padding_mtp_info_write_slots_handle)[0].device.device_type);
  } else {
    condval_201 = 0;
  }
  if (!((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (condval_201 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_padding_mtp_info_write_slots_is_null || (padding_req_cnt == 0)) || !(padding_mtp_info_write_slots == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input padding_mtp_info_write_slots data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)dst_first_token_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)dst_first_token_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)dst_first_token_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_first_token_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_202;
  if ((_copy_dflash_decode_input_dst_first_token_positions_strides == NULL)) {
    condval_202 = 1;
  } else {
    condval_202 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_strides)[0]);
  }
  if (!(((condval_202 == 1) || (dst_req_cnt == 1)))) {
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
  uint8_t condval_203;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_203 = (((DLTensor*)dst_last_valid_offset_handle)[0].dtype.code);
  } else {
    condval_203 = (uint8_t)0;
  }
  uint8_t condval_204;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_204 = (((DLTensor*)dst_last_valid_offset_handle)[0].dtype.bits);
  } else {
    condval_204 = (uint8_t)32;
  }
  uint16_t condval_205;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_205 = (((DLTensor*)dst_last_valid_offset_handle)[0].dtype.lanes);
  } else {
    condval_205 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (((condval_203 == (uint8_t)0) && (condval_204 == (uint8_t)32)) && (condval_205 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_206;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_206 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_last_valid_offset_shape)[0]);
  } else {
    condval_206 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_206)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_207;
  if ((_copy_dflash_decode_input_dst_last_valid_offset_strides == NULL)) {
    condval_207 = 1;
  } else {
    condval_207 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_last_valid_offset_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (condval_207 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_208;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_208 = (((DLTensor*)dst_last_valid_offset_handle)[0].byte_offset);
  } else {
    condval_208 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || ((uint64_t)0 == condval_208)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_209;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_209 = (((DLTensor*)dst_last_valid_offset_handle)[0].device.device_id);
  } else {
    condval_209 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (condval_209 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_210;
  if (!_copy_dflash_decode_input_dst_last_valid_offset_is_null) {
    condval_210 = (((DLTensor*)dst_last_valid_offset_handle)[0].device.device_type);
  } else {
    condval_210 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (condval_210 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_last_valid_offset_is_null || (dst_req_cnt == 0)) || !(dst_last_valid_offset == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_last_valid_offset data pointer is NULL");
    return -1;
  }
  uint8_t condval_211;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_211 = (((DLTensor*)dst_golden_tokens_handle)[0].dtype.code);
  } else {
    condval_211 = (uint8_t)0;
  }
  uint8_t condval_212;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_212 = (((DLTensor*)dst_golden_tokens_handle)[0].dtype.bits);
  } else {
    condval_212 = (uint8_t)32;
  }
  uint16_t condval_213;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_213 = (((DLTensor*)dst_golden_tokens_handle)[0].dtype.lanes);
  } else {
    condval_213 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || (((condval_211 == (uint8_t)0) && (condval_212 == (uint8_t)32)) && (condval_213 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_214;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_214 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_golden_tokens_shape)[0]);
  } else {
    condval_214 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_214)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_215;
  if ((_copy_dflash_decode_input_dst_golden_tokens_strides == NULL)) {
    condval_215 = 1;
  } else {
    condval_215 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_golden_tokens_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_golden_tokens_is_null || (condval_215 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_216;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_216 = (((DLTensor*)dst_golden_tokens_handle)[0].byte_offset);
  } else {
    condval_216 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || ((uint64_t)0 == condval_216)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_217;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_217 = (((DLTensor*)dst_golden_tokens_handle)[0].device.device_id);
  } else {
    condval_217 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || (condval_217 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_218;
  if (!_copy_dflash_decode_input_dst_golden_tokens_is_null) {
    condval_218 = (((DLTensor*)dst_golden_tokens_handle)[0].device.device_type);
  } else {
    condval_218 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_golden_tokens_is_null || (condval_218 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_golden_tokens_is_null || (dst_req_cnt == 0)) || !(dst_golden_tokens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_golden_tokens data pointer is NULL");
    return -1;
  }
  uint8_t condval_219;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_219 = (((DLTensor*)dst_sample_positions_handle)[0].dtype.code);
  } else {
    condval_219 = (uint8_t)0;
  }
  uint8_t condval_220;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_220 = (((DLTensor*)dst_sample_positions_handle)[0].dtype.bits);
  } else {
    condval_220 = (uint8_t)32;
  }
  uint16_t condval_221;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_221 = (((DLTensor*)dst_sample_positions_handle)[0].dtype.lanes);
  } else {
    condval_221 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || (((condval_219 == (uint8_t)0) && (condval_220 == (uint8_t)32)) && (condval_221 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_222;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_222 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_sample_positions_shape)[0]);
  } else {
    condval_222 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_222)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_223;
  if ((_copy_dflash_decode_input_dst_sample_positions_strides == NULL)) {
    condval_223 = 1;
  } else {
    condval_223 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_sample_positions_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_sample_positions_is_null || (condval_223 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_224;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_224 = (((DLTensor*)dst_sample_positions_handle)[0].byte_offset);
  } else {
    condval_224 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || ((uint64_t)0 == condval_224)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_225;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_225 = (((DLTensor*)dst_sample_positions_handle)[0].device.device_id);
  } else {
    condval_225 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || (condval_225 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_226;
  if (!_copy_dflash_decode_input_dst_sample_positions_is_null) {
    condval_226 = (((DLTensor*)dst_sample_positions_handle)[0].device.device_type);
  } else {
    condval_226 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_sample_positions_is_null || (condval_226 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_sample_positions_is_null || (dst_req_cnt == 0)) || !(dst_sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_sample_positions data pointer is NULL");
    return -1;
  }
  uint8_t condval_227;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_227 = (((DLTensor*)dst_temperatures_handle)[0].dtype.code);
  } else {
    condval_227 = (uint8_t)2;
  }
  uint8_t condval_228;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_228 = (((DLTensor*)dst_temperatures_handle)[0].dtype.bits);
  } else {
    condval_228 = (uint8_t)32;
  }
  uint16_t condval_229;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_229 = (((DLTensor*)dst_temperatures_handle)[0].dtype.lanes);
  } else {
    condval_229 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || (((condval_227 == (uint8_t)2) && (condval_228 == (uint8_t)32)) && (condval_229 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_230;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_230 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_temperatures_shape)[0]);
  } else {
    condval_230 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_230)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_231;
  if ((_copy_dflash_decode_input_dst_temperatures_strides == NULL)) {
    condval_231 = 1;
  } else {
    condval_231 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_temperatures_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_temperatures_is_null || (condval_231 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_232;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_232 = (((DLTensor*)dst_temperatures_handle)[0].byte_offset);
  } else {
    condval_232 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || ((uint64_t)0 == condval_232)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_233;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_233 = (((DLTensor*)dst_temperatures_handle)[0].device.device_id);
  } else {
    condval_233 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || (condval_233 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_234;
  if (!_copy_dflash_decode_input_dst_temperatures_is_null) {
    condval_234 = (((DLTensor*)dst_temperatures_handle)[0].device.device_type);
  } else {
    condval_234 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_temperatures_is_null || (condval_234 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_temperatures_is_null || (dst_req_cnt == 0)) || !(dst_temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_temperatures data pointer is NULL");
    return -1;
  }
  uint8_t condval_235;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_235 = (((DLTensor*)dst_top_ps_handle)[0].dtype.code);
  } else {
    condval_235 = (uint8_t)2;
  }
  uint8_t condval_236;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_236 = (((DLTensor*)dst_top_ps_handle)[0].dtype.bits);
  } else {
    condval_236 = (uint8_t)32;
  }
  uint16_t condval_237;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_237 = (((DLTensor*)dst_top_ps_handle)[0].dtype.lanes);
  } else {
    condval_237 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || (((condval_235 == (uint8_t)2) && (condval_236 == (uint8_t)32)) && (condval_237 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_238;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_238 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ps_shape)[0]);
  } else {
    condval_238 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_238)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_239;
  if ((_copy_dflash_decode_input_dst_top_ps_strides == NULL)) {
    condval_239 = 1;
  } else {
    condval_239 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ps_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_top_ps_is_null || (condval_239 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_240;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_240 = (((DLTensor*)dst_top_ps_handle)[0].byte_offset);
  } else {
    condval_240 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || ((uint64_t)0 == condval_240)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_241;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_241 = (((DLTensor*)dst_top_ps_handle)[0].device.device_id);
  } else {
    condval_241 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || (condval_241 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_242;
  if (!_copy_dflash_decode_input_dst_top_ps_is_null) {
    condval_242 = (((DLTensor*)dst_top_ps_handle)[0].device.device_type);
  } else {
    condval_242 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ps_is_null || (condval_242 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_top_ps_is_null || (dst_req_cnt == 0)) || !(dst_top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ps data pointer is NULL");
    return -1;
  }
  uint8_t condval_243;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_243 = (((DLTensor*)dst_top_ks_handle)[0].dtype.code);
  } else {
    condval_243 = (uint8_t)0;
  }
  uint8_t condval_244;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_244 = (((DLTensor*)dst_top_ks_handle)[0].dtype.bits);
  } else {
    condval_244 = (uint8_t)32;
  }
  uint16_t condval_245;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_245 = (((DLTensor*)dst_top_ks_handle)[0].dtype.lanes);
  } else {
    condval_245 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || (((condval_243 == (uint8_t)0) && (condval_244 == (uint8_t)32)) && (condval_245 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_246;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_246 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ks_shape)[0]);
  } else {
    condval_246 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_246)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_247;
  if ((_copy_dflash_decode_input_dst_top_ks_strides == NULL)) {
    condval_247 = 1;
  } else {
    condval_247 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_top_ks_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_top_ks_is_null || (condval_247 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_248;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_248 = (((DLTensor*)dst_top_ks_handle)[0].byte_offset);
  } else {
    condval_248 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || ((uint64_t)0 == condval_248)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_249;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_249 = (((DLTensor*)dst_top_ks_handle)[0].device.device_id);
  } else {
    condval_249 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || (condval_249 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_250;
  if (!_copy_dflash_decode_input_dst_top_ks_is_null) {
    condval_250 = (((DLTensor*)dst_top_ks_handle)[0].device.device_type);
  } else {
    condval_250 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_top_ks_is_null || (condval_250 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_top_ks_is_null || (dst_req_cnt == 0)) || !(dst_top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_top_ks data pointer is NULL");
    return -1;
  }
  uint8_t condval_251;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_251 = (((DLTensor*)dst_seq_seeds_handle)[0].dtype.code);
  } else {
    condval_251 = (uint8_t)1;
  }
  uint8_t condval_252;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_252 = (((DLTensor*)dst_seq_seeds_handle)[0].dtype.bits);
  } else {
    condval_252 = (uint8_t)64;
  }
  uint16_t condval_253;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_253 = (((DLTensor*)dst_seq_seeds_handle)[0].dtype.lanes);
  } else {
    condval_253 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || (((condval_251 == (uint8_t)1) && (condval_252 == (uint8_t)64)) && (condval_253 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  int32_t condval_254;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_254 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_seq_seeds_shape)[0]);
  } else {
    condval_254 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_254)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_255;
  if ((_copy_dflash_decode_input_dst_seq_seeds_strides == NULL)) {
    condval_255 = 1;
  } else {
    condval_255 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_seq_seeds_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_seq_seeds_is_null || (condval_255 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_256;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_256 = (((DLTensor*)dst_seq_seeds_handle)[0].byte_offset);
  } else {
    condval_256 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || ((uint64_t)0 == condval_256)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_257;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_257 = (((DLTensor*)dst_seq_seeds_handle)[0].device.device_id);
  } else {
    condval_257 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || (condval_257 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_258;
  if (!_copy_dflash_decode_input_dst_seq_seeds_is_null) {
    condval_258 = (((DLTensor*)dst_seq_seeds_handle)[0].device.device_type);
  } else {
    condval_258 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_seq_seeds_is_null || (condval_258 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_seq_seeds_is_null || (dst_req_cnt == 0)) || !(dst_seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_seq_seeds data pointer is NULL");
    return -1;
  }
  uint8_t condval_259;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_259 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.code);
  } else {
    condval_259 = (uint8_t)0;
  }
  uint8_t condval_260;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_260 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.bits);
  } else {
    condval_260 = (uint8_t)32;
  }
  uint16_t condval_261;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_261 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].dtype.lanes);
  } else {
    condval_261 = (uint16_t)1;
  }
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (((condval_259 == (uint8_t)0) && (condval_260 == (uint8_t)32)) && (condval_261 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_262;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_262 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_mtp_info_write_slots_shape)[0]);
  } else {
    condval_262 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (((int32_t)((int64_t*)_copy_dflash_decode_input_dst_first_token_positions_shape)[0]) == condval_262)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_263;
  if ((_copy_dflash_decode_input_dst_mtp_info_write_slots_strides == NULL)) {
    condval_263 = 1;
  } else {
    condval_263 = ((int32_t)((int64_t*)_copy_dflash_decode_input_dst_mtp_info_write_slots_strides)[0]);
  }
  if (!(((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (condval_263 == 1)) || (dst_req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_264;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_264 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].byte_offset);
  } else {
    condval_264 = (uint64_t)0;
  }
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || ((uint64_t)0 == condval_264)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_265;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_265 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_id);
  } else {
    condval_265 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (condval_265 == (((DLTensor*)src_first_token_positions_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_266;
  if (!_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null) {
    condval_266 = (((DLTensor*)dst_mtp_info_write_slots_handle)[0].device.device_type);
  } else {
    condval_266 = 0;
  }
  if (!((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (condval_266 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _copy_dflash_decode_input input dst_mtp_info_write_slots device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_copy_dflash_decode_input_dst_mtp_info_write_slots_is_null || (dst_req_cnt == 0)) || !(dst_mtp_info_write_slots == NULL)))) {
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
  if (padding_first_token_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = padding_first_token_positions;
  if (src_first_token_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = src_first_token_positions;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)dst_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)padding_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)src_req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)((dst_req_cnt + 127) >> 7));
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = (int64_t)0;
  if (_copy_dflash_decode_input_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_copy_dflash_decode_input_kernel", &_copy_dflash_decode_input_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_copy_dflash_decode_input_kernel_packed, (TVMFFIAny*) stack_ffi_any, 10, &result_2) != 0) {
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
