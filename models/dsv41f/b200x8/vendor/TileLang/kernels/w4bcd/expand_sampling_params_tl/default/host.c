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
static void* _expand_sampling_params_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__expand_sampling_params(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__expand_sampling_params(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[19];
  void* stack_ffi_any = stack;
  if (!((num_args == 12))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_expand_sampling_params: num_args should be 12", (long long)(num_args), (long long)(12));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params: args pointer is NULL");
    return -1;
  }
  int32_t temperatures_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((temperatures_handle_type_index == 0) || (temperatures_handle_type_index == 4)) || (temperatures_handle_type_index == 7)) || (64 <= temperatures_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures expected pointer or tensor handle");
    return -1;
  }
  int32_t top_ps_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((top_ps_handle_type_index == 0) || (top_ps_handle_type_index == 4)) || (top_ps_handle_type_index == 7)) || (64 <= top_ps_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps expected pointer or tensor handle");
    return -1;
  }
  int32_t top_ks_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((top_ks_handle_type_index == 0) || (top_ks_handle_type_index == 4)) || (top_ks_handle_type_index == 7)) || (64 <= top_ks_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks expected pointer or tensor handle");
    return -1;
  }
  int32_t sample_positions_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((sample_positions_handle_type_index == 0) || (sample_positions_handle_type_index == 4)) || (sample_positions_handle_type_index == 7)) || (64 <= sample_positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions expected pointer or tensor handle");
    return -1;
  }
  int32_t seq_seeds_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((seq_seeds_handle_type_index == 0) || (seq_seeds_handle_type_index == 4)) || (seq_seeds_handle_type_index == 7)) || (64 <= seq_seeds_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds expected pointer or tensor handle");
    return -1;
  }
  int32_t row_to_req_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((row_to_req_handle_type_index == 0) || (row_to_req_handle_type_index == 4)) || (row_to_req_handle_type_index == 7)) || (64 <= row_to_req_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input row_to_req expected pointer or tensor handle");
    return -1;
  }
  int32_t local_step_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((local_step_handle_type_index == 0) || (local_step_handle_type_index == 4)) || (local_step_handle_type_index == 7)) || (64 <= local_step_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input local_step expected pointer or tensor handle");
    return -1;
  }
  int32_t temperatures_q_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((temperatures_q_handle_type_index == 0) || (temperatures_q_handle_type_index == 4)) || (temperatures_q_handle_type_index == 7)) || (64 <= temperatures_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures_q expected pointer or tensor handle");
    return -1;
  }
  int32_t top_ps_q_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((top_ps_q_handle_type_index == 0) || (top_ps_q_handle_type_index == 4)) || (top_ps_q_handle_type_index == 7)) || (64 <= top_ps_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps_q expected pointer or tensor handle");
    return -1;
  }
  int32_t top_ks_q_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((top_ks_q_handle_type_index == 0) || (top_ks_q_handle_type_index == 4)) || (top_ks_q_handle_type_index == 7)) || (64 <= top_ks_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks_q expected pointer or tensor handle");
    return -1;
  }
  int32_t sample_positions_q_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((sample_positions_q_handle_type_index == 0) || (sample_positions_q_handle_type_index == 4)) || (sample_positions_q_handle_type_index == 7)) || (64 <= sample_positions_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions_q expected pointer or tensor handle");
    return -1;
  }
  int32_t seq_seeds_q_handle_type_index = (((TVMFFIAny*)args)[11].type_index);
  if (!(((((seq_seeds_q_handle_type_index == 0) || (seq_seeds_q_handle_type_index == 4)) || (seq_seeds_q_handle_type_index == 7)) || (64 <= seq_seeds_q_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds_q expected pointer or tensor handle");
    return -1;
  }
  void* temperatures_handle = ((temperatures_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* top_ps_handle = ((top_ps_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* top_ks_handle = ((top_ks_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* sample_positions_handle = ((sample_positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* seq_seeds_handle = ((seq_seeds_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* row_to_req_handle = ((row_to_req_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* local_step_handle = ((local_step_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* temperatures_q_handle = ((temperatures_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* top_ps_q_handle = ((top_ps_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* top_ks_q_handle = ((top_ks_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* sample_positions_q_handle = ((sample_positions_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  void* seq_seeds_q_handle = ((seq_seeds_q_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[11].v_ptr) + 24)) : (((TVMFFIAny*)args)[11].v_ptr));
  bool _expand_sampling_params_temperatures_is_null = (temperatures_handle == NULL);
  if (!(!_expand_sampling_params_temperatures_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.temperatures is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_top_ps_is_null = (top_ps_handle == NULL);
  if (!(!_expand_sampling_params_top_ps_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.top_ps is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_top_ks_is_null = (top_ks_handle == NULL);
  if (!(!_expand_sampling_params_top_ks_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.top_ks is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_sample_positions_is_null = (sample_positions_handle == NULL);
  if (!(!_expand_sampling_params_sample_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.sample_positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_seq_seeds_is_null = (seq_seeds_handle == NULL);
  if (!(!_expand_sampling_params_seq_seeds_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.seq_seeds is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_row_to_req_is_null = (row_to_req_handle == NULL);
  if (!(!_expand_sampling_params_row_to_req_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.row_to_req is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_local_step_is_null = (local_step_handle == NULL);
  if (!(!_expand_sampling_params_local_step_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.local_step is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_temperatures_q_is_null = (temperatures_q_handle == NULL);
  if (!(!_expand_sampling_params_temperatures_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.temperatures_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_top_ps_q_is_null = (top_ps_q_handle == NULL);
  if (!(!_expand_sampling_params_top_ps_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.top_ps_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_top_ks_q_is_null = (top_ks_q_handle == NULL);
  if (!(!_expand_sampling_params_top_ks_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.top_ks_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_sample_positions_q_is_null = (sample_positions_q_handle == NULL);
  if (!(!_expand_sampling_params_sample_positions_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.sample_positions_q is expected to have non-NULL pointer");
    return -1;
  }
  bool _expand_sampling_params_seq_seeds_q_is_null = (seq_seeds_q_handle == NULL);
  if (!(!_expand_sampling_params_seq_seeds_q_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_expand_sampling_params.seq_seeds_q is expected to have non-NULL pointer");
    return -1;
  }
  void* _expand_sampling_params_temperatures_shape = (((DLTensor*)temperatures_handle)[0].shape);
  void* _expand_sampling_params_top_ps_shape = (((DLTensor*)top_ps_handle)[0].shape);
  void* _expand_sampling_params_top_ks_shape = (((DLTensor*)top_ks_handle)[0].shape);
  void* _expand_sampling_params_sample_positions_shape = (((DLTensor*)sample_positions_handle)[0].shape);
  void* _expand_sampling_params_seq_seeds_shape = (((DLTensor*)seq_seeds_handle)[0].shape);
  void* _expand_sampling_params_row_to_req_shape = (((DLTensor*)row_to_req_handle)[0].shape);
  void* _expand_sampling_params_local_step_shape = (((DLTensor*)local_step_handle)[0].shape);
  void* _expand_sampling_params_temperatures_q_shape = (((DLTensor*)temperatures_q_handle)[0].shape);
  void* _expand_sampling_params_top_ps_q_shape = (((DLTensor*)top_ps_q_handle)[0].shape);
  void* _expand_sampling_params_top_ks_q_shape = (((DLTensor*)top_ks_q_handle)[0].shape);
  void* _expand_sampling_params_sample_positions_q_shape = (((DLTensor*)sample_positions_q_handle)[0].shape);
  void* _expand_sampling_params_seq_seeds_q_shape = (((DLTensor*)seq_seeds_q_handle)[0].shape);
  if (!(((((DLTensor*)temperatures_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures ndim mismatch, expected 1", (long long)((((DLTensor*)temperatures_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable req_cnt requires at least one non-null buffer among: _expand_sampling_params.temperatures, _expand_sampling_params.top_ps, _expand_sampling_params.top_ks, _expand_sampling_params.sample_positions, _expand_sampling_params.seq_seeds");
    return -1;
  }
  int32_t req_cnt = ((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0]);
  void* _expand_sampling_params_temperatures_strides = (((DLTensor*)temperatures_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)temperatures_handle)[0].device.device_id);
  void* temperatures = (((DLTensor*)temperatures_handle)[0].data);
  if (!(((((DLTensor*)top_ps_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps ndim mismatch, expected 1", (long long)((((DLTensor*)top_ps_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_top_ps_strides = (((DLTensor*)top_ps_handle)[0].strides);
  void* top_ps = (((DLTensor*)top_ps_handle)[0].data);
  if (!(((((DLTensor*)top_ks_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks ndim mismatch, expected 1", (long long)((((DLTensor*)top_ks_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_top_ks_strides = (((DLTensor*)top_ks_handle)[0].strides);
  void* top_ks = (((DLTensor*)top_ks_handle)[0].data);
  if (!(((((DLTensor*)sample_positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions ndim mismatch, expected 1", (long long)((((DLTensor*)sample_positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_sample_positions_strides = (((DLTensor*)sample_positions_handle)[0].strides);
  void* sample_positions = (((DLTensor*)sample_positions_handle)[0].data);
  if (!(((((DLTensor*)seq_seeds_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds ndim mismatch, expected 1", (long long)((((DLTensor*)seq_seeds_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_seq_seeds_strides = (((DLTensor*)seq_seeds_handle)[0].strides);
  void* seq_seeds = (((DLTensor*)seq_seeds_handle)[0].data);
  if (!(((((DLTensor*)row_to_req_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input row_to_req ndim mismatch, expected 1", (long long)((((DLTensor*)row_to_req_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _expand_sampling_params.row_to_req, _expand_sampling_params.local_step, _expand_sampling_params.temperatures_q, _expand_sampling_params.top_ps_q, _expand_sampling_params.top_ks_q, _expand_sampling_params.sample_positions_q, _expand_sampling_params.seq_seeds_q");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]);
  void* _expand_sampling_params_row_to_req_strides = (((DLTensor*)row_to_req_handle)[0].strides);
  void* row_to_req = (((DLTensor*)row_to_req_handle)[0].data);
  if (!(((((DLTensor*)local_step_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input local_step ndim mismatch, expected 1", (long long)((((DLTensor*)local_step_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_local_step_strides = (((DLTensor*)local_step_handle)[0].strides);
  void* local_step = (((DLTensor*)local_step_handle)[0].data);
  if (!(((((DLTensor*)temperatures_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures_q ndim mismatch, expected 1", (long long)((((DLTensor*)temperatures_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_temperatures_q_strides = (((DLTensor*)temperatures_q_handle)[0].strides);
  void* temperatures_q = (((DLTensor*)temperatures_q_handle)[0].data);
  if (!(((((DLTensor*)top_ps_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps_q ndim mismatch, expected 1", (long long)((((DLTensor*)top_ps_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_top_ps_q_strides = (((DLTensor*)top_ps_q_handle)[0].strides);
  void* top_ps_q = (((DLTensor*)top_ps_q_handle)[0].data);
  if (!(((((DLTensor*)top_ks_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks_q ndim mismatch, expected 1", (long long)((((DLTensor*)top_ks_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_top_ks_q_strides = (((DLTensor*)top_ks_q_handle)[0].strides);
  void* top_ks_q = (((DLTensor*)top_ks_q_handle)[0].data);
  if (!(((((DLTensor*)sample_positions_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions_q ndim mismatch, expected 1", (long long)((((DLTensor*)sample_positions_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_sample_positions_q_strides = (((DLTensor*)sample_positions_q_handle)[0].strides);
  void* sample_positions_q = (((DLTensor*)sample_positions_q_handle)[0].data);
  if (!(((((DLTensor*)seq_seeds_q_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds_q ndim mismatch, expected 1", (long long)((((DLTensor*)seq_seeds_q_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _expand_sampling_params_seq_seeds_q_strides = (((DLTensor*)seq_seeds_q_handle)[0].strides);
  void* seq_seeds_q = (((DLTensor*)seq_seeds_q_handle)[0].data);
  if (!(((((((DLTensor*)temperatures_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)temperatures_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)temperatures_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval;
  if ((_expand_sampling_params_temperatures_strides == NULL)) {
    condval = 1;
  } else {
    condval = ((int32_t)((int64_t*)_expand_sampling_params_temperatures_strides)[0]);
  }
  if (!(((condval == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)temperatures_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)temperatures_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)temperatures_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures device_type mismatch, expected cuda", (long long)((((DLTensor*)temperatures_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(temperatures == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_ps_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)top_ps_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_ps_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_top_ps_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_top_ps_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_1;
  if ((_expand_sampling_params_top_ps_strides == NULL)) {
    condval_1 = 1;
  } else {
    condval_1 = ((int32_t)((int64_t*)_expand_sampling_params_top_ps_strides)[0]);
  }
  if (!(((condval_1 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_ps_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_ps_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ps_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps device_id violates packed ABI constraint", (long long)((((DLTensor*)top_ps_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ps_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps device_type mismatch, expected cuda", (long long)((((DLTensor*)top_ps_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(top_ps == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_ks_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)top_ks_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_ks_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_top_ks_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_top_ks_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_2;
  if ((_expand_sampling_params_top_ks_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_expand_sampling_params_top_ks_strides)[0]);
  }
  if (!(((condval_2 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_ks_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_ks_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ks_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks device_id violates packed ABI constraint", (long long)((((DLTensor*)top_ks_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ks_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks device_type mismatch, expected cuda", (long long)((((DLTensor*)top_ks_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(top_ks == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sample_positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sample_positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sample_positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_sample_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_sample_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_expand_sampling_params_sample_positions_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_expand_sampling_params_sample_positions_strides)[0]);
  }
  if (!(((condval_3 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sample_positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sample_positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions device_id violates packed ABI constraint", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions device_type mismatch, expected cuda", (long long)((((DLTensor*)sample_positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(sample_positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seq_seeds_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)seq_seeds_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)seq_seeds_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_temperatures_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_expand_sampling_params_seq_seeds_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_strides)[0]);
  }
  if (!(((condval_4 == 1) || (req_cnt == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seq_seeds_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seq_seeds_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds device_id violates packed ABI constraint", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds device_type mismatch, expected cuda", (long long)((((DLTensor*)seq_seeds_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((req_cnt == 0) || !(seq_seeds == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)row_to_req_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)row_to_req_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)row_to_req_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input row_to_req dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_5;
  if ((_expand_sampling_params_row_to_req_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_expand_sampling_params_row_to_req_strides)[0]);
  }
  if (!(((condval_5 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input row_to_req strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)row_to_req_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input row_to_req byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)row_to_req_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input row_to_req device_id violates packed ABI constraint", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)row_to_req_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input row_to_req device_type mismatch, expected cuda", (long long)((((DLTensor*)row_to_req_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(row_to_req == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input row_to_req data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)local_step_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)local_step_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)local_step_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input local_step dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_local_step_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input local_step shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_local_step_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_expand_sampling_params_local_step_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_expand_sampling_params_local_step_strides)[0]);
  }
  if (!(((condval_6 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input local_step strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)local_step_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input local_step byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)local_step_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)local_step_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input local_step device_id violates packed ABI constraint", (long long)((((DLTensor*)local_step_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)local_step_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input local_step device_type mismatch, expected cuda", (long long)((((DLTensor*)local_step_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(local_step == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input local_step data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)temperatures_q_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)temperatures_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)temperatures_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures_q dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_temperatures_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_temperatures_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_expand_sampling_params_temperatures_q_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_expand_sampling_params_temperatures_q_strides)[0]);
  }
  if (!(((condval_7 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)temperatures_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)temperatures_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)temperatures_q_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures_q device_id violates packed ABI constraint", (long long)((((DLTensor*)temperatures_q_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)temperatures_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input temperatures_q device_type mismatch, expected cuda", (long long)((((DLTensor*)temperatures_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(temperatures_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input temperatures_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_ps_q_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)top_ps_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_ps_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps_q dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_top_ps_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_top_ps_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_8;
  if ((_expand_sampling_params_top_ps_q_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_expand_sampling_params_top_ps_q_strides)[0]);
  }
  if (!(((condval_8 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_ps_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_ps_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ps_q_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps_q device_id violates packed ABI constraint", (long long)((((DLTensor*)top_ps_q_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ps_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ps_q device_type mismatch, expected cuda", (long long)((((DLTensor*)top_ps_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(top_ps_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ps_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)top_ks_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)top_ks_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)top_ks_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_top_ks_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_top_ks_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_expand_sampling_params_top_ks_q_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_expand_sampling_params_top_ks_q_strides)[0]);
  }
  if (!(((condval_9 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)top_ks_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)top_ks_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ks_q_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks_q device_id violates packed ABI constraint", (long long)((((DLTensor*)top_ks_q_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)top_ks_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input top_ks_q device_type mismatch, expected cuda", (long long)((((DLTensor*)top_ks_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(top_ks_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input top_ks_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sample_positions_q_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)sample_positions_q_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sample_positions_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions_q dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_sample_positions_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_sample_positions_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_10;
  if ((_expand_sampling_params_sample_positions_q_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_expand_sampling_params_sample_positions_q_strides)[0]);
  }
  if (!(((condval_10 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sample_positions_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sample_positions_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_q_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions_q device_id violates packed ABI constraint", (long long)((((DLTensor*)sample_positions_q_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sample_positions_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input sample_positions_q device_type mismatch, expected cuda", (long long)((((DLTensor*)sample_positions_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(sample_positions_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input sample_positions_q data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)seq_seeds_q_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)seq_seeds_q_handle)[0].dtype.bits) == (uint8_t)64)) && ((((DLTensor*)seq_seeds_q_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds_q dtype mismatch, expected uint64");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0]) == ((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_q_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds_q shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_expand_sampling_params_row_to_req_shape)[0])), (long long)(((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_q_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_expand_sampling_params_seq_seeds_q_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_expand_sampling_params_seq_seeds_q_strides)[0]);
  }
  if (!(((condval_11 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds_q strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)seq_seeds_q_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds_q byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)seq_seeds_q_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_q_handle)[0].device.device_id) == (((DLTensor*)temperatures_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds_q device_id violates packed ABI constraint", (long long)((((DLTensor*)seq_seeds_q_handle)[0].device.device_id)), (long long)((((DLTensor*)temperatures_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)seq_seeds_q_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _expand_sampling_params input seq_seeds_q device_type mismatch, expected cuda", (long long)((((DLTensor*)seq_seeds_q_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(seq_seeds_q == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _expand_sampling_params input seq_seeds_q data pointer is NULL");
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
  if (local_step == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = local_step;
  if (row_to_req == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = row_to_req;
  if (sample_positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = sample_positions;
  if (sample_positions_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = sample_positions_q;
  if (seq_seeds == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = seq_seeds;
  if (seq_seeds_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = seq_seeds_q;
  if (temperatures == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = temperatures;
  if (temperatures_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = temperatures_q;
  if (top_ks == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = top_ks;
  if (top_ks_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_ptr) = top_ks_q;
  if (top_ps == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_ptr) = top_ps;
  if (top_ps_q == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_ptr) = top_ps_q;
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)req_cnt);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)((total_q + 63) >> 6));
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)64);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = (int64_t)0;
  if (_expand_sampling_params_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_expand_sampling_params_kernel", &_expand_sampling_params_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_expand_sampling_params_kernel_packed, (TVMFFIAny*) stack_ffi_any, 18, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__expand_sampling_params(self, args, num_args, result);
}
