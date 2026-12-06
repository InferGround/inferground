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
static void* _compress_and_update_state_decode_kernel_packed = NULL;
static void* _compress_and_update_state_decode_kernel_1_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compress_and_update_state_decode(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__compress_and_update_state_decode(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[16];
  void* stack_ffi_any = stack;
  if (!((num_args == 6))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_compress_and_update_state_decode: num_args should be 6", (long long)(num_args), (long long)(6));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode: args pointer is NULL");
    return -1;
  }
  int32_t score_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((score_handle_type_index == 0) || (score_handle_type_index == 4)) || (score_handle_type_index == 7)) || (64 <= score_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input score expected pointer or tensor handle");
    return -1;
  }
  int32_t latent_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((latent_handle_type_index == 0) || (latent_handle_type_index == 4)) || (latent_handle_type_index == 7)) || (64 <= latent_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input latent expected pointer or tensor handle");
    return -1;
  }
  int32_t state_cache_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((state_cache_handle_type_index == 0) || (state_cache_handle_type_index == 4)) || (state_cache_handle_type_index == 7)) || (64 <= state_cache_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_cache expected pointer or tensor handle");
    return -1;
  }
  int32_t state_block_idx_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((state_block_idx_handle_type_index == 0) || (state_block_idx_handle_type_index == 4)) || (state_block_idx_handle_type_index == 7)) || (64 <= state_block_idx_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_block_idx expected pointer or tensor handle");
    return -1;
  }
  int32_t context_lens_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((context_lens_handle_type_index == 0) || (context_lens_handle_type_index == 4)) || (context_lens_handle_type_index == 7)) || (64 <= context_lens_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input context_lens expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_compressed_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((kv_compressed_handle_type_index == 0) || (kv_compressed_handle_type_index == 4)) || (kv_compressed_handle_type_index == 7)) || (64 <= kv_compressed_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input kv_compressed expected pointer or tensor handle");
    return -1;
  }
  void* score_handle = ((score_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* latent_handle = ((latent_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* state_cache_handle = ((state_cache_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* state_block_idx_handle = ((state_block_idx_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* context_lens_handle = ((context_lens_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* kv_compressed_handle = ((kv_compressed_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  bool _compress_and_update_state_decode_score_is_null = (score_handle == NULL);
  if (!(!_compress_and_update_state_decode_score_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.score is expected to have non-NULL pointer");
    return -1;
  }
  bool _compress_and_update_state_decode_latent_is_null = (latent_handle == NULL);
  if (!(!_compress_and_update_state_decode_latent_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.latent is expected to have non-NULL pointer");
    return -1;
  }
  bool _compress_and_update_state_decode_state_cache_is_null = (state_cache_handle == NULL);
  if (!(!_compress_and_update_state_decode_state_cache_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.state_cache is expected to have non-NULL pointer");
    return -1;
  }
  bool _compress_and_update_state_decode_state_block_idx_is_null = (state_block_idx_handle == NULL);
  if (!(!_compress_and_update_state_decode_state_block_idx_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.state_block_idx is expected to have non-NULL pointer");
    return -1;
  }
  bool _compress_and_update_state_decode_context_lens_is_null = (context_lens_handle == NULL);
  if (!(!_compress_and_update_state_decode_context_lens_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.context_lens is expected to have non-NULL pointer");
    return -1;
  }
  bool _compress_and_update_state_decode_kv_compressed_is_null = (kv_compressed_handle == NULL);
  if (!(!_compress_and_update_state_decode_kv_compressed_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_compress_and_update_state_decode.kv_compressed is expected to have non-NULL pointer");
    return -1;
  }
  void* _compress_and_update_state_decode_score_shape = (((DLTensor*)score_handle)[0].shape);
  void* _compress_and_update_state_decode_latent_shape = (((DLTensor*)latent_handle)[0].shape);
  void* _compress_and_update_state_decode_state_cache_shape = (((DLTensor*)state_cache_handle)[0].shape);
  void* _compress_and_update_state_decode_state_block_idx_shape = (((DLTensor*)state_block_idx_handle)[0].shape);
  void* _compress_and_update_state_decode_context_lens_shape = (((DLTensor*)context_lens_handle)[0].shape);
  void* _compress_and_update_state_decode_kv_compressed_shape = (((DLTensor*)kv_compressed_handle)[0].shape);
  if (!(((((DLTensor*)score_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input score ndim mismatch, expected 2", (long long)((((DLTensor*)score_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable total_q requires at least one non-null buffer among: _compress_and_update_state_decode.score, _compress_and_update_state_decode.latent, _compress_and_update_state_decode.state_block_idx, _compress_and_update_state_decode.context_lens, _compress_and_update_state_decode.kv_compressed");
    return -1;
  }
  int32_t total_q = ((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0]);
  void* _compress_and_update_state_decode_score_strides = (((DLTensor*)score_handle)[0].strides);
  int64_t condval;
  if ((_compress_and_update_state_decode_score_strides == NULL)) {
    condval = (int64_t)1;
  } else {
    condval = ((int64_t*)_compress_and_update_state_decode_score_strides)[0];
  }
  int64_t score_stride0 = condval;
  int32_t dev_id = (((DLTensor*)score_handle)[0].device.device_id);
  void* score = (((DLTensor*)score_handle)[0].data);
  if (!(((((DLTensor*)latent_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent ndim mismatch, expected 2", (long long)((((DLTensor*)latent_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compress_and_update_state_decode_latent_strides = (((DLTensor*)latent_handle)[0].strides);
  int64_t condval_1;
  if ((_compress_and_update_state_decode_latent_strides == NULL)) {
    condval_1 = (int64_t)1;
  } else {
    condval_1 = ((int64_t*)_compress_and_update_state_decode_latent_strides)[0];
  }
  int64_t latent_stride0 = condval_1;
  void* latent = (((DLTensor*)latent_handle)[0].data);
  if (!(((((DLTensor*)state_cache_handle)[0].ndim) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache ndim mismatch, expected 4", (long long)((((DLTensor*)state_cache_handle)[0].ndim)), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_state_slots = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[0]);
  int32_t state_cache_size = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[1]);
  void* _compress_and_update_state_decode_state_cache_strides = (((DLTensor*)state_cache_handle)[0].strides);
  int64_t condval_2;
  if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
    condval_2 = (int64_t)1;
  } else {
    condval_2 = ((int64_t*)_compress_and_update_state_decode_state_cache_strides)[0];
  }
  int64_t state_cache_stride0 = condval_2;
  void* state_cache = (((DLTensor*)state_cache_handle)[0].data);
  if (!(((((DLTensor*)state_block_idx_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_block_idx ndim mismatch, expected 1", (long long)((((DLTensor*)state_block_idx_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compress_and_update_state_decode_state_block_idx_strides = (((DLTensor*)state_block_idx_handle)[0].strides);
  void* state_block_idx = (((DLTensor*)state_block_idx_handle)[0].data);
  if (!(((((DLTensor*)context_lens_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input context_lens ndim mismatch, expected 1", (long long)((((DLTensor*)context_lens_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compress_and_update_state_decode_context_lens_strides = (((DLTensor*)context_lens_handle)[0].strides);
  void* context_lens = (((DLTensor*)context_lens_handle)[0].data);
  if (!(((((DLTensor*)kv_compressed_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed ndim mismatch, expected 2", (long long)((((DLTensor*)kv_compressed_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _compress_and_update_state_decode_kv_compressed_strides = (((DLTensor*)kv_compressed_handle)[0].strides);
  void* kv_compressed = (((DLTensor*)kv_compressed_handle)[0].data);
  if (!(((((((DLTensor*)score_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)score_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)score_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input score dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[1]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input score shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[1])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_3;
  if ((_compress_and_update_state_decode_score_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_compress_and_update_state_decode_score_strides)[1]);
  }
  if (!((condval_3 == 1))) {
    int32_t condval_4;
    if ((_compress_and_update_state_decode_score_strides == NULL)) {
      condval_4 = 1;
    } else {
      condval_4 = ((int32_t)((int64_t*)_compress_and_update_state_decode_score_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input score strides[1] violates packed ABI constraint", (long long)(condval_4), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)score_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input score byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)score_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)score_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input score device_type mismatch, expected cuda", (long long)((((DLTensor*)score_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(score == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input score data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)latent_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)latent_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)latent_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input latent dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0]) == ((int32_t)((int64_t*)_compress_and_update_state_decode_latent_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0])), (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_latent_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_latent_shape)[1]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_latent_shape)[1])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_5;
  if ((_compress_and_update_state_decode_latent_strides == NULL)) {
    condval_5 = 1;
  } else {
    condval_5 = ((int32_t)((int64_t*)_compress_and_update_state_decode_latent_strides)[1]);
  }
  if (!((condval_5 == 1))) {
    int32_t condval_6;
    if ((_compress_and_update_state_decode_latent_strides == NULL)) {
      condval_6 = 1;
    } else {
      condval_6 = ((int32_t)((int64_t*)_compress_and_update_state_decode_latent_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent strides[1] violates packed ABI constraint", (long long)(condval_6), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)latent_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)latent_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)latent_handle)[0].device.device_id) == (((DLTensor*)score_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent device_id violates packed ABI constraint", (long long)((((DLTensor*)latent_handle)[0].device.device_id)), (long long)((((DLTensor*)score_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)latent_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input latent device_type mismatch, expected cuda", (long long)((((DLTensor*)latent_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(latent == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input latent data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)state_cache_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)state_cache_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)state_cache_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_cache dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[2]) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[2])), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[3]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache shape[3] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_shape)[3])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_strides)[3]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_strides)[3]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache strides[3] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_strides)[2]);
  }
  if (!((condval_9 == 128))) {
    int32_t condval_10;
    if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
      condval_10 = 1;
    } else {
      condval_10 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache strides[2] violates packed ABI constraint", (long long)(condval_10), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_11;
  if ((_compress_and_update_state_decode_state_cache_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_cache_strides)[1]);
  }
  if (!(((condval_11 == 256) || (state_cache_size == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_cache strides[1] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_cache_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_cache_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_cache_handle)[0].device.device_id) == (((DLTensor*)score_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache device_id violates packed ABI constraint", (long long)((((DLTensor*)state_cache_handle)[0].device.device_id)), (long long)((((DLTensor*)score_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_cache_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_cache device_type mismatch, expected cuda", (long long)((((DLTensor*)state_cache_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((num_state_slots == 0) || (state_cache_size == 0)) || !(state_cache == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_cache data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)state_block_idx_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)state_block_idx_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)state_block_idx_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_block_idx dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0]) == ((int32_t)((int64_t*)_compress_and_update_state_decode_state_block_idx_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_block_idx shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0])), (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_state_block_idx_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_compress_and_update_state_decode_state_block_idx_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_compress_and_update_state_decode_state_block_idx_strides)[0]);
  }
  if (!(((condval_12 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_block_idx strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)state_block_idx_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_block_idx byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)state_block_idx_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_handle)[0].device.device_id) == (((DLTensor*)score_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_block_idx device_id violates packed ABI constraint", (long long)((((DLTensor*)state_block_idx_handle)[0].device.device_id)), (long long)((((DLTensor*)score_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)state_block_idx_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input state_block_idx device_type mismatch, expected cuda", (long long)((((DLTensor*)state_block_idx_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(state_block_idx == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input state_block_idx data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)context_lens_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)context_lens_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)context_lens_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input context_lens dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0]) == ((int32_t)((int64_t*)_compress_and_update_state_decode_context_lens_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input context_lens shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0])), (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_context_lens_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_13;
  if ((_compress_and_update_state_decode_context_lens_strides == NULL)) {
    condval_13 = 1;
  } else {
    condval_13 = ((int32_t)((int64_t*)_compress_and_update_state_decode_context_lens_strides)[0]);
  }
  if (!(((condval_13 == 1) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input context_lens strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)context_lens_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input context_lens byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)context_lens_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_id) == (((DLTensor*)score_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input context_lens device_id violates packed ABI constraint", (long long)((((DLTensor*)context_lens_handle)[0].device.device_id)), (long long)((((DLTensor*)score_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)context_lens_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input context_lens device_type mismatch, expected cuda", (long long)((((DLTensor*)context_lens_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(context_lens == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input context_lens data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_compressed_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)kv_compressed_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)kv_compressed_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input kv_compressed dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0]) == ((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_score_shape)[0])), (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_shape)[1]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_shape)[1])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_compress_and_update_state_decode_kv_compressed_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_strides)[1]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_compress_and_update_state_decode_kv_compressed_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed strides[1] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_compress_and_update_state_decode_kv_compressed_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_compress_and_update_state_decode_kv_compressed_strides)[0]);
  }
  if (!(((condval_16 == 128) || (total_q == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input kv_compressed strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_compressed_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_compressed_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_compressed_handle)[0].device.device_id) == (((DLTensor*)score_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_compressed_handle)[0].device.device_id)), (long long)((((DLTensor*)score_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_compressed_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _compress_and_update_state_decode input kv_compressed device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_compressed_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_q == 0) || !(kv_compressed == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _compress_and_update_state_decode input kv_compressed data pointer is NULL");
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
  if (!(((state_cache_stride0 % (int64_t)8) == (int64_t)0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((state_cache_stride0 % (int64_t)8)), (long long)((int64_t)0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((score_stride0 % (int64_t)8) == (int64_t)0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((score_stride0 % (int64_t)8)), (long long)((int64_t)0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((latent_stride0 % (int64_t)8) == (int64_t)0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assertion failed", (long long)((latent_stride0 % (int64_t)8)), (long long)((int64_t)0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (context_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = context_lens;
  if (kv_compressed == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv_compressed;
  if (latent == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = latent;
  if (score == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = score;
  if (state_block_idx == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = state_block_idx;
  if (state_cache == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = state_cache;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = latent_stride0;
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = score_stride0;
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)state_cache_size);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = state_cache_stride0;
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = (int64_t)0;
  if (_compress_and_update_state_decode_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_compress_and_update_state_decode_kernel", &_compress_and_update_state_decode_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_compress_and_update_state_decode_kernel_packed, (TVMFFIAny*) stack_ffi_any, 15, &result_2) != 0) {
    return -1;
  }
  if (context_lens == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = context_lens;
  if (kv_compressed == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv_compressed;
  if (state_block_idx == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = state_block_idx;
  if (state_cache == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = state_cache;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)state_cache_size);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = state_cache_stride0;
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)total_q);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)32);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = (int64_t)0;
  if (_compress_and_update_state_decode_kernel_1_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_compress_and_update_state_decode_kernel_1", &_compress_and_update_state_decode_kernel_1_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_3;
  result_3.type_index = kTVMFFINone;
  result_3.zero_padding = 0;
  result_3.v_int64 = 0;
  if (TVMFFIFunctionCall(_compress_and_update_state_decode_kernel_1_packed, (TVMFFIAny*) stack_ffi_any, 12, &result_3) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__compress_and_update_state_decode(self, args, num_args, result);
}
