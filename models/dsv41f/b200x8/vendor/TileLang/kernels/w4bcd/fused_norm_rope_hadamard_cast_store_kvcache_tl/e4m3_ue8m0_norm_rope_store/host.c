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
static void* _fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__fused_norm_rope_hadamard_cast_store_kvcache(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__fused_norm_rope_hadamard_cast_store_kvcache(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[22];
  void* stack_ffi_any = stack;
  if (!((num_args == 11))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_fused_norm_rope_hadamard_cast_store_kvcache: num_args should be 11", (long long)(num_args), (long long)(11));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache: args pointer is NULL");
    return -1;
  }
  int32_t x_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((x_handle_type_index == 0) || (x_handle_type_index == 4)) || (x_handle_type_index == 7)) || (64 <= x_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x expected pointer or tensor handle");
    return -1;
  }
  int32_t weight_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((weight_handle_type_index == 0) || (weight_handle_type_index == 4)) || (weight_handle_type_index == 7)) || (64 <= weight_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight expected pointer or tensor handle");
    return -1;
  }
  int32_t positions_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((positions_handle_type_index == 0) || (positions_handle_type_index == 4)) || (positions_handle_type_index == 7)) || (64 <= positions_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions expected pointer or tensor handle");
    return -1;
  }
  int32_t cos_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((cos_handle_type_index == 0) || (cos_handle_type_index == 4)) || (cos_handle_type_index == 7)) || (64 <= cos_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos expected pointer or tensor handle");
    return -1;
  }
  int32_t sin_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((sin_handle_type_index == 0) || (sin_handle_type_index == 4)) || (sin_handle_type_index == 7)) || (64 <= sin_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin expected pointer or tensor handle");
    return -1;
  }
  int32_t out_bf16_handle_type_index = (((TVMFFIAny*)args)[5].type_index);
  if (!(((((out_bf16_handle_type_index == 0) || (out_bf16_handle_type_index == 4)) || (out_bf16_handle_type_index == 7)) || (64 <= out_bf16_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 expected pointer or tensor handle");
    return -1;
  }
  int32_t out_quant_handle_type_index = (((TVMFFIAny*)args)[6].type_index);
  if (!(((((out_quant_handle_type_index == 0) || (out_quant_handle_type_index == 4)) || (out_quant_handle_type_index == 7)) || (64 <= out_quant_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant expected pointer or tensor handle");
    return -1;
  }
  int32_t out_sf_handle_type_index = (((TVMFFIAny*)args)[7].type_index);
  if (!(((((out_sf_handle_type_index == 0) || (out_sf_handle_type_index == 4)) || (out_sf_handle_type_index == 7)) || (64 <= out_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf expected pointer or tensor handle");
    return -1;
  }
  int32_t cache_quant_handle_type_index = (((TVMFFIAny*)args)[8].type_index);
  if (!(((((cache_quant_handle_type_index == 0) || (cache_quant_handle_type_index == 4)) || (cache_quant_handle_type_index == 7)) || (64 <= cache_quant_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant expected pointer or tensor handle");
    return -1;
  }
  int32_t cache_sf_handle_type_index = (((TVMFFIAny*)args)[9].type_index);
  if (!(((((cache_sf_handle_type_index == 0) || (cache_sf_handle_type_index == 4)) || (cache_sf_handle_type_index == 7)) || (64 <= cache_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf expected pointer or tensor handle");
    return -1;
  }
  int32_t slot_mapping_handle_type_index = (((TVMFFIAny*)args)[10].type_index);
  if (!(((((slot_mapping_handle_type_index == 0) || (slot_mapping_handle_type_index == 4)) || (slot_mapping_handle_type_index == 7)) || (64 <= slot_mapping_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping expected pointer or tensor handle");
    return -1;
  }
  void* x_handle = ((x_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* weight_handle = ((weight_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* positions_handle = ((positions_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* cos_handle = ((cos_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* sin_handle = ((sin_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  void* out_bf16_handle = ((out_bf16_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[5].v_ptr) + 24)) : (((TVMFFIAny*)args)[5].v_ptr));
  void* out_quant_handle = ((out_quant_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[6].v_ptr) + 24)) : (((TVMFFIAny*)args)[6].v_ptr));
  void* out_sf_handle = ((out_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[7].v_ptr) + 24)) : (((TVMFFIAny*)args)[7].v_ptr));
  void* cache_quant_handle = ((cache_quant_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[8].v_ptr) + 24)) : (((TVMFFIAny*)args)[8].v_ptr));
  void* cache_sf_handle = ((cache_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[9].v_ptr) + 24)) : (((TVMFFIAny*)args)[9].v_ptr));
  void* slot_mapping_handle = ((slot_mapping_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[10].v_ptr) + 24)) : (((TVMFFIAny*)args)[10].v_ptr));
  bool _fused_norm_rope_hadamard_cast_store_kvcache_x_is_null = (x_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_x_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.x is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_weight_is_null = (weight_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_weight_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.weight is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null = (positions_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.positions is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null = (cos_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.cos is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null = (sin_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.sin is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_is_null = (out_bf16_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.out_bf16 is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null = (out_quant_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null = (out_sf_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null = (cache_quant_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.cache_quant is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null = (cache_sf_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.cache_sf is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null = (slot_mapping_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.slot_mapping is expected to have non-NULL pointer");
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_x_shape = (((DLTensor*)x_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_weight_shape = (((DLTensor*)weight_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_positions_shape = (((DLTensor*)positions_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cos_shape = (((DLTensor*)cos_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_sin_shape = (((DLTensor*)sin_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape = (((DLTensor*)out_bf16_handle)[0].shape);
  void* condval;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval = (((DLTensor*)out_quant_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape = condval;
  void* condval_1;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_1 = (((DLTensor*)out_sf_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape = condval_1;
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape = (((DLTensor*)cache_quant_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape = (((DLTensor*)cache_sf_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_shape = (((DLTensor*)slot_mapping_handle)[0].shape);
  if (!(((((DLTensor*)x_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x ndim mismatch, expected 3", (long long)((((DLTensor*)x_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable n requires at least one non-null buffer among: _fused_norm_rope_hadamard_cast_store_kvcache.x, _fused_norm_rope_hadamard_cast_store_kvcache.positions, _fused_norm_rope_hadamard_cast_store_kvcache.out_bf16, _fused_norm_rope_hadamard_cast_store_kvcache.out_quant, _fused_norm_rope_hadamard_cast_store_kvcache.out_sf, _fused_norm_rope_hadamard_cast_store_kvcache.slot_mapping");
    return -1;
  }
  int32_t n = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_x_strides = (((DLTensor*)x_handle)[0].strides);
  int32_t condval_2;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_2 = 1;
  } else {
    condval_2 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[1]);
  }
  int32_t x_stride_h = condval_2;
  int32_t condval_3;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[0]);
  }
  int32_t x_stride_n = condval_3;
  int32_t dev_id = (((DLTensor*)x_handle)[0].device.device_id);
  void* x = (((DLTensor*)x_handle)[0].data);
  if (!(((((DLTensor*)weight_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight ndim mismatch, expected 1", (long long)((((DLTensor*)weight_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_weight_strides = (((DLTensor*)weight_handle)[0].strides);
  void* weight = (((DLTensor*)weight_handle)[0].data);
  if (!(((((DLTensor*)positions_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions ndim mismatch, expected 1", (long long)((((DLTensor*)positions_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_positions_strides = (((DLTensor*)positions_handle)[0].strides);
  void* positions = (((DLTensor*)positions_handle)[0].data);
  if (!(((((DLTensor*)cos_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos ndim mismatch, expected 2", (long long)((((DLTensor*)cos_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t seqlen_ro = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[0]);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cos_strides = (((DLTensor*)cos_handle)[0].strides);
  int32_t condval_4;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  int32_t cos_sin_stride = condval_4;
  void* cos = (((DLTensor*)cos_handle)[0].data);
  if (!(((((DLTensor*)sin_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin ndim mismatch, expected 2", (long long)((((DLTensor*)sin_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_sin_strides = (((DLTensor*)sin_handle)[0].strides);
  void* sin = (((DLTensor*)sin_handle)[0].data);
  if (!(((((DLTensor*)out_bf16_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 ndim mismatch, expected 3", (long long)((((DLTensor*)out_bf16_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides = (((DLTensor*)out_bf16_handle)[0].strides);
  void* out_bf16 = (((DLTensor*)out_bf16_handle)[0].data);
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || ((((DLTensor*)out_quant_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant ndim mismatch, expected 3");
    return -1;
  }
  void* condval_5;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_5 = (((DLTensor*)out_quant_handle)[0].strides);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__2)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides = condval_5;
  void* condval_6;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_6 = (((DLTensor*)out_quant_handle)[0].data);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__3)));
  }
  void* out_quant = condval_6;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || ((((DLTensor*)out_sf_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf ndim mismatch, expected 3");
    return -1;
  }
  void* condval_7;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_7 = (((DLTensor*)out_sf_handle)[0].strides);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__4)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides = condval_7;
  void* condval_8;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_8 = (((DLTensor*)out_sf_handle)[0].data);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_8 = (*(void* *)(&(v__5)));
  }
  void* out_sf = condval_8;
  if (!(((((DLTensor*)cache_quant_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant ndim mismatch, expected 3", (long long)((((DLTensor*)cache_quant_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Symbolic shape variable num_blocks requires at least one non-null buffer among: _fused_norm_rope_hadamard_cast_store_kvcache.cache_quant, _fused_norm_rope_hadamard_cast_store_kvcache.cache_sf");
    return -1;
  }
  int32_t num_blocks = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[0]);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides = (((DLTensor*)cache_quant_handle)[0].strides);
  int32_t condval_9;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[1]);
  }
  int32_t stride_cache_quant = condval_9;
  int32_t condval_10;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_10 = 1;
  } else {
    condval_10 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[0]);
  }
  int32_t stride_cache_sf_block = condval_10;
  void* cache_quant = (((DLTensor*)cache_quant_handle)[0].data);
  if (!(((((DLTensor*)cache_sf_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf ndim mismatch, expected 3", (long long)((((DLTensor*)cache_sf_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides = (((DLTensor*)cache_sf_handle)[0].strides);
  int32_t condval_11;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
    condval_11 = 1;
  } else {
    condval_11 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[1]);
  }
  int32_t stride_cache_sf = condval_11;
  void* cache_sf = (((DLTensor*)cache_sf_handle)[0].data);
  if (!(((((DLTensor*)slot_mapping_handle)[0].ndim) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping ndim mismatch, expected 1", (long long)((((DLTensor*)slot_mapping_handle)[0].ndim)), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides = (((DLTensor*)slot_mapping_handle)[0].strides);
  void* slot_mapping = (((DLTensor*)slot_mapping_handle)[0].data);
  if (!(((((((DLTensor*)x_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)x_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)x_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[2]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[2])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_12;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_12 = 1;
  } else {
    condval_12 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[2]);
  }
  if (!((condval_12 == 1))) {
    int32_t condval_13;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
      condval_13 = 1;
    } else {
      condval_13 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x strides[2] violates packed ABI constraint", (long long)(condval_13), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)x_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)x_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)x_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x device_type mismatch, expected cuda", (long long)((((DLTensor*)x_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(x == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)weight_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)weight_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)weight_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_shape)[0]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_shape)[0])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_14;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides == NULL)) {
    condval_14 = 1;
  } else {
    condval_14 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides)[0]);
  }
  if (!((condval_14 == 1))) {
    int32_t condval_15;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides == NULL)) {
      condval_15 = 1;
    } else {
      condval_15 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight strides[0] violates packed ABI constraint", (long long)(condval_15), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)weight_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)weight_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight device_id violates packed ABI constraint", (long long)((((DLTensor*)weight_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)weight_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight device_type mismatch, expected cuda", (long long)((((DLTensor*)weight_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(weight == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)positions_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)positions_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)positions_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_positions_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_positions_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_16;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_positions_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_positions_strides)[0]);
  }
  if (!(((condval_16 == 1) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)positions_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)positions_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions device_id violates packed ABI constraint", (long long)((((DLTensor*)positions_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)positions_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions device_type mismatch, expected cuda", (long long)((((DLTensor*)positions_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cos_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)cos_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)cos_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[1]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[1])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_17;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_17 = 1;
  } else {
    condval_17 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[1]);
  }
  if (!((condval_17 == 1))) {
    int32_t condval_18;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
      condval_18 = 1;
    } else {
      condval_18 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos strides[1] violates packed ABI constraint", (long long)(condval_18), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cos_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cos_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cos_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos device_id violates packed ABI constraint", (long long)((((DLTensor*)cos_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cos_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos device_type mismatch, expected cuda", (long long)((((DLTensor*)cos_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((seqlen_ro == 0) || !(cos == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)sin_handle)[0].dtype.code) == (uint8_t)2) && ((((DLTensor*)sin_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)sin_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin dtype mismatch, expected float32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[0]) == ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[1]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[1])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_19;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides == NULL)) {
    condval_19 = 1;
  } else {
    condval_19 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides)[1]);
  }
  if (!((condval_19 == 1))) {
    int32_t condval_20;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides == NULL)) {
      condval_20 = 1;
    } else {
      condval_20 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin strides[1] violates packed ABI constraint", (long long)(condval_20), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_21;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_21 = 1;
  } else {
    condval_21 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  int32_t condval_22;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides == NULL)) {
    condval_22 = 1;
  } else {
    condval_22 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides)[0]);
  }
  int32_t condval_23;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_23 = 1;
  } else {
    condval_23 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  if (!((((condval_21 == condval_22) || (condval_23 == 0)) || (seqlen_ro == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)sin_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)sin_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sin_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin device_id violates packed ABI constraint", (long long)((((DLTensor*)sin_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)sin_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin device_type mismatch, expected cuda", (long long)((((DLTensor*)sin_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((seqlen_ro == 0) || !(sin == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)out_bf16_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)out_bf16_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)out_bf16_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[1]) == 1))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[1])), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[2]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[2])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
    condval_24 = 1;
  } else {
    condval_24 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[2]);
  }
  if (!((condval_24 == 1))) {
    int32_t condval_25;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
      condval_25 = 1;
    } else {
      condval_25 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 strides[2] violates packed ABI constraint", (long long)(condval_25), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_26;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[0]);
  }
  if (!(((condval_26 == 512) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)out_bf16_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)out_bf16_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_bf16_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 device_id violates packed ABI constraint", (long long)((((DLTensor*)out_bf16_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)out_bf16_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 device_type mismatch, expected cuda", (long long)((((DLTensor*)out_bf16_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(out_bf16 == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 data pointer is NULL");
    return -1;
  }
  uint8_t condval_27;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_27 = (((DLTensor*)out_quant_handle)[0].dtype.code);
  } else {
    condval_27 = (uint8_t)10;
  }
  uint8_t condval_28;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_28 = (((DLTensor*)out_quant_handle)[0].dtype.bits);
  } else {
    condval_28 = (uint8_t)8;
  }
  uint16_t condval_29;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_29 = (((DLTensor*)out_quant_handle)[0].dtype.lanes);
  } else {
    condval_29 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (((condval_27 == (uint8_t)10) && (condval_28 == (uint8_t)8)) && (condval_29 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant dtype mismatch, expected float8_e4m3fn");
    return -1;
  }
  int32_t condval_30;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_30 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[0]);
  } else {
    condval_30 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_30)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_31;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_31 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[1]);
  } else {
    condval_31 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_31 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_32;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_32 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[2]);
  } else {
    condval_32 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_32 == 512)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_33;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides == NULL)) {
    condval_33 = 1;
  } else {
    condval_33 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides)[2]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_33 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_34;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides == NULL)) {
    condval_34 = 1;
  } else {
    condval_34 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_34 == 512)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_35;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_35 = (((DLTensor*)out_quant_handle)[0].byte_offset);
  } else {
    condval_35 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || ((uint64_t)0 == condval_35)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_36;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_36 = (((DLTensor*)out_quant_handle)[0].device.device_id);
  } else {
    condval_36 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_36 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_37;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_37 = (((DLTensor*)out_quant_handle)[0].device.device_type);
  } else {
    condval_37 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_37 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (n == 0)) || !(out_quant == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant data pointer is NULL");
    return -1;
  }
  uint8_t condval_38;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_38 = (((DLTensor*)out_sf_handle)[0].dtype.code);
  } else {
    condval_38 = (uint8_t)1;
  }
  uint8_t condval_39;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_39 = (((DLTensor*)out_sf_handle)[0].dtype.bits);
  } else {
    condval_39 = (uint8_t)8;
  }
  uint16_t condval_40;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_40 = (((DLTensor*)out_sf_handle)[0].dtype.lanes);
  } else {
    condval_40 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (((condval_38 == (uint8_t)1) && (condval_39 == (uint8_t)8)) && (condval_40 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf dtype mismatch, expected uint8");
    return -1;
  }
  int32_t condval_41;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_41 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[0]);
  } else {
    condval_41 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_41)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_42;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_42 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[1]);
  } else {
    condval_42 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_42 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_43;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_43 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[2]);
  } else {
    condval_43 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_43 == 16)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_44;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides == NULL)) {
    condval_44 = 1;
  } else {
    condval_44 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides)[2]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_44 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_45;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides == NULL)) {
    condval_45 = 1;
  } else {
    condval_45 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_45 == 16)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_46;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_46 = (((DLTensor*)out_sf_handle)[0].byte_offset);
  } else {
    condval_46 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || ((uint64_t)0 == condval_46)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_47;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_47 = (((DLTensor*)out_sf_handle)[0].device.device_id);
  } else {
    condval_47 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_47 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_48;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_48 = (((DLTensor*)out_sf_handle)[0].device.device_type);
  } else {
    condval_48 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_48 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (n == 0)) || !(out_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cache_quant_handle)[0].dtype.code) == (uint8_t)10) && ((((DLTensor*)cache_quant_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)cache_quant_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant dtype mismatch, expected float8_e4m3fn");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[2]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[2])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_49;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_49 = 1;
  } else {
    condval_49 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[2]);
  }
  if (!((condval_49 == 1))) {
    int32_t condval_50;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
      condval_50 = 1;
    } else {
      condval_50 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant strides[2] violates packed ABI constraint", (long long)(condval_50), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cache_quant_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cache_quant_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cache_quant_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant device_id violates packed ABI constraint", (long long)((((DLTensor*)cache_quant_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cache_quant_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant device_type mismatch, expected cuda", (long long)((((DLTensor*)cache_quant_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_blocks == 0) || !(cache_quant == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)cache_sf_handle)[0].dtype.code) == (uint8_t)1) && ((((DLTensor*)cache_sf_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)cache_sf_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf dtype mismatch, expected uint8");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[0]) == ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[2]) == 16))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[2])), (long long)(16));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_51;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
    condval_51 = 1;
  } else {
    condval_51 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[2]);
  }
  if (!((condval_51 == 1))) {
    int32_t condval_52;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
      condval_52 = 1;
    } else {
      condval_52 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf strides[2] violates packed ABI constraint", (long long)(condval_52), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_53;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_53 = 1;
  } else {
    condval_53 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[0]);
  }
  int32_t condval_54;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
    condval_54 = 1;
  } else {
    condval_54 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[0]);
  }
  int32_t condval_55;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_55 = 1;
  } else {
    condval_55 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[0]);
  }
  if (!((((condval_53 == condval_54) || (condval_55 == 0)) || (num_blocks == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)cache_sf_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)cache_sf_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cache_sf_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf device_id violates packed ABI constraint", (long long)((((DLTensor*)cache_sf_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)cache_sf_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf device_type mismatch, expected cuda", (long long)((((DLTensor*)cache_sf_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_blocks == 0) || !(cache_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)slot_mapping_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)slot_mapping_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)slot_mapping_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0])), (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_56;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides == NULL)) {
    condval_56 = 1;
  } else {
    condval_56 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides)[0]);
  }
  if (!(((condval_56 == 1) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)slot_mapping_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)slot_mapping_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_handle)[0].device.device_id) == (((DLTensor*)x_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping device_id violates packed ABI constraint", (long long)((((DLTensor*)slot_mapping_handle)[0].device.device_id)), (long long)((((DLTensor*)x_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)slot_mapping_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping device_type mismatch, expected cuda", (long long)((((DLTensor*)slot_mapping_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((n == 0) || !(slot_mapping == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping data pointer is NULL");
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
  if (!(((x_stride_n % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: x_stride_n % 16 == 0", (long long)((x_stride_n % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((0 < num_blocks))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: num_blocks > 0");
    return -1;
  }
  if (!(((stride_cache_sf_block % 32) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: stride_cache_sf_block % 32 == 0", (long long)((stride_cache_sf_block % 32)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((stride_cache_quant % 16) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: stride_cache_quant % 16 == 0", (long long)((stride_cache_quant % 16)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (cache_quant == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = cache_quant;
  if (cache_sf == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = cache_sf;
  if (cos == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = cos;
  if (out_bf16 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = out_bf16;
  if (positions == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_ptr) = positions;
  if (sin == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_ptr) = sin;
  if (slot_mapping == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_ptr) = slot_mapping;
  if (weight == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_ptr) = weight;
  if (x == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_ptr) = x;
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = ((int64_t)cos_sin_stride);
  (((TVMFFIAny*)stack_ffi_any)[10].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[10].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[10].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[11].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[11].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[11].v_int64) = ((int64_t)num_blocks);
  (((TVMFFIAny*)stack_ffi_any)[12].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[12].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[12].v_int64) = ((int64_t)stride_cache_quant);
  (((TVMFFIAny*)stack_ffi_any)[13].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[13].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[13].v_int64) = ((int64_t)stride_cache_sf);
  (((TVMFFIAny*)stack_ffi_any)[14].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[14].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[14].v_int64) = ((int64_t)stride_cache_sf_block);
  (((TVMFFIAny*)stack_ffi_any)[15].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[15].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[15].v_int64) = ((int64_t)x_stride_n);
  (((TVMFFIAny*)stack_ffi_any)[16].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[16].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[16].v_int64) = ((int64_t)((n + 7) >> 3));
  (((TVMFFIAny*)stack_ffi_any)[17].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[17].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[17].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[18].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[18].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[18].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[19].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[19].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[19].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[20].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[20].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[20].v_int64) = ((int64_t)1024);
  (((TVMFFIAny*)stack_ffi_any)[21].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[21].v_int64) = (int64_t)0;
  if (_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_fused_norm_rope_hadamard_cast_store_kvcache_kernel", &_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed, (TVMFFIAny*) stack_ffi_any, 21, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__fused_norm_rope_hadamard_cast_store_kvcache(self, args, num_args, result);
}
