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
  TL_ALIGN(128) TVMFFIAny stack[10];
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
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null = (cos_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null = (sin_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_is_null = (out_bf16_handle == NULL);
  if (!(!_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_fused_norm_rope_hadamard_cast_store_kvcache.out_bf16 is expected to have non-NULL pointer");
    return -1;
  }
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null = (out_quant_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null = (out_sf_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null = (cache_quant_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null = (cache_sf_handle == NULL);
  bool _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null = (slot_mapping_handle == NULL);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_x_shape = (((DLTensor*)x_handle)[0].shape);
  void* _fused_norm_rope_hadamard_cast_store_kvcache_weight_shape = (((DLTensor*)weight_handle)[0].shape);
  void* condval;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval = (((DLTensor*)positions_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_positions_shape = condval;
  void* condval_1;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_1 = (((DLTensor*)cos_handle)[0].shape);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cos_shape = condval_1;
  void* condval_2;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_2 = (((DLTensor*)sin_handle)[0].shape);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_sin_shape = condval_2;
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape = (((DLTensor*)out_bf16_handle)[0].shape);
  void* condval_3;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_3 = (((DLTensor*)out_quant_handle)[0].shape);
  } else {
    uint64_t v__3 = (uint64_t)0;
    condval_3 = (*(void* *)(&(v__3)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape = condval_3;
  void* condval_4;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_4 = (((DLTensor*)out_sf_handle)[0].shape);
  } else {
    uint64_t v__4 = (uint64_t)0;
    condval_4 = (*(void* *)(&(v__4)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape = condval_4;
  void* condval_5;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_5 = (((DLTensor*)cache_quant_handle)[0].shape);
  } else {
    uint64_t v__5 = (uint64_t)0;
    condval_5 = (*(void* *)(&(v__5)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape = condval_5;
  void* condval_6;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_6 = (((DLTensor*)cache_sf_handle)[0].shape);
  } else {
    uint64_t v__6 = (uint64_t)0;
    condval_6 = (*(void* *)(&(v__6)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape = condval_6;
  void* condval_7;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_7 = (((DLTensor*)slot_mapping_handle)[0].shape);
  } else {
    uint64_t v__7 = (uint64_t)0;
    condval_7 = (*(void* *)(&(v__7)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_shape = condval_7;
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
  int32_t condval_8;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_8 = 1;
  } else {
    condval_8 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[1]);
  }
  int32_t x_stride_h = condval_8;
  int32_t condval_9;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[0]);
  }
  int32_t x_stride_n = condval_9;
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
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || ((((DLTensor*)positions_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions ndim mismatch, expected 1");
    return -1;
  }
  void* condval_10;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_10 = (((DLTensor*)positions_handle)[0].strides);
  } else {
    uint64_t v__8 = (uint64_t)0;
    condval_10 = (*(void* *)(&(v__8)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_positions_strides = condval_10;
  void* condval_11;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_11 = (((DLTensor*)positions_handle)[0].data);
  } else {
    uint64_t v__9 = (uint64_t)0;
    condval_11 = (*(void* *)(&(v__9)));
  }
  void* positions = condval_11;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || ((((DLTensor*)cos_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos ndim mismatch, expected 2");
    return -1;
  }
  int32_t condval_12;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_12 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[0]);
  } else {
    int32_t condval_13;
    if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
      condval_13 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[0]);
    } else {
      condval_13 = 0;
    }
    condval_12 = condval_13;
  }
  int32_t seqlen_ro = condval_12;
  void* condval_14;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_14 = (((DLTensor*)cos_handle)[0].strides);
  } else {
    uint64_t v__10 = (uint64_t)0;
    condval_14 = (*(void* *)(&(v__10)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cos_strides = condval_14;
  int32_t condval_15;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  int32_t cos_sin_stride = condval_15;
  void* condval_16;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_16 = (((DLTensor*)cos_handle)[0].data);
  } else {
    uint64_t v__11 = (uint64_t)0;
    condval_16 = (*(void* *)(&(v__11)));
  }
  void* cos = condval_16;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || ((((DLTensor*)sin_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin ndim mismatch, expected 2");
    return -1;
  }
  void* condval_17;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_17 = (((DLTensor*)sin_handle)[0].strides);
  } else {
    uint64_t v__12 = (uint64_t)0;
    condval_17 = (*(void* *)(&(v__12)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_sin_strides = condval_17;
  void* condval_18;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_18 = (((DLTensor*)sin_handle)[0].data);
  } else {
    uint64_t v__13 = (uint64_t)0;
    condval_18 = (*(void* *)(&(v__13)));
  }
  void* sin = condval_18;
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
  void* condval_19;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_19 = (((DLTensor*)out_quant_handle)[0].strides);
  } else {
    uint64_t v__14 = (uint64_t)0;
    condval_19 = (*(void* *)(&(v__14)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides = condval_19;
  void* condval_20;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_20 = (((DLTensor*)out_quant_handle)[0].data);
  } else {
    uint64_t v__15 = (uint64_t)0;
    condval_20 = (*(void* *)(&(v__15)));
  }
  void* out_quant = condval_20;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || ((((DLTensor*)out_sf_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf ndim mismatch, expected 3");
    return -1;
  }
  void* condval_21;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_21 = (((DLTensor*)out_sf_handle)[0].strides);
  } else {
    uint64_t v__16 = (uint64_t)0;
    condval_21 = (*(void* *)(&(v__16)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides = condval_21;
  void* condval_22;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_22 = (((DLTensor*)out_sf_handle)[0].data);
  } else {
    uint64_t v__17 = (uint64_t)0;
    condval_22 = (*(void* *)(&(v__17)));
  }
  void* out_sf = condval_22;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || ((((DLTensor*)cache_quant_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant ndim mismatch, expected 3");
    return -1;
  }
  int32_t condval_23;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_23 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[0]);
  } else {
    int32_t condval_24;
    if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
      condval_24 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[0]);
    } else {
      condval_24 = 0;
    }
    condval_23 = condval_24;
  }
  int32_t num_blocks = condval_23;
  void* condval_25;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_25 = (((DLTensor*)cache_quant_handle)[0].strides);
  } else {
    uint64_t v__18 = (uint64_t)0;
    condval_25 = (*(void* *)(&(v__18)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides = condval_25;
  int32_t condval_26;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_26 = 1;
  } else {
    condval_26 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[1]);
  }
  int32_t stride_cache_quant = condval_26;
  void* condval_27;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_27 = (((DLTensor*)cache_quant_handle)[0].data);
  } else {
    uint64_t v__19 = (uint64_t)0;
    condval_27 = (*(void* *)(&(v__19)));
  }
  void* cache_quant = condval_27;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || ((((DLTensor*)cache_sf_handle)[0].ndim) == 3)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf ndim mismatch, expected 3");
    return -1;
  }
  void* condval_28;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_28 = (((DLTensor*)cache_sf_handle)[0].strides);
  } else {
    uint64_t v__20 = (uint64_t)0;
    condval_28 = (*(void* *)(&(v__20)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides = condval_28;
  int32_t condval_29;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
    condval_29 = 1;
  } else {
    condval_29 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[1]);
  }
  int32_t stride_cache_sf = condval_29;
  int32_t condval_30;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides == NULL)) {
    condval_30 = 1;
  } else {
    condval_30 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_strides)[0]);
  }
  int32_t stride_cache_sf_block = condval_30;
  void* condval_31;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_31 = (((DLTensor*)cache_sf_handle)[0].data);
  } else {
    uint64_t v__21 = (uint64_t)0;
    condval_31 = (*(void* *)(&(v__21)));
  }
  void* cache_sf = condval_31;
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || ((((DLTensor*)slot_mapping_handle)[0].ndim) == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping ndim mismatch, expected 1");
    return -1;
  }
  void* condval_32;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_32 = (((DLTensor*)slot_mapping_handle)[0].strides);
  } else {
    uint64_t v__22 = (uint64_t)0;
    condval_32 = (*(void* *)(&(v__22)));
  }
  void* _fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides = condval_32;
  void* condval_33;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_33 = (((DLTensor*)slot_mapping_handle)[0].data);
  } else {
    uint64_t v__23 = (uint64_t)0;
    condval_33 = (*(void* *)(&(v__23)));
  }
  void* slot_mapping = condval_33;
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
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[2]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[2])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_34;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
    condval_34 = 1;
  } else {
    condval_34 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[2]);
  }
  if (!((condval_34 == 1))) {
    int32_t condval_35;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_x_strides == NULL)) {
      condval_35 = 1;
    } else {
      condval_35 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input x strides[2] violates packed ABI constraint", (long long)(condval_35), (long long)(1));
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
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_shape)[0]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_shape)[0])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_36;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides == NULL)) {
    condval_36 = 1;
  } else {
    condval_36 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides)[0]);
  }
  if (!((condval_36 == 1))) {
    int32_t condval_37;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides == NULL)) {
      condval_37 = 1;
    } else {
      condval_37 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_weight_strides)[0]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input weight strides[0] violates packed ABI constraint", (long long)(condval_37), (long long)(1));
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
  uint8_t condval_38;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_38 = (((DLTensor*)positions_handle)[0].dtype.code);
  } else {
    condval_38 = (uint8_t)0;
  }
  uint8_t condval_39;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_39 = (((DLTensor*)positions_handle)[0].dtype.bits);
  } else {
    condval_39 = (uint8_t)32;
  }
  uint16_t condval_40;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_40 = (((DLTensor*)positions_handle)[0].dtype.lanes);
  } else {
    condval_40 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (((condval_38 == (uint8_t)0) && (condval_39 == (uint8_t)32)) && (condval_40 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_41;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_41 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_positions_shape)[0]);
  } else {
    condval_41 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_41)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_42;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_positions_strides == NULL)) {
    condval_42 = 1;
  } else {
    condval_42 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_positions_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (condval_42 == 1)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_43;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_43 = (((DLTensor*)positions_handle)[0].byte_offset);
  } else {
    condval_43 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || ((uint64_t)0 == condval_43)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_44;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_44 = (((DLTensor*)positions_handle)[0].device.device_id);
  } else {
    condval_44 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (condval_44 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_45;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null) {
    condval_45 = (((DLTensor*)positions_handle)[0].device.device_type);
  } else {
    condval_45 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (condval_45 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_positions_is_null || (n == 0)) || !(positions == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input positions data pointer is NULL");
    return -1;
  }
  uint8_t condval_46;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_46 = (((DLTensor*)cos_handle)[0].dtype.code);
  } else {
    condval_46 = (uint8_t)2;
  }
  uint8_t condval_47;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_47 = (((DLTensor*)cos_handle)[0].dtype.bits);
  } else {
    condval_47 = (uint8_t)32;
  }
  uint16_t condval_48;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_48 = (((DLTensor*)cos_handle)[0].dtype.lanes);
  } else {
    condval_48 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || (((condval_46 == (uint8_t)2) && (condval_47 == (uint8_t)32)) && (condval_48 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_49;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_49 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[1]);
  } else {
    condval_49 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || (condval_49 == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_50;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_50 = 1;
  } else {
    condval_50 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[1]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || (condval_50 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos strides[1] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_51;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_51 = (((DLTensor*)cos_handle)[0].byte_offset);
  } else {
    condval_51 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || ((uint64_t)0 == condval_51)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_52;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_52 = (((DLTensor*)cos_handle)[0].device.device_id);
  } else {
    condval_52 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || (condval_52 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_53;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_53 = (((DLTensor*)cos_handle)[0].device.device_type);
  } else {
    condval_53 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null || (condval_53 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos device_type mismatch, expected cuda");
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cos data pointer is NULL");
    return -1;
  }
  uint8_t condval_54;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_54 = (((DLTensor*)sin_handle)[0].dtype.code);
  } else {
    condval_54 = (uint8_t)2;
  }
  uint8_t condval_55;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_55 = (((DLTensor*)sin_handle)[0].dtype.bits);
  } else {
    condval_55 = (uint8_t)32;
  }
  uint16_t condval_56;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_56 = (((DLTensor*)sin_handle)[0].dtype.lanes);
  } else {
    condval_56 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (((condval_54 == (uint8_t)2) && (condval_55 == (uint8_t)32)) && (condval_56 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin dtype mismatch, expected float32");
    return -1;
  }
  int32_t condval_57;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cos_is_null) {
    condval_57 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_shape)[0]);
  } else {
    int32_t condval_58;
    if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
      condval_58 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[0]);
    } else {
      condval_58 = 0;
    }
    condval_57 = condval_58;
  }
  int32_t condval_59;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_59 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[0]);
  } else {
    condval_59 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_57 == condval_59)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_60;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_60 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_shape)[1]);
  } else {
    condval_60 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_60 == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_61;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides == NULL)) {
    condval_61 = 1;
  } else {
    condval_61 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides)[1]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_61 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_62;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_62 = 1;
  } else {
    condval_62 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  int32_t condval_63;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides == NULL)) {
    condval_63 = 1;
  } else {
    condval_63 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_sin_strides)[0]);
  }
  int32_t condval_64;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides == NULL)) {
    condval_64 = 1;
  } else {
    condval_64 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cos_strides)[0]);
  }
  if (!((((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_62 == condval_63)) || (condval_64 == 0)) || (seqlen_ro == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_65;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_65 = (((DLTensor*)sin_handle)[0].byte_offset);
  } else {
    condval_65 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || ((uint64_t)0 == condval_65)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_66;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_66 = (((DLTensor*)sin_handle)[0].device.device_id);
  } else {
    condval_66 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_66 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_67;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null) {
    condval_67 = (((DLTensor*)sin_handle)[0].device.device_type);
  } else {
    condval_67 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_sin_is_null || (condval_67 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input sin device_type mismatch, expected cuda");
    return -1;
  }
  if (!((bool)1)) {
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
  if (!((((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[2]) == 128))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_shape)[2])), (long long)(128));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_68;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
    condval_68 = 1;
  } else {
    condval_68 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[2]);
  }
  if (!((condval_68 == 1))) {
    int32_t condval_69;
    if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
      condval_69 = 1;
    } else {
      condval_69 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_bf16 strides[2] violates packed ABI constraint", (long long)(condval_69), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_70;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides == NULL)) {
    condval_70 = 1;
  } else {
    condval_70 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_bf16_strides)[0]);
  }
  if (!(((condval_70 == 128) || (n == 1)))) {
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
  uint8_t condval_71;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_71 = (((DLTensor*)out_quant_handle)[0].dtype.code);
  } else {
    condval_71 = (uint8_t)4;
  }
  uint8_t condval_72;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_72 = (((DLTensor*)out_quant_handle)[0].dtype.bits);
  } else {
    condval_72 = (uint8_t)16;
  }
  uint16_t condval_73;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_73 = (((DLTensor*)out_quant_handle)[0].dtype.lanes);
  } else {
    condval_73 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (((condval_71 == (uint8_t)4) && (condval_72 == (uint8_t)16)) && (condval_73 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_74;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_74 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[0]);
  } else {
    condval_74 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_74)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_75;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_75 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[1]);
  } else {
    condval_75 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_75 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_76;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_76 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_shape)[2]);
  } else {
    condval_76 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_76 == 128)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_77;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides == NULL)) {
    condval_77 = 1;
  } else {
    condval_77 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides)[2]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_77 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_78;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides == NULL)) {
    condval_78 = 1;
  } else {
    condval_78 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_78 == 128)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_79;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_79 = (((DLTensor*)out_quant_handle)[0].byte_offset);
  } else {
    condval_79 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || ((uint64_t)0 == condval_79)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_80;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_80 = (((DLTensor*)out_quant_handle)[0].device.device_id);
  } else {
    condval_80 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_80 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_81;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null) {
    condval_81 = (((DLTensor*)out_quant_handle)[0].device.device_type);
  } else {
    condval_81 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (condval_81 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_quant_is_null || (n == 0)) || !(out_quant == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_quant data pointer is NULL");
    return -1;
  }
  uint8_t condval_82;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_82 = (((DLTensor*)out_sf_handle)[0].dtype.code);
  } else {
    condval_82 = (uint8_t)4;
  }
  uint8_t condval_83;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_83 = (((DLTensor*)out_sf_handle)[0].dtype.bits);
  } else {
    condval_83 = (uint8_t)16;
  }
  uint16_t condval_84;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_84 = (((DLTensor*)out_sf_handle)[0].dtype.lanes);
  } else {
    condval_84 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (((condval_82 == (uint8_t)4) && (condval_83 == (uint8_t)16)) && (condval_84 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_85;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_85 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[0]);
  } else {
    condval_85 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_85)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_86;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_86 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[1]);
  } else {
    condval_86 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_86 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_87;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_87 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_shape)[2]);
  } else {
    condval_87 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_87 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_88;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides == NULL)) {
    condval_88 = 1;
  } else {
    condval_88 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_88 == 1)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_89;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_89 = (((DLTensor*)out_sf_handle)[0].byte_offset);
  } else {
    condval_89 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || ((uint64_t)0 == condval_89)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_90;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_90 = (((DLTensor*)out_sf_handle)[0].device.device_id);
  } else {
    condval_90 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_90 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_91;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null) {
    condval_91 = (((DLTensor*)out_sf_handle)[0].device.device_type);
  } else {
    condval_91 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (condval_91 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_out_sf_is_null || (n == 0)) || !(out_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input out_sf data pointer is NULL");
    return -1;
  }
  uint8_t condval_92;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_92 = (((DLTensor*)cache_quant_handle)[0].dtype.code);
  } else {
    condval_92 = (uint8_t)4;
  }
  uint8_t condval_93;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_93 = (((DLTensor*)cache_quant_handle)[0].dtype.bits);
  } else {
    condval_93 = (uint8_t)16;
  }
  uint16_t condval_94;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_94 = (((DLTensor*)cache_quant_handle)[0].dtype.lanes);
  } else {
    condval_94 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (((condval_92 == (uint8_t)4) && (condval_93 == (uint8_t)16)) && (condval_94 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_95;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_95 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[1]);
  } else {
    condval_95 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (condval_95 == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_96;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_96 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[2]);
  } else {
    condval_96 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (condval_96 == 128)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant shape[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_97;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_97 = 1;
  } else {
    condval_97 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[2]);
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (condval_97 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant strides[2] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_98;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides == NULL)) {
    condval_98 = 1;
  } else {
    condval_98 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_strides)[0]);
  }
  if (!((((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || ((stride_cache_sf_block * 2) == condval_98)) || (stride_cache_sf_block == 0)) || (num_blocks == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_99;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_99 = (((DLTensor*)cache_quant_handle)[0].byte_offset);
  } else {
    condval_99 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || ((uint64_t)0 == condval_99)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_100;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_100 = (((DLTensor*)cache_quant_handle)[0].device.device_id);
  } else {
    condval_100 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (condval_100 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_101;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_101 = (((DLTensor*)cache_quant_handle)[0].device.device_type);
  } else {
    condval_101 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null || (condval_101 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant device_type mismatch, expected cuda");
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_quant data pointer is NULL");
    return -1;
  }
  uint8_t condval_102;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_102 = (((DLTensor*)cache_sf_handle)[0].dtype.code);
  } else {
    condval_102 = (uint8_t)4;
  }
  uint8_t condval_103;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_103 = (((DLTensor*)cache_sf_handle)[0].dtype.bits);
  } else {
    condval_103 = (uint8_t)16;
  }
  uint16_t condval_104;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_104 = (((DLTensor*)cache_sf_handle)[0].dtype.lanes);
  } else {
    condval_104 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (((condval_102 == (uint8_t)4) && (condval_103 == (uint8_t)16)) && (condval_104 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_105;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_is_null) {
    condval_105 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_quant_shape)[0]);
  } else {
    int32_t condval_106;
    if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
      condval_106 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[0]);
    } else {
      condval_106 = 0;
    }
    condval_105 = condval_106;
  }
  int32_t condval_107;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_107 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[0]);
  } else {
    condval_107 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (condval_105 == condval_107)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_108;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_108 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[1]);
  } else {
    condval_108 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (condval_108 == 0)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_109;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_109 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_shape)[2]);
  } else {
    condval_109 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (condval_109 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf shape[2] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_110;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_110 = (((DLTensor*)cache_sf_handle)[0].byte_offset);
  } else {
    condval_110 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || ((uint64_t)0 == condval_110)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_111;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_111 = (((DLTensor*)cache_sf_handle)[0].device.device_id);
  } else {
    condval_111 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (condval_111 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_112;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null) {
    condval_112 = (((DLTensor*)cache_sf_handle)[0].device.device_type);
  } else {
    condval_112 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_cache_sf_is_null || (condval_112 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input cache_sf data pointer is NULL");
    return -1;
  }
  uint8_t condval_113;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_113 = (((DLTensor*)slot_mapping_handle)[0].dtype.code);
  } else {
    condval_113 = (uint8_t)0;
  }
  uint8_t condval_114;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_114 = (((DLTensor*)slot_mapping_handle)[0].dtype.bits);
  } else {
    condval_114 = (uint8_t)32;
  }
  uint16_t condval_115;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_115 = (((DLTensor*)slot_mapping_handle)[0].dtype.lanes);
  } else {
    condval_115 = (uint16_t)1;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (((condval_113 == (uint8_t)0) && (condval_114 == (uint8_t)32)) && (condval_115 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping dtype mismatch, expected int32");
    return -1;
  }
  int32_t condval_116;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_116 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_shape)[0]);
  } else {
    condval_116 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_x_shape)[0]) == condval_116)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_117;
  if ((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides == NULL)) {
    condval_117 = 1;
  } else {
    condval_117 = ((int32_t)((int64_t*)_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_strides)[0]);
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (condval_117 == 1)) || (n == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_118;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_118 = (((DLTensor*)slot_mapping_handle)[0].byte_offset);
  } else {
    condval_118 = (uint64_t)0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || ((uint64_t)0 == condval_118)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_119;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_119 = (((DLTensor*)slot_mapping_handle)[0].device.device_id);
  } else {
    condval_119 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (condval_119 == (((DLTensor*)x_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_120;
  if (!_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null) {
    condval_120 = (((DLTensor*)slot_mapping_handle)[0].device.device_type);
  } else {
    condval_120 = 0;
  }
  if (!((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (condval_120 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _fused_norm_rope_hadamard_cast_store_kvcache input slot_mapping device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_fused_norm_rope_hadamard_cast_store_kvcache_slot_mapping_is_null || (n == 0)) || !(slot_mapping == NULL)))) {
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
  if (out_bf16 == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = out_bf16;
  if (weight == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = weight;
  if (x == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = x;
  (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = ((int64_t)n);
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)x_stride_n);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)((n + 15) >> 4));
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)128);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[8].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[8].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[8].v_int64) = ((int64_t)1);
  (((TVMFFIAny*)stack_ffi_any)[9].type_index) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[9].v_int64) = (int64_t)0;
  if (_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_fused_norm_rope_hadamard_cast_store_kvcache_kernel", &_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_fused_norm_rope_hadamard_cast_store_kvcache_kernel_packed, (TVMFFIAny*) stack_ffi_any, 9, &result_2) != 0) {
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
