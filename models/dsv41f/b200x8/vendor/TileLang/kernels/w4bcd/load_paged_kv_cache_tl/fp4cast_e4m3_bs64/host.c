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
static void* _load_paged_kv_cache_kernel_packed = NULL;
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_paged_kv_cache(void* self_handle, void* args, int32_t num_args, void* result);
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi__load_paged_kv_cache(void* self_handle, void* args, int32_t num_args, void* result) {
  TL_ALIGN(128) TVMFFIAny stack[12];
  void* stack_ffi_any = stack;
  if (!((num_args == 5))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "_load_paged_kv_cache: num_args should be 5", (long long)(num_args), (long long)(5));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(!(args == NULL))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_paged_kv_cache: args pointer is NULL");
    return -1;
  }
  int32_t load_segments_handle_type_index = (((TVMFFIAny*)args)[0].type_index);
  if (!(((((load_segments_handle_type_index == 0) || (load_segments_handle_type_index == 4)) || (load_segments_handle_type_index == 7)) || (64 <= load_segments_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input load_segments expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_handle_type_index = (((TVMFFIAny*)args)[1].type_index);
  if (!(((((kv_handle_type_index == 0) || (kv_handle_type_index == 4)) || (kv_handle_type_index == 7)) || (64 <= kv_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_sf_handle_type_index = (((TVMFFIAny*)args)[2].type_index);
  if (!(((((kv_sf_handle_type_index == 0) || (kv_sf_handle_type_index == 4)) || (kv_sf_handle_type_index == 7)) || (64 <= kv_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_cache_value_handle_type_index = (((TVMFFIAny*)args)[3].type_index);
  if (!(((((kv_cache_value_handle_type_index == 0) || (kv_cache_value_handle_type_index == 4)) || (kv_cache_value_handle_type_index == 7)) || (64 <= kv_cache_value_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_value expected pointer or tensor handle");
    return -1;
  }
  int32_t kv_cache_sf_handle_type_index = (((TVMFFIAny*)args)[4].type_index);
  if (!(((((kv_cache_sf_handle_type_index == 0) || (kv_cache_sf_handle_type_index == 4)) || (kv_cache_sf_handle_type_index == 7)) || (64 <= kv_cache_sf_handle_type_index)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_sf expected pointer or tensor handle");
    return -1;
  }
  void* load_segments_handle = ((load_segments_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[0].v_ptr) + 24)) : (((TVMFFIAny*)args)[0].v_ptr));
  void* kv_handle = ((kv_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[1].v_ptr) + 24)) : (((TVMFFIAny*)args)[1].v_ptr));
  void* kv_sf_handle = ((kv_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[2].v_ptr) + 24)) : (((TVMFFIAny*)args)[2].v_ptr));
  void* kv_cache_value_handle = ((kv_cache_value_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[3].v_ptr) + 24)) : (((TVMFFIAny*)args)[3].v_ptr));
  void* kv_cache_sf_handle = ((kv_cache_sf_handle_type_index == 70) ? ((void*)((char*)(((TVMFFIAny*)args)[4].v_ptr) + 24)) : (((TVMFFIAny*)args)[4].v_ptr));
  bool _load_paged_kv_cache_load_segments_is_null = (load_segments_handle == NULL);
  if (!(!_load_paged_kv_cache_load_segments_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_paged_kv_cache.load_segments is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_paged_kv_cache_kv_is_null = (kv_handle == NULL);
  if (!(!_load_paged_kv_cache_kv_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_paged_kv_cache.kv is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_paged_kv_cache_kv_sf_is_null = (kv_sf_handle == NULL);
  bool _load_paged_kv_cache_kv_cache_value_is_null = (kv_cache_value_handle == NULL);
  if (!(!_load_paged_kv_cache_kv_cache_value_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_paged_kv_cache.kv_cache_value is expected to have non-NULL pointer");
    return -1;
  }
  bool _load_paged_kv_cache_kv_cache_sf_is_null = (kv_cache_sf_handle == NULL);
  if (!(!_load_paged_kv_cache_kv_cache_sf_is_null)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "_load_paged_kv_cache.kv_cache_sf is expected to have non-NULL pointer");
    return -1;
  }
  void* _load_paged_kv_cache_load_segments_shape = (((DLTensor*)load_segments_handle)[0].shape);
  void* _load_paged_kv_cache_kv_shape = (((DLTensor*)kv_handle)[0].shape);
  void* condval;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval = (((DLTensor*)kv_sf_handle)[0].shape);
  } else {
    uint64_t v_ = (uint64_t)0;
    condval = (*(void* *)(&(v_)));
  }
  void* _load_paged_kv_cache_kv_sf_shape = condval;
  void* _load_paged_kv_cache_kv_cache_value_shape = (((DLTensor*)kv_cache_value_handle)[0].shape);
  void* _load_paged_kv_cache_kv_cache_sf_shape = (((DLTensor*)kv_cache_sf_handle)[0].shape);
  if (!(((((DLTensor*)load_segments_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input load_segments ndim mismatch, expected 2", (long long)((((DLTensor*)load_segments_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_segments = ((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_shape)[0]);
  void* _load_paged_kv_cache_load_segments_strides = (((DLTensor*)load_segments_handle)[0].strides);
  int32_t dev_id = (((DLTensor*)load_segments_handle)[0].device.device_id);
  void* load_segments = (((DLTensor*)load_segments_handle)[0].data);
  if (!(((((DLTensor*)kv_handle)[0].ndim) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv ndim mismatch, expected 2", (long long)((((DLTensor*)kv_handle)[0].ndim)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t total_k = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_shape)[0]);
  void* _load_paged_kv_cache_kv_strides = (((DLTensor*)kv_handle)[0].strides);
  void* kv = (((DLTensor*)kv_handle)[0].data);
  if (!((_load_paged_kv_cache_kv_sf_is_null || ((((DLTensor*)kv_sf_handle)[0].ndim) == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf ndim mismatch, expected 2");
    return -1;
  }
  void* condval_1;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_1 = (((DLTensor*)kv_sf_handle)[0].strides);
  } else {
    uint64_t v__1 = (uint64_t)0;
    condval_1 = (*(void* *)(&(v__1)));
  }
  void* _load_paged_kv_cache_kv_sf_strides = condval_1;
  void* condval_2;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_2 = (((DLTensor*)kv_sf_handle)[0].data);
  } else {
    uint64_t v__2 = (uint64_t)0;
    condval_2 = (*(void* *)(&(v__2)));
  }
  void* kv_sf = condval_2;
  if (!(((((DLTensor*)kv_cache_value_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value ndim mismatch, expected 3", (long long)((((DLTensor*)kv_cache_value_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t num_blocks = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[0]);
  void* _load_paged_kv_cache_kv_cache_value_strides = (((DLTensor*)kv_cache_value_handle)[0].strides);
  void* kv_cache_value = (((DLTensor*)kv_cache_value_handle)[0].data);
  if (!(((((DLTensor*)kv_cache_sf_handle)[0].ndim) == 3))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf ndim mismatch, expected 3", (long long)((((DLTensor*)kv_cache_sf_handle)[0].ndim)), (long long)(3));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  void* _load_paged_kv_cache_kv_cache_sf_strides = (((DLTensor*)kv_cache_sf_handle)[0].strides);
  int32_t condval_3;
  if ((_load_paged_kv_cache_kv_cache_sf_strides == NULL)) {
    condval_3 = 1;
  } else {
    condval_3 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_strides)[0]);
  }
  int32_t stride_kvcache_sf_block = condval_3;
  void* kv_cache_sf = (((DLTensor*)kv_cache_sf_handle)[0].data);
  if (!(((((((DLTensor*)load_segments_handle)[0].dtype.code) == (uint8_t)0) && ((((DLTensor*)load_segments_handle)[0].dtype.bits) == (uint8_t)32)) && ((((DLTensor*)load_segments_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input load_segments dtype mismatch, expected int32");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_shape)[1]) == 4))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input load_segments shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_shape)[1])), (long long)(4));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_4;
  if ((_load_paged_kv_cache_load_segments_strides == NULL)) {
    condval_4 = 1;
  } else {
    condval_4 = ((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_strides)[1]);
  }
  if (!((condval_4 == 1))) {
    int32_t condval_5;
    if ((_load_paged_kv_cache_load_segments_strides == NULL)) {
      condval_5 = 1;
    } else {
      condval_5 = ((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input load_segments strides[1] violates packed ABI constraint", (long long)(condval_5), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_6;
  if ((_load_paged_kv_cache_load_segments_strides == NULL)) {
    condval_6 = 1;
  } else {
    condval_6 = ((int32_t)((int64_t*)_load_paged_kv_cache_load_segments_strides)[0]);
  }
  if (!(((condval_6 == 4) || (num_segments == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input load_segments strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)load_segments_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input load_segments byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)load_segments_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)load_segments_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input load_segments device_type mismatch, expected cuda", (long long)((((DLTensor*)load_segments_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_segments == 0) || !(load_segments == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input load_segments data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_handle)[0].dtype.code) == (uint8_t)4) && ((((DLTensor*)kv_handle)[0].dtype.bits) == (uint8_t)16)) && ((((DLTensor*)kv_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv dtype mismatch, expected bfloat16");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_kv_shape)[1]) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_shape)[1])), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_7;
  if ((_load_paged_kv_cache_kv_strides == NULL)) {
    condval_7 = 1;
  } else {
    condval_7 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_strides)[1]);
  }
  if (!((condval_7 == 1))) {
    int32_t condval_8;
    if ((_load_paged_kv_cache_kv_strides == NULL)) {
      condval_8 = 1;
    } else {
      condval_8 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv strides[1] violates packed ABI constraint", (long long)(condval_8), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_9;
  if ((_load_paged_kv_cache_kv_strides == NULL)) {
    condval_9 = 1;
  } else {
    condval_9 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_strides)[0]);
  }
  if (!(((condval_9 == 512) || (total_k == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_handle)[0].device.device_id) == (((DLTensor*)load_segments_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_handle)[0].device.device_id)), (long long)((((DLTensor*)load_segments_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((total_k == 0) || !(kv == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv data pointer is NULL");
    return -1;
  }
  uint8_t condval_10;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_10 = (((DLTensor*)kv_sf_handle)[0].dtype.code);
  } else {
    condval_10 = (uint8_t)4;
  }
  uint8_t condval_11;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_11 = (((DLTensor*)kv_sf_handle)[0].dtype.bits);
  } else {
    condval_11 = (uint8_t)16;
  }
  uint16_t condval_12;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_12 = (((DLTensor*)kv_sf_handle)[0].dtype.lanes);
  } else {
    condval_12 = (uint16_t)1;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (((condval_10 == (uint8_t)4) && (condval_11 == (uint8_t)16)) && (condval_12 == (uint16_t)1))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf dtype mismatch, expected bfloat16");
    return -1;
  }
  int32_t condval_13;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_13 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_sf_shape)[0]);
  } else {
    condval_13 = 0;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (((int32_t)((int64_t*)_load_paged_kv_cache_kv_shape)[0]) == condval_13)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf shape[0] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_14;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_14 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_sf_shape)[1]);
  } else {
    condval_14 = 0;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (condval_14 == 512)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf shape[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_15;
  if ((_load_paged_kv_cache_kv_sf_strides == NULL)) {
    condval_15 = 1;
  } else {
    condval_15 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_sf_strides)[1]);
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (condval_15 == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf strides[1] violates packed ABI constraint");
    return -1;
  }
  int32_t condval_16;
  if ((_load_paged_kv_cache_kv_sf_strides == NULL)) {
    condval_16 = 1;
  } else {
    condval_16 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_sf_strides)[0]);
  }
  if (!(((_load_paged_kv_cache_kv_sf_is_null || (condval_16 == 512)) || (total_k == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf strides[0] violates packed ABI constraint");
    return -1;
  }
  uint64_t condval_17;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_17 = (((DLTensor*)kv_sf_handle)[0].byte_offset);
  } else {
    condval_17 = (uint64_t)0;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || ((uint64_t)0 == condval_17)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf byte_offset violates packed ABI constraint");
    return -1;
  }
  int32_t condval_18;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_18 = (((DLTensor*)kv_sf_handle)[0].device.device_id);
  } else {
    condval_18 = 0;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (condval_18 == (((DLTensor*)load_segments_handle)[0].device.device_id))))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf device_id violates packed ABI constraint");
    return -1;
  }
  int32_t condval_19;
  if (!_load_paged_kv_cache_kv_sf_is_null) {
    condval_19 = (((DLTensor*)kv_sf_handle)[0].device.device_type);
  } else {
    condval_19 = 0;
  }
  if (!((_load_paged_kv_cache_kv_sf_is_null || (condval_19 == 2)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf device_type mismatch, expected cuda");
    return -1;
  }
  if (!(((_load_paged_kv_cache_kv_sf_is_null || (total_k == 0)) || !(kv_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_sf data pointer is NULL");
    return -1;
  }
  if (!((((((((uint64_t)(((DLTensor*)kv_cache_value_handle)[0].dtype.bits)) * ((uint64_t)(((DLTensor*)kv_cache_value_handle)[0].dtype.lanes))) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[0])) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[1])) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[2])) == ((uint64_t)4 * ((((uint64_t)num_blocks) * (uint64_t)64) * (uint64_t)512))))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value is a subtype, but total bits mismatch violates packed ABI constraint", (long long)(((((((uint64_t)(((DLTensor*)kv_cache_value_handle)[0].dtype.bits)) * ((uint64_t)(((DLTensor*)kv_cache_value_handle)[0].dtype.lanes))) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[0])) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[1])) * ((uint64_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[2]))), (long long)(((uint64_t)4 * ((((uint64_t)num_blocks) * (uint64_t)64) * (uint64_t)512))));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[2]) * 2) == 512))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value shape[2] violates packed ABI constraint", (long long)((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[2]) * 2)), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_20;
  if ((_load_paged_kv_cache_kv_cache_value_strides == NULL)) {
    condval_20 = 0;
  } else {
    condval_20 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_strides)[2]);
  }
  if (!((condval_20 == 1))) {
    int32_t condval_21;
    if ((_load_paged_kv_cache_kv_cache_value_strides == NULL)) {
      condval_21 = 0;
    } else {
      condval_21 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value strides[2] violates packed ABI constraint", (long long)(condval_21), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_22;
  if ((_load_paged_kv_cache_kv_cache_value_strides == NULL)) {
    condval_22 = 0;
  } else {
    condval_22 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_strides)[1]);
  }
  if (!(((condval_22 * 2) == 512))) {
    int32_t condval_23;
    if ((_load_paged_kv_cache_kv_cache_value_strides == NULL)) {
      condval_23 = 0;
    } else {
      condval_23 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value strides[1] violates packed ABI constraint", (long long)((condval_23 * 2)), (long long)(512));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_24;
  if ((_load_paged_kv_cache_kv_cache_value_strides == NULL)) {
    condval_24 = 0;
  } else {
    condval_24 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_strides)[0]);
  }
  if (!((((condval_24 * 2) == 32768) || (num_blocks == 1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_value strides[0] violates packed ABI constraint");
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_cache_value_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_cache_value_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_cache_value_handle)[0].device.device_id) == (((DLTensor*)load_segments_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_cache_value_handle)[0].device.device_id)), (long long)((((DLTensor*)load_segments_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_cache_value_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_value device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_cache_value_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_blocks == 0) || !(kv_cache_value == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_value data pointer is NULL");
    return -1;
  }
  if (!(((((((DLTensor*)kv_cache_sf_handle)[0].dtype.code) == (uint8_t)10) && ((((DLTensor*)kv_cache_sf_handle)[0].dtype.bits) == (uint8_t)8)) && ((((DLTensor*)kv_cache_sf_handle)[0].dtype.lanes) == (uint16_t)1)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_sf dtype mismatch, expected float8_e4m3fn");
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[0]) == ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[0])))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf shape[0] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_value_shape)[0])), (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[0])));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[1]) == 64))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf shape[1] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[1])), (long long)(64));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[2]) == 32))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf shape[2] violates packed ABI constraint", (long long)(((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_shape)[2])), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_25;
  if ((_load_paged_kv_cache_kv_cache_sf_strides == NULL)) {
    condval_25 = 1;
  } else {
    condval_25 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_strides)[2]);
  }
  if (!((condval_25 == 1))) {
    int32_t condval_26;
    if ((_load_paged_kv_cache_kv_cache_sf_strides == NULL)) {
      condval_26 = 1;
    } else {
      condval_26 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_strides)[2]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf strides[2] violates packed ABI constraint", (long long)(condval_26), (long long)(1));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  int32_t condval_27;
  if ((_load_paged_kv_cache_kv_cache_sf_strides == NULL)) {
    condval_27 = 1;
  } else {
    condval_27 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_strides)[1]);
  }
  if (!((condval_27 == 32))) {
    int32_t condval_28;
    if ((_load_paged_kv_cache_kv_cache_sf_strides == NULL)) {
      condval_28 = 1;
    } else {
      condval_28 = ((int32_t)((int64_t*)_load_paged_kv_cache_kv_cache_sf_strides)[1]);
    }
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf strides[1] violates packed ABI constraint", (long long)(condval_28), (long long)(32));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((uint64_t)0 == (((DLTensor*)kv_cache_sf_handle)[0].byte_offset)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf byte_offset violates packed ABI constraint", (long long)((uint64_t)0), (long long)((((DLTensor*)kv_cache_sf_handle)[0].byte_offset)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_cache_sf_handle)[0].device.device_id) == (((DLTensor*)load_segments_handle)[0].device.device_id)))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf device_id violates packed ABI constraint", (long long)((((DLTensor*)kv_cache_sf_handle)[0].device.device_id)), (long long)((((DLTensor*)load_segments_handle)[0].device.device_id)));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((((DLTensor*)kv_cache_sf_handle)[0].device.device_type) == 2))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "kernel _load_paged_kv_cache input kv_cache_sf device_type mismatch, expected cuda", (long long)((((DLTensor*)kv_cache_sf_handle)[0].device.device_type)), (long long)(2));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!(((num_blocks == 0) || !(kv_cache_sf == NULL)))) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "kernel _load_paged_kv_cache input kv_cache_sf data pointer is NULL");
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
  if (!(((stride_kvcache_sf_block % 32) == 0))) {
    char __tvm_assert_msg_buf[512];
    snprintf(__tvm_assert_msg_buf, 512, "%s; expected: %lld, got: %lld", "Assume: stride_kvcache_sf_block % 32 == 0", (long long)((stride_kvcache_sf_block % 32)), (long long)(0));
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", __tvm_assert_msg_buf);
    return -1;
  }
  if (!((bool)1)) {
    TVMFFIErrorSetRaisedFromCStr("RuntimeError", "Assume: T.bool(True)");
    return -1;
  }
  if (kv == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[0].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[0].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[0].v_ptr) = kv;
  if (kv_cache_sf == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[1].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[1].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[1].v_ptr) = kv_cache_sf;
  if (kv_cache_value == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[2].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[2].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[2].v_ptr) = kv_cache_value;
  if (load_segments == NULL) {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 0;
  } else {
    (((TVMFFIAny*)stack_ffi_any)[3].type_index) = 4;
  }
  (((TVMFFIAny*)stack_ffi_any)[3].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_int64) = 0;
  (((TVMFFIAny*)stack_ffi_any)[3].v_ptr) = load_segments;
  (((TVMFFIAny*)stack_ffi_any)[4].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[4].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[4].v_int64) = ((int64_t)num_segments);
  (((TVMFFIAny*)stack_ffi_any)[5].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[5].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[5].v_int64) = ((int64_t)stride_kvcache_sf_block);
  (((TVMFFIAny*)stack_ffi_any)[6].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[6].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[6].v_int64) = ((int64_t)num_segments);
  (((TVMFFIAny*)stack_ffi_any)[7].type_index) = 1;
  (((TVMFFIAny*)stack_ffi_any)[7].zero_padding) = 0;
  (((TVMFFIAny*)stack_ffi_any)[7].v_int64) = ((int64_t)2);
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
  if (_load_paged_kv_cache_kernel_packed == NULL) {
    if (TVMBackendGetFuncFromEnv(__tvm_ffi__library_ctx, "_load_paged_kv_cache_kernel", &_load_paged_kv_cache_kernel_packed) != 0) {
      return -1;
    }
  }
  TVMFFIAny result_2;
  result_2.type_index = kTVMFFINone;
  result_2.zero_padding = 0;
  result_2.v_int64 = 0;
  if (TVMFFIFunctionCall(_load_paged_kv_cache_kernel_packed, (TVMFFIAny*) stack_ffi_any, 11, &result_2) != 0) {
    return -1;
  }
  return 0;
}

// CodegenC: NOTE: Auto-generated entry function
#ifdef __cplusplus
extern "C"
#endif
int32_t __tvm_ffi_main(void* self, void* args,int num_args, void* result) {
  return __tvm_ffi__load_paged_kv_cache(self, args, num_args, result);
}
